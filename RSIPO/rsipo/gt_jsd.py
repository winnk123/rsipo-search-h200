"""GT-conditioned Top-K union symmetric JSD self-distillation helpers.

Implements the minimal controlled comparison on top of pure GRPO:
- Arm 2 (`gt_jsd_turn_scope="all"`): Ungated GT-JSD on all active turns of failed trajectories.
- Arm 3 (`gt_jsd_turn_scope="answer_only"`): GT-JSD restricted strictly to the answer/decision
  turn of failed trajectories, leaving all `<search>` exploration turns untouched.

Optional ablation flags (default False):
- `gt_jsd_doc_hit_only`: restrict supervision to turns where a normalized gold answer already
  appears inside the retrieved `<information>...</information>` blocks.
- `gt_jsd_zero_pass_only`: restrict supervision to 0/G all-fail prompt groups.
"""

from __future__ import annotations

import json
import re
import string
from collections import defaultdict
from copy import deepcopy
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

_RE_SEARCH_BLOCK = re.compile(r"<search>(.*?)</search>", re.IGNORECASE | re.DOTALL)
_RE_ANSWER_BLOCK = re.compile(r"<answer>(.*?)</answer>", re.IGNORECASE | re.DOTALL)
_RE_INFO_BLOCK = re.compile(r"<information>(.*?)</information>", re.IGNORECASE | re.DOTALL)
_TURN_ANCHOR = "Now it's your turn to respond for the current step."
_PUNCT_SET = set(string.punctuation)


def normalize_qa_text(text: str) -> str:
    """Match Search-R1 / SkyRL-Gym QA normalization for Doc-HIT checks."""
    text = str(text or "").lower()
    text = "".join(ch for ch in text if ch not in _PUNCT_SET)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def extract_gold_answers(ground_truth: Any) -> List[str]:
    """Extract a deduplicated list of non-empty gold answer strings from any GT container."""
    if ground_truth is None:
        return []

    if isinstance(ground_truth, str):
        stripped = ground_truth.strip()
        if not stripped:
            return []
        if stripped.startswith("[") or stripped.startswith("{"):
            try:
                parsed = json.loads(stripped)
                if parsed is not ground_truth:
                    return extract_gold_answers(parsed)
            except Exception:
                pass
        return [stripped]

    if isinstance(ground_truth, dict):
        for key in ("target", "targets", "answers", "answer", "golden_answers"):
            if key in ground_truth and ground_truth[key] is not None:
                return extract_gold_answers(ground_truth[key])
        return []

    if isinstance(ground_truth, np.ndarray):
        return extract_gold_answers(ground_truth.tolist())

    if isinstance(ground_truth, (list, tuple, set)):
        out: List[str] = []
        seen = set()
        for item in ground_truth:
            for ans in extract_gold_answers(item):
                if ans not in seen:
                    seen.add(ans)
                    out.append(ans)
        return out

    val = str(ground_truth).strip()
    return [val] if val else []


def serialize_ground_truth(ground_truth: Any) -> str:
    """Serialize ground truth into a 1D-array-safe JSON string of gold answers."""
    return json.dumps(extract_gold_answers(ground_truth), ensure_ascii=False)


def _trim_after_first_action_tag(action: str) -> str:
    if "</search>" in action:
        return action.split("</search>", 1)[0] + "</search>"
    if "</answer>" in action:
        return action.split("</answer>", 1)[0] + "</answer>"
    return action


def classify_search_turn(response_text: str) -> str:
    """Classify a Search-QA step response consistently with `search_projection`."""
    trimmed = _trim_after_first_action_tag(str(response_text or ""))
    if _RE_SEARCH_BLOCK.search(trimmed):
        return "search"
    if _RE_ANSWER_BLOCK.search(trimmed):
        return "answer"
    return "invalid"


def is_doc_hit(obs_text: str, gold_answers: Sequence[str]) -> bool:
    """Return True iff any normalized gold answer appears in retrieved `<information>` blocks."""
    if not obs_text or not gold_answers:
        return False
    info_blocks = _RE_INFO_BLOCK.findall(str(obs_text))
    if not info_blocks:
        return False
    norm_docs = normalize_qa_text(" ".join(info_blocks))
    if not norm_docs:
        return False
    padded_docs = f" {norm_docs} "
    for gold in gold_answers:
        norm_gold = normalize_qa_text(gold)
        if norm_gold and f" {norm_gold} " in padded_docs:
            return True
    return False


def build_gt_teacher_obs_text(obs_text: str, gold_answers: Sequence[str]) -> str:
    """Inject the privileged ground-truth answer into the Search-QA user prompt."""
    gold_primary = str(gold_answers[0]).strip() if gold_answers else ""
    if not gold_primary:
        return str(obs_text or "")

    gt_block = (
        "Privileged Reference (training only):\n"
        f"The ground-truth answer to this question is: {gold_primary}.\n"
        "Use this information to guide your reasoning and response."
    )
    text = str(obs_text or "")
    if _TURN_ANCHOR in text:
        before, after = text.split(_TURN_ANCHOR, 1)
        before = before.rstrip()
        return f"{before}\n\n{gt_block}\n\n{_TURN_ANCHOR}{after}"
    return f"{text.rstrip()}\n\n{gt_block}\n"


def _compute_group_pass_stats(
    uids: Sequence[Any],
    traj_uids: Sequence[Any],
    episode_rewards: Sequence[Any],
    failure_threshold: float,
) -> Tuple[Dict[Any, float], float, float]:
    """Compute per-prompt-group pass rate, 0/G ratio, and G/G ratio."""
    traj_to_uid: Dict[Any, Any] = {}
    traj_to_pass: Dict[Any, bool] = {}
    for uid, t_uid, rew in zip(uids, traj_uids, episode_rewards):
        if t_uid not in traj_to_pass:
            traj_to_uid[t_uid] = uid
            traj_to_pass[t_uid] = float(rew) >= failure_threshold

    group_outcomes: Dict[Any, List[bool]] = defaultdict(list)
    for t_uid, passed in traj_to_pass.items():
        group_outcomes[traj_to_uid[t_uid]].append(passed)

    group_pass_rate: Dict[Any, float] = {}
    zero_pass = 0
    all_pass = 0
    for uid, outcomes in group_outcomes.items():
        rate = float(sum(1 for x in outcomes if x)) / max(len(outcomes), 1)
        group_pass_rate[uid] = rate
        if rate <= 0.0:
            zero_pass += 1
        elif rate >= 1.0:
            all_pass += 1

    num_groups = max(len(group_outcomes), 1)
    return group_pass_rate, float(zero_pass) / num_groups, float(all_pass) / num_groups


def prepare_gt_jsd_batch(
    *,
    batch: Any,
    tokenizer: Any,
    traj_collector: Any,
    append_response_position_ids_fn: Any,
    global_step: int,
    turn_scope: str = "all",
    failed_only: bool = True,
    zero_pass_only: bool = False,
    doc_hit_only: bool = False,
    failure_threshold: float = 1.0,
    warmup_steps: int = 10,
) -> Tuple[Any, Dict[str, float]]:
    """Attach GT-conditioned teacher inputs and `gt_jsd_step_mask` to `batch`.

    Only rows with `gt_jsd_step_mask == True` are re-tokenized with the GT-augmented prompt.
    Inactive rows copy the student tensors so every row stays shape- and mask-valid for FSDP.
    """
    turn_scope = str(turn_scope or "all").strip().lower()
    if turn_scope not in ("all", "answer_only"):
        raise ValueError(f"Unsupported gt_jsd_turn_scope={turn_scope!r}; expected 'all' or 'answer_only'.")

    batch_size = len(batch.batch["responses"])
    device = batch.batch["responses"].device
    step_mask = torch.zeros(batch_size, dtype=torch.bool, device=device)

    metrics: Dict[str, float] = {
        "gt_jsd/enabled": 0.0,
        "gt_jsd/warmup_active": 1.0 if global_step <= int(warmup_steps) else 0.0,
        "gt_jsd/active_step_ratio": 0.0,
        "gt_jsd/active_traj_ratio": 0.0,
        "gt_jsd/failed_traj_ratio": 0.0,
        "gt_jsd/zero_pass_group_ratio": 0.0,
        "gt_jsd/all_pass_group_ratio": 0.0,
        "gt_jsd/doc_hit_failed_ratio": 0.0,
        "gt_jsd/active_doc_hit_ratio": 0.0,
        "gt_jsd/active_search_turn_ratio": 0.0,
        "gt_jsd/active_answer_turn_ratio": 0.0,
        "gt_jsd/mean_search_turns": 0.0,
        "gt_jsd/missing_gt_ratio": 0.0,
    }

    non_tensors = batch.non_tensor_batch
    obs_texts = non_tensors.get("obs_text_base", non_tensors.get("obs_text"))
    ground_truths = non_tensors.get("ground_truth")
    episode_rewards = non_tensors.get("episode_rewards")
    traj_uids = non_tensors.get("traj_uid")
    uids = non_tensors.get("uid")
    data_sources = non_tensors.get("data_source")

    if obs_texts is None or traj_uids is None or episode_rewards is None:
        batch.batch["gt_jsd_step_mask"] = step_mask
        return batch, metrics

    # Always compute clean trajectory diagnostics (even during warmup!) so curves are continuous.
    decoded_responses = tokenizer.batch_decode(batch.batch["responses"], skip_special_tokens=True)
    turn_types = [classify_search_turn(resp) for resp in decoded_responses]

    traj_search_counts: Dict[Any, int] = defaultdict(int)
    traj_failed: Dict[Any, bool] = {}
    traj_doc_hit: Dict[Any, bool] = defaultdict(bool)
    parsed_golds: List[List[str]] = []
    missing_gt_count = 0

    for i in range(batch_size):
        t_uid = traj_uids[i]
        rew = float(episode_rewards[i])
        traj_failed[t_uid] = rew < float(failure_threshold)
        if turn_types[i] == "search":
            traj_search_counts[t_uid] += 1
        elif t_uid not in traj_search_counts:
            traj_search_counts[t_uid] = 0

        gt_raw = ground_truths[i] if ground_truths is not None else None
        golds = extract_gold_answers(gt_raw)
        parsed_golds.append(golds)
        if not golds:
            missing_gt_count += 1
        if is_doc_hit(obs_texts[i], golds):
            traj_doc_hit[t_uid] = True

    num_trajs = max(len(traj_failed), 1)
    num_failed_trajs = sum(1 for v in traj_failed.values() if v)
    num_failed_doc_hit = sum(1 for t_uid, is_fail in traj_failed.items() if is_fail and traj_doc_hit.get(t_uid, False))

    metrics["gt_jsd/failed_traj_ratio"] = float(num_failed_trajs) / num_trajs
    metrics["gt_jsd/mean_search_turns"] = float(sum(traj_search_counts.values())) / num_trajs
    metrics["gt_jsd/doc_hit_failed_ratio"] = (
        float(num_failed_doc_hit) / num_failed_trajs if num_failed_trajs > 0 else 0.0
    )
    metrics["gt_jsd/missing_gt_ratio"] = float(missing_gt_count) / max(batch_size, 1)

    group_pass_rate: Dict[Any, float] = {}
    if uids is not None:
        group_pass_rate, zero_pass_ratio, all_pass_ratio = _compute_group_pass_stats(
            uids=uids,
            traj_uids=traj_uids,
            episode_rewards=episode_rewards,
            failure_threshold=float(failure_threshold),
        )
        metrics["gt_jsd/zero_pass_group_ratio"] = zero_pass_ratio
        metrics["gt_jsd/all_pass_group_ratio"] = all_pass_ratio

    # Warmup gate: skip teacher construction completely during warmup steps.
    if global_step <= int(warmup_steps) or ground_truths is None:
        batch.batch["gt_jsd_step_mask"] = step_mask
        return batch, metrics

    metrics["gt_jsd/enabled"] = 1.0

    active_indices: List[int] = []
    active_obs_texts: List[str] = []
    active_data_sources: List[Any] = []
    active_trajs = set()
    active_search_count = 0
    active_answer_count = 0
    active_doc_hit_count = 0

    for i in range(batch_size):
        golds = parsed_golds[i]
        if not golds:
            continue
        is_fail = float(episode_rewards[i]) < float(failure_threshold)
        if failed_only and not is_fail:
            continue
        if zero_pass_only and uids is not None:
            if group_pass_rate.get(uids[i], 1.0) > 0.0:
                continue
        ttype = turn_types[i]
        if turn_scope == "answer_only" and ttype != "answer":
            continue
        hit_now = is_doc_hit(obs_texts[i], golds)
        if doc_hit_only and not hit_now:
            continue

        active_indices.append(i)
        active_obs_texts.append(build_gt_teacher_obs_text(obs_texts[i], golds))
        active_data_sources.append(data_sources[i] if data_sources is not None else "search")
        active_trajs.add(traj_uids[i])
        if ttype == "search":
            active_search_count += 1
        elif ttype == "answer":
            active_answer_count += 1
        if hit_now:
            active_doc_hit_count += 1

    if not active_indices:
        batch.batch["gt_jsd_step_mask"] = step_mask
        return batch, metrics

    idx_tensor = torch.as_tensor(active_indices, dtype=torch.long, device=device)
    step_mask[idx_tensor] = True

    teacher_meta_info = deepcopy(batch.meta_info)
    teacher_meta_info.pop("seed_skill_gen_samples", None)

    teacher_prompt_batch = traj_collector.build_prompt_batch(
        obs_contents=active_obs_texts,
        data_sources=active_data_sources,
        meta_info=teacher_meta_info,
        max_prompt_length=int(batch.batch["prompts"].size(-1)) if "prompts" in batch.batch.keys() else None,
        images=None,
    )

    responses_active = batch.batch["responses"].index_select(0, idx_tensor)
    response_len = responses_active.size(-1)
    # Use the student's response attention mask so teacher attention mask aligns token-for-token.
    resp_attn_active = batch.batch["attention_mask"].index_select(0, idx_tensor)[:, -response_len:]

    t_prompt_ids = teacher_prompt_batch.batch["input_ids"].to(device=device)
    t_prompt_attn = teacher_prompt_batch.batch["attention_mask"].to(device=device)
    t_prompt_pos = teacher_prompt_batch.batch["position_ids"].to(device=device)

    teacher_input_ids_active = torch.cat([t_prompt_ids, responses_active], dim=-1)
    teacher_attn_active = torch.cat(
        [t_prompt_attn, resp_attn_active.to(dtype=t_prompt_attn.dtype)],
        dim=-1,
    )
    teacher_pos_active = append_response_position_ids_fn(t_prompt_pos, response_len)

    # Clone student tensors for inactive rows so every row has valid shape/masks for FSDP sync.
    full_teacher_input_ids = batch.batch["input_ids"].clone()
    full_teacher_attn = batch.batch["attention_mask"].clone()
    full_teacher_pos = batch.batch["position_ids"].clone()

    full_teacher_input_ids[idx_tensor] = teacher_input_ids_active.to(dtype=full_teacher_input_ids.dtype)
    full_teacher_attn[idx_tensor] = teacher_attn_active.to(dtype=full_teacher_attn.dtype)
    full_teacher_pos[idx_tensor] = teacher_pos_active.to(dtype=full_teacher_pos.dtype)

    batch.batch["gt_jsd_step_mask"] = step_mask
    batch.batch["gt_teacher_input_ids"] = full_teacher_input_ids
    batch.batch["gt_teacher_attention_mask"] = full_teacher_attn
    batch.batch["gt_teacher_position_ids"] = full_teacher_pos

    num_active = len(active_indices)
    metrics["gt_jsd/active_step_ratio"] = float(num_active) / max(batch_size, 1)
    metrics["gt_jsd/active_traj_ratio"] = float(len(active_trajs)) / num_trajs
    metrics["gt_jsd/active_search_turn_ratio"] = float(active_search_count) / num_active
    metrics["gt_jsd/active_answer_turn_ratio"] = float(active_answer_count) / num_active
    metrics["gt_jsd/active_doc_hit_ratio"] = float(active_doc_hit_count) / num_active
    return batch, metrics
