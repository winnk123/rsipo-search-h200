"""Entropy-Preserving Recursive Self-Improvement (EP-RSI) outer-loop skill evolver.

This module implements a decoupled outer-loop skill evolution pipeline that:
1. Maintains a rolling trajectory buffer grouped by trajectory UID and ranked by
   exploration novelty (mean negative log-likelihood under the behavior policy).
2. Selects high-novelty contrastive (success vs. failure) pairs within the same
   task UID and persistent 0/G failure trajectories per category.
3. Summarizes concise, actionable ``Condition -> Avoid -> Action`` candidate rules
   via a local OpenAI-compatible vLLM endpoint (using only Python stdlib) or any
   injected callable summarizer.
4. Scores candidate rules via Exploration-Weighted Contrastive Skill Gain
   (``Delta_RSI``), rejecting boilerplate / error-reinforcing rules and pruning
   mastered old rules via leave-one-out marginal ``Delta_RSI`` when category capacity
   is exceeded.
"""

from __future__ import annotations

import inspect
import json
import logging
import os
import random
import re
import urllib.error
import urllib.request
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch

logger = logging.getLogger(__name__)

# Common English stopwords excluded during Jaccard/overlap rule deduplication.
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "before",
        "by",
        "do",
        "for",
        "from",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "not",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "them",
        "then",
        "these",
        "this",
        "to",
        "use",
        "when",
        "with",
        "you",
        "your",
    }
)

_NUMBERED_RULE_RE = re.compile(r"(?m)^\s*(\d+)\.\s+")
_WORD_RE = re.compile(r"[A-Za-z0-9']+")


@dataclass
class EPRSIConfig:
    """Configuration for the EP-RSI outer-loop skill evolution module."""

    evolve_freq: int = 30
    window_steps: int = 30
    max_rules_per_category: int = 6
    max_candidates_per_category: int = 2
    max_contrastive_pairs: int = 3
    max_failure_samples: int = 2
    novelty_beta: float = 1.0
    min_admission_gain: float = 0.005
    min_rule_words: int = 18
    max_rule_words: int = 80
    naive_mode: bool = False
    summarizer_api_base: str = ""
    summarizer_model: str = "Qwen/Qwen2.5-32B-Instruct"
    summarizer_api_key: str = "EMPTY"
    summarizer_timeout: float = 60.0


@dataclass
class TrajectoryRecord:
    """Aggregated multi-turn trajectory stored in the rolling buffer."""

    step: int
    uid: str
    traj_uid: str
    category: str
    success: float
    reward: float
    mean_nll: float
    turn_steps: List[int] = field(default_factory=list)
    observations: List[str] = field(default_factory=list)
    actions: List[str] = field(default_factory=list)
    old_log_probs: List[torch.Tensor] = field(default_factory=list)
    response_masks: List[torch.Tensor] = field(default_factory=list)
    prompt_ids: Optional[List[torch.Tensor]] = None
    attention_masks: Optional[List[torch.Tensor]] = None
    response_ids: Optional[List[torch.Tensor]] = None
    data_source: Optional[str] = None
    gamefile: Optional[str] = None

    def format_transcript(self, max_chars: int = 2000) -> str:
        """Format turn-by-turn observations and actions into a compact transcript."""
        lines: List[str] = []
        for t_step, obs, act in zip(self.turn_steps, self.observations, self.actions):
            obs_s = (obs or "").strip()
            act_s = (act or "").strip()
            if len(obs_s) > 400:
                obs_s = obs_s[:397] + "..."
            if len(act_s) > 300:
                act_s = act_s[:297] + "..."
            lines.append(f"[Turn {t_step}] Obs: {obs_s}\n[Turn {t_step}] Act: {act_s}")
        text = "\n".join(lines)
        if len(text) > max_chars:
            text = text[: max_chars - 3] + "..."
        return text


def _to_1d_float_tensor(value: Any) -> torch.Tensor:
    """Convert a sequence or tensor row into a detached 1D CPU float32 tensor."""
    if value is None:
        return torch.empty(0, dtype=torch.float32)
    if isinstance(value, torch.Tensor):
        t = value.detach().cpu().to(dtype=torch.float32)
    else:
        t = torch.as_tensor(value, dtype=torch.float32).detach().cpu()
    if t.ndim == 0:
        t = t.unsqueeze(0)
    elif t.ndim > 1:
        t = t.reshape(-1)
    return t


def _to_1d_long_tensor(value: Any) -> torch.Tensor:
    """Convert a sequence or tensor row into a detached 1D CPU int64 tensor."""
    if value is None:
        return torch.empty(0, dtype=torch.long)
    if isinstance(value, torch.Tensor):
        t = value.detach().cpu().to(dtype=torch.long)
    else:
        t = torch.as_tensor(value, dtype=torch.long).detach().cpu()
    if t.ndim == 0:
        t = t.unsqueeze(0)
    elif t.ndim > 1:
        t = t.reshape(-1)
    return t


def _to_scalar_float(value: Any) -> float:
    if isinstance(value, torch.Tensor):
        return float(value.detach().cpu().item())
    if hasattr(value, "item"):
        return float(value.item())
    return float(value)


def _to_scalar_int(value: Any) -> int:
    if isinstance(value, torch.Tensor):
        return int(value.detach().cpu().item())
    if hasattr(value, "item"):
        return int(value.item())
    return int(value)


def _slice_row(seq: Any, idx: int) -> Any:
    if seq is None:
        return None
    return seq[idx]


class RollingTrajectoryBuffer:
    """Windowed buffer of multi-turn trajectories ranked by exploration novelty."""

    def __init__(self, window_steps: int = 30, seed: Optional[int] = None):
        self.window_steps = int(window_steps)
        self.records: List[TrajectoryRecord] = []
        self._rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.records)

    def categories(self) -> List[str]:
        """Return sorted unique non-empty categories currently in the buffer."""
        return sorted({r.category for r in self.records if r.category})

    def add_step_batch(
        self,
        step: int,
        uids: Sequence[Any],
        traj_uids: Sequence[Any],
        turn_steps: Sequence[Any],
        categories: Sequence[Any],
        texts_or_actions: Sequence[Any],
        observations: Sequence[Any],
        successes: Sequence[Any],
        rewards: Sequence[Any],
        old_log_probs: Any,
        response_masks: Any,
        prompt_ids: Any = None,
        attention_masks: Any = None,
        response_ids: Any = None,
        data_sources: Optional[Sequence[Any]] = None,
        gamefiles: Optional[Sequence[Any]] = None,
    ) -> int:
        """Group turn-level rows by ``traj_uid``, compute novelty, and prune old steps.

        Args:
            step: Current global training step.
            uids: Task/prompt group identifiers (shared across G rollouts).
            traj_uids: Unique trajectory identifiers.
            turn_steps: Per-row turn indices within each trajectory.
            categories: Skill category names (e.g. ``"accessories"``).
            texts_or_actions: Per-turn generated texts or actions.
            observations: Per-turn environment observations / prompts.
            successes: Per-row success flags (``>= 0.5`` treated as success).
            rewards: Per-row rewards.
            old_log_probs: 2D tensor ``(N, T)`` or sequence of 1D per-turn log-probs.
            response_masks: 2D tensor ``(N, T)`` or sequence of 1D per-turn masks.
            prompt_ids: Optional per-row prompt token IDs.
            response_ids: Optional per-row response token IDs.
            data_sources: Optional per-row data source labels.

        Returns:
            Number of ``TrajectoryRecord`` entries added from this batch.
        """
        n_rows = len(traj_uids)
        step_int = int(step)

        grouped: Dict[str, List[int]] = defaultdict(list)
        for i in range(n_rows):
            t_uid = str(traj_uids[i])
            grouped[t_uid].append(i)

        added = 0
        for t_uid, idxs in grouped.items():
            # Sort turns by (turn_step, original_row_index) and deduplicate repeated
            # turn_steps introduced by adjust_batch(..., mode="copy").
            sorted_idxs = sorted(idxs, key=lambda idx: (_to_scalar_int(turn_steps[idx]), idx))
            dedup_idxs: List[int] = []
            seen_turns = set()
            for idx in sorted_idxs:
                ts_val = _to_scalar_int(turn_steps[idx])
                if ts_val not in seen_turns:
                    seen_turns.add(ts_val)
                    dedup_idxs.append(idx)
            sorted_idxs = dedup_idxs

            rec_uid = str(uids[sorted_idxs[0]])
            rec_category = ""
            for idx in sorted_idxs:
                c = str(categories[idx]).strip() if categories[idx] is not None else ""
                if c:
                    rec_category = c
                    break

            rec_turns: List[int] = []
            rec_obs: List[str] = []
            rec_acts: List[str] = []
            rec_lps: List[torch.Tensor] = []
            rec_masks: List[torch.Tensor] = []
            rec_prompt_ids: Optional[List[torch.Tensor]] = [] if prompt_ids is not None else None
            rec_attn_masks: Optional[List[torch.Tensor]] = [] if attention_masks is not None else None
            rec_response_ids: Optional[List[torch.Tensor]] = [] if response_ids is not None else None
            rec_successes: List[float] = []
            rec_rewards: List[float] = []
            rec_ds: Optional[str] = None
            rec_gf: Optional[str] = None

            total_nll = 0.0
            total_tok = 0.0

            for idx in sorted_idxs:
                rec_turns.append(_to_scalar_int(turn_steps[idx]))
                rec_obs.append("" if observations[idx] is None else str(observations[idx]))
                rec_acts.append("" if texts_or_actions[idx] is None else str(texts_or_actions[idx]))
                rec_successes.append(_to_scalar_float(successes[idx]))
                rec_rewards.append(_to_scalar_float(rewards[idx]))

                lp = _to_1d_float_tensor(_slice_row(old_log_probs, idx))
                mask = _to_1d_float_tensor(_slice_row(response_masks, idx))
                min_len = min(lp.numel(), mask.numel())
                if lp.numel() != mask.numel():
                    lp = lp[:min_len]
                    mask = mask[:min_len]
                rec_lps.append(lp)
                rec_masks.append(mask)

                valid_mask = mask.clamp(min=0.0)
                tok_count = float(valid_mask.sum().item())
                if tok_count > 0.0:
                    total_nll += float((-(lp * valid_mask)).sum().item())
                    total_tok += tok_count

                if rec_prompt_ids is not None:
                    rec_prompt_ids.append(_to_1d_long_tensor(_slice_row(prompt_ids, idx)))
                if rec_attn_masks is not None:
                    rec_attn_masks.append(_to_1d_long_tensor(_slice_row(attention_masks, idx)))
                if rec_response_ids is not None:
                    rec_response_ids.append(_to_1d_long_tensor(_slice_row(response_ids, idx)))
                if data_sources is not None and rec_ds is None and data_sources[idx] is not None:
                    rec_ds = str(data_sources[idx])
                if gamefiles is not None and rec_gf is None and gamefiles[idx] is not None:
                    rec_gf = str(gamefiles[idx])

            mean_nll = total_nll / total_tok if total_tok > 0.0 else 0.0
            traj_success = max(rec_successes) if rec_successes else 0.0
            traj_reward = rec_rewards[-1] if rec_rewards else 0.0

            self.records.append(
                TrajectoryRecord(
                    step=step_int,
                    uid=rec_uid,
                    traj_uid=t_uid,
                    category=rec_category,
                    success=traj_success,
                    reward=traj_reward,
                    mean_nll=mean_nll,
                    turn_steps=rec_turns,
                    observations=rec_obs,
                    actions=rec_acts,
                    old_log_probs=rec_lps,
                    response_masks=rec_masks,
                    prompt_ids=rec_prompt_ids,
                    attention_masks=rec_attn_masks,
                    response_ids=rec_response_ids,
                    data_source=rec_ds,
                    gamefile=rec_gf,
                )
            )
            added += 1

        # Automatically drop records older than step - window_steps
        min_step = step_int - self.window_steps
        self.records = [r for r in self.records if r.step >= min_step]
        return added

    def select_contrastive_pairs(
        self,
        category: str,
        max_pairs: int = 3,
        random_order: bool = False,
    ) -> List[Tuple[TrajectoryRecord, TrajectoryRecord]]:
        """Select (success, failure) pairs sharing the same ``uid`` within ``category``.

        When ``random_order`` is False (EP-RSI default), pairs are ranked by the
        successful trajectory's exploration novelty (``mean_nll`` descending), and
        each contrasting failure is chosen as the lowest-``mean_nll`` (most confident)
        failure for that ``uid``.
        """
        if max_pairs <= 0:
            return []

        by_uid: Dict[str, List[TrajectoryRecord]] = defaultdict(list)
        for rec in self.records:
            if rec.category == category:
                by_uid[rec.uid].append(rec)

        pairs: List[Tuple[TrajectoryRecord, TrajectoryRecord]] = []
        for uid, group in by_uid.items():
            pos = [r for r in group if r.success >= 0.5]
            neg = [r for r in group if r.success < 0.5]
            if not pos or not neg:
                continue
            if random_order:
                best_pos = self._rng.choice(pos)
                chosen_neg = self._rng.choice(neg)
            else:
                # Highest novelty success vs. most confident (lowest NLL) failure
                best_pos = max(pos, key=lambda r: (r.mean_nll, r.reward, r.step))
                chosen_neg = min(neg, key=lambda r: (r.mean_nll, r.reward, -r.step))
            pairs.append((best_pos, chosen_neg))

        if random_order:
            self._rng.shuffle(pairs)
        else:
            pairs.sort(key=lambda p: (p[0].mean_nll, p[0].step, p[0].reward), reverse=True)

        return pairs[:max_pairs]

    def select_persistent_failures(
        self,
        category: str,
        max_failures: int = 2,
        random_order: bool = False,
    ) -> List[TrajectoryRecord]:
        """Select trajectories from 0/G all-fail ``uid`` groups in ``category``."""
        if max_failures <= 0:
            return []

        by_uid: Dict[str, List[TrajectoryRecord]] = defaultdict(list)
        for rec in self.records:
            if rec.category == category:
                by_uid[rec.uid].append(rec)

        representatives: List[TrajectoryRecord] = []
        for uid, group in by_uid.items():
            if group and all(r.success < 0.5 for r in group):
                if random_order:
                    rep = self._rng.choice(group)
                else:
                    # Pick most confident / recent failure from this 0/G group
                    rep = min(group, key=lambda r: (r.mean_nll, r.reward, -r.step))
                representatives.append(rep)

        if random_order:
            self._rng.shuffle(representatives)
        else:
            representatives.sort(key=lambda r: (r.step, -r.reward, -r.mean_nll), reverse=True)

        return representatives[:max_failures]

    def select_random_trajectories(
        self,
        category: str,
        max_samples: int = 6,
    ) -> List[TrajectoryRecord]:
        """Return an unranked random sample of trajectories for ``naive_mode`` ablation."""
        if max_samples <= 0:
            return []
        pool = [r for r in self.records if r.category == category]
        if len(pool) <= max_samples:
            shuffled = list(pool)
            self._rng.shuffle(shuffled)
            return shuffled
        return self._rng.sample(pool, max_samples)

    def get_validation_holdout(
        self,
        category: str,
        max_pos: int = 8,
        max_neg: int = 8,
    ) -> Tuple[List[TrajectoryRecord], List[TrajectoryRecord]]:
        """Return recent positive and negative trajectories in ``category`` for Delta_RSI."""
        cat_recs = [r for r in self.records if r.category == category]
        pos = [r for r in cat_recs if r.success >= 0.5]
        neg = [r for r in cat_recs if r.success < 0.5]

        pos.sort(key=lambda r: (r.step, r.mean_nll), reverse=True)
        neg.sort(key=lambda r: (r.step, r.mean_nll), reverse=True)

        return (
            pos[: max(0, max_pos)],
            neg[: max(0, max_neg)],
        )


def parse_numbered_rules(skill_markdown: str) -> Tuple[str, List[str]]:
    """Parse a WebShop/RLSD skill markdown document into ``(header, rules)``.

    Preserves headers such as ``### TASK: accessories ###\\n\\nFor this ...:``
    and extracts the body text of each ``1. ...``, ``2. ...`` numbered rule.
    """
    text = skill_markdown.replace("\r\n", "\n").strip()
    if not text:
        return "", []

    matches = list(_NUMBERED_RULE_RE.finditer(text))
    if not matches:
        return text, []

    header = text[: matches[0].start()].strip()
    rules: List[str] = []
    for idx, match in enumerate(matches):
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        if body:
            rules.append(body)
    return header, rules


def format_numbered_rules(header: str, rules: Sequence[str]) -> str:
    """Format ``(header, rules)`` back into standard numbered skill markdown."""
    clean_header = header.replace("\r\n", "\n").strip() if header else ""
    clean_rules: List[str] = []
    for rule in rules:
        stripped = re.sub(r"^\s*\d+\.\s*", "", rule.replace("\r\n", "\n").strip())
        if stripped:
            clean_rules.append(stripped)

    numbered_block = "\n\n".join(f"{i}. {rule}" for i, rule in enumerate(clean_rules, start=1))
    if clean_header and numbered_block:
        return f"{clean_header}\n\n{numbered_block}"
    if clean_header:
        return clean_header
    return numbered_block


def count_words(text: str) -> int:
    """Count whitespace-separated word tokens in a rule string."""
    return len(_WORD_RE.findall(text))


def _content_tokens(text: str) -> set[str]:
    tokens = {w.lower() for w in _WORD_RE.findall(text)}
    filtered = {t for t in tokens if len(t) > 2 and t not in _STOPWORDS}
    return filtered if filtered else tokens


def rule_similarity(rule_a: str, rule_b: str) -> Tuple[float, float]:
    """Compute ``(jaccard, overlap_coeff)`` over normalized content tokens."""
    tok_a = _content_tokens(rule_a)
    tok_b = _content_tokens(rule_b)
    if not tok_a or not tok_b:
        return 0.0, 0.0
    inter = len(tok_a & tok_b)
    union = len(tok_a | tok_b)
    min_len = min(len(tok_a), len(tok_b))
    jaccard = inter / union if union > 0 else 0.0
    overlap = inter / min_len if min_len > 0 else 0.0
    return jaccard, overlap


def filter_and_deduplicate_rules(
    candidates: Sequence[str],
    existing_rules: Sequence[str],
    min_words: int = 18,
    max_words: int = 80,
    jaccard_threshold: float = 0.55,
    overlap_threshold: float = 0.75,
) -> List[str]:
    """Filter candidate rules by word count and token-overlap deduplication."""
    accepted: List[str] = []
    reference_pool = [r.strip() for r in existing_rules if r and r.strip()]

    for raw in candidates:
        if not isinstance(raw, str):
            continue
        cleaned = re.sub(r"^\s*(?:\d+\.|[-*•])\s*", "", raw.strip())
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        if not cleaned:
            continue
        wc = count_words(cleaned)
        if wc < min_words or wc > max_words:
            continue

        is_dup = False
        for ref in reference_pool:
            jacc, ovlp = rule_similarity(cleaned, ref)
            if jacc >= jaccard_threshold or ovlp >= overlap_threshold:
                is_dup = True
                break
        if is_dup:
            continue

        accepted.append(cleaned)
        reference_pool.append(cleaned)

    return accepted


def compute_exploration_weighted_contrastive_gain(
    pos_cand_lp: Optional[torch.Tensor],
    pos_base_lp: Optional[torch.Tensor],
    pos_old_lp: Optional[torch.Tensor],
    pos_mask: Optional[torch.Tensor],
    neg_cand_lp: Optional[torch.Tensor],
    neg_base_lp: Optional[torch.Tensor],
    neg_mask: Optional[torch.Tensor],
    beta: float = 1.0,
) -> Dict[str, float]:
    """Compute Exploration-Weighted Contrastive Skill Gain (``Delta_RSI``).

    Exact formula:
        pos_weights = (1 - exp(clamp(pos_old_lp, max=0)))^beta
        pos_gain    = sum(pos_weights * (pos_cand_lp - pos_base_lp) * pos_mask)
                      / (sum(pos_weights * pos_mask) + 1e-8)
        neg_penalty = sum(clamp(neg_cand_lp - neg_base_lp, min=0) * neg_mask)
                      / (sum(neg_mask) + 1e-8)
        delta_rsi   = pos_gain - neg_penalty

    Safely handles ``None`` or empty positive/negative tensors without NaN.
    """
    eps = 1e-8

    has_pos = (
        pos_cand_lp is not None
        and pos_base_lp is not None
        and pos_old_lp is not None
        and pos_mask is not None
        and pos_cand_lp.numel() > 0
        and pos_mask.numel() > 0
    )
    if has_pos:
        p_cand = pos_cand_lp.detach().to(dtype=torch.float64)
        p_base = pos_base_lp.detach().to(dtype=torch.float64)
        p_old = pos_old_lp.detach().to(dtype=torch.float64)
        p_mask = pos_mask.detach().to(dtype=torch.float64).clamp(min=0.0)

        p_probs = torch.exp(p_old.clamp(max=0.0))
        pos_weights = (1.0 - p_probs).clamp(min=0.0) ** float(beta)
        weighted_mask = pos_weights * p_mask
        pos_num = (pos_weights * (p_cand - p_base) * p_mask).sum()
        pos_denom = weighted_mask.sum() + eps
        pos_gain = float((pos_num / pos_denom).item())
        pos_weight_sum = float(weighted_mask.sum().item())
        pos_token_count = float(p_mask.sum().item())
    else:
        pos_gain = 0.0
        pos_weight_sum = 0.0
        pos_token_count = 0.0

    has_neg = (
        neg_cand_lp is not None
        and neg_base_lp is not None
        and neg_mask is not None
        and neg_cand_lp.numel() > 0
        and neg_mask.numel() > 0
    )
    if has_neg:
        n_cand = neg_cand_lp.detach().to(dtype=torch.float64)
        n_base = neg_base_lp.detach().to(dtype=torch.float64)
        n_mask = neg_mask.detach().to(dtype=torch.float64).clamp(min=0.0)

        neg_num = (torch.clamp(n_cand - n_base, min=0.0) * n_mask).sum()
        neg_denom = n_mask.sum() + eps
        neg_penalty = float((neg_num / neg_denom).item())
        neg_token_count = float(n_mask.sum().item())
    else:
        neg_penalty = 0.0
        neg_token_count = 0.0

    delta_rsi = pos_gain - neg_penalty
    return {
        "delta_rsi": float(delta_rsi),
        "pos_gain": float(pos_gain),
        "neg_penalty": float(neg_penalty),
        "pos_weight_sum": float(pos_weight_sum),
        "pos_token_count": float(pos_token_count),
        "neg_token_count": float(neg_token_count),
    }


def parse_candidate_rules(raw_text: str) -> List[str]:
    """Parse candidate rules from JSON or numbered/bulleted LLM output."""
    text = (raw_text or "").strip()
    if not text:
        return []

    # Strip optional markdown code fences around JSON payloads
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
    json_candidate = fenced.group(1).strip() if fenced else text

    try:
        parsed = json.loads(json_candidate)
        if isinstance(parsed, dict):
            for key in ("rules", "candidates", "skills"):
                if isinstance(parsed.get(key), list):
                    return [str(x).strip() for x in parsed[key] if str(x).strip()]
        elif isinstance(parsed, list):
            return [str(x).strip() for x in parsed if str(x).strip()]
    except json.JSONDecodeError:
        pass

    # Fallback: numbered list
    _, numbered = parse_numbered_rules(text)
    if numbered:
        return numbered

    # Fallback: bulleted lines
    bullet_lines: List[str] = []
    for line in text.splitlines():
        m = re.match(r"^\s*[-*•]\s+(.+)$", line)
        if m:
            bullet_lines.append(m.group(1).strip())
    if bullet_lines:
        return bullet_lines

    return [text]


class LocalOpenAISummarizer:
    """Stdlib-only OpenAI-compatible ``/chat/completions`` summarizer for EP-RSI."""

    def __init__(
        self,
        api_base: str,
        model: str = "Qwen/Qwen2.5-32B-Instruct",
        api_key: str = "EMPTY",
        timeout: float = 60.0,
        temperature: float = 0.3,
        max_tokens: int = 512,
    ):
        self.api_base = (api_base or "").rstrip("/")
        self.model = model
        self.api_key = api_key or "EMPTY"
        self.timeout = float(timeout)
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)

    @staticmethod
    def build_contrastive_prompt(
        category: str,
        existing_rules: Sequence[str],
        contrastive_pairs: Sequence[Tuple[TrajectoryRecord, TrajectoryRecord]],
        persistent_failures: Sequence[TrajectoryRecord],
        max_candidates: int = 2,
        min_rule_words: int = 18,
        max_rule_words: int = 80,
        naive_trajectories: Optional[Sequence[TrajectoryRecord]] = None,
    ) -> Tuple[str, str]:
        """Build crisp ``(system_prompt, user_prompt)`` enforcing Condition -> Avoid -> Action."""
        system_prompt = (
            "You are an expert decision-policy analyst refining concise skill rules for an "
            "autonomous web-shopping agent. Every rule MUST follow the pattern:\n"
            "<Short Title>: When <specific decision condition>, avoid <concrete failure mode>; "
            "instead <decisive corrective action>.\n"
            f"Each rule MUST be 30-60 words (strictly within {min_rule_words}-{max_rule_words} words), "
            "non-generic, directly grounded in the decision fork between successful and failed "
            "trajectories, and must NOT duplicate existing rules.\n"
            'Return ONLY valid JSON of the form {"rules": ["Rule 1...", "Rule 2..."]}.'
        )

        sections: List[str] = [f"Category: {category}"]

        if existing_rules:
            existing_str = "\n".join(f"{i}. {r}" for i, r in enumerate(existing_rules, start=1))
            sections.append(f"Existing Rules (DO NOT DUPLICATE):\n{existing_str}")
        else:
            sections.append("Existing Rules: (none)")

        if naive_trajectories is not None:
            traj_blocks = []
            for idx, tr in enumerate(naive_trajectories, start=1):
                status = "SUCCESS" if tr.success >= 0.5 else "FAIL"
                traj_blocks.append(
                    f"--- Sample Trajectory {idx} ({status}, reward={tr.reward:.2f}) ---\n"
                    f"{tr.format_transcript(max_chars=1200)}"
                )
            sections.append("Sampled Trajectories:\n" + "\n".join(traj_blocks))
        else:
            if contrastive_pairs:
                pair_blocks = []
                for idx, (pos, neg) in enumerate(contrastive_pairs, start=1):
                    pair_blocks.append(
                        f"--- Contrastive Pair {idx} (uid={pos.uid}, success_novelty_nll={pos.mean_nll:.3f}) ---\n"
                        f"[SUCCESSFUL TRAJECTORY | reward={pos.reward:.2f}]\n"
                        f"{pos.format_transcript(max_chars=1200)}\n"
                        f"[FAILED TRAJECTORY | reward={neg.reward:.2f}]\n"
                        f"{neg.format_transcript(max_chars=1200)}"
                    )
                sections.append("High-Novelty Contrastive Pairs:\n" + "\n".join(pair_blocks))

            if persistent_failures:
                fail_blocks = []
                for idx, tr in enumerate(persistent_failures, start=1):
                    fail_blocks.append(
                        f"--- Persistent 0/G Failure {idx} (uid={tr.uid}, reward={tr.reward:.2f}) ---\n"
                        f"{tr.format_transcript(max_chars=1000)}"
                    )
                sections.append("Persistent All-Fail Tasks:\n" + "\n".join(fail_blocks))

        sections.append(
            f"Propose up to {max_candidates} high-leverage new rule(s) in "
            f'JSON format {{"rules": [...]}} targeting the exact decision forks above.'
        )
        return system_prompt, "\n\n".join(sections)

    def __call__(
        self,
        category: str,
        existing_rules: Sequence[str],
        contrastive_pairs: Sequence[Tuple[TrajectoryRecord, TrajectoryRecord]],
        persistent_failures: Sequence[TrajectoryRecord],
        max_candidates: int = 2,
        min_rule_words: int = 18,
        max_rule_words: int = 80,
        naive_trajectories: Optional[Sequence[TrajectoryRecord]] = None,
    ) -> List[str]:
        if not self.api_base:
            raise ValueError("LocalOpenAISummarizer requires a non-empty api_base URL.")

        system_prompt, user_prompt = self.build_contrastive_prompt(
            category=category,
            existing_rules=existing_rules,
            contrastive_pairs=contrastive_pairs,
            persistent_failures=persistent_failures,
            max_candidates=max_candidates,
            min_rule_words=min_rule_words,
            max_rule_words=max_rule_words,
            naive_trajectories=naive_trajectories,
        )

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        body = json.dumps(payload).encode("utf-8")
        url = f"{self.api_base}/chat/completions"
        req = urllib.request.Request(
            url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                resp_data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Summarizer request to {url} failed: {exc}") from exc

        choices = resp_data.get("choices") or []
        if not choices:
            return []
        content = choices[0].get("message", {}).get("content", "")
        raw_rules = parse_candidate_rules(content)
        return filter_and_deduplicate_rules(
            candidates=raw_rules,
            existing_rules=existing_rules,
            min_words=min_rule_words,
            max_words=max_words_guard(min_rule_words, max_rule_words),
        )[:max_candidates]


def max_words_guard(min_words: int, max_words: int) -> int:
    return max(min_words, max_words)


def _extract_delta_rsi(score_result: Union[float, int, Dict[str, Any]]) -> float:
    if isinstance(score_result, dict):
        return float(score_result["delta_rsi"])
    return float(score_result)


def _invoke_summarizer(
    summarizer: Callable[..., Any],
    *,
    category: str,
    existing_rules: List[str],
    contrastive_pairs: List[Tuple[TrajectoryRecord, TrajectoryRecord]],
    persistent_failures: List[TrajectoryRecord],
    max_candidates: int,
    min_rule_words: int,
    max_rule_words: int,
    naive_trajectories: Optional[List[TrajectoryRecord]] = None,
) -> List[str]:
    """Call either ``LocalOpenAISummarizer`` or a lightweight custom callable cleanly."""
    all_kwargs: Dict[str, Any] = {
        "category": category,
        "existing_rules": existing_rules,
        "contrastive_pairs": contrastive_pairs,
        "persistent_failures": persistent_failures,
        "max_candidates": max_candidates,
        "min_rule_words": min_rule_words,
        "max_rule_words": max_rule_words,
        "naive_trajectories": naive_trajectories,
    }
    try:
        sig = inspect.signature(summarizer)
    except (TypeError, ValueError):
        return list(summarizer(**all_kwargs) or [])

    params = sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if has_var_kw:
        return list(summarizer(**all_kwargs) or [])

    filtered_kwargs = {k: v for k, v in all_kwargs.items() if k in params}
    if len(filtered_kwargs) == len(
        [
            p
            for p in params.values()
            if p.default is inspect.Parameter.empty
            and p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        ]
    ) or filtered_kwargs:
        # Check whether all required args are covered by filtered_kwargs
        required = [
            name
            for name, p in params.items()
            if p.default is inspect.Parameter.empty
            and p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        ]
        if all(r in filtered_kwargs for r in required):
            return list(summarizer(**filtered_kwargs) or [])

    # Positional fallback for custom lambdas like lambda cat, rules, pairs, fails: [...]
    ordered_pos = [
        category,
        existing_rules,
        contrastive_pairs,
        persistent_failures,
        max_candidates,
        min_rule_words,
        max_rule_words,
        naive_trajectories,
    ]
    pos_count = sum(
        1
        for p in params.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    )
    return list(summarizer(*ordered_pos[:pos_count]) or [])


class EPRSIEvolver:
    """Outer-loop EP-RSI skill bank evolver with Delta_RSI admission and LOO pruning."""

    def __init__(
        self,
        config: Optional[EPRSIConfig] = None,
        summarizer: Optional[Callable[..., List[str]]] = None,
        buffer: Optional[RollingTrajectoryBuffer] = None,
        seed: Optional[int] = None,
    ):
        self.config = config if config is not None else EPRSIConfig()
        self.buffer = (
            buffer
            if buffer is not None
            else RollingTrajectoryBuffer(window_steps=self.config.window_steps, seed=seed)
        )
        if summarizer is not None:
            self.summarizer: Optional[Callable[..., List[str]]] = summarizer
        elif self.config.summarizer_api_base:
            self.summarizer = LocalOpenAISummarizer(
                api_base=self.config.summarizer_api_base,
                model=self.config.summarizer_model,
                api_key=self.config.summarizer_api_key,
                timeout=self.config.summarizer_timeout,
            )
        else:
            self.summarizer = None

    def add_step_batch(self, *args: Any, **kwargs: Any) -> int:
        """Convenience pass-through to ``self.buffer.add_step_batch``."""
        return self.buffer.add_step_batch(*args, **kwargs)

    def should_evolve(self, global_step: int) -> bool:
        """Return True on scheduled evolution steps (e.g. 30, 60, 90, 120)."""
        return (
            self.config.evolve_freq > 0
            and global_step > 0
            and (global_step % self.config.evolve_freq == 0)
        )

    @staticmethod
    def _compute_skill_bank_stats(skill_provider: Any) -> Tuple[int, float]:
        """Compute ``(total_rules, mean_rule_words)`` across task categories."""
        contents: Dict[str, str] = getattr(skill_provider, "skill_contents", {})
        task_keys = [k for k in contents.keys() if k != "general_skills"]
        if not task_keys:
            task_keys = list(contents.keys())

        word_counts: List[int] = []
        for key in task_keys:
            _, rules = parse_numbered_rules(contents[key])
            for r in rules:
                word_counts.append(count_words(r))

        total_rules = len(word_counts)
        mean_words = float(sum(word_counts) / total_rules) if total_rules > 0 else 0.0
        return total_rules, mean_words

    def evolve(
        self,
        global_step: int,
        skill_provider: Any,
        score_candidate_fn: Optional[Callable[..., Union[float, Dict[str, Any]]]] = None,
        snapshot_dir: Optional[str] = None,
    ) -> Dict[str, float]:
        """Run one outer-loop skill evolution cycle and update ``skill_provider`` in-place.

        Args:
            global_step: Current training step.
            skill_provider: ``SkillProvider`` instance whose ``skill_contents`` dict is
                updated in-place.
            score_candidate_fn: Callable
                ``(category, candidate_skill_text, base_skill_text, pos_trajs, neg_trajs) -> float | dict``
                returning ``delta_rsi`` (required when ``config.naive_mode`` is False).
            snapshot_dir: Optional directory where ``skills_step_{global_step}.json`` is saved.

        Returns:
            Dictionary of scalar evolution metrics for logging.
        """
        num_candidates = 0
        num_admitted = 0
        num_pruned = 0
        all_delta_rsis: List[float] = []
        any_changed = False
        events: List[Dict[str, Any]] = []

        if self.summarizer is None:
            logger.warning("EPRSIEvolver.evolve called with no summarizer configured; skipping.")
            total_rules, mean_words = self._compute_skill_bank_stats(skill_provider)
            return {
                "rsi/evolved": 0.0,
                "rsi/num_candidates": 0.0,
                "rsi/num_admitted": 0.0,
                "rsi/num_pruned": 0.0,
                "rsi/mean_rule_words": mean_words,
                "rsi/mean_delta_rsi": 0.0,
                "rsi/total_rules": float(total_rules),
            }

        if not self.config.naive_mode and score_candidate_fn is None:
            raise ValueError("score_candidate_fn is required when naive_mode=False.")

        skill_contents: Dict[str, str] = skill_provider.skill_contents
        task_to_skill: Dict[str, str] = getattr(skill_provider, "task_to_skill", {})

        for category in self.buffer.categories():
            skill_key = category if category in skill_contents else task_to_skill.get(category)
            if not skill_key or skill_key == "general_skills" or skill_key not in skill_contents:
                continue

            current_text = skill_contents[skill_key]
            header, existing_rules = parse_numbered_rules(current_text)

            if self.config.naive_mode:
                contrastive_pairs = self.buffer.select_contrastive_pairs(
                    category,
                    max_pairs=self.config.max_contrastive_pairs,
                    random_order=True,
                )
                persistent_failures = self.buffer.select_persistent_failures(
                    category,
                    max_failures=self.config.max_failure_samples,
                    random_order=True,
                )
                naive_trajs = self.buffer.select_random_trajectories(
                    category,
                    max_samples=2 * self.config.max_contrastive_pairs + self.config.max_failure_samples,
                )
                if not naive_trajs:
                    continue
            else:
                contrastive_pairs = self.buffer.select_contrastive_pairs(
                    category,
                    max_pairs=self.config.max_contrastive_pairs,
                    random_order=False,
                )
                persistent_failures = self.buffer.select_persistent_failures(
                    category,
                    max_failures=self.config.max_failure_samples,
                    random_order=False,
                )
                naive_trajs = None
                if not contrastive_pairs and not persistent_failures:
                    continue

            try:
                raw_candidates = _invoke_summarizer(
                    self.summarizer,
                    category=category,
                    existing_rules=existing_rules,
                    contrastive_pairs=contrastive_pairs,
                    persistent_failures=persistent_failures,
                    max_candidates=self.config.max_candidates_per_category,
                    min_rule_words=self.config.min_rule_words,
                    max_rule_words=self.config.max_rule_words,
                    naive_trajectories=naive_trajs,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("EP-RSI summarizer failed for category=%s: %s", category, exc)
                continue

            candidates = filter_and_deduplicate_rules(
                candidates=raw_candidates,
                existing_rules=existing_rules,
                min_words=self.config.min_rule_words,
                max_words=self.config.max_rule_words,
            )[: self.config.max_candidates_per_category]

            num_candidates += len(candidates)
            if not candidates:
                continue

            working_rules = list(existing_rules)
            cat_admitted: List[Dict[str, Any]] = []
            cat_rejected: List[Dict[str, Any]] = []
            cat_pruned: List[Dict[str, Any]] = []

            # Preserve initial capacity for large shared banks (e.g. general_skills has 15 rules).
            category_cap = max(self.config.max_rules_per_category, len(existing_rules))

            if self.config.naive_mode:
                for cand in candidates:
                    working_rules.append(cand)
                    num_admitted += 1
                    cat_admitted.append({"rule": cand, "delta_rsi": None})
                while len(working_rules) > category_cap:
                    removed = working_rules.pop(0)
                    num_pruned += 1
                    cat_pruned.append({"rule": removed, "marginal_delta_rsi": None})
            else:
                pos_trajs, neg_trajs = self.buffer.get_validation_holdout(category)
                if not pos_trajs and not neg_trajs:
                    continue

                assert score_candidate_fn is not None
                for cand in candidates:
                    base_text = format_numbered_rules(header, working_rules)
                    cand_text = format_numbered_rules(header, working_rules + [cand])
                    delta_rsi = _extract_delta_rsi(
                        score_candidate_fn(category, cand_text, base_text, pos_trajs, neg_trajs)
                    )
                    all_delta_rsis.append(delta_rsi)
                    if delta_rsi >= self.config.min_admission_gain:
                        working_rules.append(cand)
                        num_admitted += 1
                        cat_admitted.append({"rule": cand, "delta_rsi": delta_rsi})
                    else:
                        cat_rejected.append({"rule": cand, "delta_rsi": delta_rsi})

                # Leave-one-out marginal Delta_RSI pruning when exceeding category_cap
                if cat_admitted:
                    while len(working_rules) > category_cap:
                        full_text = format_numbered_rules(header, working_rules)
                        loo_scores: List[Tuple[float, int]] = []
                        for idx in range(len(working_rules)):
                            minus_rules = [r for j, r in enumerate(working_rules) if j != idx]
                            minus_text = format_numbered_rules(header, minus_rules)
                            marginal = _extract_delta_rsi(
                                score_candidate_fn(category, full_text, minus_text, pos_trajs, neg_trajs)
                            )
                            loo_scores.append((marginal, idx))
                        # Prune lowest marginal-gain rule (tie-break: oldest index first)
                        min_marginal, prune_idx = min(loo_scores, key=lambda pair: (pair[0], pair[1]))
                        removed = working_rules.pop(prune_idx)
                        num_pruned += 1
                        cat_pruned.append({"rule": removed, "marginal_delta_rsi": min_marginal})

            new_text = format_numbered_rules(header, working_rules)
            if new_text != current_text:
                skill_contents[skill_key] = new_text
                any_changed = True

            events.append(
                {
                    "category": category,
                    "skill_key": skill_key,
                    "num_rules_before": len(existing_rules),
                    "num_rules_after": len(working_rules),
                    "admitted": cat_admitted,
                    "rejected": cat_rejected,
                    "pruned": cat_pruned,
                }
            )

        # Keep SkillProvider._all_skills_text in sync if skill_all=True
        if any_changed and getattr(skill_provider, "skill_all", False) and hasattr(
            skill_provider, "_build_all_skills_text"
        ):
            skill_provider._all_skills_text = skill_provider._build_all_skills_text()

        total_rules, mean_words = self._compute_skill_bank_stats(skill_provider)
        mean_delta_rsi = (
            float(sum(all_delta_rsis) / len(all_delta_rsis)) if all_delta_rsis else 0.0
        )

        metrics = {
            "rsi/evolved": 1.0 if any_changed else 0.0,
            "rsi/num_candidates": float(num_candidates),
            "rsi/num_admitted": float(num_admitted),
            "rsi/num_pruned": float(num_pruned),
            "rsi/mean_rule_words": mean_words,
            "rsi/mean_delta_rsi": mean_delta_rsi,
            "rsi/total_rules": float(total_rules),
        }

        if snapshot_dir:
            os.makedirs(snapshot_dir, exist_ok=True)
            snapshot_path = os.path.join(snapshot_dir, f"skills_step_{global_step}.json")
            snapshot_payload = {
                "global_step": int(global_step),
                "naive_mode": bool(self.config.naive_mode),
                "skill_contents": dict(skill_contents),
                "metrics": metrics,
                "events": events,
            }
            with open(snapshot_path, "w", encoding="utf-8") as f:
                json.dump(snapshot_payload, f, indent=2, ensure_ascii=False)

        return metrics
