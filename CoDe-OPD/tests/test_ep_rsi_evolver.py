"""Comprehensive unit tests for the EP-RSI outer-loop skill evolution module."""

from __future__ import annotations

import importlib.util
import io
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple
from unittest.mock import patch

import torch

# Ensure repository root is importable when invoked directly via `python3 tests/test_ep_rsi_evolver.py`
_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def _load_module_direct(module_name: str, file_path: str):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


try:
    from verl.trainer.ppo.ep_rsi_evolver import (
        EPRSIConfig,
        EPRSIEvolver,
        LocalOpenAISummarizer,
        RollingTrajectoryBuffer,
        TrajectoryRecord,
        compute_exploration_weighted_contrastive_gain,
        count_words,
        filter_and_deduplicate_rules,
        format_numbered_rules,
        parse_candidate_rules,
        parse_numbered_rules,
    )
    from verl.trainer.ppo.rlsd_utils import SkillProvider
except ModuleNotFoundError:
    # Lightweight environment without full verl top-level deps (e.g., pandas/ray):
    # load the decoupled modules directly by path so tests run with just torch + stdlib.
    _ep_mod = _load_module_direct(
        "ep_rsi_evolver",
        os.path.join(_REPO_ROOT, "verl", "trainer", "ppo", "ep_rsi_evolver.py"),
    )
    _rlsd_mod = _load_module_direct(
        "rlsd_utils",
        os.path.join(_REPO_ROOT, "verl", "trainer", "ppo", "rlsd_utils.py"),
    )
    EPRSIConfig = _ep_mod.EPRSIConfig
    EPRSIEvolver = _ep_mod.EPRSIEvolver
    LocalOpenAISummarizer = _ep_mod.LocalOpenAISummarizer
    RollingTrajectoryBuffer = _ep_mod.RollingTrajectoryBuffer
    TrajectoryRecord = _ep_mod.TrajectoryRecord
    compute_exploration_weighted_contrastive_gain = _ep_mod.compute_exploration_weighted_contrastive_gain
    count_words = _ep_mod.count_words
    filter_and_deduplicate_rules = _ep_mod.filter_and_deduplicate_rules
    format_numbered_rules = _ep_mod.format_numbered_rules
    parse_candidate_rules = _ep_mod.parse_candidate_rules
    parse_numbered_rules = _ep_mod.parse_numbered_rules
    SkillProvider = _rlsd_mod.SkillProvider


SKILLS_DIR = os.path.join(_REPO_ROOT, "skills", "webshop")


def test_parse_and_format_roundtrip_real_webshop_skills():
    """Roundtrip parse/format must preserve real skills/webshop/*.md 100% identically."""
    acc_path = os.path.join(SKILLS_DIR, "accessories.md")
    with open(acc_path, "r", encoding="utf-8") as f:
        raw_acc = f.read().strip()

    header, rules = parse_numbered_rules(raw_acc)
    assert header == "### TASK: accessories ###\n\nFor this accessories shopping task, apply these specific strategies:"
    assert len(rules) == 5
    assert rules[0].startswith("Constraint-Packed Search:")
    assert rules[-1].startswith("Fallback to Next Result:")
    assert format_numbered_rules(header, rules) == raw_acc

    # Verify roundtrip across every webshop skill markdown file
    provider = SkillProvider(SKILLS_DIR)
    for skill_name, original_md in provider.skill_contents.items():
        h, r = parse_numbered_rules(original_md)
        assert len(r) >= 5, f"Expected >=5 rules in {skill_name}, got {len(r)}"
        rebuilt = format_numbered_rules(h, r)
        assert rebuilt == original_md, f"Roundtrip mismatch for {skill_name}"

    # Verify formatting strips accidental leading numbering from candidate rules
    with_extra = format_numbered_rules(header, rules + ["99. Extra Strategy: Check strap length carefully."])
    _, parsed_extra = parse_numbered_rules(with_extra)
    assert len(parsed_extra) == 6
    assert parsed_extra[-1] == "Extra Strategy: Check strap length carefully."


def test_filter_and_deduplicate_rules():
    """Word count bounds and token-overlap deduplication must filter short/long/duplicate rules."""
    with open(os.path.join(SKILLS_DIR, "accessories.md"), "r", encoding="utf-8") as f:
        _, existing = parse_numbered_rules(f.read().strip())

    # Near-duplicate paraphrase of rule 2 (Explicit Variant Selection)
    near_dup = (
        "Explicit Variant Check: Always click and visibly confirm the exact color, size, or pattern "
        "variant on the product page instead of assuming the default matches the user request immediately."
    )
    too_short = "Check price before clicking buy now."
    too_long = " ".join(["constraint"] * 95)
    distinct_valid = (
        "Strap Material Verification: When the shopper specifies vegan leather or waterproof nylon for a bag, "
        "avoid relying on thumbnail colors alone; instead open Features and confirm the exact lining and exterior fabric."
    )

    kept = filter_and_deduplicate_rules(
        candidates=[near_dup, too_short, too_long, distinct_valid, distinct_valid],
        existing_rules=existing,
        min_words=18,
        max_words=80,
    )
    assert kept == [distinct_valid], f"Unexpected filtered candidates: {kept}"


def test_rolling_buffer_grouping_novelty_contrastive_and_failures():
    """Buffer must group shuffled multi-turn rows, rank contrastive pairs by novelty, find 0/G failures, and prune old steps."""
    buf = RollingTrajectoryBuffer(window_steps=30, seed=0)

    # Step 10: will later be evicted when step 45 arrives (45 - 30 = 15 > 10)
    buf.add_step_batch(
        step=10,
        uids=["uid_old"],
        traj_uids=["traj_old"],
        turn_steps=[0],
        categories=["accessories"],
        texts_or_actions=["search[old bag]"],
        observations=["Find an old bag"],
        successes=[1.0],
        rewards=[1.0],
        old_log_probs=torch.tensor([[-0.5, -0.5]]),
        response_masks=torch.tensor([[1.0, 1.0]]),
    )
    assert len(buf) == 1

    # Step 25: multi-turn shuffled rows across:
    # - uid_A (accessories): high-novelty success (mean_nll=2.0) + failure (mean_nll=0.2)
    # - uid_B (accessories): low-novelty success (mean_nll=0.3) + failure (mean_nll=0.4)
    # - uid_C (accessories): 0/2 persistent failure group (both fail)
    # - uid_D (accessories): 2/2 all-success group (neither contrastive nor 0/G failure)
    rows = [
        # uid_A success split across 2 turns, inserted out of turn order!
        ("uid_A", "traj_A_pos", 1, "accessories", "click[buy now]", "product page", 1.0, 1.0, [-3.0, -1.0, -99.0], [1.0, 1.0, 0.0]),
        ("uid_A", "traj_A_pos", 0, "accessories", "search[blue leather wallet]", "home page", 0.0, 0.0, [-2.0, -2.0, -99.0], [1.0, 1.0, 0.0]),
        # uid_A failure (confident mistake: mean_nll = 0.2)
        ("uid_A", "traj_A_neg", 0, "accessories", "search[wallet]", "home page", 0.0, 0.1, [-0.2, -0.2, 0.0], [1.0, 1.0, 0.0]),
        # uid_B success (low novelty: mean_nll = 0.3)
        ("uid_B", "traj_B_pos", 0, "accessories", "search[black belt]", "home page", 1.0, 1.0, [-0.3, -0.3, 0.0], [1.0, 1.0, 0.0]),
        # uid_B failure
        ("uid_B", "traj_B_neg", 0, "accessories", "search[belt]", "home page", 0.0, 0.2, [-0.4, -0.4, 0.0], [1.0, 1.0, 0.0]),
        # uid_C persistent 0/2 failure group
        ("uid_C", "traj_C_f1", 0, "accessories", "search[polarized sunglasses]", "home page", 0.0, 0.0, [-0.15, -0.15, 0.0], [1.0, 1.0, 0.0]),
        ("uid_C", "traj_C_f2", 0, "accessories", "search[sunglasses uv]", "home page", 0.0, 0.25, [-0.8, -0.8, 0.0], [1.0, 1.0, 0.0]),
        # uid_D all-success group (should not appear in contrastive pairs or 0/G failures)
        ("uid_D", "traj_D_p1", 0, "accessories", "search[wool scarf]", "home page", 1.0, 1.0, [-0.5, -0.5, 0.0], [1.0, 1.0, 0.0]),
    ]

    added = buf.add_step_batch(
        step=25,
        uids=[r[0] for r in rows],
        traj_uids=[r[1] for r in rows],
        turn_steps=[r[2] for r in rows],
        categories=[r[3] for r in rows],
        texts_or_actions=[r[4] for r in rows],
        observations=[r[5] for r in rows],
        successes=[r[6] for r in rows],
        rewards=[r[7] for r in rows],
        old_log_probs=torch.tensor([r[8] for r in rows], dtype=torch.float32),
        response_masks=torch.tensor([r[9] for r in rows], dtype=torch.float32),
    )
    assert added == 7

    # Check traj_A_pos turn sorting and exact mean_nll = (2 + 2 + 3 + 1) / 4 = 2.0
    traj_a_pos = next(r for r in buf.records if r.traj_uid == "traj_A_pos")
    assert traj_a_pos.turn_steps == [0, 1]
    assert traj_a_pos.actions == ["search[blue leather wallet]", "click[buy now]"]
    assert traj_a_pos.success == 1.0
    assert traj_a_pos.reward == 1.0
    assert math.isclose(traj_a_pos.mean_nll, 2.0, rel_tol=1e-5)

    # Contrastive pairs ranked by positive trajectory mean_nll descending: uid_A (2.0) before uid_B (0.3)
    pairs = buf.select_contrastive_pairs("accessories", max_pairs=3)
    assert len(pairs) == 2
    assert pairs[0][0].uid == "uid_A" and pairs[0][1].uid == "uid_A"
    assert pairs[1][0].uid == "uid_B" and pairs[1][1].uid == "uid_B"
    assert pairs[0][0].mean_nll > pairs[1][0].mean_nll

    # Persistent 0/G failures: ONLY uid_C
    failures = buf.select_persistent_failures("accessories", max_failures=3)
    assert len(failures) == 1
    assert failures[0].uid == "uid_C"
    assert failures[0].success < 0.5

    # Validation holdout returns positives and negatives
    pos_hold, neg_hold = buf.get_validation_holdout("accessories", max_pos=8, max_neg=8)
    assert len(pos_hold) == 4  # traj_old + traj_A_pos + traj_B_pos + traj_D_p1
    assert len(neg_hold) == 4  # traj_A_neg + traj_B_neg + traj_C_f1 + traj_C_f2

    # Step 45 prunes step 10 (< 45 - 30 = 15) while keeping step 25
    buf.add_step_batch(
        step=45,
        uids=["uid_E"],
        traj_uids=["traj_E"],
        turn_steps=[0],
        categories=["apparel"],
        texts_or_actions=["search[cotton jacket]"],
        observations=["Find a cotton jacket"],
        successes=[1.0],
        rewards=[1.0],
        old_log_probs=torch.tensor([[-1.0]]),
        response_masks=torch.tensor([[1.0]]),
    )
    assert all(r.traj_uid != "traj_old" for r in buf.records)
    assert any(r.traj_uid == "traj_A_pos" for r in buf.records)


def test_delta_rsi_exact_behaviors_and_empty_safety():
    """Verify exact Delta_RSI behavior on boilerplate, error-reinforcing, fork-helping, and empty inputs."""
    # Empty / None tensor safety (zero NaNs)
    empty_res = compute_exploration_weighted_contrastive_gain(
        pos_cand_lp=torch.empty(0),
        pos_base_lp=torch.empty(0),
        pos_old_lp=torch.empty(0),
        pos_mask=torch.empty(0),
        neg_cand_lp=None,
        neg_base_lp=None,
        neg_mask=None,
        beta=1.0,
    )
    assert all(math.isfinite(v) for v in empty_res.values())
    assert empty_res["delta_rsi"] == 0.0

    # Shared positive trajectory tokens:
    # 8 boilerplate tokens (p_old = 0.98) + 2 critical decision-fork tokens (p_old = 0.15) + 2 padding tokens
    lp_boil = math.log(0.98)
    lp_fork = math.log(0.15)
    pos_old_lp = torch.tensor([[lp_boil] * 8 + [lp_fork] * 2 + [0.0, 0.0]], dtype=torch.float32)
    pos_mask = torch.tensor([[1.0] * 10 + [0.0, 0.0]], dtype=torch.float32)
    pos_base_lp = pos_old_lp.clone()

    neg_base_lp = torch.tensor([[-0.7, -0.8, -0.6, -0.5, 0.0]], dtype=torch.float32)
    neg_mask = torch.tensor([[1.0, 1.0, 1.0, 1.0, 0.0]], dtype=torch.float32)

    # (a) Boilerplate rule: boosts ONLY p_old=0.98 tokens slightly (0.98 -> 0.995, delta_lp ~ +0.015),
    #     and does NOT help low-prob fork tokens. Because w(0.98)=0.02 vs w(0.15)=0.85, Delta_RSI is tiny (< 0.005).
    pos_cand_boil = pos_base_lp.clone()
    pos_cand_boil[0, :8] += math.log(0.995) - math.log(0.98)
    neg_cand_boil = neg_base_lp.clone()
    res_boil = compute_exploration_weighted_contrastive_gain(
        pos_cand_lp=pos_cand_boil,
        pos_base_lp=pos_base_lp,
        pos_old_lp=pos_old_lp,
        pos_mask=pos_mask,
        neg_cand_lp=neg_cand_boil,
        neg_base_lp=neg_base_lp,
        neg_mask=neg_mask,
        beta=1.0,
    )
    assert 0.0 < res_boil["delta_rsi"] < 0.005, f"Boilerplate rule gain too high: {res_boil}"

    # (b) Error-reinforcing rule: slightly helps pos (+0.05) but strongly boosts neg actions (+0.35) -> negative Delta_RSI
    pos_cand_err = pos_base_lp.clone()
    pos_cand_err[0, 8:10] += 0.05
    neg_cand_err = neg_base_lp.clone()
    neg_cand_err[0, :4] += 0.35
    res_err = compute_exploration_weighted_contrastive_gain(
        pos_cand_lp=pos_cand_err,
        pos_base_lp=pos_base_lp,
        pos_old_lp=pos_old_lp,
        pos_mask=pos_mask,
        neg_cand_lp=neg_cand_err,
        neg_base_lp=neg_base_lp,
        neg_mask=neg_mask,
        beta=1.0,
    )
    assert res_err["neg_penalty"] > 0.3
    assert res_err["delta_rsi"] < 0.0, f"Error-reinforcing rule must be negative: {res_err}"

    # (c) Genuine low-prob fork-helping rule: strongly boosts p_old=0.15 fork tokens (+0.50) without boosting neg
    pos_cand_good = pos_base_lp.clone()
    pos_cand_good[0, 8:10] += 0.50
    neg_cand_good = neg_base_lp.clone()
    neg_cand_good[0, :4] -= 0.10  # reduces probability of bad actions (clamped at 0 in neg_penalty)
    res_good = compute_exploration_weighted_contrastive_gain(
        pos_cand_lp=pos_cand_good,
        pos_base_lp=pos_base_lp,
        pos_old_lp=pos_old_lp,
        pos_mask=pos_mask,
        neg_cand_lp=neg_cand_good,
        neg_base_lp=neg_base_lp,
        neg_mask=neg_mask,
        beta=1.0,
    )
    assert res_good["neg_penalty"] == 0.0
    assert res_good["delta_rsi"] > 0.40, f"Fork-helping rule should have high positive gain: {res_good}"
    assert res_good["delta_rsi"] > 100.0 * res_boil["delta_rsi"]


def test_mastered_old_rule_pruning_via_leave_one_out_delta_rsi():
    """(d) When max_rules_per_category is exceeded, a mastered old rule (p_old -> 0.99) is pruned via LOO Delta_RSI."""
    header = "### TASK: accessories ###\n\nFor this accessories shopping task, apply these specific strategies:"
    # 6 existing rules: rule_0 is already mastered (p_old=0.99); rules 1..5 cover unmastered forks (p_old=0.20)
    rule_0_mastered = (
        "Mastered Basic Search: When starting any bag search on the homepage, avoid leaving the search bar empty; "
        "instead type the basic accessory noun before clicking search."
    )
    unmastered_rules = [
        f"Unmastered Fork Rule {i}: When choosing variant {i} on an ambiguous accessory listing, avoid skipping "
        f"swatch verification; instead inspect attribute panel {i} before clicking add to cart."
        for i in range(1, 6)
    ]
    new_fork_rule = (
        "Buckle Finish Audit: When the request asks for brushed brass hardware on a belt or wallet, avoid trusting "
        "zoomed-out thumbnails; instead open Description to confirm metallic finish before purchase."
    )
    initial_rules = [rule_0_mastered] + unmastered_rules

    class _DummyProvider:
        def __init__(self, text: str):
            self.skill_contents = {"accessories": text}

    provider = _DummyProvider(format_numbered_rules(header, initial_rules))

    cfg = EPRSIConfig(
        evolve_freq=30,
        max_rules_per_category=6,
        max_candidates_per_category=1,
        min_admission_gain=0.005,
        novelty_beta=1.0,
    )

    def mock_summarizer(category, existing_rules, contrastive_pairs, persistent_failures):
        return [new_fork_rule]

    evolver = EPRSIEvolver(config=cfg, summarizer=mock_summarizer, seed=42)
    evolver.add_step_batch(
        step=30,
        uids=["u1", "u1"],
        traj_uids=["t_pos", "t_neg"],
        turn_steps=[0, 0],
        categories=["accessories", "accessories"],
        texts_or_actions=["click[description]", "click[buy now]"],
        observations=["product page", "product page"],
        successes=[1.0, 0.0],
        rewards=[1.0, 0.0],
        old_log_probs=torch.tensor([[-1.5, -1.5], [-0.3, -0.3]]),
        response_masks=torch.tensor([[1.0, 1.0], [1.0, 1.0]]),
    )

    # Synthetic token-level scoring model backed directly by compute_exploration_weighted_contrastive_gain:
    # Token 0: mastered token (p_old = 0.99), boosted slightly ONLY by rule_0_mastered
    # Tokens 1..5: unmastered fork tokens (p_old = 0.20), each boosted +0.45 by unmastered_rules[i-1]
    # Token 6: new unmastered fork token (p_old = 0.15), boosted +0.55 by new_fork_rule
    pos_old_lp = torch.tensor(
        [[math.log(0.99)] + [math.log(0.20)] * 5 + [math.log(0.15)]],
        dtype=torch.float32,
    )
    pos_mask = torch.ones_like(pos_old_lp)
    neg_lp = torch.tensor([[-0.5, -0.5]], dtype=torch.float32)
    neg_mask = torch.ones_like(neg_lp)

    def _skill_to_pos_lp(skill_text: str) -> torch.Tensor:
        lp = pos_old_lp.clone()
        if "Mastered Basic Search" in skill_text:
            lp[0, 0] += math.log(0.998) - math.log(0.99)
        for i in range(1, 6):
            if f"Unmastered Fork Rule {i}" in skill_text:
                lp[0, i] += 0.45
        if "Buckle Finish Audit" in skill_text:
            lp[0, 6] += 0.55
        return lp

    def score_candidate_fn(category, cand_text, base_text, pos_trajs, neg_trajs):
        return compute_exploration_weighted_contrastive_gain(
            pos_cand_lp=_skill_to_pos_lp(cand_text),
            pos_base_lp=_skill_to_pos_lp(base_text),
            pos_old_lp=pos_old_lp,
            pos_mask=pos_mask,
            neg_cand_lp=neg_lp,
            neg_base_lp=neg_lp,
            neg_mask=neg_mask,
            beta=cfg.novelty_beta,
        )

    metrics = evolver.evolve(
        global_step=30,
        skill_provider=provider,
        score_candidate_fn=score_candidate_fn,
    )

    _, final_rules = parse_numbered_rules(provider.skill_contents["accessories"])
    assert len(final_rules) == 6
    assert rule_0_mastered not in final_rules, "Mastered old rule (p_old=0.99) should have been pruned!"
    assert new_fork_rule in final_rules, "New fork-helping rule should have been admitted and retained!"
    for r in unmastered_rules:
        assert r in final_rules
    assert metrics["rsi/evolved"] == 1.0
    assert metrics["rsi/num_admitted"] == 1.0
    assert metrics["rsi/num_pruned"] == 1.0
    assert metrics["rsi/total_rules"] == 6.0


def test_e2e_evolver_with_real_skill_provider_and_snapshot():
    """End-to-end EPRSIEvolver.evolve updates real SkillProvider in-place and writes skills_step_30.json."""
    provider = SkillProvider(SKILLS_DIR, skill_all=True)
    orig_header, orig_rules = parse_numbered_rules(provider.skill_contents["accessories"])
    assert len(orig_rules) == 5

    cfg = EPRSIConfig(
        evolve_freq=30,
        window_steps=30,
        max_rules_per_category=6,
        max_candidates_per_category=2,
        min_admission_gain=0.005,
    )

    good_rule = (
        "Zipper Closure Check: When a shopper requests a zippered travel wallet or crossbody pouch, "
        "avoid buying magnetic-snap listings based on photos; instead verify zipper closure in Features before checkout."
    )
    boilerplate_rule = (
        "Careful Reading Reminder: When browsing any accessories product listing on the site, avoid rushing "
        "without looking carefully; instead read all text thoughtfully before taking your next action."
    )

    def mock_summarizer(category, existing_rules, contrastive_pairs, persistent_failures):
        assert category == "accessories"
        assert len(contrastive_pairs) == 1
        return [boilerplate_rule, good_rule]

    evolver = EPRSIEvolver(config=cfg, summarizer=mock_summarizer, seed=7)
    assert not evolver.should_evolve(0)
    assert not evolver.should_evolve(29)
    assert evolver.should_evolve(30)
    assert evolver.should_evolve(60)
    assert evolver.should_evolve(90)
    assert evolver.should_evolve(120)

    evolver.add_step_batch(
        step=28,
        uids=["u_acc", "u_acc"],
        traj_uids=["t_acc_pos", "t_acc_neg"],
        turn_steps=[0, 0],
        categories=["accessories", "accessories"],
        texts_or_actions=["click[Features]", "click[Buy Now]"],
        observations=["Crossbody wallet page", "Crossbody wallet page"],
        successes=[1.0, 0.0],
        rewards=[1.0, 0.2],
        old_log_probs=torch.tensor([[-1.8, -1.6], [-0.2, -0.3]]),
        response_masks=torch.tensor([[1.0, 1.0], [1.0, 1.0]]),
    )

    def score_candidate_fn(category, cand_text, base_text, pos_trajs, neg_trajs) -> float:
        assert len(pos_trajs) == 1 and len(neg_trajs) == 1
        if "Zipper Closure Check" in cand_text and "Zipper Closure Check" not in base_text:
            return 0.12
        if "Careful Reading Reminder" in cand_text and "Careful Reading Reminder" not in base_text:
            return 0.0004  # below min_admission_gain=0.005 -> rejected
        return 0.0

    with tempfile.TemporaryDirectory() as tmpdir:
        metrics = evolver.evolve(
            global_step=30,
            skill_provider=provider,
            score_candidate_fn=score_candidate_fn,
            snapshot_dir=tmpdir,
        )

        # Verify in-place SkillProvider update + _all_skills_text sync
        updated_header, updated_rules = parse_numbered_rules(provider.skill_contents["accessories"])
        assert updated_header == orig_header
        assert len(updated_rules) == 6
        assert good_rule in updated_rules
        assert boilerplate_rule not in updated_rules
        assert good_rule in provider.get_privileged_info_from_prompt("I need a blue bag")

        # Verify returned metrics
        expected_keys = {
            "rsi/evolved",
            "rsi/num_candidates",
            "rsi/num_admitted",
            "rsi/num_pruned",
            "rsi/mean_rule_words",
            "rsi/mean_delta_rsi",
            "rsi/total_rules",
        }
        assert set(metrics.keys()) == expected_keys
        assert metrics["rsi/evolved"] == 1.0
        assert metrics["rsi/num_candidates"] == 2.0
        assert metrics["rsi/num_admitted"] == 1.0
        assert metrics["rsi/num_pruned"] == 0.0
        assert math.isclose(metrics["rsi/mean_delta_rsi"], (0.0004 + 0.12) / 2.0, rel_tol=1e-6)
        assert metrics["rsi/mean_rule_words"] > 20.0
        assert metrics["rsi/total_rules"] >= 6.0

        # Verify snapshot JSON
        snap_path = os.path.join(tmpdir, "skills_step_30.json")
        assert os.path.isfile(snap_path)
        with open(snap_path, "r", encoding="utf-8") as f:
            snap = json.load(f)
        assert snap["global_step"] == 30
        assert snap["naive_mode"] is False
        assert good_rule in snap["skill_contents"]["accessories"]
        assert snap["metrics"]["rsi/num_admitted"] == 1.0


def test_naive_mode_ablation_path():
    """In naive_mode=True, random/unranked trajectories are passed and candidates are admitted without a Delta_RSI gate."""
    provider = SkillProvider(SKILLS_DIR)
    orig_header, orig_rules = parse_numbered_rules(provider.skill_contents["accessories"])
    assert len(orig_rules) == 5

    cfg = EPRSIConfig(
        evolve_freq=30,
        max_rules_per_category=6,
        max_candidates_per_category=2,
        naive_mode=True,
    )

    cand_1 = (
        "Naive Rule One: When searching for an accessory on the site, avoid ignoring titles completely; "
        "instead read product titles carefully before selecting any item to inspect."
    )
    cand_2 = (
        "Naive Rule Two: When reviewing product pages for bags or belts, avoid clicking random tabs; "
        "instead verify size measurements and return policy before placing your order."
    )

    received_naive_trajs: List[TrajectoryRecord] = []

    def mock_summarizer(
        category,
        existing_rules,
        contrastive_pairs,
        persistent_failures,
        naive_trajectories=None,
    ):
        assert naive_trajectories is not None and len(naive_trajectories) > 0
        received_naive_trajs.extend(naive_trajectories)
        return [cand_1, cand_2]

    evolver = EPRSIEvolver(config=cfg, summarizer=mock_summarizer, seed=123)
    evolver.add_step_batch(
        step=30,
        uids=["u1", "u2"],
        traj_uids=["t1", "t2"],
        turn_steps=[0, 0],
        categories=["accessories", "accessories"],
        texts_or_actions=["search[bag]", "search[belt]"],
        observations=["obs1", "obs2"],
        successes=[1.0, 0.0],
        rewards=[1.0, 0.0],
        old_log_probs=torch.tensor([[-0.5], [-0.5]]),
        response_masks=torch.tensor([[1.0], [1.0]]),
    )

    # Note: score_candidate_fn=None must work in naive_mode=True!
    metrics = evolver.evolve(global_step=30, skill_provider=provider, score_candidate_fn=None)

    assert len(received_naive_trajs) == 2
    header_after, rules_after = parse_numbered_rules(provider.skill_contents["accessories"])
    assert header_after == orig_header
    # 5 original + 2 admitted = 7 -> FIFO pruned 1 oldest rule -> 6 total
    assert len(rules_after) == 6
    assert orig_rules[0] not in rules_after
    assert cand_1 in rules_after and cand_2 in rules_after
    assert metrics["rsi/evolved"] == 1.0
    assert metrics["rsi/num_candidates"] == 2.0
    assert metrics["rsi/num_admitted"] == 2.0
    assert metrics["rsi/num_pruned"] == 1.0
    assert metrics["rsi/mean_delta_rsi"] == 0.0


def test_local_openai_summarizer_offline_http_mock():
    """LocalOpenAISummarizer must construct OpenAI-compatible payloads and parse JSON/numbered responses."""
    summarizer = LocalOpenAISummarizer(
        api_base="http://127.0.0.1:8000/v1",
        model="Qwen/Qwen2.5-32B-Instruct",
        api_key="EMPTY",
        timeout=15.0,
    )

    pos = TrajectoryRecord(
        step=30,
        uid="u1",
        traj_uid="t_pos",
        category="accessories",
        success=1.0,
        reward=1.0,
        mean_nll=1.75,
        turn_steps=[0, 1],
        observations=["Find waterproof canvas backpack under $40", "Product page"],
        actions=["search[waterproof canvas backpack under 40]", "click[Buy Now]"],
    )
    neg = TrajectoryRecord(
        step=30,
        uid="u1",
        traj_uid="t_neg",
        category="accessories",
        success=0.0,
        reward=0.2,
        mean_nll=0.25,
        turn_steps=[0],
        observations=["Find waterproof canvas backpack under $40"],
        actions=["search[backpack]"],
    )

    mock_rule = (
        "Waterproof Spec Confirmation: When the user requires waterproof canvas luggage or backpacks, "
        "avoid assuming water resistance from product photos; instead open Features and verify waterproof fabric before purchasing."
    )
    fake_api_resp = json.dumps(
        {"choices": [{"message": {"content": json.dumps({"rules": [mock_rule, "Too short rule."]})}}]}
    ).encode("utf-8")

    captured_req = {}

    class _FakeResponse(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def _fake_urlopen(req, timeout=None):
        captured_req["url"] = req.full_url
        captured_req["timeout"] = timeout
        captured_req["auth"] = req.get_header("Authorization")
        captured_req["payload"] = json.loads(req.data.decode("utf-8"))
        return _FakeResponse(fake_api_resp)

    with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
        out = summarizer(
            category="accessories",
            existing_rules=["Existing Rule: Always verify price before buying."],
            contrastive_pairs=[(pos, neg)],
            persistent_failures=[],
            max_candidates=2,
            min_rule_words=18,
            max_rule_words=80,
        )

    assert captured_req["url"] == "http://127.0.0.1:8000/v1/chat/completions"
    assert captured_req["timeout"] == 15.0
    assert captured_req["auth"] == "Bearer EMPTY"
    assert captured_req["payload"]["model"] == "Qwen/Qwen2.5-32B-Instruct"
    assert "Condition" in captured_req["payload"]["messages"][0]["content"] or "When" in captured_req["payload"]["messages"][0]["content"]
    assert out == [mock_rule]

    # Also verify numbered-list fallback parser
    numbered_parsed = parse_candidate_rules("1. First candidate rule body.\n\n2. Second candidate rule body.")
    assert numbered_parsed == ["First candidate rule body.", "Second candidate rule body."]
    assert count_words(mock_rule) >= 18


def run_all_tests():
    tests = [
        test_parse_and_format_roundtrip_real_webshop_skills,
        test_filter_and_deduplicate_rules,
        test_rolling_buffer_grouping_novelty_contrastive_and_failures,
        test_delta_rsi_exact_behaviors_and_empty_safety,
        test_mastered_old_rule_pruning_via_leave_one_out_delta_rsi,
        test_e2e_evolver_with_real_skill_provider_and_snapshot,
        test_naive_mode_ablation_path,
        test_local_openai_summarizer_offline_http_mock,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"\nALL {len(tests)}/{len(tests)} TESTS PASSED.")


if __name__ == "__main__":
    run_all_tests()
