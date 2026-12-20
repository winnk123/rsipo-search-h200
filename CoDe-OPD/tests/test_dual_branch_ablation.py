"""Exhaustive mathematical verification suite for dual-branch entropy projection & norm-match ablations (E01-E10).

Covers all 5 Checklist items from the experimental plan:
  1. Exact Branch Gradient Identity (E02, E03, E04/code, E05, E06, E07, untouched ref-KL & static entropy)
     across mixed PPO/dual-clip/zero-adv/skillsd/sdar regimes and token-mean / seq-mean-token-mean / seq-mean-token-sum.
  2. Sign Invariance (entropy-increasing h^T d >= 0 and zero d == 0 directions remain identically unchanged).
  3. Orthogonality & Safe Degenerate-Token Gating (|h^T P(d)| < 1e-5 when triggered; near-one-hot / uniform
     ||h||^2 <= h_norm2_min cleanly skipped with zero NaN/Inf and exact proj_skip_ratio; 0-valid-token safety).
  4. E06 vs E07 Exact Identity (identical on same-sign a*b >= 0; exact excess
     h^T[P(r)+P(s)] - h^T P(r+s) == max(a,0) + max(b,0) - max(a+b,0) >= 0 on opposite-sign a*b < 0).
  5. E10 (opsd_norm_match) norm equality ||k*s|| == ||P(s)||, k==1 gates, and strict k detachment (no dk/dz),
     plus E08/E09 exact quadrant triggers, Section 5 diagnostics, and cord/recipes.py + cord/launch.py CLI plan tests.
"""

from __future__ import annotations

import contextlib
import importlib.util
import math
import os
import sys
import types
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def _import_cord_modules():
    """Import verl PPO/CoDe modules, falling back to lightweight package shims if ray/pandas/tensordict are absent."""
    try:
        from verl.trainer.ppo import cord_utils, core_algos

        return cord_utils, core_algos
    except ModuleNotFoundError:
        # Lightweight environment (e.g. local macOS with torch + pytest, without ray/pandas/tensordict).
        # Register pure namespace stubs for package parents so we avoid verl/__init__.py -> DataProto -> ray/pandas,
        # while importing the real unmodified source files directly.
        if "tensordict" not in sys.modules:
            td_stub = types.ModuleType("tensordict")
            td_stub.TensorDict = dict
            sys.modules["tensordict"] = td_stub
        if "ray" not in sys.modules:
            sys.modules["ray"] = types.ModuleType("ray")
        if "codetiming" not in sys.modules:
            ct_stub = types.ModuleType("codetiming")
            ct_stub.Timer = object
            sys.modules["codetiming"] = ct_stub
        if "transformers" not in sys.modules and importlib.util.find_spec("transformers") is None:
            tr_stub = types.ModuleType("transformers")
            tr_stub.PreTrainedTokenizer = object
            sys.modules["transformers"] = tr_stub

        pkg_dirs = {
            "verl": os.path.join(_REPO_ROOT, "verl"),
            "verl.utils": os.path.join(_REPO_ROOT, "verl", "utils"),
            "verl.utils.debug": os.path.join(_REPO_ROOT, "verl", "utils", "debug"),
            "verl.trainer": os.path.join(_REPO_ROOT, "verl", "trainer"),
            "verl.trainer.ppo": os.path.join(_REPO_ROOT, "verl", "trainer", "ppo"),
            "verl.workers": os.path.join(_REPO_ROOT, "verl", "workers"),
            "verl.workers.actor": os.path.join(_REPO_ROOT, "verl", "workers", "actor"),
        }
        for name, path in pkg_dirs.items():
            if name not in sys.modules:
                pkg = types.ModuleType(name)
                pkg.__path__ = [path]
                if name == "verl":
                    pkg.DataProto = type("DataProto", (), {})
                if name == "verl.utils.debug":
                    pkg.GPUMemoryLogger = lambda *a, **kw: (lambda fn: fn)
                sys.modules[name] = pkg

        def _load(mod_name: str, rel_path: str):
            spec = importlib.util.spec_from_file_location(mod_name, os.path.join(_REPO_ROOT, rel_path))
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = mod
            spec.loader.exec_module(mod)
            return mod

        _load("verl.utils.torch_functional", os.path.join("verl", "utils", "torch_functional.py"))
        core_algos = _load("verl.trainer.ppo.core_algos", os.path.join("verl", "trainer", "ppo", "core_algos.py"))
        cord_utils = _load("verl.trainer.ppo.cord_utils", os.path.join("verl", "trainer", "ppo", "cord_utils.py"))
        base_actor = _load("verl.workers.actor.base", os.path.join("verl", "workers", "actor", "base.py"))
        sys.modules["verl.workers.actor"].BasePPOActor = base_actor.BasePPOActor
        return cord_utils, core_algos


cord_utils, core_algos = _import_cord_modules()

from cord import launch as cord_launch  # noqa: E402
from cord import recipes as cord_recipes  # noqa: E402

CORD_RECIPES = cord_utils.CORD_RECIPES
DUAL_BRANCH_PROJECTION_MODES = cord_utils.DUAL_BRANCH_PROJECTION_MODES
VALID_PROJECTION_MODES = cord_utils.VALID_PROJECTION_MODES
compute_code_distillation_loss = cord_utils.compute_code_distillation_loss
compute_code_vocab_stats = cord_utils.compute_code_vocab_stats
compute_cord_loss = cord_utils.compute_cord_loss
compute_dual_branch_diagnostics = cord_utils.compute_dual_branch_diagnostics
compute_dual_branch_surrogate_loss = cord_utils.compute_dual_branch_surrogate_loss
compute_grpo_ascent_coeff = cord_utils.compute_grpo_ascent_coeff
compute_opsd_ascent_coeff = cord_utils.compute_opsd_ascent_coeff

agg_loss = core_algos.agg_loss
compute_policy_loss = core_algos.compute_policy_loss
kl_penalty = core_algos.kl_penalty


# ---------------------------------------------------------------------------
# Reference helpers (explicit full-vocab autograd ground truth)
# ---------------------------------------------------------------------------


def _logits_to_lp_ent_stats(logits: torch.Tensor, responses: torch.Tensor, chunk_size: int = 16):
    """Differentiable log_prob and exact entropy from real logits, plus detached vocab stats."""
    B, T, V = logits.shape
    log_q = F.log_softmax(logits, dim=-1)
    q = log_q.exp()
    student_lp = log_q.gather(-1, responses.unsqueeze(-1)).squeeze(-1)
    entropy = -(q * log_q).sum(dim=-1)
    dot_q_h, h_norm2, q_norm2, exact_ent = compute_code_vocab_stats(
        logits.detach().reshape(-1, V), chunk_size=chunk_size
    )
    return (
        student_lp,
        entropy,
        dot_q_h.view(B, T),
        h_norm2.view(B, T),
        q_norm2.view(B, T),
        exact_ent.view(B, T),
    )


def _explicit_full_vocab_reference(
    logits: torch.Tensor,
    responses: torch.Tensor,
    old_log_probs: torch.Tensor,
    teacher_log_probs: torch.Tensor | None,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    recipe: str,
    loss_agg_mode: str,
    cliprange_low: float = 0.2,
    cliprange_high: float = 0.28,
    clip_ratio_c: float = 3.0,
    pg_loss_coef: float = 1.0,
    eps: float = 1e-8,
    h_norm2_min: float = 1e-12,
):
    """Compute exact full-vocab autograd reference vectors:
        h = +dH/dz
        g_grpo = d(pg_loss_coef * L_GRPO)/dz,  r = -g_grpo
        g_opsd = d(lambda * L_OPSD)/dz,        s = -g_opsd
        C(d) = (min(h^T d, 0) / (||h||^2 + eps)) * h   if valid_h else 0
        P(d) = d - C(d)
    """
    z = logits.detach().clone().requires_grad_(True)
    log_q = F.log_softmax(z, dim=-1)
    q = log_q.exp()
    student_lp = log_q.gather(-1, responses.unsqueeze(-1)).squeeze(-1)
    H = -(q * log_q).sum(dim=-1)

    h = torch.autograd.grad(H.sum(), z, retain_graph=True)[0].detach()

    pg_loss, _, _, _ = compute_policy_loss(
        old_log_prob=old_log_probs,
        log_prob=student_lp,
        advantages=advantages,
        response_mask=response_mask,
        cliprange=cliprange_low,
        cliprange_low=cliprange_low,
        cliprange_high=cliprange_high,
        clip_ratio_c=clip_ratio_c,
        loss_agg_mode=loss_agg_mode,
    )
    g_grpo = torch.autograd.grad(pg_loss * pg_loss_coef, z, retain_graph=True)[0].detach()

    lam = CORD_RECIPES[recipe]["coefficient"]
    if recipe != "none" and lam != 0.0 and teacher_log_probs is not None:
        opsd_loss = compute_cord_loss(
            student_log_probs=student_lp,
            teacher_log_probs=teacher_log_probs,
            old_log_probs=old_log_probs,
            response_mask=response_mask,
            recipe=recipe,
            loss_agg_mode=loss_agg_mode,
        )
        g_opsd = torch.autograd.grad(opsd_loss * lam, z, retain_graph=False)[0].detach()
    else:
        g_opsd = torch.zeros_like(z)

    r = -g_grpo
    s = -g_opsd
    h_norm2 = (h * h).sum(dim=-1, keepdim=True)
    valid_h = h_norm2 > h_norm2_min

    def C_fn(d: torch.Tensor) -> torch.Tensor:
        dot = (h * d).sum(dim=-1, keepdim=True)
        d_nonzero = d.abs().amax(dim=-1, keepdim=True) > 0.0
        active = valid_h & d_nonzero & (dot < 0.0)
        gamma = torch.where(active, dot / (h_norm2 + eps), torch.zeros_like(dot))
        return gamma * h

    def P_fn(d: torch.Tensor) -> torch.Tensor:
        return d - C_fn(d)

    return {
        "h": h,
        "h_norm2": h_norm2.squeeze(-1),
        "valid_h": valid_h.squeeze(-1),
        "g_grpo": g_grpo,
        "g_opsd": g_opsd,
        "r": r,
        "s": s,
        "C": C_fn,
        "P": P_fn,
    }


def _build_rich_mixed_batch(
    seed: int = 2026,
    dtype: torch.dtype = torch.float64,
    cliprange_low: float = 0.2,
    cliprange_high: float = 0.28,
    clip_ratio_c: float = 3.0,
    include_extreme_clamp: bool = True,
):
    """Build a real-logit batch exercising EVERY PPO & OPSD branch regime and non-uniform masks."""
    gen = torch.Generator().manual_seed(seed)
    B, T, V = 4, 10, 64
    logits = torch.randn(B, T, V, generator=gen, dtype=dtype) * 1.4

    responses = torch.randint(0, V, (B, T), generator=gen)
    # Mix high-prob (dh_unit < 0) and low-prob (dh_unit > 0) sampled tokens
    for b in range(B):
        for t in range(T):
            if (b + t) % 2 == 0:
                responses[b, t] = logits[b, t].argmax()
            else:
                responses[b, t] = logits[b, t].argmin()

    with torch.no_grad():
        lp0 = F.log_softmax(logits, dim=-1).gather(-1, responses.unsqueeze(-1)).squeeze(-1)

        # Craft old_log_probs and advantages to hit EVERY PPO & Skill-SD branch explicitly:
        old_lp = lp0.clone()
        adv = torch.randn(B, T, generator=gen, dtype=dtype) * 1.2

        # Row 0: positive advantages across all ratio zones
        adv[0, 0] = +1.5;  old_lp[0, 0] = lp0[0, 0] - math.log(1.05)                    # adv>0, unclipped (in [1-low, 1+high])
        adv[0, 1] = +1.8;  old_lp[0, 1] = lp0[0, 1] - math.log(1.0 + cliprange_high + 0.35)  # adv>0, upper-clipped (grad=0)
        adv[0, 2] = +1.3;  old_lp[0, 2] = lp0[0, 2] - math.log(1.0 - cliprange_low - 0.25)   # adv>0, ratio < 1-low (UNCLIPPED!)
        adv[0, 3] = 0.0;   old_lp[0, 3] = lp0[0, 3] - math.log(1.1)                     # zero advantage (grad=0)
        adv[0, 4] = +0.9;  old_lp[0, 4] = lp0[0, 4]                                     # exact ratio == 1.0

        # Row 1: negative advantages across all ratio zones including dual-clip!
        adv[1, 0] = -1.4;  old_lp[1, 0] = lp0[1, 0] - math.log(0.95)                    # adv<0, unclipped (in [1-low, 1+high])
        adv[1, 1] = -1.7;  old_lp[1, 1] = lp0[1, 1] - math.log(1.0 - cliprange_low - 0.25)   # adv<0, lower-clipped (grad=0)
        adv[1, 2] = -1.1;  old_lp[1, 2] = lp0[1, 2] - math.log(1.0 + cliprange_high + 0.5)   # adv<0, 1+high < ratio < clip_ratio_c (UNCLIPPED!)
        adv[1, 3] = -2.0;  old_lp[1, 3] = lp0[1, 3] - math.log(clip_ratio_c + 1.2)      # adv<0, dual-clipped ratio > c (grad=0!)
        adv[1, 4] = -0.8;  old_lp[1, 4] = lp0[1, 4] - math.log(clip_ratio_c + 3.5)      # adv<0, deep dual-clipped (grad=0!)

        # Row 2: skillsd ratio-cap (>2.0) and log_ratio > 10.0 clamp tokens
        adv[2, 0] = +1.0;  old_lp[2, 0] = lp0[2, 0] - math.log(2.5)                     # skillsd ratio capped at 2.0
        adv[2, 1] = -1.2;  old_lp[2, 1] = lp0[2, 1] - 12.0                              # skillsd log_ratio > 10 & ratio capped + dual-clipped
        adv[2, 2] = +0.7;  old_lp[2, 2] = lp0[2, 2] - math.log(1.9)                     # skillsd ratio < 2.0 (unclipped)
        adv[2, 3] = 0.0;   old_lp[2, 3] = lp0[2, 3] - math.log(3.1)                     # adv==0 + skillsd ratio capped

        # Row 3: varied signs for strong OPSD / GRPO interactions
        adv[3, 0] = +2.1;  old_lp[3, 0] = lp0[3, 0] - math.log(1.02)
        adv[3, 1] = -1.9;  old_lp[3, 1] = lp0[3, 1] - math.log(0.98)

        # Craft teacher_log_probs covering normal, -ell > 20 clamp, ell > 0, and ell == 0 (c_s == 0 for skillsd)
        teacher_lp = lp0 + torch.randn(B, T, generator=gen, dtype=dtype) * 1.4
        if include_extreme_clamp:
            teacher_lp[0, 5] = lp0[0, 5] + 25.0   # -ell > 20 clamp (exp(20) ~ 4.85e8)
            teacher_lp[2, 1] = lp0[2, 1] + 22.0   # ratio-capped + log_ratio>10 + -ell>20
        else:
            teacher_lp[0, 5] = lp0[0, 5] + 3.2
            teacher_lp[2, 1] = lp0[2, 1] + 2.8
        teacher_lp[0, 6] = lp0[0, 6] - 4.5    # ell > 0 (student > teacher)
        teacher_lp[0, 7] = lp0[0, 7]          # ell == 0 (skillsd c_s == 0)
        teacher_lp[2, 0] = lp0[2, 0] + 2.5    # ratio-capped + teacher > student
        teacher_lp[3, 0] = lp0[3, 0] + 3.0
        teacher_lp[3, 1] = lp0[3, 1] - 3.0

        ref_lp = lp0 + torch.randn(B, T, generator=gen, dtype=dtype) * 0.6

        # Non-uniform sequence lengths so token-mean != seq-mean-token-mean != seq-mean-token-sum!
        response_mask = torch.zeros(B, T, dtype=dtype)
        response_mask[0, :9] = 1.0  # len 9
        response_mask[1, :7] = 1.0  # len 7
        response_mask[2, :5] = 1.0  # len 5
        response_mask[3, :3] = 1.0  # len 3

    return {
        "logits": logits,
        "responses": responses,
        "old_log_probs": old_lp,
        "teacher_log_probs": teacher_lp,
        "ref_log_probs": ref_lp,
        "advantages": adv,
        "response_mask": response_mask,
        "cliprange_low": cliprange_low,
        "cliprange_high": cliprange_high,
        "clip_ratio_c": clip_ratio_c,
    }


def _surrogate_grad(
    batch: dict,
    projection_mode: str,
    recipe: str,
    loss_agg_mode: str,
    pg_loss_coef: float = 1.0,
    eps: float = 1e-8,
    h_norm2_min: float = 1e-12,
    s_norm2_min: float = 0.0,
    teacher_override: torch.Tensor | None = "DEFAULT",
    advantages_override: torch.Tensor | None = None,
    pass_entropy: bool = True,
    opsd_coef: float | None = None,
):
    """Run compute_dual_branch_surrogate_loss on real logits and return (grad, loss, raw_distill, metrics)."""
    z = batch["logits"].detach().clone().requires_grad_(True)
    student_lp, entropy, dot_q_h, h_norm2, q_norm2, exact_ent = _logits_to_lp_ent_stats(z, batch["responses"])
    teacher_lp = batch["teacher_log_probs"] if teacher_override == "DEFAULT" else teacher_override
    adv = batch["advantages"] if advantages_override is None else advantages_override

    loss, raw_distill, metrics = compute_dual_branch_surrogate_loss(
        student_log_probs=student_lp,
        entropy=entropy if pass_entropy else None,
        old_log_probs=batch["old_log_probs"],
        advantages=adv,
        response_mask=batch["response_mask"],
        dot_q_h=dot_q_h,
        h_norm2=h_norm2,
        q_norm2=q_norm2,
        exact_entropy=exact_ent,
        projection_mode=projection_mode,
        recipe=recipe,
        teacher_log_probs=teacher_lp,
        cliprange=batch["cliprange_low"],
        cliprange_low=batch["cliprange_low"],
        cliprange_high=batch["cliprange_high"],
        clip_ratio_c=batch["clip_ratio_c"],
        pg_loss_coef=pg_loss_coef,
        loss_agg_mode=loss_agg_mode,
        eps=eps,
        h_norm2_min=h_norm2_min,
        s_norm2_min=s_norm2_min,
        opsd_coef=opsd_coef,
    )
    grad = torch.autograd.grad(loss, z)[0]
    return grad, loss, raw_distill, metrics


def _rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a - b).norm().item() / (b.norm().item() + 1e-15)


# ---------------------------------------------------------------------------
# 1. Exact Branch Gradient Identity (Checklist #1)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("recipe", ["skillsd", "sdar"])
@pytest.mark.parametrize("loss_agg_mode", ["token-mean", "seq-mean-token-mean", "seq-mean-token-sum"])
@pytest.mark.parametrize("pg_loss_coef", [1.0, 0.7])
def test_checklist1_exact_branch_gradients_all_modes_fp64(recipe, loss_agg_mode, pg_loss_coef):
    """Verify exact autograd branch gradient identities for E02, E03, E04/code, E05, E06, E07."""
    batch = _build_rich_mixed_batch(seed=2026, dtype=torch.float64)
    eps = 1e-8
    h_norm2_min = 1e-12

    ref = _explicit_full_vocab_reference(
        logits=batch["logits"],
        responses=batch["responses"],
        old_log_probs=batch["old_log_probs"],
        teacher_log_probs=batch["teacher_log_probs"],
        advantages=batch["advantages"],
        response_mask=batch["response_mask"],
        recipe=recipe,
        loss_agg_mode=loss_agg_mode,
        cliprange_low=batch["cliprange_low"],
        cliprange_high=batch["cliprange_high"],
        clip_ratio_c=batch["clip_ratio_c"],
        pg_loss_coef=pg_loss_coef,
        eps=eps,
        h_norm2_min=h_norm2_min,
    )
    r_ref, s_ref, C_ref, P_ref = ref["r"], ref["s"], ref["C"], ref["P"]
    g_grpo_ref, g_opsd_ref = ref["g_grpo"], ref["g_opsd"]

    # Sanity check: ensure our batch actually exercises projection on both branches
    assert C_ref(r_ref).norm().item() > 1e-4, "Test batch must trigger GRPO projection"
    assert C_ref(s_ref).norm().item() > 1e-7, "Test batch must trigger OPSD projection"

    # E03 (none): exact grad(pg_loss_coef * pg_loss + lambda * opsd_loss)
    g_e03, _, raw_e03, _ = _surrogate_grad(batch, "none", recipe, loss_agg_mode, pg_loss_coef=pg_loss_coef, eps=eps)
    assert _rel_err(g_e03, g_grpo_ref + g_opsd_ref) < 1e-11
    # Masked tokens must have identically zero gradient
    pad_mask = batch["response_mask"] == 0
    assert g_e03[pad_mask].abs().max().item() == 0.0

    # E02 (pure_grpo_proj, recipe="none", projection_mode="proj_grpo"): exact P(r) with zero OPSD
    g_e02_no_teacher, _, raw_e02, _ = _surrogate_grad(
        batch, "proj_grpo", "none", loss_agg_mode, pg_loss_coef=pg_loss_coef, eps=eps, teacher_override=None
    )
    g_e02_with_teacher, _, _, _ = _surrogate_grad(
        batch, "proj_grpo", "none", loss_agg_mode, pg_loss_coef=pg_loss_coef, eps=eps
    )
    assert raw_e02 == 0.0
    assert _rel_err(-g_e02_no_teacher, P_ref(r_ref)) < 1e-11
    assert torch.allclose(g_e02_no_teacher, g_e02_with_teacher, atol=1e-14, rtol=0.0)

    # E05 (proj_grpo): OPSD branch gradient == E03 OPSD branch gradient identically; total ascent diff == -C(r)
    g_e05, _, _, _ = _surrogate_grad(batch, "proj_grpo", recipe, loss_agg_mode, pg_loss_coef=pg_loss_coef, eps=eps)
    assert _rel_err(-g_e05, P_ref(r_ref) + s_ref) < 1e-11
    # Isolate OPSD branch gradient in E05 by subtracting zero-OPSD E02:
    g_e05_opsd_branch = g_e05 - g_e02_no_teacher
    assert _rel_err(g_e05_opsd_branch, g_opsd_ref) < 1e-11
    # Ascent direction diff (-g_e05) - (-g_e03) == -C(r) (equivalently loss grad diff g_e05 - g_e03 == +C(r))
    # Note: batch includes -ell > 20 (exp(20) ~ 4.85e8), so subtracting two ~1e5 OPSD grads to recover ~1e-1 C(r)
    # loses ~6 digits of fp64 mantissa (~1e-11); verify < 1e-10 overall and < 1e-13 on all non-extreme tokens.
    assert _rel_err((-g_e05) - (-g_e03), -C_ref(r_ref)) < 1e-10
    normal_mask = torch.ones_like(batch["response_mask"], dtype=torch.bool)
    normal_mask[0, 5] = False
    normal_mask[2, 1] = False
    assert _rel_err(((-g_e05) - (-g_e03))[normal_mask], (-C_ref(r_ref))[normal_mask]) < 1e-13

    # E04 (proj_opsd & code): GRPO branch gradient == E03 GRPO branch gradient identically; total ascent diff == -C(s)
    g_e04, _, _, _ = _surrogate_grad(batch, "proj_opsd", recipe, loss_agg_mode, pg_loss_coef=pg_loss_coef, eps=eps)
    g_e04_code, _, _, _ = _surrogate_grad(batch, "code", recipe, loss_agg_mode, pg_loss_coef=pg_loss_coef, eps=eps)
    assert torch.allclose(g_e04, g_e04_code, atol=1e-14, rtol=0.0)
    assert _rel_err(-g_e04, r_ref + P_ref(s_ref)) < 1e-11
    # Isolate GRPO branch gradient in E04 by subtracting zero-GRPO E04:
    g_e04_zero_grpo, _, _, _ = _surrogate_grad(
        batch,
        "proj_opsd",
        recipe,
        loss_agg_mode,
        pg_loss_coef=pg_loss_coef,
        eps=eps,
        advantages_override=torch.zeros_like(batch["advantages"]),
    )
    g_e04_grpo_branch = g_e04 - g_e04_zero_grpo
    assert _rel_err(g_e04_grpo_branch, g_grpo_ref) < 1e-10
    assert _rel_err(g_e04_grpo_branch[normal_mask], g_grpo_ref[normal_mask]) < 1e-13
    # Ascent diff (-g_e04) - (-g_e03) == -C(s)
    assert _rel_err((-g_e04) - (-g_e03), -C_ref(s_ref)) < 1e-11

    # E04 matches legacy compute_code_distillation_loss + pg_loss * pg_loss_coef identically!
    z_leg = batch["logits"].detach().float().clone().requires_grad_(True)
    slp_l, ent_l, dqh_l, hn2_l, qn2_l, ex_l = _logits_to_lp_ent_stats(z_leg, batch["responses"])
    pg_l, _, _, _ = compute_policy_loss(
        old_log_prob=batch["old_log_probs"].float(),
        log_prob=slp_l,
        advantages=batch["advantages"].float(),
        response_mask=batch["response_mask"].float(),
        cliprange=batch["cliprange_low"],
        cliprange_low=batch["cliprange_low"],
        cliprange_high=batch["cliprange_high"],
        clip_ratio_c=batch["clip_ratio_c"],
        loss_agg_mode=loss_agg_mode,
    )
    code_l, raw_leg, _ = compute_code_distillation_loss(
        student_log_probs=slp_l,
        entropy=ent_l,
        teacher_log_probs=batch["teacher_log_probs"].float(),
        old_log_probs=batch["old_log_probs"].float(),
        response_mask=batch["response_mask"].float(),
        dot_q_h=dqh_l,
        h_norm2=hn2_l,
        q_norm2=qn2_l,
        exact_entropy=ex_l,
        recipe=recipe,
        loss_agg_mode=loss_agg_mode,
        eps=eps,
    )
    lam = CORD_RECIPES[recipe]["coefficient"]
    g_legacy = torch.autograd.grad(pg_l * pg_loss_coef + code_l * lam, z_leg)[0]
    assert _rel_err(g_e04.float(), g_legacy) < 1e-6
    assert abs(raw_e03 - raw_leg) / (abs(raw_leg) + 1e-12) < 1e-5

    # E06 (proj_both) == P(r) + P(s) and E07 (proj_sum) == P(r + s)
    g_e06, _, _, _ = _surrogate_grad(batch, "proj_both", recipe, loss_agg_mode, pg_loss_coef=pg_loss_coef, eps=eps)
    g_e07, _, _, _ = _surrogate_grad(batch, "proj_sum", recipe, loss_agg_mode, pg_loss_coef=pg_loss_coef, eps=eps)
    assert _rel_err(-g_e06, P_ref(r_ref) + P_ref(s_ref)) < 1e-11
    assert _rel_err(-g_e07, P_ref(r_ref + s_ref)) < 1e-11


def test_checklist1_fp32_precision_and_exact_ppo_boundary_ties():
    """Verify fp32 precision (<1e-6) and exact PPO/dual-clip boundary tie-breaking against PyTorch autograd."""
    batch32 = _build_rich_mixed_batch(seed=77, dtype=torch.float32)
    ref32 = _explicit_full_vocab_reference(
        logits=batch32["logits"],
        responses=batch32["responses"],
        old_log_probs=batch32["old_log_probs"],
        teacher_log_probs=batch32["teacher_log_probs"],
        advantages=batch32["advantages"],
        response_mask=batch32["response_mask"],
        recipe="skillsd",
        loss_agg_mode="seq-mean-token-mean",
    )
    for mode, expected_ascent in (
        ("none", ref32["r"] + ref32["s"]),
        ("proj_opsd", ref32["r"] + ref32["P"](ref32["s"])),
        ("proj_grpo", ref32["P"](ref32["r"]) + ref32["s"]),
        ("proj_both", ref32["P"](ref32["r"]) + ref32["P"](ref32["s"])),
        ("proj_sum", ref32["P"](ref32["r"] + ref32["s"])),
    ):
        g, _, _, _ = _surrogate_grad(batch32, mode, "skillsd", "seq-mean-token-mean")
        assert torch.isfinite(g).all()
        assert _rel_err(-g, expected_ascent) < 1e-6, f"fp32 mismatch for {mode}"

    # Explicit boundary tie-breaking test for compute_grpo_ascent_coeff:
    # ratio == 1.0, ratio == 1+clip_high, ratio == 1-clip_low, ratio == clip_ratio_c for both adv>0 and adv<0
    clip_low, clip_high, clip_c = 0.2, 0.25, 3.0
    ratios = torch.tensor(
        [[1.0, 1.0 + clip_high, 1.0 - clip_low, clip_c, 1.0 + clip_high, 1.0 - clip_low, clip_c, 1.5]],
        dtype=torch.float64,
    )
    adv = torch.tensor([[1.2, 1.2, 1.2, 1.2, -1.2, -1.2, -1.2, 0.0]], dtype=torch.float64)
    old_lp = torch.full_like(ratios, -2.0)
    lp = (old_lp + torch.log(ratios)).clone().requires_grad_(True)
    mask = torch.ones_like(ratios)
    pg_loss, _, _, _ = compute_policy_loss(
        old_log_prob=old_lp,
        log_prob=lp,
        advantages=adv,
        response_mask=mask,
        cliprange=clip_low,
        cliprange_low=clip_low,
        cliprange_high=clip_high,
        clip_ratio_c=clip_c,
        loss_agg_mode="seq-mean-token-sum",  # weight == 1.0 per token (B=1)
    )
    g_lp_ref = torch.autograd.grad(pg_loss * 0.85, lp)[0]
    c_r = compute_grpo_ascent_coeff(
        old_log_prob=old_lp,
        log_prob=lp.detach(),
        advantages=adv,
        cliprange=clip_low,
        cliprange_low=clip_low,
        cliprange_high=clip_high,
        clip_ratio_c=clip_c,
        pg_loss_coef=0.85,
    )
    assert torch.allclose(-c_r, g_lp_ref, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("loss_agg_mode", ["token-mean", "seq-mean-token-mean"])
@pytest.mark.parametrize("kl_type", ["low_var_kl", "kl", "mse"])
def test_checklist1_reference_kl_and_static_entropy_untouched(loss_agg_mode, kl_type):
    """Reference KL and static entropy_coeff terms must remain 100% untouched across ALL ablation modes."""
    batch = _build_rich_mixed_batch(seed=99, dtype=torch.float64, include_extreme_clamp=False)
    entropy_coeff = 0.005
    kl_loss_coef = 0.01

    # Ground-truth gradient of auxiliary regularizer alone: -entropy_coeff * H_loss + kl_coef * KL_loss
    z_reg = batch["logits"].detach().clone().requires_grad_(True)
    slp_r, ent_r, _, _, _, _ = _logits_to_lp_ent_stats(z_reg, batch["responses"])
    ent_loss = agg_loss(loss_mat=ent_r, loss_mask=batch["response_mask"], loss_agg_mode=loss_agg_mode)
    kld = kl_penalty(logprob=slp_r, ref_logprob=batch["ref_log_probs"], kl_penalty=kl_type)
    kl_loss = agg_loss(loss_mat=kld, loss_mask=batch["response_mask"], loss_agg_mode=loss_agg_mode)
    aux_reg_loss = -entropy_coeff * ent_loss + kl_loss_coef * kl_loss
    g_aux_ref = torch.autograd.grad(aux_reg_loss, z_reg)[0]
    assert g_aux_ref.norm().item() > 1e-4

    configs = [
        ("none", "skillsd"),
        ("proj_grpo", "none"),       # E02
        ("code", "skillsd"),         # E04
        ("proj_opsd", "skillsd"),    # E04
        ("proj_grpo", "skillsd"),    # E05
        ("proj_both", "skillsd"),    # E06
        ("proj_sum", "skillsd"),     # E07
        ("proj_opsd_both_drop", "skillsd"),  # E08
        ("proj_opsd_conflict", "skillsd"),   # E09
        ("opsd_norm_match", "skillsd"),      # E10
    ]
    for mode, recipe in configs:
        g_base, _, _, _ = _surrogate_grad(batch, mode, recipe, loss_agg_mode)

        z = batch["logits"].detach().clone().requires_grad_(True)
        slp, ent, dqh, hn2, qn2, ex = _logits_to_lp_ent_stats(z, batch["responses"])
        surr, _, _ = compute_dual_branch_surrogate_loss(
            student_log_probs=slp,
            entropy=ent,
            old_log_probs=batch["old_log_probs"],
            advantages=batch["advantages"],
            response_mask=batch["response_mask"],
            dot_q_h=dqh,
            h_norm2=hn2,
            q_norm2=qn2,
            exact_entropy=ex,
            projection_mode=mode,
            recipe=recipe,
            teacher_log_probs=None if recipe == "none" else batch["teacher_log_probs"],
            cliprange=batch["cliprange_low"],
            cliprange_low=batch["cliprange_low"],
            cliprange_high=batch["cliprange_high"],
            clip_ratio_c=batch["clip_ratio_c"],
            loss_agg_mode=loss_agg_mode,
        )
        e_l = agg_loss(loss_mat=ent, loss_mask=batch["response_mask"], loss_agg_mode=loss_agg_mode)
        k_l = agg_loss(
            loss_mat=kl_penalty(logprob=slp, ref_logprob=batch["ref_log_probs"], kl_penalty=kl_type),
            loss_mask=batch["response_mask"],
            loss_agg_mode=loss_agg_mode,
        )
        g_with_reg = torch.autograd.grad(surr - entropy_coeff * e_l + kl_loss_coef * k_l, z)[0]

        assert _rel_err(g_with_reg - g_base, g_aux_ref) < 1e-12, (
            f"KL/entropy regularizer distorted under mode={mode}, recipe={recipe}"
        )


# ---------------------------------------------------------------------------
# 2. Sign & Orthogonality Invariants + Safe Degenerate Gating (Checklist #2 & #3)
# ---------------------------------------------------------------------------


def test_checklist2_sign_invariance_entropy_increasing_and_zero():
    """Entropy-increasing (h^T d >= 0) and zero (d == 0) directions must remain identically unchanged (C(d) == 0)."""
    torch.manual_seed(7)
    B, T, V = 2, 6, 32
    logits = torch.randn(B, T, V, dtype=torch.float64) * 1.5
    # Choose low-prob tokens (argmin => log p_y + H < 0 => dh_unit > 0) for positive c,
    # and high-prob tokens (argmax => log p_y + H > 0 => dh_unit < 0) for negative c,
    # so EVERY token has h^T r >= 0 AND h^T s >= 0 (including explicit d == 0 tokens!).
    responses = torch.zeros(B, T, dtype=torch.long)
    adv = torch.zeros(B, T, dtype=torch.float64)
    with torch.no_grad():
        log_q = F.log_softmax(logits, dim=-1)
        lp = torch.zeros(B, T, dtype=torch.float64)
        for b in range(B):
            for t in range(T):
                if t % 2 == 0:
                    # low-prob token: dh_unit > 0 -> want c_r >= 0, c_s >= 0
                    responses[b, t] = logits[b, t].argmin()
                    lp[b, t] = log_q[b, t, responses[b, t]]
                    adv[b, t] = 1.5 if t != 4 else 0.0  # t==4 tests exact r == 0
                else:
                    # high-prob token: dh_unit < 0 -> want c_r <= 0, c_s <= 0
                    responses[b, t] = logits[b, t].argmax()
                    lp[b, t] = log_q[b, t, responses[b, t]]
                    adv[b, t] = -1.5 if t != 5 else 0.0  # t==5 tests exact r == 0

        old_lp = lp.clone()  # ratio == 1.0 (unclipped)
        teacher_lp = lp.clone()
        # For skillsd: c_s > 0 when teacher > student; c_s < 0 when teacher < student; c_s == 0 when teacher == student
        for b in range(B):
            for t in range(T):
                if t in (0, 2):
                    teacher_lp[b, t] = lp[b, t] + 2.0  # c_s > 0, dh_unit > 0 => b > 0
                elif t in (1, 3):
                    teacher_lp[b, t] = lp[b, t] - 2.0  # c_s < 0, dh_unit < 0 => b > 0
                else:
                    teacher_lp[b, t] = lp[b, t]        # ell == 0 => c_s == 0 => s == 0

    mask = torch.ones(B, T, dtype=torch.float64)
    batch = {
        "logits": logits,
        "responses": responses,
        "old_log_probs": old_lp,
        "teacher_log_probs": teacher_lp,
        "ref_log_probs": lp,
        "advantages": adv,
        "response_mask": mask,
        "cliprange_low": 0.2,
        "cliprange_high": 0.2,
        "clip_ratio_c": 3.0,
    }

    ref = _explicit_full_vocab_reference(
        logits, responses, old_lp, teacher_lp, adv, mask, "skillsd", "token-mean"
    )
    a_ref = (ref["h"] * ref["r"]).sum(dim=-1)
    b_ref = (ref["h"] * ref["s"]).sum(dim=-1)
    assert (a_ref >= -1e-14).all(), f"Expected all a >= 0, got min={a_ref.min().item()}"
    assert (b_ref >= -1e-14).all(), f"Expected all b >= 0, got min={b_ref.min().item()}"
    assert (a_ref > 1e-4).any() and (b_ref > 1e-7).any()
    assert (ref["r"][:, 4:].abs().max().item() == 0.0)
    assert (ref["s"][:, 4:].abs().max().item() == 0.0)

    g_none, _, _, _ = _surrogate_grad(batch, "none", "skillsd", "token-mean")
    for mode in ("code", "proj_opsd", "proj_grpo", "proj_both", "proj_sum", "proj_opsd_both_drop", "proj_opsd_conflict", "opsd_norm_match"):
        g_mode, _, _, m = _surrogate_grad(batch, mode, "skillsd", "token-mean")
        assert torch.allclose(g_mode, g_none, atol=1e-13, rtol=0.0), f"Mode {mode} altered h^T d >= 0 or d == 0 direction!"
        assert m["actor/code_proj_tok_ratio"] == 0.0
        assert m["actor/branch_removed_norm2_mean"] == 0.0
        assert m["actor/opsd_norm_match_k_mean"] == 1.0


def test_checklist3_orthogonality_when_triggered():
    """When projection triggers (h^T d < 0 and ||h||^2 > h_norm2_min), |h^T P(d)| < 1e-5 (and <1e-11 at eps=0)."""
    # Standard-scale batch (|ell| <= 5): check raw unnormalized |h^T P(d)| < 1e-5 at eps=1e-8 and < 1e-11 at eps=0
    batch = _build_rich_mixed_batch(seed=314, dtype=torch.float64, include_extreme_clamp=False)
    ref = _explicit_full_vocab_reference(
        batch["logits"],
        batch["responses"],
        batch["old_log_probs"],
        batch["teacher_log_probs"],
        batch["advantages"],
        batch["response_mask"],
        recipe="skillsd",
        loss_agg_mode="token-mean",
        eps=1e-8,
    )
    h = ref["h"]
    mask_bool = batch["response_mask"] > 0
    valid_h = ref["valid_h"] & mask_bool
    a = (h * ref["r"]).sum(dim=-1)
    b = (h * ref["s"]).sum(dim=-1)
    ab_sum = a + b

    # Check both default eps=1e-8 (<1e-5) and exact eps=0.0 (<1e-11)
    for eps, tol in ((1e-8, 1e-5), (0.0, 1e-11)):
        # E04 (proj_opsd): isolate OPSD projected ascent P(s) = (-g_e04) - r
        g_e04, _, _, _ = _surrogate_grad(batch, "proj_opsd", "skillsd", "token-mean", eps=eps)
        p_s = (-g_e04) - ref["r"]
        trig_s = valid_h & (b < -1e-12)
        assert trig_s.any()
        dot_hs = (h * p_s).sum(dim=-1)[trig_s].abs()
        assert dot_hs.max().item() < tol, f"E04 orthogonality violated (eps={eps}): max={dot_hs.max().item()}"

        # E05 (proj_grpo): isolate GRPO projected ascent P(r) = (-g_e05) - s
        g_e05, _, _, _ = _surrogate_grad(batch, "proj_grpo", "skillsd", "token-mean", eps=eps)
        p_r = (-g_e05) - ref["s"]
        trig_r = valid_h & (a < -1e-12)
        assert trig_r.any()
        dot_hr = (h * p_r).sum(dim=-1)[trig_r].abs()
        assert dot_hr.max().item() < tol, f"E05 orthogonality violated (eps={eps}): max={dot_hr.max().item()}"

        # E02 (pure_grpo_proj): P(r) directly
        g_e02, _, _, _ = _surrogate_grad(batch, "proj_grpo", "none", "token-mean", eps=eps, teacher_override=None)
        dot_hr_e02 = (h * (-g_e02)).sum(dim=-1)[trig_r].abs()
        assert dot_hr_e02.max().item() < tol, f"E02 orthogonality violated (eps={eps}): max={dot_hr_e02.max().item()}"

        # E07 (proj_sum): P(r + s)
        g_e07, _, _, _ = _surrogate_grad(batch, "proj_sum", "skillsd", "token-mean", eps=eps)
        trig_sum = valid_h & (ab_sum < -1e-12)
        assert trig_sum.any()
        dot_hsum = (h * (-g_e07)).sum(dim=-1)[trig_sum].abs()
        assert dot_hsum.max().item() < tol, f"E07 orthogonality violated (eps={eps}): max={dot_hsum.max().item()}"

        # E06 (proj_both): both branches individually non-entropy-decreasing (so h^T(P(r)+P(s)) >= -tol)
        g_e06, _, _, _ = _surrogate_grad(batch, "proj_both", "skillsd", "token-mean", eps=eps)
        dot_hboth = (h * (-g_e06)).sum(dim=-1)[valid_h]
        assert dot_hboth.min().item() > -tol, f"E06 net entropy flux negative (eps={eps}): min={dot_hboth.min().item()}"

    # Also verify normalized orthogonality on extreme -ell > 20 clamp tokens (where ||s|| ~ 1e4):
    ext_batch = _build_rich_mixed_batch(seed=314, dtype=torch.float64, include_extreme_clamp=True)
    ext_ref = _explicit_full_vocab_reference(
        ext_batch["logits"], ext_batch["responses"], ext_batch["old_log_probs"],
        ext_batch["teacher_log_probs"], ext_batch["advantages"], ext_batch["response_mask"],
        recipe="skillsd", loss_agg_mode="token-mean", eps=1e-8,
    )
    g_ext, _, _, _ = _surrogate_grad(ext_batch, "proj_opsd", "skillsd", "token-mean", eps=1e-8)
    p_s_ext = (-g_ext) - ext_ref["r"]
    h_ext = ext_ref["h"]
    trig_ext = ext_ref["valid_h"] & (ext_batch["response_mask"] > 0) & ((h_ext * ext_ref["s"]).sum(dim=-1) < -1e-12)
    norm_cos = ((h_ext * p_s_ext).sum(dim=-1).abs() / (h_ext.norm(dim=-1) * ext_ref["s"].norm(dim=-1) + 1e-15))[trig_ext]
    assert norm_cos.max().item() < 1e-5


def test_checklist3_near_one_hot_degenerate_skip_and_zero_mask():
    """Near-one-hot / uniform ||h||^2 <= h_norm2_min skips cleanly with zero NaN/Inf and exact proj_skip_ratio."""
    torch.manual_seed(11)
    B, T, V = 2, 6, 64
    logits = torch.randn(B, T, V, dtype=torch.float64) * 1.2
    # Degenerate tokens (will have ||h||^2 <= 1e-12):
    logits[0, 0] = 0.0           # exact uniform -> h == 0, ||h||^2 == 0
    logits[0, 1, 7] += 50.0      # extreme near-one-hot -> ||h||^2 ~ 0
    logits[0, 2, 3] += 25.0      # near-one-hot -> ||h||^2 << 1e-12
    # Non-degenerate tokens:
    logits[0, 3:6] = torch.randn(3, V, dtype=torch.float64) * 1.0
    logits[1, :4] = torch.randn(4, V, dtype=torch.float64) * 1.0

    responses = logits.argmax(dim=-1)
    responses[0, 0] = 0
    with torch.no_grad():
        lp = F.log_softmax(logits, dim=-1).gather(-1, responses.unsqueeze(-1)).squeeze(-1)
        old_lp = lp.clone()
        teacher_lp = lp + 2.0  # pushes toward argmax -> entropy-decreasing on high-prob tokens
        adv = torch.full((B, T), 1.5, dtype=torch.float64)

    mask = torch.ones(B, T, dtype=torch.float64)
    mask[1, 4:] = 0.0  # 10 valid tokens total, 3 of them degenerate -> proj_skip_ratio == 3/10 == 0.3

    batch = {
        "logits": logits,
        "responses": responses,
        "old_log_probs": old_lp,
        "teacher_log_probs": teacher_lp,
        "ref_log_probs": lp,
        "advantages": adv,
        "response_mask": mask,
        "cliprange_low": 0.2,
        "cliprange_high": 0.2,
        "clip_ratio_c": 3.0,
    }

    _, h_norm2, _, _ = compute_code_vocab_stats(logits.reshape(-1, V))
    h_norm2 = h_norm2.view(B, T)
    assert (h_norm2[0, :3] <= 1e-12).all(), f"Expected degenerate h_norm2 <= 1e-12, got {h_norm2[0, :3]}"
    assert (h_norm2[0, 3:] > 1e-6).all() and (h_norm2[1, :4] > 1e-6).all()

    g_none, _, _, _ = _surrogate_grad(batch, "none", "skillsd", "token-mean", h_norm2_min=1e-12)
    all_modes = ("none", "code", *DUAL_BRANCH_PROJECTION_MODES)
    for mode in all_modes:
        g, loss, raw_d, metrics = _surrogate_grad(batch, mode, "skillsd", "token-mean", h_norm2_min=1e-12)
        assert torch.isfinite(loss), f"Non-finite loss in {mode}"
        assert torch.isfinite(g).all(), f"Non-finite grad in {mode}"
        assert math.isfinite(raw_d)
        for k, v in metrics.items():
            assert math.isfinite(v), f"Non-finite metric {k}={v} in {mode}"
        assert abs(metrics["actor/proj_skip_ratio"] - 0.3) < 1e-12, (
            f"Expected proj_skip_ratio=0.3 in {mode}, got {metrics['actor/proj_skip_ratio']}"
        )
        # Degenerate tokens (0,0), (0,1), (0,2) must be skipped identically (equal to unprojected E03)!
        assert torch.allclose(g[0, :3], g_none[0, :3], atol=1e-13, rtol=0.0), (
            f"Degenerate tokens not skipped cleanly in {mode}"
        )

    # Custom higher h_norm2_min must skip additional tokens and raise proj_skip_ratio
    high_thresh = float(h_norm2[mask > 0].median().item()) + 1e-6
    expected_skip = ((h_norm2 <= high_thresh) & (mask > 0)).double().sum().item() / mask.sum().item()
    g_custom, _, _, m_custom = _surrogate_grad(batch, "proj_grpo", "skillsd", "token-mean", h_norm2_min=high_thresh)
    assert abs(m_custom["actor/proj_skip_ratio"] - expected_skip) < 1e-12
    assert m_custom["actor/proj_skip_ratio"] > 0.3
    skipped_mask = (h_norm2 <= high_thresh) & (mask > 0)
    assert torch.allclose(g_custom[skipped_mask], g_none[skipped_mask], atol=1e-13, rtol=0.0)

    # Zero-valid-token batch & all-zero-advantage batch must never produce NaN/Inf
    zero_mask_batch = dict(batch, response_mask=torch.zeros_like(mask))
    zero_adv_batch = dict(batch, advantages=torch.zeros_like(adv))
    for mode in all_modes:
        g_zm, l_zm, r_zm, m_zm = _surrogate_grad(zero_mask_batch, mode, "skillsd", "token-mean")
        assert torch.isfinite(l_zm) and torch.isfinite(g_zm).all() and g_zm.abs().max().item() == 0.0
        assert math.isfinite(r_zm)
        assert all(math.isfinite(v) for v in m_zm.values())
        assert m_zm["actor/proj_skip_ratio"] == 0.0
        assert m_zm["actor/opsd_norm_match_k_mean"] == 1.0

        g_za, l_za, _, m_za = _surrogate_grad(zero_adv_batch, mode, "skillsd", "token-mean")
        assert torch.isfinite(l_za) and torch.isfinite(g_za).all()
        assert all(math.isfinite(v) for v in m_za.values())


# ---------------------------------------------------------------------------
# 3. E06 vs E07 Exact Identity (Checklist #4)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("loss_agg_mode", ["token-mean", "seq-mean-token-mean"])
def test_checklist4_e06_vs_e07_same_sign_and_opposite_sign_identity(loss_agg_mode):
    """Verify exact E06 (P(r)+P(s)) vs E07 (P(r+s)) algebraic identity on same-sign & opposite-sign tokens."""
    torch.manual_seed(404)
    B, T, V = 2, 11, 48
    logits = torch.randn(B, T, V, dtype=torch.float64) * 1.1
    # Use argmax (dh_unit < 0) on all tokens so sign of a is -sign(c_r) and sign of b is -sign(c_s).
    responses = logits.argmax(dim=-1)
    with torch.no_grad():
        lp = F.log_softmax(logits, dim=-1).gather(-1, responses.unsqueeze(-1)).squeeze(-1)
        old_lp = lp.clone()  # ratio == 1.0

        # Scale OPSD coef so |b| and |a| are comparable (so both a+b > 0 and a+b < 0 opposite-sign cases arise!)
        opsd_coef = 0.5
        # Specify (adv, delta_teacher) per token t in 0..10:
        #   adv > 0 => c_r > 0 => a < 0;  adv < 0 => c_r < 0 => a > 0;  adv == 0 => a == 0
        #   teacher > lp => c_s > 0 => b < 0;  teacher < lp => c_s < 0 => b > 0;  teacher == lp => b == 0
        specs = [
            # Same-sign (a * b >= 0): indices 0..6
            (-1.2, -1.5),   # 0: a > 0, b > 0
            (+1.2, +1.5),   # 1: a < 0, b < 0
            (0.0,  +1.5),   # 2: a == 0, b < 0
            (0.0,  -1.5),   # 3: a == 0, b > 0
            (+1.2,  0.0),   # 4: a < 0, b == 0
            (-1.2,  0.0),   # 5: a > 0, b == 0
            (0.0,   0.0),   # 6: a == 0, b == 0
            # Opposite-sign (a * b < 0): indices 7..10
            (-2.5, +0.6),   # 7: a > 0, b < 0, a + b > 0
            (-0.4, +2.0),   # 8: a > 0, b < 0, a + b < 0
            (+0.4, -2.5),   # 9: a < 0, b > 0, a + b > 0 (since skillsd c_s for ell>0 is bounded; test magnitude below)
            (+2.5, -1.0),   # 10: a < 0, b > 0, a + b < 0
        ]
        adv = torch.zeros(B, T, dtype=torch.float64)
        teacher_lp = lp.clone()
        for b_i in range(B):
            for t_i, (a_val, dt_val) in enumerate(specs):
                adv[b_i, t_i] = a_val * (1.0 + 0.1 * b_i)
                teacher_lp[b_i, t_i] = lp[b_i, t_i] + dt_val
        # Make token 9 strictly have a + b > 0 (small positive adv, moderate negative c_s)
        adv[:, 9] = 0.05
        teacher_lp[:, 9] = lp[:, 9] - 3.0

        mask = torch.ones(B, T, dtype=torch.float64)
        mask[1, 10] = 0.0  # unequal lengths across batch

    batch = {
        "logits": logits,
        "responses": responses,
        "old_log_probs": old_lp,
        "teacher_log_probs": teacher_lp,
        "ref_log_probs": lp,
        "advantages": adv,
        "response_mask": mask,
        "cliprange_low": 0.2,
        "cliprange_high": 0.2,
        "clip_ratio_c": 3.0,
    }

    # Verify our crafted signs directly from autograd reference
    z = logits.detach().clone().requires_grad_(True)
    log_q = F.log_softmax(z, dim=-1)
    q = log_q.exp()
    slp = log_q.gather(-1, responses.unsqueeze(-1)).squeeze(-1)
    H = -(q * log_q).sum(dim=-1)
    h = torch.autograd.grad(H.sum(), z, retain_graph=True)[0].detach()
    pg_l, _, _, _ = compute_policy_loss(old_lp, slp, adv, mask, 0.2, 0.2, 0.2, 3.0, loss_agg_mode)
    opsd_l = compute_cord_loss(slp, teacher_lp, old_lp, mask, "skillsd", loss_agg_mode)
    r_w = -torch.autograd.grad(pg_l, z, retain_graph=True)[0].detach()
    s_w = -torch.autograd.grad(opsd_l * opsd_coef, z, retain_graph=False)[0].detach()

    a_w = (h * r_w).sum(dim=-1)
    b_w = (h * s_w).sum(dim=-1)

    # Confirm all 4 opposite-sign subcases are present on row 0
    assert a_w[0, 7] > 0 and b_w[0, 7] < 0 and (a_w[0, 7] + b_w[0, 7]) > 0
    assert a_w[0, 8] > 0 and b_w[0, 8] < 0 and (a_w[0, 8] + b_w[0, 8]) < 0
    assert a_w[0, 9] < 0 and b_w[0, 9] > 0 and (a_w[0, 9] + b_w[0, 9]) > 0
    assert a_w[0, 10] < 0 and b_w[0, 10] > 0 and (a_w[0, 10] + b_w[0, 10]) < 0

    for eps, tol in ((1e-8, 1e-5), (0.0, 1e-11)):
        g_e06, _, _, _ = _surrogate_grad(batch, "proj_both", "skillsd", loss_agg_mode, eps=eps, opsd_coef=opsd_coef)
        g_e07, _, _, _ = _surrogate_grad(batch, "proj_sum", "skillsd", loss_agg_mode, eps=eps, opsd_coef=opsd_coef)

        # Same-sign tokens (a * b >= 0): E06 and E07 produce IDENTICAL logit gradients!
        same_sign = (a_w * b_w >= -1e-15) & (mask > 0)
        assert same_sign.sum().item() >= 14
        assert torch.allclose(g_e06[same_sign], g_e07[same_sign], atol=1e-12, rtol=0.0)

        # Opposite-sign tokens (a * b < 0):
        # h^T[P(r) + P(s)] - h^T P(r + s) == max(a, 0) + max(b, 0) - max(a + b, 0) > 0
        opp_sign = (a_w * b_w < -1e-15) & (mask > 0)
        assert opp_sign.sum().item() == 7  # 4 in row 0 + 3 valid in row 1
        d_e06 = -g_e06
        d_e07 = -g_e07
        lhs = (h * d_e06).sum(dim=-1)[opp_sign] - (h * d_e07).sum(dim=-1)[opp_sign]
        rhs = (
            torch.clamp(a_w[opp_sign], min=0.0)
            + torch.clamp(b_w[opp_sign], min=0.0)
            - torch.clamp(a_w[opp_sign] + b_w[opp_sign], min=0.0)
        )
        assert (rhs > 1e-5).all()
        assert (lhs >= -tol).all()
        assert (lhs - rhs).abs().max().item() < tol, (
            f"E06 vs E07 identity error (eps={eps}, agg={loss_agg_mode}): max={(lhs - rhs).abs().max().item()}"
        )


# ---------------------------------------------------------------------------
# 4. E10 (opsd_norm_match) Exact Verification
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("recipe", ["skillsd", "sdar"])
@pytest.mark.parametrize("loss_agg_mode", ["token-mean", "seq-mean-token-mean"])
def test_e10_opsd_norm_match_norm_equality_and_gates(recipe, loss_agg_mode):
    """Verify per-token ||k*s|| == ||P(s)|| within 1e-5, k==1 when b>=0 or s==0 or invalid h, and entropy=None works."""
    batch = _build_rich_mixed_batch(seed=1010, dtype=torch.float64, include_extreme_clamp=False)
    # Also inject a degenerate uniform token (0, 8) and a zero-OPSD token (0, 7 already has ell==0 for skillsd)
    batch["logits"][0, 8] = 0.0
    with torch.no_grad():
        lp = F.log_softmax(batch["logits"], dim=-1).gather(-1, batch["responses"].unsqueeze(-1)).squeeze(-1)
        batch["old_log_probs"][0, 8] = lp[0, 8]
        batch["teacher_log_probs"][0, 8] = lp[0, 8] + 2.0

    for eps, tol in ((1e-8, 1e-5), (0.0, 1e-11)):
        ref = _explicit_full_vocab_reference(
            batch["logits"],
            batch["responses"],
            batch["old_log_probs"],
            batch["teacher_log_probs"],
            batch["advantages"],
            batch["response_mask"],
            recipe=recipe,
            loss_agg_mode=loss_agg_mode,
            eps=eps,
            h_norm2_min=1e-12,
        )
        # E10 must work with pass_entropy=False (no entropy autograd graph needed, matching dp_actor.py!)
        g_e10, _, _, m_e10 = _surrogate_grad(
            batch, "opsd_norm_match", recipe, loss_agg_mode, eps=eps, pass_entropy=False
        )
        g_e10_with_ent, _, _, _ = _surrogate_grad(
            batch, "opsd_norm_match", recipe, loss_agg_mode, eps=eps, pass_entropy=True
        )
        assert torch.allclose(g_e10, g_e10_with_ent, atol=1e-14, rtol=0.0)

        # Isolate actual autograd OPSD branch vector s_e10 = (-g_e10) - r_ref
        s_e10 = (-g_e10) - ref["r"]
        s_ref = ref["s"]
        p_s_ref = ref["P"](s_ref)
        b_ref = (ref["h"] * s_ref).sum(dim=-1)
        mask_bool = batch["response_mask"] > 0

        # 1) Per-token ||k * s|| == ||P(s)|| within tol (both absolute and relative on every valid token!)
        norm_s_e10 = s_e10.norm(dim=-1)
        norm_p_s = p_s_ref.norm(dim=-1)
        abs_norm_diff = (norm_s_e10 - norm_p_s)[mask_bool].abs()
        assert abs_norm_diff.max().item() < tol, f"E10 abs norm mismatch (eps={eps}): {abs_norm_diff.max().item()}"
        nonzero_p = mask_bool & (norm_p_s > 1e-12)
        rel_norm_diff = ((norm_s_e10 - norm_p_s).abs() / norm_p_s)[nonzero_p]
        assert rel_norm_diff.max().item() < 1e-5, f"E10 rel norm mismatch (eps={eps}): {rel_norm_diff.max().item()}"
        # Also isolate OPSD directly with adv=0 (no r_ref subtraction noise) to verify < tol even on tiny ||s|| ~ 1e-14!
        g_e10_zero_r, _, _, _ = _surrogate_grad(
            batch,
            "opsd_norm_match",
            recipe,
            loss_agg_mode,
            eps=eps,
            advantages_override=torch.zeros_like(batch["advantages"]),
            pass_entropy=False,
        )
        norm_e10_pure = (-g_e10_zero_r).norm(dim=-1)
        pure_nonzero = mask_bool & (norm_p_s > 1e-20)
        pure_rel = ((norm_e10_pure - norm_p_s).abs() / norm_p_s)[pure_nonzero]
        assert pure_rel.max().item() < tol, f"E10 pure OPSD rel norm mismatch (eps={eps}): {pure_rel.max().item()}"

        # 2) k == 1.0 when b >= 0 OR s == 0 OR not valid_h
        s_zero = s_ref.norm(dim=-1) < 1e-15
        unchanged = mask_bool & ((b_ref >= 0.0) | s_zero | (~ref["valid_h"]))
        assert unchanged.any()
        assert torch.allclose(s_e10[unchanged], s_ref[unchanged], atol=1e-14, rtol=0.0)

        # 3) On active tokens (b < 0 & valid_h & ||s|| > 0), k < 1, direction preserved (cos == 1),
        #    and h^T(k*s) = k*b < 0 (pure magnitude match without rotation!).
        active = mask_bool & (b_ref < -1e-12) & ref["valid_h"] & (~s_zero)
        assert active.any()
        k_actual = norm_s_e10[active] / s_ref.norm(dim=-1)[active]
        assert (k_actual < 1.0 - 1e-6).any()
        assert (k_actual >= 0.0).all()
        # Check direction preservation on tokens where ||s|| is well above fp64 subtraction noise from r_ref
        active_cos = active & (s_ref.norm(dim=-1) > 1e-9)
        assert active_cos.any()
        cos_sim = F.cosine_similarity(s_e10[active_cos], s_ref[active_cos], dim=-1, eps=1e-30)
        assert torch.allclose(cos_sim, torch.ones_like(cos_sim), atol=1e-10)
        assert ((ref["h"] * s_e10).sum(dim=-1)[active_cos] < 0.0).all()
        assert 0.0 < m_e10["actor/opsd_norm_match_k_mean"] < 1.0

    # Verify k == 1.0 identically when recipe == "none" (s == 0 everywhere)
    g_e10_none, _, _, m_none = _surrogate_grad(
        batch, "opsd_norm_match", "none", loss_agg_mode, teacher_override=None, pass_entropy=False
    )
    g_e01, _, _, _ = _surrogate_grad(
        batch, "none", "none", loss_agg_mode, teacher_override=None, pass_entropy=False
    )
    assert torch.allclose(g_e10_none, g_e01, atol=1e-14, rtol=0.0)
    assert m_none["actor/opsd_norm_match_k_mean"] == 1.0


def test_e10_small_cs_and_near_eps_h_norm2_exact_norm_match():
    """Regression test: E10 must match ||P(s)|| accurately on small-KL Skill-SD tokens (s_norm2 < 1e-12)
    AND on borderline near-one-hot tokens where h_norm2 ~ eps = 1e-8."""
    gen = torch.Generator().manual_seed(159)
    B, T, V = 1, 5, 32
    logits = torch.randn(B, T, V, generator=gen, dtype=torch.float64) * 0.6
    # t=0: confident token p_y ~ 0.99 with small ell = -0.05 (lambda=0.001 => s_norm2 < 1e-12!)
    logits[0, 0, 0] = 8.0
    # t=1: moderate entropy token with tiny ell = -0.0005 (lambda=0.001 => s_norm2 < 1e-12!)
    logits[0, 1, 0] = 2.0
    # t=2: very confident token with h_norm2 ~ 1e-7 (near eps = 1e-8, > h_norm2_min = 1e-12)
    logits[0, 2, 0] = 14.5
    # t=3: confident token with h_norm2 ~ 1e-10 (below eps = 1e-8, > h_norm2_min = 1e-12)
    logits[0, 3, 0] = 17.5
    # t=4: exact collinear edge case (all non-argmax logits identical = 0.0, perp_h2 == 0 => k == eps/(h^2+eps))
    logits[0, 4] = 0.0
    logits[0, 4, 0] = 8.0

    responses = torch.zeros(B, T, dtype=torch.long)  # all argmax (index 0) => dh_unit < 0
    with torch.no_grad():
        lp = F.log_softmax(logits, dim=-1).gather(-1, responses.unsqueeze(-1)).squeeze(-1)
        old_lp = lp.clone()
        teacher_lp = lp + torch.tensor([[0.05, 0.0005, 1.5, 1.5, 0.05]], dtype=torch.float64)
        adv = torch.zeros(B, T, dtype=torch.float64)
        mask = torch.ones(B, T, dtype=torch.float64)

    batch = {
        "logits": logits,
        "responses": responses,
        "old_log_probs": old_lp,
        "teacher_log_probs": teacher_lp,
        "ref_log_probs": lp,
        "advantages": adv,
        "response_mask": mask,
        "cliprange_low": 0.2,
        "cliprange_high": 0.2,
        "clip_ratio_c": 3.0,
    }
    eps = 1e-8
    ref = _explicit_full_vocab_reference(
        logits, responses, old_lp, teacher_lp, adv, mask, "skillsd", "token-mean", eps=eps, h_norm2_min=1e-12
    )
    assert ref["valid_h"].all(), f"Expected all tokens valid_h > 1e-12, got h_norm2={ref['h_norm2']}"
    g_e10, _, _, m_e10 = _surrogate_grad(batch, "opsd_norm_match", "skillsd", "token-mean", eps=eps, pass_entropy=False)
    _, _, _, m_e04 = _surrogate_grad(batch, "proj_opsd", "skillsd", "token-mean", eps=eps)
    # E10 must project the EXACT same fraction of tokens as E04 (no false skips on small-KL Skill-SD tokens!)
    assert m_e10["actor/code_proj_tok_ratio"] == m_e04["actor/code_proj_tok_ratio"] == 1.0

    s_e10 = -g_e10
    p_s_ref = ref["P"](ref["s"])
    norm_s = ref["s"].norm(dim=-1)[0]
    norm_e10 = s_e10.norm(dim=-1)[0]
    norm_ps = p_s_ref.norm(dim=-1)[0]
    # On all non-collinear tokens (t=0..3), relative error vs ||P(s)|| must be < 1e-5!
    rel_err = (norm_e10[:4] - norm_ps[:4]).abs() / norm_ps[:4].clamp_min(1e-30)
    assert rel_err.max().item() < 1e-5, (
        f"E10 failed small-cs / near-eps norm match: rel_err={rel_err.tolist()}, h_norm2={ref['h_norm2'][0].tolist()}"
    )
    # On exact collinear token (t=4, where ||P(s)|| / ||s|| = eps/(h^2+eps) ~ 1.5e-6), |k_e10 - k_ref| < 1e-6
    k_diff_collinear = abs((norm_e10[4] - norm_ps[4]).item()) / norm_s[4].item()
    assert k_diff_collinear < 1e-6, f"Collinear k diff too large: {k_diff_collinear}"


def test_e10_k_is_strictly_detached():
    """Verify actual autograd OPSD gradient equals k * s exactly and is NOT distorted by dk/dz."""
    batch = _build_rich_mixed_batch(seed=2025, dtype=torch.float64)
    opsd_coef = 0.25  # amplify OPSD so any dk/dz distortion is unmistakable
    eps = 1e-8

    # 1) Actual E10 autograd gradient
    g_e10, _, _, _ = _surrogate_grad(
        batch, "opsd_norm_match", "skillsd", "token-mean", eps=eps, opsd_coef=opsd_coef, pass_entropy=False
    )
    g_grpo_only, _, _, _ = _surrogate_grad(
        batch, "none", "none", "token-mean", teacher_override=None, pass_entropy=False
    )
    s_e10_actual = -(g_e10 - g_grpo_only)

    # 2) Compute explicit detached k_ref * s_ref from full-vocab vectors
    z = batch["logits"].detach().clone().requires_grad_(True)
    log_q = F.log_softmax(z, dim=-1)
    q = log_q.exp()
    slp = log_q.gather(-1, batch["responses"].unsqueeze(-1)).squeeze(-1)
    H = -(q * log_q).sum(dim=-1)
    h = torch.autograd.grad(H.sum(), z, retain_graph=True)[0].detach()
    opsd_l = compute_cord_loss(
        slp, batch["teacher_log_probs"], batch["old_log_probs"], batch["response_mask"], "skillsd", "token-mean"
    )
    s_ref = -torch.autograd.grad(opsd_l * opsd_coef, z, retain_graph=False)[0].detach()
    h_norm2 = (h * h).sum(dim=-1, keepdim=True)
    s_norm2 = (s_ref * s_ref).sum(dim=-1, keepdim=True)
    b = (h * s_ref).sum(dim=-1, keepdim=True)
    active = (h_norm2 > 1e-12) & (b < 0.0) & (s_norm2 > 0.0)
    gamma_ref = torch.where(active, b / (h_norm2 + eps), torch.zeros_like(b))
    p_s_ref = s_ref - gamma_ref * h
    k_ref = torch.where(active, p_s_ref.norm(dim=-1, keepdim=True) / s_ref.norm(dim=-1, keepdim=True).clamp_min(1e-30), torch.ones_like(b))

    assert _rel_err(s_e10_actual, k_ref * s_ref) < 1e-11

    # 3) Positive adversarial check: if k WERE NOT detached (differentiated through logits z),
    #    the gradient would differ significantly due to dk/dz!
    z_att = batch["logits"].detach().clone().requires_grad_(True)
    log_q_a = F.log_softmax(z_att, dim=-1)
    q_a = log_q_a.exp()
    slp_a = log_q_a.gather(-1, batch["responses"].unsqueeze(-1)).squeeze(-1)
    H_a = -(q_a * log_q_a).sum(dim=-1)
    # Differentiable h(z) = -q * (log q + H)
    h_a = -q_a * (log_q_a + H_a.unsqueeze(-1))
    h_n2_a = (h_a * h_a).sum(dim=-1)
    one_hot = F.one_hot(batch["responses"], num_classes=z_att.shape[-1]).to(dtype=torch.float64)
    v_a = one_hot - q_a
    v_n2_a = (v_a * v_a).sum(dim=-1)
    dh_a = (v_a * h_a).sum(dim=-1)
    c_s_det, _ = compute_opsd_ascent_coeff(
        slp_a, batch["teacher_log_probs"], batch["old_log_probs"], "skillsd", opsd_coef=opsd_coef
    )
    b_a = c_s_det * dh_a
    s_n2_a = (c_s_det * c_s_det) * v_n2_a
    act_a = (h_n2_a > 1e-12) & (b_a < 0.0) & (s_n2_a > 1e-12)
    cos2_a = torch.where(act_a, (b_a * b_a) / (s_n2_a.clamp_min(1e-30) * (h_n2_a + eps)), torch.zeros_like(b_a))
    k_attached = torch.where(act_a, torch.sqrt((1.0 - cos2_a).clamp_min(1e-12)), torch.ones_like(b_a))
    loss_attached = agg_loss(-k_attached * c_s_det * slp_a, batch["response_mask"], "token-mean")
    s_attached = -torch.autograd.grad(loss_attached, z_att)[0]
    distortion = _rel_err(s_attached, k_ref * s_ref)
    assert distortion > 1e-3, f"Expected large dk/dz distortion when k is attached, got {distortion}"


# ---------------------------------------------------------------------------
# 5. E08 & E09 Exact Trigger Verification + Section 5 Diagnostics + CLI Plan Tests
# ---------------------------------------------------------------------------


def test_e08_e09_exact_quadrant_triggers_and_section5_diagnostics():
    """Verify E08 (both_drop) and E09 (conflict) fire on exact quadrants (excluding a==0) and all Section 5 metrics."""
    torch.manual_seed(809)
    B, T, V = 2, 6, 32
    logits = torch.randn(B, T, V, dtype=torch.float64) * 1.2
    # Use argmax on every token so dh_unit < 0 => sign(a) = -sign(c_r), sign(b) = -sign(c_s)
    responses = logits.argmax(dim=-1)
    with torch.no_grad():
        lp = F.log_softmax(logits, dim=-1).gather(-1, responses.unsqueeze(-1)).squeeze(-1)
        old_lp = lp.clone()  # ratio == 1.0
        # 5 valid tokens per row hitting ALL 5 quadrants cleanly (plus 1 masked pad token at t=5):
        #   t=0: a < 0, b < 0   (both_drop)       -> E08 triggers, E09 does NOT
        #   t=1: a > 0, b < 0   (grpo_rise_opsd_drop / conflict) -> E09 triggers, E08 does NOT
        #   t=2: a < 0, b > 0   (grpo_drop_opsd_rise) -> neither triggers
        #   t=3: a > 0, b > 0   (both_rise)       -> neither triggers
        #   t=4: a == 0, b < 0  (grpo_zero_opsd_drop) -> neither triggers (strict a<0 / a>0!)
        #   t=5: masked pad
        adv = torch.tensor(
            [
                [+1.5, -1.5, +1.5, -1.5, 0.0, +9.9],
                [+2.0, -0.8, +0.9, -2.2, 0.0, -9.9],
            ],
            dtype=torch.float64,
        )
        dt = torch.tensor(
            [
                [+2.0, +2.0, -2.0, -2.0, +2.0, +5.0],
                [+1.8, +2.5, -1.5, -2.5, +1.5, -5.0],
            ],
            dtype=torch.float64,
        )
        teacher_lp = lp + dt
        mask = torch.ones(B, T, dtype=torch.float64)
        mask[:, 5] = 0.0

    batch = {
        "logits": logits,
        "responses": responses,
        "old_log_probs": old_lp,
        "teacher_log_probs": teacher_lp,
        "ref_log_probs": lp,
        "advantages": adv,
        "response_mask": mask,
        "cliprange_low": 0.2,
        "cliprange_high": 0.2,
        "clip_ratio_c": 3.0,
    }

    g_e03, _, _, m_e03 = _surrogate_grad(batch, "none", "skillsd", "token-mean")
    g_e04, _, _, m_e04 = _surrogate_grad(batch, "proj_opsd", "skillsd", "token-mean")
    g_e08, _, _, m_e08 = _surrogate_grad(batch, "proj_opsd_both_drop", "skillsd", "token-mean")
    g_e09, _, _, m_e09 = _surrogate_grad(batch, "proj_opsd_conflict", "skillsd", "token-mean")

    # Sanity: E04 actually modified t=0, t=1, t=4 (all b < 0 tokens)
    for t_idx in (0, 1, 4):
        assert (g_e04[:, t_idx] - g_e03[:, t_idx]).norm().item() > 1e-6

    # E08 (proj_opsd_both_drop): projects ONLY t=0 (a < 0 and b < 0)
    assert torch.allclose(g_e08[:, 0], g_e04[:, 0], atol=1e-13, rtol=0.0)
    assert torch.allclose(g_e08[:, 1:], g_e03[:, 1:], atol=1e-13, rtol=0.0)
    assert abs(m_e08["actor/code_proj_tok_ratio"] - 0.2) < 1e-12  # 2 / 10 valid tokens

    # E09 (proj_opsd_conflict): projects ONLY t=1 (a > 0 and b < 0)
    assert torch.allclose(g_e09[:, 1], g_e04[:, 1], atol=1e-13, rtol=0.0)
    assert torch.allclose(g_e09[:, 0], g_e03[:, 0], atol=1e-13, rtol=0.0)
    assert torch.allclose(g_e09[:, 2:], g_e03[:, 2:], atol=1e-13, rtol=0.0)
    assert abs(m_e09["actor/code_proj_tok_ratio"] - 0.2) < 1e-12  # 2 / 10 valid tokens

    # Exact decomposition on a != 0 tokens (t=0,1,2,3): (E08 - E03) + (E09 - E03) == (E04 - E03)
    lhs = (g_e08[:, :4] - g_e03[:, :4]) + (g_e09[:, :4] - g_e03[:, :4])
    rhs = g_e04[:, :4] - g_e03[:, :4]
    assert torch.allclose(lhs, rhs, atol=1e-13, rtol=0.0)
    # While on t=4 (a == 0, b < 0), E04 projects but neither E08 nor E09 does!
    assert (g_e04[:, 4] - g_e03[:, 4]).norm().item() > 1e-6
    assert torch.allclose(g_e08[:, 4], g_e03[:, 4], atol=1e-14, rtol=0.0)
    assert torch.allclose(g_e09[:, 4], g_e03[:, 4], atol=1e-14, rtol=0.0)

    # Verify ALL Section 5 diagnostics exist and match exact ground truth!
    required_keys = {
        "actor/branch_a_mean",
        "actor/branch_b_mean",
        "actor/branch_ab_mean",
        "actor/branch_r_norm2_mean",
        "actor/branch_s_norm2_mean",
        "actor/branch_sum_norm2_mean",
        "actor/branch_removed_norm2_mean",
        "actor/branch_cr_p50",
        "actor/branch_cr_p90",
        "actor/branch_cs_p50",
        "actor/branch_cs_p90",
        "actor/branch_both_drop_frac",
        "actor/branch_grpo_rise_opsd_drop_frac",
        "actor/branch_grpo_drop_opsd_rise_frac",
        "actor/branch_both_rise_frac",
        "actor/branch_grpo_zero_opsd_drop_frac",
        "actor/proj_skip_ratio",
        "actor/opsd_norm_match_k_mean",
    }
    for metrics_dict in (m_e03, m_e04, m_e08, m_e09):
        assert required_keys.issubset(metrics_dict.keys())
        assert abs(metrics_dict["actor/branch_both_drop_frac"] - 0.2) < 1e-12
        assert abs(metrics_dict["actor/branch_grpo_rise_opsd_drop_frac"] - 0.2) < 1e-12
        assert abs(metrics_dict["actor/branch_grpo_drop_opsd_rise_frac"] - 0.2) < 1e-12
        assert abs(metrics_dict["actor/branch_both_rise_frac"] - 0.2) < 1e-12
        assert abs(metrics_dict["actor/branch_grpo_zero_opsd_drop_frac"] - 0.2) < 1e-12

    # Verify compute_dual_branch_diagnostics matches projection_mode="none" diagnostics identically
    slp, ent, dqh, hn2, qn2, ex = _logits_to_lp_ent_stats(logits, responses)
    diag = compute_dual_branch_diagnostics(
        student_log_probs=slp,
        old_log_probs=old_lp,
        advantages=adv,
        response_mask=mask,
        dot_q_h=dqh,
        h_norm2=hn2,
        q_norm2=qn2,
        recipe="skillsd",
        teacher_log_probs=teacher_lp,
        entropy=ent,
        exact_entropy=ex,
    )
    for k in required_keys:
        assert abs(diag[k] - m_e03[k]) < 1e-12


def test_recipes_and_launch_cli_plan_e01_to_e10(tmp_path):
    """Verify cord/recipes.py specs and cord/launch.py CLI plan() for every arm E01-E10 across tasks & modes."""
    # Exact projection mode sync between cord/recipes.py and verl/trainer/ppo/cord_utils.py
    assert cord_recipes.PROJECTION_MODES == VALID_PROJECTION_MODES

    expected_e01_to_e10 = {
        # E01
        "pure_grpo": ("none", "none"),
        # E02
        "pure_grpo_proj": ("none", "proj_grpo"),
        # E03
        "skillsd_base": ("skillsd", "none"),
        # E04 (both canonical and alias)
        "skillsd_code_local": ("skillsd", "code"),
        "skillsd_proj_opsd": ("skillsd", "proj_opsd"),
        # E05
        "skillsd_proj_grpo": ("skillsd", "proj_grpo"),
        # E06
        "skillsd_proj_both": ("skillsd", "proj_both"),
        # E07
        "skillsd_proj_sum": ("skillsd", "proj_sum"),
        # E08
        "skillsd_proj_opsd_both_drop": ("skillsd", "proj_opsd_both_drop"),
        # E09
        "skillsd_proj_opsd_conflict": ("skillsd", "proj_opsd_conflict"),
        # E10
        "skillsd_opsd_norm_match": ("skillsd", "opsd_norm_match"),
    }

    p = cord_launch.parser()
    for method, (exp_recipe, exp_proj) in expected_e01_to_e10.items():
        assert method in cord_recipes.METHOD_SPECS
        assert method in cord_recipes.METHODS
        spec = cord_recipes.METHOD_SPECS[method]
        assert spec["recipe"] == exp_recipe
        assert spec["projection_mode"] == exp_proj

        for task in ("alfworld", "webshop"):
            args = p.parse_args(
                [
                    "train",
                    "--task",
                    task,
                    "--method",
                    method,
                    "--output-dir",
                    str(tmp_path / f"{task}-{method}"),
                ]
            )
            cmd, entries, train_size, val_size, checkpoint, values = cord_launch.plan(args, tmp_path / "run")
            assert values["+algorithm.cord.recipe"] == exp_recipe
            assert values["+algorithm.cord.projection_mode"] == exp_proj
            assert values["+algorithm.cord.code_eps"] == 1e-8
            assert values["+algorithm.cord.h_norm2_min"] == 1e-12
            # Reference KL must remain untouched and uniform across all E01-E10 arms
            assert values["actor_rollout_ref.actor.use_kl_loss"] is True
            assert values["actor_rollout_ref.actor.kl_loss_coef"] == 0.01
            assert values["actor_rollout_ref.actor.kl_loss_type"] == "low_var_kl"
            assert f'+algorithm.cord.recipe="{exp_recipe}"' in cmd
            assert f'+algorithm.cord.projection_mode="{exp_proj}"' in cmd
            assert "+algorithm.cord.h_norm2_min=1e-12" in cmd
            assert len(entries) == val_size

    # Verify CLI overrides (--projection, --code-eps, --code-h-norm2-min, --entropy-coeff) and evaluate mode
    args_override = p.parse_args(
        [
            "train",
            "--task",
            "alfworld",
            "--method",
            "skillsd_base",
            "--projection",
            "opsd_norm_match",
            "--code-eps",
            "1e-7",
            "--code-h-norm2-min",
            "1e-10",
            "--entropy-coeff",
            "0.002",
            "--output-dir",
            str(tmp_path / "override"),
        ]
    )
    cmd_ov, _, _, _, _, vals_ov = cord_launch.plan(args_override, tmp_path / "run_ov")
    assert vals_ov["+algorithm.cord.recipe"] == "skillsd"
    assert vals_ov["+algorithm.cord.projection_mode"] == "opsd_norm_match"
    assert vals_ov["+algorithm.cord.code_eps"] == 1e-7
    assert vals_ov["+algorithm.cord.h_norm2_min"] == 1e-10
    assert vals_ov["actor_rollout_ref.actor.entropy_coeff"] == 0.002
    assert '+algorithm.cord.projection_mode="opsd_norm_match"' in cmd_ov
    assert "+algorithm.cord.h_norm2_min=1e-10" in cmd_ov

    args_eval = p.parse_args(
        [
            "evaluate",
            "--task",
            "webshop",
            "--method",
            "pure_grpo_proj",
            "--output-dir",
            str(tmp_path / "eval_e02"),
        ]
    )
    _, _, _, _, _, vals_eval = cord_launch.plan(args_eval, tmp_path / "run_eval")
    assert vals_eval["trainer.val_only"] is True
    assert vals_eval["+algorithm.cord.recipe"] == "none"
    assert vals_eval["+algorithm.cord.projection_mode"] == "proj_grpo"

    # Backward compatibility of legacy/stage-A methods
    for legacy_method in ("skillsd_cord", "skillsd_code", "skillsd_code_causal", "skillsd_ent_bonus", "ep_rsi", "rsi_naive", "skillsd", "sdar"):
        assert legacy_method in cord_recipes.METHOD_SPECS


def test_invalid_mode_and_recipe_errors():
    """Invalid projection_mode, invalid recipe, or missing entropy when required must raise ValueError."""
    batch = _build_rich_mixed_batch(seed=1, dtype=torch.float64)
    with pytest.raises(ValueError, match="Unsupported dual-branch projection_mode"):
        _surrogate_grad(batch, "not_a_real_mode", "skillsd", "token-mean")
    with pytest.raises(ValueError, match="Unknown CORD recipe"):
        _surrogate_grad(batch, "proj_opsd", "unknown_recipe", "token-mean")
    with pytest.raises(ValueError, match="entropy tensor is required"):
        _surrogate_grad(batch, "proj_grpo", "skillsd", "token-mean", pass_entropy=False)


# ---------------------------------------------------------------------------
# 6. End-to-End DataParallelPPOActor.update_policy Integration Verification
# ---------------------------------------------------------------------------


class _AttrDict(dict):
    """Minimal OmegaConf-like config mapping supporting both attribute and .get() access."""

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc


class _MiniTensorBatch(dict):
    """Minimal TensorDict-like container supporting .split(), .to(), and .batch_size."""

    @property
    def batch_size(self):
        first = next(iter(self.values()))
        return first.shape

    def to(self, device):
        return _MiniTensorBatch({k: v.to(device) for k, v in self.items()})

    def split(self, size: int):
        n = next(iter(self.values())).shape[0]
        return [_MiniTensorBatch({k: v[i : i + size] for k, v in self.items()}) for i in range(0, n, size)]


class _MiniDataProto:
    def __init__(self, batch: dict, meta_info: dict):
        self.batch = _MiniTensorBatch(batch)
        self.non_tensor_batch = {}
        self.meta_info = dict(meta_info)

    def select(self, batch_keys=None, non_tensor_batch_keys=None):
        selected = {k: self.batch[k] for k in (batch_keys or [])}
        return _MiniDataProto(selected, self.meta_info)


class _TinyCausalLM(torch.nn.Module):
    """Tiny real-logit LM for end-to-end dp_actor.update_policy testing on CPU."""

    def __init__(self, vocab_size: int = 32, hidden_size: int = 16):
        super().__init__()
        self.emb = torch.nn.Embedding(vocab_size, hidden_size)
        self.head = torch.nn.Linear(hidden_size, vocab_size)

    def forward(self, input_ids, attention_mask=None, position_ids=None, use_cache=False, **kwargs):
        logits = self.head(self.emb(input_ids))
        return types.SimpleNamespace(logits=logits)


def test_dp_actor_update_policy_e01_to_e10_integration():
    """Verify DataParallelPPOActor.update_policy gating, untouched KL/entropy, and probe logs for E01/E02/E03/E04/E05/E10."""
    import verl.workers.actor.dp_actor as dp_actor_mod

    V, B, P_LEN, R_LEN = 32, 4, 3, 5
    torch.manual_seed(1234)
    base_model = _TinyCausalLM(vocab_size=V, hidden_size=16)
    base_state = {k: v.detach().clone() for k, v in base_model.state_dict().items()}

    input_ids = torch.randint(0, V, (B, P_LEN + R_LEN))
    attention_mask = torch.ones(B, P_LEN + R_LEN, dtype=torch.long)
    position_ids = torch.arange(P_LEN + R_LEN).unsqueeze(0).expand(B, -1)
    responses = input_ids[:, -R_LEN:].clone()

    with torch.no_grad():
        logits0 = base_model(input_ids=input_ids).logits[:, -R_LEN - 1 : -1, :]
        # Make responses predominantly argmax so GRPO & OPSD trigger projection cleanly
        argmax_resp = logits0.argmax(dim=-1)
        responses = argmax_resp
        input_ids = torch.cat([input_ids[:, :P_LEN], responses], dim=1)
        logits0 = base_model(input_ids=input_ids).logits[:, -R_LEN - 1 : -1, :]
        lp0 = F.log_softmax(logits0, dim=-1).gather(-1, responses.unsqueeze(-1)).squeeze(-1)
        old_lp = lp0 - 0.05
        teacher_lp = lp0 + 1.5
        ref_lp = lp0 - 0.4
        advantages = torch.tensor(
            [
                [1.4, -0.9, 1.2, 0.0, 1.1],
                [-1.3, 1.6, -0.7, 1.5, -1.0],
                [1.1, 1.3, -1.2, 0.8, 0.0],
                [0.9, -1.4, 1.7, -0.6, 1.2],
            ],
            dtype=torch.float32,
        )

    def _run_actor(
        use_cord_loss: bool,
        cord_recipe: str,
        cord_projection_mode: str,
        include_teacher: bool = True,
        use_kl_loss: bool = False,
        entropy_coeff: float = 0.0,
    ):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = _TinyCausalLM(vocab_size=V, hidden_size=16).to(device)
        model.load_state_dict({k: v.clone().to(device) for k, v in base_state.items()})
        opt = torch.optim.SGD(model.parameters(), lr=0.05)
        captured = {}
        orig_step = opt.step

        def _capture_step(*args, **kwargs):
            captured["grad"] = torch.cat([p.grad.detach().cpu().clone().reshape(-1) for p in model.parameters()])
            return orig_step(*args, **kwargs)

        opt.step = _capture_step
        cfg = _AttrDict(
            use_remove_padding=False,
            use_fused_kernels=False,
            ulysses_sequence_parallel_size=1,
            entropy_from_logits_with_chunking=False,
            entropy_checkpointing=False,
            use_cord_loss=use_cord_loss,
            cord_recipe=cord_recipe,
            cord_projection_mode=cord_projection_mode,
            code_eps=1e-8,
            code_h_norm2_min=1e-12,
            ppo_epochs=1,
            ppo_mini_batch_size=B,
            ppo_micro_batch_size_per_gpu=2,
            use_dynamic_bsz=False,
            clip_ratio=0.2,
            clip_ratio_low=0.2,
            clip_ratio_high=0.2,
            clip_ratio_c=3.0,
            entropy_coeff=entropy_coeff,
            loss_agg_mode="token-mean",
            policy_loss=_AttrDict(loss_mode="vanilla"),
            pg_loss_coef=1.0,
            use_kl_loss=use_kl_loss,
            kl_loss_coef=0.01,
            kl_loss_type="low_var_kl",
            grad_clip=1e6,
        )
        actor = dp_actor_mod.DataParallelPPOActor(config=cfg, actor_module=model, actor_optimizer=opt)
        batch_dict = {
            "responses": responses.clone(),
            "input_ids": input_ids.clone(),
            "attention_mask": attention_mask.clone(),
            "position_ids": position_ids.clone(),
            "old_log_probs": old_lp.clone(),
            "advantages": advantages.clone(),
        }
        if include_teacher:
            batch_dict["teacher_log_probs"] = teacher_lp.clone()
        if use_kl_loss:
            batch_dict["ref_log_prob"] = ref_lp.clone()
        dp = _MiniDataProto(batch_dict, meta_info={"temperature": 1.0, "multi_turn": False})
        # Disable bf16 autocast so fp32 parameter gradients can be compared at ~1e-4 relative accuracy
        # (with lambda=0.001, bf16's 7-bit mantissa quantizes OPSD grads on top of O(1) GRPO grads).
        with patch("torch.autocast", side_effect=lambda *a, **kw: contextlib.nullcontext()):
            metrics = actor.update_policy(dp)
        return captured["grad"], metrics

    # 1) E02 (pure_grpo_proj): recipe="none", use_cord_loss=False, projection_mode="proj_grpo", NO teacher_log_probs!
    g_e01, m_e01 = _run_actor(False, "none", "none", include_teacher=False)
    g_e02, m_e02 = _run_actor(False, "none", "proj_grpo", include_teacher=False)
    assert (g_e02 - g_e01).norm().item() > 1e-4, "E02 pure_grpo_proj must actively project GRPO even with recipe='none'"
    for m_dict in (m_e01, m_e02):
        assert "actor/branch_a_mean" in m_dict
        assert "actor/proj_skip_ratio" in m_dict
        assert "actor/actual_entropy_drift" in m_dict
        assert "actor/actual_logp_drift" in m_dict
        assert "actor/probe_pre_logp" in m_dict and "actor/probe_post_logp" in m_dict
        assert abs(m_dict["actor/actual_logp_drift"][0] - (m_dict["actor/probe_post_logp"][0] - m_dict["actor/probe_pre_logp"][0])) < 1e-7

    # 2) E03 (none), E04 (proj_opsd & code), E05 (proj_grpo), E10 (opsd_norm_match):
    g_e03, m_e03 = _run_actor(True, "skillsd", "none")
    g_e04, m_e04 = _run_actor(True, "skillsd", "proj_opsd")
    g_e04_code, _ = _run_actor(True, "skillsd", "code")
    g_e05, m_e05 = _run_actor(True, "skillsd", "proj_grpo")
    g_e10, m_e10 = _run_actor(True, "skillsd", "opsd_norm_match")

    # E04 proj_opsd == legacy code bit-for-bit inside dp_actor!
    assert _rel_err(g_e04, g_e04_code) < 1e-6
    # E05 - E02 == E03 - E01 (OPSD branch gradient in E05 identically matches E03 OPSD branch within fp32 precision!)
    assert _rel_err(g_e05 - g_e02, g_e03 - g_e01) < 5e-4
    # Section 5 diagnostics & probe logp/entropy drift logged in E03, E04, E05, E10 (even E10 with entropy_coeff=0!)
    for name, m_dict in (("E03", m_e03), ("E04", m_e04), ("E05", m_e05), ("E10", m_e10)):
        assert "actor/branch_both_drop_frac" in m_dict, f"Missing Section 5 diagnostics in {name}"
        assert "actor/actual_entropy_drift" in m_dict, f"Missing entropy drift probe in {name}"
        assert "actor/actual_logp_drift" in m_dict, f"Missing logp drift probe in {name}"

    # 3) Reference KL + static entropy_coeff are 100% untouched inside dp_actor.update_policy!
    g_e03_reg, _ = _run_actor(True, "skillsd", "none", use_kl_loss=True, entropy_coeff=0.005)
    reg_delta_ref = g_e03_reg - g_e03
    assert reg_delta_ref.norm().item() > 1e-4
    for mode, g_base in (("proj_opsd", g_e04), ("proj_grpo", g_e05), ("opsd_norm_match", g_e10)):
        g_reg, _ = _run_actor(True, "skillsd", mode, use_kl_loss=True, entropy_coeff=0.005)
        assert _rel_err(g_reg - g_base, reg_delta_ref) < 5e-4, f"dp_actor altered KL/entropy reg under {mode}"

    # 4) Validation errors fire even when use_cord_loss=False
    with pytest.raises(ValueError, match="Unknown cord_projection_mode"):
        _run_actor(False, "none", "bogus_mode", include_teacher=False)
    with pytest.raises(ValueError, match="Unknown CORD recipe"):
        _run_actor(False, "bogus_recipe", "none", include_teacher=False)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
