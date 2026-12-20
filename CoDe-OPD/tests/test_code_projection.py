"""Unit tests verifying exactness of the memory-free CoDe scalar surrogate."""

import torch
import torch.nn.functional as F

from verl.trainer.ppo.cord_utils import (
    compute_causal_group_future_entropy_adv,
    compute_closed_loop_probes,
    compute_code_distillation_loss,
    compute_code_vocab_stats,
)


def test_code_surrogate_exact_gradient_match_fp64():
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    B, T, V = 4, 12, 512
    eps = 1e-8

    logits = torch.randn(B, T, V, device=device, dtype=torch.float64) * 1.5
    logits[0, 0, 5] += 20.0  # near-one-hot
    logits[0, 1] = 0.0  # exact uniform (h_t == 0)
    logits.requires_grad_(True)

    responses = torch.randint(0, V, (B, T), device=device)
    responses[0, 0] = 5
    responses[0, 2] = logits[0, 2].argmax()
    responses[0, 3] = logits[0, 3].argmin()

    with torch.no_grad():
        lp0 = F.log_softmax(logits, dim=-1).gather(-1, responses.unsqueeze(-1)).squeeze(-1)
        teacher_lp = lp0 + torch.randn_like(lp0) * 1.2
        teacher_lp[1, 0] = lp0[1, 0] + 25.0  # -ell > 20 clamp
        teacher_lp[1, 1] = lp0[1, 1] - 5.0  # ell > 0
        old_lp = lp0 + torch.randn_like(lp0) * 0.5
        old_lp[2, 0] = lp0[2, 0] - 2.0  # ratio > 2 clamp
        old_lp[2, 1] = lp0[2, 1] - 12.0  # log_ratio > 10 & ratio > 2 clamp

    response_mask = torch.ones(B, T, device=device, dtype=torch.float64)
    response_mask[:, -2:] = 0.0

    # Explicit full-vocab reference projection
    log_q = F.log_softmax(logits, dim=-1)
    q = log_q.exp()
    s = log_q.gather(-1, responses.unsqueeze(-1)).squeeze(-1)
    H = -(q * log_q).sum(dim=-1)
    ell = s - teacher_lp
    base = torch.exp((-ell).clamp(max=20.0)) - 1.0 + ell
    ratio = torch.exp((s - old_lp).clamp(max=10.0)).clamp(max=2.0)
    psi = ratio * base
    loss_raw = (psi * response_mask).sum() / response_mask.sum()
    g_raw = torch.autograd.grad(loss_raw, logits, retain_graph=True)[0]
    g_H = torch.autograd.grad(H.sum(), logits, retain_graph=True)[0]
    d = -g_raw
    dot_dh_ref = (d * g_H).sum(dim=-1, keepdim=True)
    h_norm2_ref = (g_H * g_H).sum(dim=-1, keepdim=True)
    gamma_ref = torch.clamp(dot_dh_ref, max=0.0) / (h_norm2_ref + eps)
    g_ref = -(d - gamma_ref * g_H)

    # CoDe scalar surrogate (fp32 stats helper runs in fp32; check both fp32 and fp64)
    z2 = logits.detach().float().clone().requires_grad_(True)
    log_q2 = F.log_softmax(z2, dim=-1)
    s2 = log_q2.gather(-1, responses.unsqueeze(-1)).squeeze(-1)
    pd2 = F.softmax(z2, dim=-1)
    H2 = torch.logsumexp(z2, dim=-1) - (pd2 * z2).sum(dim=-1)
    dot_q_h, h_norm2, q_norm2, exact_ent = compute_code_vocab_stats(z2.reshape(-1, V), chunk_size=16)

    surrogate_loss, raw_val, code_metrics = compute_code_distillation_loss(
        student_log_probs=s2,
        entropy=H2,
        teacher_log_probs=teacher_lp.float(),
        old_log_probs=old_lp.float(),
        response_mask=response_mask.float(),
        dot_q_h=dot_q_h.view(B, T),
        h_norm2=h_norm2.view(B, T),
        q_norm2=q_norm2.view(B, T),
        exact_entropy=exact_ent.view(B, T),
        recipe="skillsd",
        loss_agg_mode="token-mean",
        eps=eps,
    )
    g_fast = torch.autograd.grad(surrogate_loss, z2)[0]

    rel_diff = (g_ref.float() - g_fast).norm().item() / (g_ref.float().norm().item() + 1e-12)
    assert torch.isfinite(g_fast).all(), "Non-finite CoDe gradient!"
    assert rel_diff < 1e-6, f"Relative gradient diff too large: {rel_diff}"
    assert abs(raw_val - loss_raw.item()) / (abs(loss_raw.item()) + 1e-12) < 1e-5
    assert 0.0 < code_metrics["actor/code_proj_tok_ratio"] < 1.0
    assert code_metrics["actor/code_post_crush_energy_ratio"] < 1e-5
    print(
        f"PASS v1 local: rel_diff={rel_diff:.3e}, proj_tok_ratio={code_metrics['actor/code_proj_tok_ratio']:.3f}, "
        f"removed_energy={code_metrics['actor/code_removed_energy_ratio']:.3f}, "
        f"post_crush={code_metrics['actor/code_post_crush_energy_ratio']:.3e}"
    )


def test_causal_code_surrogate_exact_gradient_match_fp64():
    """Verify exact gradient match for Causal-Group CoDe-OPD against full-vocab reference."""
    torch.manual_seed(123)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    B, T, V = 4, 10, 256
    eps = 1e-8

    logits = torch.randn(B, T, V, device=device, dtype=torch.float64) * 1.4
    logits[0, 0, 3] += 18.0  # near-one-hot
    logits[0, 1] = 0.0  # uniform (h_t == 0, non-zero causal adv tests v_norm2 branch!)
    logits.requires_grad_(True)

    responses = torch.randint(0, V, (B, T), device=device)
    responses[0, 0] = 3
    causal_adv = torch.randn(B, T, device=device, dtype=torch.float64) * 1.1
    causal_adv[0, 2] = 0.0  # exact reduction to v1
    causal_adv[0, 3] = -2.0  # strong early-stop penalty

    with torch.no_grad():
        lp0 = F.log_softmax(logits, dim=-1).gather(-1, responses.unsqueeze(-1)).squeeze(-1)
        teacher_lp = lp0 + torch.randn_like(lp0) * 1.3
        old_lp = lp0 + torch.randn_like(lp0) * 0.4

    response_mask = torch.ones(B, T, device=device, dtype=torch.float64)
    response_mask[:, -2:] = 0.0

    # Explicit full-vocab reference: g_hat^C = h_t + a_{i,t} * (e_{y_t} - q_t)
    log_q = F.log_softmax(logits, dim=-1)
    q = log_q.exp()
    s = log_q.gather(-1, responses.unsqueeze(-1)).squeeze(-1)
    H = -(q * log_q).sum(dim=-1)
    ell = s - teacher_lp
    base = torch.exp((-ell).clamp(max=20.0)) - 1.0 + ell
    ratio = torch.exp((s - old_lp).clamp(max=10.0)).clamp(max=2.0)
    psi = ratio * base
    loss_raw = (psi * response_mask).sum() / response_mask.sum()
    g_raw = torch.autograd.grad(loss_raw, logits, retain_graph=True)[0]
    g_H = torch.autograd.grad(H.sum(), logits, retain_graph=True)[0]
    one_hot = F.one_hot(responses, num_classes=V).to(dtype=torch.float64)
    g_causal = g_H + causal_adv.unsqueeze(-1) * (one_hot - q.detach())

    d = -g_raw
    dot_dg_ref = (d * g_causal).sum(dim=-1, keepdim=True)
    g_norm2_ref = (g_causal * g_causal).sum(dim=-1, keepdim=True)
    gamma_ref = torch.clamp(dot_dg_ref, max=0.0) / (g_norm2_ref + eps)
    g_ref = -(d - gamma_ref * g_causal)

    # Fast memory-free scalar surrogate
    z2 = logits.detach().float().clone().requires_grad_(True)
    log_q2 = F.log_softmax(z2, dim=-1)
    s2 = log_q2.gather(-1, responses.unsqueeze(-1)).squeeze(-1)
    pd2 = F.softmax(z2, dim=-1)
    H2 = torch.logsumexp(z2, dim=-1) - (pd2 * z2).sum(dim=-1)
    dot_q_h, h_norm2, q_norm2, exact_ent = compute_code_vocab_stats(z2.reshape(-1, V), chunk_size=16)

    surrogate_loss, raw_val, code_metrics = compute_code_distillation_loss(
        student_log_probs=s2,
        entropy=H2,
        teacher_log_probs=teacher_lp.float(),
        old_log_probs=old_lp.float(),
        response_mask=response_mask.float(),
        dot_q_h=dot_q_h.view(B, T),
        h_norm2=h_norm2.view(B, T),
        q_norm2=q_norm2.view(B, T),
        exact_entropy=exact_ent.view(B, T),
        recipe="skillsd",
        loss_agg_mode="token-mean",
        eps=eps,
        causal_adv=causal_adv.float(),
    )
    g_fast = torch.autograd.grad(surrogate_loss, z2)[0]

    rel_diff = (g_ref.float() - g_fast).norm().item() / (g_ref.float().norm().item() + 1e-12)
    assert torch.isfinite(g_fast).all(), "Non-finite Causal CoDe gradient!"
    assert rel_diff < 1e-6, f"Causal CoDe relative gradient diff too large: {rel_diff}"
    assert abs(raw_val - loss_raw.item()) / (abs(loss_raw.item()) + 1e-12) < 1e-5
    assert code_metrics["actor/code_post_crush_energy_ratio"] < 1e-5
    assert "actor/code_causal_only_intercept_frac" in code_metrics
    print(
        f"PASS v2 causal: rel_diff={rel_diff:.3e}, causal_neg_frac={code_metrics['actor/code_causal_flux_neg_frac']:.3f}, "
        f"causal_only_intercept={code_metrics['actor/code_causal_only_intercept_frac']:.3f}, "
        f"post_crush={code_metrics['actor/code_post_crush_energy_ratio']:.3e}"
    )


def test_early_termination_interception_vs_local():
    """Verify 2-action early-termination example: local CoDe passes it, Causal CoDe intercepts it."""
    p = torch.tensor([[0.80, 0.20]], dtype=torch.float32)
    z = torch.log(p).unsqueeze(1).clone().requires_grad_(True)  # (1, 1, 2)
    # Sampled action = B (index 1, early termination); teacher strongly prefers B (log_p_T > log_p_S)
    responses = torch.tensor([[1]])
    log_q = F.log_softmax(z, dim=-1)
    s = log_q.gather(-1, responses.unsqueeze(-1)).squeeze(-1)
    H = -(log_q.exp() * log_q).sum(dim=-1)
    teacher_lp = s.detach() + 1.0  # c_t > 0 (pushes action B up)
    old_lp = s.detach()
    mask = torch.ones_like(s)
    dot_q_h, h_norm2, q_norm2, exact_ent = compute_code_vocab_stats(z.reshape(-1, 2), chunk_size=2)

    # Local CoDe (v1): h_1^T d_B > 0 -> does NOT project (proj_tok_ratio == 0)
    _, _, m_local = compute_code_distillation_loss(
        s, H, teacher_lp, old_lp, mask, dot_q_h.view(1, 1), h_norm2.view(1, 1), q_norm2.view(1, 1),
        exact_entropy=exact_ent.view(1, 1), recipe="skillsd", causal_adv=None,
    )
    assert m_local["actor/code_proj_tok_ratio"] == 0.0

    # Causal CoDe (v2): action B has strong negative future-entropy advantage a_B = -1.6636 -> INTERCEPTS!
    _, _, m_causal = compute_code_distillation_loss(
        s, H, teacher_lp, old_lp, mask, dot_q_h.view(1, 1), h_norm2.view(1, 1), q_norm2.view(1, 1),
        exact_entropy=exact_ent.view(1, 1), recipe="skillsd", causal_adv=torch.tensor([[-1.6636]]),
    )
    assert m_causal["actor/code_proj_tok_ratio"] == 1.0
    assert m_causal["actor/code_causal_only_intercept_frac"] == 1.0
    print("PASS early-termination interception: v1 passed (0.0), v2 intercepted (1.0)")


def test_causal_group_loo_and_closed_loop_probes():
    """Verify multi-turn (traj_uid, turn_step) remaining entropy LOO & closed-loop probes."""
    # Prompt u0 has 2 trajectories:
    #   traj A (continuing): turn 0 -> turn 1 -> turn 2 (high future entropy at turn 0)
    #   traj B (early stop): turn 0 only (zero future turns -> negative causal adv at turn 0)
    entropys = torch.tensor([
        [0.5, 0.5, 0.5, 0.0],  # traj A, turn 0
        [0.8, 0.8, 0.0, 0.0],  # traj A, turn 1
        [0.9, 0.9, 0.0, 0.0],  # traj A, turn 2
        [0.5, 0.5, 0.5, 0.0],  # traj B, turn 0 (stops immediately!)
    ])
    mask = torch.tensor([
        [1, 1, 1, 0],
        [1, 1, 0, 0],
        [1, 1, 0, 0],
        [1, 1, 1, 0],
    ], dtype=torch.float32)
    uids = ["u0", "u0", "u0", "u0"]
    traj_uids = ["tA", "tA", "tA", "tB"]
    turn_steps = [0, 1, 2, 0]

    adv, metrics = compute_causal_group_future_entropy_adv(
        entropys, mask, uids, traj_uids, turn_steps, normalize=False, adv_scale=1.0, adv_clip=10.0
    )
    # At turn 0, continuing traj A must have strictly positive causal adv and early-stop traj B strictly negative,
    # AND exact symmetry holds at EVERY token t (zero positional bias)!
    assert adv[0, 0].item() > 0.5, f"Expected positive adv for continuing traj A, got {adv[0, 0].item()}"
    assert adv[3, 0].item() < -0.5, f"Expected negative adv for early-stop traj B, got {adv[3, 0].item()}"
    assert torch.allclose(adv[0, :3], -adv[3, :3], atol=1e-6)  # exact per-token zero-positional-bias symmetry!
    # Two identical trajectories must yield identically zero causal advantage at every token t.
    ident_adv, _ = compute_causal_group_future_entropy_adv(
        torch.tensor([[0.5, 0.8, 0.2], [0.5, 0.8, 0.2]]),
        torch.ones(2, 3),
        ["u0", "u0"], ["t0", "t1"], [0, 0],
        normalize=False, adv_scale=1.0, adv_clip=10.0,
    )
    assert ident_adv.abs().max().item() < 1e-7, f"Expected zero bias for identical trajectories, got {ident_adv}"

    # Closed-loop probes
    responses = torch.tensor([
        [10, 11, 12, 0],
        [20, 21, 0, 0],
        [30, 31, 0, 0],
        [10, 11, 12, 0],  # identical turn-0 action to traj A -> 50% unique at turn 0
    ])
    old_lp = torch.full_like(entropys, -2.5)  # prob = exp(-2.5) < 0.2 (low-prob)
    grpo_adv = torch.tensor([
        [1.0, 1.0, 1.0, 0.0],
        [1.0, 1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0, 0.0],
        [-1.0, -1.0, -1.0, 0.0],
    ])
    probes = compute_closed_loop_probes(
        responses=responses,
        response_mask=mask,
        old_log_probs=old_lp,
        advantages=grpo_adv,
        uids=uids,
        traj_uids=traj_uids,
        turn_steps=turn_steps,
        episode_lengths=[3, 3, 3, 1],
        episode_rewards=[1.0, 1.0, 1.0, 0.0],
        early_stop_turn_threshold=2,
    )
    assert abs(probes["rollout/turn0_unique_action_ratio"] - 0.5) < 1e-6
    assert abs(probes["rollout/early_stop_frac"] - 0.5) < 1e-6  # tB len=1 <= 2, tA len=3 > 2
    assert probes["grpo/zero_adv_group_frac"] == 0.0  # mixed group (1.0 vs 0.0)
    assert probes["grpo/low_prob_pos_adv_frac"] > 0.5
    print(f"PASS multi-turn LOO & probes: adv_A={adv[0,0].item():+.3f}, adv_B={adv[3,0].item():+.3f}, probes={probes}")


if __name__ == "__main__":
    test_code_surrogate_exact_gradient_match_fp64()
    test_causal_code_surrogate_exact_gradient_match_fp64()
    test_early_termination_interception_vs_local()
    test_causal_group_loo_and_closed_loop_probes()
