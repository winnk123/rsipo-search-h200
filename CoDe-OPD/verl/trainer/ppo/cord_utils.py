"""Fixed distillation recipes, mini-batch CORD projection, and per-token CoDe projection."""

import torch
import torch.nn.functional as F

from verl.trainer.ppo.core_algos import agg_loss


# The coefficient multiplies the auxiliary loss before gradient accumulation.
CORD_RECIPES = {
    "none": {"coefficient": 0.0, "estimator": "none", "gate_beta": 0.0},
    "skillsd": {"coefficient": 0.001, "estimator": "k3", "gate_beta": 0.0},
    "sdar": {"coefficient": 0.01, "estimator": "k1", "gate_beta": 5.0},
}

DUAL_BRANCH_PROJECTION_MODES = (
    "proj_opsd",
    "proj_grpo",
    "proj_both",
    "proj_sum",
    "proj_opsd_both_drop",
    "proj_opsd_conflict",
    "opsd_norm_match",
)

VALID_PROJECTION_MODES = (
    "none",
    "cord",
    "code",
    "code_causal",
    *DUAL_BRANCH_PROJECTION_MODES,
)


def compute_cord_loss(
    student_log_probs: torch.Tensor,
    teacher_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    recipe: str,
    loss_agg_mode: str = "token-mean",
) -> torch.Tensor:
    """Compute the selected base method's distillation loss.

    Skill-SD uses an importance-weighted k3 term with an importance-ratio cap
    of 2. SDAR uses the teacher/student log-probability gap with a detached
    confidence gate. Teacher and rollout probabilities are always detached.
    """
    if recipe not in CORD_RECIPES:
        raise ValueError(f"Unknown CORD recipe: {recipe}")
    teacher_log_probs = teacher_log_probs.detach()
    old_log_probs = old_log_probs.detach()
    ell = student_log_probs - teacher_log_probs
    if recipe == "skillsd":
        base = torch.exp((-ell).clamp(max=20.0)) - 1.0 + ell
        ratio = torch.exp((student_log_probs - old_log_probs).clamp(max=10.0)).clamp(max=2.0)
        per_token_loss = ratio * base
    else:
        gate = torch.sigmoid(5.0 * (teacher_log_probs - student_log_probs)).detach()
        per_token_loss = -ell * gate
    return agg_loss(loss_mat=per_token_loss, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)


@torch.no_grad()
def compute_code_vocab_stats(logits_2d: torch.Tensor, chunk_size: int = 256):
    """Compute detached per-token vocab statistics required for exact CoDe projection.

    For each token's student logits z_t with q_t = softmax(z_t) and entropy
    gradient h_t = dH(q_t)/dz_t = -q_t * (log q_t + H(q_t)), returns:
      - dot_q_h: sum_v q_t(v) * h_t(v) (float64 for cancellation-free near-one-hot precision)
      - h_norm2: sum_v h_t(v)^2
      - q_norm2: sum_v q_t(v)^2 (float64 via max-split)
      - exact_entropy: -sum_v q_t(v) * log q_t(v) (float64, avoids logsumexp - p*z cancellation)
    Computed chunk-by-chunk under torch.no_grad() for minimal VRAM.
    """
    n_tokens = logits_2d.shape[0]
    device = logits_2d.device
    dot_q_h = torch.empty(n_tokens, device=device, dtype=torch.float64)
    h_norm2 = torch.empty(n_tokens, device=device, dtype=torch.float64)
    q_norm2 = torch.empty(n_tokens, device=device, dtype=torch.float64)
    exact_entropy = torch.empty(n_tokens, device=device, dtype=torch.float64)
    is_fp64 = logits_2d.dtype == torch.float64
    for start in range(0, n_tokens, chunk_size):
        end = min(start + chunk_size, n_tokens)
        if is_fp64:
            z64 = logits_2d[start:end]
            log_q64 = F.log_softmax(z64, dim=-1)
            q64 = log_q64.exp()
            max_idx = z64.argmax(dim=-1, keepdim=True)
        else:
            z = logits_2d[start:end].float()
            log_q = F.log_softmax(z, dim=-1)
            q = log_q.exp()
            log_q64 = log_q.double()
            q64 = q.double()
            max_idx = z.argmax(dim=-1, keepdim=True)
        entropy64 = -(q64 * log_q64).sum(dim=-1, keepdim=True)
        h64 = -q64 * (log_q64 + entropy64)
        dot_q_h[start:end] = (q64 * h64).sum(dim=-1)
        h_norm2[start:end] = (h64 * h64).sum(dim=-1)
        exact_entropy[start:end] = entropy64.squeeze(-1)
        # Compute ||q_t||_2^2 in float64 using max-split to prevent catastrophic
        # cancellation in ||e_{y_t} - q_t||_2^2 on near-one-hot tokens.
        log_q_max = log_q64.gather(-1, max_idx).squeeze(-1)
        p_other_max = -torch.expm1(log_q_max)
        q_sq = q64.square()
        q_sq.scatter_(-1, max_idx, 0.0)
        q_rest_norm2 = q_sq.sum(dim=-1)
        q_norm2[start:end] = (1.0 - p_other_max).square() + q_rest_norm2
    return dot_q_h, h_norm2, q_norm2, exact_entropy


@torch.no_grad()
def compute_causal_group_future_entropy_adv(
    entropys: torch.Tensor,
    response_mask: torch.Tensor,
    uids,
    traj_uids,
    turn_steps,
    rho_tok: float = 0.99,
    rho_turn: float = 0.9,
    adv_scale: float = 0.5,
    adv_clip: float = 2.0,
    normalize: bool = True,
):
    """Compute within-prompt GRPO group LOO causal future-entropy advantage a_{i,t}.

    In multi-turn verl-agent batches, each row r is a single turn belonging to
    trajectory ``traj_uids[r]`` at turn index ``turn_steps[r]`` under prompt
    group ``uids[r]``. For each valid token t of row r, we compute:

      G_{r,t} = G_tok(r, t) + G_turn(r)

    where:
      - G_tok(r, t) = (1 / L_ref) * sum_{k > t} rho_tok^(k-t-1) m_{r,k} H_{r,k}
      - G_turn(r)   = sum_{tau' > tau_r} rho_turn^(tau' - tau_r - 1) * mean_H(traj, tau')

    Using per-turn mean entropy for future turns ensures early-terminating
    trajectories have G_turn = 0 while multi-turn continuing trajectories have
    O(1) positive future entropy without blowing up with response length.

    The leave-one-out group baseline c_{r}^{group} is averaged over all other
    rows j != r sharing the same (uid, turn_step). When a group has size 1,
    it falls back to the batch mean for that turn_step (or 0 if singleton).
    """
    from collections import defaultdict

    device = entropys.device
    n_rows, seq_len = entropys.shape
    ent_f = entropys.detach().float()
    mask_f = response_mask.detach().float()

    # 1. Per-row valid lengths & mean turn entropy.
    valid_lens = mask_f.sum(dim=-1)  # (N,)
    mean_turn_ent = (ent_f * mask_f).sum(dim=-1) / valid_lens.clamp_min(1.0)  # (N,)
    valid_rows_mask = valid_lens > 0
    l_ref = valid_lens[valid_rows_mask].mean().clamp_min(1.0) if valid_rows_mask.any() else torch.tensor(1.0, device=device)

    # 2. Within-turn strictly-future discounted token entropy (normalized by l_ref).
    g_tok = torch.zeros_like(ent_f)
    if seq_len > 1:
        running = torch.zeros(n_rows, device=device, dtype=torch.float32)
        for t in range(seq_len - 2, -1, -1):
            running = ent_f[:, t + 1] * mask_f[:, t + 1] + rho_tok * running
            g_tok[:, t] = running / l_ref

    # 3. Cross-turn strictly-future discounted entropy across subsequent turns of same traj_uid.
    #    Deduplicate by (traj_uid, turn_step) so adjust_batch(..., mode="copy") duplicates
    #    never double-count a turn as its own future turn or leak into its own LOO baseline.
    mean_ent_cpu = mean_turn_ent.cpu().tolist()
    unique_turn_rep = {}  # (traj_uid, turn_step) -> representative row index
    traj_to_unique = defaultdict(list)
    for r in range(n_rows):
        tt_key = (str(traj_uids[r]), int(turn_steps[r]))
        if tt_key not in unique_turn_rep:
            unique_turn_rep[tt_key] = r
            traj_to_unique[str(traj_uids[r])].append((int(turn_steps[r]), r))

    g_turn_by_tt = {}
    for t_uid, pairs in traj_to_unique.items():
        pairs.sort(key=lambda item: item[0])
        running_turn = 0.0
        for t_step, r in reversed(pairs):
            g_turn_by_tt[(t_uid, t_step)] = running_turn
            running_turn = mean_ent_cpu[r] + rho_turn * running_turn

    g_turn_cpu = [g_turn_by_tt[(str(traj_uids[r]), int(turn_steps[r]))] for r in range(n_rows)]
    g_turn = torch.tensor(g_turn_cpu, device=device, dtype=torch.float32).unsqueeze(-1)  # (N, 1)
    g_total = (g_tok + g_turn) * mask_f  # (N, T)

    # 4. Position-matched within-prompt (uid, turn_step) leave-one-out baseline over
    #    deduplicated trajectories (unique traj_uid per (uid, turn_step)).
    group_rows = defaultdict(list)
    turn_rows = defaultdict(list)
    for tt_key, rep_r in unique_turn_rep.items():
        key = (str(uids[rep_r]), int(turn_steps[rep_r]))
        group_rows[key].append(rep_r)
        turn_rows[int(turn_steps[rep_r])].append(rep_r)

    baseline_turn_by_tt = {}
    raw_tok_adv_by_tt = {}
    for key, idxs in group_rows.items():
        if len(idxs) >= 2:
            total_turn = sum(g_turn_cpu[i] for i in idxs)
            denom = float(len(idxs) - 1)
            idx_t = torch.tensor(idxs, device=device, dtype=torch.long)
            sub_g = g_tok.index_select(0, idx_t)       # (M, T)
            sub_m = mask_f.index_select(0, idx_t)      # (M, T)
            sum_g = (sub_g * sub_m).sum(dim=0, keepdim=True)  # (1, T)
            cnt_m = sub_m.sum(dim=0, keepdim=True)            # (1, T)
            other_cnt = cnt_m - sub_m                         # (M, T)
            other_sum = sum_g - (sub_g * sub_m)               # (M, T)
            loo_tok = torch.where(other_cnt > 0.0, other_sum / other_cnt.clamp_min(1.0), sub_g)
            tok_adv_mat = (sub_g - loo_tok) * sub_m
            for local_i, r in enumerate(idxs):
                tt_key = (str(traj_uids[r]), int(turn_steps[r]))
                baseline_turn_by_tt[tt_key] = (total_turn - g_turn_cpu[r]) / denom
                raw_tok_adv_by_tt[tt_key] = tok_adv_mat[local_i]
        else:
            r = idxs[0]
            tt_key = (str(traj_uids[r]), int(turn_steps[r]))
            t_idxs = turn_rows[int(turn_steps[r])]
            if len(t_idxs) >= 2:
                total_t = sum(g_turn_cpu[i] for i in t_idxs)
                baseline_turn_by_tt[tt_key] = (total_t - g_turn_cpu[r]) / float(len(t_idxs) - 1)
            else:
                baseline_turn_by_tt[tt_key] = g_turn_cpu[r]
            raw_tok_adv_by_tt[tt_key] = torch.zeros_like(g_tok[r])

    baseline_turn_cpu = [baseline_turn_by_tt[(str(traj_uids[r]), int(turn_steps[r]))] for r in range(n_rows)]
    baseline_turn = torch.tensor(baseline_turn_cpu, device=device, dtype=torch.float32).unsqueeze(-1)
    raw_tok_adv = torch.stack([raw_tok_adv_by_tt[(str(traj_uids[r]), int(turn_steps[r]))] for r in range(n_rows)], dim=0)
    raw_adv = ((g_turn - baseline_turn) + raw_tok_adv) * mask_f

    valid_mask_bool = mask_f > 0.0
    if valid_mask_bool.any():
        valid_vals = raw_adv[valid_mask_bool]
        raw_std = valid_vals.std(unbiased=False).item()
        if normalize and raw_std > 1e-6:
            scaled_adv = (raw_adv / (raw_std + 1e-6)) * adv_scale
        else:
            scaled_adv = raw_adv * adv_scale
        if adv_clip is not None and adv_clip > 0.0:
            scaled_adv = scaled_adv.clamp(min=-adv_clip, max=adv_clip)
        scaled_adv = scaled_adv * mask_f
        neg_frac = (scaled_adv[valid_mask_bool] < 0.0).float().mean().item()
        abs_mean = scaled_adv[valid_mask_bool].abs().mean().item()
        mean_future_g = g_total[valid_mask_bool].mean().item()
    else:
        scaled_adv = torch.zeros_like(raw_adv)
        raw_std = 0.0
        neg_frac = 0.0
        abs_mean = 0.0
        mean_future_g = 0.0

    probe_metrics = {
        "actor/causal_future_ent_mean": mean_future_g,
        "actor/causal_adv_raw_std": raw_std,
        "actor/causal_adv_abs_mean": abs_mean,
        "actor/causal_adv_neg_frac": neg_frac,
    }
    return scaled_adv, probe_metrics


@torch.no_grad()
def compute_closed_loop_probes(
    responses: torch.Tensor,
    response_mask: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    uids,
    traj_uids,
    turn_steps,
    episode_lengths=None,
    episode_rewards=None,
    early_stop_turn_threshold: int = 3,
    low_prob_threshold: float = 0.2,
):
    """Compute the 4 closed-loop rollout distribution diagnostic probes per step.

    Returns scalar metrics covering:
      - Step 2 (Rollout contraction): group_unique_action_ratio, turn0_unique_action_ratio, early_stop_frac
      - Step 3 (GRPO advantage degeneration): zero_adv_group_frac, zero_adv_fail_frac,
        zero_adv_pass_frac, low_prob_pos_adv_frac
    """
    from collections import defaultdict

    n_rows = responses.shape[0]
    mask_f = response_mask.detach().float()
    mask_bool = mask_f > 0.0

    # 1. Within-group action diversity across (uid, turn_step) and specifically turn 0.
    #    Deduplicate by (traj_uid, turn_step) so adjust_batch copy-padding does not deflate diversity.
    resp_cpu = responses.detach().cpu().tolist()
    mask_cpu = mask_bool.cpu().tolist()
    group_actions = defaultdict(list)
    turn0_actions = defaultdict(list)
    seen_tt = set()
    for r in range(n_rows):
        tt_key = (str(traj_uids[r]), int(turn_steps[r]))
        if tt_key in seen_tt:
            continue
        seen_tt.add(tt_key)
        toks = tuple(tok for tok, m in zip(resp_cpu[r], mask_cpu[r]) if m)
        uid_s = str(uids[r])
        t_step = int(turn_steps[r])
        group_actions[(uid_s, t_step)].append(toks)
        if t_step == 0:
            turn0_actions[uid_s].append(toks)

    group_ratios = [len(set(v)) / len(v) for v in group_actions.values() if len(v) >= 2]
    turn0_ratios = [len(set(v)) / len(v) for v in turn0_actions.values() if len(v) >= 2]
    group_unique_ratio = sum(group_ratios) / len(group_ratios) if group_ratios else 1.0
    turn0_unique_ratio = sum(turn0_ratios) / len(turn0_ratios) if turn0_ratios else 1.0

    # 2. Per-trajectory episode length (early-stop fraction) & per-uid GRPO zero-advantage groups.
    traj_meta = {}
    for r in range(n_rows):
        t_id = str(traj_uids[r])
        if t_id not in traj_meta:
            ep_len = float(episode_lengths[r]) if episode_lengths is not None else float(int(turn_steps[r]) + 1)
            ep_rew = float(episode_rewards[r]) if episode_rewards is not None else 0.0
            traj_meta[t_id] = (str(uids[r]), ep_len, ep_rew)
        elif episode_lengths is None:
            uid_s, prev_len, prev_rew = traj_meta[t_id]
            traj_meta[t_id] = (uid_s, max(prev_len, float(int(turn_steps[r]) + 1)), prev_rew)

    if traj_meta:
        early_stop_frac = sum(1 for _, ep_len, _ in traj_meta.values() if ep_len <= early_stop_turn_threshold) / len(traj_meta)
    else:
        early_stop_frac = 0.0

    uid_rewards = defaultdict(list)
    for uid_s, _, ep_rew in traj_meta.values():
        uid_rewards[uid_s].append(ep_rew)

    n_groups = max(len(uid_rewards), 1)
    zero_adv_groups = 0
    zero_adv_fail = 0
    zero_adv_pass = 0
    for rews in uid_rewards.values():
        r_min, r_max = min(rews), max(rews)
        if (r_max - r_min) < 1e-6:
            zero_adv_groups += 1
            if r_max <= 0.0:
                zero_adv_fail += 1
            else:
                zero_adv_pass += 1

    # 3. Quadrant III exploration tokens: low probability & strictly positive advantage.
    if mask_bool.any():
        probs = torch.exp(old_log_probs.detach().float().clamp(max=0.0))
        adv_f = advantages.detach().float()
        q3 = (probs < low_prob_threshold) & (adv_f > 0.0) & mask_bool
        low_prob_pos_adv_frac = q3.float().sum().item() / mask_f.sum().clamp_min(1.0).item()
    else:
        low_prob_pos_adv_frac = 0.0

    return {
        "rollout/group_unique_action_ratio": float(group_unique_ratio),
        "rollout/turn0_unique_action_ratio": float(turn0_unique_ratio),
        "rollout/early_stop_frac": float(early_stop_frac),
        "grpo/zero_adv_group_frac": float(zero_adv_groups / n_groups),
        "grpo/zero_adv_fail_frac": float(zero_adv_fail / n_groups),
        "grpo/zero_adv_pass_frac": float(zero_adv_pass / n_groups),
        "grpo/low_prob_pos_adv_frac": float(low_prob_pos_adv_frac),
    }


def compute_code_distillation_loss(
    student_log_probs: torch.Tensor,
    entropy: torch.Tensor,
    teacher_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    dot_q_h: torch.Tensor,
    h_norm2: torch.Tensor,
    q_norm2: torch.Tensor,
    recipe: str = "skillsd",
    loss_agg_mode: str = "token-mean",
    eps: float = 1e-8,
    causal_adv: torch.Tensor = None,
    exact_entropy: torch.Tensor = None,
):
    """Exact one-sided Confidence-Decoupled (CoDe) surrogate distillation loss.

    Supports both:
      - Local CoDe-OPD (causal_adv is None): projects against local entropy
        gradient h_t = dH(q_t)/dz_t when d_t^T h_t < 0.
      - Causal-Group CoDe-OPD (causal_adv = a_{i,t}): projects against the
        causal trajectory entropy gradient g_hat_t^C = h_t + a_{i,t}(e_{y_t} - q_t)
        when d_t^T g_hat_t^C < 0:

            d_tilde_t = d_t - gamma_t * g_hat_t^C,
            gamma_t   = min(0, d_t^T g_hat_t^C) / (||g_hat_t^C||^2 + eps) <= 0.

    The exact memory-free scalar surrogate loss:

        psi_tilde_t = -sg(c_t - gamma_t * a_{i,t}) * s_t + sg(gamma_t) * H(q_t)

    has exact gradient -d_tilde_t with respect to student logits z_t without
    retaining any vocab-sized tensor in the autograd graph, and reduces
    identically to Local CoDe-OPD when a_{i,t} = 0.
    """
    if recipe not in CORD_RECIPES:
        raise ValueError(f"Unknown CORD recipe: {recipe}")

    with torch.no_grad():
        s_det = student_log_probs.detach().float()
        h_det = entropy.detach().float()
        t_det = teacher_log_probs.detach().float()
        o_det = old_log_probs.detach().float()
        mask_f = response_mask.float()
        mask_bool = mask_f > 0.0

        ell = s_det - t_det
        if recipe == "skillsd":
            neg_ell = -ell
            exp_neg_ell = torch.exp(neg_ell.clamp(max=20.0))
            base = exp_neg_ell - 1.0 + ell
            dbase_ds = 1.0 - torch.where(neg_ell <= 20.0, exp_neg_ell, torch.zeros_like(exp_neg_ell))
            log_ratio = s_det - o_det
            raw_ratio = torch.exp(log_ratio.clamp(max=10.0))
            ratio = raw_ratio.clamp(max=2.0)
            dratio_ds = torch.where(raw_ratio < 2.0, raw_ratio, torch.zeros_like(raw_ratio))
            raw_per_token_loss = ratio * base
            c_t = -(dratio_ds * base + ratio * dbase_ds)
        else:
            gate = torch.sigmoid(5.0 * (t_det - s_det))
            raw_per_token_loss = -ell * gate
            c_t = gate

        raw_distill_loss = agg_loss(
            loss_mat=raw_per_token_loss, loss_mask=mask_f, loss_agg_mode=loss_agg_mode
        ).item()

        s64 = s_det.double()
        h64 = exact_entropy.detach().double() if exact_entropy is not None else h_det.double()
        q_y64 = torch.exp(s64)
        p_other64 = -torch.expm1(s64)
        h_y64 = -q_y64 * (s64 + h64)
        dh_unit = (h_y64 - dot_q_h.double()).float()
        h_norm2_f = h_norm2.float()
        v_norm2 = (p_other64 * p_other64 + (q_norm2.double() - q_y64 * q_y64)).clamp_min(0.0).float()

        if causal_adv is not None:
            a_det = causal_adv.detach().float()
            dot_dg = c_t * (dh_unit + a_det * v_norm2)
            g_norm2 = (h_norm2_f + 2.0 * a_det * dh_unit + (a_det * a_det) * v_norm2).clamp_min(0.0)
        else:
            a_det = torch.zeros_like(c_t)
            dot_dg = c_t * dh_unit
            g_norm2 = h_norm2_f

        gamma_t = torch.clamp(dot_dg, max=0.0) / (g_norm2 + eps)

        # Diagnostic energy statistics over valid response tokens.
        d_norm2 = (c_t * c_t) * v_norm2
        removed_energy = (gamma_t * gamma_t) * g_norm2
        neg_dot = torch.clamp(dot_dg, max=0.0)
        raw_crush_energy = (neg_dot * neg_dot) / (g_norm2 + eps)
        post_dot = dot_dg - gamma_t * g_norm2
        post_neg_dot = torch.clamp(post_dot, max=0.0)
        post_crush_energy = (post_neg_dot * post_neg_dot) / (g_norm2 + eps)

        valid_tokens = mask_f.sum().clamp_min(1.0)
        total_d_energy = (d_norm2 * mask_f).sum().clamp_min(1e-12)
        proj_tok_ratio = ((dot_dg < 0.0) & mask_bool).float().sum() / valid_tokens
        removed_energy_ratio = (removed_energy * mask_f).sum() / total_d_energy
        raw_crush_energy_ratio = (raw_crush_energy * mask_f).sum() / total_d_energy
        post_crush_energy_ratio = (post_crush_energy * mask_f).sum() / total_d_energy
        mean_entropy = (h_det * mask_f).sum() / valid_tokens
        eff_c_t = c_t - gamma_t * a_det
        causal_only_intercept = (
            ((c_t * dh_unit >= 0.0) & (dot_dg < 0.0) & mask_bool).float().sum() / valid_tokens
            if causal_adv is not None
            else None
        )

    surrogate_per_token = -eff_c_t * student_log_probs.float() + gamma_t * entropy.float()
    surrogate_loss = agg_loss(loss_mat=surrogate_per_token, loss_mask=response_mask.float(), loss_agg_mode=loss_agg_mode)

    code_metrics = {
        "actor/code_proj_tok_ratio": proj_tok_ratio.item(),
        "actor/code_removed_energy_ratio": removed_energy_ratio.item(),
        "actor/code_raw_crush_energy_ratio": raw_crush_energy_ratio.item(),
        "actor/code_post_crush_energy_ratio": post_crush_energy_ratio.item(),
        "actor/code_mean_entropy": mean_entropy.item(),
    }
    if causal_adv is not None:
        code_metrics["actor/code_causal_flux_neg_frac"] = proj_tok_ratio.item()
        code_metrics["actor/code_causal_only_intercept_frac"] = causal_only_intercept.item()
    return surrogate_loss, raw_distill_loss, code_metrics


@torch.no_grad()
def compute_grpo_ascent_coeff(
    old_log_prob: torch.Tensor,
    log_prob: torch.Tensor,
    advantages: torch.Tensor,
    cliprange: float = 0.2,
    cliprange_low: float = None,
    cliprange_high: float = None,
    clip_ratio_c: float = 3.0,
    pg_loss_coef: float = 1.0,
) -> torch.Tensor:
    """Compute exact per-token GRPO/PPO ascent coefficient c_{r,t}.

    Matches the exact active-branch derivative of ``compute_policy_loss`` in
    ``verl.trainer.ppo.core_algos`` including asymmetric ``cliprange_low`` /
    ``cliprange_high``, dual-clip ``clip_ratio_c`` for ``advantages < 0``,
    zero-advantage tokens, PyTorch boundary tie-breaking, and ``pg_loss_coef``:

        r_t = -d(pg_loss_coef * L_GRPO_t) / dz_t = c_{r,t} * (e_{y_t} - p_t).

    Does NOT include entropy bonus or reference KL terms.
    """
    assert clip_ratio_c > 1.0, (
        f"The lower bound of clip_ratio_c for dual-clip PPO should be greater than 1.0, got {clip_ratio_c}."
    )
    if cliprange_low is None:
        cliprange_low = cliprange
    if cliprange_high is None:
        cliprange_high = cliprange

    work_dtype = torch.float64 if log_prob.dtype == torch.float64 else torch.float32
    lp = log_prob.detach().to(work_dtype)
    olp = old_log_prob.detach().to(work_dtype)
    adv = advantages.detach().to(work_dtype)

    ratio = torch.exp(lp - olp)
    low_bound = 1.0 - cliprange_low
    high_bound = 1.0 + cliprange_high

    pg_losses1 = -adv * ratio
    clipped_ratio = torch.clamp(ratio, low_bound, high_bound)
    pg_losses2 = -adv * clipped_ratio
    clip_pg_losses1 = torch.maximum(pg_losses1, pg_losses2)
    pg_losses3 = -adv * clip_ratio_c

    # Exact derivatives d(loss_branch) / d(log_prob) matching PyTorch autograd.
    zeros = torch.zeros_like(pg_losses1)
    d1 = pg_losses1  # d(-adv * ratio)/d(log_prob) == -adv * ratio
    in_clip = (ratio >= low_bound) & (ratio <= high_bound)
    d2 = torch.where(in_clip, pg_losses1, zeros)

    d_clip1 = torch.where(
        pg_losses1 > pg_losses2,
        d1,
        torch.where(pg_losses2 > pg_losses1, d2, 0.5 * (d1 + d2)),
    )
    # d(pg_losses3)/d(log_prob) == 0 since pg_losses3 = -adv * clip_ratio_c.
    d_clip2 = torch.where(
        clip_pg_losses1 < pg_losses3,
        d_clip1,
        torch.where(pg_losses3 < clip_pg_losses1, zeros, 0.5 * d_clip1),
    )

    d_pg = torch.where(adv < 0.0, d_clip2, d_clip1)
    d_pg = torch.where(adv == 0.0, zeros, d_pg)

    c_r = (-float(pg_loss_coef)) * d_pg
    return c_r.double()


@torch.no_grad()
def compute_opsd_ascent_coeff(
    student_log_probs: torch.Tensor,
    teacher_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    recipe: str,
    opsd_coef: float = None,
):
    """Compute exact per-token OPSD ascent coefficient c_{s,t} and raw loss.

    Matches ``compute_cord_loss`` for ``none``, ``skillsd`` (importance-weighted
    k3 with ratio cap 2 and ``-ell`` cap 20), and ``sdar`` (detached sigmoid
    gate), scaled by ``lambda = CORD_RECIPES[recipe]["coefficient"]`` (or
    ``opsd_coef`` if explicitly provided):

        s_t = -d(lambda * L_OPSD_t) / dz_t = c_{s,t} * (e_{y_t} - p_t).

    Returns ``(c_s, raw_per_token_loss)`` in float64, where
    ``raw_per_token_loss`` is unweighted by ``lambda``.
    """
    if recipe not in CORD_RECIPES:
        raise ValueError(f"Unknown CORD recipe: {recipe}")
    coeff = float(CORD_RECIPES[recipe]["coefficient"] if opsd_coef is None else opsd_coef)
    if recipe == "none" or coeff == 0.0 or teacher_log_probs is None:
        zeros = torch.zeros_like(student_log_probs, dtype=torch.float64)
        return zeros, zeros

    work_dtype = torch.float64 if student_log_probs.dtype == torch.float64 else torch.float32
    s_det = student_log_probs.detach().to(work_dtype)
    t_det = teacher_log_probs.detach().to(work_dtype)
    o_det = old_log_probs.detach().to(work_dtype)
    ell = s_det - t_det

    if recipe == "skillsd":
        neg_ell = -ell
        exp_neg_ell = torch.exp(neg_ell.clamp(max=20.0))
        base = exp_neg_ell - 1.0 + ell
        dbase_ds = 1.0 - torch.where(neg_ell <= 20.0, exp_neg_ell, torch.zeros_like(exp_neg_ell))
        log_ratio = s_det - o_det
        raw_ratio = torch.exp(log_ratio.clamp(max=10.0))
        ratio = raw_ratio.clamp(max=2.0)
        dratio_ds = torch.where(
            (log_ratio <= 10.0) & (raw_ratio <= 2.0),
            raw_ratio,
            torch.zeros_like(raw_ratio),
        )
        raw_per_token_loss = ratio * base
        c_s_unscaled = -(dratio_ds * base + ratio * dbase_ds)
    else:
        gate = torch.sigmoid(5.0 * (t_det - s_det))
        raw_per_token_loss = -ell * gate
        c_s_unscaled = gate

    c_s = coeff * c_s_unscaled
    return c_s.double(), raw_per_token_loss.double()


@torch.no_grad()
def _compute_dual_branch_plan(
    student_log_probs: torch.Tensor,
    entropy: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    dot_q_h: torch.Tensor,
    h_norm2: torch.Tensor,
    q_norm2: torch.Tensor,
    projection_mode: str = "proj_opsd",
    recipe: str = "skillsd",
    teacher_log_probs: torch.Tensor = None,
    exact_entropy: torch.Tensor = None,
    cliprange: float = 0.2,
    cliprange_low: float = None,
    cliprange_high: float = None,
    clip_ratio_c: float = 3.0,
    pg_loss_coef: float = 1.0,
    loss_agg_mode: str = "token-mean",
    eps: float = 1e-8,
    h_norm2_min: float = 1e-12,
    s_norm2_min: float = 0.0,
    opsd_coef: float = None,
):
    """Compute detached dual-branch surrogate coefficients and Section 5 diagnostics."""
    allowed_modes = ("none", "code", *DUAL_BRANCH_PROJECTION_MODES)
    if projection_mode not in allowed_modes:
        raise ValueError(f"Unsupported dual-branch projection_mode: {projection_mode}")
    if recipe not in CORD_RECIPES:
        raise ValueError(f"Unknown CORD recipe: {recipe}")

    mask_f = response_mask.detach().double()
    mask_bool = mask_f > 0.0
    has_valid = bool(mask_bool.any().item())

    c_r = compute_grpo_ascent_coeff(
        old_log_prob=old_log_probs,
        log_prob=student_log_probs,
        advantages=advantages,
        cliprange=cliprange,
        cliprange_low=cliprange_low,
        cliprange_high=cliprange_high,
        clip_ratio_c=clip_ratio_c,
        pg_loss_coef=pg_loss_coef,
    )
    c_s, raw_per_token_loss = compute_opsd_ascent_coeff(
        student_log_probs=student_log_probs,
        teacher_log_probs=teacher_log_probs,
        old_log_probs=old_log_probs,
        recipe=recipe,
        opsd_coef=opsd_coef,
    )

    if has_valid and recipe != "none" and teacher_log_probs is not None:
        raw_distill_loss = agg_loss(
            loss_mat=raw_per_token_loss,
            loss_mask=mask_f,
            loss_agg_mode=loss_agg_mode,
        ).item()
    else:
        raw_distill_loss = 0.0

    # Exact float64 logit-space geometry:
    #   dh_unit = (e_{y_t} - p_t)^T h_t = h_y - dot_q_h
    #   v_norm2 = ||e_{y_t} - p_t||_2^2  (max-split cancellation-free)
    s64 = student_log_probs.detach().double()
    if exact_entropy is not None:
        h64 = exact_entropy.detach().double()
    elif entropy is not None:
        h64 = entropy.detach().double()
    else:
        raise ValueError("Either exact_entropy or entropy must be provided.")
    q_y64 = torch.exp(s64)
    p_other64 = -torch.expm1(s64)
    h_y64 = -q_y64 * (s64 + h64)
    dh_unit = h_y64 - dot_q_h.detach().double()
    v_norm2 = (p_other64 * p_other64 + (q_norm2.detach().double() - q_y64 * q_y64)).clamp_min(0.0)
    h_norm2_64 = h_norm2.detach().double().clamp_min(0.0)

    a = c_r * dh_unit
    b = c_s * dh_unit
    ab = a * b
    c_sum = c_r + c_s
    dot_sum = a + b

    r_norm2 = (c_r * c_r) * v_norm2
    s_norm2 = (c_s * c_s) * v_norm2
    sum_norm2 = (c_sum * c_sum) * v_norm2

    valid_h = h_norm2_64 > float(h_norm2_min)
    denom = h_norm2_64 + float(eps)
    zeros = torch.zeros_like(a)
    ones = torch.ones_like(a)

    k_t = ones
    if projection_mode == "none":
        proj_active = torch.zeros_like(valid_h)
        c_eff = c_sum
        gamma_eff = zeros
        removed_norm2 = zeros
        target_norm2 = sum_norm2
        target_dot = dot_sum
    elif projection_mode in ("code", "proj_opsd"):
        proj_active = valid_h & (c_s != 0.0) & (b < 0.0)
        gamma_eff = torch.where(proj_active, b / denom, zeros)
        c_eff = c_sum
        removed_norm2 = (gamma_eff * gamma_eff) * h_norm2_64
        target_norm2 = s_norm2
        target_dot = b
    elif projection_mode == "proj_grpo":
        proj_active = valid_h & (c_r != 0.0) & (a < 0.0)
        gamma_eff = torch.where(proj_active, a / denom, zeros)
        c_eff = c_sum
        removed_norm2 = (gamma_eff * gamma_eff) * h_norm2_64
        target_norm2 = r_norm2
        target_dot = a
    elif projection_mode == "proj_both":
        proj_r = valid_h & (c_r != 0.0) & (a < 0.0)
        proj_s = valid_h & (c_s != 0.0) & (b < 0.0)
        gamma_r = torch.where(proj_r, a / denom, zeros)
        gamma_s = torch.where(proj_s, b / denom, zeros)
        proj_active = proj_r | proj_s
        gamma_eff = gamma_r + gamma_s
        c_eff = c_sum
        removed_norm2 = (gamma_eff * gamma_eff) * h_norm2_64
        target_norm2 = sum_norm2
        target_dot = dot_sum
    elif projection_mode == "proj_sum":
        proj_active = valid_h & (c_sum != 0.0) & (dot_sum < 0.0)
        gamma_eff = torch.where(proj_active, dot_sum / denom, zeros)
        c_eff = c_sum
        removed_norm2 = (gamma_eff * gamma_eff) * h_norm2_64
        target_norm2 = sum_norm2
        target_dot = dot_sum
    elif projection_mode == "proj_opsd_both_drop":
        proj_active = valid_h & (c_s != 0.0) & (a < 0.0) & (b < 0.0)
        gamma_eff = torch.where(proj_active, b / denom, zeros)
        c_eff = c_sum
        removed_norm2 = (gamma_eff * gamma_eff) * h_norm2_64
        target_norm2 = s_norm2
        target_dot = b
    elif projection_mode == "proj_opsd_conflict":
        proj_active = valid_h & (c_s != 0.0) & (a > 0.0) & (b < 0.0)
        gamma_eff = torch.where(proj_active, b / denom, zeros)
        c_eff = c_sum
        removed_norm2 = (gamma_eff * gamma_eff) * h_norm2_64
        target_norm2 = s_norm2
        target_dot = b
    elif projection_mode == "opsd_norm_match":
        # Exact scale-invariant, cancellation-free norm match: ||k * s||^2 == ||P(s)||^2.
        # Expanding ||s - (b / (h^2 + eps)) h||^2 / ||s||^2 cancels c_s^2 (including lambda^2)
        # and avoids 1 - (1 - O(eps^2)) cancellation on near-collinear tokens:
        #   k^2 = (max(0, h^2 - dh_unit^2 / v_norm2) * (h^2 + 2*eps) + eps^2) / (h^2 + eps)^2.
        proj_active = valid_h & (c_s != 0.0) & (b < 0.0) & (v_norm2 > 1e-30)
        if s_norm2_min > 0.0:
            proj_active = proj_active & (s_norm2 > float(s_norm2_min))
        safe_v_norm2 = torch.where(proj_active, v_norm2, ones)
        safe_denom = torch.where(proj_active, denom, ones)
        eps_f = float(eps)
        perp_h2 = (h_norm2_64 - (dh_unit * dh_unit) / safe_v_norm2).clamp_min(0.0)
        k_sq = (perp_h2 * (h_norm2_64 + 2.0 * eps_f) + eps_f * eps_f) / (safe_denom * safe_denom)
        k_t = torch.where(proj_active, torch.sqrt(k_sq.clamp(min=0.0, max=1.0)), ones)
        c_eff = c_r + k_t * c_s
        gamma_eff = zeros
        removed_norm2 = ((1.0 - k_t) * (1.0 - k_t)) * s_norm2
        target_norm2 = s_norm2
        target_dot = b
    else:
        raise ValueError(f"Unsupported dual-branch projection_mode: {projection_mode}")

    if has_valid:
        valid_tokens = mask_f.sum().clamp_min(1.0)
        a_mean = (a * mask_f).sum() / valid_tokens
        b_mean = (b * mask_f).sum() / valid_tokens
        ab_mean = (ab * mask_f).sum() / valid_tokens
        r_norm2_mean = (r_norm2 * mask_f).sum() / valid_tokens
        s_norm2_mean = (s_norm2 * mask_f).sum() / valid_tokens
        sum_norm2_mean = (sum_norm2 * mask_f).sum() / valid_tokens
        removed_norm2_mean = (removed_norm2 * mask_f).sum() / valid_tokens

        cr_abs_valid = c_r[mask_bool].abs()
        cs_abs_valid = c_s[mask_bool].abs()
        cr_p50 = torch.quantile(cr_abs_valid, 0.5).item()
        cr_p90 = torch.quantile(cr_abs_valid, 0.9).item()
        cs_p50 = torch.quantile(cs_abs_valid, 0.5).item()
        cs_p90 = torch.quantile(cs_abs_valid, 0.9).item()

        both_drop_frac = (((a < 0.0) & (b < 0.0)) & mask_bool).double().sum() / valid_tokens
        grpo_rise_opsd_drop_frac = (((a > 0.0) & (b < 0.0)) & mask_bool).double().sum() / valid_tokens
        grpo_drop_opsd_rise_frac = (((a < 0.0) & (b > 0.0)) & mask_bool).double().sum() / valid_tokens
        both_rise_frac = (((a > 0.0) & (b > 0.0)) & mask_bool).double().sum() / valid_tokens
        grpo_zero_opsd_drop_frac = (((a == 0.0) & (b < 0.0)) & mask_bool).double().sum() / valid_tokens

        proj_skip_ratio = ((~valid_h) & mask_bool).double().sum() / valid_tokens
        k_mean = (k_t * mask_f).sum() / valid_tokens

        # Legacy CoDe summary diagnostics for backward compatibility with dashboards.
        proj_tok_ratio = (proj_active & mask_bool).double().sum() / valid_tokens
        total_target_energy = (target_norm2 * mask_f).sum()
        if total_target_energy.item() > 1e-30:
            removed_energy_ratio = ((removed_norm2 * mask_f).sum() / total_target_energy).item()
            neg_target_dot = torch.clamp(target_dot, max=0.0)
            raw_crush = torch.where(valid_h, (neg_target_dot * neg_target_dot) / denom, zeros)
            raw_crush_ratio = ((raw_crush * mask_f).sum() / total_target_energy).item()
            if projection_mode == "opsd_norm_match":
                post_dot = k_t * target_dot
            else:
                post_dot = target_dot - gamma_eff * h_norm2_64
            post_neg_dot = torch.clamp(post_dot, max=0.0)
            post_crush = torch.where(valid_h, (post_neg_dot * post_neg_dot) / denom, zeros)
            post_crush_ratio = ((post_crush * mask_f).sum() / total_target_energy).item()
        else:
            removed_energy_ratio = 0.0
            raw_crush_ratio = 0.0
            post_crush_ratio = 0.0
        mean_entropy = (h64 * mask_f).sum() / valid_tokens

        metrics = {
            "actor/branch_a_mean": a_mean.item(),
            "actor/branch_b_mean": b_mean.item(),
            "actor/branch_ab_mean": ab_mean.item(),
            "actor/branch_r_norm2_mean": r_norm2_mean.item(),
            "actor/branch_s_norm2_mean": s_norm2_mean.item(),
            "actor/branch_sum_norm2_mean": sum_norm2_mean.item(),
            "actor/branch_removed_norm2_mean": removed_norm2_mean.item(),
            "actor/branch_cr_p50": cr_p50,
            "actor/branch_cr_p90": cr_p90,
            "actor/branch_cs_p50": cs_p50,
            "actor/branch_cs_p90": cs_p90,
            "actor/branch_both_drop_frac": both_drop_frac.item(),
            "actor/branch_grpo_rise_opsd_drop_frac": grpo_rise_opsd_drop_frac.item(),
            "actor/branch_grpo_drop_opsd_rise_frac": grpo_drop_opsd_rise_frac.item(),
            "actor/branch_both_rise_frac": both_rise_frac.item(),
            "actor/branch_grpo_zero_opsd_drop_frac": grpo_zero_opsd_drop_frac.item(),
            "actor/proj_skip_ratio": proj_skip_ratio.item(),
            "actor/opsd_norm_match_k_mean": k_mean.item(),
            "actor/code_proj_tok_ratio": proj_tok_ratio.item(),
            "actor/code_removed_energy_ratio": removed_energy_ratio,
            "actor/code_raw_crush_energy_ratio": raw_crush_ratio,
            "actor/code_post_crush_energy_ratio": post_crush_ratio,
            "actor/code_mean_entropy": mean_entropy.item(),
        }
    else:
        metrics = {
            "actor/branch_a_mean": 0.0,
            "actor/branch_b_mean": 0.0,
            "actor/branch_ab_mean": 0.0,
            "actor/branch_r_norm2_mean": 0.0,
            "actor/branch_s_norm2_mean": 0.0,
            "actor/branch_sum_norm2_mean": 0.0,
            "actor/branch_removed_norm2_mean": 0.0,
            "actor/branch_cr_p50": 0.0,
            "actor/branch_cr_p90": 0.0,
            "actor/branch_cs_p50": 0.0,
            "actor/branch_cs_p90": 0.0,
            "actor/branch_both_drop_frac": 0.0,
            "actor/branch_grpo_rise_opsd_drop_frac": 0.0,
            "actor/branch_grpo_drop_opsd_rise_frac": 0.0,
            "actor/branch_both_rise_frac": 0.0,
            "actor/branch_grpo_zero_opsd_drop_frac": 0.0,
            "actor/proj_skip_ratio": 0.0,
            "actor/opsd_norm_match_k_mean": 1.0,
            "actor/code_proj_tok_ratio": 0.0,
            "actor/code_removed_energy_ratio": 0.0,
            "actor/code_raw_crush_energy_ratio": 0.0,
            "actor/code_post_crush_energy_ratio": 0.0,
            "actor/code_mean_entropy": 0.0,
        }

    return c_eff, gamma_eff, raw_distill_loss, metrics


@torch.no_grad()
def compute_dual_branch_diagnostics(
    student_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    dot_q_h: torch.Tensor,
    h_norm2: torch.Tensor,
    q_norm2: torch.Tensor,
    recipe: str = "none",
    teacher_log_probs: torch.Tensor = None,
    entropy: torch.Tensor = None,
    exact_entropy: torch.Tensor = None,
    cliprange: float = 0.2,
    cliprange_low: float = None,
    cliprange_high: float = None,
    clip_ratio_c: float = 3.0,
    pg_loss_coef: float = 1.0,
    loss_agg_mode: str = "token-mean",
    eps: float = 1e-8,
    h_norm2_min: float = 1e-12,
    s_norm2_min: float = 0.0,
    opsd_coef: float = None,
):
    """Compute Section 5 dual-branch diagnostics without modifying the loss graph."""
    _, _, _, metrics = _compute_dual_branch_plan(
        student_log_probs=student_log_probs,
        entropy=entropy,
        old_log_probs=old_log_probs,
        advantages=advantages,
        response_mask=response_mask,
        dot_q_h=dot_q_h,
        h_norm2=h_norm2,
        q_norm2=q_norm2,
        projection_mode="none",
        recipe=recipe,
        teacher_log_probs=teacher_log_probs,
        exact_entropy=exact_entropy,
        cliprange=cliprange,
        cliprange_low=cliprange_low,
        cliprange_high=cliprange_high,
        clip_ratio_c=clip_ratio_c,
        pg_loss_coef=pg_loss_coef,
        loss_agg_mode=loss_agg_mode,
        eps=eps,
        h_norm2_min=h_norm2_min,
        s_norm2_min=s_norm2_min,
        opsd_coef=opsd_coef,
    )
    return metrics


def compute_dual_branch_surrogate_loss(
    student_log_probs: torch.Tensor,
    entropy: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    dot_q_h: torch.Tensor,
    h_norm2: torch.Tensor,
    q_norm2: torch.Tensor,
    projection_mode: str = "proj_opsd",
    recipe: str = "skillsd",
    teacher_log_probs: torch.Tensor = None,
    exact_entropy: torch.Tensor = None,
    cliprange: float = 0.2,
    cliprange_low: float = None,
    cliprange_high: float = None,
    clip_ratio_c: float = 3.0,
    pg_loss_coef: float = 1.0,
    loss_agg_mode: str = "token-mean",
    eps: float = 1e-8,
    h_norm2_min: float = 1e-12,
    s_norm2_min: float = 0.0,
    opsd_coef: float = None,
):
    """Exact zero-extra-VRAM dual-branch entropy projection & norm-match surrogate.

    Replaces ``pg_loss * pg_loss_coef + distillation_loss * lambda`` with the
    exact scalar surrogate aggregated via ``agg_loss(..., loss_agg_mode)``:

        surrogate_t = -sg(c_eff_t) * log_prob_t + sg(gamma_eff_t) * entropy_t

    while leaving ``-entropy_loss * entropy_coeff + kl_loss * kl_loss_coef``
    completely untouched in the caller.

    Supported ``projection_mode`` values:
      - ``none``:                r + s  (E01 / E03)
      - ``code`` / ``proj_opsd``: r + P(s)  (E04)
      - ``proj_grpo``:           P(r) + s  (E05 / E02 when recipe="none")
      - ``proj_both``:           P(r) + P(s)  (E06)
      - ``proj_sum``:            P(r + s)  (E07)
      - ``proj_opsd_both_drop``: r + P(s) when (a < 0 and b < 0) else r + s  (E08)
      - ``proj_opsd_conflict``:  r + P(s) when (a > 0 and b < 0) else r + s  (E09)
      - ``opsd_norm_match``:     r + k * s (detached k, gamma_eff = 0)  (E10)
    """
    needs_entropy_grad = projection_mode not in ("none", "opsd_norm_match")
    if needs_entropy_grad and entropy is None:
        raise ValueError(f"entropy tensor is required for projection_mode={projection_mode!r}")

    c_eff, gamma_eff, raw_distill_loss, metrics = _compute_dual_branch_plan(
        student_log_probs=student_log_probs,
        entropy=entropy,
        old_log_probs=old_log_probs,
        advantages=advantages,
        response_mask=response_mask,
        dot_q_h=dot_q_h,
        h_norm2=h_norm2,
        q_norm2=q_norm2,
        projection_mode=projection_mode,
        recipe=recipe,
        teacher_log_probs=teacher_log_probs,
        exact_entropy=exact_entropy,
        cliprange=cliprange,
        cliprange_low=cliprange_low,
        cliprange_high=cliprange_high,
        clip_ratio_c=clip_ratio_c,
        pg_loss_coef=pg_loss_coef,
        loss_agg_mode=loss_agg_mode,
        eps=eps,
        h_norm2_min=h_norm2_min,
        s_norm2_min=s_norm2_min,
        opsd_coef=opsd_coef,
    )

    out_dtype = torch.float64 if student_log_probs.dtype == torch.float64 else torch.float32
    c_eff_out = c_eff.to(dtype=out_dtype)
    if needs_entropy_grad:
        gamma_eff_out = gamma_eff.to(dtype=out_dtype)
        surrogate_per_token = -c_eff_out * student_log_probs.to(dtype=out_dtype) + gamma_eff_out * entropy.to(dtype=out_dtype)
    else:
        surrogate_per_token = -c_eff_out * student_log_probs.to(dtype=out_dtype)

    surrogate_loss = agg_loss(
        loss_mat=surrogate_per_token,
        loss_mask=response_mask.to(dtype=out_dtype),
        loss_agg_mode=loss_agg_mode,
    )
    return surrogate_loss, raw_distill_loss, metrics


def combine_cord_gradients(parameters, main_grads, auxiliary_grads):
    """Combine accumulated gradient shards, protecting the first objective.

    The auxiliary gradients already include the fixed loss coefficient.
    For a negative global inner product, remove their component along the
    first objective: g = g_main + g_aux - <g_main,g_aux>/||g_main||² g_main.
    Otherwise use their sum. Statistics are reduced across FSDP shards once;
    clipping and the optimizer step happen after this function returns.
    """
    if not (len(parameters) == len(main_grads) == len(auxiliary_grads)):
        raise ValueError("Parameter and gradient lists must have matching lengths")
    metrics = {"actor/cord_projection_applied": 0.0, "actor/cord_cosine": 0.0}
    grad = next((g for grads in (main_grads, auxiliary_grads) for g in grads if g is not None), None)
    if grad is None:
        for parameter in parameters:
            parameter.grad = None
        return metrics

    main_sq = torch.zeros((), device=grad.device, dtype=torch.float32)
    aux_sq = torch.zeros_like(main_sq)
    dot = torch.zeros_like(main_sq)
    for main, auxiliary in zip(main_grads, auxiliary_grads):
        main = main.detach().float() if main is not None else None
        auxiliary = auxiliary.detach().float() if auxiliary is not None else None
        if main is not None:
            main_sq = main_sq + torch.sum(main * main)
        if auxiliary is not None:
            aux_sq = aux_sq + torch.sum(auxiliary * auxiliary)
        if main is not None and auxiliary is not None:
            dot = dot + torch.sum(main * auxiliary)
    totals = torch.stack([main_sq, aux_sq, dot])
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.all_reduce(totals, op=torch.distributed.ReduceOp.SUM)
    main_sq, aux_sq, dot = totals.unbind()
    eps = 1e-12
    applied = main_sq.item() > eps and dot.item() < 0.0
    coefficient = dot / (main_sq + eps) if applied else torch.zeros_like(dot)
    for parameter, main, auxiliary in zip(parameters, main_grads, auxiliary_grads):
        combined = main.clone() if main is not None else None
        if auxiliary is not None:
            projected = auxiliary
            if applied and main is not None:
                projected = auxiliary - coefficient.to(device=auxiliary.device, dtype=auxiliary.dtype) * main
            combined = projected.clone() if combined is None else combined + projected
        parameter.grad = combined
    cosine = dot / (main_sq.clamp_min(0).sqrt() * aux_sq.clamp_min(0).sqrt() + eps)
    metrics["actor/cord_projection_applied"] = float(applied)
    metrics["actor/cord_cosine"] = cosine.item()
    return metrics
