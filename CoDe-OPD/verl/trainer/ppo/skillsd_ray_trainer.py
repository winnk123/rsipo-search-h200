"""Training loop for skill-conditioned self-distillation with CORD."""

from pprint import pprint

import numpy as np
import ray
import torch
from tqdm import tqdm

from verl import DataProto
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from verl.trainer.ppo.cord_utils import (
    compute_causal_group_future_entropy_adv,
    compute_closed_loop_probes,
)
from verl.trainer.ppo.core_algos import agg_loss
from verl.trainer.ppo.ray_trainer import (
    _timer,
    apply_invalid_action_penalty,
    apply_kl_penalty,
    compute_advantage,
    compute_response_mask,
)
from verl.trainer.ppo.reward import compute_reward, compute_reward_async
from verl.trainer.ppo.rlsd_ray_trainer import RLSDRayTrainer
from verl.utils.metric import reduce_metrics
from verl.trainer.ppo.metric_utils import (
    compute_data_metrics,
    compute_throughout_metrics,
    compute_timing_metrics,
)

from agent_system.multi_turn_rollout import adjust_batch


class SkillSDRayTrainer(RLSDRayTrainer):
    """
    Skill-conditioned self-distillation trainer.

    Keeps the original GRPO advantages unchanged and passes teacher_log_probs
    to the actor, where the SDL loss is computed inside update_policy().
    Optionally runs the EP-RSI outer-loop skill evolver every `evolve_freq` steps.
    """

    def __init__(self, *args, rsi_evolver=None, rsi_snapshot_dir=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.rsi_evolver = rsi_evolver
        self.rsi_snapshot_dir = rsi_snapshot_dir
        self._rsi_lp_cache = {}

    def _infer_rsi_category(self, prompt_text: str, data_source=None, gamefile=None) -> str:
        if self.skill_provider is None:
            return "general_skills"
        if gamefile is not None:
            gf = str(gamefile)
            for task_type, skill_name in self.skill_provider.task_to_skill.items():
                if task_type in gf:
                    return skill_name
        text_lower = prompt_text.lower()
        for task_type, keywords in self.skill_provider.task_keywords.items():
            if keywords and any(kw in text_lower for kw in keywords):
                return self.skill_provider.task_to_skill.get(task_type, task_type)
        if data_source is not None:
            ds = str(data_source).lower()
            for task_type in self.skill_provider.task_to_skill:
                if task_type in ds:
                    return self.skill_provider.task_to_skill[task_type]
        return "other" if "other" in self.skill_provider.skill_contents else "general_skills"

    def _record_rsi_step(self, batch: DataProto) -> None:
        if self.rsi_evolver is None:
            return
        input_ids = batch.batch["input_ids"].detach().cpu()
        attention_mask = batch.batch["attention_mask"].detach().cpu()
        responses = batch.batch["responses"].detach().cpu()
        response_mask = batch.batch["response_mask"].detach().cpu()
        old_log_probs = batch.batch["old_log_probs"].detach().cpu()
        n_rows = input_ids.size(0)
        resp_len = responses.size(1)
        prompt_len = input_ids.size(1) - resp_len

        uids = batch.non_tensor_batch.get("uid", np.arange(n_rows))
        traj_uids = batch.non_tensor_batch.get("traj_uid", np.arange(n_rows))
        turn_steps = batch.non_tensor_batch.get("turn_step", np.zeros(n_rows, dtype=np.int64))
        ep_rewards = batch.non_tensor_batch.get("episode_rewards", np.zeros(n_rows, dtype=np.float32))
        data_sources = batch.non_tensor_batch.get("data_source", [None] * n_rows)
        gamefiles = batch.non_tensor_batch.get("gamefile", [None] * n_rows)

        observations = []
        actions = []
        categories = []
        successes = []
        prompt_ids_list = []
        attn_masks_list = []
        response_ids_list = []
        ep_rew_arr = np.asarray(ep_rewards, dtype=np.float32)
        success_thresh = 5.0 if (ep_rew_arr.size > 0 and float(np.max(ep_rew_arr)) > 1.5) else 0.5
        for i in range(n_rows):
            p_ids = input_ids[i, :prompt_len]
            p_mask = attention_mask[i, :prompt_len]
            valid_p = p_ids[p_mask.bool()]
            prompt_text = self.tokenizer.decode(valid_p, skip_special_tokens=True)
            valid_r = responses[i][response_mask[i].bool()]
            action_text = self.tokenizer.decode(valid_r, skip_special_tokens=True)

            observations.append(prompt_text[-1200:])
            actions.append(action_text)
            categories.append(self._infer_rsi_category(prompt_text, data_sources[i], gamefiles[i]))
            rew = float(ep_rew_arr[i])
            successes.append(1.0 if rew >= success_thresh else 0.0)
            prompt_ids_list.append(input_ids[i])
            attn_masks_list.append(attention_mask[i])
            response_ids_list.append(responses[i])

        self.rsi_evolver.add_step_batch(
            step=self.global_steps,
            uids=uids,
            traj_uids=traj_uids,
            turn_steps=turn_steps,
            categories=categories,
            texts_or_actions=actions,
            observations=observations,
            successes=successes,
            rewards=[float(r) for r in ep_rewards],
            old_log_probs=[old_log_probs[i] for i in range(n_rows)],
            response_masks=[response_mask[i] for i in range(n_rows)],
            prompt_ids=prompt_ids_list,
            attention_masks=attn_masks_list,
            response_ids=response_ids_list,
            data_sources=list(data_sources),
            gamefiles=list(gamefiles),
        )

    def _score_rsi_candidate(
        self,
        category: str,
        candidate_skill_text: str,
        base_skill_text: str,
        pos_trajs,
        neg_trajs,
    ) -> float:
        from verl.trainer.ppo.ep_rsi_evolver import compute_exploration_weighted_contrastive_gain

        input_ids_list, attn_list, resp_list, mask_list, old_lp_list, is_pos_list, ds_list, gf_list = [], [], [], [], [], [], [], []
        for is_pos, traj in [(True, t) for t in pos_trajs] + [(False, t) for t in neg_trajs]:
            if not traj.prompt_ids or not traj.attention_masks or not traj.response_ids:
                continue
            for p_ids, a_mask, r_ids, r_mask, o_lp in zip(
                traj.prompt_ids, traj.attention_masks, traj.response_ids, traj.response_masks, traj.old_log_probs
            ):
                input_ids_list.append(p_ids)
                attn_list.append(a_mask)
                resp_list.append(r_ids)
                mask_list.append(r_mask)
                old_lp_list.append(o_lp)
                is_pos_list.append(is_pos)
                ds_list.append(traj.data_source)
                gf_list.append(traj.gamefile)

        if not input_ids_list:
            return 0.0

        # Pad variable-length tensors safely across steps (left-pad prompts, right-pad responses).
        pad_id = getattr(self.tokenizer, "pad_token_id", 0) or 0
        max_resp_len = max(r.size(0) for r in resp_list)
        max_prompt_len = max(inp.size(0) - r.size(0) for inp, r in zip(input_ids_list, resp_list))
        norm_inp, norm_attn, norm_resp, norm_mask, norm_old_lp = [], [], [], [], []
        for inp, att, r_ids, r_m, o_lp in zip(input_ids_list, attn_list, resp_list, mask_list, old_lp_list):
            p_len = inp.size(0) - r_ids.size(0)
            p_ids, p_att = inp[:p_len], att[:p_len]
            r_att = att[p_len:]
            if p_len < max_prompt_len:
                pad_p = max_prompt_len - p_len
                p_ids = torch.cat([torch.full((pad_p,), pad_id, dtype=p_ids.dtype), p_ids])
                p_att = torch.cat([torch.zeros(pad_p, dtype=p_att.dtype), p_att])
            if r_ids.size(0) < max_resp_len:
                pad_r = max_resp_len - r_ids.size(0)
                r_ids = torch.cat([r_ids, torch.full((pad_r,), pad_id, dtype=r_ids.dtype)])
                r_att = torch.cat([r_att, torch.zeros(pad_r, dtype=r_att.dtype)])
                r_m = torch.cat([r_m, torch.zeros(pad_r, dtype=r_m.dtype)])
                o_lp = torch.cat([o_lp, torch.zeros(pad_r, dtype=o_lp.dtype)])
            norm_inp.append(torch.cat([p_ids, r_ids]))
            norm_attn.append(torch.cat([p_att, r_att]))
            norm_resp.append(r_ids)
            norm_mask.append(r_m)
            norm_old_lp.append(o_lp)

        non_tensors = {}
        if any(x is not None for x in ds_list):
            non_tensors["data_source"] = np.array(ds_list, dtype=object)
        if any(x is not None for x in gf_list):
            non_tensors["gamefile"] = np.array(gf_list, dtype=object)

        eval_dp = DataProto.from_dict(
            tensors={
                "input_ids": torch.stack(norm_inp, dim=0),
                "attention_mask": torch.stack(norm_attn, dim=0),
                "responses": torch.stack(norm_resp, dim=0),
            },
            non_tensors=non_tensors,
        )
        world_size = getattr(self.actor_rollout_wg, "world_size", self.resource_pool_manager.get_n_gpus())
        padded_dp, pad_size = pad_dataproto_to_divisor(eval_dp, world_size)

        skill_key = self.skill_provider.task_to_skill.get(category, category)
        orig_text = self.skill_provider.skill_contents.get(skill_key, base_skill_text)

        def _cached_teacher_lp(skill_text: str) -> torch.Tensor:
            ckey = (self.global_steps, skill_key, len(norm_inp), hash(skill_text))
            if ckey in self._rsi_lp_cache:
                return self._rsi_lp_cache[ckey]
            self.skill_provider.skill_contents[skill_key] = skill_text
            lp_padded = self._compute_teacher_log_probs(padded_dp)
            lp_out = unpad_dataproto(DataProto.from_dict(tensors={"lp": lp_padded}), pad_size).batch["lp"].cpu()
            self._rsi_lp_cache[ckey] = lp_out
            return lp_out

        try:
            base_lp = _cached_teacher_lp(base_skill_text)
            cand_lp = _cached_teacher_lp(candidate_skill_text)
        finally:
            self.skill_provider.skill_contents[skill_key] = orig_text

        masks = torch.stack(norm_mask, dim=0).cpu()
        old_lps = torch.stack(norm_old_lp, dim=0).cpu()
        pos_idx = [i for i, flag in enumerate(is_pos_list) if flag]
        neg_idx = [i for i, flag in enumerate(is_pos_list) if not flag]

        res = compute_exploration_weighted_contrastive_gain(
            pos_cand_lp=cand_lp[pos_idx] if pos_idx else None,
            pos_base_lp=base_lp[pos_idx] if pos_idx else None,
            pos_old_lp=old_lps[pos_idx] if pos_idx else None,
            pos_mask=masks[pos_idx] if pos_idx else None,
            neg_cand_lp=cand_lp[neg_idx] if neg_idx else None,
            neg_base_lp=base_lp[neg_idx] if neg_idx else None,
            neg_mask=masks[neg_idx] if neg_idx else None,
            beta=self.rsi_evolver.config.novelty_beta,
        )
        return float(res["delta_rsi"])

    def fit(self):
        """
        Train with GRPO advantages and skill-conditioned teacher log probabilities.
        """
        from omegaconf import OmegaConf
        from verl.utils.tracking import Tracking

        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        self.global_steps = 0
        self._load_checkpoint()

        if self.val_reward_fn is not None and self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            assert val_metrics, f"{val_metrics=}"
            pprint(f"Initial validation metrics: {val_metrics}")
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return

        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="Training")
        self.global_steps += 1
        last_val_metrics = None

        for epoch in range(self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                metrics = {}
                timing_raw = {}
                batch: DataProto = DataProto.from_single_dict(batch_dict)

                batch_keys_to_pop = ["input_ids", "attention_mask", "position_ids"]
                non_tensor_batch_keys_to_pop = ["raw_prompt_ids", "data_source"]
                if "multi_modal_data" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("multi_modal_data")
                if "raw_prompt" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("raw_prompt")
                if "tools_kwargs" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("tools_kwargs")
                if "env_kwargs" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("env_kwargs")
                gen_batch = batch.pop(
                    batch_keys=batch_keys_to_pop,
                    non_tensor_batch_keys=non_tensor_batch_keys_to_pop,
                )

                is_last_step = self.global_steps >= self.total_training_steps

                with _timer("step", timing_raw):
                    with _timer("gen", timing_raw):
                        gen_batch_output = self.traj_collector.multi_turn_loop(
                            gen_batch=gen_batch,
                            actor_rollout_wg=self.actor_rollout_wg,
                            envs=self.envs,
                            is_train=True,
                        )

                    del batch
                    batch = gen_batch_output

                    batch = adjust_batch(self.config, batch)
                    batch.batch["response_mask"] = compute_response_mask(batch)

                    if self.config.trainer.balance_batch:
                        self._balance_batch(batch, metrics=metrics)

                    batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()

                    with _timer("reward", timing_raw):
                        if self.use_rm:
                            reward_tensor = self.rm_wg.compute_rm_score(batch)
                            batch = batch.union(reward_tensor)

                        if self.config.reward_model.launch_reward_fn_async:
                            future_reward = compute_reward_async.remote(batch, self.config, self.tokenizer)
                        else:
                            reward_tensor, reward_extra_infos_dict = compute_reward(batch, self.reward_fn)

                    with _timer("old_log_prob", timing_raw):
                        old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
                        entropys = old_log_prob.batch["entropys"]
                        response_masks = batch.batch["response_mask"]
                        loss_agg_mode = self.config.actor_rollout_ref.actor.loss_agg_mode
                        entropy_loss = agg_loss(loss_mat=entropys, loss_mask=response_masks, loss_agg_mode=loss_agg_mode)
                        old_log_prob_metrics = {"actor/entropy_loss": entropy_loss.detach().item()}
                        metrics.update(old_log_prob_metrics)

                        use_cord_loss = self.config.actor_rollout_ref.actor.get("use_cord_loss", True)
                        projection_mode = self.config.actor_rollout_ref.actor.get("cord_projection_mode", "cord")
                        if use_cord_loss and projection_mode == "code_causal":
                            cord_cfg = self.config.algorithm.get("cord", {})
                            n_rows = entropys.shape[0]
                            uids = batch.non_tensor_batch.get("uid", np.arange(n_rows))
                            traj_uids = batch.non_tensor_batch.get("traj_uid", np.arange(n_rows))
                            turn_steps = batch.non_tensor_batch.get("turn_step", np.zeros(n_rows, dtype=np.int64))
                            causal_adv, causal_metrics = compute_causal_group_future_entropy_adv(
                                entropys=entropys,
                                response_mask=response_masks,
                                uids=uids,
                                traj_uids=traj_uids,
                                turn_steps=turn_steps,
                                rho_tok=float(cord_cfg.get("code_causal_rho_tok", 0.99)),
                                rho_turn=float(cord_cfg.get("code_causal_rho_turn", 0.9)),
                                adv_scale=float(cord_cfg.get("code_causal_adv_scale", 0.5)),
                                adv_clip=float(cord_cfg.get("code_causal_adv_clip", 2.0)),
                                normalize=True,
                            )
                            batch.batch["causal_future_ent_adv"] = causal_adv
                            metrics.update(causal_metrics)

                        old_log_prob.batch.pop("entropys")
                        batch = batch.union(old_log_prob)

                    # Compute the skill-conditioned teacher signal (skipped for pure_grpo).
                    if self.config.actor_rollout_ref.actor.get("use_cord_loss", True):
                        with _timer("teacher_forward", timing_raw):
                            teacher_log_probs = self._compute_teacher_log_probs(batch)
                            batch.batch["teacher_log_probs"] = teacher_log_probs

                    if self.use_reference_policy:
                        with _timer("ref", timing_raw):
                            if not self.ref_in_actor:
                                ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)
                            else:
                                ref_log_prob = self.actor_rollout_wg.compute_ref_log_prob(batch)
                            batch = batch.union(ref_log_prob)

                    if self.use_critic:
                        with _timer("values", timing_raw):
                            values = self.critic_wg.compute_values(batch)
                            batch = batch.union(values)

                    with _timer("adv", timing_raw):
                        reward_extra_infos_dict: dict[str, list]
                        if self.config.reward_model.launch_reward_fn_async:
                            reward_tensor, reward_extra_infos_dict = ray.get(future_reward)
                        batch.batch["token_level_scores"] = reward_tensor

                        if reward_extra_infos_dict:
                            batch.non_tensor_batch.update({k: np.array(v) for k, v in reward_extra_infos_dict.items()})

                        if self.config.actor_rollout_ref.actor.get('use_invalid_action_penalty', True):
                            batch, invalid_metrics = apply_invalid_action_penalty(
                                batch,
                                invalid_action_penalty_coef=self.config.actor_rollout_ref.actor.invalid_action_penalty_coef,
                            )
                            metrics.update(invalid_metrics)

                        if self.config.algorithm.use_kl_in_reward:
                            batch, kl_metrics = apply_kl_penalty(batch, kl_ctrl=self.kl_ctrl_in_reward, kl_penalty=self.config.algorithm.kl_penalty)
                            metrics.update(kl_metrics)
                        else:
                            batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]

                        norm_adv_by_std_in_grpo = self.config.algorithm.get("norm_adv_by_std_in_grpo", True)
                        batch = compute_advantage(
                            batch,
                            adv_estimator=self.config.algorithm.adv_estimator,
                            gamma=self.config.algorithm.gamma,
                            lam=self.config.algorithm.lam,
                            num_repeat=self.config.actor_rollout_ref.rollout.n,
                            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                            multi_turn=self.config.actor_rollout_ref.rollout.multi_turn.enable,
                            use_pf_ppo=self.config.algorithm.use_pf_ppo,
                            pf_ppo_reweight_method=self.config.algorithm.pf_ppo.reweight_method,
                            pf_ppo_weight_pow=self.config.algorithm.pf_ppo.weight_pow,
                        )

                        # Closed-loop rollout distribution & GRPO signal probes.
                        n_rows = batch.batch["responses"].shape[0]
                        closed_loop_metrics = compute_closed_loop_probes(
                            responses=batch.batch["responses"],
                            response_mask=batch.batch["response_mask"],
                            old_log_probs=batch.batch["old_log_probs"],
                            advantages=batch.batch["advantages"],
                            uids=batch.non_tensor_batch.get("uid", np.arange(n_rows)),
                            traj_uids=batch.non_tensor_batch.get("traj_uid", np.arange(n_rows)),
                            turn_steps=batch.non_tensor_batch.get("turn_step", np.zeros(n_rows, dtype=np.int64)),
                            episode_lengths=batch.non_tensor_batch.get("episode_lengths", None),
                            episode_rewards=batch.non_tensor_batch.get("episode_rewards", None),
                        )
                        metrics.update(closed_loop_metrics)

                    if self.use_critic:
                        with _timer("update_critic", timing_raw):
                            critic_output = self.critic_wg.update_critic(batch)
                        critic_output_metrics = reduce_metrics(critic_output.meta_info["metrics"])
                        metrics.update(critic_output_metrics)

                    if self.config.trainer.critic_warmup <= self.global_steps:
                        with _timer("update_actor", timing_raw):
                            batch.meta_info["multi_turn"] = self.config.actor_rollout_ref.rollout.multi_turn.enable
                            actor_output = self.actor_rollout_wg.update_actor(batch)
                        actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                        metrics.update(actor_output_metrics)

                    if self.rsi_evolver is not None:
                        with _timer("rsi_evolve", timing_raw):
                            self._record_rsi_step(batch)
                            if self.rsi_evolver.should_evolve(self.global_steps):
                                self._rsi_lp_cache.clear()
                                score_fn = None if self.rsi_evolver.config.naive_mode else self._score_rsi_candidate
                                rsi_metrics = self.rsi_evolver.evolve(
                                    global_step=self.global_steps,
                                    skill_provider=self.skill_provider,
                                    score_candidate_fn=score_fn,
                                    snapshot_dir=self.rsi_snapshot_dir,
                                )
                                metrics.update(rsi_metrics)

                    test_start_step = self.config.trainer.get("test_start_step", 0)
                    if self.val_reward_fn is not None and self.config.trainer.test_freq > 0 and (is_last_step or (self.global_steps >= test_start_step and self.global_steps % self.config.trainer.test_freq == 0)):
                        with _timer("testing", timing_raw):
                            val_metrics: dict = self._validate()
                            if is_last_step:
                                last_val_metrics = val_metrics
                        metrics.update(val_metrics)

                    if self.config.trainer.save_freq > 0 and (is_last_step or self.global_steps % self.config.trainer.save_freq == 0):
                        with _timer("save_checkpoint", timing_raw):
                            self._save_checkpoint()

                metrics.update({
                    "training/global_step": self.global_steps,
                    "training/epoch": epoch,
                })
                metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                n_gpus = self.resource_pool_manager.get_n_gpus()
                metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))

                logger.log(data=metrics, step=self.global_steps)

                progress_bar.update(1)
                self.global_steps += 1
                if is_last_step:
                    pprint(f"Final validation metrics: {last_val_metrics}")
                    progress_bar.close()
                    return
