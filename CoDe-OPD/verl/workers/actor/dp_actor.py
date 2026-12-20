# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2023-2024 SGLang Team
# Copyright 2025 ModelBest Inc. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Single Process Actor
"""

import itertools
import logging
import os
from typing import Tuple

import torch
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

import verl.utils.torch_functional as verl_F
from verl import DataProto
from verl.trainer.ppo.core_algos import agg_loss, compute_policy_loss, compute_policy_loss_gspo, kl_penalty
from verl.utils.debug import GPUMemoryLogger
from verl.utils.device import get_device_name, get_torch_device, is_cuda_available, is_npu_available
from verl.utils.fsdp_utils import FSDPModule, fsdp2_clip_grad_norm_
from verl.utils.py_functional import append_to_dict
from verl.utils.seqlen_balancing import get_reverse_idx, rearrange_micro_batches
from verl.utils.torch_functional import logprobs_from_logits
from verl.utils.ulysses import gather_outpus_and_unpad, ulysses_pad_and_slice_inputs, ulysses_pad
from verl.workers.actor import BasePPOActor

if is_cuda_available:
    from flash_attn.bert_padding import index_first_axis, pad_input, rearrange, unpad_input
elif is_npu_available:
    from transformers.integrations.npu_flash_attention import index_first_axis, pad_input, rearrange, unpad_input


__all__ = ["DataParallelPPOActor"]

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


class DataParallelPPOActor(BasePPOActor):
    def __init__(self, config, actor_module: nn.Module, actor_optimizer: torch.optim.Optimizer = None):
        """When optimizer is None, it is Reference Policy"""
        super().__init__(config)
        self.actor_module = actor_module
        self.actor_optimizer = actor_optimizer

        self.use_remove_padding = self.config.get("use_remove_padding", False)
        print(f"Actor use_remove_padding={self.use_remove_padding}")
        self.use_fused_kernels = self.config.get("use_fused_kernels", False)
        print(f"Actor use_fused_kernels={self.use_fused_kernels}")

        self.ulysses_sequence_parallel_size = self.config.ulysses_sequence_parallel_size
        self.use_ulysses_sp = self.ulysses_sequence_parallel_size > 1

        self.compute_entropy_from_logits = (
            torch.compile(verl_F.entropy_from_logits, dynamic=True)
            if self.config.get("use_torch_compile", True)  #  use torch compile by default
            else verl_F.entropy_from_logits
        )
        self.device_name = get_device_name()

    def _forward_micro_batch(
        self, micro_batch, temperature, calculate_entropy=False, calculate_code_stats=False
    ):
        """
        Returns:
            When calculate_code_stats is False:
                (entropy, log_probs) each of shape (bs, response_len)
            When calculate_code_stats is True:
                (entropy, log_probs, code_stats) where code_stats holds detached
                per-token fp64 tensors (dot_q_h, h_norm2, q_norm2, exact_entropy) of shape (bs, response_len).
        """
        response_length = micro_batch["responses"].size(-1)
        multi_modal_inputs = {}
        if "multi_modal_inputs" in micro_batch:
            for key in micro_batch["multi_modal_inputs"][0].keys():
                multi_modal_inputs[key] = torch.cat([inputs[key] for inputs in micro_batch["multi_modal_inputs"]], dim=0)

        with torch.autocast(device_type=self.device_name, dtype=torch.bfloat16):
            input_ids = micro_batch["input_ids"]
            batch_size, seqlen = input_ids.shape
            attention_mask = micro_batch["attention_mask"]
            position_ids = micro_batch["position_ids"]
            entropy = None
            code_stats = None
            if position_ids.dim() == 3:  # qwen2vl mrope
                position_ids = position_ids.transpose(0, 1)  # (bsz, 4, seqlen) -> (4, bsz, seqlen)

            if self.use_remove_padding:
                input_ids_rmpad, indices, *_ = unpad_input(input_ids.unsqueeze(-1), attention_mask)  # input_ids_rmpad (total_nnz, ...)
                input_ids_rmpad = input_ids_rmpad.transpose(0, 1)  # (1, total_nnz)

                # unpad the position_ids to align the rotary
                if position_ids.dim() == 3:
                    position_ids_rmpad = index_first_axis(rearrange(position_ids, "c b s ... -> (b s) c ..."), indices).transpose(0, 1).unsqueeze(1)  # (4, bsz, seqlen) -> (4, 1, bsz * seqlen)
                else:
                    position_ids_rmpad = index_first_axis(rearrange(position_ids.unsqueeze(-1), "b s ... -> (b s) ..."), indices).transpose(0, 1)

                # for compute the log_prob
                input_ids_rmpad_rolled = torch.roll(input_ids_rmpad, shifts=-1, dims=1)  # (1, total_nnz)

                # pad and slice the inputs if sp > 1
                if self.use_ulysses_sp:
                    is_vlm_model = "multi_modal_inputs" in micro_batch
                    if is_vlm_model:
                        # vlm model's inputs will be sliced after embedding
                        input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad(
                            input_ids_rmpad,
                            position_ids_rmpad=position_ids_rmpad,
                            sp_size=self.ulysses_sequence_parallel_size,
                        )
                    else:
                        input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad_and_slice_inputs(
                            input_ids_rmpad,
                            position_ids_rmpad=position_ids_rmpad,
                            sp_size=self.ulysses_sequence_parallel_size,
                        )
                    input_ids_rmpad_rolled, _, _ = ulysses_pad_and_slice_inputs(
                        input_ids_rmpad_rolled,
                        position_ids_rmpad=None,
                        sp_size=self.ulysses_sequence_parallel_size,
                    )

                input_ids_rmpad_rolled = input_ids_rmpad_rolled.squeeze(0)  # ((total_nnz / sp) + pad)

                # only pass input_ids and position_ids to enable flash_attn_varlen
                extra_args = {}
                if self.use_fused_kernels:
                    extra_args["temperature"] = temperature
                    extra_args["return_dict"] = True

                output = self.actor_module(
                    input_ids=input_ids_rmpad,
                    attention_mask=None,
                    position_ids=position_ids_rmpad,
                    **multi_modal_inputs,
                    use_cache=False,
                    **extra_args,
                )  # prevent model thinks we are generating

                if self.use_fused_kernels:
                    if calculate_code_stats:
                        raise NotImplementedError("CoDe logit projection requires use_fused_kernels=False.")
                    log_probs = output.log_probs.squeeze(0)  # (total_nnz,)
                    entropy_rmpad = output.entropy.squeeze(0)  # (total_nnz,)
                else:
                    logits_rmpad = output.logits.squeeze(0)  # (total_nnz, vocab_size)
                    logits_rmpad.div_(temperature)

                    # if use_sp: ((total_nnz / sp) + pad) ; if not use_sp: (batch, seqlen)
                    inplace_backward = True
                    if calculate_entropy or calculate_code_stats:
                        inplace_backward = False
                    log_probs = logprobs_from_logits(
                        logits=logits_rmpad,
                        labels=input_ids_rmpad_rolled,
                        inplace_backward=inplace_backward,
                    )

                    if (calculate_entropy or calculate_code_stats) and not self.use_ulysses_sp:
                        # Compute entropy & CoDe vocab stats ONLY on response tokens to save VRAM & compute.
                        seq_pos = indices % seqlen
                        resp_start = seqlen - response_length - 1
                        resp_end = seqlen - 1
                        is_resp_pos = (seq_pos >= resp_start) & (seq_pos < resp_end)
                        resp_rmpad_idx = torch.nonzero(is_resp_pos, as_tuple=False).squeeze(-1)
                        resp_logits = logits_rmpad[resp_rmpad_idx]
                        b_idx = indices[resp_rmpad_idx] // seqlen
                        r_idx = seq_pos[resp_rmpad_idx] - resp_start

                        if calculate_entropy:
                            resp_entropy = verl_F.entropy_from_logits(resp_logits)
                            entropy = torch.zeros(
                                (batch_size, response_length),
                                device=resp_entropy.device,
                                dtype=resp_entropy.dtype,
                            ).index_put((b_idx, r_idx), resp_entropy)

                        if calculate_code_stats:
                            from verl.trainer.ppo.cord_utils import compute_code_vocab_stats

                            r_dot_q_h, r_h_norm2, r_q_norm2, r_exact_ent = compute_code_vocab_stats(resp_logits)
                            code_stats = {}
                            for stat_key, stat_vals in (
                                ("dot_q_h", r_dot_q_h),
                                ("h_norm2", r_h_norm2),
                                ("q_norm2", r_q_norm2),
                                ("exact_entropy", r_exact_ent),
                            ):
                                buf = torch.zeros(
                                    (batch_size, response_length),
                                    device=stat_vals.device,
                                    dtype=stat_vals.dtype,
                                )
                                buf[b_idx, r_idx] = stat_vals
                                code_stats[stat_key] = buf
                    else:
                        if calculate_entropy:
                            entropy_rmpad = self.compute_entropy_from_logits(logits_rmpad)  # ((total_nnz / sp) + pad)
                        if calculate_code_stats:
                            from verl.trainer.ppo.cord_utils import compute_code_vocab_stats

                            dot_q_h_rmpad, h_norm2_rmpad, q_norm2_rmpad, exact_ent_rmpad = compute_code_vocab_stats(logits_rmpad)

                # gather log_prob if sp > 1
                if self.use_ulysses_sp:
                    # gather and unpad for the ulysses sp
                    log_probs = gather_outpus_and_unpad(
                        log_probs,
                        gather_dim=0,
                        unpad_dim=0,
                        padding_size=pad_size,
                    )
                    if calculate_entropy and entropy is None:
                        entropy_rmpad = gather_outpus_and_unpad(
                            entropy_rmpad,
                            gather_dim=0,
                            unpad_dim=0,
                            padding_size=pad_size,
                        )
                    if calculate_code_stats and code_stats is None:
                        dot_q_h_rmpad = gather_outpus_and_unpad(
                            dot_q_h_rmpad, gather_dim=0, unpad_dim=0, padding_size=pad_size
                        )
                        h_norm2_rmpad = gather_outpus_and_unpad(
                            h_norm2_rmpad, gather_dim=0, unpad_dim=0, padding_size=pad_size
                        )
                        q_norm2_rmpad = gather_outpus_and_unpad(
                            q_norm2_rmpad, gather_dim=0, unpad_dim=0, padding_size=pad_size
                        )
                        exact_ent_rmpad = gather_outpus_and_unpad(
                            exact_ent_rmpad, gather_dim=0, unpad_dim=0, padding_size=pad_size
                        )
                # pad back to (bsz, seqlen)
                if calculate_entropy and entropy is None:
                    full_entropy = pad_input(
                        hidden_states=entropy_rmpad.unsqueeze(-1),
                        indices=indices,
                        batch=batch_size,
                        seqlen=seqlen,
                    )
                    entropy = full_entropy.squeeze(-1)[:, -response_length - 1 : -1]  # (bsz, response_length)
                if calculate_code_stats and code_stats is None:
                    code_stats = {}
                    for stat_key, stat_rmpad in (
                        ("dot_q_h", dot_q_h_rmpad),
                        ("h_norm2", h_norm2_rmpad),
                        ("q_norm2", q_norm2_rmpad),
                        ("exact_entropy", exact_ent_rmpad),
                    ):
                        full_stat = pad_input(
                            hidden_states=stat_rmpad.unsqueeze(-1),
                            indices=indices,
                            batch=batch_size,
                            seqlen=seqlen,
                        )
                        code_stats[stat_key] = full_stat.squeeze(-1)[:, -response_length - 1 : -1]
                full_log_probs = pad_input(
                    hidden_states=log_probs.unsqueeze(-1),
                    indices=indices,
                    batch=batch_size,
                    seqlen=seqlen,
                )

                # only return response part:
                log_probs = full_log_probs.squeeze(-1)[:, -response_length - 1 : -1]  # (bsz, response_length)

            else:  # not using rmpad and no ulysses sp
                extra_args = {}
                if self.use_fused_kernels:
                    extra_args["temperature"] = temperature
                output = self.actor_module(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    **multi_modal_inputs,
                    use_cache=False,
                    **extra_args,
                )  # prevent model thinks we are generating

                if self.use_fused_kernels:
                    if calculate_code_stats:
                        raise NotImplementedError("CoDe logit projection requires use_fused_kernels=False.")
                    log_probs = output.log_probs[:, -response_length - 1 : -1]
                    entropy = output.entropy[:, -response_length - 1 : -1]  # (bsz, response_length)

                else:
                    logits = output.logits

                    logits.div_(temperature)
                    logits = logits[:, -response_length - 1 : -1, :]  # (bsz, response_length, vocab_size)
                    log_probs = logprobs_from_logits(logits, micro_batch["responses"])
                    if calculate_entropy:
                        entropy = verl_F.entropy_from_logits(logits)  # (bsz, response_length)
                    if calculate_code_stats:
                        from verl.trainer.ppo.cord_utils import compute_code_vocab_stats

                        bsz_l, resp_l, vocab_l = logits.shape
                        d_qh, h_n2, q_n2, ex_ent = compute_code_vocab_stats(logits.reshape(-1, vocab_l))
                        code_stats = {
                            "dot_q_h": d_qh.view(bsz_l, resp_l),
                            "h_norm2": h_n2.view(bsz_l, resp_l),
                            "q_norm2": q_n2.view(bsz_l, resp_l),
                            "exact_entropy": ex_ent.view(bsz_l, resp_l),
                        }

            if calculate_code_stats:
                return entropy, log_probs, code_stats
            return entropy, log_probs

    def _clone_param_grads(self, parameters):
        """Detach-clone the current ``.grad`` of each parameter (or None)."""
        return [param.grad.detach().clone() if param.grad is not None else None for param in parameters]

    @staticmethod
    def _accumulate_grad_lists(accumulated_grads, current_grads):
        """Sum detached, already scaled micro-batch gradients before projection."""
        if accumulated_grads is None:
            return current_grads
        for idx, grad in enumerate(current_grads):
            if grad is None:
                continue
            if accumulated_grads[idx] is None:
                accumulated_grads[idx] = grad.detach().clone()
            else:
                accumulated_grads[idx].add_(grad.detach())
        return accumulated_grads

    def _optimizer_step(self):
        assert self.config.grad_clip is not None

        if isinstance(self.actor_module, FSDP):
            grad_norm = self.actor_module.clip_grad_norm_(max_norm=self.config.grad_clip)
        elif isinstance(self.actor_module, FSDPModule):
            grad_norm = fsdp2_clip_grad_norm_(self.actor_module.parameters(), max_norm=self.config.grad_clip)
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(self.actor_module.parameters(), max_norm=self.config.grad_clip)

        # if grad_norm is not finite, skip the update
        if not torch.isfinite(grad_norm):
            print(f"WARN: rank {torch.distributed.get_rank()} grad_norm is not finite: {grad_norm}")
            self.actor_optimizer.zero_grad()
        else:
            self.actor_optimizer.step()
        return grad_norm

    @GPUMemoryLogger(role="dp actor", logger=logger)
    def compute_log_prob(self, data: DataProto, calculate_entropy=False) -> torch.Tensor:
        """Compute the log probability of the responses given input_ids, attention_mask and position_ids

        Args:
            data (DataProto): a DataProto containing keys

                ``input_ids``: tensor of shape [batch_size, sequence_length]. torch.int64. Note that input_ids is the
                concatenation of prompt and response. Note that ``sequence_length = prompt_length + response_length``.

                ``attention_mask``: tensor of shape [batch_size, sequence_length]. torch.int64.

                ``position_ids``: tensor of shape [batch_size, sequence_length]. torch.int64.

                ``responses``:  tensor of shape [batch_size, response_length]. torch.int64.

        Returns:
            torch.Tensor: the log_prob tensor
        """
        # set to eval
        self.actor_module.eval()

        micro_batch_size = data.meta_info["micro_batch_size"]
        temperature = data.meta_info["temperature"]  # temperature must be in the data.meta_info to avoid silent error
        use_dynamic_bsz = data.meta_info["use_dynamic_bsz"]

        select_keys = ["responses", "input_ids", "attention_mask", "position_ids"]
        batch = data.select(batch_keys=select_keys).batch
        has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch.keys()

        if has_multi_modal_inputs:
            num_micro_batches = data.batch.batch_size[0] // micro_batch_size
            non_tensor_select_keys = ["multi_modal_inputs"]
            micro_batches = data.select(select_keys, non_tensor_select_keys).chunk(num_micro_batches)
        elif use_dynamic_bsz:
            # split using dynamic bsz
            max_token_len = data.meta_info["max_token_len"] * self.ulysses_sequence_parallel_size
            micro_batches, indices = rearrange_micro_batches(batch=batch, max_token_len=max_token_len)
        else:
            micro_batches = batch.split(micro_batch_size)

        log_probs_lst = []
        entropy_lst = []
        for micro_batch in micro_batches:
            if isinstance(micro_batch, DataProto):
                micro_batch = {**micro_batch.batch, **micro_batch.non_tensor_batch}
            with torch.no_grad():
                entropy, log_probs = self._forward_micro_batch(micro_batch, temperature=temperature, calculate_entropy=calculate_entropy)
            log_probs_lst.append(log_probs)
            if calculate_entropy:
                entropy_lst.append(entropy)

        log_probs = torch.concat(log_probs_lst, dim=0)
        entropys = None
        if calculate_entropy:
            entropys = torch.concat(entropy_lst, dim=0)
        if use_dynamic_bsz:
            indices = list(itertools.chain.from_iterable(indices))
            assert len(indices) == log_probs.size(0), f"{len(indices)} vs. {log_probs.size()}"
            revert_indices = torch.tensor(get_reverse_idx(indices), dtype=torch.long)
            log_probs = log_probs[revert_indices]

        return log_probs, entropys

    @GPUMemoryLogger(role="dp actor", logger=logger)
    def update_policy(self, data: DataProto):
        # make sure we are in training mode
        self.actor_module.train()

        temperature = data.meta_info["temperature"]  # temperature must be in the data.meta_info to avoid silent error
        multi_turn = data.meta_info.get("multi_turn", False)

        from verl.trainer.ppo.cord_utils import (
            CORD_RECIPES,
            DUAL_BRANCH_PROJECTION_MODES,
            VALID_PROJECTION_MODES,
            combine_cord_gradients,
            compute_code_distillation_loss,
            compute_cord_loss,
            compute_dual_branch_diagnostics,
            compute_dual_branch_surrogate_loss,
        )

        use_cord = self.config.get("use_cord_loss", False)
        recipe = self.config.get("cord_recipe", "skillsd")
        projection_mode = self.config.get("cord_projection_mode", "cord")
        code_eps = float(self.config.get("code_eps", 1e-8))
        code_h_norm2_min = float(self.config.get("code_h_norm2_min", 1e-12))
        if recipe not in CORD_RECIPES:
            raise ValueError(f"Unknown CORD recipe: {recipe}")
        if projection_mode not in VALID_PROJECTION_MODES:
            raise ValueError(f"Unknown cord_projection_mode: {projection_mode}")
        use_dual_branch = projection_mode in DUAL_BRANCH_PROJECTION_MODES or (use_cord and projection_mode == "code")
        use_causal_code = use_cord and projection_mode == "code_causal"

        select_keys = ["responses", "input_ids", "attention_mask", "position_ids", "old_log_probs", "advantages"]
        if multi_turn:
            select_keys.append("loss_mask")
        if self.config.use_kl_loss:
            select_keys.append("ref_log_prob")
        if use_cord:
            select_keys.append("teacher_log_probs")
        if use_causal_code and "causal_future_ent_adv" in data.batch.keys():
            select_keys.append("causal_future_ent_adv")
        batch = data.select(batch_keys=select_keys).batch
        has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch.keys()

        # Split to make minibatch iterator for updating the actor
        # See PPO paper for details. https://arxiv.org/abs/1707.06347
        if has_multi_modal_inputs:
            num_mini_batches = data.batch.batch_size[0] // self.config.ppo_mini_batch_size
            non_tensor_select_keys = ["multi_modal_inputs"]
            dataloader = data.select(select_keys, non_tensor_select_keys).chunk(num_mini_batches)
        else:
            dataloader = batch.split(self.config.ppo_mini_batch_size)

        metrics = {}
        for epoch in range(self.config.ppo_epochs):
            for batch_idx, data in enumerate(dataloader):
                # split batch into micro_batches
                mini_batch = data
                if has_multi_modal_inputs:
                    self.gradient_accumulation = self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size_per_gpu
                    num_micro_batches = mini_batch.batch.batch_size[0] // self.config.ppo_micro_batch_size_per_gpu
                    micro_batches = data.select(select_keys, non_tensor_select_keys).chunk(num_micro_batches)
                elif self.config.use_dynamic_bsz:
                    max_token_len = self.config.ppo_max_token_len_per_gpu * self.ulysses_sequence_parallel_size
                    micro_batches, _ = rearrange_micro_batches(batch=mini_batch, max_token_len=max_token_len)
                else:
                    self.gradient_accumulation = self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size_per_gpu
                    # split batch into micro_batches
                    micro_batches = mini_batch.split(self.config.ppo_micro_batch_size_per_gpu)

                self.actor_optimizer.zero_grad()
                # Projection is nonlinear: accumulate each objective over the entire
                # PPO mini-batch before combining its FSDP gradient shards.
                cord_parameters = None
                cord_main_grads = None
                cord_aux_grads = None
                probe_micro_batch = None
                probe_response_mask = None
                pre_probe_entropy = None
                pre_probe_logp = None

                for mb_idx, data in enumerate(micro_batches):
                    # Support all hardwares
                    if isinstance(data, DataProto):
                        data = {**data.batch.to(get_torch_device().current_device()), **data.non_tensor_batch}
                    else:
                        data = data.to(get_torch_device().current_device())  # actor device is cpu when using offload
                    responses = data["responses"]
                    response_length = responses.size(1)
                    attention_mask = data["attention_mask"]
                    if multi_turn:
                        response_mask = data["loss_mask"][:, -response_length:]
                    else:
                        response_mask = attention_mask[:, -response_length:]

                    old_log_prob = data["old_log_probs"]
                    advantages = data["advantages"]

                    clip_ratio = self.config.clip_ratio
                    clip_ratio_low = self.config.clip_ratio_low if self.config.clip_ratio_low is not None else clip_ratio
                    clip_ratio_high = self.config.clip_ratio_high if self.config.clip_ratio_high is not None else clip_ratio
                    clip_ratio_c = self.config.get("clip_ratio_c", 3.0)
                    entropy_coeff = self.config.entropy_coeff
                    loss_agg_mode = self.config.loss_agg_mode
                    loss_mode = self.config.policy_loss.get("loss_mode", "vanilla")

                    # all return: (bsz, response_length)
                    needs_entropy_for_proj = (
                        (use_dual_branch and projection_mode != "opsd_norm_match") or use_causal_code
                    )
                    log_branch_diag_on_none = (
                        (projection_mode == "none")
                        and (loss_mode == "vanilla")
                        and (not self.use_fused_kernels)
                    )
                    calculate_code_stats = use_dual_branch or use_causal_code or log_branch_diag_on_none
                    calculate_entropy = (entropy_coeff != 0) or needs_entropy_for_proj
                    code_stats = None
                    if calculate_code_stats:
                        entropy, log_prob, code_stats = self._forward_micro_batch(
                            micro_batch=data,
                            temperature=temperature,
                            calculate_entropy=calculate_entropy,
                            calculate_code_stats=True,
                        )
                    else:
                        entropy, log_prob = self._forward_micro_batch(
                            micro_batch=data,
                            temperature=temperature,
                            calculate_entropy=calculate_entropy,
                        )

                    if epoch == 0 and batch_idx == 0 and mb_idx == 0:
                        probe_micro_batch = data
                        probe_response_mask = response_mask
                        pre_probe_logp = agg_loss(
                            loss_mat=log_prob.detach(),
                            loss_mask=response_mask,
                            loss_agg_mode=loss_agg_mode,
                        ).item()
                        if entropy is not None:
                            pre_probe_entropy = agg_loss(
                                loss_mat=entropy.detach(),
                                loss_mask=response_mask,
                                loss_agg_mode=loss_agg_mode,
                            ).item()

                    if loss_mode == "vanilla":
                        policy_loss_fn = compute_policy_loss
                    elif loss_mode == "gspo":
                        policy_loss_fn = compute_policy_loss_gspo
                    else:
                        raise ValueError(f"Unsupported loss_mode: {loss_mode}")

                    pg_loss_coef = self.config.get("pg_loss_coef", 1.0)
                    if use_dual_branch:
                        if loss_mode != "vanilla":
                            raise NotImplementedError(
                                f"Dual-branch projection ({projection_mode}) requires policy_loss.loss_mode='vanilla', got {loss_mode!r}"
                            )
                        with torch.no_grad():
                            pg_loss, pg_clipfrac, ppo_kl, pg_clipfrac_lower = policy_loss_fn(
                                old_log_prob=old_log_prob,
                                log_prob=log_prob,
                                advantages=advantages,
                                response_mask=response_mask,
                                cliprange=clip_ratio,
                                cliprange_low=clip_ratio_low,
                                cliprange_high=clip_ratio_high,
                                clip_ratio_c=clip_ratio_c,
                                loss_agg_mode=loss_agg_mode,
                            )
                    else:
                        pg_loss, pg_clipfrac, ppo_kl, pg_clipfrac_lower = policy_loss_fn(
                            old_log_prob=old_log_prob,
                            log_prob=log_prob,
                            advantages=advantages,
                            response_mask=response_mask,
                            cliprange=clip_ratio,
                            cliprange_low=clip_ratio_low,
                            cliprange_high=clip_ratio_high,
                            clip_ratio_c=clip_ratio_c,
                            loss_agg_mode=loss_agg_mode,
                        )

                    # Reference KL and static entropy bonus terms are always untouched.
                    aux_reg_loss = None
                    if entropy_coeff != 0:
                        entropy_loss = agg_loss(loss_mat=entropy, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)
                        aux_reg_loss = -entropy_loss * entropy_coeff

                    if self.config.use_kl_loss:
                        ref_log_prob = data["ref_log_prob"]
                        # compute kl loss
                        kld = kl_penalty(logprob=log_prob, ref_logprob=ref_log_prob, kl_penalty=self.config.kl_loss_type)
                        kl_loss = agg_loss(loss_mat=kld, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)

                        kl_term = kl_loss * self.config.kl_loss_coef
                        aux_reg_loss = kl_term if aux_reg_loss is None else (aux_reg_loss + kl_term)
                        metrics["actor/kl_loss"] = kl_loss.detach().item()
                        metrics["actor/kl_coef"] = self.config.kl_loss_coef

                    if self.config.use_dynamic_bsz:
                        loss_scale = len(data) / self.config.ppo_mini_batch_size
                    else:
                        loss_scale = 1.0 / self.gradient_accumulation

                    if use_dual_branch:
                        teacher_lp = data["teacher_log_probs"] if use_cord else None
                        effective_recipe = recipe if use_cord else "none"
                        surrogate_loss, raw_distill_val, branch_metrics = compute_dual_branch_surrogate_loss(
                            student_log_probs=log_prob,
                            entropy=entropy,
                            old_log_probs=old_log_prob,
                            advantages=advantages,
                            response_mask=response_mask,
                            dot_q_h=code_stats["dot_q_h"],
                            h_norm2=code_stats["h_norm2"],
                            q_norm2=code_stats["q_norm2"],
                            exact_entropy=code_stats.get("exact_entropy"),
                            projection_mode=projection_mode,
                            recipe=effective_recipe,
                            teacher_log_probs=teacher_lp,
                            cliprange=clip_ratio,
                            cliprange_low=clip_ratio_low,
                            cliprange_high=clip_ratio_high,
                            clip_ratio_c=clip_ratio_c,
                            pg_loss_coef=pg_loss_coef,
                            loss_agg_mode=loss_agg_mode,
                            eps=code_eps,
                            h_norm2_min=code_h_norm2_min,
                        )
                        total_loss = surrogate_loss if aux_reg_loss is None else (surrogate_loss + aux_reg_loss)
                        (total_loss * loss_scale).backward()
                        log_payload = dict(branch_metrics)
                        if use_cord:
                            log_payload["actor/cord_distillation_loss"] = raw_distill_val
                        append_to_dict(metrics, log_payload)
                    elif use_cord and projection_mode == "cord":
                        policy_loss = pg_loss * pg_loss_coef if aux_reg_loss is None else (pg_loss * pg_loss_coef + aux_reg_loss)
                        if cord_parameters is None:
                            cord_parameters = [p for p in self.actor_module.parameters() if p.requires_grad]

                        # FSDP releases the forward graph after backward. A fresh
                        # student forward is required for the distillation objective.
                        self.actor_optimizer.zero_grad()
                        (policy_loss * loss_scale).backward()
                        cord_main_grads = self._accumulate_grad_lists(
                            cord_main_grads, self._clone_param_grads(cord_parameters)
                        )

                        self.actor_optimizer.zero_grad()
                        _, student_log_probs = self._forward_micro_batch(
                            micro_batch=data, temperature=temperature, calculate_entropy=False
                        )
                        distillation_loss = compute_cord_loss(
                            student_log_probs=student_log_probs,
                            teacher_log_probs=data["teacher_log_probs"],
                            old_log_probs=old_log_prob,
                            response_mask=response_mask,
                            recipe=recipe,
                            loss_agg_mode=loss_agg_mode,
                        )
                        coefficient = CORD_RECIPES[recipe]["coefficient"]
                        (distillation_loss * coefficient * loss_scale).backward()
                        cord_aux_grads = self._accumulate_grad_lists(
                            cord_aux_grads, self._clone_param_grads(cord_parameters)
                        )
                        self.actor_optimizer.zero_grad()
                        append_to_dict(metrics, {"actor/cord_distillation_loss": distillation_loss.detach().item()})
                    elif use_cord and projection_mode == "none":
                        policy_loss = pg_loss * pg_loss_coef if aux_reg_loss is None else (pg_loss * pg_loss_coef + aux_reg_loss)
                        distillation_loss = compute_cord_loss(
                            student_log_probs=log_prob,
                            teacher_log_probs=data["teacher_log_probs"],
                            old_log_probs=old_log_prob,
                            response_mask=response_mask,
                            recipe=recipe,
                            loss_agg_mode=loss_agg_mode,
                        )
                        coefficient = CORD_RECIPES[recipe]["coefficient"]
                        ((policy_loss + distillation_loss * coefficient) * loss_scale).backward()
                        log_payload = {
                            "actor/cord_distillation_loss": distillation_loss.detach().item(),
                            "actor/cord_projection_applied": 0.0,
                        }
                        if code_stats is not None:
                            branch_metrics = compute_dual_branch_diagnostics(
                                student_log_probs=log_prob,
                                old_log_probs=old_log_prob,
                                advantages=advantages,
                                response_mask=response_mask,
                                dot_q_h=code_stats["dot_q_h"],
                                h_norm2=code_stats["h_norm2"],
                                q_norm2=code_stats["q_norm2"],
                                exact_entropy=code_stats.get("exact_entropy"),
                                entropy=entropy,
                                recipe=recipe,
                                teacher_log_probs=data["teacher_log_probs"],
                                cliprange=clip_ratio,
                                cliprange_low=clip_ratio_low,
                                cliprange_high=clip_ratio_high,
                                clip_ratio_c=clip_ratio_c,
                                pg_loss_coef=pg_loss_coef,
                                loss_agg_mode=loss_agg_mode,
                                eps=code_eps,
                                h_norm2_min=code_h_norm2_min,
                            )
                            log_payload.update(branch_metrics)
                        append_to_dict(metrics, log_payload)
                    elif use_cord and projection_mode == "code_causal":
                        policy_loss = pg_loss * pg_loss_coef if aux_reg_loss is None else (pg_loss * pg_loss_coef + aux_reg_loss)
                        causal_adv = data["causal_future_ent_adv"] if (use_causal_code and "causal_future_ent_adv" in data) else None
                        code_surrogate_loss, raw_distill_val, code_metrics = compute_code_distillation_loss(
                            student_log_probs=log_prob,
                            entropy=entropy,
                            teacher_log_probs=data["teacher_log_probs"],
                            old_log_probs=old_log_prob,
                            response_mask=response_mask,
                            dot_q_h=code_stats["dot_q_h"],
                            h_norm2=code_stats["h_norm2"],
                            q_norm2=code_stats["q_norm2"],
                            exact_entropy=code_stats.get("exact_entropy"),
                            recipe=recipe,
                            loss_agg_mode=loss_agg_mode,
                            eps=code_eps,
                            causal_adv=causal_adv,
                        )
                        coefficient = CORD_RECIPES[recipe]["coefficient"]
                        ((policy_loss + code_surrogate_loss * coefficient) * loss_scale).backward()
                        append_to_dict(
                            metrics,
                            {
                                "actor/cord_distillation_loss": raw_distill_val,
                                **code_metrics,
                            },
                        )
                    else:
                        policy_loss = pg_loss * pg_loss_coef if aux_reg_loss is None else (pg_loss * pg_loss_coef + aux_reg_loss)
                        (policy_loss * loss_scale).backward()
                        if code_stats is not None:
                            branch_metrics = compute_dual_branch_diagnostics(
                                student_log_probs=log_prob,
                                old_log_probs=old_log_prob,
                                advantages=advantages,
                                response_mask=response_mask,
                                dot_q_h=code_stats["dot_q_h"],
                                h_norm2=code_stats["h_norm2"],
                                q_norm2=code_stats["q_norm2"],
                                exact_entropy=code_stats.get("exact_entropy"),
                                entropy=entropy,
                                recipe="none",
                                teacher_log_probs=None,
                                cliprange=clip_ratio,
                                cliprange_low=clip_ratio_low,
                                cliprange_high=clip_ratio_high,
                                clip_ratio_c=clip_ratio_c,
                                pg_loss_coef=pg_loss_coef,
                                loss_agg_mode=loss_agg_mode,
                                eps=code_eps,
                                h_norm2_min=code_h_norm2_min,
                            )
                            append_to_dict(metrics, branch_metrics)

                    data = {
                        "actor/pg_loss": pg_loss.detach().item(),
                        "actor/pg_clipfrac": pg_clipfrac.detach().item(),
                        "actor/ppo_kl": ppo_kl.detach().item(),
                        "actor/pg_clipfrac_lower": pg_clipfrac_lower.detach().item(),
                    }
                    append_to_dict(metrics, data)

                if cord_parameters is not None:
                    projection_metrics = combine_cord_gradients(
                        cord_parameters, cord_main_grads, cord_aux_grads
                    )
                    append_to_dict(metrics, projection_metrics)
                    del cord_main_grads, cord_aux_grads

                if probe_micro_batch is not None and pre_probe_entropy is None:
                    with torch.no_grad():
                        pre_ent, pre_lp = self._forward_micro_batch(
                            micro_batch=probe_micro_batch,
                            temperature=temperature,
                            calculate_entropy=True,
                        )
                        pre_probe_entropy = agg_loss(
                            loss_mat=pre_ent,
                            loss_mask=probe_response_mask,
                            loss_agg_mode=self.config.loss_agg_mode,
                        ).item()
                        if pre_probe_logp is None:
                            pre_probe_logp = agg_loss(
                                loss_mat=pre_lp,
                                loss_mask=probe_response_mask,
                                loss_agg_mode=self.config.loss_agg_mode,
                            ).item()

                grad_norm = self._optimizer_step()
                step_metrics = {"actor/grad_norm": grad_norm.detach().item()}
                if probe_micro_batch is not None and pre_probe_entropy is not None:
                    with torch.no_grad():
                        post_ent, post_lp = self._forward_micro_batch(
                            micro_batch=probe_micro_batch,
                            temperature=temperature,
                            calculate_entropy=True,
                        )
                        post_probe_entropy = agg_loss(
                            loss_mat=post_ent,
                            loss_mask=probe_response_mask,
                            loss_agg_mode=self.config.loss_agg_mode,
                        ).item()
                        post_probe_logp = agg_loss(
                            loss_mat=post_lp,
                            loss_mask=probe_response_mask,
                            loss_agg_mode=self.config.loss_agg_mode,
                        ).item()
                    step_metrics["actor/probe_pre_entropy"] = pre_probe_entropy
                    step_metrics["actor/probe_post_entropy"] = post_probe_entropy
                    step_metrics["actor/actual_entropy_drift"] = post_probe_entropy - pre_probe_entropy
                    if pre_probe_logp is not None:
                        step_metrics["actor/probe_pre_logp"] = pre_probe_logp
                        step_metrics["actor/probe_post_logp"] = post_probe_logp
                        step_metrics["actor/actual_logp_drift"] = post_probe_logp - pre_probe_logp
                probe_micro_batch = None
                probe_response_mask = None
                pre_probe_entropy = None
                pre_probe_logp = None
                append_to_dict(metrics, step_metrics)
        self.actor_optimizer.zero_grad()
        return metrics
