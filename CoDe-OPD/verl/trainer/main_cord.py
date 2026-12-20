"""Training and evaluation for the fixed Skill-SD + CORD and SDAR + CORD recipes."""
import os
import math
from pathlib import Path

import hydra
import ray
from omegaconf import OmegaConf


@hydra.main(config_path="config", config_name="ppo_trainer", version_base=None)
def main(config):
    run_cord(config)


def run_cord(config) -> None:
    if not ray.is_initialized():
        from verl.trainer.constants_ppo import get_ppo_ray_runtime_env

        default_runtime_env = get_ppo_ray_runtime_env()
        ray_init_kwargs = config.get("ray_init", {})
        runtime_env_kwargs = ray_init_kwargs.get("runtime_env", {})

        runtime_env = OmegaConf.merge(default_runtime_env, runtime_env_kwargs)
        ray_init_kwargs = OmegaConf.create({**ray_init_kwargs, "runtime_env": runtime_env})
        kwargs = OmegaConf.to_container(ray_init_kwargs)
        env_ray_tmp = os.environ.get("RAY_TMPDIR", "").strip()
        if env_ray_tmp:
            runtime_dir = Path(env_ray_tmp)
            runtime_dir.mkdir(parents=True, exist_ok=True)
            kwargs["_temp_dir"] = str(runtime_dir)
        else:
            runtime_dir = Path(__file__).resolve().parents[2] / "r"
            runtime_dir.mkdir(exist_ok=True)
            # The kernel alias keeps Unix socket paths short without relocating files.
            short_dir = Path(f"/proc/{os.getpid()}/cwd/r")
            kwargs["_temp_dir"] = str(short_dir if short_dir.exists() and os.path.samefile(short_dir, runtime_dir) else runtime_dir)
        env_workers = config.data.train_batch_size * config.env.rollout.n + config.data.val_batch_size
        kwargs["num_cpus"] = math.ceil(env_workers * config.env.resources_per_worker.num_cpus) + config.trainer.n_gpus_per_node + 4
        kwargs["include_dashboard"] = False
        kwargs["address"] = "local"
        kwargs["_system_config"] = {"enable_worker_prestart": False, "prestart_worker_first_driver": False, "worker_register_timeout_seconds": 600, **kwargs.get("_system_config", {})}
        ray.init(**kwargs)

    try:
        runner = CORDTaskRunner.remote()
        ray.get(runner.run.remote(config))
    finally:
        ray.shutdown()


@ray.remote(num_cpus=1)
class CORDTaskRunner:
    def run(self, config):
        from omegaconf import OmegaConf, open_dict

        from verl.utils.fs import copy_to_local

        OmegaConf.resolve(config)

        from verl.trainer.ppo.cord_utils import VALID_PROJECTION_MODES

        cord_cfg = config.algorithm.cord
        recipe = cord_cfg.recipe
        projection_mode = cord_cfg.get("projection_mode", "cord")
        code_eps = float(cord_cfg.get("code_eps", 1e-8))
        h_norm2_min = float(cord_cfg.get("h_norm2_min", 1e-12))
        if recipe not in ("none", "skillsd", "sdar"):
            raise ValueError("CORD recipe must be none, skillsd, or sdar")
        if projection_mode not in VALID_PROJECTION_MODES:
            raise ValueError(f"projection_mode must be one of {VALID_PROJECTION_MODES}, got {projection_mode}")
        use_cord_loss = recipe != "none"
        with open_dict(config):
            config.actor_rollout_ref.actor.use_cord_loss = use_cord_loss
            config.actor_rollout_ref.actor.cord_recipe = recipe
            config.actor_rollout_ref.actor.cord_projection_mode = projection_mode
            config.actor_rollout_ref.actor.code_eps = code_eps
            config.actor_rollout_ref.actor.code_h_norm2_min = h_norm2_min

        local_path = copy_to_local(
            config.actor_rollout_ref.model.path,
            use_shm=config.actor_rollout_ref.model.get("use_shm", False),
        )

        from agent_system.environments import make_envs

        envs, val_envs = make_envs(config)

        from verl.utils import hf_processor, hf_tokenizer

        trust_remote_code = config.data.get("trust_remote_code", False)
        tokenizer = hf_tokenizer(local_path, trust_remote_code=trust_remote_code)
        processor = hf_processor(local_path, trust_remote_code=trust_remote_code, use_fast=True)

        if config.actor_rollout_ref.rollout.name in ["vllm"]:
            from verl.utils.vllm_utils import is_version_ge

            if config.actor_rollout_ref.model.get("lora_rank", 0) > 0:
                if not is_version_ge(pkg="vllm", minver="0.7.3"):
                    raise NotImplementedError("PPO LoRA is not supported before vllm 0.7.3")

        if config.actor_rollout_ref.actor.strategy in ["fsdp", "fsdp2"]:
            assert config.critic.strategy in ["fsdp", "fsdp2"]
            from verl.single_controller.ray import RayWorkerGroup
            from verl.workers.fsdp_workers import ActorRolloutRefWorker, AsyncActorRolloutRefWorker, CriticWorker

            actor_rollout_cls = (
                AsyncActorRolloutRefWorker
                if config.actor_rollout_ref.rollout.mode == "async"
                else ActorRolloutRefWorker
            )
            ray_worker_group_cls = RayWorkerGroup

        else:
            raise ValueError("The release uses FSDP with the vLLM rollout backend")

        from verl.trainer.ppo.ray_trainer import ResourcePoolManager, Role

        role_worker_mapping = {
            Role.ActorRollout: ray.remote(actor_rollout_cls),
            Role.Critic: ray.remote(CriticWorker),
        }

        global_pool_id = "global_pool"
        resource_pool_spec = {
            global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes,
        }
        mapping = {
            Role.ActorRollout: global_pool_id,
            Role.Critic: global_pool_id,
        }

        if config.reward_model.enable:
            if config.reward_model.strategy in ["fsdp", "fsdp2"]:
                from verl.workers.fsdp_workers import RewardModelWorker
            elif config.reward_model.strategy == "megatron":
                from verl.workers.megatron_workers import RewardModelWorker
            else:
                raise NotImplementedError
            role_worker_mapping[Role.RewardModel] = ray.remote(RewardModelWorker)
            mapping[Role.RewardModel] = global_pool_id

        if config.algorithm.use_kl_in_reward or config.actor_rollout_ref.actor.use_kl_loss:
            role_worker_mapping[Role.RefPolicy] = ray.remote(ActorRolloutRefWorker)
            mapping[Role.RefPolicy] = global_pool_id

        reward_manager_name = config.reward_model.get("reward_manager", "episode")
        if reward_manager_name == "episode":
            from agent_system.reward_manager import EpisodeRewardManager

            reward_manager_cls = EpisodeRewardManager
        else:
            raise NotImplementedError

        reward_fn = reward_manager_cls(tokenizer=tokenizer, num_examine=0, normalize_by_length=False)
        val_reward_fn = reward_manager_cls(tokenizer=tokenizer, num_examine=0, normalize_by_length=False)

        resource_pool_manager = ResourcePoolManager(resource_pool_spec=resource_pool_spec, mapping=mapping)

        assert config.actor_rollout_ref.rollout.n == 1, (
            "In verl, actor_rollout_ref.rollout.n>1 is for GRPO. "
            "In verl+env, we keep n=1, and achieve GRPO by env.rollout.n"
        )

        from agent_system.multi_turn_rollout import TrajectoryCollector

        traj_collector = TrajectoryCollector(config=config, tokenizer=tokenizer, processor=processor)

        from verl.utils.dataset.rl_dataset import collate_fn
        from verl.trainer.dataset import create_rl_dataset, create_rl_sampler

        train_dataset = create_rl_dataset(config.data.train_files, config.data, tokenizer, processor)
        val_dataset = create_rl_dataset(config.data.val_files, config.data, tokenizer, processor)
        train_sampler = create_rl_sampler(config.data, train_dataset)

        from verl.trainer.ppo.rlsd_utils import SkillProvider

        skill_provider = SkillProvider(skills_dir=cord_cfg.skills_dir, skill_all=False)
        rsi_evolver = None
        rsi_snapshot_dir = None
        rsi_cfg = config.algorithm.get("rsi", None)
        if rsi_cfg is not None and rsi_cfg.get("enabled", False) and not config.trainer.get("val_only", False):
            from verl.trainer.ppo.ep_rsi_evolver import EPRSIConfig, EPRSIEvolver

            api_base = str(rsi_cfg.get("summarizer_api_base", "")).strip()
            if not api_base:
                raise ValueError(
                    "EP-RSI is enabled but algorithm.rsi.summarizer_api_base is empty. "
                    "Set RSI_SUMMARIZER_API_BASE (e.g. http://127.0.0.1:8000/v1) before launching."
                )
            ep_cfg = EPRSIConfig(
                evolve_freq=int(rsi_cfg.get("evolve_freq", 30)),
                naive_mode=bool(rsi_cfg.get("naive_mode", False)),
                summarizer_api_base=api_base,
                summarizer_model=str(rsi_cfg.get("summarizer_model", "Qwen/Qwen2.5-32B-Instruct")),
            )
            rsi_evolver = EPRSIEvolver(config=ep_cfg, seed=int(config.data.get("seed", 0)))
            rsi_snapshot_dir = rsi_cfg.get("snapshot_dir", None)
            print(f"EP-RSI enabled: evolve_freq={ep_cfg.evolve_freq} | naive_mode={ep_cfg.naive_mode} | summarizer={ep_cfg.summarizer_model}")

        print(
            f"Distillation recipe: {recipe} | projection_mode: {projection_mode} "
            f"| code_eps: {code_eps} | h_norm2_min: {h_norm2_min}"
        )

        from verl.trainer.ppo.skillsd_ray_trainer import SkillSDRayTrainer

        trainer = SkillSDRayTrainer(
            config=config,
            tokenizer=tokenizer,
            processor=processor,
            role_worker_mapping=role_worker_mapping,
            resource_pool_manager=resource_pool_manager,
            ray_worker_group_cls=ray_worker_group_cls,
            reward_fn=reward_fn,
            val_reward_fn=val_reward_fn,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            collate_fn=collate_fn,
            train_sampler=train_sampler,
            device_name=config.trainer.device,
            traj_collector=traj_collector,
            envs=envs,
            val_envs=val_envs,
            skill_provider=skill_provider,
            rsi_evolver=rsi_evolver,
            rsi_snapshot_dir=rsi_snapshot_dir,
        )
        trainer.init_workers()
        trainer.fit()


if __name__ == "__main__":
    main()
