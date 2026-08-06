import hydra
from omegaconf import DictConfig, OmegaConf
import os
import sys
import math

import pandas as pd
import numpy as np
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy

from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
from stable_baselines3 import DQN, SAC, PPO
from sb3_contrib import MaskablePPO, RecurrentPPO
from stable_baselines3.common.vec_env import VecMonitor, DummyVecEnv
from stable_baselines3.common.env_util import make_vec_env
from torch.optim import AdamW
import wandb

# Make repository root importable when running as a script
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from experiments.rl.custom_callbacks import (
    OperationalMetricsCallback, OperationalEvalCallback, run_eval_episodes)

from experiments.slap_comparison.experiment_commons import (ExperimentLogger,
                                                            count_charging_stations, delete_prec_dima, gen_charging_stations,
                                                            gen_charging_stations_left, get_layout_path, delete_partitions_data,
                                                            get_partitions_path)
from slapstack import SlapEnv
from slapstack.interface_templates import SimulationParameters
from slapstack_controls.output_converters import FeatureConverterCharging
from slapstack_controls.storage_policies import ClosestOpenLocation, ConstantTimeGreedyPolicy, BatchFIFO
from slapstack_controls.charging_policies import LowTHChargePolicy, FixedChargePolicy


def get_env(sim_parameters: SimulationParameters,
            log_frequency: int,
            nr_zones: int, logfile_name: str, log_dir: str,
            partitions=None, reward_setting=1, state_converter=True, cfg=None):
    if partitions is None:
        partitions = [None]
    seeds = [56513]
    if state_converter:
        action_converters = [BatchFIFO(),
                             ClosestOpenLocation(very_greedy=False),
                             FixedChargePolicy(100)
                             ]
        feature_list = cfg.experiment.feature_list
        decision_mode = "charging_check"
        return SlapEnv(
            sim_parameters, seeds, partitions,
            logger=ExperimentLogger(
                filepath=log_dir,
                n_steps_between_saves=log_frequency,
                nr_zones=nr_zones,
                logfile_name=logfile_name),
            state_converter=FeatureConverterCharging(
                feature_list,
                reward_setting=reward_setting, decision_mode=decision_mode),
             action_converters=action_converters
        )
    else:
        return SlapEnv(
            sim_parameters, seeds, partitions,
            logger=ExperimentLogger(
                filepath=log_dir,
                n_steps_between_saves=log_frequency,
                nr_zones=nr_zones,
                logfile_name=logfile_name),
            action_converters=[BatchFIFO(),
                               ClosestOpenLocation(very_greedy=False),
                               LowTHChargePolicy(20)])


def run_evaluation(cfg, model, eval_env, n_eval_episodes=None,
                   use_masking=True, storage_strategy=None,
                   state_converter=True):
    """Final post-training evaluation using the same evaluator as the eval
    callback.

    For SB3 models (with ``.predict``), runs ``n_eval_episodes`` deterministic
    episodes on ``eval_env`` (already wrapped with ``ActionMasker``) via
    ``run_eval_episodes`` and returns the structured summary dict.

    For fixed charging policies (``state_converter=False`` baseline path),
    drives one episode per held-out partition with the policy and returns a
    minimal summary built from the simulator state.
    """
    e_partitions = list(cfg.evaluation.eval_partitions)
    if n_eval_episodes is None:
        n_eval_episodes = len(e_partitions) if e_partitions else 1

    if hasattr(model, "predict"):
        summary = run_eval_episodes(
            model, eval_env, n_eval_episodes,
            deterministic=True, use_masking=use_masking)
        _print_eval_summary(summary)
        return summary

    return _run_fixed_policy_evaluation(
        cfg, model, storage_strategy, e_partitions, state_converter)


def _print_eval_summary(summary):
    n = summary["n_completed"] + summary["n_incomplete"]
    print(f"[evaluation] mean_reward={summary['mean_reward']:.4f} "
          f"+/- {summary['std_reward']:.4f}")
    print(f"[evaluation] mean_service_time="
          f"{summary['mean_service_time']:.2f}s "
          f"(completed {summary['n_completed']}/{n})")
    print(f"[evaluation] completion_rate={summary['completion_rate']:.2f}")
    print(f"[evaluation] mean_charge_action_fraction="
          f"{summary['mean_charge_action_fraction']:.3f}")
    for i, e in enumerate(summary["episodes"]):
        op = e["operational"]
        ch = (op.get("charge_action_count", 0) /
              max(1, op.get("rl_decision_count", 1)))
        print(f"  episode {i}: reward={e['reward']:.4f} len={e['length']} "
              f"terminal={e['terminal_reason']} "
              f"st={op.get('average_service_time')} "
              f"charge_fraction={ch:.4f} "
              f"completed={op.get('completed_orders')}/"
              f"{op.get('total_orders')}")


def _run_fixed_policy_evaluation(cfg, model, storage_strategy, e_partitions,
                                 state_converter):
    """Drive fixed charging policies over held-out partitions (baseline path).

    Fixed policies act on the simulator state directly (not observations), so
    they cannot use ``run_eval_episodes``. This minimal loop replaces the old
    per-step pandas/SummaryWriter logging and returns a concise summary.
    """
    episodes = []
    for pt_idx in e_partitions:
        params = SimulationParameters(
            use_case=cfg.sim_params.use_case,
            use_case_n_partitions=cfg.sim_params.use_case_n_partitions,
            use_case_partition_to_use=pt_idx,
            partition_by_week=cfg.sim_params.partition_by_week,
            partition_by_day=cfg.sim_params.partition_by_day,
            n_agvs=cfg.sim_params.n_agvs,
            n_cs=cfg.sim_params.n_cs,
            generate_orders=cfg.sim_params.generate_orders,
            verbose=cfg.sim_params.verbose,
            resetting=cfg.sim_params.resetting,
            initial_pallets_storage_strategy=storage_strategy,
            pure_lanes=cfg.sim_params.pure_lanes,
            agv_speed=cfg.sim_params.agv_speed,
            unit_distance=cfg.sim_params.unit_distance,
            pallet_shift_penalty_factor=cfg.sim_params.pallet_shift_penalty_factor,
            compute_feature_trackers=cfg.sim_params.compute_feature_trackers,
            n_levels=cfg.sim_params.n_levels,
            charging_thresholds=list(cfg.task.task.charging_thresholds),
            charge_during_breaks=cfg.sim_params.charge_during_breaks,
            battery_capacity=cfg.sim_params.battery_capacity,
            interrupt_charging_mode=cfg.sim_params.interrupt_charging_mode,
            door_to_door=cfg.sim_params.door_to_door,
            material_handling_time=cfg.sim_params.material_handling_time,
        )
        env = get_env(
            sim_parameters=params, log_frequency=1000, nr_zones=3,
            log_dir=cfg.experiment.log_dir,
            logfile_name=f"pt_{pt_idx}_fixed_policy",
            reward_setting=cfg.task.task.reward_setting,
            state_converter=state_converter, cfg=cfg)
        env.reset()
        done = False
        n_decisions = 0
        while not done:
            mode = env.core_env.decision_mode
            if mode == "charging_check":
                action = model.get_action(
                    env.core_env.state,
                    agv_id=env.core_env.previous_event.agv.id)
            elif mode == "charging":
                action = model.get_action(
                    env.core_env.state,
                    agv_id=env.core_env.previous_event.agv_id)
            else:
                action = 0
            _, _, done, _, _ = env.step(action)
            n_decisions += 1
        s = env.core_env.state
        episodes.append({
            "partition": pt_idx,
            "average_service_time": float(s.trackers.average_service_time),
            "completed_orders": len(s.trackers.finished_orders),
            "total_orders": s.params.n_orders,
            "n_decisions": n_decisions,
            "simulated_duration": float(s.time),
        })
        print(f"[fixed-policy eval] pt={pt_idx} "
              f"st={s.trackers.average_service_time:.2f}s "
              f"completed={len(s.trackers.finished_orders)}/{s.params.n_orders}")
    service_times = [e["average_service_time"] for e in episodes]
    return {
        "episodes": episodes,
        "mean_service_time": float(np.mean(service_times)) if service_times else float("nan"),
        "n_completed": len(episodes),
        "n_incomplete": 0,
        "completion_rate": 1.0 if episodes else 0.0,
    }


def mask_fn(env: SlapEnv):
    return env.valid_action_mask()


def make_env(sim_params, log_frequency, nr_zones, logfile_name, log_dir, partitions, reward_setting, cfg):
    def _init():
        env = get_env(
            sim_parameters=sim_params,
            log_frequency=log_frequency,
            nr_zones=nr_zones,
            log_dir=log_dir,
            logfile_name=logfile_name,
            partitions=partitions,
            reward_setting=reward_setting,
            cfg=cfg
        )
        # env = Monitor(env)
        env = ActionMasker(env, mask_fn)
        return env
    return _init


def _lr_schedule(initial_lr: float, warmup_frac: float = 0.02):
    """Linear warmup + cosine annealing LR schedule.

    SB3 calls the schedule with ``progress_remaining`` (1.0 at start, 0.0 at
    end).  Warmups over the first ``warmup_frac`` of training, then anneals
    following a cosine curve back to ~0 for stable convergence.
    """

    def schedule(progress_remaining: float) -> float:
        progress = 1.0 - progress_remaining
        if progress < warmup_frac:
            # Linear warmup
            return initial_lr * (progress / warmup_frac)
        else:
            # Cosine annealing
            progress = (progress - warmup_frac) / (1.0 - warmup_frac)
            return initial_lr * 0.5 * (1.0 + math.cos(math.pi * progress))
    return schedule


@hydra.main(config_path="./config", config_name="config")
def main(cfg: DictConfig):
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    use_case_base = cfg.sim_params.use_case.split("_")[0]
    layout_path_base = get_layout_path(use_case_base)
    layout_path_present = get_layout_path(cfg.sim_params.use_case)
    partitions_path = get_partitions_path(cfg.sim_params.use_case)
    if cfg.sim_params.use_case == "wepastacks_bm":
        delete_partitions_data(partitions_path)

    # When saving/loading the model:
    best_model_path = os.path.join(BASE_DIR, cfg.experiment.log_dir, cfg.experiment.id, f"{cfg.model.agent.name}/")
    print(OmegaConf.to_yaml(cfg))
    layout_present = pd.read_csv(layout_path_present, header=None, delimiter=",")

    n_cs_present = count_charging_stations(layout_present)
    if n_cs_present != cfg.sim_params.n_cs:
        delete_prec_dima(_REPO_ROOT, cfg.sim_params.use_case)
        use_case_base = cfg.sim_params.use_case.split("_")[0]
        layout_base = pd.read_csv(layout_path_base, header=None, delimiter=",")
        n_cs_existing = count_charging_stations(layout_base)
        n_cs_to_add = cfg.sim_params.n_cs - n_cs_existing
        layout_new = pd.DataFrame()
        if cfg.sim_params.use_case == "wepastacks_bm":
            layout_new = gen_charging_stations(layout_base, n_cs_to_add)
        elif cfg.sim_params.use_case == "crossstacks_bm":
            layout_new = gen_charging_stations_left(layout_base, n_cs_to_add)
        layout_new.to_csv(layout_path_present,
            header=None, index=False)

    # Wandb Init (opt-in via experiment.use_wandb; default false so local runs
    # work without network access).
    run = None
    if cfg.experiment.get("use_wandb", False):
        run = wandb.init(
            # name=cfg.experiment.id,
            project="rl-battery-management",
            config=OmegaConf.to_container(cfg, resolve=True),
            sync_tensorboard=True,  # auto-upload sb3's tensorboard metrics
            monitor_gym=False,
            save_code=False,
            settings=wandb.Settings(console="off")
        )

    # Set up simulation parameters
    storage_strategy = ClosestOpenLocation() if cfg.sim_params.initial_pallets_storage_strategy == "ClosestOpenLocation" else ConstantTimeGreedyPolicy()
    th = list(cfg.task.task.charging_thresholds)
    sim_params = SimulationParameters(
        use_case=cfg.sim_params.use_case,
        use_case_n_partitions=cfg.sim_params.use_case_n_partitions,
        use_case_partition_to_use=cfg.sim_params.use_case_partition_to_use,
        partition_by_week=cfg.sim_params.partition_by_week,
        partition_by_day=cfg.sim_params.partition_by_day,
        n_agvs=cfg.sim_params.n_agvs,
        n_cs=cfg.sim_params.n_cs,
        generate_orders=cfg.sim_params.generate_orders,
        verbose=cfg.sim_params.verbose,
        resetting=cfg.sim_params.resetting,
        initial_pallets_storage_strategy=storage_strategy,
        pure_lanes=cfg.sim_params.pure_lanes,
        agv_speed=cfg.sim_params.agv_speed,
        unit_distance=cfg.sim_params.unit_distance,
        pallet_shift_penalty_factor=cfg.sim_params.pallet_shift_penalty_factor,
        compute_feature_trackers=cfg.sim_params.compute_feature_trackers,
        n_levels=cfg.sim_params.n_levels,
        charging_thresholds=th,
        charge_during_breaks=cfg.sim_params.charge_during_breaks,
        battery_capacity=cfg.sim_params.battery_capacity,
        interrupt_charging_mode=cfg.sim_params.interrupt_charging_mode,
        door_to_door=cfg.sim_params.door_to_door,
        material_handling_time=cfg.sim_params.material_handling_time

    )

    env: SlapEnv = get_env(
        sim_parameters=sim_params,
        log_frequency=1000,
        nr_zones=3,
        log_dir=cfg.experiment.log_dir,
        logfile_name=f"{cfg.model.agent.name}_{cfg.experiment.id}",
        reward_setting=cfg.task.task.reward_setting,
        partitions=cfg.experiment.t_pt,
        cfg=cfg
    )

    eval_env: SlapEnv = get_env(
        sim_parameters=sim_params,
        log_frequency=1000,
        nr_zones=3,
        log_dir=cfg.experiment.log_dir,
        logfile_name=f"{cfg.model.agent.name}_{cfg.experiment.id}",
        reward_setting=cfg.task.task.reward_setting,
        partitions=cfg.experiment.e_pt,
        cfg=cfg
    )

    # Create agent
    mp = cfg.model.agent.model_params
    if cfg.model.agent.name == "PPO":
        if getattr(mp, "lr_schedule", "cosine") == "constant":
            lr_schedule = mp.learning_rate
        else:
            lr_schedule = _lr_schedule(mp.learning_rate)
        env = ActionMasker(env, mask_fn)
        eval_env = ActionMasker(eval_env, mask_fn)
        model = MaskablePPO(
                            MaskableActorCriticPolicy,
                            env,
                            verbose=2,
                            tensorboard_log=os.path.join(BASE_DIR, cfg.experiment.log_dir),
                            device="cpu",
                            learning_rate=lr_schedule,
                            n_steps=mp.n_steps,
                            batch_size=mp.batch_size,
                            n_epochs=mp.n_epochs,
                            ent_coef=mp.ent_coef,
                            clip_range=mp.clip_range,
                            max_grad_norm=mp.max_grad_norm,
                            gae_lambda=mp.gae_lambda,
                            gamma=mp.gamma,
                            seed=getattr(mp, "seed", None),
                            policy_kwargs=dict(
                                net_arch=mp.policy_kwargs.net_arch,
                                optimizer_class=AdamW,
                                optimizer_kwargs=dict(
                                    weight_decay=mp.policy_kwargs.optimizer_kwargs.weight_decay,
                                    eps=mp.policy_kwargs.optimizer_kwargs.eps,
                                ),
                            ),
                            )
    elif cfg.model.agent.name == "BasePPO":
        model = PPO(
            policy="MlpPolicy",
            env=env,
            verbose=1,
            tensorboard_log=cfg.experiment.log_dir,
            ent_coef=0.001
        )
    elif cfg.model.agent.name == "DQN":
        model = DQN("MlpPolicy", env,
                learning_rate=1e-4,                # Slightly lower than default for stability
                buffer_size=200_000,               # Large enough to store multiple episodes
                learning_starts=5_000,             # Start training only after enough data is collected
                batch_size=256,                    # Larger batch for more stable updates
                tau=1.0,                           # Soft update coefficient (default)
                gamma=0.99,                        # Discount factor; you might try 0.98 if rewards are long-delayed
                train_freq=4,                      # Update every 4 environment steps
                gradient_steps=1,                  # Number of gradient updates per train call
                target_update_interval=1_000,      # Update target network every N steps
                exploration_fraction=0.3,          # Decay exploration over 20% of total timesteps
                exploration_initial_eps=1.0,       # Start fully random
                exploration_final_eps=0.05,        # End with small random action probability
                max_grad_norm=10,                  # Clip gradients to prevent instability
                policy_kwargs=dict(
                net_arch=[256, 256]),             # Larger network for richer state processing
                verbose=1,
                tensorboard_log=cfg.experiment.log_dir)
    elif cfg.model.agent.name == "RecurrentPPO":
        model = RecurrentPPO(
        "MlpLstmPolicy",
        env,
        verbose=1,
        tensorboard_log=cfg.experiment.log_dir,
        ent_coef=0.001
    )
    elif cfg.model.agent.name == "SAC":
        model = SAC(
            policy="MlpPolicy",
            env=env,
            verbose=1,
            tensorboard_log=cfg.experiment.log_dir
        )
    else:
        raise ValueError(f"Unknown model: {cfg.model.agent.name}")

    if isinstance(env, ActionMasker):
        eval_callback = OperationalEvalCallback(
            eval_env,
            eval_freq=cfg.experiment.eval_freq,
            n_eval_episodes=cfg.experiment.n_eval_episodes,
            best_model_save_path=best_model_path,
            log_path=os.path.join(
                cfg.experiment.log_dir, "eval", "eval_results.jsonl"),
            deterministic=True,
            verbose=1,
            use_masking=True,
        )
    else:
        eval_callback = EvalCallback(
            eval_env,
            best_model_save_path=best_model_path,
            log_path=os.path.join(cfg.experiment.log_dir, "eval"),
            eval_freq=cfg.experiment.eval_freq,
            deterministic=True,
            render=False,
            n_eval_episodes=cfg.experiment.n_eval_episodes,
        )

    checkpoint_callback = CheckpointCallback(
        save_freq=mp.checkpoint_freq,
        save_path=os.path.join(BASE_DIR, cfg.experiment.log_dir, "checkpoints",
                               cfg.experiment.id),
        name_prefix="rl_model",
    )
    operational_callback = OperationalMetricsCallback(verbose=0)

    eval_result = None
    use_masking = isinstance(env, ActionMasker)
    try:
        if cfg.model.agent.name != "Threshold":
            if cfg.experiment.setting == "train":
                model.learn(
                    total_timesteps=cfg.experiment.total_timesteps,
                    callback=[checkpoint_callback, operational_callback,
                              eval_callback],
                    progress_bar=False,
                    log_interval=1,
                    tb_log_name=f"{cfg.experiment.name}_{cfg.model.agent.name}_{cfg.experiment.id}"
                )
                model.save(f"{cfg.experiment.log_dir}/final_model_{cfg.model.agent.name}_{cfg.experiment.id}.zip")

            # Run evaluation episode
            if cfg.experiment.setting == "train":
                best_model_file = os.path.join(best_model_path, "best_model.zip")
                if os.path.exists(best_model_file):
                    best_model = model.load(os.path.join(best_model_path, "best_model"))
                else:
                    print(f"Best model not found at {best_model_file}; "
                          f"using the final trained model for evaluation.")
                    best_model = model
            elif cfg.experiment.setting == "eval":
                current_dir = os.path.dirname(os.path.abspath(__file__))
                model_path = os.path.join(current_dir, cfg.experiment.model_path)
                best_model = model.load(model_path)
            if cfg.experiment.setting in ("train", "eval"):
                eval_result = run_evaluation(
                    cfg, best_model, eval_env,
                    use_masking=use_masking,
                    storage_strategy=storage_strategy)
        else:
            eval_result = run_evaluation(
                cfg, model, eval_env,
                use_masking=False,
                storage_strategy=storage_strategy, state_converter=False)
    finally:
        if run is not None:
            wandb.finish()
    return eval_result


if __name__ == "__main__":
    main()
