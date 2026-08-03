import hydra
from omegaconf import DictConfig, OmegaConf
import os
import sys
import time
import math

import pandas as pd
import numpy as np
from sb3_contrib.common.maskable.evaluation import evaluate_policy
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy
from sb3_contrib.common.maskable.utils import get_action_masks

from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
from stable_baselines3 import DQN, SAC, PPO
from sb3_contrib import MaskablePPO, RecurrentPPO
from stable_baselines3.common.vec_env import VecMonitor, DummyVecEnv
from stable_baselines3.common.env_util import make_vec_env
from torch.optim import AdamW
from torch.utils.tensorboard import SummaryWriter
import wandb

# Make repository root importable when running as a script
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from experiments.rl.custom_callbacks import CustomWandbCallback, MaskableEvalCallback

from experiments.slap_comparison.experiment_commons import (ExperimentLogger, LoopControl,
                                                            count_charging_stations, delete_prec_dima, gen_charging_stations,
                                                            gen_charging_stations_left, get_layout_path, delete_partitions_data,
                                                            get_partitions_path)
from slapstack import SlapEnv
from slapstack.interface_templates import SimulationParameters
from slapstack_controls.output_converters import FeatureConverterCharging
from slapstack_controls.storage_policies import ClosestOpenLocation, ConstantTimeGreedyPolicy, BatchFIFO
from slapstack_controls.charging_policies import ChargingPolicy, LowTHChargePolicy, FixedChargePolicy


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


def _init_run_loop(simulation_parameters, name, log_dir, cfg, state_converter=True):
    pt = simulation_parameters.use_case_partition_to_use
    logfile_name = f'pt_{pt}_COL_PPO_{cfg.task.task.reward_setting}_{str(simulation_parameters.interrupt_charging_mode)}'
    environment: SlapEnv = get_env(
        sim_parameters=simulation_parameters,
        log_frequency=1000, nr_zones=3, log_dir=log_dir,
        #logfile_name=f'{name}_th{name}'
        logfile_name=logfile_name, state_converter=state_converter, cfg=cfg)
    loop_controls = LoopControl(environment, steps_per_episode=None)
    return environment, loop_controls


def run_episode(simulation_parameters: SimulationParameters,
                model,
                cfg,
                print_freq=0,
                log_dir='',
                writer=None,
                state_converter=True,
                stop_condition=False):
    name = cfg.model.agent.name
    #df_actions = pd.DataFrame(columns=["Step", "Action", "kpi__makespan"])
    df_actions = pd.DataFrame()
    env, loop_controls = _init_run_loop(
        simulation_parameters, name, log_dir, cfg, state_converter)
    loop_controls.state = env.core_env.state
    pt_idx = simulation_parameters.use_case_partition_to_use
    parametrization_failure = False
    start = time.time()
    data = []
    observations, _ = env.reset()

    while not loop_controls.done:
        if env.core_env.decision_mode == "charging":
            prev_event = env.core_env.previous_event
            # observations = env.current_state_repr
            if isinstance(model, ChargingPolicy):
                action = model.get_action(loop_controls.state,
                                                      agv_id=prev_event.agv_id)
            else:
                action, state = model.predict(observations,
                                              deterministic=True)
        elif env.core_env.decision_mode == "charging_check":
            prev_event = env.core_env.previous_event
            # observations = env.current_state_repr
            if isinstance(model, MaskablePPO):
                action_masks = get_action_masks(env)
                action, _states = model.predict(observations,
                                                action_masks=action_masks,
                                                deterministic=True)
                data.append({"step": loop_controls.n_decisions, "features": observations, "action": action})
            else:
                action, _ = model.predict(observations,
                                        deterministic=True)
        else:
            raise ValueError
        observations, reward, loop_controls.done, info, _ = env.step(action.item())
        if print_freq and loop_controls.n_decisions % print_freq == 0:
            ExperimentLogger.print_episode_info(
                name, start, loop_controls.n_decisions,
                loop_controls.state)
        loop_controls.n_decisions += 1
        if isinstance(model, SAC):
            action = action[0]
        logs = env.core_env.logger.get_log()
        am = env.core_env.state.agv_manager
        s = env.core_env.state
        action_taken = pd.DataFrame(data={
            "Step": [loop_controls.n_decisions],
            "Action": [action[0] if isinstance(model, SAC) else action.item()],
            "kpi__makespan": [s.time],
            "kpi__average_service_time": [s.trackers.average_service_time],
            "avg_battery_level": [am.get_average_agv_battery()],
            "n_queued_charging_events": [sum(len(lst) for lst in am.queued_charging_events.values())],
            "n_queued_retrieval_orders": [s.trackers.n_queued_retrieval_orders],
            "n_depleted_agvs": [am.get_n_depleted_agvs()]
        })
        if writer:
            writer.add_scalar(f'Evaluation/{pt_idx}/Makespan', s.time, pt_idx)
            writer.add_scalar(f'Evaluation/{pt_idx}/Servicetime', s.trackers.average_service_time, pt_idx)
            writer.add_scalar(f'Evaluation/{pt_idx}/Avg_Battery_Level', am.get_average_agv_battery(), pt_idx)
            writer.add_scalar(f'Evaluation/{pt_idx}/N_Charging_Events', sum(len(lst) for lst in am.queued_charging_events.values()), pt_idx)
            writer.add_scalar(f'Evaluation/{pt_idx}/N_Retrieval_Orders', s.trackers.n_queued_retrieval_orders, pt_idx)
            writer.add_scalar(f'Evaluation/{pt_idx}/N_Depleted_AGV', am.get_n_depleted_agvs(), pt_idx)
            action = action.item()
            writer.add_scalar(f'Evaluation/{pt_idx}/Action', action)

        df_actions = pd.concat([df_actions, action_taken])
        if loop_controls.pbar is not None:
            loop_controls.pbar.update(1)
        if not loop_controls.done and stop_condition:
            # will set the done control to true is stop criteria is met
            loop_controls.done = loop_controls.stop_prematurely()
            if loop_controls.done:
                parametrization_failure = True
                env.core_env.logger.write_logs()
        if loop_controls.done:
            env.core_env.logger.write_logs()
    ExperimentLogger.print_episode_info(
        name, start, loop_controls.n_decisions,
        loop_controls.state)
    if data:
        data_np = np.stack([obs['features'] for obs in data])
        data_pd = pd.DataFrame(data_np, columns=cfg.experiment.feature_list)
        actions = np.stack([obs["action"] for obs in data])
        data_pd = pd.concat([data_pd, pd.DataFrame(actions,
                                                   columns=["action"])], axis=1)
    else:
        data_pd = pd.DataFrame()
    return parametrization_failure, df_actions


def run_evaluation(cfg, model, storage_strategy, state_converter=True):
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    writer = SummaryWriter(log_dir=os.path.join(BASE_DIR, cfg.experiment.log_dir))
    e_partitions = cfg.evaluation.eval_partitions
    reward = 0
    for pt_idx in e_partitions:
        params = SimulationParameters(
            use_case=cfg.sim_params.use_case,
            use_case_n_partitions=cfg.sim_params.use_case_n_partitions,
            # use_case_n_partitions=1,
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
            material_handling_time=cfg.sim_params.material_handling_time
        )

        parametrization_failure, episode_results = run_episode(
            simulation_parameters=params,
            cfg=cfg,
            model=model,
            print_freq=100000,
            log_dir=cfg.experiment.log_dir,
            writer=writer,
            state_converter=state_converter
        )

    writer.close()
    return reward / len(e_partitions)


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


def _lr_schedule(initial_lr: float, total_timesteps: int,
                 warmup_frac: float = 0.02):
    """Linear warmup + cosine annealing LR schedule.

    Warmups over the first ``warmup_frac`` of training, then anneals
    following a cosine curve back to ~0 for stable convergence.
    """
    warmup_steps = int(total_timesteps * warmup_frac)

    def schedule(progress: float) -> float:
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
        lr_schedule = _lr_schedule(mp.learning_rate, cfg.experiment.total_timesteps)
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
        eval_callback = MaskableEvalCallback(
            eval_env,
            best_model_save_path=best_model_path,
            log_path=os.path.join(cfg.experiment.log_dir, "eval"),
            eval_freq=cfg.experiment.eval_freq,
            deterministic=True,
            render=False,
            n_eval_episodes=cfg.experiment.n_eval_episodes
        )
    else:
        eval_callback = EvalCallback(
            eval_env,
            best_model_save_path=best_model_path,
            log_path=os.path.join(cfg.experiment.log_dir, "eval"),
            eval_freq=cfg.experiment.eval_freq,
            deterministic=True,
            render=False,
            n_eval_episodes=cfg.experiment.n_eval_episodes
        )


    checkpoint_callback = CheckpointCallback(
        save_freq=mp.checkpoint_freq,
        save_path=os.path.join(BASE_DIR, cfg.experiment.log_dir, "checkpoints"),
        name_prefix="rl_model"
    )
    wandb_callback = CustomWandbCallback(
        verbose=2,
        log_interval=mp.log_interval,
        reward_setting=cfg.task.task.reward_setting
    )
    # Train the model
    if cfg.model.agent.name != "Threshold":
        if cfg.experiment.setting == "train":
            model.learn(
                total_timesteps=cfg.experiment.total_timesteps,
                callback=[checkpoint_callback, eval_callback],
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
        if cfg.experiment.setting == "train" or cfg.experiment.setting == "eval":
            mean_eval_reward = run_evaluation(cfg, best_model, storage_strategy)
    else:
        mean_eval_reward = run_evaluation(cfg, model, storage_strategy, state_converter=False)
    if run is not None:
        wandb.finish()
    return mean_eval_reward


if __name__ == "__main__":
    main()
