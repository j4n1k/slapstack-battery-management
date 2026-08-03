"""Bootstrap smoke tests (Stage 2).

These verify that the project can be installed and exercised without the RL
stack or any external services:

* importing the simulator and the controls package,
* building a battery-management `SlapEnv` on the `minislap` use case,
* `reset()` and `step()` returning the gymnasium 5-tuple / 2-tuple shapes,
* composing the Hydra RL configuration in-process (skipped if `hydra` is not
  installed, i.e. when only the base extra is present).

They intentionally do NOT test simulation correctness invariants -- those
belong to the Stage 4 characterization tests.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def test_import_simulator_and_controls():
    """Base packages import without torch / stable-baselines3 / wandb."""
    from slapstack import SlapEnv  # noqa: F401
    from slapstack.interface_templates import SimulationParameters  # noqa: F401
    from slapstack_controls.charging_policies import (  # noqa: F401
        FixedChargePolicy, LowTHChargePolicy,
    )
    from slapstack_controls.storage_policies import (  # noqa: F401
        BatchFIFO, ClosestOpenLocation, ConstantTimeGreedyPolicy,
    )
    from slapstack_controls.output_converters import (  # noqa: F401
        FeatureConverterCharging,
    )


def _no_op_logger():
    """Build a SlapLogger subclass instance that performs no IO, so a SlapEnv
    can be constructed in tests without writing files."""
    from slapstack.interface_templates import SlapLogger

    class _NoOpLogger(SlapLogger):
        def __init__(self):
            super().__init__("")
        def log_state(self):
            pass
        def write_logs(self):
            pass
        def get_log(self):
            return None
        def set_logfile_name(self, name):
            pass

    return _NoOpLogger()


def _make_minislap_env():
    from slapstack import SlapEnv
    from slapstack.interface_templates import SimulationParameters
    from slapstack_controls.charging_policies import (
        FixedChargePolicy, LowTHChargePolicy,
    )
    from slapstack_controls.output_converters import FeatureConverterCharging
    from slapstack_controls.storage_policies import (
        BatchFIFO, ClosestOpenLocation, ConstantTimeGreedyPolicy,
    )

    params = SimulationParameters(
        use_case="minislap",
        use_case_n_partitions=1,
        use_case_partition_to_use=0,
        n_agvs=3,
        generate_orders=False,
        verbose=False,
        resetting=False,
        initial_pallets_storage_strategy=ConstantTimeGreedyPolicy(),
        pure_lanes=True,
        n_levels=3,
        agv_speed=2,
        unit_distance=1.4,
        pallet_shift_penalty_factor=20,
        compute_feature_trackers=True,
        charging_thresholds=[40, 50, 60, 70, 80],
        battery_capacity=10,
    )
    feature_list = [
        "n_depleted_agvs", "avg_battery", "curr_agv_battery",
        "queue_len_retrieval_orders", "queue_len_delivery_orders",
    ]
    return SlapEnv(
        params,
        seeds=[56513],
        logger=_no_op_logger(),
        state_converter=FeatureConverterCharging(
            feature_list, reward_setting=1, decision_mode="charging_check"),
        action_converters=[
            BatchFIFO(),
            ClosestOpenLocation(very_greedy=False),
            LowTHChargePolicy(20),
            FixedChargePolicy(100),
        ],
    )


def test_env_reset_and_step_shapes():
    env = _make_minislap_env()
    assert env.strategy_configuration == 4
    assert env.action_space is not None

    obs = env.reset()
    assert isinstance(obs, tuple) and len(obs) == 2, (
        "reset() must return (obs, info); got %r" % (obs,))
    obs_arr, info = obs
    assert isinstance(obs_arr, np.ndarray)
    assert isinstance(info, dict)

    valid_modes = {"delivery", "retrieval", "charging_check", "charging"}
    action = 4  # threshold index -> charging_thresholds[4] == 80
    result = env.step(action)
    assert isinstance(result, tuple) and len(result) == 5, (
        "step() must return (obs, reward, terminated, truncated, info); got %r"
        % (result,))
    obs2, reward, terminated, truncated, info2 = result
    assert isinstance(truncated, bool)
    assert env.core_env.decision_mode in valid_modes


def test_env_runs_a_short_episode():
    env = _make_minislap_env()
    env.reset()
    action = 4  # charge to threshold 80
    done = False
    for _ in range(20):
        if done:
            break
        _, _, done, _, _ = env.step(action)
    am = env.core_env.state.agv_manager
    batteries = [float(a.battery) for a in am.agv_index.values()]
    assert all(np.isfinite(b) for b in batteries), batteries


def test_initial_batteries_configurable():
    """initial_batteries option sets AGV battery levels on reset."""
    env = _make_minislap_env()
    env.reset()

    # Reset with all AGVs at 20%
    env.reset(options={'initial_batteries': 20})
    for agv in env.core_env.state.agv_manager.agv_index.values():
        assert agv.battery == 20.0, f"AGV {agv.id} battery: {agv.battery}"

    # Reset with per-AGV batteries
    env.reset(options={'initial_batteries': [10, 50, 90]})
    agv0 = env.core_env.state.agv_manager.agv_index[0]
    assert agv0.battery == 10.0, f"AGV 0 battery: {agv0.battery}"
    agv1 = env.core_env.state.agv_manager.agv_index[1]
    assert agv1.battery == 50.0, f"AGV 1 battery: {agv1.battery}"


def test_hydra_config_compose():
    """Compose the selected Hydra config in-process (rl extra)."""
    hydra = pytest.importorskip("hydra")
    from hydra.core.global_hydra import GlobalHydra

    config_dir = str(_REPO_ROOT / "experiments" / "rl" / "config")
    GlobalHydra.instance().clear()
    with hydra.initialize_config_dir(
            config_dir=config_dir, version_base=None):
        cfg = hydra.compose(
            config_name="config",
            overrides=[
                "experiment.total_timesteps=10",
                "experiment.use_wandb=false",
            ],
        )
    assert cfg.model.agent.name == "BasePPO"
    assert list(cfg.task.task.charging_thresholds)
    assert cfg.experiment.use_wandb is False
    assert cfg.sim_params.use_case in {"crossstacks_bm", "wepastacks_bm",
                                       "crossstacks", "wepastacks", "minislap"}
