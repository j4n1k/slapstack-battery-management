import pickle
from pathlib import Path
from typing import Any, Optional

import numpy as np
from copy import deepcopy

from slapstack import SlapEnv
from slapstack.interface_templates import SimulationParameters
from slapstack_controls.output_converters import FeatureConverterCharging
from slapstack_controls.storage_policies import ClosestOpenLocation, BatchFIFO
from slapstack_controls.charging_policies import FixedChargePolicy
from experiment_commons import ExperimentLogger, LoopControl


# ------------------------------
# Utility functions
# ------------------------------

def dump_pickle(path: str | Path, obj: Any) -> None:
    """Save Python object to file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def load_pickle(path: str | Path) -> Any:
    """Load Python object from file."""
    with open(path, "rb") as f:
        return pickle.load(f)


# ------------------------------
# Environment creation
# ------------------------------

def get_env(sim_parameters: SimulationParameters,
            log_frequency: int,
            nr_zones: int,
            logfile_name: str,
            log_dir: str,
            partitions=None,
            reward_setting: int = 1,
            state_converter: bool = True) -> SlapEnv:
    """Initialise a SlapEnv for the charging problem."""
    if partitions is None:
        partitions = [None]
    seeds = [56513]
    if state_converter:
        return SlapEnv(
            sim_parameters, seeds, partitions,
            logger=ExperimentLogger(
                filepath=log_dir,
                n_steps_between_saves=log_frequency,
                nr_zones=nr_zones,
                logfile_name=logfile_name),
            state_converter=FeatureConverterCharging(
                ["n_depleted_agvs", "avg_battery", "utilization",
                 "queue_len_charging_station", "global_fill_level",
                 "queue_len_retrieval_orders", "queue_len_delivery_orders"],
                reward_setting=reward_setting),
            action_converters=[BatchFIFO(),
                               ClosestOpenLocation(very_greedy=False),
                               FixedChargePolicy(100)]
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
                               FixedChargePolicy(100)]
        )


# ------------------------------
# MCTS Node
# ------------------------------

import pickle
from pathlib import Path
from typing import Any, Optional, List

import numpy as np
from slapstack import SlapEnv
from slapstack.interface_templates import SimulationParameters
from slapstack_controls.output_converters import FeatureConverterCharging
from slapstack_controls.storage_policies import ClosestOpenLocation, BatchFIFO
from slapstack_controls.charging_policies import FixedChargePolicy
from experiment_commons import ExperimentLogger


# ------------------------------
# Environment creation
# ------------------------------

def get_env(sim_parameters: SimulationParameters,
            log_frequency: int,
            nr_zones: int,
            logfile_name: str,
            log_dir: str,
            partitions=None,
            reward_setting: int = 1,
            state_converter: bool = True) -> SlapEnv:
    """Initialise a SlapEnv for the charging problem."""
    if partitions is None:
        partitions = [None]
    seeds = [56513]
    if state_converter:
        return SlapEnv(
            sim_parameters, seeds, partitions,
            logger=ExperimentLogger(filepath=log_dir,
                                    n_steps_between_saves=log_frequency,
                                    nr_zones=nr_zones,
                                    logfile_name=logfile_name),
            state_converter=FeatureConverterCharging(
                ["n_depleted_agvs", "avg_battery", "utilization",
                 "queue_len_charging_station", "global_fill_level",
                 "queue_len_retrieval_orders", "queue_len_delivery_orders"],
                reward_setting=reward_setting),
            action_converters=[BatchFIFO(),
                               ClosestOpenLocation(very_greedy=False),
                               FixedChargePolicy(100)]
        )
    else:
        return SlapEnv(
            sim_parameters, seeds, partitions,
            logger=ExperimentLogger(filepath=log_dir,
                                    n_steps_between_saves=log_frequency,
                                    nr_zones=nr_zones,
                                    logfile_name=logfile_name),
            action_converters=[BatchFIFO(),
                               ClosestOpenLocation(very_greedy=False),
                               FixedChargePolicy(100)]
        )


# ------------------------------
# MCTS Node
# ------------------------------

class MCTSNode:
    def __init__(self, parent: Optional['MCTSNode'] = None,
                 action: Optional[int] = None):
        self.parent = parent
        self.action = action
        self.children: List['MCTSNode'] = []
        self.visits = 0
        self.reward_sum = 0.0

    def get_action_history(self) -> list[int]:
        """Traverse up to root to get the sequence of actions."""
        actions = []
        node = self
        while node.parent is not None:
            actions.append(node.action)
            node = node.parent
        return list(reversed(actions))

    def expand(self, env: SlapEnv) -> list['MCTSNode']:
        """Expand node by adding children for all possible actions."""
        for action in range(env.action_space.n):
            env_copy = pickle.loads(pickle.dumps(env))  # local copy
            _, _, done, _, _ = env_copy.step(action)
            if not done:
                child = MCTSNode(parent=self, action=action)
                self.children.append(child)
        print(f"[EXPAND] Node depth={len(self.get_action_history())}, "
              f"children={len(self.children)}")
        return self.children

    def select_child(self) -> 'MCTSNode':
        """Select child node with highest UCT."""
        C = 1.414
        uct_values = [
            (c.reward_sum / (c.visits + 1e-6)) +
            C * np.sqrt(np.log(self.visits + 1) / (c.visits + 1e-6))
            for c in self.children
        ]
        idx = int(np.argmax(uct_values))
        return self.children[idx]

    def backpropagate(self, reward: float):
        self.visits += 1
        self.reward_sum += reward
        if self.parent:
            self.parent.backpropagate(reward)

    def best_action(self) -> int:
        """Pick the action from the most visited child."""
        return max(self.children, key=lambda c: c.visits).action


# ------------------------------
# MCTS Algorithm
# ------------------------------

class MCTS:
    def __init__(self, root_env: SlapEnv):
        # Store root state once
        self.root_env_state: bytes = pickle.dumps(root_env)

    def _rebuild_env(self, node: MCTSNode) -> SlapEnv:
        """Rebuild environment by replaying actions from root."""
        env = pickle.loads(self.root_env_state)
        for a in node.get_action_history():
            env.step(a)
        return env

    def run(self, num_simulations: int = 20) -> int:
        root = MCTSNode()

        for sim in range(num_simulations):
            node = root

            # 1. Selection
            while node.children:
                node = node.select_child()

            # 2. Expansion
            env_for_expansion = self._rebuild_env(node)
            if not node.children:
                node.expand(env_for_expansion)

            # 3. Rollout
            reward = self.rollout(env_for_expansion)

            # 4. Backpropagation
            node.backpropagate(reward)

            print(f"[SIM {sim+1}/{num_simulations}] reward={reward:.3f}")

        return root.best_action()

    def rollout(self, env: SlapEnv, horizon: int = 1000) -> float:
        """Simulate random actions from env until done or horizon."""
        total_reward = 0.0
        done = False
        steps = 0
        while not done and steps < horizon:
            a = env.action_space.sample()
            _, r, done, _, _ = env.step(a)
            total_reward += r
            steps += 1
        total_reward -= env.core_env.state.trackers.average_service_time
        return total_reward



# ------------------------------
# Example usage
# ------------------------------

if __name__ == '__main__':
    log_dir = './result_data_charging_cross'
    params = SimulationParameters(
        use_case="crossstacks_bm",
        use_case_n_partitions=1,
        use_case_partition_to_use=0,
        partition_by_day=True,
        n_agvs=15,
        generate_orders=False,
        verbose=False,
        resetting=False,
        initial_pallets_storage_strategy=ClosestOpenLocation(),
        pure_lanes=False,
        agv_speed=1.2,
        unit_distance=1.1,
        pallet_shift_penalty_factor=90,
        material_handling_time=45,
        compute_feature_trackers=True,
        n_levels=1,
        door_to_door=True,
        agv_forks=1,
        charging_thresholds=[40, 50, 60, 70, 80],
        charge_during_breaks=False,
        battery_capacity=52
    )

    env = get_env(
        sim_parameters=params,
        log_frequency=1000,
        nr_zones=3,
        log_dir=log_dir,
        logfile_name="mcts_crossstacks"
    )

    done = False

    while not done:
        mcts = MCTS(env)  # New search tree from current state
        best_action = mcts.run(5)  # Search for best action
        _, reward, done, _, _ = env.step(best_action)
