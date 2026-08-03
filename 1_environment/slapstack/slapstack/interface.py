import heapq as heap
from typing import Union, List

import gymnasium as gym
from copy import deepcopy
import numpy as np

from slapstack.core_events import DeliveryFirstLeg, RetrievalFirstLeg, \
    RetrievalSecondLeg, DeliverySecondLeg
from slapstack.interface_input import Input
from slapstack.core import SlapCore
from slapstack.helpers import faster_deepcopy

from slapstack.interface_templates import SimulationParameters, SlapLogger, \
    OutputConverter, StorageStrategy


class SlapEnv(gym.Env):
    def __init__(self, environment_parameters: SimulationParameters, seeds='',
                 partitions=None, logger: Union[SlapLogger, str, None] = None,
                 state_converter: Union[OutputConverter, None] = None,
                 action_converters: Union[List[StorageStrategy], None] = None):
        if partitions is None:
            partitions = [None]
        self.last_reward = None
        self.last_action_taken = None
        if bool(seeds):
            self.__seeds_remaining = seeds[1:]
            self.__seeds_used = [seeds[0]]
            init_seed = seeds[0]
        else:
            self.__seeds_remaining = []
            self.__seeds_used = []
            init_seed = 1
        if bool(partitions):
            self.__partitions_remaining = partitions[1:]
            self.__partitions_used = [partitions[0]]
            init_partition = partitions[0]
        else:
            self.__partitions_remaining = []
            self.__partitions_used = []
            init_partition = None
        self.__env_input = Input(environment_parameters, init_seed, init_partition)
        self.__core = SlapCore(deepcopy(self.__env_input), logger)
        self.max_episode_steps = len(self.env_input.params.order_list)
        self.__core.reset(None)
        self.__output_converter = state_converter
        if state_converter:
            self.feature_list = state_converter.feature_list
        self.__strategy_configuration = -1
        self.__storage_strategies = None
        self.__retrieval_strategies = None
        self.__charging_strategies = None
        self.__go_charging_strategies = None
        self.__setup_strategies(action_converters
                                if action_converters is not None else [])
        self.action_space = None
        self.observation_space = None
        self.__get_action_space()
        self.__get_observation_space()
        self.done_during_init = False
        # Reward shaping
        self.last_reward = None
        self.last_action_taken = None
        self.last_potential = None  # To store Φ(s) of the last state
        self.gamma = 0.99
        # Episode-level operational accumulators (reset on each reset()).
        # These back the terminal fields of info["operational"]; they are
        # cheap (one add / max per step) and avoid scanning orders or AGVs.
        self._prev_sim_time = 0.0
        self._prev_flow_time_area = 0.0
        self._ep_max_delivery_queue = 0
        self._ep_max_retrieval_queue = 0
        self._ep_charge_actions = 0
        self._ep_work_actions = 0
        self._ep_depleted_agv_time = 0.0
        self._ep_rl_decisions = 0
        if self.autoplay():
            _, _, done = self.__skip_fixed_decisions(False)
            if done:
                self.done_during_init = True

    def make_deterministic(self):
        travel_events = []
        for event in self.__core.events.running:
            if isinstance(event, DeliveryFirstLeg) or isinstance(event,
                    DeliverySecondLeg) or isinstance(event,
                    RetrievalFirstLeg) or isinstance(event,
                    RetrievalSecondLeg):
                heap.heappush(travel_events, event)
        self.__core.events.running = travel_events

    # <editor-fold desc="strategy Configuration">
    def __setup_strategies(self, selectable_strategies: list):
        """
        Splits the storages and retrieval strategies according to their
        strategy_type parameter, and initializes the strategy_configuration
        parameter defining the action space definition and action selection
        schemes.

        :param selectable_strategies: The list of strategies.
        :return: None
        """
        sto_opt, ret_opt, ch_opt, gc_opt = [], [], [], []
        for strategy in selectable_strategies:
            if strategy.type == 'delivery':
                sto_opt.append(strategy)
            elif strategy.type == 'retrieval':
                ret_opt.append(strategy)
            elif strategy.type == 'charging':
                ch_opt.append(strategy)
            elif strategy.type == 'go_charging':
                gc_opt.append(strategy)
            else:
                raise Exception("no target mode set")
        self.__storage_strategies = np.array(sto_opt)
        self.__retrieval_strategies = np.array(ret_opt)
        self.__charging_strategies = np.array(ch_opt)
        self.__go_charging_strategies = np.array(gc_opt)
        self.__setup_strategy_config()

    def _build_operational_info(self, action, decision_mode, acted_agv_id,
                                prev_sim_time, prev_flow_time_area, done):
        """Build the per-transition operational snapshot for info["operational"].

        Reads only cheap scalars already maintained by the simulation and
        updates the episode accumulators. Terminal-only fields are added
        when ``done`` is true. Does not scan orders, AGVs, events or storage.
        """
        s = self.__core.state
        t = s.trackers
        am = s.agv_manager
        sim_time = s.time
        delta_sim_time = sim_time - prev_sim_time
        flow_time_area = t.flow_time_area
        delta_flow_time_area = flow_time_area - prev_flow_time_area
        n_depleted = am.get_n_depleted_agvs()
        n_free = am.get_n_free_agvs()
        n_busy = am.get_n_busy_agvs()
        n_queued_delivery = t.n_queued_delivery_orders
        n_queued_retrieval = t.n_queued_retrieval_orders
        agv_battery = None
        if acted_agv_id is not None and acted_agv_id in am.agv_index:
            agv_battery = float(am.agv_index[acted_agv_id].battery)
        selected_action = int(action) if isinstance(action, (int, np.integer)) else None
        # Episode accumulators (updated every transition; read on terminal).
        self._ep_max_delivery_queue = max(self._ep_max_delivery_queue,
                                          n_queued_delivery)
        self._ep_max_retrieval_queue = max(self._ep_max_retrieval_queue,
                                           n_queued_retrieval)
        if decision_mode == "charging_check":
            if selected_action == 0:
                self._ep_work_actions += 1
            elif selected_action is not None and selected_action > 0:
                self._ep_charge_actions += 1
        # Right-endpoint Riemann sum of the depleted-AGV count over sim time.
        self._ep_depleted_agv_time += n_depleted * delta_sim_time
        terminal_reason = None
        if done:
            if self.__core.events.all_orders_complete() and t.n_active_orders == 0:
                terminal_reason = "completed"
            else:
                terminal_reason = "premature"
        info = {
            "simulation_time": float(sim_time),
            "delta_simulation_time": float(delta_sim_time),
            "decision_mode": decision_mode,
            "selected_action": selected_action,
            "current_agv_battery": agv_battery,
            "n_available_agvs": n_free + n_busy,
            "n_working_agvs": n_busy,
            "n_charging_agvs": int(am.n_charging_agvs),
            "n_depleted_agvs": n_depleted,
            "n_queued_delivery_orders": n_queued_delivery,
            "n_queued_retrieval_orders": n_queued_retrieval,
            "n_active_orders": t.n_active_orders,
            "delta_flow_time_area": float(delta_flow_time_area),
            "simulator_event_count": s.n_steps + s.n_silent_steps,
            "terminal_reason": terminal_reason,
        }
        if done:
            total_charging_time = float(sum(
                agv.charging_utilization for agv in am.agv_index.values()))
            completed_orders = len(t.finished_orders)
            total_orders = s.params.n_orders
            unfinished_orders = max(0, total_orders - completed_orders)
            info.update({
                "completed_orders": completed_orders,
                "total_orders": total_orders,
                "unfinished_orders": unfinished_orders,
                "average_service_time": float(t.average_service_time),
                "total_flow_time_area": float(flow_time_area),
                "flow_time_identity_error": float(
                    flow_time_area - t.total_service_time),
                "total_charging_time": total_charging_time,
                "total_depleted_agv_time": float(self._ep_depleted_agv_time),
                "max_delivery_queue": self._ep_max_delivery_queue,
                "max_retrieval_queue": self._ep_max_retrieval_queue,
                "charge_action_count": self._ep_charge_actions,
                "work_action_count": self._ep_work_actions,
                "rl_decision_count": self._ep_rl_decisions,
                "simulator_event_count": s.n_steps + s.n_silent_steps,
                "simulated_episode_duration": float(sim_time),
            })
        return info

    def step(self, action: Union[int, np.ndarray]):
        # TODO: revisit and refactor this!!
        if self.__core.state.params.charging_thresholds:
            self.last_action_taken = action
        else:
            self.last_action_taken = action#[0]
        if isinstance(self.action_space, gym.spaces.Discrete) and \
                isinstance(action, (int, np.integer)):
            if action < 0 or action >= self.action_space.n:
                raise ValueError(
                    f"action {action} out of range for Discrete({self.action_space.n})")
        decision_mode = self.__core.decision_mode
        # Capture the pre-step decision context (the AGV the agent is acting
        # on and the simulation clock before this action plays out). These
        # back the per-transition operational snapshot in info["operational"].
        acted_agv_id = self.__core.state.current_agv
        prev_sim_time = self.__core.state.time
        prev_flow_time_area = self.__core.state.trackers.flow_time_area
        self._ep_rl_decisions += 1
        direct_action = self.__transform_action(action)
        state, done = self.__core.step(direct_action)
        if self.__output_converter is None:
            # something other than RL is using this simulation
            if self.autoplay() and not done:
                state, reward, done = self.__skip_fixed_decisions(done)
            return state, None, done, False, {}
        # Save the decision context (what the agent acted on)
        original_decision_mode = decision_mode
        original_agv_id = state.current_agv
        # Autoplay fixed decisions to reach the next agent decision point
        if self.autoplay() and not done:
            _, _, done = self.__skip_fixed_decisions(done)
        # Build the per-transition operational snapshot from cheap scalar
        # reads of the post-autoplay state plus the episode accumulators.
        info = {"operational": self._build_operational_info(
            action, decision_mode, acted_agv_id,
            prev_sim_time, prev_flow_time_area, done)}
        # Compute observation AND reward from the same post-autoplay state
        # (temporal alignment: r_t and s_{t+1} must come from the same state)
        state_repr = self.__output_converter.modify_state(self.__core.state)
        legal_actions = self.get_legal_actions()
        reward = self.__output_converter.calculate_reward(
            self.__core.state, action, legal_actions,
            original_decision_mode, agv_id=original_agv_id)
        if done and hasattr(self.__output_converter, 'reward_setting') and \
                self.__output_converter.reward_setting == 7:
            reward += -self.__core.state.trackers.average_service_time / 3600
        self.last_reward = reward
        return state_repr, reward, done, False, info

    def test_sameSKU(self):
        for aisle in self.__core.state.state_cache.lane_manager.lane_index:
            for dir in self.__core.state.state_cache.lane_manager.lane_index[aisle]:
                stacks_in_lane = self.__core.state.state_cache.lane_manager.lane_index[aisle][dir]
                stacks_in_lane = [(*stack, 0) for stack in stacks_in_lane]
                stacks_in_lane_np = list(zip(*stacks_in_lane))

                lane = self.__core.state.S[stacks_in_lane_np[0], stacks_in_lane_np[1]]

                skus = 0
                for i in range(1, self.__env_input.params.n_skus + 1):
                    skus += np.any(lane == i)

                assert skus <= 1, lane

    def seed(self, seed=None):
        self.__core.inpt.seed = seed
        self.__core.set_seed(seed)
        return [seed]

    # def seed(self, seed):
    #     self.__core.seeds['np'] = seed
    #     self.__core.seeds['random'] = seed
    #     return [self.__core.seeds['np'], self.__core.seeds['random']]

    def get_legal_actions(self):
        n_ss = self.__storage_strategies.shape[0]
        n_rs = self.__retrieval_strategies.shape[0]
        if self.__strategy_configuration in {0, 1, 3, 4}:
            return self.__core.legal_actions
        elif self.__strategy_configuration == 2:
            if self.__core.decision_mode == "delivery":
                return self.__core.legal_actions
            else:
                return [i for i in range(n_rs)]
        elif self.__strategy_configuration == 5:
            if self.__core.decision_mode == "delivery":
                return self.__core.legal_actions
            else:
                return [i for i in range(n_rs)]
        elif self.__strategy_configuration == 6:
            if self.__core.decision_mode == "delivery":
                return [i for i in range(n_ss)]
            else:
                return self.__core.legal_actions
        elif self.__strategy_configuration == 7:
            if self.__core.decision_mode == "delivery":
                return [i for i in range(n_ss)]
            else:
                return self.__core.legal_actions
        elif self.__strategy_configuration == 8:
            if self.__core.decision_mode == "delivery":
                return [i for i in range(n_ss)]
            else:
                return [i for i in range(n_rs)]

    def reset(self, seed=None, options=None):
        self.last_potential = None
        initial_batteries = options.get('initial_batteries') if options else None

        if ((bool(self.__seeds_remaining) or bool(self.__seeds_used)) or
                (bool(self.__partitions_remaining) or bool(self.__partitions_used))):
            if len(self.__seeds_remaining) > 0:
                seed = self.__seeds_remaining.pop(0)
                self.__seeds_used.append(seed)
            else:
                self.__seeds_remaining = self.__seeds_used[1:]
                seed = self.__seeds_used[0]
                self.__seeds_used = [seed]
            if len(self.__partitions_remaining) > 0:
                pt = self.__partitions_remaining.pop(0)
                self.__partitions_used.append(pt)
            else:
                self.__partitions_remaining = self.__partitions_used[1:]
                pt = self.__partitions_used[0]
                self.__partitions_used = [pt]
            self.__env_input = Input(self.__env_input.params, seed, pt)
        else:
            self.__env_input = Input(self.__env_input.params)
        self.__core.inpt = self.__env_input
        self.__core.set_partition(self.__env_input.partition)
        self.__core.reset(None)
        if self.autoplay():
            self.__skip_fixed_decisions(False)

        # Apply configurable initial battery levels (for curriculum learning)
        if initial_batteries is not None:
            am = self.__core.state.agv_manager
            if isinstance(initial_batteries, (int, float)):
                for agv in am.agv_index.values():
                    agv.battery = float(initial_batteries)
            else:
                for i, agv in enumerate(sorted(am.agv_index.values(), key=lambda a: a.id)):
                    if i < len(initial_batteries):
                        agv.battery = float(initial_batteries[i])

        # Reset episode-level operational accumulators. The initial queue
        # sizes seed the maxima so the pre-step baseline is accounted for.
        self._prev_sim_time = self.__core.state.time
        self._prev_flow_time_area = self.__core.state.trackers.flow_time_area
        self._ep_max_delivery_queue = self.__core.state.trackers.n_queued_delivery_orders
        self._ep_max_retrieval_queue = self.__core.state.trackers.n_queued_retrieval_orders
        self._ep_charge_actions = 0
        self._ep_work_actions = 0
        self._ep_depleted_agv_time = 0.0
        self._ep_rl_decisions = 0

        if self.__output_converter is not None:
            self.__output_converter.reset()
            return self.__output_converter.modify_state(
                self.__core.state), {}
        else:
            return self.__core.state, {}

    def __skip_fixed_decisions(self, done):
        state_repr, reward = None, 0
        while self.autoplay() and not done:
            if self.__core.state.current_order == "delivery":
                action = self.__storage_strategies[0].get_action(
                    self.__core.state)
                state, done = self.__core.step(action)
                if self.__output_converter:
                    state_repr = self.__output_converter.modify_state(self.__core.state)
                    if not done:
                        legal_actions = self.__core.legal_actions
                        reward = self.__output_converter.calculate_reward(self.__core.state, action, legal_actions,
                                                                          "delivery")
                else:
                    state_repr = state
            elif self.__core.state.current_order == "retrieval":  # if current order is a retrieval order
                action = self.__retrieval_strategies[0].get_action(self.__core.state)
                state, done = self.__core.step(action)
                if self.__output_converter:
                    state_repr = self.__output_converter.modify_state(self.__core.state)
                    if not done:
                        legal_actions = self.__core.legal_actions
                        reward = self.__output_converter.calculate_reward(self.__core.state, action, legal_actions,
                                                                          "retrieval")
                else:
                    state_repr = state
            elif self.__core.state.current_order == "charging_check":
                if self.__go_charging_strategies[0]:
                    action = self.__go_charging_strategies[0].get_action(self.__core.state,
                                                                         self.core_env.previous_event.agv.id)
                else:
                    action = self.core_env.state.agv_manager.charge_needed(False, self.core_env.previous_event.agv.id)
                state, done = self.__core.step(action)
                if self.__output_converter:
                    state_repr = self.__output_converter.modify_state(self.__core.state)
                    if not done:
                        legal_actions = self.__core.legal_actions
                        reward = self.__output_converter.calculate_reward(self.__core.state, action, legal_actions,
                                                                          "charging_check")
                else:
                    state_repr = state
            elif self.__core.state.current_order == "charging":
                action = self.__charging_strategies[0].get_action(self.__core.state,
                                                                  self.core_env.previous_event.agv.id)
                state, done = self.__core.step(action)
                if self.__output_converter:
                    state_repr = self.__output_converter.modify_state(self.__core.state)
                    if not done:
                        legal_actions = self.__core.legal_actions
                        reward = self.__output_converter.calculate_reward(self.__core.state, action, legal_actions,
                                                                          "charging")
                else:
                    state_repr = state
            # if self.__output_converter:
            #     assert state_repr.shape == (900, )
        if self.__core.decision_mode == "charging" or self.__core.decision_mode == "charging_check":
            self.current_state_repr = state_repr
            # self.core_env.state.current_agv = self.core_env.previous_event.agv.id
        return state_repr, reward, done

    def autoplay(self):
        """
        checks whether the next action can be played automatically, like
        when there is a fixed strategy (configs 1, 3, 4, 5 and 7)
         """
        return ((self.__core.decision_mode == "delivery" and
                 self.__strategy_configuration in {3, 4, 5, 9}) or
                (self.__core.decision_mode == "retrieval" and
                 self.__strategy_configuration in {1, 4, 7, 9}) or
                (self.__core.decision_mode == "charging_check" and
                 self.__strategy_configuration == 4) or
                (self.__core.decision_mode == "charging" and
                 self.__strategy_configuration == 9))

    def __setup_strategy_config(self):
        """
        Initializes the strategy_configuration parameter influencing the action
        space definition and action translation to one of 11 integer values
        defined as follows:

         0: Direct storage action and direct retrieval action
         1: Direct storage action and fixed retrieval strategy
         2: Direct storage strategy and selectable retrieval strategy
         3: Fixed storage strategy and direct retrieval action
         4: Fixed storage strategy and retrieval strategy run
         5: Fixed storage strategy and selectable retrieval strategy
         6: Selectable storage strategy and direct retrieval action
         7: Selectable storage strategy and fixed retrieval strategy
         8: Selectable storage and retrieval strategies
         9: Fixed storage strategy, fixed retrieval strategy and fixed charging strategy

        :return: None
        """

        n_ss = self.__storage_strategies.shape[0]
        n_rs = self.__retrieval_strategies.shape[0]
        n_cs = self.__charging_strategies.shape[0]
        n_gc = self.__go_charging_strategies.shape[0]
        if n_ss == 1 and n_rs == 1 and n_cs == 1 and n_gc == 0:
            self.__strategy_configuration = 9
        elif n_ss == 0 and n_rs == 0:  # direct actions only
            self.__strategy_configuration = 0
        elif n_ss == 0 and n_rs == 1:
            self.__strategy_configuration = 1
        elif n_ss == 0 and n_rs > 1:
            self.__strategy_configuration = 2
        elif n_ss == 1 and n_rs == 0:
            self.__strategy_configuration = 3
        elif n_ss == 1 and n_rs == 1 and n_gc == 1:
            self.__strategy_configuration = 4
        elif n_ss == 1 and n_rs > 1:
            self.__strategy_configuration = 5
        elif n_ss > 1 and n_rs == 0:
            self.__strategy_configuration = 6
        elif n_ss > 1 and n_rs == 1:
            self.__strategy_configuration = 7
        else:  # n_ss > 1 and n_rs > 1:
            self.__strategy_configuration = 8

    def __update_strategies(self, direct_action):
        if self.__storage_strategies is not None:
            for strategy in self.__storage_strategies:
                strategy.update(direct_action)
        if self.__retrieval_strategies is not None:
            for strategy in self.__retrieval_strategies:
                strategy.update(direct_action)

    def __get_action_space(self):
        """
        Initializes the action space parameter based on the
        strategy_configuration.

        :return: None
        """
        assert -1 < self.__strategy_configuration <= 9
        n_rows = self.__core.inpt.params.n_rows
        n_columns = self.__core.inpt.params.n_columns
        n_levels = self.__core.inpt.params.n_levels
        n_ss = self.__storage_strategies.shape[0]
        n_rs = self.__retrieval_strategies.shape[0]
        n_cs = self.__charging_strategies.shape[0]
        if self.__strategy_configuration in {0, 1, 3}:
            self.action_space = gym.spaces.Discrete(
                n_rows * n_columns * n_levels)
        elif self.__strategy_configuration == 2:
            self.action_space = gym.spaces.Discrete(
                n_rs + n_rows * n_columns * n_levels)
        elif self.__strategy_configuration == 4:
            if isinstance(self.__core.inpt.params.charging_thresholds, list):
                n_thresholds = len(self.__core.inpt.params.charging_thresholds)
                self.action_space = gym.spaces.Discrete(n_thresholds)
            elif isinstance(self.__core.inpt.params.charging_thresholds, tuple):
                low, high = self.__core.inpt.params.charging_thresholds
                self.action_space = gym.spaces.Box(low=low, high=high)
        elif self.__strategy_configuration == 5:
            self.action_space = gym.spaces.Discrete(n_rs)
        elif self.__strategy_configuration == 6:
            self.action_space = gym.spaces.Discrete(
                n_ss + n_rows * n_columns * n_levels)
        elif self.__strategy_configuration == 7:
            self.action_space = gym.spaces.Discrete(n_ss)
        elif self.__strategy_configuration == 9:
            if isinstance(self.__core.inpt.params.charging_thresholds, tuple):
                # not used right now
                low, high = self.__core.inpt.params.charging_thresholds
                self.action_space = gym.spaces.Box(low=low, high=high)
            if isinstance(self.__core.inpt.params.charging_thresholds, list):
                # combined go charging and charging duration decision
                n_thresholds = len(self.__core.inpt.params.charging_thresholds)
                n_cs = self.core_env.state.agv_manager.n_charging_stations
                self.action_space = gym.spaces.Discrete(n_thresholds)
                # self.action_space = gym.spaces.MultiDiscrete([n_thresholds, n_cs+1])
            else:
                # Go to charging -> binary decision
                self.action_space = gym.spaces.discrete.Discrete(2)
        else:  # self.__strategy_configuration == 8:
            self.action_space = gym.spaces.Discrete(n_ss + n_rs)

    def __get_observation_space(self):
        """
        Initializes the observation space required by gym to a Box object as
        defined by gym.

        The observation (i.e. state) space dimension is inferred from the state
        representation returned by the state_transformer on the initial state.
        :return: None
        """
        if self.__output_converter is None:
            # something other than RL is using this simulation
            return
        state_repr = self.__output_converter.modify_state(
            self.__core.state)
        self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf,
                                                shape=state_repr.shape)

    def __transform_action(self, agent_action):
        """
        Switches between the 9 available decision interfaces and transforms the
        agent action accordingly into an environment core compatible decision.

        :param agent_action: The action as chosen by the agent.
        :return: The action compatible with the core.
        """
        if ((self.__core.decision_mode == "charging" and
            not self.__output_converter) or
                (self.__core.decision_mode == "charging_check" and not self.__output_converter)):
            # TODO: skip if RL
            return self.__transform_a_charging_duration(agent_action)
        if self.__strategy_configuration == 0:
            # both routing and sequencing direct actions
            return self.__transform_a_direct_action_run(agent_action)
        elif self.__strategy_configuration == 1:
            return self.__transform_a_direct_storage_fixed_retrieval(
                agent_action)
        elif self.__strategy_configuration == 2:
            return self.__transform_a_direct_storage_selectable_retrieval(
                agent_action)
        elif self.__strategy_configuration == 3:
            return self.__transform_a_fixed_storage_direct_retrieval(
                agent_action)
        elif self.__strategy_configuration == 4:
            return self.__transform_a_fixed_storage_fixed_retrieval(
                agent_action)
        elif self.__strategy_configuration == 5:
            return self.__transform_a_fixed_storage_selectable_retrieval(
                agent_action)
        elif self.__strategy_configuration == 6:
            return self.__transform_a_selectable_storage_direct_retrieval(
                agent_action)
        elif self.__strategy_configuration == 7:
            return self.__transform_a_selectable_storage_fixed_retrieval(
                agent_action)
        elif self.__strategy_configuration == 8:
            return self.__transform_a_selectable_storage_selectable_retrieval(
                agent_action)
        elif self.__strategy_configuration == 9:
            return self.__transform_a_fixed_storage_fixed_retrieval(
                agent_action)

        else:  # should not be possible at this point;
            raise Exception("no strategy configured")

    def __transform_a_direct_action_run(self, agent_action):
        # config 0
        return agent_action

    def __transform_a_direct_storage_fixed_retrieval(self, agent_action):
        # config 1
        if self.__core.decision_mode == "delivery":
            return agent_action
        else:
            return self.__retrieval_strategies[0].get_action(self.__core.state)


    def __transform_a_direct_storage_selectable_retrieval(self, agent_action):
        # config 2
        if self.__core.decision_mode == "delivery":
            return agent_action
        else:
            return self.__retrieval_strategies[agent_action].get_action(self.__core.state)

    def __transform_a_fixed_storage_direct_retrieval(self, agent_action):
        # config 3
        if self.__core.decision_mode == "delivery":
            return self.__storage_strategies[0].get_action(self.__core.state)
        else:
            return agent_action

    def __transform_a_fixed_storage_fixed_retrieval(self, agent_action):
        if self.__core.decision_mode == "charging":
            if isinstance(self.__core.inpt.params.charging_thresholds, list):
                threshold = self.env_input.params.charging_thresholds[
                    agent_action]
            else:
                # threshold = self.__denormalize_action(agent_action[0])
                threshold = agent_action[0]
            agv_id = self.core_env.previous_event.agv_id
            agvm = self.core_env.state.agv_manager
            agv = self.core_env.state.agv_manager.agv_index[agv_id]
            charge_to_full = threshold - agv.battery
            charging_duration = max(0.0, charge_to_full / agvm.charging_rate)
            # charging_duration = threshold / agvm.charging_rate
            return charging_duration
        if self.__core.decision_mode == "delivery":
            return self.__storage_strategies[0].get_action(self.__core.state)
        elif self.__core.decision_mode == "charging_check":
            # return agent_action[0].item()
            if len(self.__core.inpt.params.charging_thresholds) > 2:
                if agent_action == 0:
                    return agent_action
                #     print()
                threshold = self.env_input.params.charging_thresholds[
                    agent_action]
                agv_id = self.core_env.previous_event.agv_id
                agvm = self.core_env.state.agv_manager
                agv = self.core_env.state.agv_manager.agv_index[agv_id]
                charge_to_full = threshold - agv.battery
                charging_duration = max(0.0, charge_to_full / agvm.charging_rate)
                # charging_duration = threshold / agvm.charging_rate
                return charging_duration
            elif len(self.__core.inpt.params.charging_thresholds) == 2:
                return agent_action
        else:
            return self.__retrieval_strategies[0].get_action(self.__core.state)

    def __transform_a_fixed_storage_selectable_retrieval(self, agent_action):
        # config 5
        if self.__core.decision_mode == "delivery":
            return self.__storage_strategies[0].get_action(self.__core.state)
        else:
            return self.__retrieval_strategies[0].get_action(self.__core.state)

    def __transform_a_selectable_storage_direct_retrieval(self, agent_action):
        # config 6
        if self.__core.decision_mode == "delivery":
            return self.__storage_strategies[agent_action].get_action(self.__core.state)
        else:
            return agent_action

    def __transform_a_selectable_storage_fixed_retrieval(self, agent_action):
        # config 7
        if self.__core.decision_mode == "delivery":
            return self.__storage_strategies[agent_action].get_action(self.__core.state)
        else:
            return self.__retrieval_strategies[0].get_action(self.__core.state)

    def __transform_a_selectable_storage_selectable_retrieval(self, agent_action):
        # config 8
        if self.__core.decision_mode == "delivery":
            return self.__storage_strategies[agent_action].get_action(self.__core.state)
        else:
            return self.__retrieval_strategies[agent_action].get_action(self.__core.state)

    def __transform_a_charging_duration(self, agent_action):
        # config 8
        if self.__core.decision_mode == "charging" or self.__core.decision_mode == "charging_check":
            return agent_action

    def render(self, mode='dummy'):
        raise NotImplementedError

    # <editor-fold desc="Getters">
    @property
    def env_input(self):
        return self.__env_input

    @property
    def core_env(self):
        return self.__core

    @property
    def storage_strategies(self):
        return self.__storage_strategies

    @property
    def retrieval_strategies(self):
        return self.__retrieval_strategies

    @property
    def strategy_configuration(self):
        return self.__strategy_configuration

    def valid_action_mask(self):
        state = self.core_env.state
        agv_id = state.current_agv
        agv = state.agv_manager.agv_index[agv_id]
        battery_level = agv.battery
        charging_thresholds = np.array(state.params.charging_thresholds)
        n_cs = state.agv_manager.n_charging_stations
        if isinstance(self.action_space, gym.spaces.multi_discrete.MultiDiscrete):
            # First dimension mask
            mask = charging_thresholds > battery_level
            if battery_level <= 20:
                mask[0] = False
            else:
                mask[0] = True

            # Second dimension mask
            cs_mask = np.zeros([n_cs + 1])
            cs_mask[0] = 1

            for cs_idx, cs in enumerate(state.agv_manager.queued_charging_events):
                if state.agv_manager.queued_charging_events[cs]:
                    e = state.agv_manager.queued_charging_events[cs][0]
                    agv_id = e.agv_id
                    agv = state.agv_manager.agv_index[agv_id]
                    target_battery = e.check_battery_charge(state)
                    if target_battery > 30:
                        cs_mask[cs_idx + 1] = 1

            # if cs_mask.sum() > 1:
            #     cs_mask[0] = 0

            # Create a single flat array of the correct size
            total_mask = np.ones(sum(self.action_space.nvec), dtype=bool)

            # Fill in the mask values at the correct positions
            start_idx = 0
            for dim_idx, dim_size in enumerate(self.action_space.nvec):
                if dim_idx == 0:
                    total_mask[start_idx:start_idx + dim_size] = mask
                else:
                    total_mask[start_idx:start_idx + dim_size] = cs_mask
                start_idx += dim_size

            return total_mask

        if self.action_space.n == 2 and state.params.charging_thresholds[1] == 100:
            mask = charging_thresholds > battery_level
            if battery_level <= 20:
                mask[0] = False
            else:
                mask[0] = True
            return mask
        else:
            mask = charging_thresholds > battery_level
            if battery_level <= 20:
                mask[0] = False
            else:
                mask[0] = True
            try:
                assert battery_level >= 0
            except:
                print("Error in mask")
            return mask

    def action_masks(self) -> List[bool]:
        return self.valid_action_mask()
    # </editor-fold>

    def __deepcopy__(self, memo):
        return faster_deepcopy(self, memo)