"""Candidate implementation variants for the puffer-python-runtime study.

Each variant monkey-patches simulator classes in place after import. A variant
must preserve observable behavior exactly in the RL path (strategy config 9,
reward_setting 8); equivalence is verified by per-step fingerprints produced by
``benchmark_harness.py --verify``.
"""
from slapstack.interface import SlapEnv
from slapstack.core_state_location_manager import LocationManager

import numpy as np
from slapstack_controls.output_converters import FeatureConverterCharging


def _skip_fixed_decisions_original(self, done):
    """The unmodified implementation from worktree revision c0e5aeb, kept as
    the study reference so the harness can re-validate the retained E3 source
    change (interface.py) against it."""
    state_repr, reward = None, 0
    while self.autoplay() and not done:
        if self._SlapEnv__core.state.current_order == "delivery":
            action = self._SlapEnv__storage_strategies[0].get_action(
                self._SlapEnv__core.state)
            state, done = self._SlapEnv__core.step(action)
            if self._SlapEnv__output_converter:
                state_repr = self._SlapEnv__output_converter.modify_state(
                    self._SlapEnv__core.state)
                if not done:
                    legal_actions = self._SlapEnv__core.legal_actions
                    reward = self._SlapEnv__output_converter.calculate_reward(
                        self._SlapEnv__core.state, action, legal_actions,
                        "delivery")
            else:
                state_repr = state
        elif self._SlapEnv__core.state.current_order == "retrieval":
            action = self._SlapEnv__retrieval_strategies[0].get_action(
                self._SlapEnv__core.state)
            state, done = self._SlapEnv__core.step(action)
            if self._SlapEnv__output_converter:
                state_repr = self._SlapEnv__output_converter.modify_state(
                    self._SlapEnv__core.state)
                if not done:
                    legal_actions = self._SlapEnv__core.legal_actions
                    reward = self._SlapEnv__output_converter.calculate_reward(
                        self._SlapEnv__core.state, action, legal_actions,
                        "retrieval")
            else:
                state_repr = state
        elif self._SlapEnv__core.state.current_order == "charging_check":
            if self._SlapEnv__go_charging_strategies[0]:
                action = self._SlapEnv__go_charging_strategies[0].get_action(
                    self._SlapEnv__core.state,
                    self.core_env.previous_event.agv.id)
            else:
                action = self.core_env.state.agv_manager.charge_needed(
                    False, self.core_env.previous_event.agv.id)
            state, done = self._SlapEnv__core.step(action)
            if self._SlapEnv__output_converter:
                state_repr = self._SlapEnv__output_converter.modify_state(
                    self._SlapEnv__core.state)
                if not done:
                    legal_actions = self._SlapEnv__core.legal_actions
                    reward = self._SlapEnv__output_converter.calculate_reward(
                        self._SlapEnv__core.state, action, legal_actions,
                        "charging_check")
            else:
                state_repr = state
        elif self._SlapEnv__core.state.current_order == "charging":
            action = self._SlapEnv__charging_strategies[0].get_action(
                self._SlapEnv__core.state,
                self.core_env.previous_event.agv.id)
            state, done = self._SlapEnv__core.step(action)
            if self._SlapEnv__output_converter:
                state_repr = self._SlapEnv__output_converter.modify_state(
                    self._SlapEnv__core.state)
                if not done:
                    legal_actions = self._SlapEnv__core.legal_actions
                    reward = self._SlapEnv__output_converter.calculate_reward(
                        self._SlapEnv__core.state, action, legal_actions,
                        "charging")
            else:
                state_repr = state
    if (self._SlapEnv__core.decision_mode == "charging"
            or self._SlapEnv__core.decision_mode == "charging_check"):
        self.current_state_repr = state_repr
    return state_repr, reward, done


def apply_baseline():
    setattr(SlapEnv, "_SlapEnv__skip_fixed_decisions",
            _skip_fixed_decisions_original)
    return "baseline: c0e5aeb original implementation restored"


def apply_e3():
    return ("e3: retained source change already applied to interface.py "
            "__skip_fixed_decisions")


def _modify_state_e4(self, state):
    """E4: fill a preallocated observation buffer instead of building a new
    ``np.array`` per call. Feature values are identical; the caller must copy
    before the next ``env.step`` (SB3/DummyVecEnv copy observations; the harness
    converts immediately).
    """
    if state.agv_manager.agv_trackers.n_charges == 0:
        self.time_last_step = state.time
    buf = getattr(self, "_e4_obs_buf", None)
    if buf is None or len(buf) != len(self.feature_list):
        buf = np.empty(len(self.feature_list))
        self._e4_obs_buf = buf
    for i, feature_name in enumerate(self.feature_list):
        buf[i] = getattr(self, f"f_get_{feature_name}")(state)
    return buf


def _valid_action_mask_e4(self):
    """E4: reuse a preallocated thresholds array and boolean mask buffer for the
    Discrete charging-threshold action space (config 9). The MultiDiscrete path
    is left byte-for-byte identical to the original.
    """
    import gymnasium as gym

    state = self.core_env.state
    agv_id = state.current_agv
    agv = state.agv_manager.agv_index[agv_id]
    battery_level = agv.battery
    n_cs = state.agv_manager.n_charging_stations
    if isinstance(self.action_space, gym.spaces.multi_discrete.MultiDiscrete):
        # First dimension mask
        charging_thresholds = np.array(state.params.charging_thresholds)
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

    thresholds = getattr(self, "_e4_thresholds", None)
    if thresholds is None:
        thresholds = np.array(state.params.charging_thresholds)
        self._e4_thresholds = thresholds
    buf = getattr(self, "_e4_mask_buf", None)
    if buf is None or len(buf) != len(thresholds):
        buf = np.empty(len(thresholds), dtype=bool)
        self._e4_mask_buf = buf
    np.greater(thresholds, battery_level, out=buf)
    buf[0] = battery_level > 20
    assert battery_level >= 0
    return buf


def apply_e4():
    setattr(FeatureConverterCharging, "modify_state", _modify_state_e4)
    setattr(SlapEnv, "valid_action_mask", _valid_action_mask_e4)
    return ("e4: preallocated obs buffer in modify_state and thresholds/mask "
            "buffers in valid_action_mask")


def _invalidate_sku_location_cache_noop(self):
    """E5: ``invalidate_sku_location_cache`` only resets
    ``occupied_locations_cache``, whose reads are commented out
    (core_state_location_manager.py:728-734), so every call is dead work
    (core.py:326 and core.py:384, once per step_no_action event)."""
    return None


def apply_e5():
    setattr(LocationManager, "invalidate_sku_location_cache",
            _invalidate_sku_location_cache_noop)
    return ("e5: step_no_action invalidate_sku_location_cache made a no-op "
            "(cache is write-only)")


VARIANTS = {
    "baseline": apply_baseline,
    "e3": apply_e3,
    "e4": apply_e4,
    "e5": apply_e5,
}


def apply_variant(name):
    if name not in VARIANTS:
        raise ValueError(f"unknown variant: {name}")
    return VARIANTS[name]()
