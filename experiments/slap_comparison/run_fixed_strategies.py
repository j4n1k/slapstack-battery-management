from pathlib import Path

from experiment_commons import run_episode
from slapstack.interface_templates import SimulationParameters
from slapstack_controls.storage_policies import (
    ClosestOpenLocation, ConstantTimeGreedyPolicy, ClassBasedPopularity
)
from slapstack_controls.charging_policies import (
    FixedThreshold
)


# Fixed configuration (no command line arguments)
USE_CASE = 'wepastacks_bm'
PT = 0
N_AGVS = 1
N_CS = 1
STORAGE = 'COL'  # 'COL' | 'CTG' | 'ClassBasedPopularity'
CHARGING_FIXED = 80
CHARGING_LOWER = 20
N_EPISODES = 1
LOG_DIR = './fixed_run'


class InitialPalletsGreedy:
    """Simple initial-pallet placement strategy used only during reset.

    It selects any open location for the current SKU and avoids AGV-occupied
    tiles. If no open location exists, raises RuntimeError.
    """
    def __init__(self):
        self.name = 'InitialPalletsGreedy'

    def get_action(self, state):
        # try SKU-specific open locations first
        sc = state.location_manager
        sku = getattr(state, 'current_sku', None)
        if sku is not None:
            open_locs = set(sc.get_open_locations(sku))
        else:
            open_locs = set(sc.get_open_locations())
        # remove AGV positions
        try:
            agv_positions = set(state.agv_manager.get_agv_locations())
        except Exception:
            agv_positions = set()
        open_locs = open_locs - agv_positions
        if not open_locs:
            # fallback: try any open locations
            open_locs = set(sc.get_open_locations()) - agv_positions
        if not open_locs:
            raise RuntimeError('No open locations available for initial pallet placement; capacity exceeded or configuration mismatch')
        # return a raveled location (int)
        return next(iter(open_locs))

def make_storage_strategy(name: str):
    if name == 'COL':
        return ClosestOpenLocation()
    elif name == 'CTG':
        return ConstantTimeGreedyPolicy()
    elif name == 'ClassBasedPopularity':
        # Use ClassBasedPopularity for initial fill behaviour
        return ClassBasedPopularity(init=True, n_zones=3)
    else:
        raise ValueError(f'Unknown storage strategy: {name}')


def main():
    # Use the fixed configuration constants above
    log_dir = Path(LOG_DIR)
    log_dir.mkdir(parents=True, exist_ok=True)

    storage_strategy = make_storage_strategy(STORAGE)
    # Use FixedThreshold for both strategies: triggers charging at LOWER threshold,
    # charges up to UPPER threshold. This prevents battery depletion.
    charging_strategy = FixedThreshold(CHARGING_LOWER, CHARGING_FIXED)
    charging_check_strategy = FixedThreshold(CHARGING_LOWER, CHARGING_FIXED)

    sim_params = SimulationParameters(
        use_case=USE_CASE,
        use_case_n_partitions=1,
        use_case_partition_to_use=0,
        partition_by_week=False,
        partition_by_day=False,
        n_agvs=N_AGVS,
        n_cs=N_CS,
        generate_orders=False,
        verbose=False,
        resetting=False,
        initial_pallets_storage_strategy=InitialPalletsGreedy(),
        pure_lanes=False,
        agv_speed=2.0,
        unit_distance=1.4,
        pallet_shift_penalty_factor=10,
        compute_feature_trackers=True,
        n_levels=3,
        charging_thresholds=[CHARGING_LOWER, CHARGING_FIXED],
        charge_during_breaks=False,
        battery_capacity=5000,
        interrupt_charging_mode=False
    )

    print(f"Starting fixed-strategy experiment: storage={STORAGE}, charging_fixed={CHARGING_FIXED}")
    for ep in range(N_EPISODES):
        print(f"Running episode {ep + 1}/{N_EPISODES} ...")
        try:
            end_state = run_episode(
                simulation_parameters=sim_params,
                storage_strategy=storage_strategy,
                charging_strategy=charging_strategy,
                charging_check_strategy=charging_check_strategy,
                print_freq=100000,
                warm_start=False,
                log_dir=str(log_dir),
                testing=True
            )
        except RuntimeError as e:
            print("Initial-pallet placement failed:", e)
            print("Possible fixes: reduce initial pallets in the use-case, choose a different use_case, or set generate_orders to True.")
            return
        except AssertionError as e:
            print("Assertion while placing initial pallets:", e)
            print("Check use-case initial fill vs warehouse capacity.")
            return
        if end_state:
            print(f"Episode finished.")
            print(f"  Makespan (simulation time): {end_state.time}")
            print(f"  Finished orders: {len(end_state.trackers.finished_orders)}")
            print(f"  Queued retrieval orders: {end_state.trackers.n_queued_retrieval_orders}")
            print(f"  Queued delivery orders: {end_state.trackers.n_queued_delivery_orders}")
        else:
            print("Episode returned no end state!")


if __name__ == '__main__':
    main()



