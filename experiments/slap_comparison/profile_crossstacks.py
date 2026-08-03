import cProfile
import pstats

from line_profiler import LineProfiler

from experiments.slap_comparison.experiment_commons import run_episode
from slapstack import SlapCore
# from slapstack.helpers import parallelize_heterogeneously
from slapstack.interface_templates import SimulationParameters
from slapstack_controls.charging_policies import FixedChargePolicy, LowTHChargePolicy#, #OpportunityChargePolicy
from slapstack_controls.storage_policies import ClosestOpenLocation
# from slapstack_controls.storage_policies import OriginalShortestLeg
from slapstack_controls.storage_policies import ClosestToDestination
from slapstack_controls.storage_policies import ShortestLeg


def get_storage_strategies():
    storage_strategies = []
    storage_strategies += [
        # ClosestOpenLocation(very_greedy=False),
        # RandomOpenLocation(),
        # ClosestToNextRetrieval(very_greedy=False),
        # ClosestToDestination(very_greedy=False),
        ShortestLeg(very_greedy=False)
    ]
    return storage_strategies


params = SimulationParameters(
    use_case="crossstacks",
    use_case_n_partitions=2,
    use_case_partition_to_use=0,
    n_agvs=8,
    generate_orders=False,
    verbose=False,
    resetting=False,
    initial_pallets_storage_strategy=ClosestOpenLocation(),
    pure_lanes=False,
    # https://logisticsinside.eu/speed-of-warehouse-trucks/
    agv_speed=1.2,
    unit_distance=1.1,
    pallet_shift_penalty_factor=90,  # in seconds
    material_handling_time=45,
    compute_feature_trackers=True,
    n_levels=1,
    door_to_door=True,
    # update_partial_paths=False,
    agv_forks=1,
    charging_thresholds=[40, 50, 60, 70, 80],
    battery_capacity=52,
    # partition_by_day=True
)

# if __name__ == '__main__':
#     storage_policies = get_storage_strategies()
#     n_strategies = len(storage_policies)
#     n_agv = 8
#     params.n_agvs = n_agv
#     profiler = cProfile.Profile()
#     profiler.enable()
#     constraints_breached = run_episode(
#         simulation_parameters=params,
#         storage_strategy=ClosestToDestination(),
#         charging_strategy=FixedChargePolicy(100),
#         charging_check_strategy=LowTHChargePolicy(20),
#         print_freq=100000,
#         stop_condition=False,
#         log_dir='./result_data_crosstacks/'
#     )
#     profiler.disable()
#     profiler.dump_stats('run_episode.prof')
#     pstats.Stats('run_episode.prof').sort_stats('cumulative').print_stats(40)
if __name__ == '__main__':
    storage_policies = get_storage_strategies()
    params.n_agvs = 8

    lp = LineProfiler()
    lp.add_function(SlapCore.handle_event_and_update_env)
    lp_wrapper = lp(run_episode)

    constraints_breached = lp_wrapper(
        simulation_parameters=params,
        storage_strategy=ClosestToDestination(),
        charging_strategy=FixedChargePolicy(100),
        charging_check_strategy=LowTHChargePolicy(20),
        print_freq=100000,
        stop_condition=False,
        log_dir='./result_data_crosstacks/'
    )

    lp.print_stats()
    # params.n_agvs = n_agv
    # done_prematurely = parallelize_heterogeneously(
    #     [run_episode] * n_strategies,
    #     list(zip([params] * n_strategies,                    # params
    #              storage_policies,                           # policy
    #              [0] * n_strategies,                         # print_freq
    #              [False] * n_strategies,
    #              ['./result_data_dachser/'] * n_strategies,
    #              [True] * n_strategies,
    #              )))
