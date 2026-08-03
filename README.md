# SLAPStack 
[![DOI](https://zenodo.org/badge/496690313.svg)](https://zenodo.org/badge/latestdoi/496690313)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

SLAPStack is a block-stacking warehouse simulation for the Autonomous Block 
Stacking Warehouse Problem (ABSWP) [[1]](#pfrommer2020) implementing the 
[OpenAI](https://gym.openai.com/) gym interface. 
The code can be used to test out Storage Location Allocation Problem (SLAP) and 
Unit Load Selection Problem (ULSP) algorithms individually or in conjunction. 

The simulation project includes the `WEPAStacks` data which includes the layout 
and 3 months of order information of a large-scale real-world clock stacking 
warehouse from [WEPA Hygieneprodukte GmbH](https://www.wepa.eu/de/).
Additionally, an anonymized use case dataset, `CrossStacks` associated with a 
medium-sized cross-docking terminal is made available. `CrossStacks` 

## SLAPStack Simulation
### Architecture

The project architecture follows the one introduced in [[2]](#rinciog2020), 
as can be seen in the partial class diagram below. The simulation entry point, 
which implements the gym interface is located in the `SlapEnv` class located in 
the `interface.py` module. `SlapEnv`, whose primary function is action- and 
state-space configuration and transformation, is a wrapper around the `SlapCore`
which contains the simulation logic. 

`SlapCore` is responsible for advancing the simulation when calling `step`. It 
uses an `EventManager` object to maintain the `Event` queues. The central 
SLAPStack communication structure is given by the `State` object contained by 
the `SlapCore`.  

The `State` contains several manager objects dedicated to distinct tasks. 
The `RouteManager`, for instance, is used to compute routes on the storage 
matrix `S` grid during `Transport` event initialization. The 3D state matrices 
`S`  (pallet SKUs information), `V` (vehicle positions), 
`B` (pallet batch information), and `T` (pallet arrival information) are shared 
between `State` and manager objects as needed (e.g. `V` is shared between 
`AmrManager` and `State`). 

The `interface_templates.py` module defines and documents the simulation 
parameter as well as the `SlapEnv` configuration objects, i.e. `Strategy` for 
allowing indirect actions and `OutputConverter` for transforming both the state 
representation and the reward returned by `SlapEnv.step()`.

<p align="center">
	<img src="1_environment/slapstack/readme/SLAPStack - UML Class.png" alt="class_diagram" width="1000"/>
</p>


### Events
At the core of the simulation lies the `future_events` queue. `future_events` is 
a time-sorted heap of self-handling events. During a simulation step, events are 
popped from this heap and their handle function is called leading to a state 
update. If a triggered event requires an external ULSP or SLAP decision, the 
execution halts, and the state is returned.
Events are either orders or transport events. Orders (`Delivery` or `Retrieval`) 
get added to the queue during initialization. Transport events 
(`Delivery/RetrievalFirst/SecondLeg`) are created on-demand. Of the 6 events 
present in the simulation, 2 are blocking, namely `Retrieval` and 
`DeliverySecondLeg`. The relationship between them is depicted event chain 
summary below.

<p align="center">
	<img src="1_environment/slapstack/readme/event_overview.png" alt="event_chains" width="1000"/>
</p>


### Routing and Runtime

The design lain down in [[2]](#rinciog2020) and implemented by SLAPStack leads 
to an efficient runtime in terms of event management and state updates. 
All state updates are run in constant or amortized constant time. 
Since, `future_events` is a binary heap, pushing `Order` events to it during 
initialization and  `Transport` events to it during `step` takes logarithmic 
time with respect to the total number of orders. This yields an asymptotic 
runtime of O(n log(n)), where n is the number of orders.

However, a particularity of SLAPStack is the fine-grained routing mechanism 
implemented. Whenever a `Transport` event is created, the exact closest grid 
cell route between the AMRs current position and its destination is computed. 
Dijkstra takes O(m log(m + l)) where m is the number of nodes and l is the 
number of edges in the routing graph. In our case, that would amount to 
O(m log m) with m being the number of grid cells in the BSWP (each grid cell is 
a routing graph node and each cell has four bidirectional edges, 
i.e. O(m log(m + l) = O(m log(m + 4m)) = O(m log(m)). 
To deal with this routing bottleneck, SLAPStack's `RouteManager` precomputes 
all routes over aisle tiles (the light blue tiles in the figure below) using 
the Floyed Warshall algorithm implemented in `scipy`. The exact route 
computation is then completed by adding lane traversal segments which runs in 
constant time (see figure).

Simulating a total of 400000 orders on CPU take around 1 hour.

<p align="center">
	<img src="1_environment/slapstack/readme/routing_scheme.png" alt="routing" width="350"/>
</p>

### Extensions

The latest version of this simulation contains extensions necessary to 
accommodate cross-docking use-cases and dual command cycle heuristics. These 
extensions are:
* dock to dock transports
* order queueing on AMRs

Additionally, AMRs are capable or transporting more than one load at a time 
(multiple forks).  

## Use Case Data

### WEPAStacks 

This dataset is based on a real-world block stacking warehouse from WEPA.

WEPA is one of the largest hygienic paper manufacturers in Europe with 
production plants and warehouses in currently six European countries 
(www.wepa.eu).

The dataset consists of three components:

1. the warehouse layout
2. the initial fill level
3. the order stream

#### Warehouse Layout

The grid-based warehouse layout shown in the figure below is used to store 
finished goods on standardized EUR-pallets that can be stacked up to 3 levels. 
The capacity of the warehouse is up to 19512 storage locations (6504 on the 
ground with stacking). The light-gray area shows the bidirectional pathways 
(aisles). Dependent on the type of vehicle they are double/three-lanes wide. 
The storage bays/lanes are the white areas with separating lines. The dark-gray 
surrounding wall and truck loading zone define the boundaries of the storage 
system. Interfaces to the outside world are 4 Inputs (I-points) that represent 
the production lines and 10 Outputs (O-points) for shipping. At I-points the 
delivered pallets are picked up and transported to a storage location. Upon the 
arrival of a retrieval order, pallets are provided at the O-points. O-points are
the staging areas in front of the dock doors. The truck loading process is not 
part of the use-case since it is executed by the truck drivers.

The warehouse layout is provided as csv-file with numbers from -5 to 0. A -5 
represents a travel path, -4 an O-point, -3 an I-point, -2 an aisle, -1 the 
warehouse boundaries and 0 the available storage locations.

<p align="center">
	<img src="1_environment/slapstack/readme/setup_a_layout_v3.png" alt="layout" width="700"/>
</p>

#### Initial fill level

The initial fill level is a dictionary of Stock Keeping Unit (SKUs) with the 
respective amount currently on stock at time zero. 

<p align="center">
	<img src="1_environment/slapstack/readme/initial_fill_lvl_1.png" alt="ini_fill" width="350"/>
</p>

#### Order stream

The order stream represents the daily in- and outbound flow with the exact 
arrival times of each delivery or retrieval order for a time period of 89 days 
(amounting to 4e5 orderes). Each order corresponds to a single pallet. 
While the inbound flow is based on a production frequency of 60 to 120 seconds, 
the outbound flow is mainly in full truck loads (FTL) with 33 pallets.

The orders are provided as a nested list. Each order comes with six parameters 
namely the type (delivery or retrieval), the SKU (number from 1 to 136), 
the order arrival time (absolute time in seconds counting from zero), 
the dock door (number from 1 to 4 from top to bottom for delivery and 1 to 10 
from left to right for retrieval), the batch number (number of production 
batches from 1 to 1498 for delivery and of truckload batches from 1 to 7496 
for retrieval) and the week number (from 1 to 14).

<p align="center">
	<img src="1_environment/slapstack/readme/order_stream_v1.png" alt="orders" width="500"/>
</p>

### CrossStacks
`CROSSStacks`, that was constructed based on two weeks of orders of a 
medium-sized, manually operated cross-docking terminal for food industry goods 
run by a large freight company. The data we provide was gathered with the help 
of a process mining company focusing on increasing the transparency of (manual) 
industrial processes without revealing any sensitive customer information.

As opposed to `WEPAStacks` the `CrossStacks` dataset consists of only two 
components, bacause the warehouse is empty at the beginning of a new day.

1. the warehouse layout
3. the order stream

#### Layout

The figure below depicts an overlay of the warehouse layout and storage regions 
tracked by the process mining company.
Yellow boxes represent inbound docks, brown boxes represent outboutnd docks.
The storage bays are represented by empty black rectangles.
The green-filled rectangles represent the storage regions tracked by the process
mining company.
Within the current use case stacking is not allowed.

<p align="center">
	<img src="1_environment/slapstack/readme/crossstacks_layout__real_sim_overlay_anon-1.png" alt="orders" width="500"/>
</p>

#### Order Stream
Cross-docking orders contain add a sixth field, namely the destination dock, to 
the structure previously described (cmp. figure below). 
This field is only relevant for delivery orders. 

The destination field was unavailable to us in an explicit form and needed to be 
inferred from the data. 
To that end, we used the motion tracking information together with a FIFO 
assumption to extract the destination dock of inbound orders: We aligned the 
orders entering and exiting the green storage regions in the layout figures 
using tracking timestamps and assigned the outbound docks to the corresponding 
inbound orders.

<p align="center">
	<img src="1_environment/slapstack/readme/order_stream_CROSSSTACKS.png" alt="orders" width="500"/>
</p>

# SLAPStack-Controls
This package contains several control heuristics associated with the SLAPStack 
block stacking warehouse (BSW) simulation. The code is hosted together with the 
simulation on [github](https://github.com/malerinc/slapstack).
SLAPStack contains two use cases, namely `WEPAStacks` and `Crossstacks`. 
See the linked repository for more information.

For `WEPAStacks`, the following storage location allocation problem (SLAP) 
strategies were implemented and tested (a comparison of these strategies is 
available through [[3]](#pfrommer2022)):
* Closest open pure lane (COPL) and
* Class-based popularity with the following stock keeping unit (SKU) popularity 
measures:
    * SKU turnover time (indirectly proportional to popularity)
    * The historic number of picks per SKU (directly proportional to popularity)
    * The number of future SKU picks over the next planning period, e.g. week 
    (directly proportional to popularity)
    * The historic SKU throughput calculated as the sum of picks and deliveries 
    per SKU (directly proportional to popularity)
    * The future SKU throughput over the next planning period

For `CrossStacks` (publication pending), the implemented strategies are:
* Closest to destination (CTD),
* Closest open location (COL),
* Random location (RND), and
* Two dual command cycle inspired heuristics:
  * Closest to the next delivery order (CTNR)
  * Shortest leg (SL)

Note that the `CrossStacks` SLAP strategies could be applied to the `WEPAStacks` 
use case and vice-versa, however this application has not yet been tested.

The following unit load selection problem (ULSP) policies are implemented:
* Batch Last In First Out (BLIFO)

# Battery Management

This package extends SLAPStack with battery management: charging stations
in the warehouse layout, battery consumption during travel, and
replenishment at charging stations.  AMRs have a battery level (0–100 %)
that depletes during travel and charges at stations.  The simulation
forces charging when battery drops below 20 %.

## Charging event chain

When a delivery or retrieval completes, the AGV is released and a
`GoChargingCheck` event is created.  This triggers a **charging_check**
decision: should the AGV go charge now?  If yes (or if battery < 20 %),
a `ChargingFirstLeg` travel event routes the AGV to a charging station.
On arrival, a **charging** decision determines the charging duration
(how long to charge / target battery level).

```
Delivery/RetrievalSecondLeg → GoChargingCheck (charging_check decision)
  → ChargingFirstLeg (travel to CS) → Charging (charging decision)
  → Relocation (AGV back in circulation)
```

<p align="center">
	<img src="1_environment/slapstack/readme/charging_event_chain.png" alt="charging event chain" width="500"/>
</p>

## Charging strategies

A charging strategy always requires two decisions: **when to charge** and
**how long to charge**.  In SLAPStack these can be handled by two
independent policies or by a combined policy:

- `LowTHChargePolicy(threshold)` — go charge when battery < threshold.
- `FixedChargePolicy(target)` — charge to a fixed target battery level.
- `FixedThreshold(low, high)` — charge to `high` when battery <= `low`.
- `HighLow(low, high)` — charge to `high` when queue = 0, to `low` when
  queue > 0 (queue-adaptive).
- `CombinedChargingPolicy` — decides both when and how long in one step.

## Battery model

`battery_capacity` is in ampere-hours (Ah) and is configurable per use
case.  `agv.battery` is 0–100 % of capacity.  Consumption and charging
rates scale by capacity (see `interface_templates.py:124-129`).

CrossStacks uses 100 Ah (slow depletion); WEPAStacks uses 52 Ah (faster
depletion, ~3000 steps from 99 % to 17 %).

See `docs/rl/battery_model.md` for the full battery model reference.

## Decision modes and configuration

SLAPStack surfaces four decision modes to the agent.  Which modes the agent
controls depends on the `action_converters` passed to `SlapEnv`:

| Decision mode | Meaning | Autoplayed when |
|---|---|---|
| `delivery` | Choose a storage location for a delivery | A `ClosestOpenLocation` or similar storage policy is fixed |
| `retrieval` | Choose which pallet/SKU to retrieve | A `BatchFIFO` or similar retrieval policy is fixed |
| `charging_check` | Decide whether the AGV should go charge | A `LowTHChargePolicy` or similar is fixed |
| `charging` | Decide the charging duration / target | A `FixedChargePolicy` or similar is fixed |

When a decision mode is autoplayed, the fixed strategy handles it in the
background and the agent never sees it.  The standard RL battery-management
configuration fixes SLAP, ULSP, and charging duration, exposing only the
`charging_check` decision to the RL agent:

```python
SlapEnv(
    params,
    state_converter=FeatureConverterCharging(features, reward_setting=8),
    action_converters=[
        BatchFIFO(),                        # retrieval (fixed)
        ClosestOpenLocation(very_greedy=False),  # storage (fixed)
        FixedChargePolicy(100),             # charging duration (fixed)
    ],
)
```

The agent's action space is `Discrete(len(charging_thresholds))` where
action 0 = "don't charge" and action i > 0 = "charge to thresholds[i]".
The 0 prefix in `charging_thresholds` is required so action 0 is always
valid (see `docs/rl/battery_model.md`).

For the full event/decision state machine, see `docs/simulation-flow.md`.

## Use-case configurations

The two battery-management use cases have distinct configurations.  Never
mix their parameters or results.

| Parameter | CrossStacks | WEPAStacks |
|---|---|---|
| Use case | `crossstacks_bm` | `wepastacks_bm` |
| AGVs | 7 | 40 |
| Charging stations | 4 | 3 |
| Levels | 1 | 3 (block stacking) |
| Battery capacity | 100 Ah | 52 Ah |
| Door-to-door | True | False |
| Material handling time | 45 s | 15 s |
| Storage policy | ClosestOpenLocation | ConstantTimeGreedyPolicy |
| Charging thresholds (RL) | `[0,30,40,50,60,70,80,90,100]` | `[0,40,50,60,70,80]` |

See `docs/rl/crossstacks_battery_management.md` and
`docs/rl/wepastacks_battery_management.md` for use-case-specific
documentation, baselines, training setups, and results.

# Running Experiments

## Simulation smoke test

```
uv run python experiments/run_simulation.py --use-case minislap --seed 56513 --max-decisions 25
```

## Fixed-policy diagnostics

```
uv run python experiments/run_crossstacks_diag.py    # CrossStacks, ~5 min
uv run python experiments/run_wepastacks_diag.py     # WEPAStacks, ~10 min
```

## RL training

```
# CrossStacks (short smoke test, ~2 min)
uv run python experiments/rl/trainer.py \
  model=ppo_cross sim_params=4cs-7agv-2pt-cross task=go_charging \
  experiment.total_timesteps=16384 experiment.use_wandb=false

# WEPAStacks (medium training, ~30 min)
uv run python experiments/rl/trainer.py \
  model=ppo_wepa sim_params=3cs-40agv-14pt-wepa task=go_charging \
  task.task.charging_thresholds=[0,40,50,60,70,80] \
  experiment.t_pt=[3] experiment.e_pt=[3] \
  experiment.total_timesteps=200000 experiment.use_wandb=false
```

## Model behavior analysis

```
uv run python experiments/rl/analyze_model_behavior.py \
  --model-path experiments/rl/logs/<run-dir>/PPO/best_model.zip \
  --use-case wepastacks_bm --partitions 3 6 12
```

## TensorBoard

```
uv run tensorboard --logdir experiments/rl/logs
```

See `experiments/rl/README.md` for the full command reference and
`docs/architecture.md` for package structure, Hydra config, and
simulator internals.

# Getting Started
## Installation
This project is packaged as a single installable project defined by the root
`pyproject.toml` (it installs both the `slapstack` simulator and the
`slapstack_controls` heuristics). The recommended workflow uses
[`uv`](https://docs.astral.sh/uv/) and Python >= 3.11.

1. Cloning the repository:
	```
	git clone https://github.com/malerinc/slapstack.git
	cd slapstack
	```
2. Create a virtual environment and install the project:
	```
	uv venv
	uv pip install -e .
	```
   The base install is enough to run the simulator, the controls heuristics and
   the comparison/episode scripts (no RL stack, no network).
3. (Optional) Install the RL stack for training/evaluation:
	```
	uv pip install -e ".[rl]"
	```
   Additional extras: `[viz]` (matplotlib/seaborn for plots), `[dev]`
   (pytest + notebook tooling). Combine as needed, e.g. `uv pip install -e ".[rl,viz,dev]"`.
4. To run the comparison experiment scripts from the repository root:
	```
	python experiments/slap_comparison/slap_strategy_cmp_crossstacks.py
	python experiments/slap_comparison/slap_strategy_cmp_wepastacks.py
	```

WandB is **opt-in**: training defaults to offline. Enable online logging with
`experiment.use_wandb=true` (Hydra override) or `WANDB_MODE=online`.

> Note: the legacy `slapstack` and `slapstack-controls` packages are also
> published on PyPI (upstream, without the battery-management extensions). This
> fork's canonical install is the root `pyproject.toml` above.

## Citing the Project
If you use `SLAPStack`, `WEPAStacks` or `CrossStacks` in your research, you can 
cite this repository as follows:

```
@misc{rinciog2023slapstack
    author = {Rinciog, Alexandru and Pfrommer, Jakob and Morrissey Michael 
      and Sohaib Zahid and Vasileva, Anna and Ogorelysheva, Natalia and 
      Rathod, Hardik and Meyer Anne},
    title = {SLAPStack},
    year = {2023},
    publisher = {GitHub},
    journal = {GitHub Repository},
    howpublished = {\url{https://github.com/malerinc/slapstack.git}},
}
```

# References
<a id="pfrommer2020">[1]</a> Pfrommer, J., Meyer, A.: Autonomously organized 
block stacking warehouses: A review of decision problems and major challenges. 
Logistics Journal: Proceedings 2020(12) (2020)

<a id="rinciog2020">[2]</a> Rinciog, A., Meyer, A.: Fabricatio-rl: 
A reinforcement learning simulation framework for production scheduling. 
In: 2021 Winter Simulation Conference (WSC).
pp. 1–12. IEEE (2021)

<a id="pfrommer2022">[3]</a> Pfrommer, J.; Rinciog, A.; Zahid, S.; Morrissey, M; 
Meyer A. (2022): SLAPStack: A Simulation Framework and a Large-Scale Benchmark 
Use Case for Autonomous Block Stacking Warehouses. 
International Conference on Computational Logistics (ICCL) 2022.



