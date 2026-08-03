# Source: `SLAPStack_Simulation.pdf`

<!-- Page 0 of 15 -->

# **SLAPStack: A Simulation Framework and a Large-Scale Benchmark Use Case for Autonomous Block Stacking Warehouses** 



Jakob Pfrommer<sup>(B)</sup> , Alexandru Rinciog , Sohaib Zahid , Michael Morrissey , and Anne Meyer 

TU Dortmund University, Faculty for Mechanical Engineering, 44227 Dortmund, Germany jakob.pfrommer@tu-dortmund.de 

**Abstract.** Block stacking warehouses (BSWs), wherein products are kept in storage on the ground and/or stacked on top of each other, are ubiquitous along the supply chain. With the advent of autonomous forklifts, unmanned BSWs are an impending reality. However, to bridge the gap from isolated vehicles to a fully functioning warehouse, a vehicle control system capable of dealing with the complex interlaced problems associated with BSWs is required. To prove the feasibility of such a control system, we contribute three key elements. Firstly, we introduce SLAPStack, an event discrete simulation framework for BSWs covering all the required decision problems. Secondly, we present WEPAStacks, a largescale, real-world BSW use case containing data that spans three months of operations. Finally, we use the SLAPStack together with WEPAStacks to test different storage location assignment problem (SLAP) strategies using fixed unit-load selection and dispatching strategies. 

**Keywords:** Autonomous block stacking warehouses _·_ Benchmark dataset _·_ Event discrete simulation _·_ Storage location assignment problem 

## **1 Introduction** 

Block stacking warehouses (BSWs) have a high practical relevance and are used for varied applications along the supply chain. An example of such is WEPA’s large-scale finished goods BSW, presented in this paper, which is used to store output conveyed directly from production. In BSWs, pallets are placed on the floor and stacked on top of each other. Therefore, no expensive infrastructure is required. Pallets can have additional associated information, most importantly a stock keeping unit (SKU). Figure 1 shows the main components of a BSW in a 

This work was funded by the German Research Foundation through the Research Training Group 2193; we additionally thank WEPA Hygieneprodukte GmbH for providing the data required to evaluate this work. 

> _⃝_ c The Author(s), under exclusive license to Springer Nature Switzerland AG 2022 J. de Armas et al. (Eds.): ICCL 2022, LNCS 13557, pp. 291–305, 2022. https://doi.org/10.1007/978-3-031-16579-5_20

<!-- Page 0 of 15 -->

292 J. Pfrommer et al. 



**Fig. 1.** Example of a block stacking warehouse with a robotic forklift 

grid-based layout. Floor space is divided into storage bays and pathways (aisles). Storage bays consist of several lanes consisting of a sequence of stacks. 

BSW operation consists of solving a series of interdependent decision problems namely (1) the layout problem, (2) the vehicle dispatching problem (VDP), (3) the storage location assignment problem (SLAP), (4) the unit-load selection problem (ULSP), and (5) the unit-load relocation problem (ULRP). Before operations can start, the layout of the BSW must be set (1). During operation, whenever a pallet arrives at a warehouse source, we need to first dispatch a vehicle to pick it up (2). Then we need to decide where to place the pallet (3). On retrieval orders, a pallet with the correct SKU needs to be selected from the warehouse (4). Having decided which pallet to extract from the warehouse, we once again need to dispatch a vehicle to pick it up and move it to an exit. Additionally, it could make sense to relocate pallets, e.g. when no orders are present, to reduce blockages and improve service times (5). Blockages occur when the pallet to be retrieved is located behind others and relocation is necessary for pallet access. These decisions are taken such that the in- and outbound orders are processed according to an optimization goals, e.g. service or travel time. These problems, coupled with autonomous mobile robots (AMR) form the autonomous block stacking warehouse problem (ABSWP) [15]. 

Today, BSWs are still mainly operated by human forklift drivers. Human operators structure the storage space based on experience and use a set of rules to stay organized , e.g. dedicated storage locations or class-based storage with zones. Particularly in atypical situations, e.g. warehouse overflows, humans can maintain operations through improvisation. However, the information flow is often lacking, e.g. at shift changes. AMRs on the other hand have well defined communication interfaces, could apply sophisticated algorithms and adapt their strategies depending of the current state. Furthermore, AMRs can work around the clock and could lead to significant operations cost reduction. 

To convincingly prove the potential of AMR systems, we need to first demonstrate that they can tackle real world BSW operations. For a minimum viable solution, a control system is needed to accommodate at least three of the five decision problems, namely VDP, ULSP and SLAP. Furthermore, a realistic simulation model fine-grained enough to cover important BSW features is required

<!-- Page 0 of 15 -->

SLAPStack: A Simulation Framework and a Real-World Use Case 

293 

for investigating whether the orders are serviced successfully without leading to overfull BSW order queues. Third, real world data is needed to test and validate the control system. 

The current BSW state of the art reveals a gap with respect to three aspects. Firstly, BSW simulations are either not publicly available, e.g. [3], or overly simplistic, e.g. analytic models with assumptions such as single-command operations and single Input/Output (I/O) point. [4,13]. Secondly, to our knowledge, there are no publicly available BSW datasets. Finally, while individual BSW decision problems have garnered much attention, a holistic ABSWP solution perspective is still missing. 

While for VDP and ULSP intuitive heuristic solutions exist, the same cannot be said about SLAP. Without the loss of generality, always dispatching the closest vehicle to a target location (CVL) is a good strategy, if we cannot compute order sequences for the vehicles in advance. Last-in first-out (LIFO) or first-in first-out (FIFO) out are intuitively good strategies, depending on the lane depth, and type of goods stored in the warehouse, e.g. FIFO for perishable goods. 

Class-based storage strategies are most popular when it comes to warehouse organization [11]. However, it is often unclear how these strategies are set up and for which use cases they are truly appropriate. The general approach is to first define fixed zones within the warehouse for each class. Then SKUs are assigned to these zones based on some popularity metric like the number of picks for a certain time period (see e.g. [5]). When storing SKUs, the zone associated with the particular SKU class is selected for storage. Under closer inspection, this approach reveals a series of questions with no definitive answer, e.g. How many zones do we use? How do we draw the zones within the warehouse? How often do we redraw the zones? 

The goal of this work is to provide a believable, minimally viable solution for ABSWP. To that end we make the following contributions: (1) We offer SLAPStack, a fine-grained simulation framework covering three of the five ABSWP decision problems, (2) provide and discuss WEPAStacks, a large-scale real-world BSW use case dataset provided by WEPA, and (3) evaluate 16 SLAP strategies in terms of their ABSWP fit given LIFO as a fixed solver for ULSP and CVL for VDP. We start our elaboration with the related work in terms of warehouse simulation and SLAP in Section (2). This is followed by the description of SLAPStack and WEPAStacks in Sections (3) and (4) respectively. In Section (5) we present our computational experiments. We draw our conclusions in Section (6). 

## **2 Related Work** 

_Simulation Frameworks:_ While there are no publicly available simulation frameworks targeting BSWs, some exist for related domains. A type of warehouse that became popular in industrial applications in recent years is the robotic mobile fulfillment system (RMFS). In RMFS items are stored on movable shelves (pods) that are transported by robots to pick stations. The goods-to-man orderpicking system shares many properties with autonomously organized BSWs (e.g.

<!-- Page 0 of 15 -->

294 J. Pfrommer et al. 

grid-based layout and AMRs). The main difference is that the robots run dualcommand cycles to pick stations and drive under the pods. These pods are usually directly accessible (no multi-deep lanes) and are not stacked which results in less blockages in these storage systems. Several open-source simulation frameworks have been introduced starting with Alphabet Soup [9] and the more recent frameworks RAWSim-O [12] as well as RWARE [2,14]. 

Alphabet Soup is an event- and agent-based simulation framework written in Java that contains realistic models for robot behavior. It allows to study multiple decision problems like SLAP, the assignment of pods to pick stations, the replenishment of pods or the assignment of picking orders to pick stations [9]. In RAWSim-O a similar approach is used to build a simulation framework in C#. For this particular implementation a 2D and 3D visualization is available [12]. RWARE is a multi-agent simulation environment built on the Gym API in Python with the purpose to be used for reinforcement learning. It therefore is a leaner implementation compared to the detailed RAWSim-O [2,14]. 

_Storage Location Assignment Problem:_ Storage strategies concerning SLAP can be categorized according to the availability of information: no information (SLAP-NI), product information (SLAP-PI), and item information (SLAP-II) [7]. Simple storage storage rules in the category SLAP-NI are often based on time or distance. Well known are closest-open-location (COL) or random [7]. Using COL as a storage strategy is tantamount to simply choosing the closest available open location relative to the order entry point for storage. 

For SLAP-PI is available on a product level. This is for example conducted by analyzing the historical data for each SKU, also known as profiling (e.g. amount of picks per SKU over time). Based on this information, SKUs can be assigned to dedicated storage locations or to zones within the warehouse [5,7]. A well-known metric to assign items to dedicated storage locations is the Cube Order per Index. It represents the ratio of the required storage space and the demand rate per SKU [10]. For the class-based (CB) storage strategy, where a storage area is divided into a number of zones, each zone usually corresponds a class. SKUs are assigned to these classes based on Pareto’s Law (e.g. in case of three classes the well known ABC storage strategy). For instance the products with the highest number of picks over time are assigned to the most desireable zone [5]. Hausman et al. [8] compare a random-based, a dedicated turnover-based, and CB storage strategies in an automated storage and retrieval system. The CB strategy assigns SKUs into classes based on turnover and assigns the class with higher turnover to the zone with the smaller travel times. The turnover-based strategy achieves the best results. Recent publications by Rim´el´e et al. [16–18] address adaptive storage strategies in RMFS. They compare several storage strategies in an event discrete simulation with learning approaches [16]. In [18] they use Monte Carlo Tree Search guided by a neural network trained in a supervised fashion inspired by [21] to predict actions. The learning-based approaches outperform the rulebased strategies. 

SLAP-II requires detailed information, e.g. the due date for each item, to calculate the duration-of-stay [6]. In our use case the item due dates are not known in advance.

<!-- Page 0 of 15 -->

SLAPStack: A Simulation Framework and a Real-World Use Case 

295 

## **3 SLAPStack Simulation Framework** 

SLAPStack is an event discrete simulation embedding three of the five decision problems from Sect. 1, namely SLAP, ULSP and VDP. The implementation follows the architecture from [19]. The interaction between the simulation and a decision making algorithm (agent) is defined by the OpenAI Gym interface. The gym interface consists mainly of the functions init, reset, step [1]. 

The simulation usage begins by calling the reset function, which returns the initial simulation state. Thereafter, step is called on a loop until the simulation terminates (indicated by the done flag). step takes an action as a parameter and runs the simulation until the next action, e.g. storage allocation, is required. The step function exposes the current warehouse state together with an optional reward signal. The state serves to inform the agent action. 

Analogously to [19], agents can take direct actions, i.e. select a storage location for delivery/retrieval, or chose from a set of user defined WarehousePolicy objects, which in turn take the direct action. The agent state and the reward can be jointly configured by means of a custom OutputConverter object. 

An in depth elaboration of the simulation implementation would burst the frame of this work. Since SLAPStack is open-source (available with supplementary details and figures at [20]), in what follows, we only discuss key aspects of our simulation framework just enough for researchers to get started with our code. To that end we discuss the simulation inputs and initialization. A brief elaboration of the event management during a simulation step follows. Lastly, we sketch the mechanisms reflected by the simulation state. We use the typewriter font to indicate variables present in the implementation. 

### **3.1 Inputs and Initialization** 

The main simulation parameters are given by the warehouse layout, an order list, a number of AMRs together with their speed, the warehouse unit distance (of each tile), a set of initial SKUs and an optional storage strategy for ordering the initial SKUs. The layout is an integer matrix with specific integer encodings for storage locations, aisles, walls and docks inbound docks (see Sect. 4.2). Each tile in the matrix is assumed to have a symmetric spatial expansion corresponding to the unit distance parameter. The orders are lists of objects containing five fields namely type, arrival time in seconds, SKU, batch, and week number. The order type is either delivery or retrieval. The batch integer encodes the production lot for type delivery and each truckload for type retrieval. The week number enables the easy aggregation of order information. 

During initialization four three-dimensional matrices, specifically the storage matrix _S_ , the vehicle matrix _V_ , the arrival-time matrix _T_ and the batch matrix _B_ are populated. The first matrix dimensions (width and length) reflect the given layout. The user defined initial pallets storage strategy is used to select positions for the placement of the initial skus. _V_ is initialized by randomly sampling AMR positions from the collection of aisle positions.

<!-- Page 0 of 15 -->

296 J. Pfrommer et al. 

Having initialized the state matrices, the simulation proceeds to create Retrieval and Delivery events and to add them to the the main event queue, i.e. the future events heap, wherein the events are sorted by their arrival time. Then, the first event is popped from the heap, its handle function gets executed which leads to a state update and the initial state is returned. Depending on the order type, the decision mode variable is set in the state to either Delivery or Retrieval to indicate the type of decision the agent is supposed to make. Aside from ( _S, V, T, B_ ), the State contains several objects dedicated to managing specific state information, namely AMRManager, LocationManager, Trackers, RouteManager as well as a copy of the simulation input parameters save for the orders and initial SKUs. 

### **3.2 Step and Event Management** 

The simulation maintains six types of self handling Events of either Order (Delivery/Retrieval) or Transport type. The Transport types, which model the AMR movement through the warehouse, are DeliveryFirstLeg (drive empty to an I-point for pickup), DeliverySecondLeg (transport pallet to a free storage location), RetrievalFirstLeg (drive empty to the storage location for pickup), and RetrievalSecondLeg (transport pallet to an O-point). Transport events are directly associated with an Order event. Events can be either blocking, i.e. they require an agent decision, or non-blocking, meaning that the next heap event can be handled. 

The environment’s step function, works in three stages: During stage (1), the event associated with the current mode is created and added to future events. In stage (2), the event with the smallest occurrence time is popped from the future events heap and its handle function is called to update the environment state including the system time. These steps are repeated until a blocking event is encountered. Stage (3) handles the updates of the legal actions state property, marks current AMR positions and returns control to the agent. 

Transport events are created either as a result of an Agent action (DeliverySecondLeg, RetrievalFirstLeg), or they are created automatically as part of the handling logic of a different event (DeliveryFirstLeg, RetrievalSecondLeg). To enable the agent to track the transport routes, Transport events are additionally maintained in a running transport queue to which they are added on creation and removed on completion. During stage (3) of step, this queue is processed by calling partial handle on all contained events, which leads to the active AMR positions being updated in the state. 

Whenever a Delivery gets popped from the future events heap, an AMR must be selected and moved to the source to pick up the order. For now, dispatching decisions (i.e. AMR selection) are hard-wired into the simulation. The closest AMR to the respective source will be picked for the job. A DeliveryFirstLeg event is then created associating the chosen AMR with the triggering order. During Transport event creation, the AMR route and travel time are computed using the Dijkstra shortest path algorithm and the event is added to both future events and the running transport queues.

<!-- Page 0 of 15 -->

SLAPStack: A Simulation Framework and a Real-World Use Case 

297 

DeliveryFirstLeg events are blocking. When such an event is retrieved from the heap, the agent controlling the simulation needs to select an appropriate open storage location for the order contained in DeliveryFirstLeg. As a result of the agent action, a DeliverySecondLeg is created and added to the heap. Analogously to its DeliveryFirstLeg counterpart, the event completion time and the route taken are saved in the event properties. The order object carried by the DeliveryFirstLeg is passed on to the current event prior to adding the Transport to future events and running transport. 

When Retrieval orders arrive, the execution halts for the agent to pick an appropriate occupied position for the requested SKU. The closest free AMR to the picked position is then chosen for retrieving the SKU. The route between the vehicle and target position is calculated along with the required travel time and saved within a new RetrievalFirstLeg event along with the Retrieval order. 

When the handle function is called on a RetrievalFirstLeg, a RetrievalSecondLeg event is created and the order saved within the former event is passed along to the latter. A route is computed between the reached SKU position and the sink associated with the carried Retrieval order. The RetrievalSecondLeg is then added to the appropriate event queues. When popping and handling RetrievalSecondLeg and DeliverySecondLeg events, the AMR is simply released without any new events being created. 

The event chain lain down does not consider the situation in which all AMRs are busy transporting other orders. If no AMR is available on Order arrivals, the respective Delivery or Retrieval order will be added to the queued delivery orders or queued retrieval orders respectively. During stage (1) of the step function the order queues are processed by AMRs in a FIFO fashion whenever they become free again. 

### **3.3 State Management Mechanisms and Routing** 

The state management serves three distinct purposes, namely caching for simulation speedups (RouteManager), enforcing the correct simulation logic (LocationManager and AMRManager) and providing the simulation control with raw and aggregated state information ( _S, V, T, B_ and Trackers). The state is updated on event occurrence by the event’s handle function. 

The LocationManager is mainly used to maintain structures for the fast retrieval of occupied position indexed by SKU as well as the open storage locations. The current implementation limits the options available for placing pallets to avoid what we call “Swiss cheese” situations, i.e. creating holes in blocks of storage through improper placement of pallets. To that end, the legal delivery actions are the subset of open locations corresponding to the immediate lane border relative to the aisle. 

Three further mechanisms that impact legal actions are maintained by the LocationManager, namely lane purity, lane locks and pallet shifting. For the lane purity mechanism, whenever SKUs get placed in an empty lane, the lane gets assigned to that particular SKU. Whenever a new SKU is to be stored in the warehouse, the simulation form the set of legal actions by listing the positions

<!-- Page 0 of 15 -->

298 J. Pfrommer et al. 

in the lanes assigned to this particular SKU together with the unassigned lanes. If no adequate positions are available, but there are otherwise open positions in the warehouse, then any open positions are considered legal actions. The lane lock mechanism works as follows: Whenever an agent selects a position for either delivery or retrieval, the lane of the respective position gets locked. As a result, the lane positions cannot be used for neither retrieval nor delivery until the locking event finishes. 

The pallet shifting mechanism ensures that retrieving SKUs from the back of a lane does not lead to Swiss cheese. When selecting the legal actions for a particular Retrieval order, the first candidate set is, analogously to delivery, the outermost positions (border set) in every lane which contain the required SKU. If the border set for a particular SKU is empty but matching SKUs are available in the warehouse at deeper positions in the lanes, we allow retrieval from such positions. The AMR incurs a time penalty for every pallet it shifts away to reach the desired position. The hole that results from such a retrieval is plugged by pushing all pallets inward towards the bottom of the lane. 

All routes in SLAPStack are complete grid-cell sequences along the shortest path between an AMR position and its target, e.g. dock or storage locations. To speed up route computation, Dijkstra is performed on a routing graph comprised of a subset of all grid-cells, namely aisle and dock positions. Furthermore, routes are cached by the RouteManager for later reuse. 

## **4 WEPAStacks Benchmark** 

Along with our open-source simulation, SLAPStack, we publish the novel benchmark dataset WEPAStacks based on the in- and outbound flow of a large-scale BSW from WEPA. WEPA is one of the largest hygienic paper manufacturers in Europe with production plants and warehouses in currently six European countries. BSWs play a key-role for the storage of their goods, especially for situations where additional storage capacity has to be added on short notice. 

### **4.1 Warehouse Setup** 

The BSW in this use case contains only finished goods on pallets (Fig. 2b). The warehouse has a maximum capacity of 19512 storage locations (6504 locations on the ground with stacking up to three levels). Figure 2a shows the footprint of the warehouse. The light-gray area represents aisles, the white areas with separating lines are storage bays and the dark-gray areas outline the warehouse boundaries (surrounding wall and the truck loading zone). All aisles are wide enough to allow two-way traffic. This does not apply to the lanes. The pallets arrive at four input points (I-points) on conveyor belts from the production lines. Forklift drivers pick up the pallets at I-points and deliver them to a storage location in the warehouse. When a retrieval order arrives, pallets are picked up and transported to O-points. O-points represent the truck loading staging areas where pallets are provided at each dock door for shipping. The truck loading process is executed by external truck drivers and thus not part of our use case.

<!-- Page 0 of 15 -->

SLAPStack: A Simulation Framework and a Real-World Use Case 

299 



**Fig. 2.** Top view on the warehouse layout in (a). The aisle and loading zone is shown in (b) 

### **4.2 Dataset and Assumptions** 

The obtained dataset from WEPA consists of three components: the warehouse layout, the initial fill level per SKU, and the daily in- and outbound flow volume per SKU for a time period of three months (89 d). The vehicle fleet is not provided since the number of manually operated forklifts is not transferable to an automated system and must be determined. All pallets are assumed to be unit-loads that can be stacked up to three levels. In reality pallet height and weight as well as the stacking capability of different SKUs varies. To anonymize the data and generate the detailed in- and out-bound order history with exact arrival times required by SLAPStack, we made the following assumptions. 

For the inbound flow, we used the fact that WEPA’s production is highly automated and achieves steady outputs within production batches, but often requires long changeover times. As such we set the within production batch times are sampled from 60 to 120 s per pallet. The changeover times between production batches take from 30 to 120 min. Both are calculated via a uniform distribution. SKUs can be produced on all production lines around-the-clock. The arrival times are the cumulative sum of the sample times. 

For outbound flow, the products are mainly shipped via full truck loads of 33 pallets per truck. The standard opening hours of the warehouse are from 06:00-22:00. On weekends and public holidays the warehouse is usually closed, but there can be exceptions. The truck arrival times over the 16 opening hours follow a distribution with peaks in the morning hours and after lunch time. The loading time per truck in minutes is drawn uniformly at random from the interval [45 _,_ 90]. The times vary depending on the provisioning of pallets from storage and the skills of the truck drivers. The orders consist of six parameters namely the type (delivery or retrieval), the SKU (number from 1 to 136), the order arrival time (absolute time in seconds counting from zero), the dock door (number from 1 to 4 from top to bottom for delivery and 1 to 10 from left to right for retrieval), the batch number (number of production batches from 1 to 1498 for delivery and of truckload batches from 1 to 7496 for retrieval), and the week number (from 1 to 14). Each order represents a single pallet.

<!-- Page 0 of 15 -->

300 J. Pfrommer et al. 

WEPAStacks presents autonomous BSWs with a feasibility challenge: The ABSWP decisions need to be taken in such a way, that trucks never queue up at O-points and the production never needs to halt. This can be translated into the following (virtual) buffer constraints: For trucks not to queue up, the number of queued retrieval orders cannot exceed 330 (truck capacity _×_ 10 Ω-points). For deliveries we set a cumulative virtual buffer of 240 matching the maximum production capacity of one hour per line (60 pallets). 

## **5 Experiments** 

In this section we discuss the experiment setup derived from the WEPA use case and compare the performance of several CB storage policies as well as a variation of COL. We use a fixed ULSP strategy, namely LIFO, and a fixed VDP strategy which is, for now, hardwired in the simulation, namely CVL. 

### **5.1 Experiment Setup** 

The SLAP strategies chosen for evaluation are based on the popular COL and CB strategies. For the latter, we consider different parameter variations that fit the WEPA use case. We modified COL to use the pure-lane mechanism described in Sect. 3.3 by choosing the closest open pure lane (COPL) for delivery instead of any location. Therefore, the traditional COL is only encountered in situations where no pure lanes are available for a particular SKU. 

Our CB SLAP strategies are implemented as follows. (1) We use the current SKU amounts in the warehouse to estimate the relative space to be booked to a zone for a particular SKU. (2) We compute our zones in two steps: First we create a geometric progression for the percentage of space assigned to each zone. For three zones, for instance, this will result in a sequence close to 10%, 30%, and 60% of the available storage space. The more popular SKUs get assigned to the smaller zone. In a second step we order all lanes in the warehouse with respect to the average distance between lane access points and I- and O-points and distribute these (sorted) lanes according to the percentages computed in the first step. (3) On delivery, after choosing the appropriate SKU zone, we decide on the free slot within the zone using COPL. (4) If the target zone is full, we pick the next best zone. (5) We redraw the zones every 1000 orders. 

We define the SKU popularity based on which we assign SKUs to classes in one of five ways to empirically investigate their impact on WEPAStacks. (i) SKU Turnover time—T: The SKU turnover time we define as the average time between delivery and retrieval over all pallets of a particular SKU (see [8]). Higher turnover times are less popular. (ii/iii) Picks Past/Future—PP/F: We denominate pick popularity past/future as the cumulative SKU amounts over all retrieval orders of the past/future, the higher the pick number, the higher the popularity (e.g. PP [5]). (iv, v) SKU Throughput Past/Future—TP/F: By SKU throughput we mean the cumulative SKU amounts over all processed delivery

<!-- Page 0 of 15 -->

SLAPStack: A Simulation Framework and a Real-World Use Case 

301 

and retrieval orders of the past/future. Higher cumulative amounts map to a higher popularity. 

The coarse-grained future information for PF and TF is available for WEPAStacks on a weekly basis. While knowing the future SKU amounts is plausible, the exact delivery and retrieval times are not available to us. Hence this future information cannot be used for T-strategies. This, however, is not necessarily the case for every BSW use case. 

For each of the five popularity definitions we test a storage strategy version with two, three, and five classes. This amounts to a total of 16 storage strategies: COPL, T2 to T5, PP2 to PP5, PF2 to PF5, TP2 to TP5, and TF2 to TF5. Within this nomenclature, the numbers represent the respective number of classes. The following parameters complete our setup: The simulation uses 40 AMRs, a unit distance of 1.4 m, a constant AMR speed of 2 m per second and a pallet shift penalty of 20 s per pallet. 

### **5.2 Results** 

Table 1 shows the results achieved by the four best and four worst SLAP heuristics in terms of average service time, total distance traveled by AMRs, the maximum length of the delivery and retrieval queues, average end-state entropy, average turnover time (over all SKUs), and system throughput. 

**Table 1.** Metric values for the four best and four worst storage strategies. Rows are sorted by the average service time and the best results achieved are set in bold. 

|Metric||||||||
|---|---|---|---|---|---|---|---|
|Storage<br>Strategy|Average<br>Service<br>Time (s)|Total<br>Distance<br>(km/AMR)|Max.<br>Delivery<br>Queue|Max.<br>Retrieval<br>Queue|Average<br>Lanewise<br>Entropy|Average<br>Turnover<br>Time (days)|Average<br>Hourly<br>Throughput|
|COPL|**310.02**|**2648.83**|192|**293**|2.05|14.71|193.66|
|T5|317.69|2753.01|**188**|**293**|1.99|14.91|193.66|
|T2|335.03|2751.95|220|**293**|1.86|14.14|193.66|
|TF2|371.49<br>...|2732.78|490|**293**|1.91|14.26|**193.67**|
|PF2|650.06|2751.62|749|**293**|2.08|**14.07**|193.66|
|PP5|669.68|2756.39|1465|**293**|2.00|14.73|193.66|
|TP3|734.92|2745.33|947|**293**|1.94|14.11|193.66|
|PF5|749.89|2747.61|1581|**293**|**1.78**|14.57|193.66|



In terms of service time, we see that the time between order arrival and order completion is, on average, between 310.02 and 749.89 s. If all 10 Ω- points are occupied, this corresponds to an average provisioning time of 43<sup>s</sup><sup>_·_33</sup><sup><u>pallets</u></sup><sup>_·_10O-points</sup> (<sup>310</sup><sup>_._02</sup> 40 AMRs _·_ 60 s/min = 42 _._ 62775 min) and 103 min for the best and worst strategy respectively. Both of these times are acceptable given that around

<!-- Page 0 of 15 -->

302 J. Pfrommer et al. 

71 trucks need to be loaded daily in the present use case ( 40<sup><u>71</u></sup> AMRs<sup><u>trucks</u></sup> _·_<sup>_·_</sup> 60<sup><u>103</u></sup> min/h<sup><u>min</u>=</sup> 12 _._ 19 h). Judging the SLAP strategies by maximum delivery queue length, however, relativizes these results: Only COPL, T2, and T5 respect the virtual delivery buffer limit of 330 palettes. 

We define the average lanewise entropy as _LE_ :=<sup>�</sup> _SKU ∈L_<sup>_pSKU ·_</sup><sup>**log**(</sup><sup>_pSKU_),</sup> where _L_ is a lane and _pSKU_ the relative SKU amount in the lane. _LE_ takes values between 0 and _∞_ , with lower values signaling order and higher ones increasing disorder. The values in Table 1 show that all our storage strategies generate a significant amount of disorder in the warehouse, with COPL being the messiest feasible storage strategy and T2 the neatest. In terms of turnover and throughput, our results register little variation. This suggests that these metrics are dominated by the order sequence rather than the AMR behavior. 

Figures 3 and 4 show the evolution of six different metrics, namely the delivery queue length (3a), average service time (3b), fill level (3c), lanewise average entropy (3d), average utilization (4a) and snapshot utilization (4b) over the span of the simulation for the four best SLAP strategies. Four aspects which we refer to as Feasibility Bottleneck, Lane Homogeneity Impact, Disorder Management and ULRP Potential, become evident from an analysis of our results. 



<!-- Start of picture text -->
(a) Size (b) Average Service Time<br><!-- End of picture text -->

**Fig. 3.** Behavioral comparison of the four best storage strategies. 

_Feasibility Bottleneck:_ Finding SLAP heuristics that represent feasible ABSWP solutions in conjunction with CVL and LIFO is challenging. Figure 3 shows that TF2 exceeds the buffer limit (Fig. 3a) in situations of high entropy (Fig. 3d) and a high fill level (Fig. 3c). Hence the only viable candidates are COPL, T5 and T2. A possible explanation for COPL being the best solution in spite of the high

<!-- Page 0 of 15 -->

SLAPStack: A Simulation Framework and a Real-World Use Case 

303 

entropy it generates, may be the more homogeneous distribution of disorder generated by deferring the use of classes. The retrieval buffer limit is kept by all four best strategies (Table 1). 

_Lane Purity Impact:_ There seems to be an overall positive correlation between entropy (Fig. 3d) and service time (Fig. 3b). Note that the warehouse is originally fairly well organised, because all 13942 initial pallets are placed using TF3 with no zone re-computation. The warehouse order degenerates with time independently of storage strategy, because of a vicious circle where pure lanes gradually become less available given a higher fill level and more disorder. This could suggest that the AMR system is more efficient when there is less disorder in the warehouse. However, more experiments are required to isolate the impact of fill level and entropy on service time. 

_Disorder Management:_ From Table 1 and Fig. 3 we see that our SLAP strategies lead to high _LE_ values. In large BSWs with many SKUs, such as ours, human operators could quickly lose track of the SKU locations. An AMR system on the other hand, could handle the high degree of entropy. 

_ULRP Potential:_ From the Fig. 4a we can see that the average AMR utilization is at most 25%. This is natural, since the warehouse is closed for retrieval during the night and for both retrieval and delivery during (most) weekends (Fig. 4b). During such periods, AMRs can be used to rearrange the SKUs within the warehouse to re-establish lane purity, thereby ensuring faster service times during periods with more frequent order arrivals. 



**Fig. 4.** AMR average and snapshot utilization over. 

## **6 Conclusion** 

Our contributions were threefold. Firstly, we introduced SLAPStack, a novel, fine-grained and configurable simulation framework covering three of the five main operational decision problems of BSWs. In its current form, SLAPStack is suitable for investigating layout problem, SLAP, and ULSP strategies. Given SLAPStack’s modular architecture, the framework is easily extensible to enable

<!-- Page 0 of 15 -->

304 J. Pfrommer et al. 

the testing of VDP and ULRP solutions. Secondly, we discussed WEPAStacks, a large-scale real-world benchmark dataset containing the in- and outbound flow as well as the exact layout of a real warehouse managed by WEPA. We opensourced both SLAPStack and WEPAStacks through [20]. Thirdly, we used both simulation and dataset to explore 16 different SLAP strategies given fixed ULSP and VDP strategies (LIFO and CVL respectively). 

Three of the 16 SLAP strategies managed the in- and outbound orders such that no delays were incurred by production and outbound trucks. Therefore, we achieved our goal of providing a minimally viable solution for the WEPAStacks ABSWP. The results reveal COPL to be the best strategy in terms of average service time and AMR travel distance. Furthermore, we drew four general conclusions for the WEPAStacks use case: We identified the delivery queue length as the _feasibility bottleneck_ , hypothesized the _lane purity impact_ on the operational warehouse performance, noted the advantage of a AMR system in terms of _disorder management_ and underlined the _ULRP potential_ for ABSWPs. 

Our current work opens up a wide avenue of research. On the one hand, SLAPStack needs to be extended to cover more use cases, be closer to direct AMR interaction and embed the missing ABSWP decision problems in a configurable fashion. To these ends, an explicit pallet-shifting and conflict-free routing mechanism must be implemented and two new decision modes dedicated to unit load relocation and vehicle dispatching must be added. Given the low average utilization of the AMRs and the improved service times in case of less disorder, reshuffling strategies for the ULRP are particularly promising areas of future inquiry. A wider-reaching SLAPStack would allow for the better evaluation and validation of ABSWP solutions. 

On the other hand, SLAPStack coupled with WEPAStacks, already offers a solid testbed for more sophisticated decision algorithms for the constituent problems individually and as an ensemble. Since our simulation framework implements the OpenAI Gym interface, Reinforcement Learning approaches can be used for control. Furthermore, decision algorithms could consider more, or even all, the available planning information (the currently queued orders, AMR positions etc.) to reach better solutions, e.g. through (stochastic, ML guided etc.) search. Last but not least, the metrics monitored by SLAPStack allow for the construction of datasets and training of Supervised Learning approaches. 

## **References** 

1. Brockman, G., et al.: Openai gym. CoRR abs/1606.01540 (2016). http://arxiv. org/abs/1606.01540 

2. Christianos, F., Sch¨afer, L., Albrecht, S.: Shared experience actor-critic for multiagent reinforcement learning. Adv. Neural. Inf. Process. Syst. **33** , 10707–10717 (2020) 

3. Clements, K., Sweeney, K., Tremont, A., Muralidhara, V., Kuhl, M.E.: Evaluation of warehouse bulk storage lane depth and ABC space allocation using simulation. In: Winter Simulation Conference (WSC), pp. 2239–2249 (2016)

<!-- Page 0 of 15 -->

SLAPStack: A Simulation Framework and a Real-World Use Case 305 

4. Fontana, M.E., Cavalcante, C.A.V.: Use of promethee method to determine the best alternative for warehouse storage location assignment. Int. J. Adv. Manuf. Technol. **70** (9), 1615–1624 (2014). https://doi.org/10.1007/s00170-013-5405-z 

5. Frazelle, E.H.: World-Class Warehousing and Material Handling. McGraw-Hill Education, New York (2016) 

6. Goetschalckx, M., Ratliff, H.D.: Shared storage policies based on the duration stay of unit loads. Manag. Sci. **36** (9), 1120–1132 (1990) 

7. Gu, J., Goetschalckx, M., McGinnis, L.F.: Research on warehouse operation: a comprehensive review. Eur. J. Oper. Res. **177** (1), 1–21 (2007) 

8. Hausman, W.H., Schwarz, L.B., Graves, S.C.: Optimal storage assignment in automatic warehousing systems. Manag. Sci. **22** (6), 629–638 (1976) 

9. Hazard, C.J., Wurman, P.R., D’Andrea, R.: Alphabet soup: a testbed for studying resource allocation in multi-vehicle systems. In: Proceedings of AAAI Workshop on Auction Mechanisms for Robot Coordination, pp. 23–30. Citeseer (2006) 

10. Heskett, J.L.: Cube-per-order index-a key to warehouse stock location. Transp. Distrib. Manag. **3** (1), 27–31 (1963) 

11. Le-Duc*, T., De Koster, R.B.: Travel distance estimation and storage zone optimization in a 2-block class-based storage strategy warehouse. Int. J. Prod. Res. **43** (17), 3561–3581 (2005) 

12. Merschformann, M., Xie, L., Li, H.: Rawsim-o: a simulation framework for robotic mobile fulfillment systems. arXiv preprint arXiv:1710.04726 (2017) 

13. Ozt¨urko˘glu,<sup>¨</sup> O.: A bi-objective mathematical model for product allocation in block<sup>¨</sup> stacking warehouses. Int. Trans. Oper. Res. **27** (4), 2184–2210 (2020) 

14. Papoudakis, G., Christianos, F., Sch¨afer, L., Albrecht, S.V.: Benchmarking multiagent deep reinforcement learning algorithms in cooperative tasks. In: Proceedings of the Neural Information Processing Systems Track on Datasets and Benchmarks (NeurIPS) (2021) 

15. Pfrommer, J., Meyer, A.: Autonomously organized block stacking warehouses: a review of decision problems and major challenges. Logistics J. Proc. **2020** (12) (2020) 

16. Rim´el´e, A., Gamache, M., Gendreau, M., Grangier, P., Rousseau, L.M.: Robotic mobile fulfillment systems: a mathematical modelling framework for e-commerce applications. Int. J. Prod. Res. **60** (11), 3589–3605 (2021) 

17. Rim´el´e, A., Grangier, P., Gamache, M., Gendreau, M., Rousseau, L.M.: E- commerce warehousing: learning a storage policy. arXiv:2101.08828 (2021) 

18. Rim´el´e, A., Grangier, P., Gamache, M., Gendreau, M., Rousseau, L.M.: Supervised learning and tree search for real-time storage allocation in robotic mobile fulfillment systems. arXiv:2106.02450 (2021) 

19. Rinciog, A., Meyer, A.: Fabricatio-rl: a reinforcement learning simulation framework for production scheduling. In: 2021 Winter Simulation Conference (WSC), pp. 1–12. IEEE (2021) 

20. Rinciog, A., Meyer, A.: Slapstack. GitHub Repository (2022). https://github.com/ malerinc/slapstack.git 

21. Silver, D., et al.: Mastering the game of go without human knowledge. Nature **550** (7676), 354 (2017)
