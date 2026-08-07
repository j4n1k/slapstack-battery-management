"""Deterministic entity-structured features for the supervised probe.

Extracts per-AGV and per-charging-station feature vectors from the simulator
state at a ``charging_check`` decision.  These features are computed
out-of-band for supervised training only; no RL observation, action space, or
simulator state is modified.

All features are deterministic functions of the state at the decision point
(no converter bookkeeping, no random sampling) and are bounded/normalized.
The per-AGV block is keyed by AGV id; the fixed-order flattened encoder treats
the id as positional, while the Deep Sets encoder pools the block
symmetrically (the ``is_focal`` flag makes the pooled representation identify
the AGV the decision concerns).
"""
import numpy as np

AGV_FEATURE_NAMES = [
    "battery",
    "status_free", "status_busy", "status_charging", "status_needs_charge",
    "dist_nearest_cs",
    "util_since_last_charge_rel",
    "orders_since_last_charge_rel",
    "is_focal",
]
CS_FEATURE_NAMES = [
    "pos_x", "pos_y",
    "queue_len_rel",
    "occupied",
    "charger_battery",
]

D_AGV = len(AGV_FEATURE_NAMES)
D_CS = len(CS_FEATURE_NAMES)


def _agv_status(agv):
    """Mutually-exclusive one-hot status: free / busy / charging / depleted."""
    if bool(agv.charging):
        return (0.0, 0.0, 1.0, 0.0)
    if bool(agv.charging_needed):
        return (0.0, 0.0, 0.0, 1.0)
    if bool(agv.free):
        return (1.0, 0.0, 0.0, 0.0)
    return (0.0, 1.0, 0.0, 0.0)


def compute_entity_features(state):
    """Return (agv_feats, cs_feats) as float32 arrays.

    agv_feats: (n_agvs, D_AGV), one row per AGV in id order.
    cs_feats:  (n_cs, D_CS), one row per charging station.
    """
    agvm = state.agv_manager
    n_agvs = agvm.n_agvs
    max_dist = float(agvm.router.max_distance) or 1.0
    cs_list = list(agvm.charging_stations)

    util_max = max((float(a.util_since_last_charge)
                    for a in agvm.agv_index.values()), default=0.0)
    orders_max = max((float(a.orders_since_last_charge)
                      for a in agvm.agv_index.values()), default=0.0)

    cs_queue = {}
    for cs in cs_list:
        n = 0
        if cs in agvm.booked_charging_stations:
            n += len(agvm.booked_charging_stations[cs])
        if cs in agvm.travel_to_charging_stations:
            n += len(agvm.travel_to_charging_stations[cs])
        cs_queue[cs] = float(n)

    cs_occupied = {}
    cs_charger_battery = {}
    for cs in cs_list:
        queue = agvm.queued_charging_events.get(cs)
        if queue and len(queue) > 0:
            cs_occupied[cs] = 1.0
            cs_charger_battery[cs] = float(queue[0].check_battery_charge(state))
        else:
            cs_occupied[cs] = 0.0
            cs_charger_battery[cs] = 0.0

    focal = state.current_agv
    agv_ids = sorted(agvm.agv_index.keys())
    agv_rows = []
    for agv_id in agv_ids:
        agv = agvm.agv_index[agv_id]
        d_min = min((agvm.router.get_distance(agv.position, cs)
                     for cs in cs_list), default=0.0)
        s_free, s_busy, s_charge, s_needs = _agv_status(agv)
        agv_rows.append([
            agv.battery / 100.0,
            s_free, s_busy, s_charge, s_needs,
            float(d_min) / max_dist,
            (float(agv.util_since_last_charge) / util_max) if util_max > 0 else 0.0,
            (float(agv.orders_since_last_charge) / orders_max) if orders_max > 0 else 0.0,
            1.0 if agv_id == focal else 0.0,
        ])

    cs_rows = []
    for cs in cs_list:
        # queue_len_rel mirrors FeatureConverterCharging.f_get_queue_len_cs*:
        # (travel_to + booked) normalized by n_agvs / 2, the repo convention.
        cs_rows.append([
            cs[0] / max_dist, cs[1] / max_dist,
            cs_queue[cs] / max(1, n_agvs / 2.0),
            cs_occupied[cs],
            cs_charger_battery[cs] / 100.0,
        ])

    return (np.asarray(agv_rows, dtype=np.float32),
            np.asarray(cs_rows, dtype=np.float32))
