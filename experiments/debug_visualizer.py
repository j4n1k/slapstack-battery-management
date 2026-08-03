from pathlib import Path
import json
import re

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap, BoundaryNorm


# -----------------------------
# Edit these
# -----------------------------
HEATMAP_DIR = Path("./slap_comparison/result_data_wepa/heatmaps")
OUT_DIR = Path("heatmap_plots")

STEP = "all"      # "latest", "all", or e.g. 10000
LEVEL = 0            # storage level to show
MODE = "occupancy"   # "level" or "occupancy"
SHOW_PATHS = True
SHOW = True          # show plot window
SAVE = True          # save png files
PATH_SOURCE = "travel_events"

# -----------------------------
# Storage key values
# -----------------------------
WALL = -1
AISLE = -2
SOURCE = -3
SINK = -4
MID_AISLE = -5
EMPTY = 0


def load_snapshot(path: Path) -> dict:
    with open(path, "r") as f:
        return json.load(f)


def to_array(snapshot: dict, key: str) -> np.ndarray:
    return np.asarray(snapshot[key]["data"], dtype=float)


def get_storage_view(storage: np.ndarray, level: int = 0, mode: str = "occupancy"):
    if storage.ndim == 2:
        return storage

    if mode == "level":
        return storage[:, :, level]

    if mode == "occupancy":
        base = storage[:, :, 0].copy()
        occupied = (storage > 0).sum(axis=2)

        view = base.copy()
        view[occupied > 0] = occupied[occupied > 0]
        return view

    raise ValueError(f"Unknown mode: {mode}")


def classify_storage(view: np.ndarray) -> np.ndarray:
    """
    Converts raw SLAPStack storage values into simple plot classes.
    """
    classified = np.full(view.shape, 5, dtype=int)

    classified[view == WALL] = 0
    classified[view == AISLE] = 1
    classified[view == MID_AISLE] = 2
    classified[view == SOURCE] = 3
    classified[view == SINK] = 4
    classified[view == EMPTY] = 5
    classified[view > 0] = 6

    return classified


def overlay_vehicles(ax, vehicle_matrix: np.ndarray):
    """
    Vehicle matrix:
        -1 = no vehicle
         0 = free AGV
         1 = busy AGV
    """
    free = np.argwhere(vehicle_matrix == 0)
    busy = np.argwhere(vehicle_matrix == 1)

    if len(free):
        ax.scatter(free[:, 1], free[:, 0], marker="o", s=70, label="free AGV")

    if len(busy):
        ax.scatter(busy[:, 1], busy[:, 0], marker="x", s=80, label="busy AGV")


def overlay_paths(ax, snapshot: dict):
    events = snapshot.get("travel_events", {})

    for order_number, event in events.items():
        if event.get("type") == "relocation":
            continue

        path = event.get("path")
        if not path or len(path) < 2:
            continue

        coords = np.asarray(path, dtype=float)

        rows = coords[:, 0]
        cols = coords[:, 1]

        ax.plot(
            cols,
            rows,
            linewidth=2.0,
            alpha=0.9,
            label=f"{event.get('type', 'event')} {order_number}",
        )

def plot_snapshot(json_path: Path):
    snapshot = load_snapshot(json_path)
    print_path_debug(snapshot, json_path.stem)
    storage = to_array(snapshot, "storage_matrix")
    vehicles = to_array(snapshot, "vehicle_matrix")

    view = get_storage_view(storage, level=LEVEL, mode=MODE)
    classified = classify_storage(view)

    cmap = ListedColormap([
        "#222222",  # wall
        "#dddddd",  # aisle
        "#bbbbbb",  # mid aisle
        "#4caf50",  # source
        "#f44336",  # sink
        "#ffffff",  # empty storage
        "#2196f3",  # occupied
    ])
    norm = BoundaryNorm(np.arange(-0.5, 7.5, 1), cmap.N)

    fig, ax = plt.subplots(figsize=(12, 8))
    ax.imshow(classified, cmap=cmap, norm=norm, origin="upper")

    overlay_vehicles(ax, vehicles)

    if SHOW_PATHS:
        overlay_paths(ax, snapshot)

    ax.set_title(f"Warehouse heatmap — step {json_path.stem} — {MODE}")
    ax.set_xlabel("column")
    ax.set_ylabel("row")

    ax.set_xticks(np.arange(-0.5, classified.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-0.5, classified.shape[0], 1), minor=True)
    ax.grid(which="minor", linewidth=0.3)

    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(loc="upper right")

    plt.tight_layout()

    if SAVE:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        out_path = OUT_DIR / f"{json_path.stem}.png"
        fig.savefig(out_path, dpi=160)
        print(f"saved {out_path}")

    if SHOW:
        plt.show()
    else:
        plt.close(fig)

def print_path_debug(snapshot: dict, step: str):
    state_paths = snapshot.get("paths", [])
    travel_events = snapshot.get("travel_events", {})

    event_paths = [
        (order_number, event)
        for order_number, event in travel_events.items()
        if event.get("path")
    ]

    print(f"\n--- step {step} ---")
    print(f"state['paths']: {len(state_paths)}")
    print(f"state['travel_events'] with path: {len(event_paths)}")

    for order_number, event in event_paths:
        path = event["path"]
        print(
            f"  order={order_number}, "
            f"type={event.get('type')}, "
            f"leg={event.get('leg')}, "
            f"sku={event.get('SKU')}, "
            f"path_len={len(path)}, "
            f"start={path[0]}, "
            f"end={path[-1]}"
        )

def numeric_sort_key(path: Path):
    match = re.search(r"\d+", path.stem)
    return int(match.group()) if match else path.stem


def get_snapshots():
    snapshots = sorted(HEATMAP_DIR.glob("*.json"), key=numeric_sort_key)

    if not snapshots:
        raise FileNotFoundError(f"No JSON files found in {HEATMAP_DIR}")

    if STEP == "latest":
        return [snapshots[-1]]

    if STEP == "all":
        return snapshots

    return [HEATMAP_DIR / f"{STEP}.json"]



for snapshot_file in get_snapshots():
    plot_snapshot(snapshot_file)