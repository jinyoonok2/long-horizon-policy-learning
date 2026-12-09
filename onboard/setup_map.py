"""Setup map: the 2D map a home robot builds once during setup, with room names (decisions 1-3).

Stand-in for the robot's own mapping run (a robot-built map is a later extension; the paper must say so):

- Occupancy from the simulator's FIXED structure only: walls, doorframes and objects flagged `is_static` in the
  house metadata (furniture incl. chairs). Movable objects (`is_static` false: small items, floor objects such as
  plants, bins, boxes) are removed. Door leaves are left out (door state is unknown; doorways are drawn open),
  using MolmoSpaces' top-down renderer (`ProcTHORMap.from_mj_model_path`), rendered at 1 cm and pooled to 5 cm
  cells (a cell is occupied if any 1 cm pixel is).
- Room labels: one label per room polygon of the house (the user names rooms in the setup app), e.g.
  "kitchen", "bedroom 2".
- Doorways: centre, the two rooms, and whether the doorway has a leaf (a door to open) or is an opening.
- Degradation to SLAM level (`degrade`, levels none / base / 2x): obstacle boundaries shifted by one cell per
  level in smooth random patches, missed boundary cells, spurious cells. These rates are our assumption (one 5 cm
  cell = the usual SLAM grid resolution), reported with the none / 2x levels; localization error is in
  `onboard.localization`.

Stored per house under $PART_BASELINE_ROOT/prepared/setup_maps/<split>/house_<n>.npz (raw, undegraded); noisy
versions are derived on the fly from (level, seed).

    python -m onboard.setup_map build --houses 1185 1126 [--split train] [--png]
"""
import argparse
import contextlib
import json
import os
from pathlib import Path

import numpy as np

CELL_M = 0.05
RENDER_PX_PER_M = 100
POOL = round(CELL_M * RENDER_PX_PER_M)
LEVELS = {"none": 0, "base": 1, "2x": 2}
# Degradation per level (scaled by the level factor): boundary shift in cells, fraction of boundary cells
# missed, fraction of free cells next to obstacles marked occupied.
BOUNDARY_SHIFT_CELLS = 1
BOUNDARY_PATCH_SIGMA_M = 0.5
MISSED_BOUNDARY_FRACTION = 0.02
SPURIOUS_FRACTION = 0.002

SCENES = {"train": "procthor-10k-train", "val": "procthor-10k-val", "test": "procthor-10k-test"}


def scene_dir(split: str) -> Path:
    from molmo_spaces.molmo_spaces_constants import ASSETS_DIR
    return Path(ASSETS_DIR) / "scenes" / SCENES[split]


def store_path(house: int, split: str = "train") -> Path:
    return Path(os.environ["PART_BASELINE_ROOT"]) / "prepared" / "setup_maps" / split / f"house_{house}.npz"


def movable_bodies(metadata: dict) -> set[str]:
    """Body names of objects that are not fixed (`is_static` false), with all their child bodies."""
    names = set()
    for key, value in metadata.get("objects", {}).items():
        if not value.get("is_static", True):
            names.add(key)
            names.update(value.get("name_map", {}).get("bodies", {}))
    return names


@contextlib.contextmanager
def without_bodies(names: set[str], door_leaves: bool = True):
    """While active, MolmoSpaces' map builder also deletes these bodies from the scene before compiling.

    With `door_leaves`, every jointed body inside a doorway (door leaves with their handles) goes too: the door
    state is unknown to the setup map, so doorways are drawn as openings.
    """
    from molmo_spaces.utils import scene_maps
    original = scene_maps._delete_blacklisted_bodies

    def delete(spec):
        count = original(spec)
        found = []

        def collect(body, in_doorway=False):
            name = body.name or ""
            if name in names or (door_leaves and in_doorway and len(body.joints) > 0):
                found.append(body)
                return
            for child in body.bodies:
                collect(child, in_doorway or name.startswith("doorway_"))

        collect(spec.worldbody)
        for body in found:
            spec.delete(body)
        return count + len(found)

    scene_maps._delete_blacklisted_bodies = delete
    try:
        yield
    finally:
        scene_maps._delete_blacklisted_bodies = original


def room_labels(rooms: dict) -> dict[str, str]:
    """Room id -> user-facing name: the room type in words, numbered when a type repeats ("bedroom 2")."""
    from chain_data.rooms import room_words
    counts, labels = {}, {}
    for room_id in sorted(rooms, key=lambda r: (rooms[r]["type"], r)):
        words = room_words(rooms[room_id]["type"])
        counts[words] = counts.get(words, 0) + 1
        labels[room_id] = words if counts[words] == 1 else f"{words} {counts[words]}"
    return labels


def rasterize_rooms(rooms: dict, order: list[str], shape, map_to_world) -> np.ndarray:
    """Room index grid (0 = no room, i + 1 = order[i]) from the room floor polygons, at cell centres."""
    import cv2
    world_to_cell = np.linalg.inv(map_to_world)
    grid = np.zeros(shape, np.int16)
    for i, room_id in enumerate(order):
        poly = rooms[room_id]["polygon"]
        rc = (np.c_[poly, np.ones(len(poly))] @ world_to_cell.T)[:, :2]
        pts = np.round(rc[:, ::-1] * 16).astype(np.int32)  # cv2 wants (x=col, y=row); 4 fractional bits
        cv2.fillPoly(grid, [pts], i + 1, lineType=cv2.LINE_8, shift=4)
    return grid


def build(house: int, split: str = "train") -> dict:
    """Raw setup map of one house (no degradation)."""
    import mujoco
    from molmo_spaces.utils.scene_maps import ProcTHORMap
    from chain_data.rooms import HouseRooms

    folder = scene_dir(split)
    stem = f"{split}_{house}"
    model_path = folder / f"{stem}.xml"
    metadata = json.loads((folder / f"{stem}_metadata.json").read_text())
    movable = movable_bodies(metadata)
    with without_bodies(movable):
        full = ProcTHORMap.from_mj_model_path(model_path=str(model_path), agent_radius=None,
                                              px_per_m=RENDER_PX_PER_M,
                                              device_id=int(os.environ.get("MUJOCO_EGL_DEVICE_ID", "0")))
    occupied_fine = ~full.occupancy.astype(bool)
    h, w = (occupied_fine.shape[0] // POOL) * POOL, (occupied_fine.shape[1] // POOL) * POOL
    pooled = np.ones(((occupied_fine.shape[0] + POOL - 1) // POOL, (occupied_fine.shape[1] + POOL - 1) // POOL), bool)
    block = occupied_fine[:h, :w].reshape(h // POOL, POOL, w // POOL, POOL).any(axis=(1, 3))
    pooled[: block.shape[0], : block.shape[1]] = block
    # Cell (r, c) covers fine pixels [r*POOL, (r+1)*POOL); its centre is fine pixel r*POOL + (POOL-1)/2.
    up = np.array([[POOL, 0, (POOL - 1) / 2], [0, POOL, (POOL - 1) / 2], [0, 0, 1]], float)
    fine_to_world = np.asarray(full.map_to_world, float)  # 3x3: (r, c, 1) -> (x, y, 0)
    map_to_world = fine_to_world @ up
    map_to_world2 = np.array([map_to_world[0], map_to_world[1], [0, 0, 1]])  # (r, c, 1) -> (x, y, 1)

    rooms = HouseRooms(model_path, metadata)
    labels = room_labels(rooms.rooms)
    order = sorted(rooms.rooms)
    room_grid = rasterize_rooms(rooms.rooms, order, pooled.shape, map_to_world2)

    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    doorway_bodies = {}
    for key, value in metadata.get("objects", {}).items():
        if value.get("category") == "Doorway" and key.startswith("doorway"):
            ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b) for b in value.get("name_map", {}).get("bodies", {})]
            doorway_bodies[key] = [i for i in ids if i >= 0]
    # Scenes load with door leaves open; the frame geometry is read with every doorway joint at 0 (closed).
    for j in range(model.njnt):
        if any(model.jnt_bodyid[j] in ids for ids in doorway_bodies.values()):
            data.qpos[model.jnt_qposadr[j]] = 0.0
    mujoco.mj_forward(model, data)
    doorways = []
    for key, value in metadata.get("objects", {}).items():
        if key not in doorway_bodies:
            continue
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, key)
        pair = [r for r in (rooms.door_rooms.get(key) or (None, None))]
        centre, normal = doorway_frame(model, data, doorway_bodies[key])
        doorways.append(dict(xy=data.xpos[body][:2].round(3).tolist() if body >= 0 else None,
                             centre=None if centre is None else centre.round(3).tolist(),
                             normal=None if normal is None else normal.tolist(),
                             rooms=[labels.get(r) for r in pair], room_ids=pair,
                             has_leaf=not str(value.get("asset_id", "")).startswith("Doorframe")))
    return dict(house=house, split=split, cell_m=CELL_M, occupied=pooled, room_grid=room_grid,
                room_names=[labels[r] for r in order], room_ids=order, map_to_world=map_to_world2,
                doorways=doorways, removed_movable_bodies=len(movable))


def doorway_frame(model, data, body_ids):
    """Centre (x, y) and unit normal of a doorway from the world bounding box of its frame and closed leaves: the
    box is wide along the wall and thin across it (ProcTHOR walls are axis-aligned)."""
    corners = []
    for g in range(model.ngeom):
        if model.geom_bodyid[g] not in body_ids:
            continue
        centre, half = model.geom_aabb[g, :3], model.geom_aabb[g, 3:]
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    local = centre + half * np.array([sx, sy, sz])
                    corners.append(data.geom_xpos[g] + data.geom_xmat[g].reshape(3, 3) @ local)
    if not corners:
        return None, None
    corners = np.asarray(corners)
    low, high = corners[:, :2].min(0), corners[:, :2].max(0)
    size = high - low
    normal = np.array([1.0, 0.0]) if size[0] < size[1] else np.array([0.0, 1.0])
    return (low + high) / 2, normal


def save(setup: dict, path: Path | None = None) -> Path:
    path = path or store_path(setup["house"], setup["split"])
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {k: setup[k] for k in ("house", "split", "cell_m", "room_names", "room_ids", "doorways",
                                  "removed_movable_bodies")}
    tmp = path.with_suffix(f".tmp{os.getpid()}.npz")
    np.savez_compressed(tmp, occupied=setup["occupied"], room_grid=setup["room_grid"],
                        map_to_world=setup["map_to_world"], meta=json.dumps(meta))
    tmp.replace(path)
    return path


def load(house: int, split: str = "train", path: Path | None = None) -> dict:
    with np.load(path or store_path(house, split)) as f:
        setup = json.loads(str(f["meta"]))
        setup.update(occupied=f["occupied"], room_grid=f["room_grid"], map_to_world=f["map_to_world"])
    return setup


def world_to_cell(setup: dict, xy) -> np.ndarray:
    """World (x, y) -> integer cell (row, col)."""
    xy = np.atleast_2d(np.asarray(xy, float))[:, :2]
    rc = np.c_[xy, np.ones(len(xy))] @ np.linalg.inv(setup["map_to_world"]).T
    return np.round(rc[:, :2]).astype(int)


def cell_to_world(setup: dict, rc) -> np.ndarray:
    rc = np.atleast_2d(np.asarray(rc, float))
    return (np.c_[rc, np.ones(len(rc))] @ setup["map_to_world"].T)[:, :2]


def degrade(occupied: np.ndarray, level: str, seed: int) -> np.ndarray:
    """SLAM-level version of a raw occupancy grid (True = occupied), deterministic in (level, seed).

    Thin structures (walls are one 5 cm cell here) are not shrunk: erosion deletes a whole wall segment inside a
    shrink patch, and A* could then plan through the wall. A SLAM map shifts a wall's boundary; it keeps the
    wall (12/9, after the onboard smoke 7131139)."""
    import cv2
    k = LEVELS[level]
    if k == 0:
        return occupied.copy()
    rng = np.random.default_rng(seed)
    occ = occupied.astype(np.uint8)
    shift = BOUNDARY_SHIFT_CELLS * k
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * shift + 1, 2 * shift + 1))
    sigma = BOUNDARY_PATCH_SIGMA_M / CELL_M
    field = cv2.GaussianBlur(rng.standard_normal(occ.shape).astype(np.float32), (0, 0), sigma)
    field /= field.std() + 1e-9
    grown, shrunk = cv2.dilate(occ, kernel), cv2.erode(occ, kernel)
    thin = occ.astype(bool) & ~cv2.dilate(shrunk, kernel).astype(bool)  # what an opening removes
    out = np.where(field > 1.0, grown.astype(bool),
                   np.where(field < -1.0, shrunk.astype(bool) | thin, occ.astype(bool)))
    boundary = out & ~cv2.erode(out.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    out[boundary & (rng.random(out.shape) < MISSED_BOUNDARY_FRACTION * k)] = False
    near = cv2.dilate(out.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool) & ~out
    out[near & (rng.random(out.shape) < SPURIOUS_FRACTION * k)] = True
    return out


def png(setup: dict, path: Path, occupied: np.ndarray | None = None, marks=()) -> None:
    """Picture of the map: rooms tinted, obstacles black, doorways (with leaf) red / openings blue."""
    import cv2
    occ = setup["occupied"] if occupied is None else occupied
    rng = np.random.default_rng(0)
    colours = rng.integers(150, 250, (len(setup["room_names"]) + 1, 3)).astype(np.uint8)
    colours[0] = 255
    img = colours[setup["room_grid"]]
    img[occ] = 0
    for door in setup["doorways"]:
        if door["xy"] is None:
            continue
        r, c = world_to_cell(setup, door["xy"])[0]
        cv2.circle(img, (int(c), int(r)), 3, (0, 0, 255) if door["has_leaf"] else (255, 0, 0), -1)
    for xy, colour in marks:
        rc = world_to_cell(setup, np.asarray(xy)[:, :2])
        for r, c in rc:
            cv2.circle(img, (int(c), int(r)), 1, colour, -1)
    img = cv2.resize(img, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
    for i, name in enumerate(setup["room_names"]):
        cells = np.argwhere(setup["room_grid"] == i + 1)
        if len(cells):
            r, c = cells.mean(0) * 4
            cv2.putText(img, name, (int(c) - 30, int(r)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    cv2.imwrite(str(path), img)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--houses", type=int, nargs="+", required=True)
    b.add_argument("--split", default="train")
    b.add_argument("--png", action="store_true", help="also write house_<n>_{none,base,2x}.png next to the npz")
    b.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    for house in args.houses:
        path = store_path(house, args.split)
        if path.exists() and not args.overwrite:
            setup = load(house, args.split)
        else:
            setup = build(house, args.split)
            save(setup)
        print(house, "cells", setup["occupied"].shape, "occupied %.2f" % setup["occupied"].mean(),
              "rooms", setup["room_names"], "doorways", len(setup["doorways"]),
              "movable removed", setup["removed_movable_bodies"], "->", path)
        if args.png:
            for level in LEVELS:
                png(setup, path.with_name(f"house_{house}_{level}.png"), degrade(setup["occupied"], level, house))


if __name__ == "__main__":
    main()
