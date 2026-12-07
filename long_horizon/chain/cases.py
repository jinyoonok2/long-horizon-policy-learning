"""Chain cases: door case -> through-door waypoint -> pick object and pick approach pose.

    python -m long_horizon.chain.cases scan --out scan.json            # offline, house JSON only
    python -m long_horizon.chain.cases one --scan scan.json --case train_052 --out DIR   # loads the scene (CPU)

Geometry is checked with the target door OPEN (the chain reaches the next room only
after opening). The A* map is static and treats doors as open, as in the door task.
"""
import argparse
import glob
import json
import math
import os
import random
import re
from pathlib import Path

import numpy as np

STORE = Path("/bigtemp/xna8aw/long-horizon-policy-learning")
SCENES = STORE / "cache/molmo-spaces-resources/scenes"
SPLIT = STORE / "datasets/long_horizon/long_horizon_01/split.json"
# Large, wall-mounted or soft items the pick data does not cover well.
SKIP = {"HousePlant", "Pillow", "ObjaWallMolding", "Painting", "ObjaPainting", "Television", "Laptop", "Statue",
        "Box", "Cloth", "TeddyBear", "Newspaper", "FloorLamp", "DeskLamp", "BaseballBat", "Boots", "Chair",
        "Desk", "Dresser", "GarbageCan", "LaundryHamper", "Sofa", "Bed", "Mirror", "Towel", "TowelHolder",
        "ToiletPaperHanger", "ShowerCurtain", "Plunger", "ScrubBrush"}
# Only everyday graspable objects. Tier 0: mid-sized AI2-THOR household objects; tier 1: everyday Objaverse items;
# tier 2: thin or tiny THOR objects (much harder to pick). Everything else (models, slabs, wall parts...) is skipped.
PREFER = ["Bowl", "Mug", "Cup", "Apple", "Tomato", "Potato", "RemoteControl", "SprayBottle", "SoapBottle", "Vase",
          "AlarmClock", "Bottle", "Candle", "Plate", "CellPhone", "Book", "Egg", "DishSponge", "ToiletPaper", "BasketBall",
          "TissueBox", "PaperTowelRoll", "SoapBar", "PepperShaker", "SaltShaker", "WineBottle", "Bread", "Lettuce",
          "Kettle", "Spatula", "Ladle"]
EVERYDAY = {"ObjaSprayCan", "ObjaAerosolCan", "ObjaSoap", "ObjaCleaningSponge", "ObjaSponge", "ObjaToiletPaperRoll",
            "ObjaToiletPaper", "ObjaCandle", "ObjaDecorativeCandle", "ObjaTapeDispenser", "ObjaStopwatch", "ObjaMug",
            "ObjaTissueBox", "ObjaRemoteControl", "ObjaBasketball", "ObjaToyBall", "ObjaVolleyball", "ObjaLunchbox",
            "ObjaMedicineBox", "ObjaSoapDispenser", "ObjaToothpasteTube", "ObjaExternalHardDrive", "ObjaBluetoothSpeaker",
            "ObjaWallet", "ObjaWebcam", "ObjaGamingMouse", "ObjaPuzzleCube", "ObjaTabletopClock", "ObjaBook"}
LAST = {"CreditCard", "Pencil", "Pen", "CD", "KeyChain", "Watch", "ButterKnife", "Fork", "Spoon", "Knife"}


def tier(category):
    """Pick preference (lower first) or None when the object should not be a pick target."""
    return 0 if category in PREFER else 1 if category in EVERYDAY else 2 if category in LAST else None


HEIGHT = (0.45, 1.3)          # object z range (pick data: 0.62-1.24 m)
RADII = (0.6, 0.55, 0.65, 0.5, 0.7, 0.75)
OPEN_FOR_CHECKS = (.75,)  # screening only: the traverse is re-planned at run time against the actual opened leaf
MAX_DIRECT_M = 1.5        # a straight (map-free) last leg to the pick pose must be short
# Receptacles of the released MolmoBot pick data (RECEPTACLE_TYPES_THOR) as body-name prefixes; soft or low
# ones (bed, sofa, chair, armchair) are left out. Toilets and sinks are not pick receptacles in that data.
SURFACES = ("diningtable", "countertop", "chestofdrawers", "desk", "stand", "coffeetable", "sidetable", "shelf",
            "tvstand", "stool", "objatvstand", "objadresser", "objaschooldesk", "objavanitytable")
LATERAL = (0., .15, -.15, .3, -.3, .45, -.45)   # sideways shift of the straight traverse line (m)
ANGLES = 24
# mode "sampler" (RB-Y1 pick datagen): safety radius of RBY1PickDataGenConfig; base radius below its 0.7 m limit, tried
# around the official pick benchmark median 0.63 m (range 0.49-0.70); object heights of that benchmark (0.61-1.11 m).
SAMPLER_SAFETY_M = .35
SAMPLER_RADII = (.6, .65, .55, .7, .5)
SAMPLER_HEIGHT = (.6, 1.15)


def inside(pt, poly):
    x, y = pt
    c = False
    for i in range(len(poly)):
        x1, y1 = poly[i]["x"], poly[i]["z"]
        x2, y2 = poly[(i + 1) % len(poly)]["x"], poly[(i + 1) % len(poly)]["z"]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            c = not c
    return c


def words(category):
    name = re.sub(r"^Obja", "", category)
    return re.sub(r"(?<!^)(?=[A-Z])", " ", name).lower()


def door_cases():
    split = json.loads(SPLIT.read_text())["pap"]["cases"]
    which = {c: k for k, v in split.items() for c in v}
    cases = {}
    for p in sorted(glob.glob(str(STORE / "artifacts/recordings/navigation_opening/train200*/episodes/train_*/inputs/mission/case.json"))):
        cid = p.split("/episodes/")[1].split("/")[0]
        if cid in which:
            cases.setdefault(cid, (which[cid], p))
    for p in sorted(glob.glob(str(STORE / "datasets/long_horizon/long_horizon_01/starts/new_*/mission/case.json"))):
        cases[p.split("/starts/")[1].split("/")[0]] = ("new_train", p)
    return cases


def house_files(h):
    found = sorted(SCENES.glob(f"procthor-objaverse-train/*/train_{h}.json"))
    if not found:
        return None
    meta = found[-1].with_name(f"train_{h}_metadata.json")
    return json.loads(found[-1].read_text()), json.loads(meta.read_text())["objects"]


def scan(out):
    rows = []
    for cid, (split, path) in sorted(door_cases().items()):
        case = json.loads(Path(path).read_text())
        files = house_files(case["house_index"])
        row = dict(case=cid, split=split, path=path, house=case["house_index"], state="ok")
        rows.append(row)
        if not files:
            row["state"] = "no_scene"; continue
        house, meta = files
        door = next((v for v in meta.values() if case["target"] in v.get("name_map", {}).get("bodies", {})), None)
        hd = door and next((d for d in house["doors"] if d["id"] == door["object_id"]), None)
        if not hd:
            row["state"] = "door_unmapped"; continue
        rooms = {r["id"]: r for r in house["rooms"]}
        pair = [hd["room0"], hd["room1"]]
        here = [r for r in pair if r in rooms and inside(case["approach_pose"][:2], rooms[r]["floorPolygon"])]
        if len(here) != 1:
            row["state"] = "robot_room_unclear"; continue
        dest = next(r for r in pair if r != here[0])
        if dest not in rooms:
            row["state"] = "exterior"; continue
        did = int(dest.split("|")[1])
        objects = [dict(body=v["hash_name"], category=v["category"], words=words(v["category"]), parent=v.get("parent"))
                   for v in meta.values()
                   if v.get("room_id") == did and not v.get("is_static") and v.get("category") not in SKIP
                   and any("jntfree" in j for j in v.get("name_map", {}).get("joints", {}))]
        # doorway centre and unit normal into the destination room, from the wall line and hole span
        wall = [float(v) for v in hd["wall0"].split("|")[2:6]]
        p0, p1 = np.array(wall[:2]), np.array(wall[2:])
        along = (p1 - p0) / np.linalg.norm(p1 - p0)
        span = [hd["holePolygon"][0]["x"], hd["holePolygon"][1]["x"]]
        centre = p0 + along * (sum(span) / 2)
        normal = np.array([-along[1], along[0]])
        if not inside(centre + .5 * normal, rooms[dest]["floorPolygon"]):
            normal = -normal
        row.update(from_room=rooms[here[0]]["roomType"], to_room=rooms[dest]["roomType"], to_room_id=dest,
                   to_polygon=rooms[dest]["floorPolygon"], objects=objects, door_centre=centre.tolist(),
                   door_normal=normal.tolist(), door_width_m=abs(span[1] - span[0]), door_body=door["hash_name"])
        if not objects:
            row["state"] = "no_object"
    Path(out).write_text(json.dumps(rows, indent=1))
    ok = [r for r in rows if r["state"] == "ok"]
    from collections import Counter
    print(json.dumps(dict(cases=len(rows), ok=len(ok), states=Counter(r["state"] for r in rows),
                          ok_by_split=Counter(r["split"] for r in ok))))


def one(scan_path, cid, out, seed, mode="v6"):
    """mode "v6": hand-picked everyday categories on listed surfaces, robot facing the object 0.5-0.75 m away.
    mode "sampler": the RB-Y1 pick datagen conditions (RBY1PickDataGenConfig + PickTaskSampler): any object with a
    grasp file and a supporting surface, robot base on free space of the 0.35 m safety-radius occupancy map within
    SAMPLER_RADII of the object, object height inside the official pick benchmark range."""
    from navigation_opening.missions import load
    from navigation_opening.native import AStarExecutor, load_native_task
    from navigation_opening.start_sampling import collision_probe
    from long_horizon.skills.clearance import clear, target_free
    import mujoco
    row = next(r for r in json.loads(Path(scan_path).read_text()) if r["case"] == cid)
    folder = Path(out) / cid
    folder.mkdir(parents=True, exist_ok=True)
    audit = dict(case=cid, split=row["split"], house=row["house"], to_room=row.get("to_room"), rejections={})

    def finish(state, **extra):
        audit.update(state=state, **extra)
        (folder / "chain.json").write_text(json.dumps(audit, indent=1))
        print(json.dumps({k: audit.get(k) for k in ("case", "state", "object", "pick_distance_m")}))
        return audit

    if row["state"] != "ok":
        return finish(row["state"])
    case, episode_path = load(row["path"])
    approach = np.asarray(case["approach_pose"], dtype=float)
    sampler, task, _ = load_native_task(case, episode_path, folder / "native", 10)
    try:
        model, data = task.env.mj_model, task.env.mj_datas[0]
        # Chains use push doors only: a pulled leaf ends up on the robot's side, and in the first collection
        # runs the robot swept such doors shut on its way to the doorway. A pushed leaf swings into the next room,
        # so brushing it while passing only opens it further: contact with the target leaf is allowed.
        if not case["instruction"].startswith("Push"):
            return finish("pull_door")
        jid = task.door_object.get_hinge_joint_index()
        lo, hi = model.jnt_range[jid]
        probes = []
        for fraction in OPEN_FOR_CHECKS:
            data.qpos[model.jnt_qposadr[jid]] = lo + fraction * (hi - lo)
            mujoco.mj_forward(model, data)
            probes.append((fraction, collision_probe(task)))

        def free(pose):
            for fraction, probe in probes:
                data.qpos[model.jnt_qposadr[jid]] = lo + fraction * (hi - lo)
                mujoco.mj_forward(model, data)
                if not probe(pose):
                    return False
            return True
        passable = target_free(task, case["target"])
        planner = AStarExecutor(task, case["target"], approach).planner
        poly = row["to_polygon"]
        open_space = lambda xy: True
        if mode == "sampler":
            from molmo_spaces.utils.scene_maps import ProcTHORMap
            safety = ProcTHORMap.from_mj_model_path(
                model_path=str(task.env.current_model_path), agent_radius=SAMPLER_SAFETY_M, px_per_m=200,
                device_id=int(os.environ.get("MUJOCO_EGL_DEVICE_ID", "0")))

            def open_space(xy):  # occupancy is True on free cells (ProcTHORMap.get_free_points)
                px = safety.pos_m_to_px(np.array([[xy[0], xy[1], 0.]]))[0]
                inside_map = np.all(px >= 0) and np.all(px < safety.occupancy.shape)
                return bool(inside_map and safety.occupancy[px[0], px[1]])

        def cell(xy, tol=.25):
            d = planner.get_discrete_location(np.r_[xy, 0.])
            if d is None:
                return None
            back = planner.map.pos_px_to_m(np.array([d]) * planner.downscale)[0, :2]
            return tuple(d) if np.linalg.norm(back - np.asarray(xy)) <= tol else None

        def plan(a, b):
            ca, cb = cell(a), cell(b)
            if ca is None or cb is None:
                return None
            path = planner._compute_plan(ca, cb)
            return None if path is None or not len(path) else np.asarray(path)

        # 1. through-door waypoint on the doorway normal, inside the next room, facing into it
        # The doorway root body sits at the opening centre; the hole offset along the wall is ambiguous in house JSON.
        centre, normal = np.asarray(data.xpos[model.body(row["door_body"]).id][:2]), np.asarray(row["door_normal"])
        if not inside(centre + .5 * normal, poly):
            normal = -normal
        audit["door_centre"] = centre.tolist()
        yaw = math.atan2(normal[1], normal[0])
        along = np.array([normal[1], -normal[0]])
        # Straight traverse (no map): approach -> pre-door point -> waypoint, checked with the full robot
        # geometry against the opened door; shifted sideways so a half-open double door or the open leaf is avoided.
        waypoint = pre = None
        for lateral in LATERAL:
            p_pre = centre + lateral * along - .8 * normal
            if not passable(np.r_[p_pre, yaw]):
                audit["rejections"]["pre_door_collision"] = audit["rejections"].get("pre_door_collision", 0) + 1
                continue
            for d in np.arange(.9, 1.71, .1):
                p = centre + lateral * along + d * normal
                reason = ("outside_room" if not inside(p, poly) else "collision" if not free(np.r_[p, yaw])
                          else "motion" if not clear(approach, [np.r_[p_pre, yaw], np.r_[p, yaw]], passable) else None)
                if reason:
                    audit["rejections"]["waypoint_" + reason] = audit["rejections"].get("waypoint_" + reason, 0) + 1
                    continue
                waypoint, pre = np.r_[p, yaw], np.r_[p_pre, yaw]
                audit["traverse_lateral_m"] = lateral
                break
            if waypoint is not None:
                break
        if waypoint is None:
            return finish("no_waypoint", door_width_m=row["door_width_m"])
        # 2. pick object and a pick approach pose 0.5-0.7 m away, facing it
        rng = random.Random(f"{seed}:{cid}")
        objects = list(row["objects"])
        rng.shuffle(objects)
        height, radii = HEIGHT, RADII
        if mode == "sampler":
            from molmo_spaces.utils.grasp_sample import has_valid_grasp_file
            from molmo_spaces.utils.mujoco_scene_utils import get_supporting_geom
            assets = {v["hash_name"]: v.get("asset_id") for v in house_files(row["house"])[1].values()}
            for o in objects:
                o["asset_id"] = assets.get(o["body"])
            kept = [o for o in objects if o["asset_id"] and has_valid_grasp_file(o["asset_id"])]
            audit["rejections"]["no_grasp_file"] = len(objects) - len(kept)
            objects, height, radii = kept, SAMPLER_HEIGHT, SAMPLER_RADII
        else:
            objects = [o for o in objects if tier(o["category"]) is not None
                       and (o.get("parent") or "").split("_")[0] in SURFACES]
            objects.sort(key=lambda o: tier(o["category"]))  # stable: random order within each tier
        found = []
        for obj in objects:
            try:
                body = model.body(obj["body"]).id
                pos = np.asarray(data.xpos[body])
            except KeyError:
                audit["rejections"]["object_missing"] = audit["rejections"].get("object_missing", 0) + 1
                continue
            if not height[0] <= pos[2] <= height[1]:
                audit["rejections"]["object_height"] = audit["rejections"].get("object_height", 0) + 1
                continue
            if mode == "sampler":
                data.qpos[model.jnt_qposadr[jid]] = lo  # the door episode's closed state, as at load
                mujoco.mj_forward(model, data)
                support = get_supporting_geom(data, int(model.body_rootid[body]))
                if support is None or support < 1:
                    audit["rejections"]["no_support"] = audit["rejections"].get("no_support", 0) + 1
                    continue
            best = None
            for r in radii:
                for k in range(ANGLES):
                    a = 2 * math.pi * k / ANGLES
                    xy = pos[:2] + r * np.array([math.cos(a), math.sin(a)])
                    yaw = math.atan2(pos[1] - xy[1], pos[0] - xy[0])
                    if not inside(xy, poly) or not open_space(xy) or not free(np.r_[xy, yaw]):
                        continue
                    path, route = plan(waypoint[:2], xy), "astar"
                    if path is None:
                        # Short in-room moves may fall outside the conservative A* map: accept a clear straight line.
                        if (np.linalg.norm(xy - waypoint[:2]) > MAX_DIRECT_M
                                or not clear(waypoint, [np.r_[xy, yaw]], free)):
                            continue
                        path, route = np.asarray([xy]), "direct"
                    length = float(np.sum(np.linalg.norm(np.diff(np.vstack([waypoint[:2], path, xy]), axis=0), axis=1)))
                    best = dict(pose=[float(xy[0]), float(xy[1]), yaw], radius=r, path_length_m=length, mode=route)
                    break
                if best:
                    break
            if best is None:
                audit["rejections"]["no_pick_pose"] = audit["rejections"].get("no_pick_pose", 0) + 1
                continue
            quat = data.xquat[model.body(obj["body"]).id]
            found.append(dict(object=obj, object_pose=[*map(float, pos), *map(float, quat)], **best))
            if len(found) == 3:
                break
        if not found:
            return finish("no_pick_target")
        choice = found[0]
        return finish("ready", source_case=row["path"], approach_pose=approach.tolist(), traverse_pre=pre.tolist(),
                      waypoint=waypoint.tolist(), pick_route_mode=choice["mode"],
                      object=choice["object"]["body"], object_words=choice["object"]["words"],
                      object_pose=choice["object_pose"], pick_pose=choice["pose"], pick_distance_m=choice["radius"],
                      pick_path_length_m=choice["path_length_m"], instruction=f"Pick up the {choice['object']['words']}",
                      alternatives=[dict(object=f["object"]["body"], words=f["object"]["words"], pick_pose=f["pose"]) for f in found[1:]],
                      door_open_fraction_for_checks=list(OPEN_FOR_CHECKS), target_mode=mode,
                      asset_id=choice["object"].get("asset_id"))
    finally:
        sampler.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan"); s.add_argument("--out", required=True)
    o = sub.add_parser("one"); o.add_argument("--scan", required=True); o.add_argument("--case", required=True)
    o.add_argument("--out", required=True); o.add_argument("--seed", type=int, default=20261129)
    o.add_argument("--mode", choices=("v6", "sampler"), default="v6")
    a = p.parse_args()
    if a.cmd == "scan":
        scan(a.out)
    else:
        one(a.scan, a.case, a.out, a.seed, a.mode)


if __name__ == "__main__":
    main()
