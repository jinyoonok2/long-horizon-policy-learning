"""Prepare live-run starts in MolmoBot houses PAP has never used. CPU only, no robot actions."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from .openings import unused_rows


def stage(root, assets):
    """Install scene and object packages; unusable houses are recorded, not replaced."""
    from molmospaces_resources import split_query_tokens
    from molmo_spaces.molmo_spaces_constants import get_resource_manager
    from molmo_spaces.utils.lazy_loading_utils import find_object_paths
    from navigation_opening.source_episodes import export
    manager = get_resource_manager()
    versions = json.loads((assets / "package_versions.json").read_text())
    if manager.versions != versions:
        raise ValueError("Asset versions differ from the frozen catalog")
    cache, installed = Path(os.environ["MLSPACES_CACHE_DIR"]), Path(os.environ["MLSPACES_ASSETS_DIR"])
    rows, packages = unused_rows(root), {}
    for family in ("procthor-objaverse", "procthor-10k", "holodeck-objaverse"):
        source = family + "-train"
        index = json.loads((cache / "scenes" / source / versions["scenes"][source] / "mjthor_resource_file_to_size_mb.json").read_text())
        names = sorted({n for r in rows if (n := f"{source}_train_{r['house']}.tar.zst") in index})
        if names:
            packages[source] = names
    print({k: len(v) for k, v in packages.items()}, flush=True)
    manager.install_packages("scenes", packages)
    ready, problems, paths = [], [], {}
    for r in rows:
        try:
            _, scene = export(r, assets, seed=42)
            xml = installed / "scenes" / (scene["family"] + "-train") / f"train_{r['house']}_ceiling.xml"
            for source, relative in find_object_paths(xml, exclude_thor=True):
                paths.setdefault(source, set()).add(str(relative))
            ready.append(r)
        except Exception as error:
            problems.append(dict(house=r["house"], error=f"{type(error).__name__}: {error}"))
    manager.install_packages("objects", {s: manager.find_archives("objects", s, sorted(v)) for s, v in paths.items()})
    grasps = set()
    for token in sorted({t for v in paths.values() for n in v for t in split_query_tokens(Path(n).name)}):
        grasps.update(manager.index_lookup("grasps", "droid_objaverse", token))
    manager.install_packages("grasps", {"droid_objaverse": sorted(grasps)})
    (root / "starts").mkdir(exist_ok=True)
    (root / "starts/plan.json").write_text(json.dumps(dict(rows=ready, problems=problems), indent=1) + "\n")
    print(json.dumps(dict(ready=len(ready), problems=len(problems), examples=problems[:5])))


def prepare(root, assets, number):
    """One house: export the source door episode and choose a geometric start."""
    import math
    import numpy as np
    from navigation_opening.heading_paths import HEADING_MODE
    from navigation_opening.missions import digest, load, prepare as mission, save, source_approach_pose
    from navigation_opening.native import AStarExecutor, load_native_task
    from navigation_opening.source_episodes import export
    from navigation_opening.start_sampling import (SamplingLimits, block_boxes, choose, collision_probe,
                                                   live_door_boxes, route_record)
    row = json.loads((root / "starts/plan.json").read_text())["rows"][number]
    folder = root / "starts" / f"new_{row['house']:06d}"
    folder.mkdir()
    episode, scene = export(row, assets, seed=42)
    if episode["data_split"] != "train":
        raise ValueError("Only Train sources are allowed")
    save(folder / "source_episode.json", episode)
    save(folder / "scene_identity.json", scene)
    source = folder / "source_episode.json"
    approach = np.asarray(source_approach_pose(episode), dtype=float)
    sampler, task, _ = load_native_task(dict(seed=42, target=episode["task"]["door_body_name"],
                                             navigation_start=approach.tolist()), source, folder / "native", 1200)
    try:
        if task.get_door_open_percentage() > .02:
            raise ValueError("Source door is not closed")
        planner = AStarExecutor(task, episode["task"]["door_body_name"], approach).planner
        block_boxes(planner, live_door_boxes(task))
        free = collision_probe(task)
        if not free(approach):
            raise ValueError("Approach pose collides")
        limits = SamplingLimits()
        choice, audit = choose(planner, approach, free, seed=42, limits=limits, heading_mode=HEADING_MODE)
    finally:
        sampler.close()
    save(folder / "candidate_audit.json", audit)
    if not choice:
        save(folder / "status.json", dict(state="geometry_exclusion", reason=audit["state"], detail=audit.get("reason")))
        return
    case = mission(source, folder / "mission", choice["navigation_start"], seed=42)
    route = route_record(source, case["target"], choice, case, limits)
    save(folder / "mission/route.json", route)
    case["navigation_plan"] = dict(path="route.json", sha256=digest(folder / "mission/route.json"))
    save(folder / "mission/case.json", case)
    load(folder / "mission/case.json")
    save(folder / "status.json", dict(state="ready", house=row["house"], path_length_m=choice["path_length_m"]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("stage", "chunk", "one", "report"))
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--number", type=int)
    p.add_argument("--chunks", type=int, default=24)
    a = p.parse_args()
    assets = Path(os.environ["PART_POLICY_STORE"]) / "artifacts/sources/simulator"
    if a.command == "stage":
        stage(a.root, assets)
    elif a.command == "one":
        prepare(a.root, assets, a.number)
    elif a.command == "chunk":
        rows = json.loads((a.root / "starts/plan.json").read_text())["rows"]
        for n in range(a.number, len(rows), a.chunks):
            folder = a.root / "starts" / f"new_{rows[n]['house']:06d}"
            if folder.exists():
                continue
            # A native abort must not take the other houses down with it.
            try:
                r = subprocess.run([sys.executable, "-m", "long_horizon.dataset.starts", "one", "--root", str(a.root),
                                    "--number", str(n)], capture_output=True, text=True, timeout=900)
                tail, code = (r.stdout + r.stderr)[-600:], r.returncode
            except subprocess.TimeoutExpired:
                tail, code = "timeout", -1
            if code:
                folder.mkdir(exist_ok=True)
                (folder / "status.json").write_text(json.dumps(dict(state="technical_error", code=code, tail=tail)) + "\n")
            print(rows[n]["house"], code, flush=True)
    else:
        counts, lengths, errors = {}, [], {}
        for path in sorted((a.root / "starts").glob("new_*/status.json")):
            s = json.loads(path.read_text())
            counts[s["state"]] = counts.get(s["state"], 0) + 1
            if s["state"] == "ready":
                lengths.append(s["path_length_m"])
            elif s["state"] == "technical_error":
                key = s["tail"].strip().splitlines()[-1][:110] if s["tail"].strip() else "no output"
                errors[key] = errors.get(key, 0) + 1
        value = dict(counts=counts, median_path_m=sorted(lengths)[len(lengths) // 2] if lengths else None, errors=errors)
        (a.root / "starts/report.json").write_text(json.dumps(value, indent=2) + "\n")
        print(json.dumps(value, indent=2))


if __name__ == "__main__":
    main()
