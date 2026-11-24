"""Freeze house-disjoint planner data, prepare geometry, and collect all outcomes."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import shutil
import subprocess

from .missions import digest, load, save


def balanced_houses(rows, count, *, seed, excluded=()):
    """One source per house, balanced by instruction; never rank by success."""
    if count < 2 or count % 2:
        raise ValueError("House count must be positive and even")
    rows = list(rows)
    random.Random(seed).shuffle(rows)
    selected, seen = [], set(excluded)
    for verb in ("Push", "Pull"):
        candidates = [r for r in rows if r["instruction"].startswith(verb)]
        chosen = 0
        for row in candidates:
            if row["house_index"] in seen:
                continue
            seen.add(row["house_index"])
            selected.append(row)
            chosen += 1
            if chosen == count // 2:
                break
        if chosen != count // 2:
            raise ValueError(f"Insufficient distinct {verb} houses")
    return selected


def freeze(artifacts, output, *, train_houses=100, development_houses=20,
           evaluation_houses=100, seed=1729):
    artifacts, output = Path(artifacts).resolve(), Path(output).resolve()
    inventory = artifacts/"sources/demonstrations/molmobot/inventory/train_trajectories.jsonl"
    benchmark = artifacts/"sources/benchmarks/molmospaces_v2/door_opening/benchmark.json"
    train = []
    for row in map(json.loads, inventory.read_text().splitlines()):
        if row["source_split"] != "train" or row.get("valid_trajectory_mask") is not True:
            continue
        train.append(dict(house_index=row["house"], instruction=row["task_description"],
                          kind="released_train", row=dict(row, dataset_root=str(inventory.resolve().parent))))
    chosen_train = balanced_houses(train, train_houses, seed=seed)
    # The two executed integration houses are development-exposed. Keep them
    # out of the separate development partition unless already selected Train.
    excluded = {r["house_index"] for r in chosen_train} | {93349, 2188}
    chosen_dev = balanced_houses(train, development_houses, seed=seed+1, excluded=excluded)
    excluded |= {r["house_index"] for r in chosen_dev}
    evaluation = []
    for index, episode in enumerate(json.loads(benchmark.read_text())):
        if episode["data_split"] != "val":
            raise ValueError("Official evaluation catalog must contain Val only")
        # Freeze a cached-scene subset rather than implicitly downloading an
        # unbounded simulator package collection for evaluation.
        scene = artifacts/"sources/simulator/scenes"/(episode["scene_dataset"]+"-val")/f"val_{episode['house_index']}_ceiling.xml"
        if scene.is_file():
            evaluation.append(dict(house_index=episode["house_index"], instruction=episode["language"]["task_description"],
                kind="official_benchmark", benchmark_index=index, episode=episode))
    chosen_eval = balanced_houses(evaluation, evaluation_houses, seed=seed+2, excluded=excluded)
    versions_path = artifacts/"sources/simulator/package_versions.json"
    versions = json.loads(versions_path.read_text())
    cache = artifacts.parents[0]/"cache/molmo-spaces-resources"
    indexes = {}
    for family in ("procthor-objaverse", "procthor-10k", "holodeck-objaverse"):
        source = family+"-train"
        path = cache/"scenes"/source/versions["scenes"][source]/"mjthor_resource_file_to_size_mb.json"
        indexes[source] = json.loads(path.read_text())
    groups = []
    for partition, rows, starts in (("train", chosen_train, 2), ("development", chosen_dev, 2), ("evaluation", chosen_eval, 1)):
        for number, row in enumerate(rows):
            group_id = f"{partition}_{number:03d}"
            packages = {}
            if row["kind"] == "released_train":
                for source, index in indexes.items():
                    name = f"{source}_train_{row['house_index']}.tar.zst"
                    if name in index:
                        packages[source] = [name]
            groups.append(dict(group_id=group_id, data_partition=partition,
                purpose="evaluation" if partition == "evaluation" else "development",
                **row, scene_packages=packages,
                starts=[dict(case_id=f"{group_id}_s{i}", seed=seed+10+i) for i in range(starts)]))
    output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[1]
    shutil.copytree(root/"navigation_opening", output/"source/navigation_opening",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for name in ("MolmoBot", "molmospaces"):
        (output/"source"/name).symlink_to((root/name).resolve(), target_is_directory=True)
    plan = dict(schema_version=1, artifacts=str(artifacts), seed=seed, groups=groups,
        requested_cases=dict(Counter(g["data_partition"] for g in groups for _ in g["starts"])),
        source_inventory_sha256=digest(inventory), benchmark_sha256=digest(benchmark),
        versions_sha256=digest(versions_path),
        source_sha256={str(p.relative_to(output/"source")):digest(p) for p in (output/"source/navigation_opening").rglob("*") if p.is_file()},
        selection="seeded source-valid Train; one source per house; equal push/pull; house-disjoint partitions; cached official Val benchmark scenes",
        success_filter_applied=False, replacement_after_opening_failure=False,
        training_target="high_level_skill_selection", monitor_profile="framework_state",
        evaluation_protocol="Farther-start extension of official benchmark, not original benchmark scores; historical PAP benchmark exposure may exist",
        limits=dict(minimum_path_m=3., maximum_path_m=8., minimum_straight_line_m=2.))
    save(output/"plan.json", plan)
    save(output/"receipt.json", dict(plan_sha256=digest(output/"plan.json")))
    (output/"logs").mkdir()
    return plan


def read_plan(folder):
    folder = Path(folder).resolve()
    if digest(folder/"plan.json") != json.loads((folder/"receipt.json").read_text())["plan_sha256"]:
        raise ValueError("Campaign selection changed")
    plan = json.loads((folder/"plan.json").read_text())
    for path, sha in plan["source_sha256"].items():
        if digest(folder/"source"/path) != sha:
            raise ValueError("Frozen preparation source changed")
    return folder, plan


def prepare_group(folder, index):
    folder, plan = read_plan(folder)
    artifacts = Path(plan["artifacts"])
    group = plan["groups"][index]
    output = folder/"groups"/group["group_id"]
    output.mkdir(parents=True, exist_ok=False)
    results = []
    try:
        versions_path = artifacts/"sources/simulator/package_versions.json"
        if digest(versions_path) != plan["versions_sha256"]:
            raise ValueError("Native asset versions changed")
        if group["kind"] == "released_train":
            from .source_episodes import export
            # First try existing scenes. Stage official small scene packages
            # only when the selected source cannot yet be resolved.
            try:
                episode, scene = export(group["row"], artifacts/"sources/simulator")
            except ValueError as error:
                if "cached scene" not in str(error):
                    raise
                from molmospaces_resources import ResourceManager, R2RemoteStorage
                manager = ResourceManager(remote_storage=R2RemoteStorage("mujoco-thor-resources"),
                    data_type_to_source_to_version=json.loads(versions_path.read_text()),
                    cache_dir=artifacts.parent/"cache/molmo-spaces-resources",
                    symlink_dir=artifacts.parent/"cache/molmospaces/assets")
                manager.install_packages("scenes", group["scene_packages"])
                episode, scene = export(group["row"], artifacts/"sources/simulator")
            save(output/"scene_identity.json", scene)
        else:
            episode = group["episode"]
        source = output/"source_episode.json"
        save(source, episode)
        from .start_sampling import sample
        seen = set()
        for start in group["starts"]:
            destination = output/start["case_id"]
            row = dict(start, data_partition=group["data_partition"], purpose=group["purpose"],
                house_index=group["house_index"], instruction=group["instruction"],
                source_identity=dict(kind=group["kind"], source_sha256=digest(source),
                                     benchmark_index=group.get("benchmark_index")))
            try:
                receipt = sample(source, destination, seed=start["seed"], purpose=group["purpose"])
                row["state"] = receipt["state"]
                if receipt["state"] == "geometry_checked":
                    path = destination/"mission/case.json"
                    case, _ = load(path)
                    key = tuple(round(v, 4) for v in case["navigation_start"][:2])
                    if key in seen:
                        row["state"] = "duplicate_geometry_start"
                    else:
                        seen.add(key)
                        row.update(case_path=str(path), case_sha256=digest(path))
            except Exception as error:
                row.update(state="preparation_error", error=f"{type(error).__name__}: {error}")
            results.append(row)
            save(output/"outcomes.json", dict(group_id=group["group_id"], cases=results))
    except Exception as error:
        results = [dict(s, data_partition=group["data_partition"], purpose=group["purpose"],
                       house_index=group["house_index"], state="source_preparation_error",
                       error=f"{type(error).__name__}: {error}") for s in group["starts"]]
    value = dict(group_id=group["group_id"], cases=results)
    save(output/"outcomes.json", value)
    return value


def finalize(folder, *, submit=False):
    folder, plan = read_plan(folder)
    all_rows = []
    for group in plan["groups"]:
        outcomes = folder/"groups"/group["group_id"]/"outcomes.json"
        if outcomes.exists():
            rows = json.loads(outcomes.read_text())["cases"]
        else:
            rows = []
        by_id = {r["case_id"]:r for r in rows}
        for start in group["starts"]:
            all_rows.append(by_id.get(start["case_id"], dict(start,
                data_partition=group["data_partition"], house_index=group["house_index"], state="preparation_incomplete")))
    valid = [r for r in all_rows if r["state"] == "geometry_checked"]
    summary = dict(requested=plan["requested_cases"], states=dict(Counter(r["state"] for r in all_rows)),
        eligible=dict(Counter(r["data_partition"] for r in valid)), cases=all_rows,
        success_filter_applied=False)
    save(folder/"preparation_summary.json", summary)
    if not valid:
        raise ValueError("No geometry-eligible starts; no GPU jobs submitted")
    if set(summary["eligible"]) != {"train", "development", "evaluation"}:
        raise ValueError("A data partition has no eligible starts; inspect preparation before GPU collection")
    for row in valid:
        load(row["case_path"])
    # Roles and house boundaries are verified again before any GPU collection.
    houses = {p:{r["house_index"] for r in valid if r["data_partition"] == p}
              for p in ("train", "development", "evaluation")}
    if any(houses[a] & houses[b] for a,b in (("train","development"),("train","evaluation"),("development","evaluation"))):
        raise ValueError("House leakage between data partitions")
    save(folder/"manifest.json", dict(schema_version=1, cases=valid, requested_cases=plan["requested_cases"],
        plan_sha256=digest(folder/"plan.json"), success_filter_applied=False))
    receipt = json.loads((folder/"receipt.json").read_text())
    receipt["manifest_sha256"] = digest(folder/"manifest.json")
    save(folder/"receipt.json", receipt)
    if submit:
        from .collect import prepare
        run = Path(plan["artifacts"])/"recordings/navigation_opening"/folder.name
        prepare(folder, Path(plan["artifacts"])/"models/pretrained/molmobot_rby1_multitask", run)
        def sbatch(args):
            return subprocess.check_output(["sbatch", "--parsable", *args], text=True).strip().split(";")[0]
        job = sbatch([f"--array=0-{len(valid)-1}%2", "--job-name=planner-data",
            "--export=ALL,NAV_OPEN_COLLECTION="+str(run), "--output="+str(run/"logs/%A_%a.out"),
            "--error="+str(run/"logs/%A_%a.err"), str(run/"source/navigation_opening/slurm/collect.sh")])
        report_job = sbatch(["--account=xna8aw_base", "--partition=cpu", "--cpus-per-task=1", "--mem=8G",
            "--time=00:20:00", "--job-name=planner-index", "--dependency=afterany:"+job,
            "--export=ALL,NAV_OPEN_COLLECTION="+str(run), "--output="+str(run/"logs/index_%j.out"),
            "--error="+str(run/"logs/index_%j.err"), str(run/"source/navigation_opening/slurm/planner_index.sh")])
        save(run/"jobs.json", dict(collection_array=job, index_job=report_job, selected_cases=len(valid), concurrency=2))
        save(folder/"collection_submission.json", dict(run=str(run), collection_array=job, index_job=report_job))
    return {k:v for k,v in summary.items() if k != "cases"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("freeze")
    command.add_argument("--artifacts", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True)
    for name in ("prepare-group", "finalize"):
        command = commands.add_parser(name)
        command.add_argument("--campaign", type=Path, required=True)
        if name == "prepare-group":
            command.add_argument("--index", type=int, required=True)
        else:
            command.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    if args.command == "freeze":
        value = freeze(args.artifacts, args.output)
        value = dict(groups=len(value["groups"]), requested_cases=value["requested_cases"])
    elif args.command == "prepare-group":
        value = prepare_group(args.campaign, args.index)
    else:
        value = finalize(args.campaign, submit=args.submit)
    print(json.dumps(value, indent=2))


if __name__ == "__main__":
    main()
