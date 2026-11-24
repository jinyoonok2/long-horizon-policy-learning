"""Freeze a local navigation-to-opening task dataset without pose-label filtering.

Starts are deterministic geometric candidates, not certified collision-free
placements. Scene/A* preflight receipts remain separate from immutable cases.
"""

from collections import Counter
import json
import math
from pathlib import Path

from .missions import digest, load, prepare, save


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def identity(row):
    return (row["source_split"], row["part"], row["house"], row["h5"], row["trajectory"])


def source_catalog(train, evaluation):
    seen = set()
    for split, rows in (("train", train), ("val", evaluation)):
        for row in rows:
            if row["source_split"] != split or identity(row) in seen:
                raise ValueError("Wrong split or duplicate trajectory in source inventory")
            seen.add(identity(row))
    if {r["house"] for r in train} & {r["house"] for r in evaluation}:
        raise ValueError("Train and evaluation house IDs overlap")
    return [dict(source_split=r["source_split"], part=r["part"], house=r["house"], h5=r["h5"],
                 trajectory=r["trajectory"], h5_sha256=r["h5_sha256"], dataset_root=r["dataset_root"],
                 task_description=r["task_description"], eligible=r.get("valid_trajectory_mask") is True,
                 exclusion=None if r.get("valid_trajectory_mask") is True else "source_validity_flag_not_true",
                 previous_project_exposure=bool(r.get("previous_project_exposure", False)))
            for r in train + evaluation]


def select(rows, count):
    if count < 2 or count % 2:
        raise ValueError("Initial split counts must be positive even numbers, at least two")
    selected, houses = [], set()
    for task in ("Push the door open", "Pull the door open"):
        candidates = [r for r in rows if r["eligible"] and r["task_description"] == task]
        chosen = 0
        for row in candidates:  # preserve frozen inventory order; no success/pose-based ranking
            if row["house"] in houses:
                continue
            selected.append(row)
            houses.add(row["house"])
            chosen += 1
            if chosen == count // 2:
                break
        if chosen != count // 2:
            raise ValueError("Not enough distinct eligible houses for requested push/pull balance")
    return selected


def navigation_start(episode, distance):
    if not math.isfinite(distance) or distance < .4:
        raise ValueError("Navigation offset must be finite and at least 0.4 m")
    x, y, _, qw, qx, qy, qz = episode["task"]["robot_base_pose"]
    yaw = math.atan2(2*(qw*qz+qx*qy), 1-2*(qy*qy+qz*qz))
    return [x-distance*math.cos(yaw), y-distance*math.sin(yaw), yaw]


def build(inventory, assets, output, *, train_count=20, eval_count=20, distance=1., seed=42):
    from .source_episodes import export
    inventory, output = Path(inventory).resolve(), Path(output).resolve()
    train = read_rows(inventory/"train_trajectories.jsonl")
    evaluation = read_rows(inventory/"test_trajectories.jsonl")
    catalog = source_catalog(train, evaluation)
    selected = [("development", r) for r in select([r for r in catalog if r["source_split"] == "train"], train_count)]
    selected += [("evaluation", r) for r in select([r for r in catalog if r["source_split"] == "val"], eval_count)]
    if not math.isfinite(distance) or distance < .4:
        raise ValueError("Navigation offset must be finite and at least 0.4 m")
    output.mkdir(parents=True, exist_ok=False)
    (output/"source_catalog.jsonl").write_text("".join(json.dumps(r)+"\n" for r in catalog))
    selection = [dict(case_id=f"{purpose}_{i:03d}", purpose=purpose, source=row)
                 for i, (purpose, row) in enumerate(selected)]
    save(output/"selection.json", dict(schema_version=1, cases=selection,
         rule="source-valid; inventory order; equal push/pull; one trajectory per house within split",
         replacement_on_failure=False, pose_label_filter_applied=False))
    receipt = dict(schema_version=1, name="navigation_opening_local_v1", state="building",
        source_repository="allenai/molmobot-data", source_inventory=str(inventory),
        inventory_sha256={f: digest(inventory/f) for f in ("train_trajectories.jsonl", "test_trajectories.jsonl")},
        source_catalog_sha256=digest(output/"source_catalog.jsonl"), selection_sha256=digest(output/"selection.json"),
        source_code_sha256={p.name: digest(p) for p in Path(__file__).parent.glob("*.py")},
        seed=seed, navigation_offset_m=distance, pose_label_filter_applied=False,
        source_validity_filter_applied=True, expert_actions_replayed=False,
        training_demonstrations_generated=False, policy_rollouts_executed=False,
        approach_pose_source="source_initial_base_pose_privileged_not_expert_grasp",
        start_rule="requested distance behind approach along negative source heading; geometric candidate only",
        evaluation_provenance="official Val; previously used PAP evaluation population, not a fresh test set",
        monitor_profile="framework_state", observation_only=False,
        source_counts=dict(train=len(train), evaluation=len(evaluation)),
        eligible_counts=dict(train=sum(r["eligible"] for r in catalog if r["source_split"] == "train"),
                             evaluation=sum(r["eligible"] for r in catalog if r["source_split"] == "val")))
    save(output/"receipt.json", receipt)
    cases = []
    for item in selection:
        folder = output/"cases"/item["case_id"]
        folder.mkdir(parents=True)
        record = dict(item, state="source_export_pending", policy_evaluation_ready=False)
        try:
            episode, scene = export(item["source"], assets, seed=seed)
            save(folder/"source_episode.json", episode)
            save(folder/"scene_identity.json", scene)
            case = prepare(folder/"source_episode.json", folder/"mission", navigation_start(episode, distance),
                           seed=seed, purpose=item["purpose"])
            load(folder/"mission/case.json")
            record.update(state="prepared_unvalidated", case_path=str((folder/"mission/case.json").relative_to(output)),
                          case_sha256=digest(folder/"mission/case.json"), scene_identity=scene,
                          source_episode_sha256=digest(folder/"source_episode.json"),
                          navigation_start=case["navigation_start"], approach_pose=case["approach_pose"],
                          checks=dict(source_hash=True, native_schema=True, scene_body_identity=True,
                                      case_integrity=True, simulator=False, collision=False, astar=False))
        except Exception as error:
            record.update(state="source_export_error", error=f"{type(error).__name__}: {error}")
        cases.append(record)
        save(output/"manifest.json", dict(schema_version=1, cases=cases, requested_cases=len(selection),
             processing_complete=len(cases) == len(selection), policy_evaluation_ready=False))
        print(json.dumps(dict(case_id=item["case_id"], state=record["state"], error=record.get("error"))), flush=True)
    receipt.update(state="metadata_prepared" if all(c["state"] == "prepared_unvalidated" for c in cases)
                   else "metadata_prepared_with_errors", selected_counts=dict(development=train_count, evaluation=eval_count),
                   prepared_counts=dict(Counter(c["purpose"] for c in cases if c["state"] == "prepared_unvalidated")),
                   error_count=sum(c["state"] == "source_export_error" for c in cases),
                   simulator_validated_cases=0, policy_evaluation_ready=False,
                   manifest_sha256=digest(output/"manifest.json"))
    save(output/"receipt.json", receipt)
    return receipt


def stage_scenes(dataset, assets, cache):
    """Stage small official scene packages for frozen unresolved cases only.

    This does not install mesh dependencies, sample replacement cases, or run a
    policy. Native preflight may still discover missing object packages.
    """
    from molmospaces_resources import ResourceManager, R2RemoteStorage
    dataset, assets, cache = Path(dataset), Path(assets), Path(cache)
    receipt = json.loads((dataset/"receipt.json").read_text())
    if digest(dataset/"selection.json") != receipt["selection_sha256"]:
        raise ValueError("Frozen dataset selection changed")
    if digest(dataset/"manifest.json") != receipt["manifest_sha256"]:
        raise ValueError("Frozen dataset manifest changed")
    versions = json.loads((assets/"mjthor_data_type_to_source_to_versions.json").read_text())
    packages = {}
    for case in json.loads((dataset/"manifest.json").read_text())["cases"]:
        if case["state"] != "source_export_error":
            continue
        row = case["source"]
        for family in ("procthor-objaverse", "procthor-10k", "holodeck-objaverse"):
            source = family+"-"+row["source_split"]
            index = cache/"scenes"/source/versions["scenes"][source]/"mjthor_resource_file_to_size_mb.json"
            if not index.is_file():
                continue
            archive = f"{source}_{row['source_split']}_{row['house']}.tar.zst"
            if archive in json.loads(index.read_text()):
                packages.setdefault(source, set()).add(archive)
    manager = ResourceManager(remote_storage=R2RemoteStorage("mujoco-thor-resources"),
        data_type_to_source_to_version=versions, cache_dir=cache, symlink_dir=assets)
    frozen = {source: sorted(values) for source, values in packages.items()}
    record = dict(selection_sha256=receipt["selection_sha256"], packages=frozen,
                  versions=versions["scenes"], state="staging", mesh_dependencies_installed=False)
    path = dataset/"scene_staging.json"
    if path.exists():
        raise FileExistsError("A scene staging receipt already exists")
    save(path, record)
    try:
        manager.install_packages("scenes", frozen)
    except Exception as error:
        record.update(state="error", error=f"{type(error).__name__}: {error}")
        save(path, record)
        raise
    record["state"] = "scene_packages_staged"
    save(path, record)
    return record
