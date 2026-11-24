"""Read released MolmoBot initial configurations into native EpisodeSpecs.

This offline converter reads obs_scene/frozen_config only. It never reads expert
actions, intermediate TCP poses or grasp labels. No PAP/LRL module is imported.
"""

import base64
import copy
import importlib.util
import io
import json
from pathlib import Path
import pickle
import sys
import xml.etree.ElementTree as ET

from .missions import digest


class ConfigRecord:
    def __new__(cls, *args, **kwargs):
        return object.__new__(cls)

    def __setstate__(self, state):
        self.__dict__.update(state.get("__dict__", state))
        self.__dict__.update(state.get("__pydantic_extra__") or {})


class ConfigReader(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith(("mujoco_thor.configs.", "molmo_spaces.configs.")):
            return ConfigRecord
        if module == "pathlib" and name in ("Path", "PosixPath", "PurePosixPath"):
            import pathlib
            return getattr(pathlib, name)
        import numpy as np
        if module in ("numpy.core.multiarray", "numpy._core.multiarray") and name in ("_reconstruct", "scalar"):
            return getattr(np._core.multiarray, name)
        if module == "numpy" and name in ("ndarray", "dtype"):
            return getattr(np, name)
        raise ValueError(f"Unsupported released config global: {module}.{name}")


def plain(value):
    import numpy as np
    if isinstance(value, ConfigRecord):
        return plain(vars(value))
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def native_schema():
    # Load just the pinned native schema, without initializing a renderer/policy.
    name = "_navigation_opening_native_schema"
    if name not in sys.modules:
        package = importlib.util.find_spec("molmo_spaces")
        path = Path(next(iter(package.submodule_search_locations))) / "evaluation/benchmark_schema.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name].EpisodeSpec


def export(row, assets, *, seed=42):
    import h5py
    path = Path(row["dataset_root"]) / row["h5"]
    if digest(path) != row["h5_sha256"]:
        raise ValueError("Released source H5 hash differs from inventory")
    with h5py.File(path, "r") as source:
        raw = source[row["trajectory"]]["obs_scene"][()]
        scene = json.loads((raw if isinstance(raw, bytes) else raw.tobytes()).decode().rstrip("\0"))
    config = plain(ConfigReader(io.BytesIO(base64.b64decode(scene["frozen_config"]))).load())
    if config["task_cls_str"].split(".")[-1] != "DoorOpeningTask" or config["robot_config"]["name"] != "rby1m":
        raise ValueError("Expected a released RB-Y1 door-opening initial configuration")
    task = copy.deepcopy(config["task_config"])
    task.update(task_cls="molmo_spaces.tasks.opening_tasks.DoorOpeningTask", task_type="door_opening")
    matches = []
    for family in ("procthor-objaverse", "procthor-10k", "holodeck-objaverse"):
        split = row["source_split"]
        xml = Path(assets)/"scenes"/f"{family}-{split}"/f"{split}_{row['house']}_ceiling.xml"
        if not xml.is_file():
            continue
        bodies = {node.get("name") for node in ET.parse(xml).getroot().iter("body")}
        missing = set(task.get("object_poses", {})) - bodies - set(task.get("added_objects", {}))
        if task["door_body_name"] in bodies and not missing:
            matches.append(dict(family=family, path=str(xml.resolve()), sha256=digest(xml)))
    if len(matches) != 1:
        raise ValueError(f"Expected one cached scene matching source body identities; found {len(matches)}")
    camera_fields = ("name", "reference_body_names", "camera_offset", "lookat_offset",
                     "camera_quaternion", "fov", "record_depth")
    cameras = [dict(type="robot_mounted", **{k: copy.deepcopy(c[k]) for k in camera_fields if k in c})
               for c in config["camera_config"]["cameras"]]
    modifications = {k: copy.deepcopy(task.get(k, [] if k == "removed_objects" else {}))
                     for k in ("added_objects", "object_poses", "removed_objects")}
    value = dict(house_index=row["house"], scene_dataset=matches[0]["family"], data_split=row["source_split"],
                 seed=seed, robot=dict(robot_name="rby1m", init_qpos=config["robot_config"]["init_qpos"]),
                 img_resolution=[1024, 576], cameras=cameras, scene_modifications=modifications, task=task,
                 language=dict(task_description=scene.get("task_description", row["task_description"]),
                               referral_expressions=scene.get("referral_expressions", {})))
    return native_schema().model_validate(value).model_dump(exclude_none=True), matches[0]
