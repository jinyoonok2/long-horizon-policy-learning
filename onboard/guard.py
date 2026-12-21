"""Information-policy guard for model code (PROJECT_PLAN, Next steps 7).

Two checks:

1. At run time, models and skills get only `onboard.sensors.Observation` (whitelist; privileged keys raise).
2. Statically (this module), model code must not reach simulator state another way: no privileged observation
   key as a string, no simulator attributes (`robot_view`, `mj_data`, `judge_success`, ...), no imports of the
   simulator, its tasks or the data-generating expert.

Boundary files read the simulator on purpose and are exempt: `onboard/sensors.py`, `localization.py`,
`setup_map.py` (stands in for the robot's mapping run), `rollout.py` (environment side: stepping, scoring),
`diagnostics.py` (comparisons with recorded truth), `approach_geometry.py`, `pointing/export.py` and
`supervisor/export.py`, `supervisor/molmobot.py` (training labels), and `guard.py`.

    python -m onboard.guard          # exit 1 and list violations if any
"""
import ast
from pathlib import Path
import sys

from onboard.sensors import PRIVILEGED

ROOT = Path(__file__).resolve().parents[1]
MODEL_PACKAGES = ("onboard", "pointing", "supervisor")
EXEMPT = {"onboard/sensors.py", "onboard/localization.py", "onboard/setup_map.py", "onboard/rollout.py",
          "onboard/guard.py", "onboard/diagnostics.py", "onboard/approach_geometry.py", "pointing/export.py",
          "supervisor/export.py", "supervisor/molmobot.py"}
ATTRIBUTES = {"robot_view", "mj_data", "mj_datas", "mj_model", "current_robot", "current_model", "current_data",
              "judge_success", "get_obs_scene", "object_lifted", "door_open_now", "_env", "env", "task_info",
              "env_states", "body_rootid", "geom_bodyid", "xpos", "xquat"}
IMPORTS = ("mujoco", "molmo_spaces.tasks", "molmo_spaces.env", "molmo_spaces.utils", "chain_data",
           "navigation_opening", "long_horizon.chain", "long_horizon.environment")
# (file, key): a model file may write this privileged key name because it fills MolmoBot's native input format
# with the robot's own estimate. Reviewed by hand; keep the list short.
ALLOWED = {("onboard/skills.py", "object_image_points"): "MolmoBot input format, filled by our pointer"}
PURE_IMPORTS = ("molmo_spaces.utils.distance_transform_utils",  # grid A*: an algorithm, no simulator state
                "navigation_opening.navdp_training.model.load",  # the NavDP network, no simulator state
                "chain_data.pilot.git_state")  # commit of the code, written into a job's plan.json


def model_files(root: Path = ROOT) -> list[Path]:
    files = []
    for package in MODEL_PACKAGES:
        for path in sorted((root / package).rglob("*.py")):
            if path.relative_to(root).as_posix() not in EXEMPT:
                files.append(path)
    return files


def violations(path: Path, root: Path = ROOT) -> list[str]:
    tree = ast.parse(path.read_text(), filename=str(path))
    name, found = path.relative_to(root).as_posix(), []
    for node in ast.walk(tree):
        where = f"{name}:{getattr(node, 'lineno', 0)}"
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if (name, node.value) in ALLOWED:
                continue
            if node.value in PRIVILEGED or node.value.startswith("sensor_param"):
                found.append(f"{where} privileged key {node.value!r}")
        elif isinstance(node, ast.Attribute) and node.attr in ATTRIBUTES:
            found.append(f"{where} simulator attribute .{node.attr}")
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            if isinstance(node, ast.Import):
                modules = [a.name for a in node.names]
            else:  # `from a.b import c` imports a.b.c (module) or a name of a.b
                modules = [f"{node.module or ''}.{a.name}" for a in node.names]
            for module in modules:
                if module in PURE_IMPORTS:
                    continue
                if any(module == m or module.startswith(m + ".") for m in IMPORTS):
                    found.append(f"{where} imports {module}")
    return found


def check(root: Path = ROOT) -> list[str]:
    return [v for path in model_files(root) for v in violations(path, root)]


def self_test(tmp: Path) -> None:
    """The guard must catch each kind of leak."""
    (tmp / "onboard").mkdir(parents=True)
    (tmp / "pointing").mkdir()
    (tmp / "onboard/leaky.py").write_text(
        "import mujoco\nfrom chain_data.policy import ChainPolicy\n"
        "def f(obs, task):\n    a = obs['door_state']\n    b = task.env.current_robot.robot_view\n"
        "    return obs.get('sensor_param_head_camera'), task.judge_success()\n")
    (tmp / "onboard/rollout.py").write_text("x = 'robot_base_pose'\n")
    (tmp / "pointing/clean.py").write_text("def f(obs):\n    return obs['head_camera']\n")
    found = check(tmp)
    kinds = ("imports mujoco", "imports chain_data", "'door_state'", ".env", ".current_robot", ".robot_view",
             "'sensor_param_head_camera'", ".judge_success")
    missing = [k for k in kinds if not any(k in v for v in found)]
    if missing or any("rollout.py" in v or "clean.py" in v for v in found):
        raise AssertionError(f"guard self-test failed: missing {missing}, found {found}")


def main() -> int:
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        self_test(Path(tmp))
    files = model_files()
    found = check()
    for line in found:
        print(line)
    print(f"guard: {len(files)} model files checked, {len(found)} violations "
          f"(exempt boundary files: {', '.join(sorted(EXEMPT))})")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
