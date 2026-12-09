"""Experiment config for navigate -> open door -> navigate -> pick chains (decision 6).

Starts from LRL's balanced nav-to-door config (handoff 1.25 m, alignment target 1.1 m,
no target grounding), adds the pick target, MolmoSpaces' RBY1 cuRobo pick expert, and a
head depth camera (decision 7). Robot, door expert, pick expert and MolmoBot's cameras are
unchanged.
"""
import os
from pathlib import Path
import re
import tempfile

from pydantic import Field
import yaml

from molmo_spaces.configs.camera_configs import MjcfCameraConfig, RBY1GoProD455CameraSystem
from molmo_spaces.configs.policy_configs import CuroboPickAndPlacePlannerPolicyConfig
from molmo_spaces.data_generation.config.object_manipulation_datagen_configs import RBY1PickDataGenConfig
from molmo_spaces.data_generation.config_registry import register_config

from lrl_molmospaces_extensions.configs.door_opening import RBY1NavDoorOpeningBalancedSweepBaseConfig
from lrl_molmospaces_extensions.configs.policy_configs import NavThenDoorOpeningPolicyConfig

from chain_data.policy import ChainNavPolicy, ChainPolicy
from chain_data.sampler import NavDoorPickTaskSampler, NavDoorPickTaskSamplerConfig
from chain_data.task import NavDoorPickTask, NavDoorPickTaskConfig
from chain_data import head_depth

# Head depth is written as lossless 16-bit millimetres (.mkv); see chain_data/head_depth.py.
head_depth.install()


def fixed_base_urdf() -> str:
    """cuRobo URDF of the RB-Y1 whose holonomic base joints can barely move (x, y +-5 mm, yaw +-0.01 rad).

    MolmoSpaces' pick expert plans base x/y/yaw together with one arm (planning in the robot frame,
    base at 0). In pilot v5 it planned the base ~5 cm closer to the object, but the base was already
    touching furniture (RB-Y1 base corners reach 0.47 m from its centre; placement uses a 0.35 m
    safety radius; cuRobo only sees the target, its support, objects on it and walls), so the base
    never moved and every replan timed out. With this URDF the arm does the reaching. Same joint
    list, so trajectories keep MolmoSpaces' layout. Written once under the baseline store's cache,
    with a link to the original meshes.
    """
    from molmo_spaces.molmo_spaces_constants import ASSETS_DIR

    source = Path(ASSETS_DIR) / "robots/rby1m/curobo_config/urdf/model_holobase.urdf"
    text = source.read_text()
    for joint, kind, limit in (("base_x", "prismatic", 0.005), ("base_y", "prismatic", 0.005),
                               ("base_theta", "continuous", 0.01)):
        pattern = re.compile(r'(<joint name="%s" type=")%s(">.*?<limit [^>]*?)lower="[^"]*" upper="[^"]*"' % (joint, kind),
                             re.S)
        text, count = pattern.subn(lambda m: m.group(1) + ("revolute" if kind == "continuous" else kind) + m.group(2)
                                   + f'lower="{-limit}" upper="{limit}"', text, count=1)
        if count != 1:
            raise RuntimeError(f"{joint} not found in {source}")
    root = Path(os.environ.get("PART_BASELINE_ROOT", tempfile.gettempdir())) / "cache" / "curobo_fixed_base"
    root.mkdir(parents=True, exist_ok=True)
    meshes = root / "meshes"
    if not meshes.exists():
        try:
            meshes.symlink_to(source.parent / "meshes", target_is_directory=True)
        except FileExistsError:  # another array task made it
            pass
    target = root / "model_holobase_fixed_base.urdf"
    if not target.exists() or target.read_text() != text:
        partial = root / f".{os.getpid()}.urdf"
        partial.write_text(text)
        partial.replace(target)
    return str(target)


# RB-Y1 base + wheels collision box in the base frame (MuJoCo model, measured 12/05): cuRobo's 12 base
# spheres (r 0.08 at z 0.10) cover x +-0.33, y +-0.30, z 0.02-0.18, i.e. 6 cm short in front and
# 22 cm too low.
BASE_BOX_LO = (-0.36, -0.32, 0.0)
BASE_BOX_HI = (0.39, 0.35, 0.40)


def base_spheres_yml(radius: float = 0.10, spacing: float = 0.08, rings: tuple[float, ...] = (0.10, 0.20, 0.30)) -> str:
    """MolmoSpaces' RB-Y1 cuRobo spheres with the base grown to the real base + wheel box.

    Pilot v7: the door and pick experts planned the base into door frames, walls and furniture
    (contacts at 0 to -0.14 m) because the sphere model ends inside the real base. Added: three
    rings (z 0.10/0.20/0.30) of r=0.10 spheres along the box inset by r, so the outer surface meets
    the box (x -0.36..0.39, y -0.32..0.35, z 0..0.40). The lowest torso sphere starts at z 0.51, and
    the base-torso_1 pair is already ignored, so no new self-collision pairs at the locked torso.
    The default set (78 added spheres, 164 in all vs 86 stock) needs ~12 GB in pick planning and ran
    out of memory on 16 GB GPUs in every pick-only trial; ``radius``, ``spacing`` and ``rings`` give
    lighter sets (file name per set).
    """
    from molmo_spaces.molmo_spaces_constants import ASSETS_DIR

    source = Path(ASSETS_DIR) / "robots/rby1m/curobo_config/rby1m_holobase_spheres.yml"
    spheres = yaml.safe_load(source.read_text())["collision_spheres"]
    (x0, y0, _), (x1, y1, _) = BASE_BOX_LO, BASE_BOX_HI
    x0, y0, x1, y1 = x0 + radius, y0 + radius, x1 - radius, y1 - radius
    ring = []
    for (ax, ay), (bx, by) in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))):
        n = max(1, int(round(max(abs(bx - ax), abs(by - ay)) / spacing)))
        ring += [(ax + (bx - ax) * i / n, ay + (by - ay) * i / n) for i in range(n)]  # corners once
    spheres["base"] = list(spheres["base"]) + [
        {"center": [round(x, 4), round(y, 4), z], "radius": radius} for z in rings for x, y in ring]
    text = yaml.safe_dump({"collision_spheres": spheres}, sort_keys=False)
    folder = Path(os.environ.get("PART_BASELINE_ROOT", tempfile.gettempdir())) / "cache" / "curobo_base_spheres"
    folder.mkdir(parents=True, exist_ok=True)
    tag = "" if (radius, spacing, tuple(rings)) == (0.10, 0.08, (0.10, 0.20, 0.30)) else \
        f"_r{radius:g}_s{spacing:g}_z" + "-".join(f"{z:g}" for z in rings)
    target = folder / f"rby1m_holobase_spheres_full_base{tag}.yml"
    if not target.exists() or target.read_text() != text:
        partial = folder / f".{os.getpid()}.yml"
        partial.write_text(text)
        partial.replace(target)
    return str(target)



def grown_base_spheres_yml(radius: float = 0.12, bottom: float = 0.02) -> str:
    """MolmoSpaces' RB-Y1 spheres with the 12 stock base spheres moved out to the real base box.

    Stock base: 12 spheres r=0.08 at z=0.10 on a ring at x +-0.25, y +-0.22, i.e. a sphere model that
    ends 6 cm short of the base front (x 0.39) and 3 cm short at the back and sides, and below z=0.18.
    Pick-only n/o: the pick planner drove the base into countertops, stands and tables (contacts in 4/20
    trials). More spheres run out of memory on 16 GB GPUs (164: always; 102: p). Same count and layout
    here (4 per x side, 2 more per y side), radius ``radius``, tangent to the box faces, bottom at
    ``bottom`` above the floor.
    """
    from molmo_spaces.molmo_spaces_constants import ASSETS_DIR

    source = Path(ASSETS_DIR) / "robots/rby1m/curobo_config/rby1m_holobase_spheres.yml"
    spheres = yaml.safe_load(source.read_text())["collision_spheres"]
    assert len(spheres["base"]) == 12, "stock base sphere layout changed"
    (x0, y0, _), (x1, y1, _) = BASE_BOX_LO, BASE_BOX_HI
    x0, y0, x1, y1 = x0 + radius, y0 + radius, x1 - radius, y1 - radius
    z = bottom + radius
    ys = [y0 + (y1 - y0) * i / 3 for i in range(4)]
    xs = [x0 + (x1 - x0) * i / 3 for i in (1, 2)]
    centers = [(x, y) for x in (x0, x1) for y in ys] + [(x, y) for y in (y0, y1) for x in xs]
    spheres["base"] = [{"center": [round(x, 4), round(y, 4), round(z, 4)], "radius": radius} for x, y in centers]
    text = yaml.safe_dump({"collision_spheres": spheres}, sort_keys=False)
    folder = Path(os.environ.get("PART_BASELINE_ROOT", tempfile.gettempdir())) / "cache" / "curobo_base_spheres"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"rby1m_holobase_spheres_grown_base_r{radius:g}_b{bottom:g}.yml"
    if not target.exists() or target.read_text() != text:
        partial = folder / f".{os.getpid()}.yml"
        partial.write_text(text)
        partial.replace(target)
    return str(target)

# Added head depth camera: a D455-like RGB-D camera on MolmoBot's head mount (58 deg vertical
# field of view, the same model as the wrist cameras), with its own small mounting noise.
HEAD_DEPTH_CAMERA = MjcfCameraConfig(
    name="head_depth_camera",
    mjcf_name="head_camera",
    robot_namespace="robot_0/",
    fov=58.0,
    fov_noise_degrees=(-2.0, 2.0),
    pos_noise_range=((-0.01, -0.01, -0.01), (0.01, 0.01, 0.01)),
    orientation_noise_degrees=(2.0, 2.0, 2.0),
    record_depth=True,
)


class RBY1HeadDepthCameraSystem(RBY1GoProD455CameraSystem):
    cameras: list = list(RBY1GoProD455CameraSystem().cameras) + [HEAD_DEPTH_CAMERA]


class ChainPolicyConfig(NavThenDoorOpeningPolicyConfig):
    pick_policy_config: CuroboPickAndPlacePlannerPolicyConfig | None = None
    retract_max_step_rad: float = 0.08
    retract_tolerance_rad: float = 0.05
    retract_max_steps: int = 80
    nav_object_fallback_max_distance_m: float = 1.0
    approach_step_m: float = 0.08
    approach_step_rad: float = 0.15
    approach_tolerance_m: float = 0.03
    approach_tolerance_rad: float = 0.05
    approach_relaxed_m: float = 0.15
    approach_relaxed_rad: float = 0.2
    approach_max_steps: int = 60
    approach_turn_first_rad: float = 0.2  # larger yaw error: rotate in place before translating
    pre_approach_offsets_m: tuple[float, ...] = (0.35, 0.25, 0.15)  # first free one is the A* goal
    turn_clearance_m: float = 0.50  # static geometry clearance where the base turns (corner circle 0.47 m)
    # Navigation plans turn the base only at points with turn_clearance_m (heading held elsewhere). Chain l:
    # 2/3 door-navigation failures were the in-place turn at the start, next to two walls.
    nav_turn_guard: bool = True
    # With nav_turn_guard: hold the heading only until the first point with clearance, then LRL's plan
    # (m/n/o h1 t1: the full guard held a heading off the tangent into a narrow diagonal passage; stuck).
    nav_turn_guard_start_only: bool = True
    # Command the torso to 0 on every step (the experts' cuRobo models assume it there). Off: the noop torso
    # target is the current position, latched at a handoff (l/m door stage: median 0.03 rad when the door
    # passed, 0.05 in door timeouts; pick stage: 0.05 lifted, 0.07-0.13 failed, up to 0.39).
    torso_hold_zero: bool = True
    door_max_steps: int = 1000  # cap on door-opening steps (expert recovery loops)
    door_cap_accept_open: bool = False  # at the cap, continue if the door passes the open test
    # Pick: upstream's "closed on nothing -> back to PREGRASP" never counts a retry (chain l house 3: 1512 pick
    # steps to the horizon). Lifted picks so far took at most 300 steps (95 picks, u-y and l).
    pick_max_steps: int = 600
    waypoint_tolerance_base: float | None = 0.06  # x, y [m] and yaw [rad]; None = experts' 0.0275
    waypoint_tolerance_joint: float = 0.05  # torso and arm joints [rad]
    # Door expert: pulling or pushing the leaf, the arm stayed 0.05-0.09 rad behind (v9/v10 houses 4, 15,
    # 17, 25 and every ablation of house 4) and each lag ended in a replan of the same motion.
    waypoint_tolerance_joint_door: float = 0.10
    # OPEN_DOOR only (None = waypoint_tolerance_joint_door). Door 0236e... (houses 4, 15, 25, pulled): the wrist
    # stays 0.11-0.14 rad behind, the leaf opens ~0.02 rad per plan, and 5 timeouts end the expert at 2-9 % open.
    waypoint_tolerance_joint_open: float | None = 0.2
    final_waypoint_tolerance_joint: float = 0.0275  # last waypoint of a plan: the experts' own tolerance
    final_waypoint_settle_steps: int = 8  # then the loose one; capped below the expert's waypoint cap (pick 10, door 30)
    final_waypoint_loose_phases: tuple[str, ...] = ("OPEN_DOOR",)  # arm lags under the door's load
    block_door_leaf: bool = True  # opened leaf as A* obstacle for the second navigation
    pass_door: bool = True  # after the door: A* to a point in front of the doorway, then straight through
    pass_door_offsets_m: tuple[float, ...] = (0.6, 0.45)  # entry/exit distance from the doorway centre
    pass_door_entry_max_error_m: float = 0.3  # farther from the entry after A*: plan to the object directly
    pass_door_step_m: float = 0.06
    pass_door_max_steps: int = 120
    pass_door_gap: bool = True  # cross through the middle of the free gap (double doors: other leaf closed)
    # Cross towards the pick approach pose (off: away from the robot). Pilots j-m: after 27 of 30 pushed doors the
    # robot had followed the leaf 0.5-1.3 m into the pick room, so the pass took it back to the start room and the
    # object plan crossed the doorway again (m houses 17, 19: stuck on the frame). Robots already this far past the
    # doorway centre towards the pick side skip the pass.
    pass_door_toward_pick: bool = True
    pass_door_through_m: float = 0.45
    pick_only: bool = False  # diagnostic: base starts at the approach pose, only the pick expert runs
    pick_local_world: bool = True  # local cuRobo pick planning gets the obstacles the planner server gets
    pick_support_per_geom: bool = True  # support as one AABB per geom (body AABB fills the space under a top)
    pick_world_exclude_target: bool = False  # True: target out of the pick world (g: approach then hit it)
    pick_target_per_geom: bool = True  # target as one AABB per collidable geom (body AABB holds the pregrasp)
    # None = MolmoBot's 0.02. Pick-only i (0.08): house 6 planned, but house 1 no longer lifted (GRASP moves
    # offset + 1 cm in joint-interpolated steps) and house 4's vase still held the pregrasp in its AABB.
    # v12 default 0.08 with the straight GRASP line (pick-only q..x); a blocked line retries 3 cm shorter.
    pick_pregrasp_offset_m: float | None = 0.08
    pick_drop_start_penetrations: bool = True  # cuboids the start spheres already penetrate are left out
    # Left out when deeper than this (negative: also when this close). cuRobo has no sphere buffer and rejects any
    # penetration: w houses 15/16/28 replanned after a missed grasp with fingers 0.3-2 mm into the target's boxes
    # and every PREGRASP batch ended INVALID_START_STATE_WORLD_COLLISION (TRAJOPT_FAIL).
    pick_start_penetration_m: float = -0.001
    # LIFT is only the reversed GRASP (3 cm back along the approach axis); then this far straight up. None = upstream.
    pick_vertical_lift_m: float | None = 0.05
    pick_lift_skip_retreat: bool = True  # with the vertical lift: straight up right after the grasp, no retreat
    # GRASP approach as a straight line (IK every step, seeded by the last); None = upstream joint interpolation.
    pick_grasp_straight_step_m: float | None = 0.01
    pick_grasp_straight_max_jump_rad: float = 0.5  # larger joint jump between line IKs: fall back to upstream
    # "dls": the line (GRASP and the vertical lift) by damped least squares on the arm joints only (base and
    # torso fixed); "curobo": cuRobo IK per segment (base joints free, no collision check). Upstream on failure.
    pick_grasp_line_solver: str = "dls"
    # dls: if the arm alone falls short, the base joins (weight below; exact base box vs static slabs at every
    # waypoint). v: 7/15 trials fell back to upstream, which moved the base 5-23 cm unchecked (objects launched).
    pick_grasp_line_base: bool = True
    pick_grasp_line_base_weight: float = 0.1
    pick_grasp_line_no_upstream: bool = False  # True: fail the phase instead of upstream's unchecked IK
    pick_pregrasp_offset_min_m: float | None = 0.03  # blocked line -> back to PREGRASP with the offset 3 cm shorter
    # GRASP's target from the planned pregrasp (TCP at the PREGRASP plan's last waypoint) instead of the TCP where
    # the arm stopped. x: PREGRASP hands over with 0.02-0.03 rad joint error left (1-2 cm at the TCP) and the
    # gripper closed on air, retried and missed again (5/10 failures). Off-plan by more than the cap -> upstream.
    pick_grasp_from_plan: bool = True
    pick_grasp_from_plan_cap_m: float = 0.05
    pick_grasp_trace: bool = True  # record gripper, object rise/speed and contacts per step from GRASP on
    # Lift test over this many hold steps after the expert is done (0 = MolmoSpaces' one-instant test).
    pick_hold_steps: int = 5
    # RB-Y1 finger actuator is a motor: the command is the squeeze force (N). Expert closes with 100. None = 100.
    pick_gripper_close_command: float | None = None
    # Keep sending the last pick gripper command when the expert returns {} (phase changes); the noop is 0 N.
    pick_persist_gripper: bool = True
    # Hold steps keep the arm/torso at the expert's last commanded targets. The noop target is the current
    # joint position, re-taken every step, so a loaded arm sinks (u house 4: object 3.8 -> 2.6 cm in 5 steps).
    pick_hold_latch_arm: bool = True
    base_obstacles: bool = True  # static geometry at base height near the robot in both experts' worlds
    base_obstacle_radius_m: float = 1.0  # from the base centre to the geom's box (x, y)
    base_obstacle_top_m: float = 0.45  # slabs reach from the floor to here (base box top 0.40 m)
    base_obstacle_min_height_m: float = 0.03  # lower geoms (floor, rugs, thresholds) are left out
    pick_base_obstacle_from_floor: bool = True  # pick world (and pick approach check): slabs reach the floor
    # Pick world only (None = base_obstacle_radius_m). PREGRASP moves the base up to ~0.6 m: u house 17 drove into
    # the far leg of an L-shaped counter 1.2 m from the start pose, outside the 1 m slab radius.
    pick_base_obstacle_radius_m: float | None = 1.6
    # Pick world slabs grown in x-y (half, then none, where that would reach the base at the start). The grown base
    # spheres leave the base box corners 5-9 cm uncovered; u houses 17/22 pushed the base 6 cm into counters.
    pick_base_slab_inflate_m: float = 0.05
    base_obstacle_max: int = 60  # nearest first
    # Keep every geom the door expert lists (its dict is name-keyed, one geom per object survives).
    # Off: in v8 it grew the world 3x (house 1: ~270 -> 845 cuboids incl. visual geoms, 0.2 m activation)
    # and door planning failed (FINETUNE_TRAJOPT_FAIL / IK_FAIL) where v7 planned.
    door_unique_cuboid_names: bool = False
    # Frame of the door being opened (static geoms of its doorway). Off: with it, pre-grasp planning
    # failed in samples that plan without it (ablation B, house 1), and v10 door planning failed in
    # 4 of 8 chains vs 2 of 25 in v7; v7's 'doorway' contacts may have been the leaf (same root body).
    door_frame_obstacle: bool = False
    door_frame_phases: tuple[str, ...] = ("REACH_PRE_GRASP",)  # v7 arm contacts were here; grasp goes close
    # The door expert leaves the door it opens out of its cuRobo world (other doors are in it). Pilots j-m: arm
    # links 2-5 touched that leaf in REACH_PRE_GRASP until 5 waypoint timeouts ended the expert (doors 134711...,
    # 3b069...; houses 1, 8, 25, 26). On: the doorway's leaves (door_leaf_boxes, handles left out; in a double
    # doorway also the other leaf) in door_frame_phases.
    door_leaf_obstacle: bool = True
    # Handle side at the door handoff from a reset flag (NavDoorPickTask.refresh_door_opening_side); off: LRL's
    # refresh, which inverts the side whenever the flag was True at task creation.
    door_side_from_reset: bool = True
    # Door expert grasp depth per THOR door asset: task_config.additional_tcp_offset_distance for this episode
    # (upstream 0.03 m; smaller = grasp point closer to the robot). Pilots r-u: only Doorway_4 and
    # Doorway_Double_4 (same 20 x 6.7 x 6.7 cm bar handle) put the grasp TCP 2.7 cm inside the robot-side
    # handle geometry (the other 11 assets within +-1.2 cm); their door stage passed 5/28 vs 70/110.
    # 0.003 m for these two looked better on 13 D4-family houses (chain_d4_*_20261206: success 1 -> 5 of 26) but
    # did not replicate on 21 wave-1 houses (chain_w1d4_*_20261206, 28 same-task D4 chains: success upstream 10,
    # shallow 8). Wave 1 with upstream: D4 family 28/83 success, other doors 116/526. Empty: upstream for every door.
    door_tcp_offset_by_asset: dict[str, float] = {}
    door_tcp_offset_default: float = 0.03
    door_leaf_clearance_m: float = 0.25  # below the 0.35 m safety radius: partly open doors stay passable
    door_leaf_extra_m: float = 0.08  # handle to far edge of the leaf
    # Perturbed chains with expert recovery (decision 6, PROJECT_PLAN): a parking error before a handover.
    # The expert first drives to a wrong pose near the real one ("park_error" stage; not to be imitated),
    # holds there, then re-plans and approaches as usual (the recovery). Offsets are relative to the real
    # parking pose: forward (negative = behind it), lateral (random side), yaw (random sign); the course's
    # parking error (-0.45 m, 0.35 m, 0.6 rad) lies inside the ranges. One stage per chain, chosen per task
    # from the applicable ones ("door" only in door chains). Empty = no perturbation.
    park_error_stages: tuple[str, ...] = ()
    park_error_forward_m: tuple[float, float] = (-0.6, -0.3)
    park_error_lateral_m: tuple[float, float] = (0.15, 0.45)
    park_error_yaw_rad: tuple[float, float] = (0.3, 0.7)
    park_error_hold_steps: int = 10
    park_error_max_steps: int = 400
    # After the drive, turn in place to the sampled yaw (LRL ends facing its target), approach_step_rad per step.
    park_error_turn_tolerance_rad: float = 0.05
    park_error_turn_max_steps: int = 40
    # Natural-failure recovery (stage 1, 12/9). When the expert itself fails at a handover, it lets go, homes the
    # arms, backs off and tries again from a shifted pose instead of ending the chain ("recover" stage). The
    # failed attempt stays in the episode: chain.attempts gives its steps (start, failure, recovery end) so
    # training can mask it, chain.stage_log every stage entry. Kinds: "door" (navigate to the door, align, open)
    # and "pick" (navigate to the object, approach, pick). Empty = off (waves 1-8 ran without it).
    retry_stages: tuple[str, ...] = ()
    retry_max: int = 2  # retries per kind and chain
    retry_door_reasons: tuple[str, ...] = ("navigation_failed", "handoff_failed", "opening_planner_failed",
                                           "door_planning_failed", "door_not_open", "door_timeout")
    retry_pick_reasons: tuple[str, ...] = ("navigation_failed", "approach_not_reached", "pick_planner_failed",
                                           "pick_no_trajectory", "pick_expert_error", "object_not_lifted",
                                           "pick_timeout")
    # Door retry k parks at offsets[k-1] (forward, lateral; m) from where the first door navigation ended,
    # facing the handle; the next free and connected one is taken, none -> LRL's own plan again.
    retry_door_offsets_m: tuple[tuple[float, float], ...] = ((-0.1, 0.15), (-0.1, -0.15), (-0.2, 0.0))
    # Pick retry k: the sampled approach pose shifted by shifts[k-1] (lateral, back; m, in the pose's own frame),
    # facing the object (else the sampled heading), kept only if it passes the sampler's checks (base box clear,
    # turn room, connected); the next one that passes is taken, none -> the sampled pose again. Sideways, not
    # turned about the object: next to a counter a turn brings the base closer to its front edge (retry check,
    # house 1185: turns of 0.35 and 0.7 rad all overlapped).
    retry_pick_shifts_m: tuple[tuple[float, float], ...] = ((0.12, 0.0), (-0.12, 0.0), (0.2, 0.0), (-0.2, 0.0),
                                                            (0.0, 0.08))
    recover_release_steps: int = 10  # grippers open, arms held
    recover_back_m: float = 0.35  # then straight back, heading kept
    recover_back_step_m: float = 0.03
    recover_back_clearance_m: float = 0.45  # a back step may not end closer to static geometry than min(this, now)
    retry_object_drop_m: float = 0.1  # target this far below its start height (fell): no pick retry

    def model_post_init(self, __context) -> None:
        if self.policy_cls is None:
            self.policy_cls = ChainPolicy
        super().model_post_init(__context)


@register_config("NavDoorPickChainConfig")
class NavDoorPickChainConfig(RBY1NavDoorOpeningBalancedSweepBaseConfig):
    task_type: str = "nav_door_pick"
    task_horizon: int = 2400
    filter_for_successful_trajectories: bool = False  # pilot keeps failures for per-stage statistics
    seed: int | None = 0
    output_dir: Path = Path("/tmp/nav_door_pick_unset")
    camera_config: RBY1HeadDepthCameraSystem = Field(default_factory=RBY1HeadDepthCameraSystem)
    policy_config: ChainPolicyConfig | None = None
    pick_fixed_base: bool = False  # True: pick expert plans the arm only (v6: then no plan reached the objects)
    # Planners using base_spheres_yml(). Door: off. Its expert keeps the base out of a base-height
    # cylinder over 75% of the leaf's swing radius, tuned with the stock spheres; with the real base
    # (6 cm larger) door planning failed in 7 of 10 pilot v9 chains (v7: 2 of 25), at pre-grasp.
    full_base_spheres_door: bool = False
    full_base_spheres_pick: bool = False  # the full set OOMs the 14.6 GB GPUs in pick planning
    base_sphere_radius: float = 0.10  # base_spheres_yml() set used by the planners above
    base_sphere_spacing: float = 0.08
    base_sphere_rings: tuple[float, ...] = (0.10, 0.20, 0.30)
    grown_base_spheres_pick: bool = True  # pick: grown_base_spheres_yml() (12 base spheres on the real box); overrides full
    grown_base_sphere_radius: float = 0.12
    task_sampler_config: NavDoorPickTaskSamplerConfig = NavDoorPickTaskSamplerConfig(
        task_sampler_class=NavDoorPickTaskSampler, samples_per_house=2)
    task_config: NavDoorPickTaskConfig = NavDoorPickTaskConfig(task_cls=NavDoorPickTask)

    def _init_policy_config(self) -> ChainPolicyConfig:
        door = super()._init_policy_config()
        door.nav_policy_config.policy_cls = ChainNavPolicy
        pick = RBY1PickDataGenConfig._init_policy_config(self)
        pick.server_urls = []  # local cuRobo on the job's GPU
        if self.pick_fixed_base:
            urdf = fixed_base_urdf()
            pick.left_curobo_planner_config.urdf_path = urdf
            pick.right_curobo_planner_config.urdf_path = urdf
        planners = []
        if self.full_base_spheres_pick:
            planners += [pick.left_curobo_planner_config, pick.right_curobo_planner_config]
        if self.full_base_spheres_door:
            planners += [door.opening_policy_config.left_curobo_planner_config,
                         door.opening_policy_config.right_curobo_planner_config]
        for planner in planners:
            planner.collision_spheres_path = base_spheres_yml(self.base_sphere_radius, self.base_sphere_spacing,
                                                              tuple(self.base_sphere_rings))
        if self.grown_base_spheres_pick:
            for planner in (pick.left_curobo_planner_config, pick.right_curobo_planner_config):
                planner.collision_spheres_path = grown_base_spheres_yml(self.grown_base_sphere_radius)
        fields = {k: getattr(door, k) for k in type(door).model_fields if k != "policy_cls"}
        return ChainPolicyConfig(**fields, pick_policy_config=pick)

    def model_post_init(self, __context) -> None:
        super().model_post_init(__context)
        sampler = self.task_sampler_config
        self.task_config.task_cls = NavDoorPickTask
        sampler.task_sampler_class = NavDoorPickTaskSampler
        sampler.target_grounding_mode = "none"
        sampler.enumerate_all_doors = False
        sampler.base_pose_sampling_radius_range = (2.0, 6.0)
        sampler.robot_safety_radius = 0.35
        sampler.max_robot_placement_attempts = 35
        sampler.max_total_attempts_multiplier = 3
        sampler.check_robot_placement_visibility = False
        sampler.samples_per_house = 2

    @property
    def tag(self) -> str:
        return "nav_door_pick_chain"
