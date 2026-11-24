"""Prepare farther starts from closed-door free space; never run a policy."""

from collections import Counter
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

import networkx as nx
import numpy as np

from .missions import digest, prepare, save


@dataclass(frozen=True)
class SamplingLimits:
    minimum_path_m: float = 2.
    maximum_path_m: float = 8.
    minimum_straight_line_m: float = 2.
    maximum_candidates: int = 32
    translation_check_m: float = .05
    rotation_check_rad: float = .1
    distance_band_m: float = 1.

    def __post_init__(self):
        values = [self.minimum_path_m, self.maximum_path_m, self.minimum_straight_line_m,
                  self.translation_check_m, self.rotation_check_rad, self.distance_band_m]
        if not all(math.isfinite(v) and v > 0 for v in values):
            raise ValueError("Sampling distances and resolutions must be positive and finite")
        if (self.maximum_path_m < self.minimum_path_m or type(self.maximum_candidates) is not int
                or self.maximum_candidates < 1):
            raise ValueError("Invalid sampling range or candidate budget")


def path_length(path):
    return float(np.linalg.norm(np.diff(np.asarray(path), axis=0), axis=1).sum())


def route_record(source, target, choice, case, limits):
    """Use the mission's canonical heading after its angle normalization."""
    return dict(schema_version=1, source_sha256=digest(source), target=target,
        **dict(choice, navigation_start=case["navigation_start"],
               navigation_heading_mode=choice.get("navigation_heading_mode","align_before_translation")), limits=asdict(limits),
        approach_pose=case["approach_pose"],
        check_profile="closed_door_map_and_sampled_full_robot_contacts",
        continuous_collision_certified=False, executed_navigation_validated=False)


def door_obstacle_mask(planner,boxes):
    """Rasterize live geometry with the existing one-cell numerical margin."""
    mask=np.zeros_like(planner.downscaled_grid,dtype=bool)
    for box in boxes:
        low, high = np.asarray(box["minimum_xy"]), np.asarray(box["maximum_xy"])
        if low.shape!=(2,) or high.shape!=(2,) or not np.isfinite([low,high]).all() or np.any(low>high):
            raise ValueError("Finite ordered planar obstacle bounds required")
        corners = np.array([[x, y, 0.] for x in (low[0], high[0]) for y in (low[1], high[1])])
        cells = np.array([planner.discretize_location(p) for p in corners])
        lower = np.clip(cells.min(axis=0)-1,0,mask.shape)
        upper = np.clip(cells.max(axis=0)+2,0,mask.shape)
        if np.all(lower<upper):mask[lower[0]:upper[0],lower[1]:upper[1]]=True
    return mask


def block_boxes(planner, boxes, *,robot_radius=None):
    """Apply native robot-radius clearance to live doors before graph queries."""
    from scipy.ndimage import distance_transform_edt
    if robot_radius is None:
        config=getattr(planner,'config',None)
        if config is None or not hasattr(config,'agent_radius'):
            raise ValueError("Live door clearance requires the planner's agent radius")
        robot_radius=float(config.agent_radius)
    if not math.isfinite(robot_radius) or robot_radius<0:
        raise ValueError("Nonnegative finite robot radius required")
    grid=planner.downscaled_grid.copy()
    mask=door_obstacle_mask(planner,boxes)
    if robot_radius>0 and mask.any():
        mask=distance_transform_edt(~mask)*planner.grid_spacing<=robot_radius
    updated=grid & ~mask
    planner._downscaled_grid=updated
    planner._dt = planner._graph = None
    planner.live_door_clearance=dict(profile='live_door_robot_radius_v1',robot_radius_m=robot_radius,
        boxes=len(boxes),newly_blocked_cells=int(np.sum(grid & ~updated)),clearance_before_reachability=True)
    return planner.live_door_clearance


def pose_probes(path, yaw, approach_yaw, limits):
    """Check the executor's initial in-place alignment, then fixed-yaw travel."""
    delta = math.atan2(math.sin(approach_yaw-yaw), math.cos(approach_yaw-yaw))
    for fraction in np.linspace(0., 1., max(1, math.ceil(abs(delta)/limits.rotation_check_rad))+1):
        yield np.r_[path[0], yaw+fraction*delta]
    for start, end in zip(path[:-1], path[1:]):
        count = max(1, math.ceil(np.linalg.norm(end-start)/limits.translation_check_m))
        for fraction in np.linspace(0., 1., count+1):
            yield np.r_[start+fraction*(end-start), approach_yaw]


START_SELECTION_POLICY = "farthest_distance_bands_with_spatial_spread_v1"


def candidate_schedule(nodes,distances,limits,seed):
    """Bounded long-to-short search, reserving attempts for occupied lower bands.

    The farthest graph-distance cell starts each band. Other checks are spread
    across that band to avoid using the whole budget on neighboring cells.
    This is a finite heuristic, not a global maximum of collision-free distance.
    """
    band_count=max(1,math.ceil((limits.maximum_path_m-limits.minimum_path_m)/limits.distance_band_m))
    groups={}
    for node in nodes:
        index=min(band_count-1,max(0,math.floor((limits.maximum_path_m-distances[node])/limits.distance_band_m)))
        groups.setdefault(index,[]).append(node)
    rng=np.random.default_rng(seed);schedule=[];bands=[];remaining=limits.maximum_candidates
    keys=sorted(groups)
    for position,index in enumerate(keys):
        candidates=groups[index]
        budget=min(len(candidates),math.ceil(remaining/(len(keys)-position)))
        remaining-=budget
        band=dict(lower_m=max(limits.minimum_path_m,limits.maximum_path_m-(index+1)*limits.distance_band_m),
                  upper_m=limits.maximum_path_m-index*limits.distance_band_m,
                  available_grid_nodes=len(candidates),candidate_budget=budget,attempted_candidates=0,
                  state="not_reached" if budget else "no_candidate_budget")
        bands.append(band)
        if not budget:continue
        # Seeded order resolves equal-distance/equal-spread ties reproducibly.
        candidates=[candidates[i] for i in rng.permutation(len(candidates))]
        coordinates=np.asarray(candidates,dtype=float)
        lengths=np.asarray([distances[n] for n in candidates])
        spread=np.full(len(candidates),np.inf);available=np.ones(len(candidates),dtype=bool)
        for attempt in range(budget):
            options=np.flatnonzero(available)
            if attempt==0:selected=options[np.argmax(lengths[options])]
            else:selected=options[np.lexsort((lengths[options],spread[options]))[-1]]
            node=candidates[selected];available[selected]=False
            spread=np.minimum(spread,np.sum((coordinates-coordinates[selected])**2,axis=1))
            schedule.append((node,len(bands)-1))
    return schedule,bands


def choose(planner, approach, collision_free, *, seed=42, limits=SamplingLimits(), candidate_check=None,
           heading_mode="align_before_translation",collision_replanning=False):
    """Choose by geometry before policy execution; retain candidate rejections."""
    approach = np.asarray(approach, dtype=float)
    from .heading_paths import HEADING_MODE
    if heading_mode not in ("align_before_translation",HEADING_MODE):raise ValueError("Unknown navigation heading mode")
    goal = tuple(planner.discretize_location(np.r_[approach[:2], 0.]))
    graph = planner.graph
    geometry=dict(map_clearance=getattr(planner,'live_door_clearance',None),
                  minimum_path_m=limits.minimum_path_m,maximum_path_m=limits.maximum_path_m,
                  selection_policy=START_SELECTION_POLICY,distance_band_m=limits.distance_band_m,
                  maximum_candidates=limits.maximum_candidates,global_farthest_guaranteed=False,
                  minimum_straight_line_m=limits.minimum_straight_line_m,distance_bands=[])
    if goal not in graph:
        return None, dict(state="no_valid_start", reason="approach_not_in_closed_door_free_space", candidates=[],**geometry)
    spacing = planner.grid_spacing
    distances = nx.single_source_dijkstra_path_length(graph, goal, cutoff=limits.maximum_path_m,
        weight=lambda a, b, _: math.dist(a, b)*spacing)
    nodes = sorted(node for node, length in distances.items() if length >= limits.minimum_path_m)
    geometry.update(eligible_grid_nodes=len(nodes),reachable_grid_nodes_within_maximum=len(distances),
                    maximum_reachable_distance_within_search_m=float(max(distances.values(),default=0.)))
    if not nodes:
        return None, dict(state="no_valid_start", reason="insufficient_reachable_distance", candidates=[],**geometry)
    schedule,bands = candidate_schedule(nodes,distances,limits,seed)
    geometry["distance_bands"]=bands
    audit = []
    from .collision_replanning import CollisionReplanner
    replanner=CollisionReplanner(planner) if collision_replanning else None
    def receipt(state,reason=None):
        value=dict(state=state,candidates=audit,**geometry)
        if reason:value['reason']=reason
        if replanner:value['collision_replanning']=replanner.receipt()
        return value
    for node,band_index in schedule:
        band=bands[band_index]
        band['attempted_candidates']+=1
        band['state']='searching'
        band_bounds={k:band[k] for k in ('lower_m','upper_m')}
        attempts=[]
        for attempt in range(1+(replanner.limits.maximum_replans_per_candidate if replanner else 0)):
            choice,record=_inspect_candidate(planner,node,goal,approach,collision_free,limits,candidate_check,heading_mode)
            record.update(route_attempt=attempt,graph_distance_m=float(distances[node]),distance_band=band_bounds)
            if choice:
                attempts.append(dict(record))
                break
            feedback=None
            if replanner and record.get('reason')=='robot_body_collision' and attempt<replanner.limits.maximum_replans_per_candidate:
                feedback=replanner.block(record['collision_pose'],node,goal)
                record['replan_feedback']=feedback
            attempts.append(dict(record))
            if not feedback or not feedback['applied']:break
        if replanner:record['route_attempts']=attempts
        audit.append(record)
        if choice:
            band['state']='accepted'
            geometry.update(selected_distance_band=band_bounds,selected_graph_distance_m=float(distances[node]),
                            selected_path_length_m=choice['path_length_m'])
            choice.update(map_clearance=geometry['map_clearance'],selection_policy=START_SELECTION_POLICY,
                          distance_band=band_bounds,graph_distance_m=float(distances[node]))
            return choice,receipt('geometry_checked')
        if band['attempted_candidates']==band['candidate_budget']:
            band['state']=('all_band_nodes_rejected' if band['candidate_budget']==band['available_grid_nodes']
                           else 'band_candidate_budget_exhausted')
    all_checked=len(schedule)==len(nodes)
    geometry['all_eligible_grid_candidates_checked']=all_checked
    return None,receipt('no_valid_start','all_eligible_candidates_rejected' if all_checked else 'candidate_budget_exhausted')


def _inspect_candidate(planner,node,goal,approach,collision_free,limits,candidate_check,heading_mode):
    from .heading_paths import HEADING_MODE,pose_waypoints,pose_probes as heading_probes
    start = planner.map.pos_px_to_m(np.asarray([node])*planner.downscale)[0, :2]
    straight = float(np.linalg.norm(start-approach[:2]))
    record = dict(start_xy=start.tolist(), straight_line_m=straight, state="rejected")
    if straight < limits.minimum_straight_line_m:
        record["reason"] = "insufficient_straight_line_distance"
        return None,record
    try:
        path = planner._compute_plan(node, goal)
    except (nx.NetworkXNoPath,nx.NodeNotFound,nx.NetworkXUnfeasible):
        path=None
    if path is None:
        record["reason"] = "native_astar_no_path"
        return None,record
    path = np.asarray(path, dtype=float)
    if len(path) < 2 or not np.isfinite(path).all() or np.linalg.norm(path[0]-start) > .03:
        record["reason"] = "invalid_native_path_start"
        return None,record
    if np.linalg.norm(path[-1]-approach[:2]) > .15:
        record["reason"] = "native_path_goal_snap"
        return None,record
    if np.linalg.norm(path[-1]-approach[:2]) > 1e-8:
        path = np.vstack([path, approach[:2]])
    length = path_length(path)
    record["path_length_m"] = length
    if not limits.minimum_path_m <= length <= limits.maximum_path_m:
        record["reason"] = "native_path_outside_distance_band"
        return None,record
    segment = next((p-path[0] for p in path[1:] if np.linalg.norm(p-path[0]) > 1e-8), None)
    if segment is None:
        record["reason"] = "empty_path"
        return None,record
    yaw = math.atan2(segment[1], segment[0])
    if candidate_check:
        reason = candidate_check(np.r_[start, yaw], approach)
        if reason:
            record["reason"] = reason
            return None,record
    checked = 0
    poses=pose_waypoints(path,yaw,approach[2]) if heading_mode==HEADING_MODE else None
    probes=heading_probes(poses,limits) if poses is not None else pose_probes(path,yaw,approach[2],limits)
    for pose in probes:
        checked += 1
        if not collision_free(pose):
            record.update(reason="robot_body_collision", collision_pose=pose.tolist(),
                          collision_contacts=list(getattr(collision_free,'last_contacts',[])))
            break
    else:
        record.update(state="accepted", checked_poses=checked)
        choice = dict(navigation_start=[*start.tolist(), yaw], waypoints=path.tolist(),
                      path_length_m=length, straight_line_m=straight, checked_poses=checked)
        if poses is not None:
            choice.update(navigation_heading_mode=heading_mode,pose_waypoints=poses.tolist())
        return choice,record
    record["checked_poses"] = checked
    return None,record


def live_door_boxes(task):
    """Conservative bounds of all live colliding door/doorframe geometries."""
    from molmo_spaces.utils.mj_model_and_data_utils import geom_aabb
    model, data = task.env.mj_model, task.env.mj_datas[0]
    boxes = []
    owners = {}
    target_parts = {}
    target = task.config.task_config.door_body_name
    for body in range(model.nbody):
        ancestor, owner = body, None
        part_of_target = False
        while ancestor > 0:
            name = model.body(ancestor).name or ""
            part_of_target |= name == target
            if name.startswith(("door_", "doorway_")):
                owner = name
            ancestor = int(model.body_parentid[ancestor])
        owners[body] = owner
        target_parts[body] = part_of_target
    for gid in range(model.ngeom):
        body = int(model.geom_bodyid[gid])
        root = owners[body]
        if root is None:
            continue
        if not (model.geom_contype[gid] or model.geom_conaffinity[gid]):
            continue
        center, size = geom_aabb(model, data, [gid])
        low, high = center-size/2, center+size/2
        if high[2] < .05 or low[2] > 1.8:
            continue
        boxes.append(dict(body=root, target_door=target_parts[body], geom=model.geom(gid).name,
                          minimum_xy=low[:2].tolist(), maximum_xy=high[:2].tolist()))
    if not any(b["target_door"] for b in boxes):
        raise ValueError("Could not recover the target door collision geometry")
    return boxes


def collision_probe(task):
    """Use native full-robot contact checks, restoring complete integration state."""
    import mujoco
    model, data = task.env.mj_model, task.env.mj_datas[0]
    view = task.env.robots[0].robot_view
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    original = np.empty(mujoco.mj_stateSize(model, spec))
    mujoco.mj_getState(model, data, original, spec)
    z = float(view.base.pose[2, 3])

    def check(pose):
        x, y, yaw = pose
        matrix = np.eye(4)
        matrix[:2, :2] = [[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]]
        matrix[:3, 3] = [x, y, z]
        check.last_contacts=[]
        try:
            free=not task.env.check_if_robot_collision_at_base_pose(view, matrix)
            if not free:
                # Native helper restores placement before returning. Recreate
                # the rejected pose only inside this restoring diagnostic probe.
                from .collision_replanning import collision_contacts
                view.base.pose=matrix
                mujoco.mj_forward(model,data)
                check.last_contacts=collision_contacts(model,data)
            return free
        finally:
            mujoco.mj_setState(model, data, original, spec)
            mujoco.mj_forward(model, data)
            mujoco.mj_setState(model, data, original, spec)
    check.last_contacts=[]
    return check


def sample(source, output, *, seed=42, limits=SamplingLimits(), purpose="development"):
    """Prepare one role-checked mission and plot; no actions, weights or jobs."""
    from .native import AStarExecutor, base_xyyaw, load_native_task
    source, output = Path(source).resolve(), Path(output).resolve()
    episode = json.loads(source.read_text())
    expected_split = {"development": "train", "evaluation": "val"}.get(purpose)
    if expected_split is None or episode.get("data_split") != expected_split:
        raise ValueError("Start-sampler development accepts Train sources only; evaluation requires Val")
    output.mkdir(parents=True, exist_ok=False)
    save(output/"source_episode.json", episode)
    source = output/"source_episode.json"
    pose = episode["task"]["robot_base_pose"]
    yaw = math.atan2(2*(pose[3]*pose[6]+pose[4]*pose[5]), 1-2*(pose[5]**2+pose[6]**2))
    initial = dict(seed=seed, target=episode["task"]["door_body_name"], navigation_start=[pose[0], pose[1], yaw])
    receipt = dict(state="initializing", purpose=purpose, source_split=expected_split, source_sha256=digest(source), seed=seed,
                   limits=asdict(limits), model_loaded=False, policy_actions=0,
                   opening_success_used_for_selection=False, collection_restarted=False,
                   source_code_sha256={p.name:digest(p) for p in Path(__file__).parent.glob("*.py")})
    save(output/"receipt.json", receipt)
    sampler = None
    try:
        (output/"native").mkdir()
        sampler, task, _ = load_native_task(initial, source, output/"native", 1200)
        approach = base_xyyaw(task)
        if task.get_door_open_percentage() > .02:
            raise ValueError("Source target door is not closed")
        navigator = AStarExecutor(task, initial["target"], approach)
        planner = navigator.planner
        boxes = live_door_boxes(task)
        block_boxes(planner, boxes)
        free = collision_probe(task)
        if not free(approach):
            raise ValueError("Source opening approach fails native full-robot collision check")
        choice, audit = choose(planner, approach, free, seed=seed, limits=limits)
        receipt.update(state=audit["state"], approach_pose=approach.tolist(),
                       closed_target_fraction=float(task.get_door_open_percentage()),
                       door_boxes=boxes, native_model_path=str(task.env.current_model_path),
                       candidate_rejections=dict(Counter(c.get("reason") for c in audit["candidates"] if c["state"] == "rejected")))
        save(output/"candidate_audit.json", audit)
        if choice:
            case = prepare(source, output/"mission", choice["navigation_start"], seed=seed, purpose=purpose)
            route = route_record(source, initial["target"], choice, case, limits)
            save(output/"mission/route.json", route)
            case["navigation_plan"] = dict(path="route.json", sha256=digest(output/"mission/route.json"))
            case["state"] = "geometry_checked_navigation_execution_pending"
            save(output/"mission/case.json", case)
            receipt.update(mission="mission/case.json", case_sha256=digest(output/"mission/case.json"),
                           path_length_m=choice["path_length_m"], checked_poses=choice["checked_poses"])
        preview(planner, approach, choice, output/"preview.png")
        save(output/"receipt.json", receipt)
        return receipt
    except BaseException as error:
        receipt.update(state="preparation_error", error=f"{type(error).__name__}: {error}")
        save(output/"receipt.json", receipt)
        raise
    finally:
        if sampler is not None:
            sampler.close()


def preview(planner, approach, choice, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(planner.downscaled_grid, cmap="gray", origin="upper")
    def grid(points):
        return np.array([planner.discretize_location(np.r_[p[:2], 0.]) for p in points])
    goal = grid([approach])[0]
    ax.scatter(goal[1], goal[0], c="tab:red", label="Opening approach", s=60)
    if choice:
        points=grid(choice["waypoints"])
        ax.plot(points[:,1], points[:,0], c="tab:blue", label=f"A* route: {choice['path_length_m']:.2f} m")
        ax.scatter(points[0,1], points[0,0], c="tab:green", label="Start", s=60)
    ax.set_title("Closed-door free space and proposed route\nStatic geometry checks; navigation not executed")
    ax.set_axis_off(); ax.legend();fig.tight_layout();fig.savefig(path,dpi=150);plt.close(fig)
