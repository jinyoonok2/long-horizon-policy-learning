"""Conservative bounded XY cuts from full-robot collision observations."""

from dataclasses import asdict,dataclass
import math
import numpy as np


def collision_contacts(model,data,namespace="robot_0/"):
    """Name the same non-floor, cross-root contacts rejected by the native check."""
    found=[]
    for contact in data.contact[:data.ncon]:
        if contact.dist>0:continue
        geoms=[int(contact.geom1),int(contact.geom2)]
        bodies=[int(model.geom_bodyid[g]) for g in geoms]
        roots=[int(model.body_rootid[b]) for b in bodies]
        names=[model.body(r).name or '' for r in roots]
        involved=[name.startswith(namespace) for name in names]
        if not any(involved) or names[0]==names[1]:continue
        robot=0 if involved[0] else 1;other=1-robot
        if 'floor' in names[other].lower():continue
        found.append(dict(robot_body=model.body(bodies[robot]).name,robot_geom=model.geom(geoms[robot]).name,
                          obstacle_body=model.body(bodies[other]).name,obstacle_root=names[other],
                          obstacle_geom=model.geom(geoms[other]).name,penetration_m=max(0.,-float(contact.dist)),
                          position=np.asarray(contact.pos).tolist()))
    return found


@dataclass(frozen=True)
class ReplanLimits:
    maximum_replans_per_candidate:int=3
    maximum_blocked_regions:int=12
    blocked_radius_m:float=.15

    def __post_init__(self):
        if (type(self.maximum_replans_per_candidate) is not int or self.maximum_replans_per_candidate<1
                or type(self.maximum_blocked_regions) is not int or self.maximum_blocked_regions<1
                or not math.isfinite(self.blocked_radius_m) or self.blocked_radius_m<=0):
            raise ValueError("Positive bounded replanning limits required")


class CollisionReplanner:
    def __init__(self,planner,limits=ReplanLimits()):
        self.planner,self.limits=planner,limits
        self.regions=[]

    def block(self,pose,start,goal):
        if len(self.regions)>=self.limits.maximum_blocked_regions:
            return dict(applied=False,reason="global_replan_budget_exhausted")
        cell=np.asarray(self.planner.discretize_location(np.r_[pose[:2],0.]),dtype=int)
        radius=max(1,math.ceil(self.limits.blocked_radius_m/self.planner.grid_spacing))
        grid=self.planner.downscaled_grid.copy()
        low=np.maximum(cell-radius,0);high=np.minimum(cell+radius+1,grid.shape)
        if np.any(low>=high):return dict(applied=False,reason="collision_outside_grid")
        for endpoint in (start,goal):
            if np.all(np.asarray(endpoint)>=low) and np.all(np.asarray(endpoint)<high):
                return dict(applied=False,reason="collision_cut_would_remove_endpoint")
        region=grid[low[0]:high[0],low[1]:high[1]]
        changed=int(region.sum())
        if changed==0:return dict(applied=False,reason="collision_region_already_blocked")
        region[:]=False
        self.planner._downscaled_grid=grid
        self.planner._dt=self.planner._graph=None
        receipt=dict(applied=True,collision_pose=list(pose),minimum_cell=low.tolist(),
                     maximum_cell_exclusive=high.tolist(),removed_free_cells=changed,
                     conservative_xy_cut=True,requested_radius_m=self.limits.blocked_radius_m)
        self.regions.append(receipt)
        return receipt

    def receipt(self):return dict(limits=asdict(self.limits),blocked_regions=self.regions)
