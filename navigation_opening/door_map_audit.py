"""Offline grid diagnostics shared by scene audits; no robot motion or map edits."""

import numpy as np
from scipy.ndimage import distance_transform_edt,label

from .start_sampling import door_obstacle_mask


def door_grids(planner,boxes,robot_radius):
    """Compare existing one-cell door masks against Euclidean radius dilation."""
    if not np.isfinite(robot_radius) or robot_radius<0:raise ValueError('Invalid robot radius')
    native=planner.downscaled_grid.copy()
    mask=door_obstacle_mask(planner,boxes)
    expanded=(distance_transform_edt(~mask)*planner.grid_spacing<=robot_radius) if mask.any() else mask
    return dict(native=native,current=native & ~mask,radius_padded=native & ~expanded,door_mask=mask)


def side(point,hinge,normal,tolerance=.05):
    distance=float(np.dot(np.asarray(point)[:2]-np.asarray(hinge)[:2],np.asarray(normal)[:2]))
    return dict(signed_distance_m=distance,side=0 if abs(distance)<=tolerance else (1 if distance>0 else -1))


def component_report(grid,goal,cells):
    labels,count=label(grid,structure=np.array([[0,1,0],[1,1,1],[0,1,0]]))
    goal=tuple(goal)
    goal_valid=all(0<=goal[i]<grid.shape[i] for i in (0,1)) and bool(grid[goal])
    component=int(labels[goal]) if goal_valid else 0
    reachable=[]
    for cell in cells:
        cell=tuple(cell)
        valid=all(0<=cell[i]<grid.shape[i] for i in (0,1))
        reachable.append(bool(valid and component>0 and labels[cell]==component))
    return dict(goal_free=bool(goal_valid),component_size=int(np.sum(labels==component)) if component else 0,
                number_of_components=int(count),candidate_reachable=reachable),labels
