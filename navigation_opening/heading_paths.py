"""Route-tangent headings with explicit corner rotations and a fixed final pose."""

import math
import numpy as np

from .native import angle_delta


HEADING_MODE="path_then_final_alignment"


def pose_waypoints(path,start_yaw,final_yaw):
    points=np.asarray(path,dtype=float)
    if points.ndim!=2 or points.shape[1]!=2 or len(points)<2 or not np.isfinite(points).all():
        raise ValueError("Finite planar route with at least two points required")
    if not math.isfinite(start_yaw) or not math.isfinite(final_yaw):
        raise ValueError("Finite route endpoint headings required")
    result=[np.r_[points[0],start_yaw]]
    for a,b in zip(points[:-1],points[1:]):
        delta=b-a
        if np.linalg.norm(delta)<1e-10:continue
        yaw=math.atan2(delta[1],delta[0])
        if abs(angle_delta(yaw,result[-1][2]))>1e-9:
            result.append(np.r_[a,yaw])
        # Merge only exactly collinear translations; preserve every turn.
        if (len(result)>1 and np.linalg.norm(result[-1][:2]-result[-2][:2])>1e-10
                and abs(angle_delta(yaw,result[-2][2]))<1e-9):
            result[-1]=np.r_[b,yaw]
        else:result.append(np.r_[b,yaw])
    if len(result)==1:raise ValueError("Route has no translation")
    if abs(angle_delta(final_yaw,result[-1][2]))>1e-9:
        result.append(np.r_[points[-1],final_yaw])
    return np.asarray(result)


def pose_probes(poses,limits):
    """Sample the same translate/rotate primitives executed by the follower."""
    poses=np.asarray(poses,dtype=float)
    yield poses[0].copy()
    for a,b in zip(poses[:-1],poses[1:]):
        distance=float(np.linalg.norm(b[:2]-a[:2]));rotation=angle_delta(b[2],a[2])
        if distance>1e-9 and abs(rotation)>1e-9:
            raise ValueError("A route primitive cannot rotate and translate together")
        count=max(1,math.ceil(distance/limits.translation_check_m),math.ceil(abs(rotation)/limits.rotation_check_rad))
        for fraction in np.linspace(0.,1.,count+1)[1:]:
            yield np.r_[a[:2]+fraction*(b[:2]-a[:2]),a[2]+fraction*rotation]


class PosePathFollower:
    """Advance only after reaching each checked corner pose and slowing down."""
    def __init__(self,poses):
        self.poses=np.asarray(poses,dtype=float);self.index=1
        if self.poses.ndim!=2 or self.poses.shape[1]!=3 or len(self.poses)<2 or not np.isfinite(self.poses).all():
            raise ValueError("Finite checked pose route required")

    @property
    def finished(self):return self.index>=len(self.poses)

    def target(self,current,velocity):
        current=np.asarray(current);velocity=np.asarray(velocity)
        while not self.finished:
            goal=self.poses[self.index]
            ready=(np.linalg.norm(current[:2]-goal[:2])<=.01
                   and abs(angle_delta(goal[2],current[2]))<=.02
                   and np.linalg.norm(velocity[:2])<=.01 and abs(velocity[2])<=.02)
            if not ready:break
            self.index+=1
        return self.poses[min(self.index,len(self.poses)-1)].copy()
