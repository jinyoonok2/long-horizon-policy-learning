import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from navigation_opening.heading_paths import pose_waypoints,pose_probes,PosePathFollower,HEADING_MODE
from navigation_opening.start_sampling import SamplingLimits,choose,route_record
from navigation_opening.sequences.controls import absolute_base_target
from navigation_opening.tests.test_start_sampling import GridPlanner
from navigation_opening.tests.test_missions import native_episode
from navigation_opening.missions import prepare,save,load,digest,source_approach_pose


class HeadingPathTests(unittest.TestCase):
    def test_checked_path_follows_segments_and_keeps_final_pose(self):
        path=[[0.,0.],[1.,0.],[2.,0.],[2.,2.]]
        poses=pose_waypoints(path,0.,-math.pi/2)
        np.testing.assert_allclose(poses,[[0,0,0],[2,0,0],[2,0,math.pi/2],[2,2,math.pi/2],[2,2,-math.pi/2]])
        probes=np.asarray(list(pose_probes(poses,SamplingLimits())))
        self.assertTrue(any(np.allclose(p[:2],[2.,0.]) and .2<p[2]<1.3 for p in probes))
        np.testing.assert_allclose(probes[-1,:2],[2.,2.])
        self.assertAlmostEqual(math.cos(probes[-1,2]),0.,places=8)
        self.assertAlmostEqual(math.sin(probes[-1,2]),-1.,places=8)
        self.assertLessEqual(float(np.max(np.linalg.norm(np.diff(probes[:,:2],axis=0),axis=1))),.0500001)

    def test_follower_waits_at_corners_and_does_not_skip_final_rotation(self):
        poses=pose_waypoints([[0.,0.],[2.,0.],[2.,2.]],0.,0.)
        follower=PosePathFollower(poses)
        np.testing.assert_allclose(follower.target([1.,0.,0.],[0.,0.,0.]),[2.,0.,0.])
        # Motion must slow down before advancing into the checked corner turn.
        np.testing.assert_allclose(follower.target([2.,0.,0.],[.02,0.,0.]),[2.,0.,0.])
        np.testing.assert_allclose(follower.target([2.,0.,0.],[0.,0.,0.]),[2.,0.,math.pi/2])
        np.testing.assert_allclose(follower.target([2.,0.,math.pi/2],[0.,0.,0.]),[2.,2.,math.pi/2])
        np.testing.assert_allclose(follower.target([2.,2.,math.pi/2],[0.,0.,0.]),[2.,2.,0.])
        self.assertFalse(follower.finished)
        follower.target([2.,2.,0.],[0.,0.,0.]);self.assertTrue(follower.finished)

    def test_new_sampler_freezes_checked_pose_route_and_mission_rejects_tampering(self):
        choice,audit=choose(GridPlanner(),[1.,1.,.4],lambda p:True,seed=7,heading_mode=HEADING_MODE,
                            limits=SamplingLimits(minimum_path_m=3.,maximum_path_m=5.))
        self.assertEqual(audit['state'],'geometry_checked')
        self.assertEqual(choice['navigation_heading_mode'],HEADING_MODE)
        self.assertGreater(choice['checked_poses'],len(choice['pose_waypoints']))
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);episode=native_episode()
            episode['task']['robot_base_pose']=[1.,1.,0.,math.cos(.2),0.,0.,math.sin(.2)]
            episode['robot']['init_qpos']['base']=[1.,1.,.4]
            source=root/'source.json';save(source,episode)
            case=prepare(source,root/'mission',choice['navigation_start'])
            route=route_record(source,case['target'],choice,case,SamplingLimits(minimum_path_m=3.,maximum_path_m=5.))
            save(root/'mission/route.json',route)
            case['navigation_plan']=dict(path='route.json',sha256=digest(root/'mission/route.json'))
            save(root/'mission/case.json',case);load(root/'mission/case.json')
            route['pose_waypoints'][-1][2]+=.1;save(root/'mission/route.json',route)
            case['navigation_plan']['sha256']=digest(root/'mission/route.json');save(root/'mission/case.json',case)
            with self.assertRaisesRegex(ValueError,'pose route differs'):load(root/'mission/case.json')

    def test_float32_source_quaternion_uses_one_checked_reference_without_relaxing_validation(self):
        episode=native_episode();yaw=1.1180064665094127
        episode['task']['robot_base_pose']=[1.,1.,0.,float(np.float32(math.cos(yaw/2))),0.,0.,float(np.float32(math.sin(yaw/2)))]
        goal=source_approach_pose(episode)
        self.assertGreater(abs(goal[2]-yaw),1e-8)
        seen=[]
        choice,_=choose(GridPlanner(),goal,lambda p:seen.append(p) or True,seed=7,heading_mode=HEADING_MODE,
                        limits=SamplingLimits(minimum_path_m=3.,maximum_path_m=5.))
        self.assertEqual(choice['pose_waypoints'][-1][2],goal[2])
        self.assertLess(abs(math.atan2(math.sin(seen[-1][2]-goal[2]),math.cos(seen[-1][2]-goal[2]))),1e-12)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);source=root/'source.json';save(source,episode)
            case=prepare(source,root/'mission',choice['navigation_start'])
            route=route_record(source,case['target'],choice,case,SamplingLimits(minimum_path_m=3.,maximum_path_m=5.))
            path=root/'mission/route.json';save(path,route)
            case['navigation_plan']=dict(path='route.json',sha256=digest(path));save(root/'mission/case.json',case)
            load(root/'mission/case.json')
            # Even a small deliberate retarget must still fail the strict check.
            route['pose_waypoints'][-1][2]+=1e-7;save(path,route)
            case['navigation_plan']['sha256']=digest(path);save(root/'mission/case.json',case)
            with self.assertRaisesRegex(ValueError,'pose route differs'):load(root/'mission/case.json')

    def test_actual_physics_follows_corner_primitives_and_final_heading(self):
        import mujoco
        model=mujoco.MjModel.from_xml_string('''<mujoco><option timestep=".002" gravity="0 0 0"/>
          <worldbody><body><inertial pos="0 0 0" mass="10" diaginertia="1 1 1"/>
          <joint name="x" type="slide" axis="1 0 0"/><joint name="y" type="slide" axis="0 1 0"/>
          <joint name="yaw" type="hinge" axis="0 0 1"/></body></worldbody>
          <actuator><position joint="x" kp="1000" kv="150"/><position joint="y" kp="1000" kv="150"/>
          <position joint="yaw" kp="1000" kv="50"/></actuator></mujoco>''')
        data=mujoco.MjData(model)
        follower=PosePathFollower(pose_waypoints([[0.,0.],[1.,0.],[1.,1.]],0.,0.))
        visited=[]
        for _ in range(500):
            target=follower.target(data.qpos.copy(),data.qvel.copy())
            data.ctrl[:]=absolute_base_target(data.qpos,target)
            mujoco.mj_step(model,data,50)
            visited.append(data.qpos.copy())
            if follower.finished:break
        self.assertTrue(follower.finished)
        self.assertLess(np.linalg.norm(data.qpos[:2]-[1.,1.]),.011)
        self.assertLess(abs(data.qpos[2]),.021)
        samples=np.asarray(visited)
        self.assertTrue(any(abs(p[0]-1.)<.011 and p[1]<.011 and .3<p[2]<1.2 for p in samples))
        self.assertTrue(all(abs(p[2]-math.pi/2)<.021 for p in samples if .1<p[1]<.9))


if __name__=='__main__':unittest.main()
