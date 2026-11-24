from dataclasses import replace
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest

import networkx as nx
import numpy as np

from navigation_opening.start_sampling import (SamplingLimits, block_boxes, choose,
                                             collision_probe, path_length, live_door_boxes)
from navigation_opening.start_sampling import route_record
from navigation_opening.missions import digest, load, prepare, save
from navigation_opening.native import AStarExecutor
from navigation_opening.tests.test_missions import native_episode


class GridPlanner:
    def __init__(self, shape=(12,12)):
        self.config=NS(agent_radius=0.)
        self._downscaled_grid=np.ones(shape,dtype=bool)
        self._graph=None;self._dt=None
        self.grid_spacing=1.;self.downscale=1
        self.map=NS(pos_px_to_m=lambda points:np.c_[np.asarray(points)[:,1],np.asarray(points)[:,0],np.zeros(len(points))])
    @property
    def downscaled_grid(self):return self._downscaled_grid
    @property
    def graph(self):
        if self._graph is None:
            graph=nx.grid_2d_graph(*self._downscaled_grid.shape)
            self._graph=graph.subgraph([p for p in graph if self._downscaled_grid[p]]).copy()
        return self._graph
    def discretize_location(self, point):return np.floor([point[1],point[0]]).astype(int)
    def _compute_plan(self,start,goal):
        points=nx.shortest_path(self.graph,start,goal)
        return np.asarray(points)[:,::-1].astype(float)


class StartSamplingTests(unittest.TestCase):
    def test_angle_normalization_cannot_make_route_differ_from_its_mission(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);source=root/'source.json';episode=native_episode()
            episode['task']['robot_base_pose'][0]=4.;source.write_text(json.dumps(episode))
            yaw=0.9272952180016122
            case=prepare(source,root/'mission',[0.,0.,yaw])
            self.assertNotEqual(yaw,case['navigation_start'][2])
            choice=dict(navigation_start=[0.,0.,yaw],waypoints=[[0.,0.],[4.,0.]],path_length_m=4.)
            route=route_record(source,'door_a',choice,case,SamplingLimits())
            save(root/'mission/route.json',route)
            case['navigation_plan']=dict(path='route.json',sha256=digest(root/'mission/route.json'))
            save(root/'mission/case.json',case)
            load(root/'mission/case.json')

    def test_farther_route_is_deterministic_and_uses_full_path_distance(self):
        planner=GridPlanner();limits=SamplingLimits(minimum_path_m=3.,maximum_path_m=5.)
        poses=[]
        first,audit=choose(planner,[1.,1.,0.],lambda p:poses.append(p) or True,seed=7,limits=limits)
        second,_=choose(planner,[1.,1.,0.],lambda p:True,seed=7,limits=limits)
        self.assertEqual(first,second)
        self.assertGreaterEqual(first['path_length_m'],3.)
        self.assertLessEqual(first['path_length_m'],5.)
        self.assertAlmostEqual(first['path_length_m'],path_length(first['waypoints']))
        self.assertGreaterEqual(first['straight_line_m'],2.)
        self.assertGreater(len(poses),50)
        self.assertEqual(audit['state'],'geometry_checked')

    def test_closed_door_barrier_prevents_sampling_from_other_side(self):
        planner=GridPlanner((3,7))
        self.assertTrue(nx.has_path(planner.graph,(1,0),(1,6)))
        block_boxes(planner,[dict(minimum_xy=[3.,1.],maximum_xy=[3.01,1.01])])
        self.assertFalse(nx.has_path(planner.graph,(1,0),(1,6)))
        choice,audit=choose(planner,[0.,1.,0.],lambda p:True,limits=SamplingLimits(minimum_path_m=3.))
        self.assertIsNone(choice)
        self.assertEqual(audit['reason'],'insufficient_reachable_distance')

    def test_colliding_candidates_are_rejected_without_relaxing_constraints(self):
        limits=SamplingLimits(maximum_candidates=4)
        choice,audit=choose(GridPlanner(),[1.,1.,0.],lambda p:False,limits=limits)
        self.assertIsNone(choice)
        self.assertEqual(audit['reason'],'candidate_budget_exhausted')
        self.assertLessEqual(len(audit['candidates']),4)
        self.assertTrue(all(c['state']=='rejected' for c in audit['candidates']))
        choice,audit=choose(GridPlanner((2,2)),[0.,0.,0.],lambda p:True,limits=SamplingLimits(minimum_path_m=3.))
        self.assertIsNone(choice)

    def test_frozen_route_is_checked_and_executor_aligns_before_translating(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);source=root/'source.json';episode=native_episode()
            episode['task']['robot_base_pose'][0]=4.;source.write_text(json.dumps(episode))
            case=prepare(source,root/'mission',[0.,0.,math.pi/2])
            route=dict(source_sha256=digest(source),target=case['target'],navigation_start=case['navigation_start'],
                       approach_pose=case['approach_pose'],navigation_heading_mode='align_before_translation',
                       waypoints=[[0.,0.],[4.,0.]],path_length_m=4.,limits=dict(minimum_path_m=3.,maximum_path_m=8.))
            save(root/'mission/route.json',route)
            case['navigation_plan']=dict(path='route.json',sha256=digest(root/'mission/route.json'))
            save(root/'mission/case.json',case);load(root/'mission/case.json')
            route['path_length_m']=5.;save(root/'mission/route.json',route)
            with self.assertRaisesRegex(ValueError,'route changed'):load(root/'mission/case.json')
        pose=np.eye(4);pose[:2,:2]=[[0.,-1.],[1.,0.]]
        task=NS(env=NS(robots=[NS(robot_view=NS(base=NS(pose=pose)))]))
        executor=AStarExecutor(task,'door_a',[4.,0.,0.],planned_path=[[0.,0.],[4.,0.]],align_before_translation=True)
        executor.activate('door_a')
        np.testing.assert_allclose(executor.action({})['base'],[0.,0.,-.1])
        pose[:2,:2]=np.eye(2)
        np.testing.assert_allclose(executor.action({})['base'],[.05,0.,0.])

    def test_native_contact_probe_restores_integration_state(self):
        import mujoco
        model=mujoco.MjModel.from_xml_string('''<mujoco><option gravity="0 0 0"/>
          <worldbody><body pos="0 0 .3"><joint name="x" type="slide" axis="1 0 0"/>
          <joint name="y" type="slide" axis="0 1 0"/>
          <geom type="box" size=".15 .15 .15" mass="1"/></body>
          <geom type="box" pos="1 0 .3" size=".2 .2 .2"/></worldbody></mujoco>''')
        data=mujoco.MjData(model);mujoco.mj_forward(model,data)
        view=NS(base=NS(pose=np.eye(4)))
        def collision(view,pose):
            data.qpos[:]=pose[:2,3];data.time+=1.;data.qvel[:]=4.
            mujoco.mj_forward(model,data)
            return data.ncon>0
        task=NS(env=NS(mj_model=model,mj_datas=[data],robots=[NS(robot_view=view)],
                       check_if_robot_collision_at_base_pose=collision))
        probe=collision_probe(task)
        self.assertTrue(probe([0.,0.,0.]))
        self.assertFalse(probe([1.,0.,0.]))
        np.testing.assert_array_equal(data.qpos,[0.,0.]);np.testing.assert_array_equal(data.qvel,[0.,0.])
        self.assertEqual(data.time,0.)

    def test_target_leaf_is_recognized_inside_parent_door_frame(self):
        import mujoco
        model=mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
          <body name="doorway_frame"><body name="doorway_leaf" pos="0 0 .8">
          <joint type="hinge" axis="0 0 1"/>
          <geom name="door_collision" type="box" size=".03 .4 .8" mass="1"/>
          </body></body></worldbody></mujoco>''')
        data=mujoco.MjData(model);mujoco.mj_forward(model,data)
        task=NS(env=NS(mj_model=model,mj_datas=[data]),
                config=NS(task_config=NS(door_body_name='doorway_leaf')))
        boxes=live_door_boxes(task)
        self.assertTrue(any(b['target_door'] for b in boxes))
        self.assertEqual(boxes[0]['body'],'doorway_frame')


if __name__=='__main__':unittest.main()
