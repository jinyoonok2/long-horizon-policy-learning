import copy
import math
from types import SimpleNamespace as NS
import unittest

import numpy as np

from navigation_opening.sequences.reference import project_fingers
from navigation_opening.sequences.yaw import install
from navigation_opening.native import angle_delta


class ReferenceTests(unittest.TestCase):
    def test_unreachable_source_fingers_are_projected_with_coupling_and_audit(self):
        original=dict(base=[1.,2.,.3],left_gripper=[-.05849,.05849],right_gripper=[-.041,.041])
        saved=copy.deepcopy(original)
        bounds={k:[[-.05,0.],[0.,.05]] for k in ('left_gripper','right_gripper')}
        reference,changes=project_fingers(original,bounds)
        self.assertEqual(original,saved)
        self.assertEqual(reference['left_gripper'],[-.05,.05])
        self.assertEqual(reference['right_gripper'],original['right_gripper'])
        self.assertEqual(reference['base'],original['base'])
        self.assertEqual(set(changes),{'left_gripper'})
        self.assertAlmostEqual(changes['left_gripper']['maximum_adjustment_m'],.00849)

    def test_feasible_finger_reference_remains_feasible_under_actual_physics(self):
        import mujoco
        model=mujoco.MjModel.from_xml_string('''<mujoco><option timestep="0.004" gravity="0 0 0"/>
          <worldbody><body><joint name="f1" type="slide" axis="1 0 0" limited="true" range="-.05 0" damping="1"/>
          <geom type="sphere" size=".005" mass=".1" contype="0" conaffinity="0"/></body>
          <body><joint name="f2" type="slide" axis="1 0 0" limited="true" range="0 .05" damping="1"/>
          <geom type="sphere" size=".005" mass=".1" contype="0" conaffinity="0"/></body></worldbody>
          <equality><joint joint1="f1" joint2="f2" polycoef="0 -1 0 0 0"/></equality>
          <actuator><motor joint="f1" ctrllimited="true" ctrlrange="-100 100"/></actuator></mujoco>''')
        target,_=project_fingers({'left_gripper':[-.05849,.05849]},
            {'left_gripper':[[-.05,0.],[0.,.05]]})
        data=mujoco.MjData(model);data.qpos[:]=target['left_gripper']
        for _ in range(10):
            data.ctrl[0]=np.clip(2000.*(target['left_gripper'][0]-data.qpos[0])-20.*data.qvel[0],-100.,100.)
            mujoco.mj_step(model,data,25)
        self.assertLess(float(np.max(np.abs(data.qpos-target['left_gripper']))),.002)
        self.assertLess(float(np.max(np.abs(data.qvel))),.03)


class YawPhysicsTests(unittest.TestCase):
    def make(self,theta):
        import mujoco
        model=mujoco.MjModel.from_xml_string('''<mujoco><option timestep="0.002" gravity="0 0 0"/>
          <worldbody><site name="world"/><body name="base"><inertial mass="80" pos="0 0 0" diaginertia="10 10 10"/>
          <joint name="x" type="slide" axis="1 0 0"/><joint name="y" type="slide" axis="0 1 0"/>
          <joint name="theta" type="hinge" axis="0 0 1" limited="true" range="-3.14 3.14"/>
          <site name="base_site"/></body></worldbody>
          <actuator><position site="base_site" refsite="world" gear="1 0 0 0 0 0" kp="15000" kv="500"/>
          <position site="base_site" refsite="world" gear="0 1 0 0 0 0" kp="15000" kv="500"/>
          <position site="base_site" refsite="world" gear="0 0 0 0 0 1" kp="5000" kv="500" ctrllimited="true" ctrlrange="-6.28 6.28"/></actuator></mujoco>''')
        data=mujoco.MjData(model);data.qpos[2]=theta;mujoco.mj_forward(model,data)
        base=NS(_joint_ids=[0,1,2],_actuator_ids=[0,1,2])
        self.target=np.array([0.,0.,theta]);self.camera_updates=0
        def update(env):self.camera_updates+=1
        robot=NS(robot_view=NS(get_move_group=lambda name:base),
            controllers={'base':NS(compute_ctrl_inputs=lambda:self.target.copy())})
        env=NS(mj_model=model,mj_datas=[data],n_batch=1,_executor=None,object_managers=[],
               camera_manager=NS(registry=NS(update_all_cameras=update)))
        adapter=install(env,robot)
        return model,data,env,robot,adapter

    def test_both_pi_crossings_move_through_physics_without_position_jump_or_force_spike(self):
        for sign in (1.,-1.):
            with self.subTest(sign=sign):
                start=sign*math.radians(179.);goal=-start
                model,data,env,robot,adapter=self.make(start)
                self.target[2]=goal
                positions=[float(data.qpos[2])];forces=[]
                for _ in range(100):
                    before=data.qpos.copy();velocity=data.qvel.copy()
                    robot.compute_control()
                    np.testing.assert_array_equal(data.qpos,before)
                    np.testing.assert_array_equal(data.qvel,velocity)
                    env.step(5)
                    positions.append(float(data.qpos[2]));forces.append(float(data.actuator_force[2]))
                self.assertLess(abs(angle_delta(goal,data.qpos[2])),.001)
                self.assertGreater(sign*data.qpos[2],math.pi)
                self.assertLess(float(np.max(np.abs(np.diff(positions)))),.02)
                self.assertLess(float(np.max(np.abs(forces))),500.)
                self.assertEqual(adapter.simulation_steps,500)
                self.assertEqual(self.camera_updates,100)
                self.assertFalse(model.jnt_limited[2])

    def test_multiple_rotations_keep_continuous_generalized_heading(self):
        _,data,env,robot,_=self.make(math.radians(179.))
        for degrees in (-179.,-120.,-60.,0.,60.,120.,179.,-179.):
            self.target[2]=math.radians(degrees)
            for _ in range(150):robot.compute_control();env.step(5)
        self.assertGreater(data.qpos[2],2*math.pi)
        self.assertLess(abs(angle_delta(self.target[2],data.qpos[2])),.001)


if __name__=='__main__':unittest.main()
