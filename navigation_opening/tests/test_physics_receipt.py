from types import SimpleNamespace as NS
import unittest

import mujoco

from navigation_opening.sequences.physics_receipt import door_mechanics


class DoorMechanicsReceiptTests(unittest.TestCase):
    def test_physics_changes_affect_receipt_while_robot_start_and_door_pose_do_not(self):
        model=mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
            <body><joint name="door_hinge" type="hinge" stiffness="5" damping="10"/>
            <geom type="box" size=".1 .2 .3" mass="1"/></body></worldbody></mujoco>''')
        data=mujoco.MjData(model)
        task=NS(env=NS(mj_model=model),door_object=NS(joint_ids=[0]))
        original=door_mechanics(task)
        data.qpos[0]=.5
        self.assertEqual(original,door_mechanics(task))
        model.dof_damping[0]=12.
        changed=door_mechanics(task)
        self.assertNotEqual(original['sha256'],changed['sha256'])
        self.assertEqual(changed['joints'][0]['damping'],12.)


if __name__=='__main__':unittest.main()
