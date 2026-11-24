"""Record the actual compiled target-door mechanics independently of poses."""

import hashlib
import json


def door_mechanics(task):
    model=task.env.mj_model
    joints=[]
    for joint in task.door_object.joint_ids:
        joint=int(joint);dof=int(model.jnt_dofadr[joint]);pos=int(model.jnt_qposadr[joint])
        joints.append(dict(name=model.joint(joint).name,stiffness=float(model.jnt_stiffness[joint]),
            damping=float(model.dof_damping[dof]),frictionloss=float(model.dof_frictionloss[dof]),
            armature=float(model.dof_armature[dof]),limited=bool(model.jnt_limited[joint]),
            range=model.jnt_range[joint].tolist(),reference=float(model.qpos0[pos]),
            spring_reference=float(model.qpos_spring[pos])))
    value=dict(joints=joints,simulation_timestep_s=float(model.opt.timestep))
    value['sha256']=hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return value
