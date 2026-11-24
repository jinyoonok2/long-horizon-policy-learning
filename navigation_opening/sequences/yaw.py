"""Periodic site-actuator yaw control without writing generalized coordinates.

MuJoCo's site-angle actuator length wraps at pi. A fixed position target held
across that seam produces a large error. Recompute its equivalent servo input
at every simulation substep, using the shortest physical heading error.
"""

import numpy as np

from ..native import angle_delta


class PeriodicYaw:
    def __init__(self, env, robot):
        import mujoco
        if env.n_batch != 1 or getattr(env,"_executor",None) is not None:
            raise ValueError("Periodic yaw adapter requires one synchronous native environment")
        self.env,self.robot=env,robot
        self.model,self.data=env.mj_model,env.mj_datas[0]
        base=robot.robot_view.get_move_group("base")
        if len(base._joint_ids)!=3 or len(base._actuator_ids)!=3:
            raise ValueError("Expected native three-coordinate holonomic base")
        self.joint=base._joint_ids[2]
        self.acts=np.asarray(base._actuator_ids,dtype=int)
        self.act=int(self.acts[2])
        self.address=int(self.model.jnt_qposadr[self.joint])
        if (self.model.jnt_type[self.joint]!=mujoco.mjtJoint.mjJNT_HINGE
            or self.model.actuator_trntype[self.act]!=mujoco.mjtTrn.mjTRN_SITE
            or not np.allclose(self.model.jnt_axis[self.joint],[0.,0.,1.])
            or not np.allclose(self.model.actuator_gear[self.act],[0.,0.,0.,0.,0.,1.])):
            raise ValueError("Unsupported yaw actuator transmission")
        if self.model.opt.integrator==mujoco.mjtIntegrator.mjINT_RK4:
            raise ValueError("RK4's internal stages require a separate periodic-yaw integration adapter")
        # Validate the actual compiled transmission on a separate MjData. The
        # live robot is never moved for these analytic-model checks.
        probe=mujoco.MjData(self.model)
        probe.qpos[:]=self.data.qpos
        probe.qpos[self.address]=0.
        mujoco.mj_forward(self.model,probe)
        self.offset=float(probe.actuator_length[self.act])
        errors=[]
        for theta in (-6.1,-3.2,-3.1,-1.,0.,1.,3.1,3.2,6.1):
            probe.qpos[self.address]=theta
            mujoco.mj_forward(self.model,probe)
            errors.append(abs(float(probe.actuator_length[self.act])-angle_delta(theta+self.offset,0.)))
        if max(errors)>1e-7:
            raise ValueError("Compiled site actuator is not a planar periodic yaw transmission")
        self.original_limited=bool(self.model.jnt_limited[self.joint])
        # Mobile-base heading is periodic, rather than a mechanical joint with
        # a +/- pi end stop. This model change happens before episode reset and
        # is declared for both reference replay and the continuous mission.
        self.model.jnt_limited[self.joint]=False
        self.target=float(self.data.qpos[self.address])
        self.simulation_steps=0
        self.receipt=dict(adapter="periodic_site_yaw_per_simulation_step_v1",
            joint_name=self.model.joint(self.joint).name,
            original_joint_limited=self.original_limited,joint_limited=False,
            original_joint_range=self.model.jnt_range[self.joint].tolist(),
            actuator_control_range=self.model.actuator_ctrlrange[self.act].tolist(),
            transmission_offset_rad=self.offset,maximum_transmission_check_error=max(errors),
            direct_qpos_writes=False,raw_recorded_commands_modified=False)

    def update_yaw(self):
        current=float(self.data.qpos[self.address])
        length=angle_delta(current+self.offset,0.)
        control=length+angle_delta(self.target,current)
        if self.model.actuator_ctrllimited[self.act]:
            control=float(np.clip(control,*self.model.actuator_ctrlrange[self.act]))
        self.data.ctrl[self.act]=control

    def compute_control(self):
        for name,controller in self.robot.controllers.items():
            values=np.asarray(controller.compute_ctrl_inputs(),dtype=float)
            if name=="base":
                if values.shape!=(3,) or not np.isfinite(values).all():
                    raise ValueError("Invalid native absolute base target")
                self.data.ctrl[self.acts[:2]]=values[:2]
                self.target=float(values[2])
                self.update_yaw()
            else:
                self.robot.robot_view.get_move_group(name).ctrl=values

    def step(self,n_steps=1):
        import mujoco
        if type(n_steps) is not int or n_steps<1:
            raise ValueError("Positive simulation substep count required")
        for _ in range(n_steps):
            self.update_yaw()
            mujoco.mj_step(self.model,self.data)
            self.simulation_steps+=1
        # Match native CPUMujocoEnv.step cache/camera update cadence: once per
        # control-period call, not once per added Python simulation substep.
        for manager in self.env.object_managers:
            manager.invalidate_data_cache()
        self.env.camera_manager.registry.update_all_cameras(self.env)


def install(env,robot):
    adapter=PeriodicYaw(env,robot)
    robot.compute_control=adapter.compute_control
    env.step=adapter.step
    return adapter
