"""Offline matched RGB-D renders; pose writes are never a live controller."""
from pathlib import Path
import base64, io
import h5py, numpy as np
from ..source_episodes import ConfigReader, ConfigRecord, plain
from .data import decode

class Reader(ConfigReader):
    def find_class(self,module,name):
        if module.startswith('lrl_molmospaces_extensions.'):return ConfigRecord
        return super().find_class(module,name)

def configuration(case, output):
    from molmo_spaces.configs.abstract_exp_config import MlSpacesExpConfig
    from molmo_spaces.configs.robot_configs import RBY1MConfig
    from molmo_spaces.configs.policy_configs import DummyPolicyConfig
    from molmo_spaces.configs.task_sampler_configs import BaseMujocoTaskSamplerConfig
    from molmo_spaces.configs.task_configs import BaseMujocoTaskConfig
    from molmo_spaces.evaluation.benchmark_schema import EpisodeSpec
    class RenderConfig(MlSpacesExpConfig):
        terminate_upon_success:bool=False
        @property
        def tag(self):return 'pap_navdp_offline_render'
    with h5py.File(case['source_h5']['path'],'r') as f:
        t=f['traj_0'];scene=decode(t['obs_scene'][()])
        source=plain(Reader(io.BytesIO(base64.b64decode(scene['frozen_config']))).load())
        initial=decode(t['obs/agent/qpos'][0])
    task=dict(source['task_config']);task.pop('task_cls',None)
    task.update(task_cls='molmo_spaces.tasks.opening_tasks.DoorOpeningTask',task_type='door_opening',viz_target_ee=False)
    camera=source['camera_config']['cameras'][0]
    if camera['name']!='head_camera':raise ValueError('Expected the recorded head camera')
    keys=('name','reference_body_names','camera_offset','lookat_offset','camera_quaternion','fov','record_depth')
    spec=EpisodeSpec.model_validate(dict(house_index=case['house'],scene_dataset='procthor-10k',data_split='train',seed=42,
        robot=dict(robot_name='rby1m',init_qpos=initial),img_resolution=[224,224],
        cameras=[dict(type='robot_mounted',**{k:camera[k] for k in keys if k in camera})],
        scene_modifications={k:task.get(k,[] if k=='removed_objects' else {}) for k in ('object_poses','added_objects','removed_objects')},
        task=task,language=dict(task_description=scene['task_description'])))
    cfg=RenderConfig(num_envs=1,task_type='door_opening',use_passive_viewer=False,viewer_cam_dict={},
        policy_dt_ms=100.,ctrl_dt_ms=20.,sim_dt_ms=4.,scene_dataset='procthor-10k',data_split='train',seed=42,
        robot_config=RBY1MConfig(),policy_config=DummyPolicyConfig(),
        task_sampler_config=BaseMujocoTaskSamplerConfig(house_inds=[case['house']],samples_per_house=1,
            task_batch_size=1,max_tasks=1,load_robot_from_file=True),
        task_config=BaseMujocoTaskConfig(task_cls=None),output_dir=Path(output))
    cfg.robot_config.action_noise_config.enabled=False
    return cfg,spec,scene

def native_sampler_type():
    # Initialize the evaluation package before its sampler. The package eagerly
    # imports its runner, which imports this same sampler; sampler-first fails
    # in a fresh process even though it works in an initialized Python session.
    from molmo_spaces.evaluation import benchmark_schema
    from molmo_spaces.tasks.json_eval_task_sampler import JsonEvalTaskSampler
    return JsonEvalTaskSampler


def frames(case, indices, output):
    JsonEvalTaskSampler=native_sampler_type()
    from molmo_spaces.env.data_views import Door
    import mujoco, cv2
    cv2.setNumThreads(1)
    cfg,spec,scene=configuration(case,output)
    sampler=JsonEvalTaskSampler(cfg,spec)
    images={};depths={}
    try:
        task=sampler.sample_task(house_index=case['house'])
        if task is None:raise RuntimeError('No recorded scene task')
        env=task.env
        doors=[]
        for name in env.object_managers[env.current_batch_index].find_door_names():
            door=Door(name,env.current_data)
            if door.njoints:
                hinge=door.get_hinge_joint_index()
                doors.append((door,hinge,float(env.mj_model.qpos0[door.get_joint_qpos_adr(hinge)])))
        target=Door(scene['target_door_name'],env.current_data)
        with h5py.File(case['source_h5']['path'],'r') as f:
            t=f['traj_0']
            for index in sorted(set(indices)):
                if not 0<=index<=case['opening']:raise ValueError('Opening frames cannot enter navigation training')
                qpos=decode(t['obs/agent/qpos'][index])
                env.robots[0].robot_view.set_qpos_dict({k:np.asarray(v,dtype=np.float64) for k,v in qpos.items()})
                for door,hinge,angle in doors:door.set_joint_position(hinge,angle)
                angle=float(decode(t['obs/extra/door_state'][index])['joint_angle'][0])
                target.set_joint_position(target.get_hinge_joint_index(),angle)
                mujoco.mj_forward(env.mj_model,env.current_data)
                env.camera_manager.registry.update_all_cameras(env)
                rgb=np.asarray(env.render_rgb_frame('head_camera'))
                depth=np.asarray(env.render_depth_frame('head_camera'),dtype=np.float32)
                if rgb.shape!=(224,224,3) or depth.shape!=(224,224):
                    raise ValueError('Rendered camera resolution differs from the declared NavDP profile')
                if not np.isfinite(depth).all():raise ValueError('Nonfinite metric depth')
                if rgb.dtype!=np.uint8 or not np.any(rgb):raise ValueError('Invalid RGB render')
                if np.mean((depth>=.1)&(depth<=5))<.01:raise ValueError('Insufficient valid metric-depth coverage')
                images[index]=np.ascontiguousarray(rgb[...,::-1]).astype(np.float32)/255.
                depth=depth.copy();depth[(depth<.1)|(depth>5)]=0
                depths[index]=depth[...,None]
        return images,depths
    finally:sampler.close()
