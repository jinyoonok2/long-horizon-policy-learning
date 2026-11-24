"""Frozen, source-only tests of recorded stationary targets; no recovery policy."""

import argparse
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from navigation_opening.missions import digest, save


def freeze(baseline, output,training_physics=False,endpoint_check=False):
    if endpoint_check and not training_physics:raise ValueError('Endpoint check requires the declared training-physics comparison')
    baseline, output = Path(baseline).resolve(), Path(output).resolve()
    previous = json.loads((baseline/'plan.json').read_text())
    target = next(c for c in previous['cases'] if c['source']['house']==55956)
    control = next(c for c in previous['cases'] if c['case_id']=='train_000')
    variants = [dict(id=f'{init}_{mode}',source=target['source'],seed=target['seed'],
                     raw_initialization=init=='raw',recorded_holds=mode=='holds')
                for init in ('raw','feasible') for mode in ('partial','holds')]
    variants.append(dict(id='control_feasible_holds',source=control['source'],seed=control['seed'],
                         raw_initialization=False,recorded_holds=True))
    if training_physics:
        variants=[dict(id='feasible_partial_training_physics',source=target['source'],seed=target['seed'],
                       raw_initialization=False,recorded_holds=False,training_door_physics=True),
                  dict(id='feasible_holds_training_physics',source=target['source'],seed=target['seed'],
                       raw_initialization=False,recorded_holds=True,training_door_physics=True),
                  dict(id='control_feasible_partial_training_physics',source=control['source'],seed=control['seed'],
                       raw_initialization=False,recorded_holds=False,training_door_physics=True)]
    if endpoint_check:
        variants=[dict(variants[-1],id='control_training_physics_endpoint_hold',endpoint_hold_steps=20)]
    output.mkdir(parents=True,exist_ok=False)
    root=Path(__file__).resolve().parents[1]
    shutil.copytree(root/'navigation_opening',output/'source/navigation_opening',
                    ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copy2(__file__,output/'source/replay_hold_audit.py')
    for name in ('MolmoBot','molmospaces'):
        (output/'source'/name).symlink_to((root/name).resolve(),target_is_directory=True)
    plan=dict(variants=variants,assets=previous['assets'],baseline_run=str(baseline),
        baseline_plan_sha256=digest(baseline/'plan.json'),upstream=previous['upstream'],
        diagnostic_only=True,navigation=False,action_noise_enabled=False,
        historical_door_joint_parameters_recovered=False,training_physics_experiment=training_physics,
        explicit_source_commands_changed=False,recorded_command_period_ms=100.,
        images_recorded=False,observation_inputs='native numeric sensors only; no learned policy',
        comparison='paired partial commands versus explicit commands plus original recorded stationary holds',
        source_sha256={str(p.relative_to(output/'source')):digest(p)
            for p in (output/'source').rglob('*') if p.is_file() and not p.is_symlink()
            and not any(x in p.parts for x in ('MolmoBot','molmospaces'))})
    save(output/'plan.json',plan);save(output/'receipt.json',dict(plan_sha256=digest(output/'plan.json')))
    (output/'logs').mkdir()
    return dict(run=str(output),variants=len(variants))


def worker(run,index):
    run=Path(run).resolve();plan=json.loads((run/'plan.json').read_text())
    if digest(run/'plan.json')!=json.loads((run/'receipt.json').read_text())['plan_sha256']:
        raise ValueError('Diagnostic plan changed')
    for name,sha in plan['source_sha256'].items():
        if digest(run/'source'/name)!=sha:raise ValueError('Frozen diagnostic code changed')
    for name,sha in plan['upstream'].items():
        if subprocess.check_output(['git','-C',str(run/'source'/name),'rev-parse','HEAD'],text=True).strip()!=sha:
            raise ValueError('Native revision changed')
    case=plan['variants'][index];folder=run/'variants'/case['id']
    folder.mkdir(parents=True,exist_ok=False);sampler=None;started=time.perf_counter()
    save(folder/'status.json',dict(state='loading_source'))
    try:
        import h5py
        import numpy as np
        from navigation_opening.sequences.source import read,decode
        from navigation_opening.source_episodes import export
        from navigation_opening.sequences import environment
        from navigation_opening.sequences.runtime import execute
        from navigation_opening.sequences.core import Step
        from navigation_opening.sequences.controls import AlignmentLimits
        from navigation_opening.sequences.reference import feasible_posture,snapshot
        from molmo_spaces.env.abstract_sensors import SensorSuite
        demo=read(case['source'],preserve_recorded_holds=case['recorded_holds'])
        episode,_=export(demo.row,plan['assets'],seed=case['seed'])
        velocities=None
        if case['raw_initialization']:
            with h5py.File(Path(demo.row['dataset_root'])/demo.row['h5'],'r') as f:
                velocities=decode(f[demo.row['trajectory']]['obs/agent/qvel'][0])
        save(folder/'command_provenance.json',demo.command_provenance)
        save(folder/'source_episode.json',episode)
        save(folder/'status.json',dict(state='loading_scene'))
        sampler,task,_=environment.load(episode,demo.config,folder/'native',
            diagnostic_source_initialization=case['raw_initialization'],diagnostic_initial_qvel=velocities,
            diagnostic_training_door_physics=case.get('training_door_physics',False))
        model=task.env.mj_model
        mechanics=[]
        for joint in task.door_object.joint_ids:
            joint=int(joint);dof=int(model.jnt_dofadr[joint]);pos=int(model.jnt_qposadr[joint])
            mechanics.append(dict(name=model.joint(joint).name,stiffness=float(model.jnt_stiffness[joint]),
                damping=float(model.dof_damping[dof]),frictionloss=float(model.dof_frictionloss[dof]),
                armature=float(model.dof_armature[dof]),range=model.jnt_range[joint].tolist(),
                reference=float(model.qpos0[pos]),spring_reference=float(model.qpos_spring[pos])))
        save(folder/'door_mechanics.json',dict(joints=mechanics,seed=case['seed'],
            profile=task.replay_initialization_audit['physics_profile'],historical_parameters_recovered=False))
        # Source-only diagnosis needs no pixels. Do not change dynamics,
        # actuators, source targets, timestamps or termination criteria.
        before=task.env.mj_datas[0].qpos.copy()
        keep={'qpos','qvel','door_state','robot_base_pose','right_tcp_pose','left_tcp_pose',
              'actions/commanded_action','actions/joint_pos','rby1_left_grasp_state','rby1_right_grasp_state'}
        task._sensor_suite=SensorSuite([s for k,s in task.sensor_suite.sensors.items() if k in keep])
        observation=task.get_observations()[0]
        if not np.array_equal(before,task.env.mj_datas[0].qpos):raise ValueError('Numeric sensor selection changed state')
        if case['raw_initialization']:
            view=task.env.robots[0].robot_view
            errors={k:float(np.max(np.abs(view.get_move_group(k).joint_pos-v))) for k,v in demo.initial_qpos.items()}
            if max(errors.values())>1e-5:raise ValueError('Raw initial robot position not restored')
            save(folder/'initialization.json',dict(audit=task.replay_initialization_audit,qpos_max_errors=errors))
        else:
            projected,_=feasible_posture(task,demo.initial_qpos);demo=replace(demo,initial_qpos=projected)
            save(folder/'status.json',dict(state='settling_reference'))
            settled=execute(task,observation,[Step('settle_reference','align',150,
                dict(goal=projected['base'],tolerances=asdict(AlignmentLimits())))],demo,folder/'settling',record=False)
            if not settled['success']:raise ValueError('Feasible reference did not settle')
            canonical,receipt=snapshot(task,projected);demo=replace(demo,initial_qpos=canonical)
            save(folder/'initialization.json',receipt);observation=task.get_observations()[0]
        save(folder/'status.json',dict(state='replaying_source_commands'))
        endpoint=case.get('endpoint_hold_steps',0)
        result=execute(task,observation,[Step('open_door','replay_opening',len(demo.commands)+endpoint+1,
                       dict(endpoint_hold_steps=endpoint))],
                       demo,folder/'opening',record=True)
        result.update(variant=case['id'],house=case['source']['house'],recorded_holds=case['recorded_holds'],
            raw_initialization=case['raw_initialization'],diagnostic_only=True,images_recorded=False,
            elapsed_worker_seconds=time.perf_counter()-started)
        save(folder/'result.json',result);save(folder/'status.json',dict(state='complete',success=result['success']))
        return dict(variant=case['id'],success=result['success'],opening_fraction=result['opening_fraction'])
    except BaseException as error:
        save(folder/'status.json',dict(state='execution_error',error_type=type(error).__name__,error=str(error)))
        raise
    finally:
        if sampler is not None:sampler.close()


def report(run):
    run=Path(run).resolve();plan=json.loads((run/'plan.json').read_text());rows=[]
    for case in plan['variants']:
        folder=run/'variants'/case['id']
        status=json.loads((folder/'status.json').read_text()) if (folder/'status.json').exists() else dict(state='pending')
        value=json.loads((folder/'result.json').read_text()) if (folder/'result.json').exists() else {}
        rows.append(dict(variant=case['id'],house=case['source']['house'],status=status,
            success=value.get('success'),opening_fraction=value.get('opening_fraction'),actions=value.get('actions')))
    save(run/'summary.json',dict(diagnostic_only=True,cases=rows))
    return rows


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('freeze');p.add_argument('--baseline',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--training-physics',action='store_true');p.add_argument('--endpoint-check',action='store_true')
    for name in ('worker','report'):
        p=sub.add_parser(name);p.add_argument('--run',type=Path,required=True)
        if name=='worker':p.add_argument('--index',type=int,required=True)
    args=parser.parse_args()
    if args.command=='freeze':value=freeze(args.baseline,args.output,args.training_physics,args.endpoint_check)
    elif args.command=='worker':value=worker(args.run,args.index)
    else:value=report(args.run)
    print(json.dumps(value,indent=2))
