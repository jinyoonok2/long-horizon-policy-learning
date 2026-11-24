"""Bounded source-only replay comparisons; never change production run artifacts."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import h5py
import numpy as np

from navigation_opening.missions import digest,save


def freeze(baseline,output):
    baseline=Path(baseline).resolve();output=Path(output).resolve()
    previous=json.loads((baseline/'plan.json').read_text())
    source=next(c for c in previous['cases'] if c['source']['house']==55956)
    output.mkdir(parents=True,exist_ok=False)
    root=Path(__file__).resolve().parents[1]
    shutil.copytree(root/'navigation_opening',output/'source/navigation_opening',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copy2(__file__,output/'source/replay_initialization_audit.py')
    for name in ('MolmoBot','molmospaces'):
        (output/'source'/name).symlink_to((root/name).resolve(),target_is_directory=True)
    plan=dict(source_case=source,assets=previous['assets'],baseline_run=str(baseline),
        baseline_plan_sha256=digest(baseline/'plan.json'),upstream=previous['upstream'],
        variants=['raw_source_native_yaw','raw_source_periodic_yaw'],seed=source['seed'],
        diagnostic_only=True,navigation=False,opening_commands_changed=False,action_noise_enabled=False,
        initialization='raw recorded robot qpos and qvel; no finger projection or settling; no state writes after initialization',
        scope='test native versus periodic yaw under source initialization; compare with existing feasible-reference replay. Not exact historical simulator-state restoration.',
        source_sha256={str(p.relative_to(output/'source')):digest(p) for p in (output/'source').rglob('*') if p.is_file() and not any(x in p.parts for x in ('MolmoBot','molmospaces'))})
    save(output/'plan.json',plan);save(output/'receipt.json',dict(plan_sha256=digest(output/'plan.json')))
    (output/'logs').mkdir()
    print(json.dumps(dict(run=str(output),variants=plan['variants'])))


def worker(run,index):
    run=Path(run).resolve();plan=json.loads((run/'plan.json').read_text())
    if digest(run/'plan.json')!=json.loads((run/'receipt.json').read_text())['plan_sha256']:raise ValueError('Audit plan changed')
    for name,sha in plan['source_sha256'].items():
        if digest(run/'source'/name)!=sha:raise ValueError('Frozen audit code changed')
    for name,sha in plan['upstream'].items():
        if subprocess.check_output(['git','-C',str(run/'source'/name),'rev-parse','HEAD'],text=True).strip()!=sha:raise ValueError('Native revision changed')
    variant=plan['variants'][index];folder=run/'variants'/variant
    folder.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter();sampler=None
    save(folder/'status.json',dict(state='initializing',slurm_job_id=os.environ.get('SLURM_JOB_ID')))
    try:
        from navigation_opening.native import select_allocated_egl_device
        from navigation_opening.sequences.source import read,decode
        from navigation_opening.source_episodes import export
        from navigation_opening.sequences import environment
        from navigation_opening.sequences.runtime import execute
        from navigation_opening.sequences.core import Step
        device=select_allocated_egl_device()
        demo=read(plan['source_case']['source'])
        with h5py.File(Path(demo.row['dataset_root'])/demo.row['h5'],'r') as saved:
            velocities=decode(saved[demo.row['trajectory']]['obs/agent/qvel'][0])
        episode,scene=export(demo.row,plan['assets'],seed=plan['seed'])
        save(folder/'source_episode.json',episode);save(folder/'scene.json',scene)
        sampler,task,observation=environment.load(episode,demo.config,folder/'native',
            diagnostic_source_initialization=True,diagnostic_native_yaw=(index==0),diagnostic_initial_qvel=velocities)
        view=task.env.robots[0].robot_view
        qpos_errors={k:float(np.max(np.abs(view.get_move_group(k).joint_pos-v))) for k,v in demo.initial_qpos.items()}
        qvel_errors={k:float(np.max(np.abs(view.get_move_group(k).joint_vel-v))) for k,v in velocities.items()}
        if max(qpos_errors.values())>1e-5 or max(qvel_errors.values())>1e-8:raise ValueError('Raw initial posture/velocity not restored')
        save(folder/'initialization.json',dict(audit=task.replay_initialization_audit,qpos_max_errors=qpos_errors,qvel_max_errors=qvel_errors))
        save(folder/'status.json',dict(state='replaying_source_commands'))
        result=execute(task,observation,[Step('open_door','replay_opening',len(demo.commands)+1)],demo,folder/'opening',record=True)
        result.update(variant=variant,elapsed_worker_seconds=time.perf_counter()-start,device=device,
            raw_source_initialization=True,initial_velocities_restored=True,diagnostic_only=True)
        save(folder/'result.json',result);save(folder/'status.json',dict(state='complete',success=result['success']))
        print(json.dumps(dict(variant=variant,success=result['success'],opening_fraction=result['opening_fraction'])))
    except BaseException as error:
        save(folder/'status.json',dict(state='execution_error',error_type=type(error).__name__,error=str(error)))
        raise
    finally:
        if sampler is not None:sampler.close()


def report(run):
    run=Path(run).resolve();plan=json.loads((run/'plan.json').read_text())
    rows=[]
    for name in plan['variants']:
        folder=run/'variants'/name
        status=json.loads((folder/'status.json').read_text()) if (folder/'status.json').exists() else {'state':'pending'}
        value=json.loads((folder/'result.json').read_text()) if (folder/'result.json').exists() else {}
        rows.append(dict(variant=name,status=status,success=value.get('success'),opening_fraction=value.get('opening_fraction'),actions=value.get('actions')))
    save(run/'summary.json',dict(diagnostic_only=True,variants=rows))
    print(json.dumps(rows,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('freeze');p.add_argument('--baseline',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    for name in ('worker','report'):
        p=sub.add_parser(name);p.add_argument('--run',type=Path,required=True)
        if name=='worker':p.add_argument('--index',type=int,required=True)
    args=parser.parse_args()
    if args.command=='freeze':freeze(args.baseline,args.output)
    elif args.command=='worker':worker(args.run,args.index)
    else:report(args.run)
