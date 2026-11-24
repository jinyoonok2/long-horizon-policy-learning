"""Compare existing replay states with their source; never run or modify physics."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from navigation_opening.missions import digest,save
from navigation_opening.native import angle_delta
from navigation_opening.sequences.source import read,decode


def diagnose(run,case_id,output):
    run=Path(run).resolve();output=Path(output).resolve()
    plan=json.loads((run/'plan.json').read_text())
    case=next(c for c in plan['cases'] if c['case_id']==case_id)
    demo=read(case['source'])
    folder=run/'episodes'/case_id
    result=json.loads((folder/'result.json').read_text())
    reference=json.loads((folder/'reference/result.json').read_text())
    steps=result['mission']['steps']
    offset=0
    for step in steps:
        if step['kind']=='replay_opening':break
        offset+=step['actions']
    else:raise ValueError('No opening stage to diagnose')
    count=step['actions']
    if [i for i,_ in demo.commands[:count]]!=list(range(1,count+1)):
        raise ValueError('Diagnostic requires the source contiguous-frame convention')
    samples=[]
    with h5py.File(Path(demo.row['dataset_root'])/demo.row['h5'],'r') as original, h5py.File(folder/'mission/trajectory.h5','r') as replay:
        source=original[demo.row['trajectory']]
        if not replay.attrs['complete']:raise ValueError('Cannot diagnose an incomplete recording')
        phases=np.asarray(source['obs/extra/policy_phase']).reshape(-1)
        transitions=(np.flatnonzero(np.diff(phases)!=0)+1).tolist()
        frames=sorted(set(range(min(11,count+1)))|set(range(0,count+1,10))|set(transitions)|{count})
        frames=[i for i in frames if i<=count]
        opening=[]
        for frame in range(count+1):
            node=replay[f'observations/{offset+frame:06d}/inputs']
            opening.append(float(np.asarray(node['door_state/opening_percentage']).reshape(-1)[0]))
        for frame in frames:
            node=replay[f'observations/{offset+frame:06d}/inputs']
            q=decode(source['obs/agent/qpos'][frame])
            actual={k:np.asarray(node['qpos'][k]) for k in q}
            errors={k:float(np.max(np.abs(actual[k]-q[k]))) for k in q if k!='base'}
            tcp=np.asarray(source['obs/extra/right_tcp_pose'][frame]);now=np.asarray(node['right_tcp_pose'])
            source_door=decode(source['obs/extra/door_state'][frame])
            sample=dict(source_frame=frame,replay_observation=offset+frame,source_phase=int(phases[frame]),
                source_opening_fraction=float(source_door['opening_percentage'][0]),
                replay_opening_fraction=opening[frame],
                base_position_error_m=float(np.linalg.norm(actual['base'][:2]-np.asarray(q['base'])[:2])),
                base_heading_error_rad=abs(angle_delta(actual['base'][2],q['base'][2])),
                right_tcp_position_error_m=float(np.linalg.norm(now[:3]-tcp[:3])),joint_max_errors=errors,
                source_right_gripper=q['right_gripper'],replay_right_gripper=actual['right_gripper'].tolist(),
                replay_handle_grasped=bool(np.asarray(node['task_info/handle_grasped']).reshape(-1)[0]))
            samples.append(sample)
        for frame in range(1,count+1):
            applied=replay[f'transitions/{offset+frame-1:06d}']
            if applied.attrs['stage_id']!='open_door':raise ValueError('Opening frame/stage mismatch')
            expected={k:v for k,v in demo.commands[frame-1][1].items() if k!='head'}
            if set(applied['action'])!=set(expected):raise ValueError('Applied command groups differ from source')
            for k,v in expected.items():
                if not np.array_equal(applied['action'][k][()],v):raise ValueError('Applied command differs from source')
    value=dict(case_id=case_id,house=case['source']['house'],run=str(run),
        run_plan_sha256=digest(run/'plan.json'),source_h5_sha256=case['source']['h5_sha256'],
        source_success_frame=demo.first_success_frame,opening_commands_executed=count,
        source_phase_transitions=transitions,source_start_replay_success=reference['success'],
        full_chain_success=result['full_chain_success'],
        replay_maximum_opening_fraction=max(opening),replay_final_opening_fraction=opening[-1],
        all_command_equality_verified=True,commands_verified=count,sampled_frames=len(samples),samples=samples,
        interpretation='Observed divergence does not identify its cause; source noise, initial-state projection and physics compatibility remain possible factors. No claim of continuous retained grasp.')
    output.mkdir(parents=True,exist_ok=False)
    save(output/'comparison.json',value)
    return {k:v for k,v in value.items() if k!='samples'}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--case',required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(diagnose(args.run,args.case,args.output),indent=2))
