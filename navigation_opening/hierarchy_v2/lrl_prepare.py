"""Import LRL's existing expert recordings into observation-only v2 decisions.

Source HDF5/video files are read-only. Outer navigate/final_align belong to
navigation. Once the opening expert starts, its approach/reach/grasp/recovery
belong to opening, including zero phase tags inserted by the legacy rerender.
These are audited teacher-state labels, not live-MolmoBot readiness trials.
"""
import argparse
from bisect import bisect_left
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import time

import h5py
import numpy as np
from PIL import Image

from ..missions import digest, save
from .data import SCHEMA, load_indices, validate_sample
from .observations import CAMERAS, JOINTS

PROFILE = 'lrl_recorded_teacher_decisions_v1'


def sha256(path):
    result=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):result.update(block)
    return result.hexdigest()


def decode(value):
    if isinstance(value,np.ndarray):value=value.tobytes()
    if isinstance(value,bytes):value=value.decode('utf-8').rstrip('\0')
    return json.loads(value)


def boundaries(scene, phases, success):
    phases=np.asarray(phases);success=np.asarray(success,dtype=bool)
    if phases.ndim!=1 or len(phases)<3 or phases.shape!=success.shape:
        raise ValueError('Misaligned phase/success arrays')
    names=scene['policy_phases']
    if not set(map(int,phases)).issubset(set(names.values())):
        raise ValueError('Unknown recorded phase ID')
    if float(scene['policy_dt_ms'])!=100. or scene['task_type']!='nav_to_door_opening':
        raise ValueError('Unexpected source task or sampling interval')
    if int(phases[0])!=names['navigate']:
        raise ValueError('Missing initial navigation')
    family={v for k,v in names.items() if k=='door_opening' or k.startswith('door_opening:')}
    opening=np.flatnonzero(np.isin(phases,list(family)))
    first=np.flatnonzero(success)
    if not len(opening) or not len(first):raise ValueError('Missing opening boundary or native success')
    opening,first=int(opening[0]),int(first[0])
    if first<=opening:
        return dict(eligible=False,reason='native_success_before_opening_handoff',opening=opening,first_success=first)
    if opening<1:raise ValueError('Opening requires preceding navigation')
    return dict(eligible=True,opening=opening,first_success=first,
        outer_alignment_frames=int(np.sum(phases[:opening]==names['final_align'])),
        opener_interpolated_nav_tags=int(np.sum(phases[opening:first+1]==names['navigate'])),
        teacher_navigation_succeeded=scene.get('navigation_succeeded'),
        handoff_basis='first observed opening-expert state after its handoff; no stationary-hold or live opener trial')


def decision_specs(length, opening, first_success, cadence=5):
    if not 0<opening<first_success<length:raise ValueError('Invalid decision boundaries')
    schedule=[(i,'navigate' if i==0 else 'continue') for i in range(0,opening,cadence)]
    schedule.append((opening,'open'))
    schedule.extend((i,'continue') for i in range(opening+cadence,first_success,cadence))
    schedule.append((first_success,'finish'))
    candidates={i:(target,'cadence' if i%cadence==0 else 'exact_boundary') for i,target in schedule}
    for boundary in (opening,first_success):
        for i in (boundary-2,boundary-1):
            if 0<i<first_success and i!=opening:candidates.setdefault(i,('continue','boundary_negative'))
    times=[i for i,_ in schedule]
    commands=[dict(action_count=i,command=c) for i,c in schedule]
    return [dict(observation=i,target=target,sample_origin=origin,
        current_skill='idle' if i==0 else 'open' if i>opening else 'navigate',
        skill_action_count=i-opening if i>opening else i,
        recent_commands=commands[max(0,bisect_left(times,i)-8):bisect_left(times,i)])
        for i,(target,origin) in sorted(candidates.items())]


def asset(path):
    path=Path(path).resolve();before=path.stat();checksum=sha256(path);after=path.stat()
    if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
        raise ValueError('Source changed while hashing: '+str(path))
    return dict(path=str(path),bytes=after.st_size,mtime_ns=after.st_mtime_ns,sha256=checksum)


def scan_clip(clip,source_root):
    source_root=Path(source_root)
    path=source_root/clip['h5']
    partition={'train':'train','val':'development'}[clip['split']]
    if path.parent.name!=clip['house'] or path.parent.parent.name!=clip['split']:
        raise ValueError('Source house/split path mismatch')
    with h5py.File(path,'r') as data:
        if 'valid_traj_mask' in data and not np.asarray(data['valid_traj_mask']).all():
            raise ValueError('Invalid source trajectory')
        if [k for k in data if k.startswith('traj_')]!=['traj_0']:
            raise ValueError('Expected one explicitly selected trajectory per file')
        t=data['traj_0'];scene=decode(t['obs_scene'][()])
        phases=t['obs/extra/policy_phase'][:];success=t['success'][:]
        facts=boundaries(scene,phases,success)
        if len(t['obs/agent/qpos'])!=len(phases) or len(t['actions/commanded_action'])!=len(phases):
            raise ValueError('Source observation/action padding changed')
        scene_sha=hashlib.sha256(json.dumps(scene,sort_keys=True).encode()).hexdigest()
    return dict(case_id='lrl_'+clip['number'],number=clip['number'],house=int(clip['house'].split('_')[1]),
        partition=partition,instruction=scene['task_description'],frames=len(phases),
        source_h5=asset(path),source_videos={cam:asset(source_root/clip['videos'][cam]) for cam in CAMERAS},
        source_scene_sha256=scene_sha,source_selected_label=clip['label'],**facts)


def freeze(source_root,corpus,output,workers=8):
    source_root=Path(source_root).resolve();corpus=Path(corpus).resolve();output=Path(output).resolve()
    if corpus.exists() or output.exists():raise FileExistsError('Preserve earlier corpus/export attempts')
    selection=source_root/'selection_manifest.json';split=source_root/'house/split_manifest.json'
    selected=json.loads(selection.read_text());original=json.loads(split.read_text())
    if original['mode']!='house' or original['overlapping_houses']:
        raise ValueError('Use the disjoint house split')
    if selected['trajectories']!=601 or original['counts']!={'train':432,'val':169,'total':601}:
        raise ValueError('Unexpected LRL source population')
    with ProcessPoolExecutor(max_workers=workers) as pool:
        cases=list(pool.map(scan_clip,selected['clips'],[str(source_root)]*601))
    if len({c['case_id'] for c in cases})!=601:raise ValueError('Duplicate source identities')
    train_houses={c['house'] for c in cases if c['partition']=='train'}
    dev_houses={c['house'] for c in cases if c['partition']=='development'}
    if train_houses & dev_houses:raise ValueError('House leakage')
    corpus.mkdir(parents=True);(corpus/'house').symlink_to(source_root/'house',target_is_directory=True)
    source=dict(schema='lrl601_read_only_source_v1',source_root=str(source_root),source_project='LRL',
        selection_manifest=str(selection),selection_sha256=digest(selection),
        original_split=str(split),original_split_sha256=digest(split),cases=cases,
        source_recordings=601,source_partition_recordings=dict(Counter(c['partition'] for c in cases)),
        source_open_mode='read_only',raw_recordings_copied=False,source_files_modified=False,
        origin='LRL-generated MolmoSpaces A* and cuRobo expert; speed-matched rerender',
        official_molmobot_demonstration_replay=False,house_assignment_preserved=True)
    save(corpus/'source_manifest.json',source)
    eligible=[c for c in cases if c['eligible']];excluded=[c for c in cases if not c['eligible']]
    value=dict(schema=SCHEMA,profile=PROFILE,source_kind='lrl601_expert_recordings',cases=eligible,
        excluded_cases=excluded,source_corpus_manifest=str(corpus/'source_manifest.json'),
        source_corpus_manifest_sha256=digest(corpus/'source_manifest.json'),
        original_source_recordings=601,expected_selected_recordings=len(eligible),
        selected_partition_recordings=dict(Counter(c['partition'] for c in eligible)),
        original_house_split_preserved=True,official_val_used=False,
        lrl_validation_previously_used=True,successful_only=True,
        case_selection='all_LRL_successes_with_valid_navigation_to_opening_boundary',
        cadence=5,history_offsets=[20,10,0],image_max_side=640,jpeg_quality=90,
        label_scope='audited recorded expert handoff imitation; live MolmoBot transfer unvalidated',
        final_alignment_owner='navigate',opening_internal_approach_owner='open',
        phase_reentry_policy='opening remains active across legacy interpolated zero phase tags',
        finish_rule='first recorded native opening success; no post-success frames',
        stationary_handoff_hold_validated=False,live_molmobot_readiness_validated=False)
    output.mkdir(parents=True);save(output/'split.json',value)
    save(output/'receipt.json',dict(split_sha256=digest(output/'split.json')))
    save(output/'status.json',dict(state='frozen',source_recordings=601,selected=len(eligible),excluded=len(excluded)))
    return value


def verify_asset(info,checksum=True):
    path=Path(info['path']);stat=path.stat()
    if (stat.st_size,stat.st_mtime_ns)!=(info['bytes'],info['mtime_ns']):
        raise ValueError('Frozen source changed: '+str(path))
    if checksum and sha256(path)!=info['sha256']:raise ValueError('Source checksum changed: '+str(path))


def extract_video(info,indices,frames,output,case_id,camera,max_side=640,quality=90):
    import cv2
    cv2.setNumThreads(1)
    requested=set(indices)
    if not requested or min(requested)<0 or max(requested)>=frames:raise ValueError('Invalid requested video frame')
    params=[cv2.CAP_PROP_N_THREADS,1] if hasattr(cv2,'CAP_PROP_N_THREADS') else []
    capture=cv2.VideoCapture(info['path'],cv2.CAP_FFMPEG,params)
    if not capture.isOpened():raise ValueError('Cannot open video: '+info['path'])
    if int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT)))!=frames or abs(capture.get(cv2.CAP_PROP_FPS)-10)>0.01:
        capture.release();raise ValueError('Video/HDF5 count or sampling-rate mismatch')
    images={};directory=Path(output)/'images'/case_id;directory.mkdir(parents=True,exist_ok=True)
    try:
        for i in range(max(requested)+1):
            if not capture.grab():raise ValueError('Video ended before its declared frame count')
            if i not in requested:continue
            ok,frame=capture.retrieve()
            if not ok:raise ValueError('Video frame decode failed')
            image=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
            image.thumbnail((max_side,max_side),Image.Resampling.LANCZOS)
            relative=f'images/{case_id}/{i:06d}_{camera}.jpg';path=Path(output)/relative
            image.save(path,format='JPEG',quality=quality,subsampling=0)
            images[relative]=dict(sha256=sha256(path),size=path.stat().st_size,
                                  source_frame=i,camera=camera,width=image.width,height=image.height)
    finally:capture.release()
    return images


def export_episode(case,output,config):
    output=Path(output)
    verify_asset(case['source_h5'])
    for info in case['source_videos'].values():verify_asset(info)
    with h5py.File(case['source_h5']['path'],'r') as source:
        t=source['traj_0'];scene=decode(t['obs_scene'][()]);phases=t['obs/extra/policy_phase'][:];success=t['success'][:]
        if hashlib.sha256(json.dumps(scene,sort_keys=True).encode()).hexdigest()!=case['source_scene_sha256']:
            raise ValueError('Source scene identity changed')
        if boundaries(scene,phases,success)!= {k:case[k] for k in boundaries(scene,phases,success)}:
            raise ValueError('Source handoff audit changed')
        specs=decision_specs(len(phases),case['opening'],case['first_success'],config['cadence'])
        requested={cam:set() for cam in CAMERAS}
        for spec in specs:
            i=spec['observation']
            requested['head_camera'].update(max(0,i-offset) for offset in config['history_offsets'])
            for cam in CAMERAS[1:]:requested[cam].add(i)
        joint_rows={}
        for i in requested['head_camera']:
            qpos=decode(t['obs/agent/qpos'][i]);joints={}
            for name in JOINTS:
                values=np.asarray(qpos[name],dtype=float)
                if values.ndim!=1 or not np.isfinite(values).all():raise ValueError('Invalid observed joints')
                joints[name]=values.tolist()
            joint_rows[i]=joints
    images={}
    for cam in CAMERAS:
        images.update(extract_video(case['source_videos'][cam],requested[cam],case['frames'],output,
                                   case['case_id'],cam,config['image_max_side'],config['jpeg_quality']))
    rows=[]
    for spec in specs:
        i=spec['observation'];history=[]
        for j in sorted({max(0,i-offset) for offset in config['history_offsets']}):
            cameras={cam:f'images/{case["case_id"]}/{j:06d}_{cam}.jpg' for cam in (CAMERAS if j==i else CAMERAS[:1])}
            if not all(path in images for path in cameras.values()):raise ValueError('Missing prepared image')
            history.append(dict(action_count=j,cameras=cameras,joints=joint_rows[j]))
        packet=dict(schema=SCHEMA,instruction=case['instruction'],target_description='the visible door referenced by the instruction',
            current_skill=spec['current_skill'],action_count=i,skill_action_count=spec['skill_action_count'],
            recent_commands=spec['recent_commands'],observation_history=history)
        row=dict(schema=SCHEMA,partition=case['partition'],house=case['house'],case_id=case['case_id'],
            observation=i,label_status='validated',label_source='simulator_training_label',label_profile=PROFILE,
            target=dict(command=spec['target']),inputs=packet,
            provenance=dict(sample_origin=spec['sample_origin'],source_project='LRL',
                handoff_basis=case['handoff_basis'],teacher_navigation_succeeded=case['teacher_navigation_succeeded'],
                outer_alignment_owner='navigate',opener_internal_approach_owner='open',
                live_molmobot_readiness_validated=False,stationary_handoff_hold_validated=False,
                commands_reconstructed=True,success_used_only_as_training_target=True))
        validate_sample(row);rows.append(row)
    for info in [case['source_h5'],*case['source_videos'].values()]:verify_asset(info,checksum=False)
    shard=output/'shards'/(case['case_id']+'.jsonl');shard.parent.mkdir(exist_ok=True)
    shard.write_text(''.join(json.dumps(row,allow_nan=False)+'\n' for row in rows))
    image_index=shard.with_suffix('.images.json');save(image_index,images)
    return dict(case_id=case['case_id'],house=case['house'],partition=case['partition'],success=True,
        samples=len(rows),labels=dict(Counter(r['target']['command'] for r in rows)),
        index=str(shard.relative_to(output)),image_index=str(image_index.relative_to(output)),
        images=len(images),image_bytes=sum(x['size'] for x in images.values()),
        source_recording=case['source_h5']['path'],source_h5_sha256=case['source_h5']['sha256'],
        opening=case['opening'],first_success=case['first_success'],source_project='LRL')


def materialize(output,workers=8):
    output=Path(output).resolve();plan=json.loads((output/'split.json').read_text())
    if plan['profile']!=PROFILE or digest(output/'split.json')!=json.loads((output/'receipt.json').read_text())['split_sha256']:
        raise ValueError('Frozen LRL export changed')
    if digest(plan['source_corpus_manifest'])!=plan['source_corpus_manifest_sha256']:
        raise ValueError('Imported source manifest changed')
    if (output/'dataset.json').exists():raise FileExistsError('Preserve completed exports')
    save(output/'status.json',dict(state='materializing',workers=workers));began=time.perf_counter();reports=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(export_episode,case,output,plan) for case in plan['cases']]
        for future in as_completed(futures):
            reports.append(future.result())
            status=dict(state='materializing',cases_finished=len(reports),cases_total=len(futures),elapsed_seconds=time.perf_counter()-began)
            save(output/'status.json',status);print(json.dumps(status),flush=True)
    reports.sort(key=lambda r:r['case_id'])
    if len(reports)!=plan['expected_selected_recordings']:raise ValueError('Incomplete selected population')
    for partition in ('train','development'):
        with (output/(partition+'.jsonl')).open('x') as stream:
            for report in reports:
                if report['partition']==partition:stream.write((output/report['index']).read_text())
    train,dev=load_indices(output/'train.jsonl',output/'development.jsonl')
    for rows in (train,dev):
        if not {'navigate','continue','open','finish'}.issubset({r['target']['command'] for r in rows}):
            raise ValueError('Missing required control labels')
    images={}
    for report in reports:images.update(json.loads((output/report['image_index']).read_text()))
    save(output/'image_manifest.json',images)
    value=dict(schema=SCHEMA,profile=PROFILE,split_sha256=digest(output/'split.json'),episodes=reports,
        source_corpus_manifest=plan['source_corpus_manifest'],source_corpus_manifest_sha256=plan['source_corpus_manifest_sha256'],
        completed_recordings=len(reports),successful_recordings=len(reports),successful_only=True,
        original_source_recordings=601,excluded_source_recordings=plan['excluded_cases'],
        partition_recordings={p:sum(r['partition']==p for r in reports) for p in ('train','development')},
        samples=dict(train=len(train),development=len(dev)),
        labels={p:dict(Counter(r['target']['command'] for r in rows)) for p,rows in [('train',train),('development',dev)]},
        houses={p:sorted({r['house'] for r in rows}) for p,rows in [('train',train),('development',dev)]},
        files_sha256={name:digest(output/name) for name in ['train.jsonl','development.jsonl','image_manifest.json']},
        prepared_images=len(images),prepared_image_bytes=sum(x['size'] for x in images.values()),
        label_scope=plan['label_scope'],final_alignment_owner='navigate',opening_internal_approach_owner='open',
        lrl_validation_previously_used=True,official_val_used=False,phase_and_success_hidden_from_inputs=True,
        live_molmobot_readiness_validated=False,stationary_handoff_hold_validated=False,
        simulator_rollouts_executed=False,post_success_observations_used=False)
    save(output/'dataset.json',value)
    save(output/'status.json',dict(state='ready',samples=value['samples'],partition_recordings=value['partition_recordings']))
    return value


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=8);args=parser.parse_args()
    try:result=materialize(args.dataset,args.workers)
    except Exception as error:
        save(args.dataset/'status.json',dict(state='error',error_type=type(error).__name__,error=str(error)))
        raise
    print(json.dumps(dict(state='ready',samples=result['samples'],episodes=result['partition_recordings'])),flush=True)


if __name__=='__main__':main()
