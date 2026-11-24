"""Freeze house splits, then materialize compact, independently hashed VLM inputs."""
import argparse
from collections import Counter
import hashlib
import io
import json
import shutil
from pathlib import Path
import time

import h5py
import numpy as np
from PIL import Image
from ..missions import digest,save
from ..sequences.pilot import load
from .observations import CAMERAS,JOINTS
from .phase_prompt import PHASES,instruction as normalize_instruction


def split_cases(cases, *, seed=20261121,development_per_instruction=10,forced_development=()):
    if type(development_per_instruction) is not int or development_per_instruction<1:
        raise ValueError('Positive development house count required')
    if len({c['source']['house'] for c in cases})!=len(cases):raise ValueError('Duplicate source house')
    development=set()
    for instruction in ('Push the door open','Pull the door open'):
        rows=[c for c in cases if c['source']['task_description']==instruction]
        forced=[c for c in rows if c['source']['house'] in forced_development]
        if len(forced)>development_per_instruction or len(rows)<=development_per_instruction:
            raise ValueError('Cannot make the requested development split')
        remaining=sorted((c for c in rows if c not in forced),key=lambda c:hashlib.sha256(f"{seed}:{c['source']['house']}".encode()).hexdigest())
        development.update(c['source']['house'] for c in forced+remaining[:development_per_instruction-len(forced)])
    return {c['case_id']:('development' if c['source']['house'] in development else 'train') for c in cases}


def validate_history_offsets(values):
    values=list(values)
    if (len(values)!=3 or any(type(v) is not int or v<0 for v in values)
            or values!=sorted(set(values),reverse=True) or values[-1]!=0):
        raise ValueError('Three distinct descending nonnegative history offsets ending at zero required')
    return values


def fork_history_dataset(parent,output,history_offsets=(20,10,0)):
    """Change temporal context while preserving the exact source cases and house split."""
    parent=Path(parent).resolve();output=Path(output).resolve()
    plan=json.loads((parent/'split.json').read_text())
    if digest(parent/'split.json')!=json.loads((parent/'receipt.json').read_text())['split_sha256']:
        raise ValueError('Parent split changed')
    output.mkdir(parents=True,exist_ok=False)
    plan.update(history_offsets=validate_history_offsets(history_offsets),
        parent_dataset=str(parent),parent_dataset_sha256=digest(parent/'dataset.json'),
        ablation='history offsets only; identical sampled targets and house assignment')
    save(output/'split.json',plan);save(output/'receipt.json',dict(split_sha256=digest(output/'split.json')))
    return plan


def freeze(run,output,*,seed=20261121,development_per_instruction=10,forced_development=(),history_offsets=(2,1,0)):
    run,plan=load(run)
    if plan['source_split']!='train' or any(c['source']['source_split']!='train' for c in plan['cases']):
        raise ValueError('Initial learning uses the official Train corpus only')
    partitions=split_cases(plan['cases'],seed=seed,development_per_instruction=development_per_instruction,
                           forced_development=forced_development)
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False)
    value=dict(schema_version=1,run=str(run),source_plan_sha256=digest(run/'plan.json'),seed=seed,
        selection_uses_outcomes=False,official_val_used=False,
        forced_development_houses=sorted(set(forced_development)&{c['source']['house'] for c in plan['cases']}),
        cases=[dict(case_id=c['case_id'],house=c['source']['house'],instruction=c['source']['task_description'],
                    partition=partitions[c['case_id']],source_identity={key:c['source'].get(key) for key in ('source_split','h5_sha256','trajectory','h5','part')}) for c in plan['cases']],
        phase_samples_per_episode=4,image_max_side=640,history_offsets=validate_history_offsets(history_offsets),
        labels=list(PHASES),stage_mapping={'navigate':'navigate','align':None,'replay_opening':'open'},
        alignment_supervision='excluded; alignment remains a deterministic controller',
        failed_terminal_supervision='excluded; controller termination is not an observable visual phase',
        failed_episode_nonterminal_frames_included=True)
    save(output/'split.json',value);save(output/'receipt.json',dict(split_sha256=digest(output/'split.json')))
    return value


def indices(values,count):
    if not values:return []
    return [values[i] for i in sorted(set(np.linspace(0,len(values)-1,min(count,len(values)),dtype=int).tolist()))]


def materialize(output):
    output=Path(output).resolve();plan=json.loads((output/'split.json').read_text())
    if digest(output/'split.json')!=json.loads((output/'receipt.json').read_text())['split_sha256']:
        raise ValueError('Frozen house split changed')
    run=Path(plan['run'])
    if digest(run/'plan.json')!=plan['source_plan_sha256']:raise ValueError('Source generation plan changed')
    if (output/'dataset.json').exists():raise FileExistsError('Dataset snapshot already materialized')
    validate_history_offsets(plan['history_offsets'])
    parent=Path(plan['parent_dataset']) if 'parent_dataset' in plan else None
    cached={}
    if parent is not None:
        if digest(parent/'dataset.json')!=plan['parent_dataset_sha256']:
            raise ValueError('Parent prepared data changed')
        cached=json.loads((parent/'image_manifest.json').read_text())
    (output/'images').mkdir(exist_ok=False)
    samples={key:[] for key in ('train','development')};excluded=[];episodes=[];images={}
    started=time.perf_counter()
    save(output/'preparation.json',dict(state='materializing'))
    for case in plan['cases']:
        folder=run/'episodes'/case['case_id'];status_path=folder/'status.json'
        status=json.loads(status_path.read_text()) if status_path.exists() else {'state':'pending'}
        if status['state']!='complete':
            excluded.append(dict(case_id=case['case_id'],house=case['house'],state=status['state']))
            continue
        result=json.loads((folder/'result.json').read_text())
        path=folder/'mission/trajectory.h5'
        with h5py.File(path,'r') as source:
            if not source.attrs.get('complete'):raise ValueError('Source recording is not finalized')
            transitions=source['transitions'];observations=source['observations']
            if len(observations)!=len(transitions)+1:raise ValueError('Source recording is misaligned')
            recorded_metadata=json.loads(source.attrs['metadata_json'])
            identity=recorded_metadata.get('source',{})
            if identity.get('house')!=case['house'] or identity.get('source_split')!='train':
                raise ValueError('Recording house/source identity differs from the frozen split')
            for key,expected in case.get('source_identity',{}).items():
                if expected is not None and identity.get(key)!=expected:
                    raise ValueError('Recording source identity differs: '+key)
            outcome=json.loads(source.attrs['outcome_json'])
            if bool(outcome['success'])!=bool(result['full_chain_success']):raise ValueError('Source outcomes disagree')
            skills=[str(transitions[key].attrs['skill']) for key in sorted(transitions)]
            if set(skills)-{'navigate','align','replay_opening'}:raise ValueError('Unexpected teacher stage')
            chosen=[]
            for stage,label in [('navigate','navigate'),('replay_opening','open')]:
                chosen.extend((i,label) for i in indices([i for i,s in enumerate(skills) if s==stage],plan['phase_samples_per_episode']))
            if result['full_chain_success']:chosen.append((len(skills),'finish'))
            for observation,label in sorted(chosen):
                history=sorted({max(0,observation-offset) for offset in plan['history_offsets']})
                frames=[]
                for index in history:
                    obs=observations[f'{index:06d}/inputs'];camera_paths={}
                    views=CAMERAS if index==history[-1] else CAMERAS[:1]
                    for camera in views:
                        relative=f"images/{case['case_id']}_{index:06d}_{camera}.png"
                        dest=output/relative
                        if relative not in images:
                            if relative in cached and digest(parent/relative)==cached[relative]['sha256']:
                                shutil.copy2(parent/relative,dest)
                            else:
                                with Image.open(io.BytesIO(obs[camera][:].tobytes())) as raw:image=raw.convert('RGB')
                                image.thumbnail((plan['image_max_side'],plan['image_max_side']),Image.Resampling.LANCZOS)
                                image.save(dest,format='PNG')
                            images[relative]=dict(sha256=digest(dest),size=dest.stat().st_size)
                        camera_paths[camera]=relative
                    joints={key:np.asarray(obs['qpos'][key][:],dtype=float).tolist() for key in JOINTS}
                    frames.append(dict(action_count=index,cameras=camera_paths,joints=joints))
                instruction=normalize_instruction(case['instruction'])
                samples[case['partition']].append(dict(case_id=case['case_id'],house=case['house'],
                    instruction=instruction,observation=observation,frames=frames,phase=label,
                    source_outcome=bool(result['full_chain_success'])))
            stat=path.stat()
            episodes.append(dict(case_id=case['case_id'],house=case['house'],partition=case['partition'],
                success=bool(result['full_chain_success']),samples=len(chosen),source_recording=str(path),
                source_size=stat.st_size,source_mtime_ns=stat.st_mtime_ns,
                source_result_sha256=digest(folder/'result.json'),
                source_metadata_sha256=hashlib.sha256(str(source.attrs['metadata_json']).encode()).hexdigest(),
                skipped_alignment_targets=skills.count('align'),failed_terminal_excluded=not bool(result['full_chain_success'])))
        if len(episodes)%20==0:print(json.dumps(dict(materialized_episodes=len(episodes))),flush=True)
    for partition,rows in samples.items():
        (output/(partition+'.jsonl')).write_text(''.join(json.dumps(row)+'\n' for row in rows))
    if parent is not None:
        for partition,rows in samples.items():
            previous=[json.loads(line) for line in (parent/(partition+'.jsonl')).read_text().splitlines()]
            identity=lambda values:[(r['case_id'],r['observation'],r['phase'],r['house']) for r in values]
            if identity(rows)!=identity(previous):
                raise ValueError('History ablation changed target observations or house membership')
    save(output/'image_manifest.json',images)
    train_houses={row['house'] for row in samples['train']};dev_houses={row['house'] for row in samples['development']}
    if train_houses&dev_houses:raise ValueError('House leakage')
    if any(not rows for rows in samples.values()):raise ValueError('Both partitions need recorded examples')
    if any(set(r['phase'] for r in rows)!=set(PHASES) for rows in samples.values()):
        raise ValueError('Every partition needs all three phases; the split was not replaced')
    value=dict(schema_version=1,split_sha256=digest(output/'split.json'),episodes=episodes,excluded=excluded,
        samples={k:len(v) for k,v in samples.items()},labels={k:dict(Counter(r['phase'] for r in v)) for k,v in samples.items()},
        houses={k:sorted({r['house'] for r in v}) for k,v in samples.items()},
        files_sha256={p:digest(output/p) for p in ('train.jsonl','development.jsonl','image_manifest.json')},
        unsupervised_failed_terminals=sum(e['failed_terminal_excluded'] for e in episodes),
        alignment_observations_not_used_as_targets=sum(e['skipped_alignment_targets'] for e in episodes),
        prepared_images=len(images),prepared_image_bytes=sum(v['size'] for v in images.values()),
        history_offsets=plan['history_offsets'],raw_simulator_state_in_inputs=False,answer_masks_in_inputs=False,previous_phase_labels_in_inputs=False,
        official_val_used=False,training_target='coarse_observation_phase_recognition',
        teacher_optimality_claim=False,failed_episodes_retained=True,elapsed_seconds=time.perf_counter()-started)
    save(output/'dataset.json',value);save(output/'preparation.json',dict(state='ready',samples=value['samples']))
    return value


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--dataset',type=Path,required=True)
    args=parser.parse_args();result=materialize(args.dataset)
    print(json.dumps({k:v for k,v in result.items() if k not in ('episodes','excluded','houses')},indent=2))


if __name__=='__main__':main()
