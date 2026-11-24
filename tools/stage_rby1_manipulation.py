"""Stage pinned official RB-Y1 pick/PnP packages, prioritizing door house IDs.

Only package indexes are fetched in preparation. Train selection is the complete
numeric-house intersection, not a trajectory-count or success filter. Official
Val packages are retained separately and are not asserted to form matched chains.
"""
import argparse
from collections import Counter
import fcntl
import hashlib
import json
from pathlib import Path,PurePosixPath
import re
import shutil
import tarfile
import time

import h5py
import numpy as np
import pyarrow.parquet as pq
import requests
import zstandard

REPO='allenai/molmobot-data'
REVISION='159a5aecaf2ba73855940ad325b477b27d85da73'
TASKS={'pick':'RBY1PickDataGenConfig','pick_and_place':'RBY1PickAndPlaceDataGenConfig'}
INDEX_SCHEMA_VERSION=2


def sha(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):value.update(block)
    return value.hexdigest()


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.tmp');temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temporary.replace(path)


def house_packages(rows,config):
    groups={}
    for row in rows:
        match=re.fullmatch(re.escape(config)+r'_house_(\d+)\.tar\.zst',row['path'])
        if match and row['inflated_size']>0:
            if any(type(row[k]) is not int or row[k]<0 for k in ('shard_id','offset','size','inflated_size','part')):
                raise ValueError('Invalid package range metadata')
            groups.setdefault(int(match[1]),[]).append(row)
    return groups


def freeze(store,run):
    store=Path(store).resolve();run=Path(run).resolve();root=store/'datasets/molmobot'
    if (run/'plan.json').exists():raise FileExistsError('Preserve the frozen download plan')
    run.mkdir(parents=True,exist_ok=True);(run/'source').mkdir(exist_ok=True);(run/'logs').mkdir(exist_ok=True)
    inventories={split:root/name/file for split,name,file in [('train','train','train_trajectories.jsonl'),('val','validation','test_trajectories.jsonl')]}
    door={split:{json.loads(line)['house'] for line in path.read_text().splitlines()} for split,path in inventories.items()}
    available={};metadata={}
    for task,config in TASKS.items():
        available[task]={}
        for split in ('train','val'):
            path=root/task/'metadata'/f'{split}_pkgs-00000-of-00001.parquet'
            available[task][split]=house_packages(pq.read_table(path).to_pylist(),config)
            metadata[str(path)]=sha(path)
    triple=door['train']&set(available['pick']['train'])&set(available['pick_and_place']['train'])
    workers=[]
    for task,config in TASKS.items():
        for split in ('train','val'):
            groups=available[task][split]
            selected=set(groups)&door[split] if split=='train' else set(groups)
            order=sorted(selected,key=lambda h:(h not in triple,hashlib.sha256(f'rby1-house-overlap-v1:{h}'.encode()).hexdigest()))
            packages=[dict(house=h,entry=e) for h in order for e in sorted(groups[h],key=lambda x:(x['part'],x['shard_id'],x['offset']))]
            workers.append(dict(task=task,config=config,split=split,destination=str(root/task),packages=packages,
                selected_house_ids=order,matching_door_house_ids=sorted(selected&door[split]),
                role='candidate_same_house_train' if split=='train' else 'standalone_official_val_not_door_matched',
                compressed_bytes=sum(x['entry']['size'] for x in packages),inflated_bytes=sum(x['entry']['inflated_size'] for x in packages)))
    shutil.copy2(__file__,run/'source/stage_rby1_manipulation.py')
    plan=dict(repo=REPO,revision=REVISION,selection='all numeric-house Train intersections; all official Val houses separately; triple-task overlap first',
        scene_compatibility='unverified; numeric IDs do not prove identical scene/object state',
        target_trajectory_count=None,success_filter_applied=False,simulation_or_training_started=False,
        door_inventories={str(p):sha(p) for p in inventories.values()},metadata_sha256=metadata,
        triple_task_candidate_house_ids=sorted(triple),workers=workers,source_sha256=sha(run/'source/stage_rby1_manipulation.py'))
    save(run/'plan.json',plan);save(run/'receipt.json',{'plan_sha256':sha(run/'plan.json')})
    print(json.dumps({**{k:v for k,v in plan.items() if k not in ('workers','metadata_sha256','door_inventories','triple_task_candidate_house_ids')},
        'triple_task_candidate_houses':len(triple),'workers':[{k:(len(v) if k in ('packages','selected_house_ids','matching_door_house_ids') else v) for k,v in w.items()} for w in workers]},indent=2))


def check_response(response,start,size):
    response.raise_for_status()
    if response.status_code!=206 or not response.headers.get('Content-Range','').startswith(f'bytes {start}-{start+size-1}/'):
        raise ValueError('Server did not honor the exact package byte range')


def extract(compressed,staging,house,limit):
    staging=Path(staging);staging.mkdir(exist_ok=False);files=[];written=0
    with Path(compressed).open('rb') as source,zstandard.ZstdDecompressor().stream_reader(source) as reader,tarfile.open(fileobj=reader,mode='r|') as archive:
        for member in archive:
            path=PurePosixPath(member.name)
            if path.is_absolute() or '..' in path.parts or not path.parts or path.parts[0]!=f'house_{house}':
                raise ValueError('Archive entry is outside the expected house')
            if not (member.isfile() or member.isdir()):raise ValueError('Archive links and special entries are unsupported')
            output=staging.joinpath(*path.parts)
            if member.isdir():output.mkdir(parents=True,exist_ok=True);continue
            written+=member.size
            if written>limit:raise ValueError('Extracted files exceed the advertised package size')
            output.parent.mkdir(parents=True,exist_ok=True);value=hashlib.sha256();count=0
            with archive.extractfile(member) as stream,output.open('xb') as target:
                for chunk in iter(lambda:stream.read(1024*1024),b''):
                    target.write(chunk);value.update(chunk);count+=len(chunk)
            if count!=member.size:raise ValueError('Truncated archive file')
            files.append(dict(path=str(path),bytes=count,sha256=value.hexdigest()))
    if not files:raise ValueError('Empty house package')
    return files


def fetch(worker,package,revision):
    root=Path(worker['destination']);e=package['entry'];house=package['house'];split=worker['split'];part=e['part']
    receipt=root/'packages'/split/f'part{part}_house_{house}.json';house_path=root/'raw'/f'part{part}'/split/f'house_{house}'
    if receipt.exists():
        value=json.loads(receipt.read_text())
        if value['entry']!=e or not house_path.is_dir():raise ValueError('Completed package differs from frozen selection')
        for f in value['files']:
            p=house_path.parent/f['path']
            if not p.is_file() or p.stat().st_size!=f['bytes']:raise ValueError('Completed package file missing or truncated')
        return value
    temp=root/'downloads'/split;temp.mkdir(parents=True,exist_ok=True)
    archive=temp/f'part{part}_house_{house}.tar.zst.partial';staging=temp/f'unpack_part{part}_house_{house}'
    if staging.exists():shutil.rmtree(staging)
    if house_path.exists():
        # Crash after atomic directory rename: verify the orphan before reusing
        # a fresh exact-range archive; never overwrite original source files.
        if not house_path.is_dir():raise ValueError('Unexpected house destination')
    url=f'https://huggingface.co/datasets/{REPO}/resolve/{revision}/{worker["config"]}/{split}_shards/{e["shard_id"]:05d}.tar'
    for attempt in range(4):
        try:
            value=hashlib.sha256();count=0
            with requests.get(url,headers={'Range':f'bytes={e["offset"]}-{e["offset"]+e["size"]-1}'},stream=True,timeout=(20,120)) as response:
                check_response(response,e['offset'],e['size'])
                with archive.open('wb') as stream:
                    for chunk in response.iter_content(1024*1024):
                        count+=len(chunk)
                        if count>e['size']:raise ValueError('Oversized range response')
                        stream.write(chunk);value.update(chunk)
                if count!=e['size']:raise ValueError('Truncated range response')
            break
        except Exception:
            if attempt==3:raise
            time.sleep(2**attempt)
    files=extract(archive,staging,house,e['inflated_size'])
    house_path.parent.mkdir(parents=True,exist_ok=True)
    if house_path.exists():
        for f in files:
            existing=house_path.parent/f['path']
            if not existing.is_file() or sha(existing)!=f['sha256']:raise ValueError('Unreceipted house differs from source archive')
        shutil.rmtree(staging)
    else:(staging/f'house_{house}').rename(house_path);staging.rmdir()
    result=dict(entry=e,repo=REPO,revision=revision,task=worker['task'],split=split,house=house,
        downloaded_bytes=count,package_sha256=value.hexdigest(),byte_range_verified=True,files=files)
    save(receipt,result);archive.unlink();return result


def decode(value):
    if isinstance(value,np.ndarray):value=value.tobytes()
    if isinstance(value,bytes):value=value.decode().rstrip('\0')
    return json.loads(value)


def read_validity_mask(source):
    """Support the released valid_traj_mask spelling and its legacy alias."""
    values=[np.asarray(source[name],dtype=bool) for name in ('valid_traj_mask','valid_trajectory_mask') if name in source]
    if not values:return None
    if any(v.ndim!=1 for v in values) or any(not np.array_equal(values[0],v) for v in values[1:]):
        raise ValueError('Invalid or conflicting released trajectory masks')
    return values[0]


def index_house(worker,package,receipt):
    root=Path(worker['destination']);house=package['house'];part=package['entry']['part'];split=worker['split'];records=[];issues=[]
    house_path=root/'raw'/f'part{part}'/split/f'house_{house}'
    for path in sorted(house_path.glob('*.h5')):
        h5_hash=sha(path)
        with h5py.File(path,'r') as source:
            mask=read_validity_mask(source)
            for name in sorted(k for k in source if k.startswith('traj_')):
                group=source[name];scene=decode(group['obs_scene'][()]);n=len(group['success']);number=int(name.split('_')[-1]);problems=[]
                for field in ('actions/commanded_action','obs/agent/qpos','obs/agent/qvel'):
                    if field not in group or len(group[field])!=n:problems.append('missing or misaligned '+field)
                videos={}
                if 'obs/sensor_data' in group:
                    for camera,node in group['obs/sensor_data'].items():
                        if isinstance(node,h5py.Dataset) and node.dtype==np.uint8 and node.ndim==1 and node.size<=8192:
                            text=node[()].tobytes().rstrip(b'\0').decode();candidate=path.parent/text
                            if candidate.resolve().is_relative_to(house_path.resolve()) and candidate.is_file():how='source_relative_path'
                            else:candidate=path.parent/Path(text).name;how='basename_resolution'
                            if candidate.is_file():videos[camera]=dict(path=str(candidate.relative_to(root)),resolution=how)
                            else:problems.append('missing camera file '+camera)
                valid=bool(mask[number]) if mask is not None and number<len(mask) else None
                row=dict(task=worker['task'],source_config=worker['config'],source_split=split,part=part,house=house,
                    dataset_root=str(root),h5=str(path.relative_to(root)),h5_sha256=h5_hash,trajectory=name,observations=n,
                    valid_trajectory_mask=valid,recorded_success=bool(np.asarray(group['success']).any()),
                    task_type=scene.get('task_type'),task_description=scene.get('task_description'),policy_dt_ms=scene.get('policy_dt_ms'),
                    videos=videos,candidate_door_house_id_match=house in worker['matching_door_house_ids'],
                    chain_scene_compatibility='unverified',role=worker['role'],structural_issues=problems)
                records.append(row)
                if problems:issues.append(dict(h5=row['h5'],trajectory=name,issues=problems))
    if not records:raise ValueError('House package contains no trajectory HDF5 records')
    return dict(index_schema_version=INDEX_SCHEMA_VERSION,task=worker['task'],source_split=split,house=house,part=part,records=records,structural_issues=issues,
                package_receipt_sha256=sha(root/'packages'/split/f'part{part}_house_{house}.json'))


def publish(run,worker,state,error=None):
    root=Path(worker['destination']);split=worker['split'];records=[];packages=0;done_houses=set()
    for item in worker['packages']:
        p=root/'houses'/split/f'part{item["entry"]["part"]}_house_{item["house"]}.json'
        if p.exists():
            value=json.loads(p.read_text());records.extend(value['records']);packages+=1;done_houses.add(item['house'])
    index=root/f'{split}_trajectories.jsonl';temp=index.with_suffix('.jsonl.tmp');temp.write_text(''.join(json.dumps(x,allow_nan=False)+'\n' for x in records));temp.replace(index)
    value=dict(state=state,error=error,task=worker['task'],split=split,planned_packages=len(worker['packages']),completed_packages=packages,
        houses_with_data=len(done_houses),planned_houses=len(worker['selected_house_ids']),trajectories=len(records),
        recorded_successes=sum(x['recorded_success'] for x in records),
        valid_recorded_successes=sum(x['valid_trajectory_mask'] is True and x['recorded_success'] for x in records),
        valid_mask_unknown=sum(x['valid_trajectory_mask'] is None for x in records),
        trajectories_with_structural_issues=sum(bool(x['structural_issues']) for x in records),
        role=worker['role'],scene_compatibility='unverified',success_filter_applied=False)
    save(root/f'{split}_status.json',value);save(Path(run)/f'{worker["task"]}_{split}_status.json',value);return value


def worker(run,index,limit_packages=None):
    run=Path(run).resolve();plan=json.loads((run/'plan.json').read_text())
    if sha(run/'plan.json')!=json.loads((run/'receipt.json').read_text())['plan_sha256']:raise ValueError('Download selection changed')
    if sha(__file__)!=plan['source_sha256']:raise ValueError('Frozen downloader changed')
    for path,digest in {**plan['metadata_sha256'],**plan['door_inventories']}.items():
        if sha(path)!=digest:raise ValueError('Source metadata changed')
    w=plan['workers'][index];root=Path(w['destination']);lock=root/f'.{w["split"]}.lock'
    with lock.open('a') as stream:
        fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        publish(run,w,'downloading');completed=0
        try:
            for package in w['packages']:
                p=root/'houses'/w['split']/f'part{package["entry"]["part"]}_house_{package["house"]}.json'
                receipt=fetch(w,package,plan['revision'])
                if not p.exists() or json.loads(p.read_text()).get('index_schema_version')!=INDEX_SCHEMA_VERSION:
                    save(p,index_house(w,package,receipt))
                completed+=1
                print(json.dumps(dict(task=w['task'],split=w['split'],house=package['house'],package=completed,total=len(w['packages']))),flush=True)
                if completed%5==0:publish(run,w,'downloading')
                if limit_packages and completed>=limit_packages:break
            result=publish(run,w,'complete' if completed==len(w['packages']) else 'partial_pilot');print(json.dumps(result),flush=True)
        except BaseException as error:
            publish(run,w,'download_error',f'{type(error).__name__}: {error}');raise


def report(run):
    run=Path(run).resolve();plan=json.loads((run/'plan.json').read_text());rows=[]
    for w in plan['workers']:
        p=Path(w['destination'])/f'{w["split"]}_status.json'
        rows.append(json.loads(p.read_text()) if p.exists() else dict(task=w['task'],split=w['split'],state='not_started'))
    value=dict(workers=rows,download_complete=all(x['state']=='complete' for x in rows),
               same_house_ids_not_scene_compatibility=True,repo=plan['repo'],revision=plan['revision'])
    save(run/'summary.json',value);print(json.dumps(value,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('freeze');q.add_argument('--store',type=Path,required=True);q.add_argument('--run',type=Path,required=True)
    for cmd in ('worker','report'):
        q=sub.add_parser(cmd);q.add_argument('--run',type=Path,required=True)
        if cmd=='worker':q.add_argument('--index',type=int,required=True);q.add_argument('--limit-packages',type=int)
    a=p.parse_args()
    if a.command=='freeze':freeze(a.store,a.run)
    elif a.command=='worker':worker(a.run,a.index,a.limit_packages)
    else:report(a.run)
