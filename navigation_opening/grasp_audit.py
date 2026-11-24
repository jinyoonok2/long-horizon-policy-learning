"""Read-only target-handle contact audit for recorded navigation/opening missions.

The cumulative criterion matches LRL's target-handle evaluation. Consecutive
and terminal contact statistics are additional diagnostics, not force/slip or
post-success retention certificates.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import h5py
import numpy as np


def save_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def longest_run(mask):
    padded = np.r_[False, mask, False].astype(np.int8)
    edges = np.diff(padded)
    lengths = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
    return int(lengths.max()) if len(lengths) else 0


def contact_statistics(contact, success, minimum=30):
    contact, success = np.asarray(contact, dtype=bool), np.asarray(success, dtype=bool)
    if contact.ndim != 1 or not len(contact) or contact.shape != success.shape:
        raise ValueError('Aligned nonempty contact and success vectors required')
    if minimum < 1:
        raise ValueError('Positive contact-frame threshold required')
    indices = np.flatnonzero(success)
    first = int(indices[0]) if len(indices) else None
    prefix = contact[:first + 1] if first is not None else None
    trailing = 0
    if prefix is not None:
        for value in prefix[::-1]:
            if not value:
                break
            trailing += 1
    count = int(prefix.sum()) if prefix is not None else None
    consecutive = longest_run(prefix) if prefix is not None else None
    return dict(
        observations=len(contact), opening_success=first is not None,
        first_success_observation=first,
        contact_frames_total=int(contact.sum()), longest_contact_run_total=longest_run(contact),
        contact_frames_through_first_success=count,
        longest_contact_run_through_first_success=consecutive,
        contact_at_first_success=bool(contact[first]) if first is not None else None,
        contact_run_ending_at_first_success=trailing if first is not None else None,
        cumulative30_by_first_success=first is not None and count >= minimum,
        consecutive30_by_first_success=first is not None and consecutive >= minimum,
        consecutive30_ending_at_first_success=first is not None and trailing >= minimum,
    )


def scalar(group, name, boolean=False):
    if name not in group:
        raise ValueError('Required signal missing: ' + group.name + '/' + name)
    value = np.asarray(group[name][()])
    if value.size != 1:
        raise ValueError('Expected scalar signal: ' + group.name + '/' + name)
    value = value.reshape(-1)[0]
    if boolean:
        if value not in (0, 1, False, True):
            raise ValueError('Expected binary signal: ' + group.name + '/' + name)
        return bool(value)
    if not np.isfinite(value):
        raise ValueError('Expected finite scalar: ' + group.name + '/' + name)
    return float(value)


def audit_recording(case, output, minimum=30):
    path = Path(case['recording_directory']) / 'mission/trajectory.h5'
    before = path.stat()
    expected = case['recording_identity']
    if (before.st_size != expected['bytes'] or before.st_mtime_ns != expected['mtime_ns']):
        raise ValueError('Frozen recording changed: ' + str(path))
    with h5py.File(path, 'r') as data:
        if not data.attrs['complete']:
            raise ValueError('Incomplete recording: ' + str(path))
        metadata = json.loads(data.attrs['metadata_json'])
        outcome = json.loads(data.attrs['outcome_json'])
        if not outcome['success'] or metadata['source']['house'] != case['house']:
            raise ValueError('Recording does not match successful corpus')
        observations = data['observations']
        if (len(observations) != expected['observations'] or
                len(data['transitions']) != expected['actions'] or
                len(observations) != len(data['transitions']) + 1):
            raise ValueError('Observation/action count mismatch')
        opening_start = 0
        for step in outcome['steps']:
            if step['kind'] == 'replay_opening':
                break
            opening_start += step['actions']
        else:
            raise ValueError('No opening replay stage')
        if data[f'transitions/{opening_start:06d}'].attrs['skill'] != 'replay_opening':
            raise ValueError('Opening-stage boundary mismatch')
        contacts, successes, times = [], [], []
        info_disagreement = 0
        for index in range(len(observations)):
            obs = observations[f'{index:06d}']
            contacts.append(scalar(obs['inputs/task_info'], 'handle_grasped', boolean=True))
            successes.append(scalar(obs['scoring'], 'native_opening_success', boolean=True))
            info_disagreement += scalar(obs['inputs/task_info'], 'success', boolean=True) != successes[-1]
            times.append(scalar(obs['physics'], 'time'))
    after = path.stat()
    if (after.st_size, after.st_mtime_ns) != (before.st_size, before.st_mtime_ns):
        raise ValueError('Recording changed while auditing')
    contacts, successes, times = np.asarray(contacts), np.asarray(successes), np.asarray(times)
    dt = np.diff(times)
    if np.any(dt <= 0) or info_disagreement:
        raise ValueError('Nonmonotonic time or inconsistent success signals')
    stats = contact_statistics(contacts, successes, minimum)
    if stats['first_success_observation'] is None or stats['first_success_observation'] < opening_start:
        raise ValueError('Opening success missing or precedes opening replay')
    opening = contact_statistics(contacts[opening_start:], successes[opening_start:], minimum)
    signal_path = Path(output) / 'signals' / (case['case_id'] + '.npz')
    np.savez_compressed(signal_path, handle_contact=contacts, native_opening_success=successes,
                        simulation_time=times, opening_start_observation=opening_start)
    row = dict(case_id=case['case_id'], house=case['house'], partition=case['partition'],
               instruction=case['instruction'], source_recording=str(path),
               source_bytes=before.st_size, source_mtime_ns=before.st_mtime_ns,
               opening_start_observation=opening_start, contact_frames_before_opening=int(contacts[:opening_start].sum()),
               **stats,
               opening_contact_frames_through_first_success=opening['contact_frames_through_first_success'],
               opening_longest_contact_run_through_first_success=opening['longest_contact_run_through_first_success'],
               opening_cumulative30_by_first_success=opening['cumulative30_by_first_success'],
               opening_consecutive30_by_first_success=opening['consecutive30_by_first_success'],
               opening_consecutive30_ending_at_first_success=opening['consecutive30_ending_at_first_success'],
               simulation_dt_median_s=float(np.median(dt)), simulation_dt_min_s=float(dt.min()),
               simulation_dt_max_s=float(dt.max()), signal_file=str(signal_path),
               signal_sha256=file_hash(signal_path))
    save_json(Path(output) / 'cases' / (case['case_id'] + '.json'), row)
    return row


def aggregate(rows):
    keys = ['opening_success', 'cumulative30_by_first_success', 'consecutive30_by_first_success',
            'contact_at_first_success', 'consecutive30_ending_at_first_success',
            'opening_cumulative30_by_first_success', 'opening_consecutive30_by_first_success',
            'opening_consecutive30_ending_at_first_success']
    return dict(episodes=len(rows),
                counts={key:sum(bool(row[key]) for row in rows) for key in keys},
                rates={key:sum(bool(row[key]) for row in rows)/len(rows) if rows else None for key in keys},
                any_preopening_contact=sum(row['contact_frames_before_opening'] > 0 for row in rows))


def cached_row(case, output):
    """Reuse only completed signal audits still bound to the frozen recording."""
    path=Path(output)/'cases'/(case['case_id']+'.json')
    if not path.is_file():
        return None
    row=json.loads(path.read_text())
    source=Path(case['recording_directory'])/'mission/trajectory.h5'
    stat=source.stat()
    identity=case['recording_identity']
    if ((stat.st_size,stat.st_mtime_ns)!=(identity['bytes'],identity['mtime_ns']) or
        (row['source_bytes'],row['source_mtime_ns'])!=(stat.st_size,stat.st_mtime_ns) or
        row['case_id']!=case['case_id'] or row['partition']!=case['partition']):
        raise ValueError('Cached audit recording identity mismatch')
    if file_hash(row['signal_file'])!=row['signal_sha256']:
        raise ValueError('Cached signal checksum mismatch')
    with np.load(row['signal_file'],allow_pickle=False) as signals:
        stats=contact_statistics(signals['handle_contact'],signals['native_opening_success'])
        if any(row[key]!=value for key,value in stats.items()):
            raise ValueError('Cached contact statistics mismatch')
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--lrl-root', type=Path)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    if manifest['state'] != 'ready' or not manifest['successful_only']:
        raise ValueError('Expected a ready success-only corpus')
    previous=None
    if args.output.exists():
        if not args.resume:
            raise FileExistsError('Choose a new audit output directory or use --resume')
        previous=json.loads((args.output/'protocol.json').read_text())
        if previous['manifest_sha256']!=file_hash(args.manifest):
            raise ValueError('Cannot resume against a changed corpus manifest')
    args.output.mkdir(parents=True,exist_ok=True)
    for name in ['cases', 'signals']:
        (args.output/name).mkdir(exist_ok=True)
    protocol = dict(schema='recorded_target_handle_audit_v1', minimum_contact_frames=30,
        manifest=str(args.manifest.resolve()), manifest_sha256=file_hash(args.manifest),
        cases_expected=len(manifest['cases']), created_at=datetime.now(timezone.utc).isoformat(),
        primary_signal='inputs/task_info/handle_grasped: both fingers of either gripper touching target handle',
        success_signal='scoring/native_opening_success', cutoff='first success observation, inclusive',
        full_mission_window='initial observation through first success',
        opening_window='opening replay initial observation through first success',
        generic_gripper_signals_used=False, dataset_modified=False, new_simulation=False,
        limitations=['Cumulative contact is not continuous grasp.',
                     'Consecutive sampled contact does not establish force or slip stability.',
                     'No post-success retention is established; recordings stop at success.',
                     'This corpus contains successful teacher missions, not learned model rollouts.'],
        audit_source_sha256=file_hash(__file__))
    if previous:
        protocol['previous_audit_source_sha256']=previous['audit_source_sha256']
        protocol['initial_created_at']=previous.get('initial_created_at',previous['created_at'])
    if args.lrl_root:
        protocol['lrl_sources'] = []
        for rel in ['scripts/run_original_door_eval.py', 'scripts/compare_grounded_training_eval.py']:
            path=args.lrl_root/rel
            protocol['lrl_sources'].append(dict(path=str(path),sha256=file_hash(path)))
    save_json(args.output/'protocol.json',protocol)
    save_json(args.output/'status.json',dict(state='running',completed=0,total=protocol['cases_expected']))
    started=time.monotonic()
    rows,errors=[],[]
    pending=[]
    for case in manifest['cases']:
        row=cached_row(case,args.output) if args.resume else None
        if row is None:
            pending.append(case)
        else:
            rows.append(row)
    reused=len(rows)
    print(json.dumps(dict(state='running',reused_completed=reused,pending=len(pending),workers=args.workers)),flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(audit_recording,case,args.output):case for case in pending}
        for future in as_completed(futures):
            case=futures[future]
            try:
                rows.append(future.result())
            except Exception as exc:
                errors.append(dict(case_id=case['case_id'],error=f'{type(exc).__name__}: {exc}'))
            completed=len(rows)+len(errors)
            if completed%10==0 or completed==len(manifest['cases']):
                status=dict(state='running',completed=completed,total=len(manifest['cases']),errors=len(errors),
                            elapsed_seconds=round(time.monotonic()-started,2))
                save_json(args.output/'status.json',status)
                print(json.dumps(status),flush=True)
    rows.sort(key=lambda row:row['case_id'])
    (args.output/'episodes.jsonl').write_text(''.join(json.dumps(row,allow_nan=False)+'\n' for row in rows))
    if rows:
        with (args.output/'episodes.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
            writer.writeheader();writer.writerows(rows)
    summary=dict(state='complete' if not errors else 'completed_with_errors',
        corpus_manifest=str(args.manifest),manifest_sha256=protocol['manifest_sha256'],
        requested_episodes=len(manifest['cases']),classified_episodes=len(rows),errors=errors,
        overall=aggregate(rows),
        by_partition={p:aggregate([row for row in rows if row['partition']==p]) for p in ['train','development']},
        by_direction={p:aggregate([row for row in rows if p in row['instruction'].lower()]) for p in ['push','pull']},
        dt_median_s=float(np.median([row['simulation_dt_median_s'] for row in rows])) if rows else None,
        all_classified_recordings_unchanged=True,all_requested_recordings_verified=not errors,
        dataset_modified=False,new_simulation=False,
        resumed_completed_cases=reused,elapsed_seconds=round(time.monotonic()-started,2))
    if file_hash(args.manifest)!=protocol['manifest_sha256']:
        raise ValueError('Corpus manifest changed during audit')
    save_json(args.output/'summary.json',summary)
    save_json(args.output/'status.json',dict(state=summary['state'],completed=len(rows)+len(errors),
                                         total=len(manifest['cases']),errors=len(errors)))
    print(json.dumps(summary),flush=True)
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
