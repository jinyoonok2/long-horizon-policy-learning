"""Frozen development rollouts: fixed planner, base Qwen and the completed LoRA."""
import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from ..missions import digest, load as load_case, save
from .local_vlm import Config
from .phase_server import BASE_NAME, ADAPTER_NAME

ARMS = ("fixed", "base", "adapted")


def select_cases(split, dataset, count=10, seed=20261122):
    """Require an existing recorded start; never inspect its success outcome."""
    recorded = {e["case_id"] for e in dataset["episodes"] if e["partition"] == "development"}
    eligible = [c for c in split["cases"] if c["partition"] == "development" and c["case_id"] in recorded]
    if count % 2 or count < 2:
        raise ValueError("Use an even number of development starts")
    selected = []
    for verb in ("Push", "Pull"):
        rows = [c for c in eligible if c["instruction"].startswith(verb)]
        rows.sort(key=lambda c:hashlib.sha256(f"{seed}:{c['house']}".encode()).hexdigest())
        if len(rows) < count // 2:
            raise ValueError("Insufficient recorded development starts")
        selected.extend(rows[:count//2])
    selected.sort(key=lambda c:hashlib.sha256(f"{seed}:order:{c['house']}".encode()).hexdigest())
    train_houses = {c["house"] for c in split["cases"] if c["partition"] == "train"}
    if train_houses & {c["house"] for c in selected}:
        raise ValueError("Training house in rollout selection")
    return selected, dict(selected=len(selected), eligible_recorded_development=len(eligible),
        selected_development=len([c for c in split["cases"] if c["partition"] == "development"]),
        opening_success_filter_applied=False, official_val_used=False)


def prepare(run, training_run, checkpoint, count=10):
    run=Path(run).resolve();training_run=Path(training_run).resolve();checkpoint=Path(checkpoint).resolve()
    if run.exists(): raise FileExistsError("Preserve prior rollout attempt")
    train_plan=json.loads((training_run/'train_plan.json').read_text())
    summary=json.loads((training_run/'initial/summary.json').read_text())
    if summary['state']!='complete' or summary['train_plan_sha256']!=digest(training_run/'train_plan.json'):
        raise ValueError("Training must have completed with the frozen recipe")
    ds=Path(train_plan['dataset']);split=json.loads((ds/'split.json').read_text())
    dataset=json.loads((ds/'dataset.json').read_text())
    rows,selection=select_cases(split,dataset,count)
    if not (checkpoint/'model.pt').is_file():raise ValueError("Original MolmoBot weights required")
    run.mkdir(parents=True);(run/'logs').mkdir();(run/'cases').mkdir()
    root=Path(__file__).resolve().parents[2]
    shutil.copytree(root/'navigation_opening',run/'source/navigation_opening',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    for name in ('MolmoBot','molmospaces'):(run/'source'/name).symlink_to((root/name).resolve(),target_is_directory=True)
    cases=[]
    for row in rows:
        source=Path(split['run'])/'episodes'/row['case_id']/'inputs/mission'
        case,_=load_case(source/'case.json')
        dest=run/'cases'/row['case_id'];shutil.copytree(source,dest)
        if case['source_split']!='train' or case['house_index']!=row['house']:
            raise ValueError("Frozen development identity mismatch")
        load_case(dest/'case.json')
        cases.append(dict(case_id=row['case_id'],house=row['house'],instruction=row['instruction'],
            case_path=str(dest/'case.json'),case_sha256=digest(dest/'case.json'),
            navigation_start=case['navigation_start'],approach_pose=case['approach_pose']))
    ready=json.loads(Path(train_plan['model_preparation']).read_text())
    plan=dict(schema_version=1,training_run=str(training_run),
        training_plan_sha256=digest(training_run/'train_plan.json'),dataset=str(ds),
        dataset_sha256=digest(ds/'dataset.json'),selection=selection,cases=cases,
        checkpoint=str(checkpoint),checkpoint_weight_size=(checkpoint/'model.pt').stat().st_size,
        phase_python=ready['python'],native_python=os.environ['PART_PYTHON'],
        arms=list(ARMS),phase_decisions='skill boundaries only; controllers determine skill completion',
        invalid_decision_policy='count failure; never replace a model answer with the fixed answer',
        low_level_profile='native_molmobot_relative',recorded_opening_replay=False,
        initialization='same frozen navigation starts and seeds for all arms',
        limits=dict(navigation_steps=1000,opening_steps=400,total_actions=1450,decisions=8,attempts_per_skill=1),
        source_sha256={str(p.relative_to(run/'source')):digest(p) for p in (run/'source/navigation_opening').rglob('*') if p.is_file()})
    save(run/'plan.json',plan);save(run/'receipt.json',dict(plan_sha256=digest(run/'plan.json')))
    return plan


def load(run):
    run=Path(run).resolve();plan=json.loads((run/'plan.json').read_text())
    if digest(run/'plan.json')!=json.loads((run/'receipt.json').read_text())['plan_sha256']:
        raise ValueError('Rollout plan changed')
    for name,sha in plan['source_sha256'].items():
        if digest(run/'source'/name)!=sha:raise ValueError('Frozen rollout code changed')
    return run,plan


def server_check(plan, endpoint, folder):
    """Check served base/adapter predictions against six original offline outputs."""
    import numpy as np
    from PIL import Image
    from .phase_planner import PhaseVLM
    ds=Path(plan['dataset']);training=Path(plan['training_run'])/'initial'
    rows=list(map(json.loads,(ds/'development.jsonl').read_text().splitlines()))
    examples=[next(r for r in rows if r['phase']==phase) for phase in ('navigate','open','finish')]
    verified=[]
    for arm,model in [('base',BASE_NAME),('adapted',ADAPTER_NAME)]:
        expected={(r['case_id'],r['observation']):r for r in map(json.loads,(training/(arm+'_evaluation')/'predictions.jsonl').read_text().splitlines())}
        provider=PhaseVLM(Config(model=model,base_url=endpoint,max_tokens=32,timeout_seconds=180))
        for row in examples:
            frames=[]
            for f in row['frames']:
                cameras={}
                for key,name in f['cameras'].items():
                    with Image.open(ds/name) as im:cameras[key]=np.asarray(im.convert('RGB'))
                frames.append(dict(action_count=f['action_count'],joints=f['joints'],cameras=cameras))
            result=json.loads(provider(dict(instruction=row['instruction']),frames))['phase']
            wanted=expected[row['case_id'],row['observation']]['prediction']
            verified.append(dict(arm=arm,case_id=row['case_id'],observation=row['observation'],prediction=result,original=wanted))
            if result!=wanted:raise ValueError('Served prediction differs from the original offline pipeline')
    save(folder/'server_check.json',dict(state='passed',predictions=verified))


def arm(run,index,name,endpoint,output):
    run,plan=load(run);case=plan['cases'][index]
    if digest(case['case_path'])!=case['case_sha256']:raise ValueError('Frozen case changed')
    from ..coordinator import Limits
    from ..runner import run as native_run
    from .planners import FixedPlanner
    from .phase_planner import planner as phase_planner
    planner=FixedPlanner() if name=='fixed' else phase_planner(Config(
        model=BASE_NAME if name=='base' else ADAPTER_NAME,base_url=endpoint,max_tokens=32,timeout_seconds=180))
    return native_run(case['case_path'],output,checkpoint=plan['checkpoint'],
                      limits=Limits(**plan['limits']),high_level_planner=planner)


def worker(run,index):
    run,plan=load(run);case=plan['cases'][index];folder=run/'episodes'/case['case_id']
    folder.mkdir(parents=True,exist_ok=False)
    save(folder/'status.json',dict(state='starting_phase_server'))
    log=(folder/'server.log').open('x')
    command=[plan['phase_python'],'-u','-m','navigation_opening.hierarchy.phase_server',
             '--training-run',plan['training_run'],'--output',str(folder/'server')]
    server=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT)
    try:
        ready=folder/'server/ready.json';deadline=time.monotonic()+900
        while not ready.exists():
            if server.poll() is not None:raise RuntimeError('Local phase server exited during startup')
            if time.monotonic()>deadline:raise TimeoutError('Local phase server startup timed out')
            time.sleep(2)
        port=json.loads(ready.read_text())['port'];endpoint=f'http://127.0.0.1:{port}/v1'
        server_check(plan,endpoint,folder)
        outcomes=[]
        # Rotate execution order across cases; every arm gets its own fresh process/environment.
        order=list(ARMS[index%len(ARMS):]+ARMS[:index%len(ARMS)])
        for name in order:
            save(folder/'status.json',dict(state='running',arm=name,completed_arms=len(outcomes)))
            path=folder/name
            with (folder/(name+'.log')).open('x') as stream:
                code=subprocess.run([plan['native_python'],'-u','-m','navigation_opening.hierarchy.rollouts',
                    'arm','--run',str(run),'--index',str(index),'--arm',name,
                    '--endpoint',endpoint,'--output',str(path)],stdout=stream,stderr=subprocess.STDOUT).returncode
            result=json.loads((path/'result.json').read_text()) if (path/'result.json').exists() else None
            status=json.loads((path/'status.json').read_text()) if (path/'status.json').exists() else {}
            outcomes.append(dict(arm=name,process_exit=code,result=result,status=status))
            save(folder/'outcomes.json',dict(case_id=case['case_id'],house=case['house'],arms=outcomes))
        technical=any(x['process_exit']!=0 for x in outcomes)
        save(folder/'status.json',dict(state='technical_error' if technical else 'complete'))
        return not technical
    except BaseException as error:
        save(folder/'status.json',dict(state='technical_error',error_type=type(error).__name__,error=str(error)))
        raise
    finally:
        server.terminate()
        try:server.wait(timeout=20)
        except subprocess.TimeoutExpired:server.kill();server.wait()
        log.close()


def report(run):
    run,plan=load(run);counts={a:Counter() for a in ARMS};cases=[]
    for c in plan['cases']:
        p=run/'episodes'/c['case_id']/'outcomes.json'
        if not p.exists():continue
        value=json.loads(p.read_text());cases.append(value)
        for row in value['arms']:
            stats=counts[row['arm']];stats['attempted']+=1
            if row['process_exit']!=0:stats['technical_errors']+=1;continue
            r=row['result'];stats['successful_missions']+=bool(r['full_chain_success'])
            stats['opening_controller_succeeded']+=bool(r['score']['native_opening_success'])
            stats['invalid_model_decisions']+=r.get('reason')=='invalid_target_or_unavailable_step'
            stats['failed_missions']+=not bool(r['full_chain_success'])
    result=dict(selected_cases=len(plan['cases']),arms={k:dict(v) for k,v in counts.items()},cases=cases,
        recorded_opening_replay=False,official_val_used=False,all_attempts_retained=True)
    save(run/'summary.json',result)
    return result


def submit_stage(run,indices):
    run,plan=load(run)
    return subprocess.check_output(['sbatch','--parsable','--account=xna8aw_base','--partition=gpu',
        '--gres=gpu:1','--constraint=h100_94gb|a100_80gb','--cpus-per-task=8','--mem=80G',
        '--time=03:00:00','--no-requeue','--array='+indices,
        '--export=ALL,PHASE_ROLLOUT_RUN='+str(run),'--job-name=pap-phase-rollout',
        '--output='+str(run/'logs/%A_%a.out'),'--error='+str(run/'logs/%A_%a.err'),str(run/'worker.sh')],text=True).strip().split(';')[0]


def queue_gate(run,dependency,final=False):
    run=Path(run)
    return subprocess.check_output(['sbatch','--parsable','--account=xna8aw_base','--partition=cpu',
        '--cpus-per-task=1','--mem=4G','--time=00:15:00','--dependency=afterany:'+dependency,
        '--export=ALL,PHASE_ROLLOUT_RUN='+str(run)+',PHASE_ROLLOUT_FINAL='+('1' if final else '0'),
        '--job-name=pap-phase-rollout-report' if final else '--job-name=pap-phase-rollout-gate',
        '--output='+str(run/'logs/gate_%j.out'),'--error='+str(run/'logs/gate_%j.err'),str(run/'gate.sh')],text=True).strip().split(';')[0]


def gate(run,final=False):
    run,plan=load(run);summary=report(run)
    if final:return summary
    technical=any(v.get('technical_errors',0) for v in summary['arms'].values())
    valid=len(summary['cases'])==2 and all(v.get('attempted',0)==2 for v in summary['arms'].values())
    fixed_open=any(row['arm']=='fixed' and row.get('result') and row['result'].get('opening_actions',0)>0
                   for case in summary['cases'] for row in case['arms'])
    if technical or not valid or not fixed_open:
        save(run/'gate.json',dict(state='held',technical_errors=technical,complete_pilot=valid,
            fixed_opening_executor_reached=fixed_open,reason='Inspect integration before expanding to ten starts'))
        return summary
    if (run/'expansion_jobs.json').exists():raise FileExistsError('Expansion already submitted')
    array=submit_stage(run,'2-'+str(len(plan['cases'])-1)+'%2')
    save(run/'expansion_jobs.json',dict(array=array))
    report_job=queue_gate(run,array,final=True)
    save(run/'expansion_jobs.json',dict(array=array,report=report_job))
    save(run/'gate.json',dict(state='expanded',array=array,report=report_job))
    return summary


def queue(run):
    run,plan=load(run)
    if (run/'jobs.json').exists():raise FileExistsError('Rollouts already submitted')
    env='source /u/xna8aw/workspace/long-horizon-policy-learning/env.sh\nexport PYTHONPATH="$PHASE_ROLLOUT_RUN/source:$PART_POLICY_ROOT/MolmoBot/MolmoBot:$PART_POLICY_ROOT/molmospaces" PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false\n'
    (run/'worker.sh').write_text('#!/usr/bin/env bash\nset -euo pipefail\n'+env+
        'module load cuda/12.8.1 gcc/12.4.0\nexec "$PART_PYTHON" -u -m navigation_opening.hierarchy.rollouts worker --run "$PHASE_ROLLOUT_RUN" --index "$SLURM_ARRAY_TASK_ID"\n')
    (run/'gate.sh').write_text('#!/usr/bin/env bash\nset -euo pipefail\n'+env+
        'exec "$PART_PYTHON" -u -m navigation_opening.hierarchy.rollouts gate --run "$PHASE_ROLLOUT_RUN" --final "$PHASE_ROLLOUT_FINAL"\n')
    for name in ('worker.sh','gate.sh'):subprocess.run(['bash','-n',str(run/name)],check=True)
    smoke=submit_stage(run,'0-1%2');save(run/'jobs.json',dict(smoke=smoke,cases=len(plan['cases'])))
    controller=queue_gate(run,smoke)
    value=dict(smoke=smoke,gate=controller,cases=len(plan['cases']),arms=list(ARMS),expansion_after_integration_check=True)
    save(run/'jobs.json',value)
    return value


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=('worker','arm','gate','report'))
    p.add_argument('--run',type=Path,required=True);p.add_argument('--index',type=int,default=0)
    p.add_argument('--arm',choices=ARMS);p.add_argument('--endpoint');p.add_argument('--output',type=Path)
    p.add_argument('--final',type=int,default=0);a=p.parse_args()
    if a.command=='worker':worker(a.run,a.index)
    elif a.command=='arm':arm(a.run,a.index,a.arm,a.endpoint,a.output)
    elif a.command=='gate':gate(a.run,bool(a.final))
    else:report(a.run)


if __name__=='__main__':main()
