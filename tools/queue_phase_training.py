"""Freeze and queue the initial observation-phase LoRA experiment."""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import subprocess

from navigation_opening.hierarchy.phase_data import freeze as freeze_dataset
from navigation_opening.missions import digest,save
from navigation_opening.sequences.pilot import load


def queue(run,source_run,dataset,model_preparation,*,model_job=None):
    run=Path(run).resolve();dataset=Path(dataset).resolve();model_preparation=Path(model_preparation).resolve()
    if (run/'train_plan.json').exists() or (run/'jobs.json').exists():
        raise FileExistsError('A frozen training run already exists; preserve it')
    source_run,source_plan=load(source_run)
    ready=json.loads(model_preparation.read_text())
    if ready['state']!='ready' and model_job is None:raise ValueError('A model preparation dependency is required')
    original_pilot=source_run.parent/'replay_train10_20261119_02'
    _,pilot=load(original_pilot)
    debug_houses=[c['source']['house'] for c in pilot['cases']]
    split=freeze_dataset(source_run,dataset,seed=20261121,development_per_instruction=10,
                         forced_development=debug_houses)
    run.mkdir(parents=True,exist_ok=True);(run/'logs').mkdir(exist_ok=True)
    root=Path(__file__).resolve().parents[1]
    shutil.copytree(root/'navigation_opening',run/'source/navigation_opening',
        ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    plan=dict(schema_version=1,repo=ready['repo'],revision=ready['revision'],model_preparation=str(model_preparation),
        dataset=str(dataset),split_sha256=digest(dataset/'split.json'),
        source_run=str(source_run),source_plan_sha256=digest(source_run/'plan.json'),
        source_sha256={str(p.relative_to(run/'source')):digest(p) for p in (run/'source/navigation_opening').rglob('*') if p.is_file()},
        training=dict(seed=20261121,updates=200,smoke_steps=4,gradient_accumulation=8,
            learning_rate=1e-4,rank=16,alpha=32,dropout=.05,warmup_updates=20,
            image_max_side=640,max_tokens=4096,class_balanced_sampling=True),
        supervision='assistant response tokens only',
        inputs='instruction, observed RGB history, non-base joint observations and public action count',
        labels=['navigate','open','finish'],next_skill_masks_used=False,
        teacher_stage='coarse phase labels from recorded-action missions; no optimal planning claim',
        robot_action_models_updated=False,vision_encoder_updated=False,
        development_house_count=20,training_house_count=180,official_val_used=False,
        evaluation='frozen development examples; base model before updates versus final adapter',
        native_environment_modified=False)
    save(run/'train_plan.json',plan);save(run/'receipt.json',dict(train_plan_sha256=digest(run/'train_plan.json')))
    shutil.copy2(__file__,run/'queue_training.py')
    env=Path(ready['environment'])/'bin/python'
    scripts={}
    for stage in ('data','smoke','train'):
        script=run/(stage+'.sh')
        if stage=='data':
            command='exec "$PART_PYTHON" -u -m navigation_opening.hierarchy.phase_data --dataset "$PHASE_DATASET"'
        else:
            command='exec "'+str(env)+'" -u -m navigation_opening.hierarchy.phase_train --run "$PLANNER_RUN"'+(' --smoke' if stage=='smoke' else '')
        script.write_text('''#!/usr/bin/env bash
set -euo pipefail
source /u/xna8aw/workspace/long-horizon-policy-learning/env.sh
export PYTHONPATH="$PLANNER_RUN/source" PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
'''+('module load cuda/12.8.1 gcc/12.4.0\n' if stage!='data' else '')+command+'\n')
        subprocess.run(['bash','-n',str(script)],check=True);scripts[stage]=script
    export='--export=ALL,PLANNER_RUN='+str(run)+',PHASE_DATASET='+str(dataset)
    def submit(args):return subprocess.check_output(['sbatch','--parsable',*args],text=True).strip().split(';')[0]
    data=submit(['--account=xna8aw_base','--partition=cpu','--cpus-per-task=2','--mem=12G','--time=02:00:00',
        export,'--job-name=pap-phase-data','--output='+str(run/'logs/data_%j.out'),'--error='+str(run/'logs/data_%j.err'),str(scripts['data'])])
    jobs=dict(state='data_submitted',model_preparation=model_job,model_weights_ready=ready['state']=='ready',
              data=data,dataset=str(dataset),source_cases=len(split['cases']),
              partition_houses=dict(Counter(c['partition'] for c in split['cases'])),
              train_plan_sha256=digest(run/'train_plan.json'))
    save(run/'jobs.json',jobs)
    dependency='--dependency=afterok:'+data+((':'+str(model_job)) if ready['state']!='ready' else '')
    common=['--account=xna8aw_base','--partition=gpu','--gres=gpu:1','--constraint=a100_80gb|h100_94gb',
            '--cpus-per-task=8','--mem=64G','--no-requeue',export]
    smoke=submit([*common,dependency,'--time=01:00:00','--job-name=pap-phase-smoke',
        '--output='+str(run/'logs/smoke_%j.out'),'--error='+str(run/'logs/smoke_%j.err'),str(scripts['smoke'])])
    jobs.update(state='smoke_submitted',smoke=smoke);save(run/'jobs.json',jobs)
    training=submit([*common,'--dependency=afterok:'+smoke,'--time=08:00:00','--job-name=pap-phase-lora200',
        '--output='+str(run/'logs/train_%j.out'),'--error='+str(run/'logs/train_%j.err'),str(scripts['train'])])
    jobs.update(state='submitted',training=training,optimizer_updates=200,action_models_frozen=True)
    save(run/'jobs.json',jobs)
    return dict(run=str(run),**jobs)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--source-run',type=Path,required=True)
    p.add_argument('--dataset',type=Path,required=True);p.add_argument('--model-preparation',type=Path,required=True)
    p.add_argument('--model-job');a=p.parse_args()
    print(json.dumps(queue(a.run,a.source_run,a.dataset,a.model_preparation,model_job=a.model_job),indent=2))


if __name__=='__main__':main()
