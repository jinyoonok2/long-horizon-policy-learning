"""Queue one controlled change to the completed initial phase experiment."""
import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess

from navigation_opening.hierarchy.phase_data import fork_history_dataset
from navigation_opening.missions import digest,save


def queue(parent,run,kind):
    parent=Path(parent).resolve();run=Path(run).resolve()
    if run.exists():raise FileExistsError('Preserve existing experiment')
    original=json.loads((parent/'train_plan.json').read_text())
    completed=json.loads((parent/'initial/summary.json').read_text())
    if completed['state']!='complete' or completed['train_plan_sha256']!=digest(parent/'train_plan.json'):
        raise ValueError('Original model must have completed its unchanged recipe')
    if kind not in ('natural_sampling','wide_history'):raise ValueError('Unknown single-factor experiment')
    run.mkdir(parents=True);(run/'logs').mkdir()
    root=Path(__file__).resolve().parents[1]
    shutil.copytree(root/'navigation_opening',run/'source/navigation_opening',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    plan=copy.deepcopy(original)
    if kind=='natural_sampling':
        dataset=Path(original['dataset'])
        plan['training']['class_balanced_sampling']=False
        change='Only class sampling: natural stored-example frequencies; identical inputs/targets/split/update count'
    else:
        dataset=Path(os.environ['PART_ARTIFACTS_ROOT'])/'prepared/navigation_opening/phase_wide_history_20261122_01'
        fork_history_dataset(original['dataset'],dataset,(20,10,0))
        change='Only visual/joint history spacing: offsets 20,10,0 instead of 2,1,0; identical target observations/split/sampling'
    plan.update(dataset=str(dataset),split_sha256=digest(dataset/'split.json'),
        parent_training_run=str(parent),parent_training_plan_sha256=digest(parent/'train_plan.json'),
        ablation_kind=kind,intended_change=change,
        source_sha256={str(p.relative_to(run/'source')):digest(p) for p in (run/'source/navigation_opening').rglob('*') if p.is_file()})
    save(run/'train_plan.json',plan);save(run/'receipt.json',dict(train_plan_sha256=digest(run/'train_plan.json')))
    shutil.copy2(__file__,run/'queue_ablation.py')
    ready=json.loads(Path(plan['model_preparation']).read_text())
    if ready['state']!='ready':raise ValueError('Base model not staged')
    prefix='#!/usr/bin/env bash\nset -euo pipefail\nsource /u/xna8aw/workspace/long-horizon-policy-learning/env.sh\nexport PYTHONPATH="$PLANNER_RUN/source" PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false\nexport HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1\n'
    for stage in ('data','smoke','train'):
        if stage=='data':
            command=('exec "$PART_PYTHON" -u -m navigation_opening.hierarchy.phase_data --dataset "$PHASE_DATASET"' if kind=='wide_history'
                     else 'test -s "$PHASE_DATASET/dataset.json"')
        else:
            command='module load cuda/12.8.1 gcc/12.4.0\nexec "'+ready['python']+'" -u -m navigation_opening.hierarchy.phase_train --run "$PLANNER_RUN"'+(' --smoke' if stage=='smoke' else '')
        (run/(stage+'.sh')).write_text(prefix+command+'\n')
        subprocess.run(['bash','-n',str(run/(stage+'.sh'))],check=True)
    export='--export=ALL,PLANNER_RUN='+str(run)+',PHASE_DATASET='+str(dataset)
    def submit(args):return subprocess.check_output(['sbatch','--parsable',*args],text=True).strip().split(';')[0]
    data=submit(['--account=xna8aw_base','--partition=cpu','--cpus-per-task=2','--mem=12G','--time=02:00:00',export,
        '--job-name=pap-phase-'+kind+'-data','--output='+str(run/'logs/data_%j.out'),'--error='+str(run/'logs/data_%j.err'),str(run/'data.sh')])
    jobs=dict(kind=kind,parent=str(parent),dataset=str(dataset),data=data,intended_change=change)
    save(run/'jobs.json',jobs)
    common=['--account=xna8aw_base','--partition=gpu','--gres=gpu:1','--constraint=h100_94gb|a100_80gb',
        '--cpus-per-task=8','--mem=64G','--no-requeue',export]
    smoke=submit([*common,'--dependency=afterok:'+data,'--time=01:00:00','--job-name=pap-phase-'+kind+'-smoke',
        '--output='+str(run/'logs/smoke_%j.out'),'--error='+str(run/'logs/smoke_%j.err'),str(run/'smoke.sh')])
    jobs['smoke']=smoke;save(run/'jobs.json',jobs)
    train=submit([*common,'--dependency=afterok:'+smoke,'--time=08:00:00','--job-name=pap-phase-'+kind+'-200',
        '--output='+str(run/'logs/train_%j.out'),'--error='+str(run/'logs/train_%j.err'),str(run/'train.sh')])
    jobs.update(training=train,updates=200,original_checkpoint_unchanged=True)
    save(run/'jobs.json',jobs)
    if kind=='wide_history':
        config=json.loads((root/'navigation_opening/hierarchy/config.json').read_text())
        config['high_level'].update(model='qwen-phase-lora',history_frames=21,history_offsets=[20,10,0])
        config['limits']['history_frames']=21
        save(run/'future_inference_config.json',config)
    return jobs


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parent',type=Path,required=True);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--kind',choices=('natural_sampling','wide_history'),required=True)
    a=p.parse_args();print(json.dumps(queue(a.parent,a.run,a.kind),indent=2))


if __name__=='__main__':main()
