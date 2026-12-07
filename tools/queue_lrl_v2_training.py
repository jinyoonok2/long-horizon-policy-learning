"""Queue a fresh full v2 Qwen run on the imported LRL expert corpus."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import subprocess

from navigation_opening.hierarchy_v2.full_training import Recipe
from navigation_opening.hierarchy_v2.lrl_prepare import PROFILE
from navigation_opening.missions import digest,save


def queue(dataset,output,preparation,allocations=3):
    root=Path(__file__).resolve().parents[1];dataset=Path(dataset).resolve();output=Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve previous training runs')
    frozen=json.loads((dataset/'split.json').read_text());ready=json.loads(Path(preparation).read_text())
    if frozen['profile']!=PROFILE or ready['state']!='ready':raise ValueError('Frozen LRL data and ready Qwen base required')
    if digest(frozen['source_corpus_manifest'])!=frozen['source_corpus_manifest_sha256']:
        raise ValueError('Imported LRL source changed')
    output.mkdir(parents=True);(output/'logs').mkdir()
    shutil.copytree(root/'navigation_opening',output/'source/navigation_opening',
        ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copy2(__file__,output/'queue_lrl_v2_training.py')
    plan=dict(schema='supervisor_v2_decision',dataset=str(dataset),dataset_profile=PROFILE,
        split_sha256=digest(dataset/'split.json'),training=asdict(Recipe()),
        training_amount='two complete epochs over all eligible Train examples plus bounded boundary repeats',
        model_preparation=str(Path(preparation).resolve()),model_preparation_sha256=digest(preparation),
        base_revision=ready['revision'],fresh_lora_from_pinned_base=True,old_v1_adapter_used=False,
        old_replay_adapter_used=False,train_development_house_overlap=False,official_val_used=False,
        lrl_validation_previously_used=True,successful_only=True,case_selection=frozen['case_selection'],
        expected_selected_recordings=frozen['expected_selected_recordings'],clean_recordings=None,
        source_corpus_manifest=frozen['source_corpus_manifest'],source_corpus_manifest_sha256=frozen['source_corpus_manifest_sha256'],
        label_scope=frozen['label_scope'],final_alignment_owner='navigate',opening_internal_approach_owner='open',
        no_short_training_pilot=True,guard_hours_per_allocation=96,maximum_allocations=allocations,
        resume_policy='same run/checkpoints after TIMEOUT, PREEMPTED or NODE_FAIL only; skip if already complete',
        source_sha256={str(p.relative_to(output/'source')):digest(p) for p in (output/'source').rglob('*') if p.is_file()})
    save(output/'train_plan.json',plan);save(output/'receipt.json',dict(train_plan_sha256=digest(output/'train_plan.json')))
    prefix='''#!/usr/bin/env bash
set -euo pipefail
source /u/xna8aw/workspace/long-horizon-policy-learning/env.sh
export PYTHONPATH="$V2_RUN/source" PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1
cd "$V2_RUN/source"
'''
    data_script=prefix+'''"$PART_PYTHON" -u -m navigation_opening.hierarchy_v2.lrl_prepare --dataset "$V2_DATASET" --workers 8
"'''+ready['python']+'''" -u -m navigation_opening.hierarchy_v2.lrl_preflight --dataset "$V2_DATASET" --preparation "'''+str(Path(preparation).resolve())+'''" --output "$V2_RUN/preflight.json"
'''
    train_script=prefix+'''if [[ -f "$V2_RUN/training/summary.json" ]]; then
  "$PART_PYTHON" -c 'import json,os; from pathlib import Path; assert json.loads((Path(os.environ["V2_RUN"])/"training/summary.json").read_text())["state"]=="complete"; print("Training already complete; continuation allocation skipped")'
  exit 0
fi
if [[ -n "${V2_PREVIOUS:-}" ]]; then
  "$PART_PYTHON" -c 'import os,subprocess; result=subprocess.check_output(["sacct","-X","-j",os.environ["V2_PREVIOUS"],"-n","-P","-o","State"],text=True); states=[s.split("|")[0].split()[0] for s in result.splitlines() if s.strip()]; assert states and states[0] in {"TIMEOUT","PREEMPTED","NODE_FAIL","BOOT_FAIL"}, "Predecessor did not have an automatic-resume condition: "+repr(states)'
fi
module load cuda/12.8.1 gcc/12.4.0
exec "'''+ready['python']+'''" -u -m navigation_opening.hierarchy_v2.full_training --run "$V2_RUN"
'''
    (output/'data.sh').write_text(data_script);(output/'train.sh').write_text(train_script)
    for name in ['data.sh','train.sh']:subprocess.run(['bash','-n',str(output/name)],check=True)
    export='--export=ALL,V2_RUN='+str(output)+',V2_DATASET='+str(dataset)
    def submit(args):return subprocess.check_output(['sbatch','--parsable',*args],text=True).strip().split(';')[0]
    data=submit(['--account=xna8aw_base','--nodes=1','--ntasks=1','--partition=cpu','--cpus-per-task=8',
        '--mem=32G','--time=12:00:00',export,'--job-name=pap-v2-lrl-data',
        '--output='+str(output/'logs/data_%j.out'),'--error='+str(output/'logs/data_%j.err'),str(output/'data.sh')])
    jobs=dict(data=data,training=None,continuations=[],dataset=str(dataset),run=str(output),epochs=2,
        original_source_recordings=601,selected_recordings=frozen['expected_selected_recordings'],
        source_partition_recordings=frozen['selected_partition_recordings'],training_budget='two full epochs; no update cap',
        independent_models=1,guard_hours_per_allocation=96)
    save(output/'jobs.json',jobs)
    previous=None
    for attempt in range(allocations):
        dependency='afterok:'+data if previous is None else 'afterany:'+previous
        job=submit(['--account=xna8aw_base','--nodes=1','--ntasks=1','--partition=gpu','--gres=gpu:1',
            '--constraint=h100_94gb|a100_80gb','--cpus-per-task=8','--mem=64G','--time=4-00:00:00','--no-requeue',
            '--dependency='+dependency,export+',V2_PREVIOUS='+(previous or ''),
            '--job-name=pap-v2-lrl-2epochs'+('' if attempt==0 else '-resume'+str(attempt)),
            '--output='+str(output/'logs/train_%j.out'),'--error='+str(output/'logs/train_%j.err'),str(output/'train.sh')])
        if attempt==0:jobs['training']=job
        else:jobs['continuations'].append(job)
        previous=job;save(output/'jobs.json',jobs)
    return jobs


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['dataset','output','preparation']:parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--allocations',type=int,default=3);args=parser.parse_args()
    print(json.dumps(queue(args.dataset,args.output,args.preparation,args.allocations),indent=2))


if __name__=='__main__':main()
