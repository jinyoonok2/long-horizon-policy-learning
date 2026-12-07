"""Freeze both recording campaigns and submit the requested full v2 training."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
import subprocess

from navigation_opening.hierarchy_v2.full_training import Recipe
from navigation_opening.hierarchy_v2.prepare import freeze
from navigation_opening.missions import digest,save


def queue(runs,parent_split,dataset,output,preparation,*,successful_only=False,clean_recordings=None):
    root=Path(__file__).resolve().parents[1];output=Path(output).resolve()
    if output.exists():raise FileExistsError("Preserve prior v2 training runs")
    ready=json.loads(Path(preparation).read_text())
    if ready["state"]!="ready":raise ValueError("Pinned Qwen model is not ready")
    frozen=freeze(runs,parent_split,dataset,successful_only=successful_only,clean_recordings=clean_recordings)
    output.mkdir(parents=True);(output/"logs").mkdir()
    shutil.copytree(root/"navigation_opening",output/"source/navigation_opening",
        ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
    shutil.copy2(__file__,output/"queue_v2_training.py")
    plan=dict(schema="supervisor_v2_decision",dataset=str(Path(dataset).resolve()),
        split_sha256=digest(Path(dataset)/"split.json"),training=asdict(Recipe()),
        training_amount="two complete passes through every Train example plus bounded boundary repeats",
        model_preparation=str(Path(preparation).resolve()),model_preparation_sha256=digest(preparation),
        base_revision=ready["revision"],old_v1_adapter_used=False,
        train_development_house_overlap=False,official_val_used=False,
        successful_only=successful_only,case_selection=frozen['case_selection'],
        expected_selected_recordings=frozen['expected_selected_recordings'],
        clean_recordings=frozen['clean_recordings'],clean_manifest_sha256=frozen['clean_manifest_sha256'],
        label_scope="audited recorded teacher decisions; live MolmoBot transfer unvalidated",
        no_short_training_pilot=True,guard_hours=96,
        source_sha256={str(p.relative_to(output/"source")):digest(p) for p in (output/"source").rglob("*") if p.is_file()})
    save(output/"train_plan.json",plan);save(output/"receipt.json",dict(train_plan_sha256=digest(output/"train_plan.json")))
    prefix='#!/usr/bin/env bash\nset -euo pipefail\nsource /u/xna8aw/workspace/long-horizon-policy-learning/env.sh\nexport PYTHONPATH="$V2_RUN/source" PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false\nexport HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1\ncd "$V2_RUN/source"\n'
    (output/"data.sh").write_text(prefix+
        'exec "$PART_PYTHON" -u -m navigation_opening.hierarchy_v2.prepare --dataset "$V2_DATASET" --workers 8\n')
    (output/"train.sh").write_text(prefix+'module load cuda/12.8.1 gcc/12.4.0\nexec "'+ready["python"]+
        '" -u -m navigation_opening.hierarchy_v2.full_training --run "$V2_RUN"\n')
    for name in ("data.sh","train.sh"):subprocess.run(["bash","-n",str(output/name)],check=True)
    export='--export=ALL,V2_RUN='+str(output)+',V2_DATASET='+str(Path(dataset).resolve())
    def submit(args):return subprocess.check_output(["sbatch","--parsable",*args],text=True).strip().split(';')[0]
    data=submit(['--account=xna8aw_base','--nodes=1','--ntasks=1','--partition=cpu','--cpus-per-task=8','--mem=24G','--time=12:00:00',export,
        '--job-name='+('pap-v2-success-data' if successful_only else 'pap-v2-full-data'),'--output='+str(output/'logs/data_%j.out'),'--error='+str(output/'logs/data_%j.err'),str(output/'data.sh')])
    jobs=dict(data=data,dataset=str(Path(dataset).resolve()),run=str(output),epochs=2,
        all_completed_recordings_requested=not successful_only,successful_only=successful_only,
        selected_recordings=frozen['expected_selected_recordings'],
        training_budget='dataset-sized; no 200-update cap',smoke_training_job=None)
    save(output/"jobs.json",jobs)
    train=submit(['--account=xna8aw_base','--nodes=1','--ntasks=1','--partition=gpu','--gres=gpu:1','--constraint=h100_94gb|a100_80gb',
        '--cpus-per-task=8','--mem=64G','--time=4-00:00:00','--no-requeue','--dependency=afterok:'+data,export,
        '--job-name='+('pap-v2-success-2epochs' if successful_only else 'pap-v2-full-2epochs'),'--output='+str(output/'logs/train_%j.out'),'--error='+str(output/'logs/train_%j.err'),str(output/'train.sh')])
    jobs['training']=train;save(output/"jobs.json",jobs)
    return jobs


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',type=Path,nargs='+',required=True)
    for name in ('parent-split','dataset','output','preparation'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--successful-only',action='store_true')
    p.add_argument('--clean-recordings',type=Path)
    a=p.parse_args();print(json.dumps(queue(a.runs,a.parent_split,a.dataset,a.output,a.preparation,
        successful_only=a.successful_only,clean_recordings=a.clean_recordings),indent=2))


if __name__=='__main__':main()
