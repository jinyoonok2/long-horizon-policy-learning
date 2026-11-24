"""CPU-only final data and Qwen processor gate for the LRL v2 export."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

import torch

from ..missions import digest,save
from .data import load_indices,supervised_inputs
from .full_training import Recipe,epoch_orders
from .lrl_prepare import PROFILE


def validate(dataset,preparation,output):
    dataset=Path(dataset);receipt=json.loads((dataset/'dataset.json').read_text())
    split=json.loads((dataset/'split.json').read_text())
    if receipt['profile']!=PROFILE or receipt['split_sha256']!=digest(dataset/'split.json'):
        raise ValueError('LRL export identity mismatch')
    for name,expected in receipt['files_sha256'].items():
        if digest(dataset/name)!=expected:raise ValueError('Prepared index changed')
    train,dev=load_indices(dataset/'train.jsonl',dataset/'development.jsonl')
    allowed={c['case_id']:c for c in split['cases']}
    if {row['case_id'] for row in train+dev}!=set(allowed):raise ValueError('Selected cases changed')
    seen_images=set()
    for row in train+dev:
        case=allowed[row['case_id']];packet=row['inputs'];i=row['observation']
        if row['label_profile']!=PROFILE or row['house']!=case['house'] or row['partition']!=case['partition']:
            raise ValueError('Case identity/profile mismatch')
        if i>case['first_success'] or packet['action_count']!=i:raise ValueError('Post-success observation or wrong action index')
        if any(c['action_count']>=i for c in packet['recent_commands']):raise ValueError('Current/future command leakage')
        history=packet['observation_history']
        if [f['action_count'] for f in history]!=sorted({f['action_count'] for f in history}):
            raise ValueError('History must be chronological and unique')
        if any(f['action_count']>i for f in history):raise ValueError('Future image leakage')
        for frame in history:
            if 'base' in frame['joints']:raise ValueError('World/base coordinates in supervisor inputs')
            for image in frame['cameras'].values():seen_images.add(image)
    images=json.loads((dataset/'image_manifest.json').read_text())
    if set(images)!=seen_images:raise ValueError('Prepared image membership differs from model inputs')
    for name,info in images.items():
        if (dataset/name).stat().st_size!=info['size']:raise ValueError('Missing/incomplete prepared image')
    ready=json.loads(Path(preparation).read_text())
    if ready['state']!='ready':raise ValueError('Pinned Qwen processor unavailable')
    from transformers import AutoProcessor
    processor=AutoProcessor.from_pretrained(ready['path'],local_files_only=True)
    examples=[]
    for partition,rows in [('train',train),('development',dev)]:
        for command in ['navigate','continue','open','finish']:
            row=next((r for r in rows if r['target']['command']==command and r['observation']>=20),None)
            if row is None:row=next(r for r in rows if r['target']['command']==command)
            batch=supervised_inputs(processor,row,dataset)
            count=int((batch['labels']!=-100).sum())
            if count<1:raise ValueError('Missing response-only supervision')
            examples.append(dict(partition=partition,case_id=row['case_id'],command=command,
                observation=row['observation'],input_target_tokens=int(batch['input_ids'].shape[1]),
                supervised_tokens=count,images=sum(len(f['cameras']) for f in row['inputs']['observation_history'])))
    recipe=Recipe();orders=epoch_orders(train,recipe)
    value=dict(state='ready',profile=PROFILE,train_examples=len(train),development_examples=len(dev),
        partition_recordings=receipt['partition_recordings'],train_houses=len(receipt['houses']['train']),
        development_houses=len(receipt['houses']['development']),train_development_house_overlap=False,
        counts={p:dict(Counter(r['target']['command'] for r in rows)) for p,rows in [('train',train),('development',dev)]},
        expected_training_updates=sum(math.ceil(len(order)/recipe.accumulation) for order in orders),
        epochs=recipe.epochs,examples=examples,maximum_checked_tokens=max(x['input_target_tokens'] for x in examples),
        source_recordings_modified=False,old_replay_dataset_used=False,base_revision=ready['revision'],
        phase_oracle_inputs=False,simulator_rollouts_executed=False,model_weights_loaded=False,
        dataset_sha256=digest(dataset/'dataset.json'),split_sha256=digest(dataset/'split.json'))
    save(output,value);return value


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['dataset','preparation','output']:parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args();print(json.dumps(validate(args.dataset,args.preparation,args.output),indent=2))


if __name__=='__main__':main()
