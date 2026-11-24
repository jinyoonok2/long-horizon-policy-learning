"""Audit opening-phase regressions without changing the model or its inputs."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import h5py
import numpy as np
import torch
from navigation_opening.missions import digest,save


def audit(training_run,output):
    training_run=Path(training_run);output=Path(output);output.mkdir(parents=True,exist_ok=False)
    plan=json.loads((training_run/'train_plan.json').read_text());dataset=Path(plan['dataset'])
    metadata=json.loads((dataset/'dataset.json').read_text());episodes={e['case_id']:e for e in metadata['episodes']}
    train=list(map(json.loads,(dataset/'train.jsonl').read_text().splitlines()))
    dev=list(map(json.loads,(dataset/'development.jsonl').read_text().splitlines()))
    def predictions(name):
        return {(r['case_id'],r['observation']):r for r in map(json.loads,(training_run/f'initial/{name}_evaluation/predictions.jsonl').read_text().splitlines())}
    base,adapted=predictions('base'),predictions('adapted')
    counts=Counter(r['phase'] for r in train)
    weights=torch.tensor([1/counts[r['phase']] for r in train],dtype=torch.double)
    choices=torch.multinomial(weights,plan['training']['updates']*plan['training']['gradient_accumulation'],replacement=True,
        generator=torch.Generator().manual_seed(plan['training']['seed'])).tolist()
    drawn=Counter(train[i]['phase'] for i in choices)
    details=[];by_position=defaultdict(Counter);by_house=defaultdict(Counter)
    for case_id in sorted({r['case_id'] for r in dev}):
        with h5py.File(episodes[case_id]['source_recording'],'r') as f:
            skills=[str(f['transitions'][key].attrs['skill']) for key in sorted(f['transitions'])]
            opening=[i for i,s in enumerate(skills) if s=='replay_opening']
            for row in [r for r in dev if r['case_id']==case_id and r['phase']=='open']:
                key=(case_id,row['observation']);b=base[key]['prediction'];a=adapted[key]['prediction']
                observation=f['observations'][f"{row['observation']:06d}"]
                scoring=observation['scoring']
                score={name:scoring[name][()].item() for name in scoring if scoring[name].shape==() and scoring[name].dtype.kind in 'biuf'}
                fraction=(row['observation']-opening[0])/max(1,opening[-1]-opening[0])
                location='first' if row['observation']==opening[0] else 'last' if row['observation']==opening[-1] else 'middle'
                detail=dict(case_id=case_id,house=row['house'],observation=row['observation'],
                    stage_fraction=fraction,stage_location=location,base=b,adapted=a,
                    base_correct=b=='open',adapted_correct=a=='open',scoring=score,
                    original_recording_success=row['source_outcome'],latest_images=row['frames'][-1]['cameras'])
                details.append(detail)
                for name,pred in [('base',b),('adapted',a)]:
                    by_position[location][name+'_correct']+=pred=='open'
                    by_position[location][name+'_as_'+str(pred)]+=1
                    by_house[str(row['house'])][name+'_correct']+=pred=='open'
                by_position[location]['examples']+=1;by_house[str(row['house'])]['examples']+=1
    newly_wrong=[x for x in details if x['base_correct'] and not x['adapted_correct']]
    newly_right=[x for x in details if not x['base_correct'] and x['adapted_correct']]
    summary=dict(training_run=str(training_run),train_plan_sha256=digest(training_run/'train_plan.json'),
        dataset_sha256=digest(dataset/'dataset.json'),stored_training_counts=dict(counts),actual_training_draws=dict(drawn),
        stored_finish_fraction=counts['finish']/len(train),drawn_finish_fraction=drawn['finish']/len(choices),
        opening_examples=len(details),base_correct=sum(x['base_correct'] for x in details),
        adapted_correct=sum(x['adapted_correct'] for x in details),newly_wrong=len(newly_wrong),newly_right=len(newly_right),
        opening_confusions=dict(Counter(x['adapted'] for x in details)),
        by_stage_position={k:dict(v) for k,v in by_position.items()},by_house={k:dict(v) for k,v in by_house.items()},
        false_finish_scoring=[dict(case_id=x['case_id'],observation=x['observation'],
            stage_fraction=x['stage_fraction'],scoring=x['scoring']) for x in details if x['adapted']=='finish'],
        hypotheses=['Equal-class sampling shifts the label prior; test identical-input natural-frequency training.',
            'Early/late opening observations may be ambiguous under teacher-stage labels; inspect scored images.',
            'Only 16 development houses and one training seed; do not attribute the regression to one cause yet.'],
        causal_claim_established=False,scoring_was_used_only_for_posthoc_audit=True)
    save(output/'opening_audit.json',summary);save(output/'opening_examples.json',details)
    print(json.dumps(summary,indent=2))
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--training-run',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();audit(a.training_run,a.output)


if __name__=='__main__':main()
