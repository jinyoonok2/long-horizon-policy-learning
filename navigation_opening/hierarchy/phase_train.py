"""Completion-only LoRA training for a frozen observation-phase dataset."""
import argparse
from collections import Counter
from contextlib import nullcontext
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from ..missions import digest,save
from .phase_prompt import PHASES,answer,messages


def supervised_inputs(processor,row,root,*,image_max_side=640,max_length=4096):
    conversation=messages(row['instruction'],row['frames'],root=root,image_max_side=image_max_side)
    inputs=processor.apply_chat_template(conversation,tokenize=True,add_generation_prompt=True,
        enable_thinking=False,return_dict=True,return_tensors='pt')
    prefix=inputs['input_ids'].shape[1]
    target=processor.tokenizer(answer(row['phase'])+processor.tokenizer.eos_token,
                               add_special_tokens=False,return_tensors='pt')['input_ids']
    if prefix+target.shape[1]>max_length:raise ValueError('Sample exceeds token budget; no images were silently truncated')
    original=inputs['input_ids'].shape
    for key,value in list(inputs.items()):
        if torch.is_tensor(value) and value.shape==original:
            if key=='input_ids':extra=target
            elif key=='attention_mask':extra=torch.ones_like(target)
            elif key in ('token_type_ids','mm_token_type_ids'):extra=torch.zeros_like(target)
            else:raise ValueError('Unexpected sequence-aligned processor field: '+key)
            inputs[key]=torch.cat((value,extra),dim=1)
    labels=torch.full_like(inputs['input_ids'],-100);labels[:,prefix:]=target
    if not bool((labels!=-100).any()):raise ValueError('No supervised response tokens')
    inputs['labels']=labels
    return inputs


def metrics(expected,predicted):
    classes=list(PHASES);matrix={a:{b:0 for b in classes+['invalid']} for a in classes}
    for truth,pred in zip(expected,predicted):matrix[truth][pred if pred in classes else 'invalid']+=1
    f1=[]
    for label in classes:
        tp=matrix[label][label];fp=sum(matrix[a][label] for a in classes if a!=label)
        fn=sum(v for key,v in matrix[label].items() if key!=label)
        f1.append(2*tp/max(1,2*tp+fp+fn))
    return dict(examples=len(expected),accuracy=sum(a==b for a,b in zip(expected,predicted))/max(1,len(expected)),
        macro_f1=sum(f1)/len(f1),confusion=matrix,invalid_outputs=sum(p not in classes for p in predicted),
        premature_finish=sum(a!='finish' and b=='finish' for a,b in zip(expected,predicted)))


def evaluate(model,processor,rows,root,output,*,adapter_disabled=False,image_max_side=640):
    model.eval();expected=[];predicted=[];records=[]
    context=model.disable_adapter() if adapter_disabled else nullcontext()
    with context,torch.inference_mode():
        for row in rows:
            prompt=messages(row['instruction'],row['frames'],root=root,image_max_side=image_max_side)
            inputs=processor.apply_chat_template(prompt,tokenize=True,add_generation_prompt=True,
                enable_thinking=False,return_dict=True,return_tensors='pt').to(model.device)
            result=model.generate(**inputs,max_new_tokens=32,do_sample=False,use_cache=True)
            text=processor.tokenizer.decode(result[0,inputs['input_ids'].shape[1]:],skip_special_tokens=True).strip()
            try:
                value=json.loads(text);phase=value['phase'] if set(value)=={'phase'} else None
            except (ValueError,KeyError,TypeError):phase=None
            expected.append(row['phase']);predicted.append(phase)
            records.append(dict(case_id=row['case_id'],observation=row['observation'],truth=row['phase'],prediction=phase,text=text))
    value=metrics(expected,predicted);save(output/'metrics.json',value)
    (output/'predictions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    return value


def sample_indices(rows, steps, accumulation, seed, *, class_balanced=True):
    """Freeze sampling separately from the model/input experiment."""
    counts=Counter(r['phase'] for r in rows)
    weights=torch.tensor([1/counts[r['phase']] if class_balanced else 1. for r in rows],dtype=torch.double)
    return torch.multinomial(weights,steps*accumulation,replacement=True,
                            generator=torch.Generator().manual_seed(seed)).tolist()


def run(folder,smoke=False):
    from transformers import AutoProcessor,Qwen3_5ForConditionalGeneration
    from peft import LoraConfig,get_peft_model
    from importlib.metadata import version
    folder=Path(folder).resolve();plan=json.loads((folder/'train_plan.json').read_text())
    if digest(folder/'train_plan.json')!=json.loads((folder/'receipt.json').read_text())['train_plan_sha256']:
        raise ValueError('Training plan changed')
    if not smoke:
        prior=json.loads((folder/'smoke/summary.json').read_text())
        if prior['state']!='complete' or prior['train_plan_sha256']!=digest(folder/'train_plan.json'):
            raise ValueError('The exact frozen training recipe must pass its GPU smoke test first')
    for name,sha in plan['source_sha256'].items():
        if digest(folder/'source'/name)!=sha:raise ValueError('Frozen training code changed: '+name)
    ready=json.loads(Path(plan['model_preparation']).read_text())
    if ready['state']!='ready' or ready['revision']!=plan['revision']:raise ValueError('Pinned VLM is not ready')
    dataset=Path(plan['dataset']);metadata=json.loads((dataset/'dataset.json').read_text())
    if digest(dataset/'split.json')!=plan['split_sha256'] or metadata['split_sha256']!=plan['split_sha256']:
        raise ValueError('Prepared dataset does not match the frozen split')
    for name,sha in metadata['files_sha256'].items():
        if digest(dataset/name)!=sha:raise ValueError('Prepared dataset changed')
    image_manifest=json.loads((dataset/'image_manifest.json').read_text())
    for name,entry in image_manifest.items():
        if digest(dataset/name)!=entry['sha256']:raise ValueError('Prepared image changed: '+name)
    train=[json.loads(line) for line in (dataset/'train.jsonl').read_text().splitlines()]
    dev=[json.loads(line) for line in (dataset/'development.jsonl').read_text().splitlines()]
    if {r['house'] for r in train}&{r['house'] for r in dev}:raise ValueError('House leakage')
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise RuntimeError('One allocated CUDA GPU is required')
    if not torch.cuda.is_bf16_supported():raise RuntimeError('BF16-capable GPU required')
    output=folder/('smoke' if smoke else 'initial');output.mkdir(exist_ok=False)
    config=plan['training'];seed=config['seed'];random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    save(output/'status.json',dict(state='loading_model'))
    started=time.perf_counter()
    processor=AutoProcessor.from_pretrained(ready['path'],local_files_only=True)
    model=Qwen3_5ForConditionalGeneration.from_pretrained(ready['path'],local_files_only=True,
        dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa')
    names=[name for name,module in model.named_modules() if isinstance(module,torch.nn.Linear)
           and 'language_model' in name and name.rsplit('.',1)[-1] in ('q_proj','k_proj','v_proj','o_proj')]
    if not names:raise RuntimeError('No language attention projections matched the pinned architecture')
    model=get_peft_model(model,LoraConfig(r=config['rank'],lora_alpha=config['alpha'],
        lora_dropout=config['dropout'],target_modules=names,bias='none',task_type='CAUSAL_LM'))
    trainable=[(name,p) for name,p in model.named_parameters() if p.requires_grad]
    if not trainable or any('lora_' not in name or 'visual' in name for name,p in trainable):
        raise RuntimeError('Only language LoRA parameters may be trained')
    model.config.use_cache=False
    if hasattr(model.config,'text_config'):model.config.text_config.use_cache=False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    model.enable_input_require_grads()
    save(output/'receipt.json',dict(model=plan['repo'],revision=plan['revision'],dataset=str(dataset),
        dataset_sha256=digest(dataset/'dataset.json'),train_examples=len(train),development_examples=len(dev),
        trainable_parameters=sum(p.numel() for _,p in trainable),target_modules=names,
        environment={name:version(name) for name in ('torch','transformers','peft')},
        gpu=torch.cuda.get_device_name(),smoke=smoke,no_next_skill_masks=True,
        vision_encoder_frozen=True,base_weights_frozen=True,action_model_trained=False))
    eval_rows=dev
    if smoke:
        eval_rows=[next(r for r in dev if r['phase']==phase) for phase in PHASES]
    baseline=None
    if not smoke:
        (output/'base_evaluation').mkdir()
        save(output/'status.json',dict(state='base_evaluation'))
        baseline=evaluate(model,processor,eval_rows,dataset,output/'base_evaluation',adapter_disabled=True,
                          image_max_side=config['image_max_side'])
    steps=config['smoke_steps'] if smoke else config['updates']
    accumulation=2 if smoke else config['gradient_accumulation']
    selected=sample_indices(train,steps,accumulation,seed,
                            class_balanced=config.get('class_balanced_sampling',True))
    save(output/'sampling.json',dict(class_balanced=config.get('class_balanced_sampling',True),
        stored_counts=dict(Counter(r['phase'] for r in train)),
        drawn_counts=dict(Counter(train[i]['phase'] for i in selected))))
    optimizer=torch.optim.AdamW([p for _,p in trainable],lr=config['learning_rate'],weight_decay=.01)
    optimizer.zero_grad(set_to_none=True);model.train();losses=[]
    save(output/'status.json',dict(state='training',updates=steps))
    with (output/'training.jsonl').open('x') as log:
        for step in range(steps):
            total=0.
            for offset in range(accumulation):
                row=train[selected[step*accumulation+offset]]
                inputs=supervised_inputs(processor,row,dataset,image_max_side=config['image_max_side'],max_length=config['max_tokens'])
                inputs={key:value.to(model.device) if torch.is_tensor(value) else value for key,value in inputs.items()}
                loss=model(**inputs,use_cache=False).loss
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss')
                (loss/accumulation).backward();total+=float(loss.detach())/accumulation
            norm=torch.nn.utils.clip_grad_norm_([p for _,p in trainable],1.)
            if not torch.isfinite(norm) or float(norm)==0.:raise RuntimeError('LoRA gradient is nonfinite or zero')
            scale=min(1.,(step+1)/max(1,config['warmup_updates']))*(1.-.9*step/max(1,steps))
            for group in optimizer.param_groups:group['lr']=config['learning_rate']*scale
            optimizer.step();optimizer.zero_grad(set_to_none=True);losses.append(total)
            value=dict(update=step+1,loss=total,gradient_norm=float(norm),
                elapsed_seconds=time.perf_counter()-started,peak_vram_bytes=torch.cuda.max_memory_allocated())
            log.write(json.dumps(value)+'\n');log.flush()
            save(output/'status.json',dict(state='training',**value))
            if (step+1)%50==0:
                model.save_pretrained(output/f'adapter_step_{step+1}',save_embedding_layers=False)
    adapter=output/'adapter';model.save_pretrained(adapter,save_embedding_layers=False);processor.save_pretrained(adapter)
    (output/'adapted_evaluation').mkdir();save(output/'status.json',dict(state='adapted_evaluation'))
    adapted=evaluate(model,processor,eval_rows,dataset,output/'adapted_evaluation',image_max_side=config['image_max_side'])
    summary=dict(state='complete',smoke=smoke,updates=steps,baseline=baseline,adapted=adapted,
        train_plan_sha256=digest(folder/'train_plan.json'),revision=plan['revision'],
        first_loss=losses[0],last_loss=losses[-1],elapsed_seconds=time.perf_counter()-started,
        adapter=str(adapter),peak_vram_bytes=torch.cuda.max_memory_allocated(),
        robot_actions_trained=False,robot_rollouts_executed=False,official_evaluation_used=False)
    save(output/'summary.json',summary);save(output/'status.json',summary)
    print(json.dumps(summary,indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
    try:run(args.run,args.smoke)
    except BaseException as error:
        output=args.run/('smoke' if args.smoke else 'initial');output.mkdir(parents=True,exist_ok=True)
        save(output/'status.json',dict(state='error',error_type=type(error).__name__,error=str(error)));raise


if __name__=='__main__':main()
