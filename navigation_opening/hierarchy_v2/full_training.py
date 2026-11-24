"""Full-corpus v2 LoRA training with complete epoch coverage and resumption."""
import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import fcntl
import json
import math
import os
from pathlib import Path
import random
import shutil
import time

import numpy as np
import torch

from ..missions import digest, save
from .data import SCHEMA, load_indices, supervised_inputs
from .prepare import PROFILE
from .lrl_prepare import PROFILE as LRL_PROFILE
from .training import evaluate


@dataclass(frozen=True)
class Recipe:
    epochs: int = 2
    accumulation: int = 8
    boundary_repeats: int = 4
    learning_rate: float = 1e-4
    rank: int = 16
    alpha: int = 32
    dropout: float = .05
    warmup_updates: int = 20
    checkpoint_updates: int = 250
    seed: int = 20261122

    def __post_init__(self):
        if any(type(v) is not int or v < 1 for v in (self.epochs,self.accumulation,self.boundary_repeats,
                self.rank,self.alpha,self.warmup_updates,self.checkpoint_updates)):
            raise ValueError("Positive training counts required")
        if not np.isfinite(self.learning_rate) or self.learning_rate<=0 or not 0<=self.dropout<1:
            raise ValueError("Invalid learning rate or dropout")


def epoch_orders(rows, recipe):
    boundary=[i for i,r in enumerate(rows) if r["target"]["command"] in ("open","finish")]
    # Every real row appears at least once per epoch. Rare boundaries receive
    # a bounded repeat count; there is no inverse-class sampler or dropped tail.
    orders=[]
    for epoch in range(recipe.epochs):
        values=list(range(len(rows)))+boundary*(recipe.boundary_repeats-1)
        random.Random(recipe.seed+epoch).shuffle(values)
        orders.append(values)
    return orders


def evaluation_metrics(model, processor, rows, root, output):
    metrics=evaluate(model,processor,rows,root,output)
    matrix=metrics["confusion"]; details={}; f1=[]
    for label,truths in matrix.items():
        support=sum(truths.values());tp=truths[label]
        predicted=sum(row.get(label,0) for row in matrix.values())
        precision=tp/predicted if predicted else 0.
        recall=tp/support if support else 0.
        score=2*precision*recall/(precision+recall) if precision+recall else 0.
        details[label]=dict(support=support,precision=precision,recall=recall,f1=score)
        if support:f1.append(score)
    negatives=sum(sum(row.values()) for label,row in matrix.items() if label!="finish")
    metrics.update(command_metrics=details,macro_f1=sum(f1)/len(f1),
        incorrect_finish_rate=metrics["incorrect_finish"]/negatives if negatives else 0.,
        absent_training_commands=[label for label,d in details.items() if not d["support"]],
        rollout_success_measured=False)
    save(output/"metrics.json",metrics)
    return metrics


def dataset_profile(plan, receipt):
    expected=plan.get("dataset_profile",PROFILE)
    if expected not in {PROFILE,LRL_PROFILE} or receipt["profile"]!=expected:
        raise ValueError("Completed v2 dataset must match the declared supervision profile")
    return expected


def _train(run):
    run=Path(run).resolve();plan_path=run/"train_plan.json";plan=json.loads(plan_path.read_text())
    recipe=Recipe(**plan["training"]);dataset=Path(plan["dataset"])
    for name,expected in plan["source_sha256"].items():
        if digest(run/"source"/name)!=expected:raise ValueError("Frozen training source changed: "+name)
    if digest(plan["model_preparation"])!=plan["model_preparation_sha256"]:
        raise ValueError("Model preparation receipt changed")
    receipt=json.loads((dataset/"dataset.json").read_text())
    profile=dataset_profile(plan,receipt)
    if receipt["split_sha256"]!=digest(dataset/"split.json"):
        raise ValueError("Completed v2 decision dataset required")
    if profile==LRL_PROFILE:
        source=Path(plan["source_corpus_manifest"])
        if (receipt.get("source_corpus_manifest")!=str(source)
                or digest(source)!=plan["source_corpus_manifest_sha256"]
                or receipt.get("source_corpus_manifest_sha256")!=plan["source_corpus_manifest_sha256"]):
            raise ValueError("LRL source manifest changed")
        source_manifest=json.loads(source.read_text())
        expected_cases={c["case_id"] for c in source_manifest["cases"] if c["eligible"]}
        if {e["case_id"] for e in receipt["episodes"]}!=expected_cases:
            raise ValueError("LRL export changed eligible source membership")
    for name,expected in receipt["files_sha256"].items():
        if digest(dataset/name)!=expected:raise ValueError("Prepared data changed: "+name)
    rows,dev=load_indices(dataset/"train.jsonl",dataset/"development.jsonl")
    if plan.get('clean_recordings'):
        clean=Path(plan['clean_recordings']).resolve()
        if (receipt.get('clean_recordings')!=str(clean)
                or receipt.get('clean_manifest_sha256')!=plan['clean_manifest_sha256']
                or digest(clean/'manifest.json')!=plan['clean_manifest_sha256']):
            raise ValueError('Training data does not originate from the frozen clean corpus')
        if any(not Path(e['source_recording']).resolve().is_relative_to(clean) for e in receipt['episodes']):
            raise ValueError('A training recording lies outside the clean corpus')
    if plan.get('successful_only'):
        if (not receipt.get('successful_only') or receipt['completed_recordings']!=plan['expected_selected_recordings']
                or receipt['successful_recordings']!=receipt['completed_recordings']
                or any(not e.get('success') or 'excluded' in e for e in receipt['episodes'])):
            raise ValueError('This training run permits successful missions only')
        allowed={e['case_id'] for e in receipt['episodes']}
        if {r['case_id'] for r in rows+dev}!=allowed:
            raise ValueError('Training indices differ from the successful mission selection')
    if any(r.get("label_profile")!=profile for r in rows+dev):
        raise ValueError("Unexpected supervision profile")
    orders=epoch_orders(rows,recipe)
    batches=[(epoch,indices[i:i+recipe.accumulation]) for epoch,indices in enumerate(orders)
             for i in range(0,len(indices),recipe.accumulation)]
    ready=json.loads(Path(plan["model_preparation"]).read_text())
    if ready["state"]!="ready":raise ValueError("Pinned base model is not staged")
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("One allocated BF16 GPU required")
    output=run/"training";output.mkdir(exist_ok=True)
    owner=(output/"worker.lock").open("a")
    fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (output/"summary.json").exists():raise FileExistsError("This full training run is already complete")
    identity=dict(plan_sha256=digest(plan_path),dataset_sha256=digest(dataset/"dataset.json"))
    previous=output/"identity.json"
    if previous.exists() and json.loads(previous.read_text())!=identity:
        raise ValueError("Cannot resume with a changed training plan or dataset")
    save(previous,identity)
    os.environ["HF_DEACTIVATE_ASYNC_LOAD"]="1"
    torch.cuda.init();torch.zeros(1,device="cuda");torch.cuda.synchronize()
    from transformers import AutoProcessor,Qwen3_5ForConditionalGeneration
    from peft import LoraConfig,get_peft_model
    from peft.utils import load_peft_weights,set_peft_model_state_dict
    random.seed(recipe.seed);np.random.seed(recipe.seed);torch.manual_seed(recipe.seed)
    save(output/"status.json",dict(state="loading_model",total_updates=len(batches),epochs=recipe.epochs))
    processor=AutoProcessor.from_pretrained(ready["path"],local_files_only=True)
    model=Qwen3_5ForConditionalGeneration.from_pretrained(ready["path"],local_files_only=True,
        dtype=torch.bfloat16,device_map={"":0},attn_implementation="sdpa",disable_mmap=True)
    names=[n for n,module in model.named_modules() if isinstance(module,torch.nn.Linear)
        and "language_model" in n and n.rsplit(".",1)[-1] in ("q_proj","k_proj","v_proj","o_proj")]
    if not names:raise RuntimeError("No target language projections")
    model=get_peft_model(model,LoraConfig(r=recipe.rank,lora_alpha=recipe.alpha,lora_dropout=recipe.dropout,
        target_modules=names,bias="none",task_type="CAUSAL_LM"))
    params=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
    if any("lora_" not in n or "visual" in n for n,p in params):raise RuntimeError("Unexpected unfrozen weights")
    model.config.use_cache=False
    if hasattr(model.config,"text_config"):model.config.text_config.use_cache=False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    model.enable_input_require_grads()
    optimizer=torch.optim.AdamW([p for n,p in params],lr=recipe.learning_rate,weight_decay=.01)
    save(output/"receipt.json",dict(**identity,schema=SCHEMA,profile=profile,training=asdict(recipe),
        train_examples=len(rows),development_examples=len(dev),total_updates=len(batches),
        epoch_draws=[len(v) for v in orders],unique_examples_per_epoch=len(rows),
        stored_counts=dict(Counter(r["target"]["command"] for r in rows)),
        epoch_drawn_counts=dict(Counter(rows[i]["target"]["command"] for i in orders[0])),
        trainable_parameters=sum(p.numel() for n,p in params),trainable_modules=names,
        base_revision=ready["revision"],old_adapter_used=False,
        label_scope=receipt["label_scope"],live_molmobot_readiness_validated=False,
        successful_only=plan.get('successful_only',False),clean_recordings=plan.get('clean_recordings'),
        official_val_used=False,whole_system_observation_only=False))
    start=0; positive_gradients=0; zero_gradients=0
    checkpoints=sorted((output/"checkpoints").glob("*/state.json")) if (output/"checkpoints").exists() else []
    if checkpoints:
        folder=checkpoints[-1].parent;state=json.loads((folder/"state.json").read_text())
        if state["identity"]!=identity:raise ValueError("Checkpoint provenance mismatch")
        for file,expected in state["sha256"].items():
            if digest(folder/file)!=expected:raise ValueError("Checkpoint content changed")
        set_peft_model_state_dict(model,load_peft_weights(str(folder/"adapter"),device="cpu"))
        resumed=torch.load(folder/"optimizer.pt",map_location="cpu",weights_only=False)
        optimizer.load_state_dict(resumed["optimizer"])
        torch.set_rng_state(resumed["torch_rng"]);torch.cuda.set_rng_state_all(resumed["cuda_rng"])
        start=state["update"];positive_gradients=state["positive_gradients"];zero_gradients=state["zero_gradients"]
    def checkpoint(update):
        folder=output/"checkpoints"/f"{update:06d}";folder.mkdir(parents=True,exist_ok=True)
        model.save_pretrained(folder/"adapter",save_embedding_layers=False)
        torch.save(dict(optimizer=optimizer.state_dict(),torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all()),folder/"optimizer.pt")
        files=list((folder/"adapter").glob("*"))+[folder/"optimizer.pt"]
        save(folder/"state.json",dict(identity=identity,update=update,positive_gradients=positive_gradients,
            zero_gradients=zero_gradients,sha256={str(p.relative_to(folder)):digest(p) for p in files if p.is_file()}))
        return folder
    base_path=output/"base_evaluation"
    if not (base_path/"metrics.json").exists():
        if base_path.exists():shutil.rmtree(base_path)  # incomplete evaluation only, inside this owned run
        save(output/"status.json",dict(state="base_evaluation",development_examples=len(dev)))
        with model.disable_adapter():evaluation_metrics(model,processor,dev,dataset,base_path)
    began=time.perf_counter()
    with (output/"training.jsonl").open("a") as stream:
        model.train();optimizer.zero_grad(set_to_none=True)
        for step in range(start,len(batches)):
            epoch,indices=batches[step];loss_sum=0.
            for i in indices:
                inputs=supervised_inputs(processor,rows[i],dataset)
                inputs={k:v.to(model.device) if torch.is_tensor(v) else v for k,v in inputs.items()}
                loss=model(**inputs,use_cache=False).loss
                if not torch.isfinite(loss):raise RuntimeError("Nonfinite training loss")
                (loss/len(indices)).backward();loss_sum+=float(loss.detach())/len(indices)
            norm=torch.nn.utils.clip_grad_norm_([p for n,p in params],1.)
            if not torch.isfinite(norm):raise RuntimeError("Nonfinite adapter gradient")
            positive_gradients+=int(float(norm)>0);zero_gradients+=int(float(norm)==0)
            scale=min(1.,(step+1)/recipe.warmup_updates)*(1-.9*step/max(1,len(batches)))
            for group in optimizer.param_groups:group["lr"]=recipe.learning_rate*scale
            optimizer.step();optimizer.zero_grad(set_to_none=True)
            record=dict(state="training",update=step+1,total_updates=len(batches),epoch=epoch+1,
                epochs=recipe.epochs,loss=loss_sum,gradient_norm=float(norm),learning_rate=optimizer.param_groups[0]["lr"],
                elapsed_seconds=time.perf_counter()-began,peak_vram_bytes=int(torch.cuda.max_memory_allocated()))
            stream.write(json.dumps(record)+"\n");stream.flush();save(output/"status.json",record)
            epoch_end=step+1==len(batches) or batches[step+1][0]!=epoch
            if (step+1)%recipe.checkpoint_updates==0 or epoch_end:checkpoint(step+1)
            if epoch_end:
                eval_dir=output/f"epoch_{epoch+1:02d}_evaluation"
                if eval_dir.exists():shutil.rmtree(eval_dir) # only an interrupted evaluation of this checkpoint
                save(output/"status.json",dict(state="development_evaluation",epoch=epoch+1,update=step+1))
                evaluation_metrics(model,processor,dev,dataset,eval_dir)
                model.train()
    # An interruption between a saved epoch checkpoint and its evaluation must
    # not cause the evaluation to be silently skipped on resume.
    candidates=[]
    for epoch,indices in enumerate(orders):
        end=sum(math.ceil(len(v)/recipe.accumulation) for v in orders[:epoch+1])
        folder=output/"checkpoints"/f"{end:06d}"
        eval_dir=output/f"epoch_{epoch+1:02d}_evaluation"
        if not (eval_dir/"metrics.json").exists():
            if eval_dir.exists():shutil.rmtree(eval_dir)
            set_peft_model_state_dict(model,load_peft_weights(str(folder/"adapter"),device="cpu"))
            evaluation_metrics(model,processor,dev,dataset,eval_dir)
        metrics=json.loads((eval_dir/"metrics.json").read_text())
        candidates.append((metrics["macro_f1"],-metrics["incorrect_finish_rate"],epoch+1,end,metrics))
    best=max(candidates,key=lambda c:(c[0],c[1],-c[2]))
    if positive_gradients==0:raise RuntimeError("Adapter never received a nonzero gradient")
    selected=output/"checkpoints"/f"{best[3]:06d}"/"adapter"
    adapter=output/"adapter"
    if adapter.exists():shutil.rmtree(adapter) # unmanifested export from interrupted finalization
    shutil.copytree(selected,adapter);processor.save_pretrained(adapter)
    save(adapter/"task_manifest.json",dict(schema=SCHEMA,base_revision=ready["revision"],training_completed=True,
        epochs=recipe.epochs,total_updates=len(batches),selected_epoch=best[2],selected_update=best[3],
        profile=profile,live_molmobot_readiness_validated=False,
        successful_only=plan.get('successful_only',False),
        weights_sha256={p.name:digest(p) for p in adapter.glob("*.safetensors")},
        train_index_sha256=digest(dataset/"train.jsonl"),development_index_sha256=digest(dataset/"development.jsonl")))
    summary=dict(state="complete",schema=SCHEMA,epochs=recipe.epochs,updates=len(batches),
        unique_train_examples=len(rows),every_train_example_seen_each_epoch=True,
        coverage=[dict(epoch=e+1,unique_examples=len(set(v)),total_draws=len(v)) for e,v in enumerate(orders)],
        selected_epoch=best[2],selected_update=best[3],selection="development macro F1; false finish rate breaks ties",
        adapted=best[4],adapter=str(adapter),positive_gradient_updates=positive_gradients,
        zero_gradient_updates=zero_gradients,task_success_measured=False,robot_rollouts_executed=False,
        successful_only=plan.get('successful_only',False),
        live_molmobot_readiness_validated=False,official_val_used=False)
    save(output/"summary.json",summary);save(output/"status.json",summary)
    fcntl.flock(owner,fcntl.LOCK_UN);owner.close()
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--run",type=Path,required=True)
    args=parser.parse_args()
    try:value=_train(args.run)
    except BlockingIOError:
        raise  # Another worker owns this run; never overwrite its status.
    except BaseException as error:
        output=args.run/"training"
        if output.exists():save(output/"status.json",dict(state="error",error_type=type(error).__name__,error=str(error)))
        raise
    print(json.dumps(value,indent=2))


if __name__=="__main__":main()
