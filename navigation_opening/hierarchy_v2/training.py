"""Separate LoRA training entry point for validated v2 control decisions."""
import argparse
from collections import Counter
from dataclasses import asdict,dataclass
import json
import os
from pathlib import Path
import random
import time
import numpy as np
import torch
from ..missions import digest,save
from .contracts import Command,Decision
from .data import SCHEMA,load_indices,supervised_inputs
from .prompt import messages


@dataclass(frozen=True)
class Training:
    updates:int=200
    accumulation:int=8
    learning_rate:float=1e-4
    rank:int=16
    alpha:int=32
    dropout:float=.05
    seed:int=20261122
    class_balanced:bool=False

    def __post_init__(self):
        if any(type(v) is not int or v<1 for v in (self.updates,self.accumulation,self.rank,self.alpha)):
            raise ValueError("Positive training counts required")
        if not np.isfinite(self.learning_rate) or self.learning_rate<=0 or not 0<=self.dropout<1:
            raise ValueError("Valid learning rate/dropout required")


def sample_indices(rows,config):
    counts=Counter(r["target"]["command"] for r in rows)
    weights=torch.tensor([1/counts[r["target"]["command"]] if config.class_balanced else 1. for r in rows],dtype=torch.double)
    return torch.multinomial(weights,config.updates*config.accumulation,replacement=True,
        generator=torch.Generator().manual_seed(config.seed)).tolist()


def evaluate(model,processor,rows,root,output):
    model.eval();predictions=[];matrix={c.value:{p.value:0 for p in Command}|{"invalid":0} for c in Command}
    with torch.inference_mode():
        for sample in rows:
            batch=processor.apply_chat_template(messages(sample["inputs"],root=root),tokenize=True,
                add_generation_prompt=True,enable_thinking=False,return_dict=True,return_tensors="pt").to(model.device)
            result=model.generate(**batch,max_new_tokens=64,do_sample=False,use_cache=True)
            text=processor.tokenizer.decode(result[0,batch["input_ids"].shape[1]:],skip_special_tokens=True).strip()
            try:prediction=Decision.parse(text).command.value
            except (ValueError,KeyError,TypeError):prediction="invalid"
            truth=sample["target"]["command"];matrix[truth][prediction]+=1
            predictions.append(dict(house=sample["house"],truth=truth,prediction=prediction,text=text))
    metrics=dict(examples=len(rows),accuracy=sum(matrix[c.value][c.value] for c in Command)/len(rows),confusion=matrix,
        incorrect_finish=sum(row["finish"] for name,row in matrix.items() if name!="finish"),
        robot_rollouts_executed=False,task_success_measured=False)
    output.mkdir();save(output/"metrics.json",metrics)
    (output/"predictions.jsonl").write_text("".join(json.dumps(r)+"\n" for r in predictions))
    return metrics


def train(train_index,development_index,data_root,preparation,output,config=Training()):
    # Validate labels and split BEFORE allocating/loading the large model.
    train_rows,dev_rows=load_indices(train_index,development_index)
    data_root=Path(data_root).resolve();output=Path(output).resolve()
    ready=json.loads(Path(preparation).read_text())
    if ready["state"]!="ready":raise ValueError("Pinned Qwen weights not staged")
    if output.exists():raise FileExistsError("Preserve previous v2 training runs")
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("One allocated BF16 CUDA GPU required")
    os.environ["HF_DEACTIVATE_ASYNC_LOAD"]="1"
    torch.cuda.init();torch.zeros(1,device="cuda");torch.cuda.synchronize()
    from transformers import AutoProcessor,Qwen3_5ForConditionalGeneration
    from peft import LoraConfig,get_peft_model
    random.seed(config.seed);np.random.seed(config.seed);torch.manual_seed(config.seed)
    output.mkdir(parents=True)
    save(output/"owner.json",dict(pid=os.getpid()))
    receipt=dict(schema=SCHEMA,base_repo=ready["repo"],base_revision=ready["revision"],training=asdict(config),
        train_index_sha256=digest(train_index),development_index_sha256=digest(development_index),
        data_root=str(data_root),train_examples=len(train_rows),development_examples=len(dev_rows),
        labels="validated control decisions, not active-phase identities",old_phase_adapter_used=False,
        source_sha256={p.name:digest(p) for p in Path(__file__).parent.glob("*.py")})
    save(output/"receipt.json",receipt);save(output/"status.json",dict(state="loading_model"))
    began=time.perf_counter()
    processor=AutoProcessor.from_pretrained(ready["path"],local_files_only=True)
    model=Qwen3_5ForConditionalGeneration.from_pretrained(ready["path"],local_files_only=True,
        dtype=torch.bfloat16,device_map={"":0},attn_implementation="sdpa",disable_mmap=True)
    names=[n for n,module in model.named_modules() if isinstance(module,torch.nn.Linear)
        and "language_model" in n and n.rsplit(".",1)[-1] in ("q_proj","k_proj","v_proj","o_proj")]
    if not names:raise RuntimeError("No language attention projections matched")
    model=get_peft_model(model,LoraConfig(r=config.rank,lora_alpha=config.alpha,lora_dropout=config.dropout,
        target_modules=names,bias="none",task_type="CAUSAL_LM"))
    parameters=[(name,p) for name,p in model.named_parameters() if p.requires_grad]
    if any("lora_" not in name or "visual" in name for name,p in parameters):
        raise RuntimeError("Only language adapters may be trained")
    model.config.use_cache=False
    if hasattr(model.config,"text_config"):model.config.text_config.use_cache=False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    model.enable_input_require_grads()
    with model.disable_adapter():baseline=evaluate(model,processor,dev_rows,data_root,output/"base_evaluation")
    selected=sample_indices(train_rows,config)
    save(output/"sampling.json",dict(stored_counts=dict(Counter(r["target"]["command"] for r in train_rows)),
        drawn_counts=dict(Counter(train_rows[i]["target"]["command"] for i in selected))))
    optimizer=torch.optim.AdamW([p for _,p in parameters],lr=config.learning_rate,weight_decay=.01)
    optimizer.zero_grad(set_to_none=True);model.train()
    with (output/"training.jsonl").open("x") as stream:
        for update in range(config.updates):
            loss_value=0.
            for offset in range(config.accumulation):
                row=train_rows[selected[update*config.accumulation+offset]]
                inputs=supervised_inputs(processor,row,data_root)
                inputs={k:v.to(model.device) if torch.is_tensor(v) else v for k,v in inputs.items()}
                loss=model(**inputs,use_cache=False).loss
                if not torch.isfinite(loss):raise RuntimeError("Nonfinite v2 training loss")
                (loss/config.accumulation).backward();loss_value+=float(loss.detach())/config.accumulation
            norm=torch.nn.utils.clip_grad_norm_([p for _,p in parameters],1.)
            if not torch.isfinite(norm) or float(norm)==0:raise RuntimeError("Invalid v2 adapter gradient")
            scale=min(1.,(update+1)/20)*(1-.9*update/max(1,config.updates))
            for group in optimizer.param_groups:group["lr"]=config.learning_rate*scale
            optimizer.step();optimizer.zero_grad(set_to_none=True)
            row=dict(state="training",update=update+1,loss=loss_value,gradient_norm=float(norm),
                elapsed_seconds=time.perf_counter()-began)
            stream.write(json.dumps(row)+"\n");stream.flush();save(output/"status.json",row)
    adapter=output/"adapter";model.save_pretrained(adapter,save_embedding_layers=False);processor.save_pretrained(adapter)
    adapted=evaluate(model,processor,dev_rows,data_root,output/"adapted_evaluation")
    manifest=dict(schema=SCHEMA,base_revision=ready["revision"],training_completed=True,updates=config.updates,
        train_index_sha256=digest(train_index),development_index_sha256=digest(development_index),
        weights_sha256={p.name:digest(p) for p in adapter.glob("*.safetensors")})
    save(adapter/"task_manifest.json",manifest)
    summary=dict(state="complete",schema=SCHEMA,updates=config.updates,baseline=baseline,adapted=adapted,
        adapter=str(adapter),robot_rollouts_executed=False,task_success_measured=False)
    save(output/"summary.json",summary);save(output/"status.json",summary)
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("train-index","development-index","data-root","model-preparation","output"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--updates",type=int,default=200);p.add_argument("--accumulation",type=int,default=8)
    a=p.parse_args()
    if a.output.exists():p.error("Output already exists; preserve earlier v2 training runs")
    try:result=train(a.train_index,a.development_index,a.data_root,a.model_preparation,a.output,
                     Training(updates=a.updates,accumulation=a.accumulation))
    except Exception as error:
        owner=a.output/"owner.json"
        if owner.exists() and json.loads(owner.read_text()).get("pid")==os.getpid():
            save(a.output/"status.json",dict(state="error",error_type=type(error).__name__,error=str(error)))
        raise
    print(json.dumps(result,indent=2))


if __name__=="__main__":main()
