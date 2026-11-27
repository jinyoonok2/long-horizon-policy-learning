"""LoRA training of the Qwen supervisor on a frozen mixed index, with resumption."""
import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import time
import numpy as np
import torch
from ..core.contracts import CONTINUE, FINISH, Decision, InvalidDecision
from ..core.packet import SCHEMA
from ..tasks import TASKS
from .prompt import messages, system


@dataclass(frozen=True)
class Recipe:
    epochs: int = 1
    accumulation: int = 8
    learning_rate: float = 1e-4
    rank: int = 16
    alpha: int = 32
    dropout: float = .05
    warmup_updates: int = 20
    checkpoint_updates: int = 200
    seed: int = 20261124
    # "attention": q/k/v/o only, which in Qwen3.5 exist in just the 8 full-attention layers.
    # "all_linear": every language-model projection, including the 24 linear-attention layers and the MLPs.
    targets: str = "attention"


TARGETS = dict(attention=("q_proj", "k_proj", "v_proj", "o_proj"),
               all_linear=("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj",
                           "gate_proj", "up_proj", "down_proj"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    temporary = Path(str(path) + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def supervised_inputs(processor, row, task, root, max_tokens=4096):
    decision = Decision.parse(json.dumps(row["target"]), task)
    inputs = processor.apply_chat_template(messages(row["inputs"], task, root=root), tokenize=True,
                                           add_generation_prompt=True, enable_thinking=False,
                                           return_dict=True, return_tensors="pt")
    prefix = inputs["input_ids"].shape[1]
    target = processor.tokenizer(decision.answer() + processor.tokenizer.eos_token, add_special_tokens=False,
                                 return_tensors="pt")["input_ids"]
    if prefix + target.shape[1] > max_tokens:
        raise ValueError("Sample exceeds the token budget; images are never truncated")
    shape = inputs["input_ids"].shape
    for key, value in list(inputs.items()):
        if torch.is_tensor(value) and value.shape == shape:
            extra = {"input_ids": target, "attention_mask": torch.ones_like(target)}.get(key)
            if extra is None:
                if key not in ("token_type_ids", "mm_token_type_ids"):
                    raise ValueError("Unexpected processor field: " + key)
                extra = torch.zeros_like(target)
            inputs[key] = torch.cat((value, extra), dim=1)
    labels = torch.full_like(inputs["input_ids"], -100)
    labels[:, prefix:] = target
    inputs["labels"] = labels
    return inputs


def metrics(pairs, commands):
    matrix = {t: Counter() for t in commands}
    for truth, prediction in pairs:
        matrix[truth][prediction] += 1
    detail, scores = {}, []
    for c in commands:
        support, tp = sum(matrix[c].values()), matrix[c][c]
        predicted = sum(m[c] for m in matrix.values())
        precision, recall = tp / predicted if predicted else 0., tp / support if support else 0.
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.
        detail[c] = dict(support=support, precision=precision, recall=recall, f1=f1)
        if support:
            scores.append(f1)
    negatives = sum(sum(m.values()) for t, m in matrix.items() if t != FINISH)
    false_finish = sum(m[FINISH] for t, m in matrix.items() if t != FINISH)
    return dict(examples=len(pairs), macro_f1=sum(scores) / len(scores), commands=detail,
                confusion={t: dict(m) for t, m in matrix.items()},
                false_finish_rate=false_finish / negatives if negatives else 0.,
                false_switch_on_continue=1 - detail[CONTINUE]["recall"], rollout_success_measured=False)


def evaluate(model, processor, rows, task, root, output):
    model.eval()
    pairs = []
    with torch.inference_mode(), (Path(output).with_suffix(".jsonl")).open("w") as stream:
        for row in rows:
            batch = processor.apply_chat_template(messages(row["inputs"], task, root=root), tokenize=True,
                                                  add_generation_prompt=True, enable_thinking=False,
                                                  return_dict=True, return_tensors="pt").to(model.device)
            out = model.generate(**batch, max_new_tokens=32, do_sample=False, use_cache=True)
            text = processor.tokenizer.decode(out[0, batch["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            try:
                prediction = Decision.parse(text, task).command
            except InvalidDecision:
                prediction = "invalid"
            pairs.append((row["target"]["command"], prediction))
            stream.write(json.dumps(dict(origin=row["origin"], episode=row["episode"], query=row["query"],
                                         truth=pairs[-1][0], prediction=prediction, text=text)) + "\n")
    value = metrics(pairs, task.commands)
    save(output, value)
    model.train()
    return value


def train(run):
    run = Path(run).resolve()
    plan = json.loads((run / "plan.json").read_text())
    task, recipe = TASKS[plan["task"]], Recipe(**plan["recipe"])
    dataset = Path(plan["dataset"])
    manifest = json.loads((dataset / "manifest.json").read_text())
    root = Path(manifest["root"])
    for name, expected in manifest["files_sha256"].items():
        if sha(dataset / name) != expected:
            raise ValueError("Prepared index changed: " + name)
    for name, expected in plan["source_sha256"].items():
        if sha(run / "source" / name) != expected:
            raise ValueError("Frozen source changed: " + name)
    rows = {n: [json.loads(x) for x in (dataset / f"{n}.jsonl").read_text().splitlines()] for n in ("train", "calibration")}
    if {r["house"] for r in rows["train"]} & {r["house"] for r in rows["calibration"]}:
        raise ValueError("House overlap")
    ready = json.loads(Path(plan["model_preparation"]).read_text())
    if ready["state"] != "ready" or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Staged base model and one GPU are required")
    output = run / "training"
    output.mkdir(exist_ok=True)
    lock = (output / "worker.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (output / "summary.json").exists():
        return json.loads((output / "summary.json").read_text())
    identity = dict(plan=sha(run / "plan.json"), dataset=sha(dataset / "manifest.json"))
    batches = []
    for epoch in range(recipe.epochs):
        order = list(range(len(rows["train"])))
        random.Random(recipe.seed + epoch).shuffle(order)
        batches += [order[i:i + recipe.accumulation] for i in range(0, len(order), recipe.accumulation)]
    os.environ["HF_DEACTIVATE_ASYNC_LOAD"] = "1"
    torch.cuda.init()
    torch.zeros(1, device="cuda")
    torch.cuda.synchronize()
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
    if plan.get("extra_path"):
        # Accelerated kernels were requested; never fall back to the slow path silently.
        from transformers.models.qwen3_5 import modeling_qwen3_5
        closure = modeling_qwen3_5.torch_chunk_gated_delta_rule.__closure__ or ()
        if not any(getattr(c.cell_contents, "__module__", "").startswith("fla.") for c in closure):
            raise RuntimeError("Accelerated linear-attention kernel is not active")
    from peft import LoraConfig, get_peft_model
    from peft.utils import load_peft_weights, set_peft_model_state_dict
    for seeder in (random.seed, np.random.seed, torch.manual_seed):
        seeder(recipe.seed)
    save(output / "status.json", dict(state="loading_model", total_updates=len(batches)))
    processor = AutoProcessor.from_pretrained(ready["path"], local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(ready["path"], local_files_only=True, dtype=torch.bfloat16,
                                                          device_map={"": 0}, attn_implementation="sdpa", disable_mmap=True)
    names = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and "language_model" in n
             and n.rsplit(".", 1)[-1] in TARGETS[recipe.targets]]
    model = get_peft_model(model, LoraConfig(r=recipe.rank, lora_alpha=recipe.alpha, lora_dropout=recipe.dropout,
                                             target_modules=names, bias="none", task_type="CAUSAL_LM"))
    params = [p for n, p in model.named_parameters() if p.requires_grad]
    if not names or any("lora_" not in n or "visual" in n for n, p in model.named_parameters() if p.requires_grad):
        raise RuntimeError("Only language adapters may be trained")
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    optimizer = torch.optim.AdamW(params, lr=recipe.learning_rate, weight_decay=.01)
    start = 0
    checkpoints = sorted((output / "checkpoints").glob("*/state.json"))
    if checkpoints:
        folder = checkpoints[-1].parent
        state = json.loads((folder / "state.json").read_text())
        if state["identity"] != identity:
            raise ValueError("Checkpoint provenance mismatch")
        set_peft_model_state_dict(model, load_peft_weights(str(folder / "adapter"), device="cpu"))
        optimizer.load_state_dict(torch.load(folder / "optimizer.pt", map_location="cpu", weights_only=False))
        start = state["update"]
    if not (output / "base_evaluation.json").exists():
        save(output / "status.json", dict(state="base_evaluation"))
        with model.disable_adapter():
            evaluate(model, processor, rows["calibration"], task, root, output / "base_evaluation.json")
    began = time.perf_counter()
    model.train()
    with (output / "training.jsonl").open("a") as stream:
        for step in range(start, len(batches)):
            total = 0.
            for i in batches[step]:
                inputs = supervised_inputs(processor, rows["train"][i], task, root)
                inputs = {k: v.to(model.device) if torch.is_tensor(v) else v for k, v in inputs.items()}
                loss = model(**inputs, use_cache=False).loss
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite training loss")
                (loss / len(batches[step])).backward()
                total += float(loss.detach()) / len(batches[step])
            norm = torch.nn.utils.clip_grad_norm_(params, 1.)
            if not torch.isfinite(norm):
                raise RuntimeError("Nonfinite gradient")
            scale = min(1., (step + 1) / recipe.warmup_updates) * (1 - .9 * step / len(batches))
            for group in optimizer.param_groups:
                group["lr"] = recipe.learning_rate * scale
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            record = dict(state="training", update=step + 1, total_updates=len(batches), loss=total,
                          gradient_norm=float(norm), elapsed_seconds=time.perf_counter() - began)
            stream.write(json.dumps(record) + "\n")
            stream.flush()
            save(output / "status.json", record)
            if (step + 1) % recipe.checkpoint_updates == 0 or step + 1 == len(batches):
                folder = output / "checkpoints" / f"{step + 1:06d}"
                folder.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(folder / "adapter", save_embedding_layers=False)
                torch.save(optimizer.state_dict(), folder / "optimizer.pt")
                save(folder / "state.json", dict(identity=identity, update=step + 1))
                evaluate(model, processor, rows["calibration"], task, root, folder / "evaluation.json")
    candidates = []
    for path in sorted((output / "checkpoints").glob("*/evaluation.json")):
        value = json.loads(path.read_text())
        candidates.append((value["macro_f1"], -value["false_finish_rate"], path.parent.name, value))
    best = max(candidates, key=lambda c: c[:3])
    adapter = output / "adapter"
    if adapter.exists():
        shutil.rmtree(adapter)
    shutil.copytree(output / "checkpoints" / best[2] / "adapter", adapter)
    processor.save_pretrained(adapter)
    save(adapter / "task_manifest.json", dict(schema=SCHEMA, task=task.name, base_revision=ready["revision"],
         prompt_sha256=hashlib.sha256(system(task).encode()).hexdigest(), selected_update=int(best[2]), training_completed=True,
         weights_sha256={p.name: sha(p) for p in adapter.glob("*.safetensors")}))
    summary = dict(state="complete", recipe=asdict(recipe), updates=len(batches), selected_update=int(best[2]),
                   selection="calibration macro F1, then false finish rate", calibration=best[3], adapter=str(adapter),
                   task_success_measured=False)
    save(output / "summary.json", summary)
    save(output / "status.json", summary)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    args = p.parse_args()
    try:
        print(json.dumps(train(args.run), indent=2))
    except BlockingIOError:
        raise
    except BaseException as error:
        if (args.run / "training").exists():
            save(args.run / "training/status.json", dict(state="error", error=f"{type(error).__name__}: {error}"))
        raise
