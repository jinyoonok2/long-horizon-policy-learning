"""Fine-tune Qwen3.5-9B as the supervisor with LoRA on its language model (vision encoder frozen).

Data: supervisor examples of dataset v1 and, with `--sources v1 molmobot`, of recorded MolmoBot runs (`supervisor.rows`).
Input and answer: `supervisor.prompt`. Each epoch draws `TARGETS` examples per source and kind from the training houses
(another random draw every epoch; rare kinds are used completely and repeated up to `MAX_REPEAT` times), because most
recorded moments are "keep running".

Init (training rules): LoRA adapters start from random init (B = 0); the frozen base is the public Qwen3.5-9B (pinned
revision); no checkpoint we trained before is loaded.

Evaluation, before training and after every epoch, on fixed calibration-house rows of both sources, up to
`--eval-per-cell` for every (source, skill, status): the model picks one of the valid answers of the skill (constrained
greedy decoding). Reported per source: recall of every status, their mean for `pick` and for `open` (chance 1/3), how
often an unfinished or failed attempt is called a success, push/pull and next-command accuracy. The epoch with the best
mean of pick and open on the MolmoBot runs is selected, because MolmoBot is what it will watch; the no-image reference
(`supervisor.reference`) on the same rows must be beaten.

    python -m supervisor.train plan --name supervisor_smoke_... --sources v1 molmobot --smoke [--submit]   # Slurm GPU
    python -m supervisor.train run --output DIR --sources v1 molmobot [--smoke]
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import time

import numpy as np

from supervisor import prompt
from supervisor.rows import STORE, answer_of, load_rows, messages_of

REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
MODEL = Path(os.environ.get("SUPERVISOR_MODEL", f"/bigtemp/xna8aw/long-horizon-policy-learning/models/Qwen3.5-9B/{REVISION}"))
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj", "gate_proj", "up_proj",
                "down_proj")  # every language-model projection, full-attention and linear-attention layers
TARGETS = {  # examples per epoch
    "v1": dict(run_open=2000, run_pick=2000, run_other=1500, switch=2500, opened=1500, lifted=2500, failed=1500),
    "molmobot": dict(run_open=3000, run_pick=2000, opened=2000, lifted=300, failed=2500),
}
MAX_REPEAT = 5


def kind(row: dict) -> str:
    if row["status"] == "failed":
        return "failed"
    if row["status"] == "in_progress":
        return f"run_{row['skill']}" if row["skill"] in ("open", "pick") else "run_other"
    return {"open": "opened", "pick": "lifted"}.get(row["skill"], "switch")


def epoch_rows(rows: list[dict], seed: int, scale: float = 1.0) -> list[dict]:
    """This epoch's examples in random order."""
    pools = defaultdict(list)
    for r in rows:
        pools[r["source"], kind(r)].append(r)
    rng, out = random.Random(seed), []
    for source, name in sorted(pools):
        pool, want = pools[source, name], max(1, round(scale * TARGETS[source][name]))
        order = rng.sample(pool, len(pool))
        out += (order * min(MAX_REPEAT, -(-want // len(order))))[:want]
    rng.shuffle(out)
    return out


def training_rows(rows: dict[str, list[dict]], sources) -> list[dict]:
    """Training examples of these sources, without any house that is held out in either source."""
    held = {str(r["house"]) for s in rows for r in rows[s] if r["split"] == "calibration"}
    return [r for s in sources for r in rows[s] if r["split"] == "train" and str(r["house"]) not in held]


def eval_rows(rows: list[dict], per_cell: int, seed: int) -> list[dict]:
    cells = defaultdict(list)
    for r in rows:
        cells[r["source"], r["skill"], r["status"]].append(r)
    rng = random.Random(seed)
    return [r for key in sorted(cells) for r in rng.sample(cells[key], min(per_cell, len(cells[key])))]


def scores(rows: list[dict], lines: list[str]) -> dict:
    """Per source: status recall per skill, mean recall, false successes, push/pull and command accuracy."""
    said, out = [prompt.parse(line) for line in lines], {}
    for source in sorted({r["source"] for r in rows}):
        result = {}
        for skill in prompt.SKILLS:
            pairs = [(r, s) for r, s in zip(rows, said) if r["source"] == source and r["skill"] == skill]
            if not pairs:
                continue
            recall = {}
            for status in ("in_progress", "succeeded", "failed"):
                cell = [s["status"] == status for r, s in pairs if r["status"] == status]
                if cell:
                    recall[status] = round(float(np.mean(cell)), 3)
            unfinished = [s["status"] == "succeeded" for r, s in pairs if r["status"] != "succeeded"]
            result[skill] = dict(examples=len(pairs), recall=recall, mean_recall=round(float(np.mean(list(recall.values()))), 3),
                                 false_success=round(float(np.mean(unfinished)), 3) if unfinished else None,
                                 command_accuracy=round(float(np.mean([r["command"] == s["command"] for r, s in pairs])), 3))
            doors = [r["door_direction"] == s["door"] for r, s in pairs if r["door_direction"] and s["door"]]
            if doors:
                result[skill]["push_pull_accuracy"] = round(float(np.mean(doors)), 3)
        result["score"] = round(float(np.mean([result[s]["mean_recall"] for s in ("pick", "open") if s in result])), 4)
        out[source] = result
    return out


def encode_messages(processor, messages: list[dict]):
    return processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, enable_thinking=False,
                                         return_dict=True, return_tensors="pt")


def encode(processor, row: dict, with_answer: bool) -> dict:
    import torch
    inputs = encode_messages(processor, messages_of(row))
    if not with_answer:
        return dict(inputs)
    target = processor.tokenizer(answer_of(row) + processor.tokenizer.eos_token, add_special_tokens=False,
                                 return_tensors="pt")["input_ids"]
    shape, batch = inputs["input_ids"].shape, dict(inputs)
    for key, value in inputs.items():
        if torch.is_tensor(value) and value.shape == shape:
            extra = {"input_ids": target, "attention_mask": torch.ones_like(target)}.get(key, torch.zeros_like(target))
            batch[key] = torch.cat((value, extra.to(value.dtype)), dim=1)
    batch["labels"] = torch.full_like(batch["input_ids"], -100)
    batch["labels"][:, shape[1]:] = target
    return batch


def ahead(function, items, workers: int = 4, depth: int = 16):
    """function(item) for every item in order, computed in advance by threads."""
    with ThreadPoolExecutor(workers) as pool:
        waiting, items = [], iter(items)
        for item in items:
            waiting.append(pool.submit(function, item))
            if len(waiting) >= depth:
                yield waiting.pop(0).result()
        while waiting:
            yield waiting.pop(0).result()


def to(batch: dict, device) -> dict:
    return {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}


def answer_tokens(processor) -> dict[str, list[list[int]]]:
    tokenizer, end = processor.tokenizer, processor.tokenizer.eos_token_id
    return {s: [tokenizer(a, add_special_tokens=False)["input_ids"] + [end] for a in prompt.answers(s)]
            for s in prompt.SKILLS}


def choose_line(model, processor, batch, options: list[list[int]]) -> str:
    """The valid answer line the model picks (greedy, only tokens that continue one of `options`)."""
    import torch
    start, end = batch["input_ids"].shape[1], processor.tokenizer.eos_token_id

    def next_tokens(_, ids):
        done = ids[start:].tolist()
        found = {o[len(done)] for o in options if len(o) > len(done) and o[:len(done)] == done}
        return sorted(found) or [end]

    with torch.inference_mode():
        out = model.generate(**to(batch, model.device), max_new_tokens=max(map(len, options)), do_sample=False,
                             use_cache=True, prefix_allowed_tokens_fn=next_tokens, pad_token_id=end)
    return processor.tokenizer.decode(out[0, start:], skip_special_tokens=True).strip()


def choose_lines(model, processor, rows: list[dict]) -> list[str]:
    """One valid answer line per row."""
    allowed = answer_tokens(processor)
    return [choose_line(model, processor, batch, allowed[row["skill"]])
            for row, batch in zip(rows, ahead(lambda r: encode(processor, r, False), rows))]


def load_base(device):
    """The public Qwen3.5-9B (pinned revision) and its processor."""
    import torch
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
    if device == "cuda":  # never fall back to the slow linear-attention path silently
        from transformers.models.qwen3_5 import modeling_qwen3_5
        closure = modeling_qwen3_5.torch_chunk_gated_delta_rule.__closure__ or ()
        if not any(getattr(c.cell_contents, "__module__", "").startswith("fla.") for c in closure):
            raise RuntimeError("accelerated linear-attention kernel is not active")
    processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    return processor, Qwen3_5ForConditionalGeneration.from_pretrained(
        MODEL, local_files_only=True, dtype=torch.bfloat16, device_map={"": device}, attn_implementation="sdpa")


def load_model(args, device):
    import torch
    from peft import LoraConfig, get_peft_model
    processor, model = load_base(device)
    names = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and "language_model" in n
             and n.rsplit(".", 1)[-1] in LORA_TARGETS]
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, bias="none",
                                             target_modules=names, task_type="CAUSAL_LM"))
    wrong = [n for n, p in model.named_parameters() if p.requires_grad and ("lora_" not in n or "visual" in n)]
    if not names or wrong:
        raise RuntimeError(f"only language-model adapters may be trained: {wrong[:3]}")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=dict(use_reentrant=False))
    return processor, model


def run(args):
    import torch
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    rows = {s: load_rows(s) for s in ("v1", "molmobot")}
    train = training_rows(rows, args.sources)
    held = eval_rows([r for s in rows for r in rows[s] if r["split"] == "calibration"], 2 if args.smoke else args.eval_per_cell, 1)
    shared = {str(r["house"]) for r in train} & {str(r["house"]) for r in held}
    if shared:
        raise RuntimeError(f"houses in both splits: {sorted(shared)[:3]}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    plans = [epoch_rows(train, args.seed + e, args.scale) for e in range(1, args.epochs + 1)]
    steps = sum(-(-len(p) // args.accumulate) for p in plans)
    config = dict(vars(args), model="Qwen/Qwen3.5-9B", revision=REVISION, lora_targets=LORA_TARGETS, dataset="v1",
                  init="LoRA adapters random (B=0) on frozen public Qwen3.5-9B; no earlier checkpoint", updates=steps,
                  train_pool=dict(Counter(f"{r['source']}/{kind(r)}" for r in train)),
                  epoch_examples=dict(Counter(f"{r['source']}/{kind(r)}" for r in plans[0])), eval_examples=len(held),
                  gpu=torch.cuda.get_device_name(0) if device == "cuda" else None)
    (output / "config.json").write_text(json.dumps(config, indent=1) + "\n")
    print(json.dumps({k: config[k] for k in ("updates", "epoch_examples", "eval_examples", "gpu")}), flush=True)
    processor, model = load_model(args, device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    metrics, best, began, update = {}, -1.0, time.time(), 0

    def evaluate(epoch):
        model.eval()
        lines = choose_lines(model, processor, held)
        metrics[f"epoch_{epoch}"] = scores(held, lines)
        (output / "metrics.json").write_text(json.dumps(metrics, indent=1) + "\n")
        with (output / f"answers_epoch_{epoch:02d}.jsonl").open("w") as out:
            for r, line in zip(held, lines):
                out.write(json.dumps(dict(source=r["source"], dataset=r["dataset"], file=r["file"], step=r["step"],
                                          skill=r["skill"], truth=answer_of(r), said=line)) + "\n")
        print(json.dumps({"epoch": epoch, "elapsed_s": round(time.time() - began), **metrics[f"epoch_{epoch}"]}), flush=True)
        return metrics[f"epoch_{epoch}"]["molmobot"]["score"]

    evaluate(0)
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / max(1, int(0.03 * steps))) * max(0.05, 1 - s / max(1, steps)))
    with (output / "training.jsonl").open("w") as log:
        for epoch, plan_rows in enumerate(plans, start=1):
            model.train()
            running = []
            for i, batch in enumerate(ahead(lambda r: encode(processor, r, True), plan_rows)):
                loss = model(**to(batch, model.device), use_cache=False).loss
                if not torch.isfinite(loss):
                    raise RuntimeError("non-finite training loss")
                (loss / args.accumulate).backward()
                running.append(float(loss.detach()))
                if (i + 1) % args.accumulate == 0 or i + 1 == len(plan_rows):
                    norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    if not torch.isfinite(norm):
                        raise RuntimeError("non-finite gradient")
                    optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True)
                    update += 1
                    if update % (1 if args.smoke else 20) == 0:
                        memory = round(torch.cuda.max_memory_allocated() / 1e9, 1) if device == "cuda" else None
                        log.write(json.dumps(dict(epoch=epoch, update=update, loss=round(float(np.mean(running[-160:])), 4),
                                                  lr=scheduler.get_last_lr()[0], gpu_gb=memory,
                                                  elapsed_s=round(time.time() - began))) + "\n")
                        log.flush()
            model.save_pretrained(output / f"adapter_epoch_{epoch:02d}", save_embedding_layers=False)
            score = evaluate(epoch)
            if score > best:
                best = score
                (output / "selected.json").write_text(json.dumps(dict(epoch=epoch, molmobot_score=score)) + "\n")
    changed = sum(bool(p.detach().abs().sum() > 0) for n, p in model.named_parameters() if "lora_B" in n)
    (output / "summary.json").write_text(json.dumps(dict(state="complete", updates=update, adapters_changed=changed,
                                                          elapsed_s=round(time.time() - began))) + "\n")


WORKER = r'''#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
source "$BASELINE_REPO/env.sh"
# supervisor comes from the copy made at submission; Qwen3.5 needs its own environment and the accelerated kernels.
export PYTHONPATH="$RUN_DIR/code:$PART_POLICY_STORE/envs/qwen-accel-20261125" PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false TRANSFORMERS_OFFLINE=1
module load cuda/12.8.1 gcc/12.4.0
cd "$RUN_DIR/code"
exec "$PART_POLICY_STORE/envs/planner-vlm-20261121/bin/python" -u -m supervisor.train run --output "$OUTPUT" {args}
'''


def plan(args):
    """One Slurm GPU job; the code is copied at submission."""
    from chain_data.pilot import git_state
    root = Path(__file__).resolve().parents[1]
    run_dir, output = STORE / "recordings" / args.name, STORE / "models" / "supervisor" / args.name
    if run_dir.exists() or output.exists():
        raise FileExistsError(run_dir if run_dir.exists() else output)
    forward = ["--sources", *args.sources, "--epochs", str(args.epochs), "--rank", str(args.rank), "--lr", str(args.lr),
               "--accumulate", str(args.accumulate), "--eval-per-cell", str(args.eval_per_cell), "--scale", str(args.scale), "--seed", str(args.seed)] \
        + (["--smoke"] if args.smoke else [])
    command = ["sbatch", "--parsable", "--account=xna8aw_base", "--partition=gpu", "--gres=gpu:1",
               "--constraint=" + args.constraint, "--cpus-per-task=" + str(args.cpus), "--mem=" + args.mem, "--time=" + args.time,
               "--no-requeue", "--job-name=supervisor", f"--export=ALL,RUN_DIR={run_dir},OUTPUT={output},BASELINE_REPO={root}",
               f"--output={run_dir}/%j.out", f"--error={run_dir}/%j.err", str(run_dir / "worker.sh")]
    if args.after:
        command.insert(-1, f"--dependency=afterok:{args.after}")
    if not args.submit:
        print(" ".join(command)); print(" ".join(forward))
        return
    state = git_state()
    if any(" supervisor/" in line for line in state["dirty"]):
        raise RuntimeError("commit supervisor/ before submitting")
    run_dir.mkdir(parents=True)
    shutil.copytree(root / "supervisor", run_dir / "code" / "supervisor", ignore=shutil.ignore_patterns("__pycache__"))
    (run_dir / "worker.sh").write_text(WORKER.format(args=" ".join(forward)))
    (run_dir / "worker.sh").chmod(0o755)
    (run_dir / "plan.json").write_text(json.dumps(dict(vars(args), output=str(output), git=state), indent=1) + "\n")
    job = subprocess.check_output(command, text=True).strip()
    (run_dir / "jobs.json").write_text(json.dumps(dict(job=job)) + "\n")
    print("submitted", job, run_dir)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--output", required=True)
    r.add_argument("--sources", nargs="+", choices=("v1", "molmobot"), required=True)
    r.add_argument("--epochs", type=int, default=2)
    r.add_argument("--rank", type=int, default=16)
    r.add_argument("--lr", type=float, default=1e-4)
    r.add_argument("--accumulate", type=int, default=8)
    r.add_argument("--eval-per-cell", type=int, default=100)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--scale", type=float, default=1.0, help="share of TARGETS per epoch (checks use little)")
    r.add_argument("--smoke", action="store_true", help="check of the code path: 2 evaluation rows per cell, every update logged")
    p = sub.add_parser("plan")
    p.add_argument("--name", required=True)
    for action in r._actions[1:]:
        if action.dest not in ("output",):
            p._add_action(action)
    p.add_argument("--constraint", default="a100_80gb|a100_40gb|h100_94gb")
    p.add_argument("--cpus", type=int, default=8)
    p.add_argument("--mem", default="64G")
    p.add_argument("--time", default="24:00:00")
    p.add_argument("--after", help="Slurm job id that must end successfully before this job starts")
    p.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    run(args) if args.cmd == "run" else plan(args)


if __name__ == "__main__":
    main()
