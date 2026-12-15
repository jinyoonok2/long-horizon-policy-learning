"""Fine-tune Molmo2-4B as the pointer with LoRA on its language model (vision encoder and connector frozen).

Data: the pointing exports (`pointing.export`, prepared/pointing/<dataset>/examples*.jsonl) of the given datasets.
Houses are split by `pointing.export.house_split` (10 % "calibration" houses, never trained on). From the train
rows `--train-examples` are drawn at random (seeded); consecutive exported frames are 1 s apart and similar, so a
subset covers the data. Prompt `molmo2.prompt(query)`; answer `molmo2.answer(row)` (one point, Molmo2's own
format) or `molmo2.NOT_VISIBLE`.

Init (training rules): LoRA adapters start from random init (B = 0); the frozen base is the public Molmo2-4B
(pinned revision); no checkpoint we trained before is loaded.

Evaluation on `--eval-examples` calibration rows (same rows every time, generation, greedy): visibility accuracy,
hit rate (first point within 5 % of the image width of a labelled mask point), median error. Run before training
(zero-shot) and after every epoch; the epoch with the best hit rate is selected.

    python -m pointing.train run --output $PART_BASELINE_ROOT/models/pointing/<name> --datasets ... [--smoke]
    python -m pointing.train plan --name pointing_smoke_20261213 --datasets ... --smoke [--submit]   # Slurm GPU job
    python -m pointing.train plan --name <main run> --datasets ... --after <check-run job id> --submit
"""
import argparse
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import time

import numpy as np

from pointing import molmo2
from pointing.export import house_split

STORE = Path(os.environ.get("PART_BASELINE_ROOT", "/bigtemp/xna8aw/long-horizon-policy-learning/baseline"))
LORA_TARGETS = ["att_proj", "attn_out", "ff_proj", "ff_out"]  # language-model blocks only (vision uses wq/wk/...)


def rows_of(datasets: list[str]) -> list[dict]:
    rows = []
    for name in datasets:
        folder = STORE / "prepared" / "pointing" / name
        for path in sorted(folder.glob("examples*.jsonl")):
            for line in path.open():
                row = json.loads(line)
                row["image_path"] = str(folder / row["image"])
                rows.append(row)
    return rows


def split_rows(rows, n_train, n_eval, seed):
    train = [r for r in rows if house_split(r["house"]) == "train"]
    calib = [r for r in rows if house_split(r["house"]) == "calibration"]
    random.Random(seed).shuffle(train)
    random.Random(seed + 1).shuffle(calib)
    return train[:n_train], calib[:n_eval], dict(train_rows=len(train), calibration_rows=len(calib))


def encode(processor, row, image):
    """Prompt + answer tokens; labels only on the answer and the end token."""
    import torch
    messages = [{"role": "user", "content": [dict(type="text", text=molmo2.prompt(row["query"])),
                                             dict(type="image", image=image)]}]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    answer = molmo2.answer(row) + processor.tokenizer.eos_token
    batch = processor(text=prompt + answer, images=[image], return_tensors="pt")
    answer_ids = processor.tokenizer(answer, add_special_tokens=False)["input_ids"]
    ids = batch["input_ids"][0]
    if ids[-len(answer_ids):].tolist() != answer_ids:
        raise ValueError("answer tokens do not line up with the end of the sequence")
    labels = torch.full_like(batch["input_ids"], -100)
    labels[0, -len(answer_ids):] = ids[-len(answer_ids):]
    batch["labels"] = labels
    return batch


def evaluate(processor, model, rows) -> dict:
    from PIL import Image
    results = []
    for row in rows:
        image = Image.open(row["image_path"]).convert("RGB")
        text = molmo2.generate(processor, model, image, row["query"])
        results.append(molmo2.score(molmo2.parse(text, *image.size), row, *image.size))
    visible = [r for r in results if r["visible"]]
    errors = [r["error_px"] for r in visible if r["error_px"] is not None]
    return dict(examples=len(results),
                visibility_accuracy=float(np.mean([r["visible"] == r["said_visible"] for r in results])),
                hit_rate=float(np.mean([bool(r["hit"]) for r in visible])) if visible else None,
                median_error_px=float(np.median(errors)) if errors else None,
                visible_examples=len(visible))


def run(args):
    import torch
    from PIL import Image
    from peft import LoraConfig, get_peft_model
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    rows = rows_of(args.datasets)
    n_train, n_eval = (16, 8) if args.smoke else (args.train_examples, args.eval_examples)
    train, calib, counts = split_rows(rows, n_train, n_eval, args.seed)
    config = dict(vars(args), model=molmo2.MODEL_ID, revision=molmo2.REVISION, lora_targets=LORA_TARGETS,
                  init="LoRA adapters random (B=0) on frozen public Molmo2-4B; no earlier checkpoint", **counts,
                  train_examples_used=len(train), eval_examples_used=len(calib),
                  gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    (output / "config.json").write_text(json.dumps(config, indent=1) + "\n")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor, model = molmo2.load(device, "bfloat16")
    # Checkpointing goes on after the adapters: with it already on, peft makes the input embeddings require grad,
    # and Molmo2 adds the image features to them in place (error). Non-reentrant checkpointing does not need that.
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05,
                                             target_modules=LORA_TARGETS, bias="none"))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=dict(use_reentrant=False))
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(json.dumps(dict(trainable_params=sum(p.numel() for p in trainable))), flush=True)
    metrics = dict(epoch_0=evaluate(processor, model, calib))
    (output / "metrics.json").write_text(json.dumps(metrics, indent=1) + "\n")
    print(json.dumps(dict(epoch=0, **metrics["epoch_0"])), flush=True)
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)
    steps = args.epochs * len(train) // args.accumulate
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / max(1, int(0.03 * steps))) * max(0.0, 1 - s / max(1, steps)))
    best, began, update = -1.0, time.time(), 0
    with (output / "training.jsonl").open("w") as log:
        for epoch in range(1, args.epochs + 1):
            model.train()
            order = list(range(len(train)))
            random.Random(args.seed + epoch).shuffle(order)
            running = []
            for i, index in enumerate(order):
                row = train[index]
                batch = encode(processor, row, Image.open(row["image_path"]).convert("RGB"))
                batch = {k: v.to(model.device) for k, v in batch.items()}
                with torch.autocast(device, dtype=torch.bfloat16):
                    loss = model(**batch).loss / args.accumulate
                loss.backward()
                running.append(float(loss) * args.accumulate)
                if (i + 1) % args.accumulate == 0 or i + 1 == len(order):
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True)
                    update += 1
                    if update % 20 == 0:
                        row_log = dict(epoch=epoch, update=update, loss=float(np.mean(running[-20 * args.accumulate:])),
                                       lr=scheduler.get_last_lr()[0], elapsed_s=round(time.time() - began))
                        log.write(json.dumps(row_log) + "\n"); log.flush()
            model.eval()
            metrics[f"epoch_{epoch}"] = evaluate(processor, model, calib)
            (output / "metrics.json").write_text(json.dumps(metrics, indent=1) + "\n")
            print(json.dumps(dict(epoch=epoch, **metrics[f"epoch_{epoch}"])), flush=True)
            model.save_pretrained(output / f"adapter_epoch_{epoch:02d}")
            hit = metrics[f"epoch_{epoch}"]["hit_rate"] or 0.0
            if hit > best:
                best = hit
                (output / "selected.json").write_text(json.dumps(dict(epoch=epoch, hit_rate=hit)) + "\n")
    (output / "summary.json").write_text(json.dumps(dict(state="complete", updates=update,
                                                          elapsed_s=round(time.time() - began))) + "\n")


WORKER = r'''#!/usr/bin/env bash
set -euo pipefail
source "$BASELINE_REPO/env.sh"
# pointing comes from the copy made at submission; peft from the training extras folder (not in the shared env).
export PYTHONPATH="$RUN_DIR/code:$BASELINE_REPO:$PART_BASELINE_ROOT/../envs/train_extras:$PYTHONPATH" PYTHONUNBUFFERED=1
cd "$RUN_DIR/code"
exec "$PART_PYTHON" -u -m pointing.train run --output "$OUTPUT" {args}
'''


def plan(args):
    """One Slurm GPU job; the code is copied at submission (as the chain and onboard runs)."""
    from chain_data.pilot import git_state
    root = Path(__file__).resolve().parents[1]
    run_dir, output = STORE / "recordings" / args.name, STORE / "models" / "pointing" / args.name
    if run_dir.exists() or output.exists():
        raise FileExistsError(run_dir if run_dir.exists() else output)
    forward = ["--datasets", *args.datasets, "--train-examples", str(args.train_examples), "--eval-examples",
               str(args.eval_examples), "--epochs", str(args.epochs), "--rank", str(args.rank), "--lr", str(args.lr),
               "--accumulate", str(args.accumulate), "--seed", str(args.seed)] + (["--smoke"] if args.smoke else [])
    command = ["sbatch", "--parsable", "--account=xna8aw_base", "--partition=gpu", "--gres=gpu:1",
               "--constraint=" + args.constraint, "--cpus-per-task=8", "--mem=" + args.mem, "--time=" + args.time,
               "--no-requeue", "--job-name=pointing", f"--export=ALL,RUN_DIR={run_dir},OUTPUT={output},BASELINE_REPO={root}",
               f"--output={run_dir}/%j.out", f"--error={run_dir}/%j.err", str(run_dir / "worker.sh")]
    if args.after:  # e.g. the check run: this job starts only if that one ends without error
        command.insert(-1, f"--dependency=afterok:{args.after}")
    if not args.submit:
        print(" ".join(command)); print(" ".join(forward))
        return
    state = git_state()
    if any(" pointing/" in line for line in state["dirty"]):
        raise RuntimeError("commit pointing/ before submitting")
    run_dir.mkdir(parents=True)
    shutil.copytree(root / "pointing", run_dir / "code" / "pointing", ignore=shutil.ignore_patterns("__pycache__"))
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
    r.add_argument("--datasets", nargs="+", required=True)
    r.add_argument("--train-examples", type=int, default=40000)
    r.add_argument("--eval-examples", type=int, default=1000)
    r.add_argument("--epochs", type=int, default=2)
    r.add_argument("--rank", type=int, default=16)
    r.add_argument("--lr", type=float, default=1e-4)
    r.add_argument("--accumulate", type=int, default=16)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--smoke", action="store_true", help="16 train / 8 eval rows, to check the code path")
    p = sub.add_parser("plan")
    p.add_argument("--name", required=True)
    for action in r._actions[1:]:
        if action.dest not in ("output",):
            p._add_action(action)
    p.add_argument("--constraint", default="a100_80gb")
    p.add_argument("--mem", default="64G")
    p.add_argument("--time", default="24:00:00")
    p.add_argument("--after", help="Slurm job id that must end successfully before this job starts")
    p.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    run(args) if args.cmd == "run" else plan(args)


if __name__ == "__main__":
    main()
