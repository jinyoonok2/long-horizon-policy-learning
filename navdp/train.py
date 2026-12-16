"""Fine-tune NavDP (point goal) on the chain navigation examples of `navdp.export`.

Model: the public X-NavDP network (`navigation_opening.navdp_training.model.load`, pinned source and checkpoint in
$PART_BASELINE_ROOT/../models/navigation/navdp/<sha>). Its RGB-D encoder (Depth-Anything ViT-S backbone + memory
transformer) and the image/pixel-goal encoders stay frozen; the point-goal encoder, the diffusion decoder and the
action head are trained (`model.trainable`, as in the course). The critic head is not trained.

Init (`--init`, training rules: say which in the pre-training check):
- `scratch`: the trained layers are re-initialised at random (the frozen encoders keep the public weights);
- `pretrained`: the trained layers start from the public X-NavDP weights (not a checkpoint of ours).

Goal (`--goal`): `subgoal` (the expert's position 0.5-2.0 m ahead, as the onboard A* sub-goals) or `end` (the
navigation segment's end). Data: prepared/navdp/<dataset>/manifest_*.jsonl; train on "train" houses, evaluate on
"calibration" houses (`pointing.export.house_split`). Queries whose goal is beside or behind the robot (x <= 0, which
the export clips to 0, so the goal no longer matches the path) are left out of both; onboard, the robot must turn
towards such a sub-goal before NavDP is asked.

Steps: (1) memory features from the frozen RGB-D encoder for every query, cached as float16 per chain;
(2) diffusion training (objective of the course: noise MSE, AdamW, clip 1.0); (3) evaluation before training and
after each epoch on the calibration queries: noise MSE (fixed noise) and, on up to `--sample-queries` queries,
16 sampled trajectories per query. Errors are in metres, over the moving waypoints only (the path ends at the goal
and the remaining waypoints repeat it): the best sample, the sample NavDP's own critic ranks first, the sample that
ends nearest the goal, the mean of the 16, and the reference every model must beat, a straight line to the goal.
`curved` = the third of the sampled queries where the line is worst. Selected epoch: lowest critic-first error.

    python -m navdp.train run --output $PART_BASELINE_ROOT/models/navdp/<name> --datasets ... --init scratch [--smoke]
    python -m navdp.train plan --name <name> --datasets ... --init scratch [--after JOBID] [--submit]  # Slurm GPU job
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

from navdp import inputs

STORE = Path(os.environ.get("PART_BASELINE_ROOT", "/bigtemp/xna8aw/long-horizon-policy-learning/baseline"))
MODEL_ROOT = Path(os.environ.get("NAVDP_MODEL_ROOT", "/bigtemp/xna8aw/long-horizon-policy-learning/models/navigation/"
                                                     "navdp/7cee38a8d8308874d2b8488783c612f42060ac41"))
TRAINED_PREFIXES = ("point_encoder.", "decoder.", "input_embed.", "cond_pos_embed.", "out_pos_embed.", "layernorm.",
                    "action_head.")


def chains(datasets: list[str]) -> list[dict]:
    rows = []
    for name in datasets:
        folder = STORE / "prepared" / "navdp" / name
        for manifest in sorted(folder.glob("manifest_p*.jsonl")):
            for line in manifest.open():
                row = json.loads(line)
                if row.get("file"):
                    rows.append(dict(row, dataset=name, path=str(folder / row["file"])))
    return rows


def reinitialise(model) -> list[str]:
    """Random init of the trained layers (scratch), with each layer's own PyTorch default init (as when NavDP is
    built); returns the names of the re-initialised modules. Every trained parameter must be covered."""
    done, covered = [], set()
    for name, module in model.named_modules():
        if not name or not (name + ".").startswith(TRAINED_PREFIXES):
            continue
        own = [n for n, _ in module.named_parameters(recurse=False)]
        if not own:
            continue
        reset = getattr(module, "reset_parameters", None) or getattr(module, "_reset_parameters", None)  # attention
        if reset is None:
            raise RuntimeError(f"no init for {name}")
        reset()
        done.append(name)
        covered.update(f"{name}.{n}" for n in own)
    missing = [n for n, _ in model.named_parameters() if n.startswith(TRAINED_PREFIXES) and n not in covered]
    if missing:
        raise RuntimeError(f"trained parameters left at the public weights: {missing[:5]}")
    return done


def features(model, rows, cache: Path, device) -> None:
    """Frozen RGB-D memory tokens for every query of every chain (float16, one file per chain)."""
    import h5py
    import torch
    cache.mkdir(parents=True, exist_ok=True)
    blank = np.zeros((inputs.SIZE, inputs.SIZE, 3), np.float32)
    for number, row in enumerate(rows):
        out = cache / f"{row['dataset']}__{row['file']}"
        if out.exists():
            continue
        with h5py.File(row["path"], "r") as f:
            frames = {int(i): k for k, i in enumerate(f["rgb_frame"][:])}
            rgb, depth, history = f["rgb"][:], f["depth_mm"][:], f["history"][:]
        memories = []
        with torch.inference_mode():
            for start in range(0, len(history), 16):
                hist = history[start:start + 16]
                images = np.array([[inputs.navdp_rgb(rgb[frames[i]]) if i >= 0 else blank for i in h] for h in hist])
                current = np.array([inputs.navdp_depth(d) for d in depth[start:start + 16]])
                embedding = model.rgbd_encoder(images, current)
                if not torch.isfinite(embedding).all():
                    raise RuntimeError(f"non-finite features: {row['path']}")
                memories.append(embedding.float().cpu().numpy().astype(np.float16))
        with h5py.File(out.with_suffix(".tmp"), "w") as f:
            f.create_dataset("memory", data=np.concatenate(memories))
        out.with_suffix(".tmp").replace(out)
        if number % 200 == 0:
            print(json.dumps(dict(features=number + 1, chains=len(rows))), flush=True)


class Data:
    """All queries of the given chains: memory tokens (cache) + goal + actions + waypoints, read once into RAM
    (about 0.1 MB per query, 8 GB for all chains); opening the files per batch costs about 50 ms per file."""

    def __init__(self, rows, cache: Path, goal: str):
        import h5py
        prefix, target = ("subgoal", "subgoal") if goal == "subgoal" else ("end", "end_goal")
        self.chains = []
        for row in rows:
            with h5py.File(cache / f"{row['dataset']}__{row['file']}", "r") as m, h5py.File(row["path"], "r") as f:
                arrays = (m["memory"][:], f[target][:], f[f"{prefix}_actions"][:], f[f"{prefix}_waypoints"][:])
            if any(len(a) != row["queries"] for a in arrays):
                raise RuntimeError(f"query count differs from the manifest: {row['path']}")
            self.chains.append(arrays)
        queries = [(c, q) for c, row in enumerate(rows) for q in range(row["queries"])]
        self.index = [(c, q) for c, q in queries if self.chains[c][1][q, 0] > 0]  # goal in front (see the module note)
        self.dropped = len(queries) - len(self.index)

    def batch(self, items, device):
        import torch
        return tuple(torch.as_tensor(np.stack([self.chains[c][k][q] for c, q in items]), device=device,
                                     dtype=torch.float32) for k in range(4))


def evaluate(model, data: Data, items, sample_items, device) -> dict:
    import torch
    from navigation_opening.navdp_training.model import objective
    model.eval()
    generator = torch.Generator(device=device).manual_seed(20261214)
    total, seen = 0.0, 0
    with torch.inference_mode():
        for start in range(0, len(items), 32):
            memory, goal, actions, _ = data.batch(items[start:start + 32], device)
            loss = objective(model, memory, goal, actions, generator=generator)
            total += float(loss) * len(memory)
            seen += len(memory)
        errors = {}
        torch.manual_seed(20261214)
        for start in range(0, len(sample_items), 8):
            memory, goal, _, waypoints = data.batch(sample_items[start:start + 8], device)
            n, k = len(memory), 16
            rgbd = torch.repeat_interleave(memory, k, dim=0)
            point = torch.repeat_interleave(model.point_encoder(goal).unsqueeze(1), k, dim=0)
            action = torch.randn((n * k, 24, 3), device=device)
            model.noise_scheduler.set_timesteps(model.noise_scheduler.config.num_train_timesteps)
            for t in model.noise_scheduler.timesteps:
                noise = model.predict_noise(action, t.unsqueeze(0), point, rgbd)
                action = model.noise_scheduler.step(model_output=noise, timestep=t, sample=action).prev_sample
            critic = model.predict_critic(action, rgbd).reshape(n, k)
            paths = torch.cumsum(action / 4.0, dim=1).reshape(n, k, 24, 3)[..., :2]
            for name, value in path_errors(paths, critic, goal[:, :2], waypoints[..., :2]).items():
                errors.setdefault(name, []).extend(value.tolist())
    errors = {name: np.array(value) for name, value in errors.items()}
    curved = np.argsort(-errors["line"], kind="stable")[:max(1, len(sample_items) // 3)]
    return dict(noise_mse=total / seen, queries=seen, sampled_queries=len(sample_items),
                error_m={name: float(value.mean()) for name, value in errors.items()},
                error_curved_m={name: float(value[curved].mean()) for name, value in errors.items()})


def path_errors(paths, critic, goal, target) -> dict:
    """Mean distance to the expert path over its moving waypoints, per query, for each way to pick a path.
    paths: n, k, 24, 2; critic: n, k; goal: n, 2; target: n, 24, 2 (robot frame, metres)."""
    import torch
    n, rows = len(paths), torch.arange(len(paths), device=paths.device)
    steps = torch.diff(target, dim=1, prepend=torch.zeros_like(target[:, :1])).norm(dim=-1)
    moving = (steps > 1e-4).float()
    moving[:, 0] = 1.0

    def error(path):  # n, ..., 24, 2
        mask = moving.reshape(n, *[1] * (path.ndim - 3), 24)
        wanted = target.reshape(n, *[1] * (path.ndim - 3), 24, 2)
        return ((path - wanted).norm(dim=-1) * mask).sum(dim=-1) / mask.sum(dim=-1)

    every = error(paths)
    distance = goal.norm(dim=-1, keepdim=True)
    along = torch.minimum(0.2 * torch.arange(1, 25, device=goal.device)[None], distance)  # the export's spacing
    line = along[..., None] * (goal / distance.clamp(min=1e-6))[:, None]
    nearest = (paths[:, :, -1] - goal[:, None]).norm(dim=-1).argmin(dim=1)
    return dict(best_of_16=every.min(dim=1).values, critic_first=every[rows, critic.argmax(dim=1)],
                nearest_goal=every[rows, nearest], mean_path=error(paths.mean(dim=1)), line=error(line))


def run(args):
    import torch
    from navigation_opening.navdp_training.model import load, objective, trainable
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    rows = chains(args.datasets)
    train_rows = [r for r in rows if r["split"] == "train"]
    calib_rows = [r for r in rows if r["split"] == "calibration"]
    if args.smoke:
        train_rows, calib_rows = train_rows[:6], calib_rows[:3]
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    model, report = load(MODEL_ROOT, device)
    reset = reinitialise(model) if args.init == "scratch" else []
    params = trainable(model)
    config = dict(vars(args), model_root=str(MODEL_ROOT), load_report=report, reinitialised=reset,
                  trained_parameters=sum(p.numel() for p in params), train_chains=len(train_rows),
                  calibration_chains=len(calib_rows), gpu=torch.cuda.get_device_name(0) if device != "cpu" else None,
                  init_note=("trained layers random; frozen encoders public X-NavDP" if args.init == "scratch"
                             else "trained layers from public X-NavDP weights; no checkpoint of ours"))
    (output / "config.json").write_text(json.dumps(config, indent=1) + "\n")
    cache = STORE / "prepared" / "navdp_features"  # frozen-encoder output; the same for every run
    features(model, train_rows + calib_rows, cache, device)
    train_data, calib_data = Data(train_rows, cache, args.goal), Data(calib_rows, cache, args.goal)
    calib_items = calib_data.index
    counts = dict(train_queries=len(train_data.index), calibration_queries=len(calib_items),
                  dropped_goal_not_in_front=dict(train=train_data.dropped, calibration=calib_data.dropped))
    (output / "config.json").write_text(json.dumps(dict(config, **counts), indent=1) + "\n")
    print(json.dumps(counts), flush=True)
    sample_items = random.Random(1).sample(calib_items, min(args.sample_queries, len(calib_items)))
    metrics = dict(epoch_0=evaluate(model, calib_data, calib_items, sample_items, device))
    (output / "metrics.json").write_text(json.dumps(metrics, indent=1) + "\n")
    print(json.dumps(dict(epoch=0, **metrics["epoch_0"])), flush=True)
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    best, began, update = float("inf"), time.time(), 0
    with (output / "training.jsonl").open("w") as log:
        for epoch in range(1, args.epochs + 1):
            order = list(train_data.index)
            random.Random(args.seed + epoch).shuffle(order)
            model.train()
            model.rgbd_encoder.eval(); model.pixel_encoder.eval(); model.image_encoder.eval()
            for start in range(0, len(order), args.batch):
                memory, goal, actions, _ = train_data.batch(order[start:start + args.batch], device)
                optimizer.zero_grad(set_to_none=True)
                loss = objective(model, memory, goal, actions)
                if not torch.isfinite(loss):
                    raise RuntimeError("non-finite training loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                update += 1
                if update % 50 == 0:
                    log.write(json.dumps(dict(epoch=epoch, update=update, loss=float(loss),
                                              elapsed_s=round(time.time() - began))) + "\n")
                    log.flush()
            metrics[f"epoch_{epoch}"] = evaluate(model, calib_data, calib_items, sample_items, device)
            (output / "metrics.json").write_text(json.dumps(metrics, indent=1) + "\n")
            print(json.dumps(dict(epoch=epoch, **metrics[f"epoch_{epoch}"])), flush=True)
            torch.save({k: v for k, v in model.state_dict().items() if k.startswith(TRAINED_PREFIXES)},
                       output / f"trained_layers_epoch_{epoch:02d}.pt")
            score = metrics[f"epoch_{epoch}"]["error_m"]["critic_first"]
            if score < best:
                best = score
                (output / "selected.json").write_text(json.dumps(dict(epoch=epoch, **metrics[f"epoch_{epoch}"])) + "\n")
    (output / "summary.json").write_text(json.dumps(dict(state="complete", updates=update,
                                                          elapsed_s=round(time.time() - began))) + "\n")


WORKER = r'''#!/usr/bin/env bash
set -euo pipefail
source "$BASELINE_REPO/env.sh"
# navdp comes from the copy made at submission; navigation_opening (course NavDP loader) from the worktree;
# diffusers (NavDP's scheduler) from the course overlay, not installed in the shared environment.
export PYTHONPATH="$RUN_DIR/code:$BASELINE_REPO:$PART_BASELINE_ROOT/../envs/navdp-overlay-20261126:$PYTHONPATH" PYTHONUNBUFFERED=1
cd "$RUN_DIR/code"
exec "$PART_PYTHON" -u -m navdp.train run --output "$OUTPUT" {args}
'''


def plan(args):
    from chain_data.pilot import git_state
    root = Path(__file__).resolve().parents[1]
    run_dir, output = STORE / "recordings" / args.name, STORE / "models" / "navdp" / args.name
    if run_dir.exists() or output.exists():
        raise FileExistsError(run_dir if run_dir.exists() else output)
    forward = ["--datasets", *args.datasets, "--init", args.init, "--goal", args.goal, "--epochs", str(args.epochs),
               "--batch", str(args.batch), "--lr", str(args.lr), "--sample-queries", str(args.sample_queries),
               "--seed", str(args.seed)] + (["--smoke"] if args.smoke else [])
    command = ["sbatch", "--parsable", "--account=xna8aw_base", "--partition=gpu", "--gres=gpu:1",
               "--constraint=" + args.constraint, f"--cpus-per-task={args.cpus}", "--mem=" + args.mem, "--time=" + args.time,
               "--no-requeue", "--job-name=navdp", f"--export=ALL,RUN_DIR={run_dir},OUTPUT={output},BASELINE_REPO={root}",
               f"--output={run_dir}/%j.out", f"--error={run_dir}/%j.err", str(run_dir / "worker.sh")]
    if args.after:
        command.insert(-1, f"--dependency=afterok:{args.after}")
    if not args.submit:
        print(" ".join(command)); print(" ".join(forward))
        return
    state = git_state()
    if any(" navdp/" in line for line in state["dirty"]):
        raise RuntimeError("commit navdp/ before submitting")
    run_dir.mkdir(parents=True)
    shutil.copytree(root / "navdp", run_dir / "code" / "navdp", ignore=shutil.ignore_patterns("__pycache__"))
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
    r.add_argument("--init", choices=("scratch", "pretrained"), required=True)
    r.add_argument("--goal", choices=("subgoal", "end"), default="subgoal")
    r.add_argument("--epochs", type=int, default=4)
    r.add_argument("--batch", type=int, default=16)
    r.add_argument("--lr", type=float, default=3e-5)
    r.add_argument("--sample-queries", type=int, default=1000)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--smoke", action="store_true", help="6 train / 3 calibration chains, to check the code path")
    p = sub.add_parser("plan")
    p.add_argument("--name", required=True)
    for action in r._actions[1:]:
        if action.dest not in ("output",):
            p._add_action(action)
    p.add_argument("--constraint", default="rtx_4000")  # 8 GB; training needs about 2 GB
    p.add_argument("--cpus", type=int, default=2)
    p.add_argument("--mem", default="32G")
    p.add_argument("--time", default="24:00:00")
    p.add_argument("--after", help="Slurm job id that must end successfully before this job starts")
    p.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    run(args) if args.cmd == "run" else plan(args)


if __name__ == "__main__":
    main()
