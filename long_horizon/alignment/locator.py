"""Learned handle locator: NavDP head RGB-D -> handle position in the base frame and whether it is in view.

ResNet-18 (ImageNet weights, a fourth input channel for depth) regresses the handle's base-frame xy and a
visibility logit. Training uses `alignment.data` frames from training houses only; the position loss covers
visible frames. Horizontal flips mirror the label (y -> -y).

    python -m long_horizon.alignment.locator train --train D/train --val D/calibration --output M
"""
import argparse
import json
from pathlib import Path
import time
import numpy as np

DEPTH_SCALE = 5.
MEAN, STD = np.array([.485, .456, .406], np.float32), np.array([.229, .224, .225], np.float32)


def network(pretrained=True):
    import torch
    import torchvision
    net = torchvision.models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
    conv = net.conv1
    net.conv1 = torch.nn.Conv2d(4, 64, 7, 2, 3, bias=False)
    with torch.no_grad():
        net.conv1.weight[:, :3] = conv.weight
        net.conv1.weight[:, 3:] = conv.weight.mean(1, keepdim=True)
    net.fc = torch.nn.Linear(net.fc.in_features, 3)
    return net


def inputs(rgb, depth):
    """uint8 RGB (..., H, W, 3) and depth in metres (..., H, W) -> float tensor (..., 4, H, W)."""
    import torch
    rgb = (np.asarray(rgb, np.float32) / 255. - MEAN) / STD
    depth = np.asarray(depth, np.float32)[..., None] / DEPTH_SCALE
    return torch.from_numpy(np.ascontiguousarray(np.concatenate([rgb, depth], -1).swapaxes(-1, -3).swapaxes(-1, -2)))


def load_split(root):
    rgbs, depths, xy, seen, cases = [], [], [], [], []
    for labels in sorted(Path(root).glob("*/labels.json")):
        meta = json.loads(labels.read_text())
        frames = np.load(labels.parent / "frames.npz")
        rgbs.append(frames["rgb"])
        depths.append(frames["depth"])
        xy += [r["handle_base"][:2] for r in meta["rows"]]
        seen += [r["visible"] for r in meta["rows"]]
        cases += [labels.parent.name] * len(meta["rows"])
    return (np.concatenate(rgbs), np.concatenate(depths), np.asarray(xy, np.float32), np.asarray(seen, bool),
            np.asarray(cases))


def evaluate(net, data, device, batch=128):
    import torch
    rgb, depth, xy, seen, _ = data
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(rgb), batch):
            out.append(net(inputs(rgb[i:i + batch], depth[i:i + batch]).to(device)).float().cpu().numpy())
    out = np.concatenate(out)
    error = np.linalg.norm(out[:, :2] - xy, axis=1)[seen]
    bearing = np.abs(np.arctan2(np.sin(np.arctan2(out[:, 1], out[:, 0]) - np.arctan2(xy[:, 1], xy[:, 0])),
                                np.cos(np.arctan2(out[:, 1], out[:, 0]) - np.arctan2(xy[:, 1], xy[:, 0]))))[seen]
    rng = np.linalg.norm(out[:, :2], axis=1)[seen] - np.linalg.norm(xy, axis=1)[seen]
    called = out[:, 2] > 0
    return dict(frames=int(len(xy)), visible=int(seen.sum()), visibility_accuracy=float((called == seen).mean()),
                missed_visible=int((~called & seen).sum()), false_visible=int((called & ~seen).sum()),
                xy_error_median_m=float(np.median(error)), xy_error_p90_m=float(np.percentile(error, 90)),
                bearing_error_median_rad=float(np.median(bearing)), bearing_error_p90_rad=float(np.percentile(bearing, 90)),
                range_error_median_m=float(np.median(np.abs(rng))))


def train(a):
    import torch
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    device = a.device
    tr, va = load_split(a.train), load_split(a.val)
    print(json.dumps(dict(train=len(tr[2]), train_visible=int(tr[3].sum()), train_houses=len(set(tr[4])),
                          val=len(va[2]), val_visible=int(va[3].sum()), val_houses=len(set(va[4])))), flush=True)
    net = network().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * (len(tr[2]) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=.1)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    a.output.mkdir(parents=True, exist_ok=True)
    history, began = [], time.perf_counter()
    for epoch in range(a.epochs):
        net.train()
        order = rng.permutation(len(tr[2]))
        losses = []
        for i in range(0, len(order) - a.batch + 1, a.batch):
            idx = np.sort(order[i:i + a.batch])
            rgb, depth = tr[0][idx].copy(), tr[1][idx].astype(np.float32)
            xy, seen = tr[2][idx].copy(), tr[3][idx]
            flip = rng.random(len(idx)) < .5
            rgb[flip], depth[flip], xy[flip, 1] = rgb[flip][:, :, ::-1], depth[flip][:, :, ::-1], -xy[flip, 1]
            gain = rng.uniform(.7, 1.3, (len(idx), 1, 1, 3))
            rgb = np.clip(rgb * gain + rng.normal(0, 8, (len(idx), 1, 1, 1)), 0, 255)
            x = inputs(rgb, depth).to(device)
            xy_t = torch.from_numpy(xy).to(device)
            seen_t = torch.from_numpy(seen).to(device)
            with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
                out = net(x).float()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(out[:, 2], seen_t.float())
            if seen_t.any():
                loss = loss + torch.nn.functional.smooth_l1_loss(out[seen_t, :2], xy_t[seen_t], beta=.1)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(float(loss))
        report = dict(epoch=epoch + 1, loss=float(np.mean(losses)), seconds=round(time.perf_counter() - began),
                      val=evaluate(net, va, device))
        history.append(report)
        print(json.dumps(report), flush=True)
    torch.save(net.state_dict(), a.output / "locator.pt")
    (a.output / "training.json").write_text(json.dumps(dict(
        train=str(a.train), val=str(a.val), epochs=a.epochs, batch=a.batch, lr=a.lr, seed=a.seed,
        network="resnet18 ImageNet, RGB + depth/5, outputs base-frame handle xy and visibility logit",
        history=history), indent=1) + "\n")


class HandleLocator:
    """Runtime wrapper: one head frame -> (handle xy in the base frame, probability that it is in view)."""
    def __init__(self, weights, device="cuda"):
        import torch
        self.device = device
        self.net = network(pretrained=False)
        self.net.load_state_dict(torch.load(weights, map_location=device, weights_only=True))
        self.net.to(device).eval()

    def __call__(self, rgb, depth):
        import torch
        with torch.no_grad():
            out = self.net(inputs(rgb[None], depth[None]).to(self.device)).float().cpu().numpy()[0]
        return out[:2].astype(float), float(1 / (1 + np.exp(-out[2])))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train")
    t.add_argument("--train", type=Path, required=True)
    t.add_argument("--val", type=Path, required=True)
    t.add_argument("--output", type=Path, required=True)
    t.add_argument("--epochs", type=int, default=20)
    t.add_argument("--batch", type=int, default=64)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--device", default="cuda")
    e = sub.add_parser("evaluate", help="offline errors of a trained locator on one data split")
    e.add_argument("--data", type=Path, required=True)
    e.add_argument("--weights", type=Path, required=True)
    e.add_argument("--device", default="cuda")
    a = p.parse_args()
    if a.command == "train":
        train(a)
    else:
        locator = HandleLocator(a.weights, a.device)
        print(json.dumps(evaluate(locator.net, load_split(a.data), a.device), indent=1))


if __name__ == "__main__":
    main()
