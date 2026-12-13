"""Molmo2 as the pointer (PROJECT_PLAN Next steps 3): loading, prompts, point text, and a zero-shot probe.

Model: `allenai/Molmo2-4B` (Qwen3-4B-Instruct + SigLIP 2, Apache-2.0, ~5B parameters), pinned to one revision.
Points are written the way Molmo2 writes them: coordinates scaled to 0-1000 of the image width and height inside
a `<points coords="...">` tag (model card parser: `COORD_REGEX` / `POINTS_REGEX` below). A target that is not
visible gets `NOT_VISIBLE` (no tag), so a parsed answer without points means "not visible".

    python -m pointing.molmo2 probe --dataset chain_wave6_20261208 --n 8 [--device cpu]
"""
import argparse
import json
import os
from pathlib import Path
import re
import time

import numpy as np

MODEL_ID = "allenai/Molmo2-4B"
REVISION = "042abfa7a38879a376cec03d949eff0aefaa0600"
COORD_REGEX = re.compile(r"<(?:points|tracks).*? coords=\"([0-9\t:;, .]+)\"/?>")
POINTS_REGEX = re.compile(r"([0-9]+) ([0-9]{3,4}) ([0-9]{3,4})")
NOT_VISIBLE = "There are none."
HIT_FRACTION = 0.05  # a predicted point counts as a hit within 5 % of the image width of a labelled mask point


def prompt(query: str) -> str:
    return f"Point to {query}."


def answer(row: dict) -> str:
    """Training target in Molmo2's own single-image form, e.g. `<points coords="1 1 346 729">door handle.</points>`
    (image 1, point 1, x and y in 0-1000, at least 3 digits). One point: the labelled mask point nearest the
    mean of the mask points (it lies on the target). Not visible -> NOT_VISIBLE."""
    if not row["visible"]:
        return NOT_VISIBLE
    points = np.asarray(row["points"], dtype=float)
    x, y = points[np.argmin(np.linalg.norm(points - points.mean(axis=0), axis=1))]
    x, y = (int(round(min(max(v, 0.0), 1.0) * 1000)) for v in (x, y))
    name = re.sub(r"^the ", "", row["query"])
    return f'<points coords="1 1 {x:03d} {y:03d}">{name}.</points>'


def parse(text: str, width: int, height: int) -> np.ndarray:
    """Model text -> (N, 2) pixel points (x, y); empty when the answer has no points."""
    points = []
    for coords in COORD_REGEX.finditer(text):
        for match in POINTS_REGEX.finditer(coords.group(1)):
            x, y = float(match.group(2)) / 1000 * width, float(match.group(3)) / 1000 * height
            if 0 <= x <= width and 0 <= y <= height:
                points.append((x, y))
    return np.asarray(points, dtype=float).reshape(-1, 2)


def load(device: str = "cuda", dtype: str = "bfloat16"):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    processor = AutoProcessor.from_pretrained(MODEL_ID, revision=REVISION, trust_remote_code=True, padding_side="left")
    model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, revision=REVISION, trust_remote_code=True,
                                                        dtype=getattr(torch, dtype)).to(device).eval()
    return processor, model


def generate(processor, model, image, query: str, max_new_tokens: int = 64) -> str:
    import torch
    messages = [{"role": "user", "content": [dict(type="text", text=prompt(query)), dict(type="image", image=image)]}]
    inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt",
                                           return_dict=True)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return processor.tokenizer.decode(output[0, inputs["input_ids"].size(1):], skip_special_tokens=True)


def score(predicted: np.ndarray, row: dict, width: int, height: int) -> dict:
    """Visibility agreement, and for visible targets whether the first predicted point is near a mask point."""
    said_visible = len(predicted) > 0
    out = dict(visible=row["visible"], said_visible=said_visible, hit=None, error_px=None)
    if row["visible"] and said_visible:
        labels = np.asarray(row["points"], dtype=float) * [width, height]
        error = float(np.min(np.linalg.norm(labels - predicted[0], axis=1)))
        out.update(error_px=round(error, 1), hit=error <= HIT_FRACTION * width)
    return out


def probe(args):
    from PIL import Image
    store = Path(os.environ["PART_BASELINE_ROOT"]) / "prepared" / "pointing" / args.dataset
    rows = [json.loads(line) for path in sorted(store.glob("examples*.jsonl")) for line in path.open()]
    rows = [r for r in rows if r["split"] == "calibration"]
    rng = np.random.default_rng(args.seed)
    chosen = [rows[i] for i in rng.choice(len(rows), size=min(args.n, len(rows)), replace=False)]
    started = time.time()
    processor, model = load(args.device, "float32" if args.device == "cpu" else "bfloat16")
    print(json.dumps(dict(loaded_s=round(time.time() - started, 1))), flush=True)
    for row in chosen:
        image = Image.open(store / row["image"]).convert("RGB")
        tick = time.time()
        text = generate(processor, model, image, row["query"])
        result = dict(image=row["image"], query=row["query"], raw=text, seconds=round(time.time() - tick, 1),
                      **score(parse(text, *image.size), row, *image.size))
        print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe")
    p.add_argument("--dataset", required=True)
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    args = parser.parse_args()
    probe(args)


if __name__ == "__main__":
    main()
