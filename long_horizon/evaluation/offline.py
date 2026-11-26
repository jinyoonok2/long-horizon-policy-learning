"""Offline decisions on frozen calibration rows with constrained command scoring.

Same rule for a base model and an adapter; reports the per-row probabilities too.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-preparation", type=Path, required=True)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--adapter", type=Path)
    a = p.parse_args()
    import torch
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
    from ..supervisor.choice import choose
    from ..supervisor.prompt import messages
    from ..supervisor.serve import check_adapter
    from ..supervisor.train import metrics
    from ..tasks import TASKS
    task = TASKS["nav_open_door"]
    ready = json.loads(a.model_preparation.read_text())
    manifest = json.loads((a.dataset / "manifest.json").read_text())
    for name, expected in manifest["files_sha256"].items():
        if hashlib.sha256((a.dataset / name).read_bytes()).hexdigest() != expected:
            raise ValueError("Prepared index changed: " + name)
    rows = [json.loads(x) for x in (a.dataset / "calibration.jsonl").read_text().splitlines()]
    a.output.mkdir(parents=True, exist_ok=False)
    processor = AutoProcessor.from_pretrained(ready["path"], local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(ready["path"], local_files_only=True, dtype=torch.bfloat16,
                                                          device_map={"": 0}, attn_implementation="sdpa")
    if a.adapter:
        check_adapter(a.adapter, ready["revision"], task)
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter, is_trainable=False, local_files_only=True)
    model.eval()
    root, pairs, began = Path(manifest["root"]), [], time.perf_counter()
    with (a.output / "predictions.jsonl").open("x") as stream:
        for row in rows:
            inputs = processor.apply_chat_template(messages(row["inputs"], task, root=root), tokenize=True,
                                                   add_generation_prompt=True, enable_thinking=False,
                                                   return_dict=True, return_tensors="pt").to(model.device)
            command, scores = choose(model, inputs, processor.tokenizer, task)
            pairs.append((row["target"]["command"], command))
            stream.write(json.dumps(dict(origin=row["origin"], episode=row["episode"], query=row["query"],
                                         truth=pairs[-1][0], prediction=command, scores=scores)) + "\n")
    value = metrics(pairs, task.commands)
    value.update(model=ready["repo"], revision=ready["revision"], adapter=str(a.adapter) if a.adapter else None,
                 decision="constrained command scoring", calibration_sha256=manifest["files_sha256"]["calibration.jsonl"],
                 seconds=time.perf_counter() - began, gpu=torch.cuda.get_device_name())
    (a.output / "metrics.json").write_text(json.dumps(value, indent=2) + "\n")
    print(json.dumps({k: v for k, v in value.items() if k != "confusion"}))


if __name__ == "__main__":
    main()
