"""Serve base Qwen or a completed long-horizon adapter on localhost."""
import argparse
import base64
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
import os
from pathlib import Path
import time
from PIL import Image
from ..core.packet import SCHEMA
from ..tasks import TASKS
from ..core.contracts import CONTINUE, STOP, Decision
from .choice import choose
from .prompt import system


# traverse (nav_open_pick) is the door-open report, gated like finish in nav_open_door.
GATED = ("open", "finish", "recover", "traverse", STOP)


def check_adapter(path, revision, task):
    manifest = json.loads((Path(path) / "task_manifest.json").read_text())
    if (manifest["schema"] != SCHEMA or manifest["task"] != task.name or manifest["base_revision"] != revision
            or manifest["prompt_sha256"] != hashlib.sha256(system(task).encode()).hexdigest()):
        raise ValueError("Adapter does not match this schema, task, prompt or base model")
    for name, expected in manifest["weights_sha256"].items():
        if hashlib.sha256((Path(path) / name).read_bytes()).hexdigest() != expected:
            raise ValueError("Adapter weights changed")


def conversation(values, task, limit=8):
    if len(values) != 2 or values[0] != {"role": "system", "content": system(task)}:
        raise ValueError("Unexpected system prompt")
    content, images = [], 0
    for item in values[1]["content"]:
        if item["type"] == "text":
            content.append(dict(type="text", text=item["text"]))
            continue
        prefix = "data:image/png;base64,"
        url = item["image_url"]["url"]
        if not url.startswith(prefix):
            raise ValueError("Only inline PNG images are accepted")
        with Image.open(io.BytesIO(base64.b64decode(url[len(prefix):], validate=True))) as image:
            content.append(dict(type="image", image=image.convert("RGB")))
        images += 1
    if not 1 <= images <= limit:
        raise ValueError("Unexpected image count")
    return [values[0], dict(role="user", content=content)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", default="nav_open_door")
    p.add_argument("--model-preparation", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--decision", choices=("constrained", "generate"), default="constrained",
                   help="constrained scores each command after the shared answer prefix")
    p.add_argument("--threshold", type=float,
                   help="constrained only: follow open/finish/recover/stop only at or above this probability, else continue")
    p.add_argument("--finish-threshold", type=float, help="separate threshold for finish (default: --threshold)")
    a = p.parse_args()
    os.environ["HF_DEACTIVATE_ASYNC_LOAD"] = "1"
    import torch
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
    torch.cuda.init()
    task = TASKS[a.task]
    ready = json.loads(a.model_preparation.read_text())
    if a.adapter:
        check_adapter(a.adapter, ready["revision"], task)
    a.output.mkdir(parents=True, exist_ok=False)
    processor = AutoProcessor.from_pretrained(ready["path"], local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(ready["path"], local_files_only=True, dtype=torch.bfloat16,
                                                          device_map={"": 0}, attn_implementation="sdpa", disable_mmap=True)
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter, is_trainable=False, local_files_only=True)
    model.eval()
    name = "qwen-long-horizon-adapter" if a.adapter else "qwen-long-horizon-base"

    def generate(request):
        if request["model"] != name:
            raise ValueError("Requested model is not the loaded model")
        inputs = processor.apply_chat_template(conversation(request["messages"], task), tokenize=True,
                                               add_generation_prompt=True, enable_thinking=False,
                                               return_dict=True, return_tensors="pt").to(model.device)
        began = time.perf_counter()
        scores = None
        if a.decision == "constrained":
            command, scores = choose(model, inputs, processor.tokenizer, task)
            limit = a.finish_threshold if command == "finish" and a.finish_threshold is not None else a.threshold
            if limit is not None and command in GATED and scores[command] < limit:
                command = CONTINUE
            text, reason = Decision(command).answer(), "stop"
        else:
            with torch.inference_mode():
                out = model.generate(**inputs, max_new_tokens=32, do_sample=False, use_cache=True)
            tokens = out[0, inputs["input_ids"].shape[1]:]
            stops = {processor.tokenizer.eos_token_id}
            eos = model.generation_config.eos_token_id
            stops |= set(eos) if isinstance(eos, (list, tuple)) else {eos}
            text = processor.tokenizer.decode(tokens, skip_special_tokens=True).strip()
            reason = "stop" if len(tokens) and int(tokens[-1]) in stops else "length"
        with (a.output / "calls.jsonl").open("a") as stream:
            stream.write(json.dumps(dict(text=text, finish_reason=reason, scores=scores,
                                         seconds=time.perf_counter() - began)) + "\n")
        return dict(model=name, choices=[dict(index=0, finish_reason=reason, message=dict(role="assistant", content=text))])

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            try:
                size = int(self.headers.get("Content-Length", 0))
                if self.path != "/v1/chat/completions" or not 0 < size <= 30_000_000:
                    raise ValueError("Unsupported request")
                code, value = 200, generate(json.loads(self.rfile.read(size)))
            except Exception as error:
                code, value = 500, dict(error=f"{type(error).__name__}: {error}")
            body = json.dumps(value).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = HTTPServer(("127.0.0.1", 0), Handler)
    (a.output / "ready.json").write_text(json.dumps(dict(port=server.server_port, model=name, decision=a.decision, threshold=a.threshold, finish_threshold=a.finish_threshold,
                                                     adapter=str(a.adapter) if a.adapter else None)) + "\n")
    server.serve_forever()


if __name__ == "__main__":
    main()
