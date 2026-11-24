"""Serve the frozen phase VLM locally without changing robot dependencies."""
import argparse
import base64
from contextlib import nullcontext
import io
import json
import os
import faulthandler
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import time

from PIL import Image
from ..missions import digest, save
from .phase_prompt import SYSTEM

BASE_NAME = "qwen-phase-base"
ADAPTER_NAME = "qwen-phase-lora"


def decode_messages(messages):
    """Decode only bounded RGB attachments; retain the exact training text."""
    if not isinstance(messages, list) or len(messages) != 2:
        raise ValueError("Expected one system and one user message")
    if messages[0] != {"role": "system", "content": SYSTEM} or messages[1].get("role") != "user":
        raise ValueError("The frozen training system prompt is required")
    result = [dict(messages[0]), dict(role="user", content=[])]
    images = 0
    for item in messages[1]["content"]:
        if item.get("type") == "text":
            result[1]["content"].append(dict(type="text", text=item["text"]))
        elif item.get("type") == "image_url":
            url = item["image_url"]["url"]
            prefix = "data:image/png;base64,"
            if not url.startswith(prefix):
                raise ValueError("Only inline PNG camera observations are accepted")
            raw = base64.b64decode(url[len(prefix):], validate=True)
            with Image.open(io.BytesIO(raw)) as source:
                if max(source.size) > 640:
                    raise ValueError("Camera attachment exceeds the frozen image budget")
                image = source.convert("RGB")
            images += 1
            result[1]["content"].append(dict(type="image", image=image))
        else:
            raise ValueError("Unexpected message field")
    if not 1 <= images <= 5:
        raise ValueError("Expected one to five camera observations")
    return result


def generation_finish_reason(tokens, generation_eos, tokenizer_eos):
    """Model generation and chat tokenizer can define different valid EOS IDs."""
    stops=set()
    for value in (generation_eos,tokenizer_eos):
        if value is None:continue
        stops.update(value if isinstance(value,(tuple,list,set)) else [value])
    return "stop" if len(tokens) and int(tokens[-1]) in stops else "length"


class Engine:
    def __init__(self, training_run, output):
        # Avoid background mmap/page-fault loading stalls observed on a shared-filesystem GPU node.
        # This changes loading only; tensor values and greedy inference are checked against the parent run.
        os.environ['HF_DEACTIVATE_ASYNC_LOAD']='1'
        faulthandler.dump_traceback_later(180,repeat=True)
        import torch
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
        from peft import PeftModel
        print(json.dumps(dict(state='initializing_cuda')),flush=True)
        if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
            raise RuntimeError('One allocated CUDA GPU is required')
        torch.cuda.init()
        torch.zeros(1,device='cuda')
        torch.cuda.synchronize()
        self.torch = torch
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=False)
        training_run = Path(training_run)
        plan = json.loads((training_run / "train_plan.json").read_text())
        summary = json.loads((training_run / "initial/summary.json").read_text())
        if summary["state"] != "complete" or summary["train_plan_sha256"] != digest(training_run / "train_plan.json"):
            raise ValueError("A completed unchanged training run is required")
        ready = json.loads(Path(plan["model_preparation"]).read_text())
        adapter = training_run / "initial/adapter"
        self.processor = AutoProcessor.from_pretrained(ready["path"], local_files_only=True)
        print(json.dumps(dict(state='loading_base_synchronously')),flush=True)
        base = Qwen3_5ForConditionalGeneration.from_pretrained(ready["path"], local_files_only=True,
            dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa",disable_mmap=True)
        print(json.dumps(dict(state='loading_adapter')),flush=True)
        self.model = PeftModel.from_pretrained(base, adapter, is_trainable=False, local_files_only=True)
        self.model.eval()
        faulthandler.cancel_dump_traceback_later()
        self.calls = 0
        self.receipt = dict(repo=plan["repo"], revision=plan["revision"],
            train_plan_sha256=digest(training_run / "train_plan.json"),
            adapter_sha256={p.name:digest(p) for p in adapter.glob("*.safetensors")},
            decoding="greedy, non-thinking, 32 tokens; router validates JSON; no grammar constraint",
            base_name=BASE_NAME, adapter_name=ADAPTER_NAME,
            generation_eos=self.model.generation_config.eos_token_id,
            tokenizer_eos=self.processor.tokenizer.eos_token_id,
            model_inputs="exact phase_prompt.py instruction, RGB/joint history and action counts",
            weight_loader=dict(async_loading=False,mmap=False,cuda_initialized_on_main_thread=True))
        save(self.output / "receipt.json", self.receipt)

    def generate(self, request):
        if request.get("model") not in (BASE_NAME, ADAPTER_NAME):
            raise ValueError("Unknown frozen phase model")
        messages = decode_messages(request["messages"])
        inputs = self.processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
            enable_thinking=False, return_dict=True, return_tensors="pt").to(self.model.device)
        if inputs["input_ids"].shape[1] + 32 > 4096:
            raise ValueError("Request exceeds the training token budget")
        context = self.model.disable_adapter() if request["model"] == BASE_NAME else nullcontext()
        began = time.perf_counter()
        with context, self.torch.inference_mode():
            generated = self.model.generate(**inputs, max_new_tokens=32, do_sample=False, use_cache=True)
        n = inputs["input_ids"].shape[1]
        tokens = generated[0, n:]
        answer = self.processor.tokenizer.decode(tokens, skip_special_tokens=True).strip()
        finish_reason = generation_finish_reason(tokens,
            self.model.generation_config.eos_token_id,self.processor.tokenizer.eos_token_id)
        self.calls += 1
        usage = dict(prompt_tokens=n, completion_tokens=len(tokens), total_tokens=n+len(tokens))
        result = dict(id=f"phase-{self.calls}", model=request["model"], usage=usage,
            choices=[dict(index=0, finish_reason=finish_reason,
                          message=dict(role="assistant", content=answer))])
        with (self.output / "calls.jsonl").open("a") as stream:
            stream.write(json.dumps(dict(call=self.calls, model=request["model"], response=answer,
                elapsed_seconds=time.perf_counter()-began, usage=usage, finish_reason=result["choices"][0]["finish_reason"]))+"\n")
        return result


def serve(training_run, output, port=0):
    engine = Engine(training_run, output)
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass
        def send_json(self, status, value):
            raw = json.dumps(value).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        def do_GET(self):
            self.send_json(200 if self.path == "/health" else 404,
                dict(state="ready", calls=engine.calls, **engine.receipt))
        def do_POST(self):
            try:
                if self.path != "/v1/chat/completions":
                    raise ValueError("Unsupported route")
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length <= 30_000_000:
                    raise ValueError("Request body exceeds bounded camera budget")
                request = json.loads(self.rfile.read(length))
                self.send_json(200, engine.generate(request))
            except Exception as error:
                self.send_json(500, dict(error_type=type(error).__name__, error=str(error)))
    server = HTTPServer(("127.0.0.1", port), Handler)
    save(Path(output) / "ready.json", dict(state="ready", port=server.server_port, **engine.receipt))
    print(json.dumps(dict(state="ready", port=server.server_port)), flush=True)
    server.serve_forever()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--training-run", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--port", type=int, default=0)
    a=p.parse_args()
    serve(a.training_run, a.output, a.port)


if __name__ == "__main__": main()
