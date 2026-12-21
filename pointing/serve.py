"""The trained pointer as a local server, so several episodes share one Molmo2 on the GPU.

POST /point {"image": base64 PNG of `pointing.export.IMAGE_SIZE`, "query": "the door handle"} -> {"text": Molmo2's answer}.
Same model call as the evaluation of `pointing.train` (`molmo2.generate`); the robot side parses the points
(`onboard.pointers.LearnedPointer`).

    python -m pointing.serve --adapter .../adapter_epoch_02 --port 8102
    python -m pointing.serve --adapter ... --check 100      # hit rate on held-out-house examples (evaluation: 81.1 %)
"""
import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import threading
import time


class Model:
    name = "molmo2_4b_lora"

    def __init__(self, adapter: str, device: str = "cuda"):
        from peft import PeftModel
        from pointing import molmo2
        self.molmo2, self.lock = molmo2, threading.Lock()
        self.processor, base = molmo2.load(device, "bfloat16")
        self.model = PeftModel.from_pretrained(base, adapter).eval()

    def text(self, image, query: str) -> str:
        with self.lock:
            return self.molmo2.generate(self.processor, self.model, image, query)


def serve(model: Model, port: int, info: dict):
    from PIL import Image

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def reply(self, code: int, value: dict):
            body = json.dumps(value).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self.reply(200, info)

        def do_POST(self):
            began = time.time()
            try:
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                image = Image.open(io.BytesIO(base64.b64decode(request["image"], validate=True))).convert("RGB")
                self.reply(200, dict(text=model.text(image, request["query"]), seconds=round(time.time() - began, 3)))
            except Exception as error:
                self.reply(500, dict(error=f"{type(error).__name__}: {error}"))

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(json.dumps(dict(info, port=port, ready=True)), flush=True)
    server.serve_forever()


def check(model: Model, n: int, seed: int = 0):
    """Held-out-house examples through the pointer; prints hit rate and visibility accuracy."""
    import os
    import random
    from PIL import Image
    from pointing import molmo2
    store = Path(os.environ["PART_BASELINE_ROOT"]) / "prepared" / "pointing"
    rows = [dict(json.loads(line), folder=path.parent) for path in sorted(store.glob("*/examples*.jsonl")) for line in path.open()]
    rows = [r for r in rows if r["split"] == "calibration"]
    scores = []
    for row in random.Random(seed).sample(rows, min(n, len(rows))):
        image = Image.open(row["folder"] / row["image"]).convert("RGB")
        scores.append(molmo2.score(molmo2.parse(model.text(image, row["query"]), *image.size), row, *image.size))
    visible = [s for s in scores if s["visible"]]
    print(json.dumps(dict(examples=len(scores), visible=len(visible),
                          hit_rate=round(sum(bool(s["hit"]) for s in visible) / max(1, len(visible)), 3),
                          visibility_accuracy=round(sum(s["visible"] == s["said_visible"] for s in scores) / len(scores), 3))),
          flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--port", type=int, default=8102)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--check", type=int, help="score this many held-out examples and exit")
    args = parser.parse_args()
    model = Model(args.adapter, args.device)
    if args.check:
        check(model, args.check)
    else:
        serve(model, args.port, dict(model=Model.name, adapter=args.adapter))


if __name__ == "__main__":
    main()
