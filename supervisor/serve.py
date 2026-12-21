"""The trained supervisor as a local server (its environment, transformers 5, differs from the simulator's).

One question = one HTTP POST /ask on 127.0.0.1 with what `supervisor.prompt.messages` takes: instruction, skill, steps in
it, earlier skills, report, moments [{age, joints, image}], wrists {camera: image}; images are base64 JPEG as in training
(`supervisor.client`). The answer is the line the model picks among the valid ones, exactly as in the evaluation of
`supervisor.train` (same encoding, same constrained greedy choice). Questions from several episodes are answered in turn.

    python -m supervisor.serve --adapter .../adapter_epoch_02 --port 8101 [--log answers.jsonl]
    python -m supervisor.serve --adapter ... --check answers_epoch_02.jsonl --n 60   # must repeat the evaluation's answers
"""
import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import threading
import time

from supervisor import prompt


def messages_from(request: dict) -> list[dict]:
    """The chat messages of one wire request."""
    from PIL import Image

    def image(text):
        return Image.open(io.BytesIO(base64.b64decode(text, validate=True))).convert("RGB")

    moments = [dict(age=m["age"], joints=m["joints"], image=image(m["image"])) for m in request["moments"]]
    return prompt.messages(request["instruction"], request["skill"], request["steps"], request["previous"],
                           request["report"], moments, {name: image(request["wrists"][name]) for name in prompt.WRISTS})


class Model:
    def __init__(self, adapter: str, device: str):
        from peft import PeftModel
        from supervisor import train
        self.train = train
        self.processor, base = train.load_base(device)
        self.model = PeftModel.from_pretrained(base, adapter, is_trainable=False).eval()
        self.allowed, self.lock = train.answer_tokens(self.processor), threading.Lock()

    def line(self, messages: list[dict], skill: str) -> str:
        batch = dict(self.train.encode_messages(self.processor, messages))
        with self.lock:
            return self.train.choose_line(self.model, self.processor, batch, self.allowed[skill])


def serve(model: Model, port: int, log: Path | None, info: dict):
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
                line = model.line(messages_from(request), request["skill"])
                answer = dict(line=line, seconds=round(time.time() - began, 3))
            except Exception as error:
                self.reply(500, dict(error=f"{type(error).__name__}: {error}"))
                return
            if log:
                with log.open("a") as out:
                    out.write(json.dumps(dict(answer, skill=request["skill"], steps=request["steps"])) + "\n")
            self.reply(200, answer)

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(json.dumps(dict(info, port=port, ready=True)), flush=True)
    server.serve_forever()


def check(model: Model, answers: Path, n: int, seed: int = 0) -> int:
    """Ask evaluation questions again through the wire format; every line must equal the stored one."""
    import random
    from supervisor.client import wire
    from supervisor.rows import load_rows, messages_of
    stored = [json.loads(line) for line in answers.open()]
    rows = {(r["source"], r["dataset"], r["file"], r["step"], r["skill"]): r for s in ("v1", "molmobot") for r in load_rows(s)}
    wrong, times = [], []
    for item in random.Random(seed).sample(stored, min(n, len(stored))):
        row = rows[item["source"], item["dataset"], item["file"], item["step"], item["skill"]]
        content = messages_of(row)[1]["content"]
        images = [c["image"] for c in content if c["type"] == "image"]
        request = wire(row["instruction"], row["skill"], row["skill_steps"], row["previous_skills"], row["report"],
                       [dict(age=row["step"] - s, joints=joints, image=image)
                        for s, joints, image in zip(row["history"], joints_of(row), images)],
                       dict(zip(prompt.WRISTS, images[-2:])), jpeg=False)
        began = time.time()
        said = model.line(messages_from(json.loads(json.dumps(request))), row["skill"])
        times.append(time.time() - began)
        if said != item["said"]:
            wrong.append(dict(item, now=said))
    print(json.dumps(dict(asked=len(times), different=len(wrong), seconds=round(sum(times) / len(times), 2),
                          examples=wrong[:5])), flush=True)
    return 1 if wrong else 0


def joints_of(row: dict) -> list[dict]:
    import h5py
    from supervisor.rows import file_of
    with h5py.File(file_of(row), "r") as f:
        at = {int(s): i for i, s in enumerate(f["steps"][:])}
        return [{k: f[f"joints/{k}"][at[s]].tolist() for k in prompt.GRIPPERS} for s in row["history"]]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--port", type=int, default=8101)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--log", type=Path)
    parser.add_argument("--check", type=Path, help="answers_epoch_XX.jsonl of the training run")
    parser.add_argument("--n", type=int, default=60)
    args = parser.parse_args()
    model = Model(args.adapter, args.device)
    if args.check:
        return check(model, args.check, args.n)
    serve(model, args.port, args.log, dict(model="Qwen3.5-9B + LoRA", adapter=str(args.adapter)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
