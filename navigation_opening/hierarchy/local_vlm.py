"""Local VLM client; keeps serving dependencies out of the robot environment."""
import base64
from dataclasses import dataclass
import io
import json
import math
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse

from PIL import Image
from .observations import CAMERAS, JOINTS
from .planners import JsonPlanner


@dataclass(frozen=True)
class Config:
    model: str = "Qwen/Qwen3.5-9B"
    base_url: str = "http://127.0.0.1:8000/v1"
    history_frames: int = 3
    image_max_side: int = 640
    max_tokens: int = 128
    timeout_seconds: float = 60.
    history_offsets: tuple[int, ...] = (2, 1, 0)

    def __post_init__(self):
        offsets=tuple(self.history_offsets)
        if (len(offsets)!=3 or any(type(v) is not int or v<0 for v in offsets)
                or offsets!=tuple(sorted(set(offsets),reverse=True)) or offsets[-1]!=0):
            raise ValueError("Three descending distinct history offsets ending at zero required")
        object.__setattr__(self,'history_offsets',offsets)
        endpoint = urlparse(self.base_url)
        if endpoint.scheme not in ("http", "https") or not endpoint.hostname or not self.model.strip():
            raise ValueError("Provide a model and valid local-serving endpoint")
        if any(type(v) is not int or v < 1 for v in
               (self.history_frames, self.image_max_side, self.max_tokens)):
            raise ValueError("Positive integer image/history/token budgets required")
        if not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise ValueError("Positive finite request timeout required")


def prompt_context(context):
    """Keep the same public contract even when a caller adds diagnostic fields."""
    return dict(instruction=context["instruction"], target=context["target"],
        steps=[{k:step[k] for k in ("step_id", "skill", "target", "requires")} for step in context["steps"]],
        available_steps=list(context["available_steps"]), completed_steps=list(context["completed_steps"]),
        previous_outcomes=[{k:outcome[k] for k in ("step_id", "success")} for outcome in context["previous_outcomes"]],
        elapsed_actions=context["elapsed_actions"], feedback_source=context["feedback_source"])


def request_body(context, frames, config):
    context = prompt_context(context)
    frames = frames[-config.history_frames:]
    if not frames:
        raise ValueError("A local VLM needs at least one observed frame")
    if any(frame["action_count"] > context["elapsed_actions"] for frame in frames):
        raise ValueError("Cannot send future observations to a planner")
    content = [{"type":"text", "text":json.dumps(context, allow_nan=False)}]
    latest = frames[-1]
    for frame in frames:
        joints = {key:frame["joints"][key].tolist() for key in JOINTS}
        content.append({"type":"text", "text":json.dumps(dict(action_count=frame["action_count"],joints=joints),allow_nan=False)})
        # Temporal head views plus current wrist views: at most history+2 images.
        views = CAMERAS if frame is latest else CAMERAS[:1]
        for view in views:
            image = Image.fromarray(frame["cameras"][view])
            image.thumbnail((config.image_max_side, config.image_max_side), Image.Resampling.LANCZOS)
            buffer = io.BytesIO(); image.save(buffer, format="PNG")
            encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
            content.extend([{"type":"text", "text":f"{view}, action {frame['action_count']}"},
                {"type":"image_url", "image_url":{"url":"data:image/png;base64,"+encoded}}])
    targets = {step["step_id"]:step["target"] for step in context["steps"]}
    allowed_targets = sorted({targets.get(key,context["target"]) for key in context["available_steps"]})
    schema = dict(type="object", properties={
        "step_id":{"type":"string","enum":context["available_steps"]},
        "target":{"type":"string","enum":allowed_targets}},
        required=["step_id","target"], additionalProperties=False)
    return dict(model=config.model, temperature=0., max_tokens=config.max_tokens,
        chat_template_kwargs={"enable_thinking":False},
        messages=[{"role":"system","content":
            "Select one executable skill for the robot's instruction from the available step IDs. "
            "Use the camera history and joint observations together with controller feedback. "
            "Controller feedback can use framework state, as declared in feedback_source. "
            "Return JSON with exactly step_id and target. Choose stop if unable to proceed. "
            "Choose finish only after all required skills have completed. "
            "Do not produce motor actions, coordinates, or additional keys."},
            {"role":"user","content":content}],
        response_format={"type":"json_schema","json_schema":{"name":"robot_skill_choice","strict":True,"schema":schema}})


class LocalVLM:
    """Callable backend for an independently launched local chat-completions server."""
    def __init__(self, config=Config()):
        self.config = config
        self.calls = 0
        self.last_response = None

    def __call__(self, context, frames):
        return self.request(request_body(context, frames, self.config))

    def request(self, payload):
        request = Request(self.config.base_url.rstrip("/")+"/chat/completions",
            data=json.dumps(payload,allow_nan=False).encode(), headers={"Content-Type":"application/json"})
        self.calls += 1
        try:
            with urlopen(request,timeout=self.config.timeout_seconds) as response:
                value = json.load(response)
        except (HTTPError, URLError, TimeoutError) as error:
            raise RuntimeError("Local VLM request failed; no robot action was issued by this decision") from error
        choices = value.get("choices", [])
        if not choices or choices[0].get("finish_reason") != "stop":
            raise ValueError("Local VLM response is missing or truncated")
        text = choices[0].get("message", {}).get("content")
        if not isinstance(text,str) or not text.strip():
            raise ValueError("Local VLM returned no JSON decision")
        self.last_response = dict(model=value.get("model"),usage=value.get("usage"),finish_reason="stop")
        return text


def planner(config=Config()):
    return JsonPlanner(LocalVLM(config))
