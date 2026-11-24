"""Local Qwen interface for the v2 decision schema."""
from dataclasses import dataclass
import json
import math
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen
from .contracts import Decision
from .prompt import SCHEMA, messages


@dataclass(frozen=True)
class Config:
    model: str = "qwen-supervisor-v2-base"
    base_url: str = "http://127.0.0.1:8012/v1"
    max_tokens: int = 64
    image_max_side: int = 640
    timeout_seconds: float = 180.

    def __post_init__(self):
        if not self.model.strip() or urlparse(self.base_url).scheme not in ("http","https") or not urlparse(self.base_url).hostname:
            raise ValueError("Model and valid local endpoint required")
        if any(type(v) is not int or v<1 for v in (self.max_tokens,self.image_max_side)):
            raise ValueError("Positive image/token budgets required")
        if self.image_max_side>640:
            raise ValueError("Image side exceeds the v2 serving budget")
        if not math.isfinite(self.timeout_seconds) or self.timeout_seconds<=0:
            raise ValueError("Positive request timeout required")


class QwenSupervisor:
    profile = "qwen_supervisor_v2_periodic"
    model_called = True

    def __init__(self, config=Config()):
        self.config = config
        self.calls = 0
        self.last_response = None

    def request_body(self, packet):
        # The command schema stays constant across phases; it cannot encode the
        # correct next action through a changing availability mask.
        return dict(model=self.config.model, temperature=0., max_tokens=self.config.max_tokens,
            chat_template_kwargs={"enable_thinking":False},
            messages=messages(packet,wire=True,image_max_side=self.config.image_max_side),
            response_format=dict(type="json_schema",json_schema=dict(name="supervisor_v2_decision",strict=True,schema=SCHEMA)))

    def choose(self, packet):
        payload=self.request_body(packet)
        request=Request(self.config.base_url.rstrip("/")+"/chat/completions",
            data=json.dumps(payload,allow_nan=False).encode(),headers={"Content-Type":"application/json"})
        self.calls+=1
        try:
            with urlopen(request,timeout=self.config.timeout_seconds) as response:
                result=json.load(response)
        except (HTTPError,URLError,TimeoutError) as error:
            raise RuntimeError("V2 local model request failed") from error
        choices=result.get("choices",[])
        if not choices or choices[0].get("finish_reason")!="stop":
            raise ValueError("V2 response is missing or truncated")
        text=choices[0].get("message",{}).get("content")
        if not isinstance(text,str):raise ValueError("V2 response has no command")
        decision=Decision.parse(text)
        self.last_response=dict(model=result.get("model"),usage=result.get("usage"),text=text)
        return decision


class ScriptedSupervisor:
    """Interface/demo fixture; never report its results as learned performance."""
    profile="scripted_v2_fixture"
    model_called=False

    def __init__(self, commands):
        self.commands=iter(commands)
        self.packets=[]

    def choose(self, packet):
        self.packets.append(packet)
        return Decision.parse(json.dumps({"command":next(self.commands)}))
