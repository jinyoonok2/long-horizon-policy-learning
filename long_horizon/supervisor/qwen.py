"""Client for a locally served Qwen supervisor."""
import json
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen
from ..core.contracts import Decision, InvalidDecision
from .prompt import messages


class QwenSupervisor:
    profile = "qwen_long_horizon"
    model_called = True
    privileged = False

    def __init__(self, task, model, base_url, *, timeout=180., image_max_side=448):
        if urlparse(base_url).hostname not in ("127.0.0.1", "localhost"):
            raise ValueError("A local model endpoint is required")
        self.task, self.model, self.base_url = task, model, base_url.rstrip("/")
        self.timeout, self.image_max_side = timeout, image_max_side

    def choose(self, packet):
        body = dict(model=self.model, temperature=0., max_tokens=64,
                    chat_template_kwargs={"enable_thinking": False},
                    messages=messages(packet, self.task, wire=True, image_max_side=self.image_max_side),
                    response_format=dict(type="json_schema", json_schema=dict(
                        name=packet["schema"], strict=True, schema=self.task.schema())))
        request = Request(self.base_url + "/chat/completions", data=json.dumps(body, allow_nan=False).encode(),
                          headers={"Content-Type": "application/json"})
        try:
            with urlopen(request, timeout=self.timeout) as response:
                result = json.load(response)
        except (HTTPError, URLError, TimeoutError) as error:
            # Infrastructure failure is a technical error, never a model answer.
            raise RuntimeError("Local model request failed") from error
        choice = (result.get("choices") or [{}])[0]
        if choice.get("finish_reason") != "stop":
            raise InvalidDecision("Response missing or truncated")
        return Decision.parse(choice.get("message", {}).get("content"), self.task)
