"""Serve base Qwen or an explicitly trained v2 adapter in an isolated env."""
import argparse
import base64
import faulthandler
from http.server import BaseHTTPRequestHandler,HTTPServer
import io
import json
import os
from pathlib import Path
import time
from PIL import Image
from ..missions import digest,save
from .contracts import Decision
from .prompt import SYSTEM


def validate_adapter(path, revision):
    path=Path(path)
    manifest=json.loads((path/"task_manifest.json").read_text())
    if (manifest.get("schema")!="supervisor_v2_decision" or not manifest.get("training_completed")
            or manifest.get("base_revision")!=revision):
        raise ValueError("A completed v2 decision adapter for the pinned base is required")
    files=list(path.glob("*.safetensors"))
    expected=manifest.get("weights_sha256",{})
    if not files or set(expected)!={p.name for p in files}:
        raise ValueError("V2 manifest must identify every adapter weight file")
    if any(digest(p)!=expected[p.name] for p in files):
        raise ValueError("V2 adapter weights differ from the completed training manifest")
    return manifest


def decode_messages(values):
    if not isinstance(values,list) or len(values)!=2 or values[0]!={"role":"system","content":SYSTEM} or values[1].get("role")!="user":
        raise ValueError("Expected the v2 decision prompt; v1 phase prompts are incompatible")
    output=[dict(values[0]),dict(role="user",content=[])]
    count=0
    for item in values[1]["content"]:
        if item.get("type")=="text":output[1]["content"].append(dict(type="text",text=item["text"]))
        elif item.get("type")=="image_url":
            url=item["image_url"]["url"];prefix="data:image/png;base64,"
            if not url.startswith(prefix):raise ValueError("Only inline PNG observations accepted")
            with Image.open(io.BytesIO(base64.b64decode(url[len(prefix):],validate=True))) as source:
                if max(source.size)>640:raise ValueError("Image exceeds the v2 budget")
                image=source.convert("RGB")
            output[1]["content"].append(dict(type="image",image=image));count+=1
        else:raise ValueError("Unexpected multimodal input")
    if not 1<=count<=5:raise ValueError("Expected one to five camera observations")
    return output


def finish_reason(tokens,generation_eos,tokenizer_eos):
    stops=set()
    for value in (generation_eos,tokenizer_eos):
        if value is not None:stops.update(value if isinstance(value,(tuple,list,set)) else [value])
    return "stop" if len(tokens) and int(tokens[-1]) in stops else "length"


class Engine:
    def __init__(self,preparation,output,adapter=None):
        os.environ["HF_DEACTIVATE_ASYNC_LOAD"]="1"
        faulthandler.dump_traceback_later(180,repeat=True)
        import torch
        from transformers import AutoProcessor,Qwen3_5ForConditionalGeneration
        if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
            raise RuntimeError("One allocated CUDA GPU is required")
        torch.cuda.init();torch.zeros(1,device="cuda");torch.cuda.synchronize()
        self.torch=torch
        ready=json.loads(Path(preparation).read_text())
        if ready["state"]!="ready":raise ValueError("Pinned base VLM not staged")
        if adapter is not None:validate_adapter(adapter,ready["revision"])
        self.output=Path(output);self.output.mkdir(parents=True,exist_ok=False)
        self.processor=AutoProcessor.from_pretrained(ready["path"],local_files_only=True)
        self.model=Qwen3_5ForConditionalGeneration.from_pretrained(ready["path"],local_files_only=True,
            dtype=torch.bfloat16,device_map={"":0},attn_implementation="sdpa",disable_mmap=True)
        if adapter is not None:
            from peft import PeftModel
            self.model=PeftModel.from_pretrained(self.model,adapter,is_trainable=False,local_files_only=True)
        self.model.eval();faulthandler.cancel_dump_traceback_later()
        self.alias="qwen-supervisor-v2-base" if adapter is None else "qwen-supervisor-v2-adapter"
        self.calls=0
        self.receipt=dict(schema="supervisor_v2_decision",model_alias=self.alias,repo=ready["repo"],revision=ready["revision"],
            adapter=str(Path(adapter).resolve()) if adapter else None,
            adapter_sha256={p.name:digest(p) for p in Path(adapter).glob("*.safetensors")} if adapter else {},
            supervisor_training="v2_adapter" if adapter else "base_model_zero_shot_not_v2_trained",
            old_phase_adapter_used=False,decoding="greedy non-thinking; constant command schema; JSON validated",
            weight_loading="synchronous without mmap; main-thread CUDA initialization")
        save(self.output/"receipt.json",self.receipt)

    def generate(self,request):
        if request.get("model")!=self.alias:raise ValueError("Requested model alias does not match loaded v2 weights")
        conversation=decode_messages(request["messages"])
        inputs=self.processor.apply_chat_template(conversation,tokenize=True,add_generation_prompt=True,
            enable_thinking=False,return_dict=True,return_tensors="pt").to(self.model.device)
        maximum=min(64,int(request.get("max_tokens",64)))
        if maximum<1 or inputs["input_ids"].shape[1]+maximum>4096:raise ValueError("V2 token budget exceeded")
        began=time.perf_counter()
        with self.torch.inference_mode():
            generated=self.model.generate(**inputs,max_new_tokens=maximum,do_sample=False,use_cache=True)
        n=inputs["input_ids"].shape[1];tokens=generated[0,n:]
        text=self.processor.tokenizer.decode(tokens,skip_special_tokens=True).strip()
        reason=finish_reason(tokens,self.model.generation_config.eos_token_id,self.processor.tokenizer.eos_token_id)
        self.calls+=1
        usage=dict(prompt_tokens=n,completion_tokens=len(tokens),total_tokens=n+len(tokens))
        with (self.output/"calls.jsonl").open("a") as stream:
            stream.write(json.dumps(dict(call=self.calls,response=text,finish_reason=reason,
                elapsed_seconds=time.perf_counter()-began,usage=usage))+"\n")
        # Return raw output. Invalid commands remain visible to the client/router.
        return dict(id=f"v2-{self.calls}",model=self.alias,usage=usage,
            choices=[dict(index=0,finish_reason=reason,message=dict(role="assistant",content=text))])


def serve(preparation,output,adapter=None,port=8012):
    engine=Engine(preparation,output,adapter)
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def send_json(self,status,value):
            body=json.dumps(value).encode();self.send_response(status)
            self.send_header("Content-Type","application/json");self.send_header("Content-Length",str(len(body)))
            self.end_headers();self.wfile.write(body)
        def do_GET(self):self.send_json(200 if self.path=="/health" else 404,engine.receipt)
        def do_POST(self):
            try:
                if self.path!="/v1/chat/completions":raise ValueError("Unknown v2 endpoint")
                count=int(self.headers.get("Content-Length",0))
                if not 0<count<=30_000_000:raise ValueError("Request body exceeds image budget")
                self.send_json(200,engine.generate(json.loads(self.rfile.read(count))))
            except Exception as error:self.send_json(500,dict(error_type=type(error).__name__,error=str(error)))
    server=HTTPServer(("127.0.0.1",port),Handler)
    save(Path(output)/"ready.json",dict(state="ready",port=server.server_port,**engine.receipt))
    print(json.dumps(dict(state="ready",port=server.server_port,model=engine.alias)),flush=True)
    server.serve_forever()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-preparation",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--adapter",type=Path);p.add_argument("--port",type=int,default=8012)
    a=p.parse_args();serve(a.model_preparation,a.output,a.adapter,a.port)


if __name__=="__main__":main()
