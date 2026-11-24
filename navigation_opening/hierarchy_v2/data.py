"""V2 decision supervision; old active-phase labels are not decision labels."""
import json
from pathlib import Path
import torch
from .contracts import Command,Decision
from .prompt import messages

SCHEMA="supervisor_v2_decision"
LABEL_SOURCES={"human_review","validated_opener_trial","simulator_training_label"}
PUBLIC_FIELDS={"schema","instruction","target_description","current_skill","action_count","skill_action_count","recent_commands","observation_history"}


def validate_sample(sample):
    if sample.get("schema")!=SCHEMA:raise ValueError("V2 decision sample required; v1 phase labels cannot be reused as commands")
    if sample.get("label_status")!="validated" or sample.get("label_source") not in LABEL_SOURCES:
        raise ValueError("A validated decision label and its provenance are required")
    packet=sample["inputs"]
    if set(packet)-PUBLIC_FIELDS:raise ValueError("Nonpublic/answer fields in v2 model inputs")
    value=sample["target"]
    decision=Decision.parse(json.dumps(value))
    if sample.get("partition") not in ("train","development"):raise ValueError("Explicit partition required")
    if "house" not in sample:raise ValueError("Source house required for leakage checks")
    # Verify prompt shape/history even before tokenization.
    current=packet["current_skill"]
    if current not in ("idle","navigate","open"):raise ValueError("Unknown issued skill")
    if any(type(packet[k]) is not int or packet[k]<0 for k in ("action_count","skill_action_count")):
        raise ValueError("Nonnegative issued-action counters required")
    if packet["skill_action_count"]>packet["action_count"]:
        raise ValueError("Skill action count exceeds episode action count")
    if decision.command==Command.CONTINUE and current=="idle":
        raise ValueError("There is no active skill to continue")
    if decision.command==Command.OPEN and (current=="idle" or packet["skill_action_count"]==0):
        raise ValueError("Opening requires prior navigation execution")
    if decision.command==Command.NAVIGATE and current=="open":
        raise ValueError("Recovery navigation is not in the initial v2 skill set")
    if decision.command==Command.FINISH and (current!="open" or packet["skill_action_count"]==0):
        raise ValueError("Completion claims require prior opening execution")
    if not packet["instruction"].strip() or not packet["target_description"].strip():raise ValueError("Goal required")
    return decision


def load_indices(train_path,development_path):
    rows=[]
    for expected,path in [("train",train_path),("development",development_path)]:
        values=[json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
        if not values:raise ValueError("Both v2 partitions need examples")
        for sample in values:
            if sample.get("fixture_only"):
                raise ValueError("Synthetic interface fixtures are not v2 training demonstrations")
            validate_sample(sample)
            if sample["partition"]!=expected:raise ValueError("Partition identity mismatch")
        rows.append(values)
    if {r["house"] for r in rows[0]}&{r["house"] for r in rows[1]}:
        raise ValueError("Train/development house overlap")
    return rows


def supervised_inputs(processor,sample,root,*,max_tokens=4096):
    decision=validate_sample(sample)
    inputs=processor.apply_chat_template(messages(sample["inputs"],root=root),tokenize=True,
        add_generation_prompt=True,enable_thinking=False,return_dict=True,return_tensors="pt")
    prefix=inputs["input_ids"].shape[1]
    target=processor.tokenizer(decision.answer()+processor.tokenizer.eos_token,
        add_special_tokens=False,return_tensors="pt")["input_ids"]
    if prefix+target.shape[1]>max_tokens:raise ValueError("V2 sample exceeds token budget; images not truncated")
    shape=inputs["input_ids"].shape
    for key,value in list(inputs.items()):
        if torch.is_tensor(value) and value.shape==shape:
            if key=="input_ids":extra=target
            elif key=="attention_mask":extra=torch.ones_like(target)
            elif key in ("token_type_ids","mm_token_type_ids"):extra=torch.zeros_like(target)
            else:raise ValueError("Unexpected processor token field: "+key)
            inputs[key]=torch.cat((value,extra),dim=1)
    labels=torch.full_like(inputs["input_ids"],-100);labels[:,prefix:]=target
    inputs["labels"]=labels
    return inputs
