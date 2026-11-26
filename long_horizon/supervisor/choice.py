"""Constrained decision: score every task command after the shared answer prefix.

Base and adapted models are compared under the same rule, so a base model that writes
prose or a fenced block is still judged on which command it prefers.
"""
from ..core.contracts import Decision


def command_tokens(tokenizer, task):
    """Shared answer prefix and the one token that distinguishes each command."""
    encoded = {c: tokenizer(Decision(c).answer(), add_special_tokens=False)["input_ids"] for c in task.commands}
    first = next(iter(encoded.values()))
    n = 0
    while all(len(v) > n and v[n] == first[n] for v in encoded.values()):
        n += 1
    heads = {c: v[n] for c, v in encoded.items()}
    if len(set(heads.values())) != len(heads):
        raise ValueError("Commands are not distinguished by one token")
    return first[:n], heads


def choose(model, inputs, tokenizer, task):
    """Return (command, probabilities over commands) from one forward pass."""
    import torch
    prefix, heads = command_tokens(tokenizer, task)
    extra = torch.tensor([prefix], dtype=inputs["input_ids"].dtype, device=inputs["input_ids"].device)
    batch = dict(inputs)
    batch["input_ids"] = torch.cat((inputs["input_ids"], extra), dim=1)
    batch["attention_mask"] = torch.cat((inputs["attention_mask"], torch.ones_like(extra)), dim=1)
    for key in ("token_type_ids", "mm_token_type_ids"):
        if key in batch:
            batch[key] = torch.cat((batch[key], torch.zeros_like(extra)), dim=1)
    with torch.inference_mode():
        logits = model(**batch, use_cache=False).logits[0, -1].float()
    ids = torch.tensor(list(heads.values()), device=logits.device)
    probabilities = torch.softmax(logits[ids], dim=0).tolist()
    scores = dict(zip(heads, probabilities))
    return max(scores, key=scores.get), scores
