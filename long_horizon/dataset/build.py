"""Turn recorded live episodes into training rows, without altering recordings."""
import json
from pathlib import Path
from ..core.contracts import Decision
from ..core.packet import validate
from .labels import Rules, label_episode


def lines(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def episode_rows(folder, task, partition, *, origin, rules=Rules()):
    folder = Path(folder)
    receipt = json.loads((folder / "receipt.json").read_text())
    status = json.loads((folder / "status.json").read_text())
    if status["state"] != "complete":
        raise ValueError("Only technically complete episodes may be labelled: " + str(folder))
    queries = lines(folder / "inputs/queries.jsonl")
    truth = lines(folder / "privileged/truth.jsonl")
    rows, dropped = [], {}
    after_open = "traverse" if task.name == "nav_open_pick" else "finish"
    for q, (command, reason) in zip(queries, label_episode(queries, truth, rules, after_open)):
        if command is None:
            dropped[reason] = dropped.get(reason, 0) + 1
            continue
        validate(q["packet"], task)
        if q["meta"]["action_count"] % task.cadence:
            raise ValueError("Query off the decision cadence")
        Decision.parse(json.dumps(dict(command=command)), task)
        rows.append(dict(task=task.name, partition=partition, house=receipt["house"], episode=folder.name,
                         origin=origin, query=q["meta"]["decision"], target=dict(command=command),
                         label_reason=reason, inputs=q["packet"]))
    return rows, dropped
