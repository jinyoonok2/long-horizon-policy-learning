"""Create the dataset folder: linked sources, empty outputs, frozen house split."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

CALIBRATION_HOUSES = 20


def rank(house, seed):
    return hashlib.sha256(f"{seed}:{house}".encode()).hexdigest()


def house_split(attempts_csv, lrl_manifest, seed):
    rows = list(csv.DictReader(Path(attempts_csv).open()))
    houses = {p: sorted({int(r["house"]) for r in rows if r["partition"] == p}) for p in ("train", "development")}
    if set(houses["train"]) & set(houses["development"]):
        raise ValueError("PAP house overlap")
    # Calibration houses tune thresholds and checkpoints; development stays untouched.
    calibration = sorted(sorted(houses["train"], key=lambda h: rank(h, seed))[:CALIBRATION_HOUSES])
    cases = {p: sorted(r["case_id"] for r in rows if int(r["house"]) in set(h)) for p, h in
             (("train", set(houses["train"]) - set(calibration)), ("calibration", calibration),
              ("development", houses["development"]))}
    lrl = json.loads(Path(lrl_manifest).read_text())["cases"]
    lrl_houses = {p: sorted({c["house"] for c in lrl if c["partition"] == p and c["eligible"]})
                  for p in ("train", "development")}
    if set(lrl_houses["train"]) & set(lrl_houses["development"]):
        raise ValueError("LRL house overlap")
    return dict(seed=seed, unit="house, qualified by source",
                pap=dict(train=sorted(set(houses["train"]) - set(calibration)), calibration=calibration,
                         development=houses["development"], cases=cases),
                lrl=lrl_houses, development_previously_seen_by_project=True)


def create(store, name, seed=20261124):
    store = Path(store).resolve()
    datasets = store / "datasets"
    root = datasets / "long_horizon" / name
    root.mkdir(parents=True, exist_ok=False)
    nav = datasets / "navigation_opening"
    recordings = store / "artifacts/recordings/navigation_opening"
    sources = dict(lrl601=nav / "imported/lrl601_20261122_01", pap_success270=nav / "curated/success270_20261122_01",
                   pap_provenance=nav / "provenance/generation400_20261122_01",
                   pap_starts_000_199=recordings / "train200_20261120_01/episodes",
                   pap_starts_200_399=recordings / "train200_extension_20261121_01/episodes")
    (root / "sources").mkdir()
    for label, path in sources.items():
        if not path.exists():
            raise FileNotFoundError(path)
        (root / "sources" / label).symlink_to(os.path.relpath(path, root / "sources"), target_is_directory=True)
    (root / "demos").mkdir()
    for kind in ("live", "induced", "corrections"):
        (root / "episodes" / kind).mkdir(parents=True)
    for area in ("prepared", "models", "recordings"):
        (store / "artifacts" / area / "long_horizon").mkdir(exist_ok=True)
    split = house_split(nav / "provenance/generation400_20261122_01/attempts.csv",
                        nav / "imported/lrl601_20261122_01/source_manifest.json", seed)
    (root / "split.json").write_text(json.dumps(split, indent=2) + "\n")
    (root / "dataset.json").write_text(json.dumps(dict(
        name=name, state="layout_only", tasks=["nav_open_door"],
        sources={k: str(v) for k, v in sources.items()}, sources_read_only=True,
        episodes=dict(live="A* + MolmoBot with privileged teacher", induced="early or offset handoffs, train houses only",
                      corrections="learned-supervisor mistakes, train houses only"),
        prepared=str(store / "artifacts/prepared/long_horizon" / name),
        pap_decisions=str(store / "artifacts/prepared/navigation_opening/v2_decisions_success270_20261122_02"),
        split_sha256=hashlib.sha256((root / "split.json").read_bytes()).hexdigest()), indent=2) + "\n")
    return root, split


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", type=Path, default=Path(os.environ["PART_POLICY_STORE"]))
    p.add_argument("--name", default="long_horizon_01")
    a = p.parse_args()
    root, split = create(a.store, a.name)
    print(root, {k: len(v) for k, v in split["pap"].items() if k != "cases"}, {k: len(v) for k, v in split["pap"]["cases"].items()},
          {k: len(v) for k, v in split["lrl"].items()})
