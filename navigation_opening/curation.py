"""Build a separate success-only corpus while preserving every generation outcome."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil

import h5py

from .missions import digest,save


SCHEMA = "navigation_opening_success_corpus_v1"


def recording_identity(path):
    path=Path(path);stat=path.stat()
    with h5py.File(path,"r") as file:
        if not file.attrs.get("complete"):
            raise ValueError("Curated recordings must be finalized")
        outcome=json.loads(file.attrs["outcome_json"])
        metadata=json.loads(file.attrs["metadata_json"])
        observations=len(file["observations"]);actions=len(file["transitions"])
        if (not outcome.get("success") or not observations or observations!=actions+1
                or not bool(file[f"observations/{actions:06d}/scoring/native_opening_success"][()])):
            raise ValueError("Curated recording must have verified final native opening success")
        return dict(bytes=stat.st_size,mtime_ns=stat.st_mtime_ns,device=stat.st_dev,inode=stat.st_ino,
            observations=observations,actions=actions,house=metadata["source"]["house"],
            source_split=metadata["source"]["source_split"],
            metadata_sha256=hashlib.sha256(str(file.attrs["metadata_json"]).encode()).hexdigest(),
            outcome_sha256=hashlib.sha256(str(file.attrs["outcome_json"]).encode()).hexdigest())


def validate_clean(root):
    root=Path(root).resolve();manifest=json.loads((root/"manifest.json").read_text())
    receipt=json.loads((root/"receipt.json").read_text())
    if (manifest.get("schema")!=SCHEMA or manifest.get("state")!="ready" or not manifest.get("successful_only")
            or digest(root/"manifest.json")!=receipt["manifest_sha256"]
            or digest(root/"split.json")!=receipt["split_sha256"]):
        raise ValueError("Changed or incomplete clean corpus manifest")
    cases=manifest["cases"]
    if len(cases)!=manifest["recordings"] or len({c["house"] for c in cases})!=len(cases):
        raise ValueError("Clean corpus count or house identity mismatch")
    expected={c["case_id"] for c in cases}
    if {p.name for p in (root/"episodes").iterdir()}!=expected:
        raise ValueError("Unexpected episode present in success-only corpus")
    for case in cases:
        folder=root/"episodes"/case["case_id"]
        if (json.loads((folder/"status.json").read_text())["state"]!="complete"
                or json.loads((folder/"result.json").read_text()).get("full_chain_success") is not True
                or digest(folder/"result.json")!=case["result_sha256"]):
            raise ValueError("Failed or changed episode in success-only corpus")
        actual=recording_identity(folder/"mission/trajectory.h5")
        # NFS mount device numbers (and some inode presentations) are local
        # to each client. Compare stable file/metadata fields across hosts,
        # and prove hard-link identity within the current client's namespace.
        stable=lambda value:{k:v for k,v in value.items() if k not in ("device","inode")}
        original=Path(case["original_recording"])
        if (stable(actual)!=stable(case["recording_identity"]) or actual["house"]!=case["house"]
                or actual["source_split"]!="train" or (original.exists()
                and not os.path.samefile(original,folder/"mission/trajectory.h5"))):
            raise ValueError("Curated trajectory identity changed")
    return manifest


def build(runs,house_split,output,provenance,*,expected_successes=270,expected_attempts=400):
    output,provenance=Path(output).resolve(),Path(provenance).resolve()
    if output.exists() or provenance.exists():raise FileExistsError("Preserve previous corpus versions")
    house_split=Path(house_split).resolve()
    if digest(house_split)!=json.loads((house_split.parent/"receipt.json").read_text())["split_sha256"]:
        raise ValueError("House split changed")
    split=json.loads(house_split.read_text());partitions={c["house"]:c["partition"] for c in split["cases"]}
    attempts=[];sources=[]
    for run in map(lambda p:Path(p).resolve(),runs):
        plan=json.loads((run/"plan.json").read_text());summary=json.loads((run/"summary.json").read_text())
        planned={c["case_id"]:c for c in plan["cases"]}
        if plan["source_split"]!="train" or set(planned)!={c["case_id"] for c in summary["cases"]}:
            raise ValueError("Original generation plan/summary mismatch")
        for case in summary["cases"]:
            identity=planned[case["case_id"]]["source"]
            if identity["house"]!=case["house"] or identity["source_split"]!="train" or case["house"] not in partitions:
                raise ValueError("Unexpected original case or house")
            if case["state"]=="complete":
                category="success" if case["full_chain_success"] else "task_unsuccessful"
            elif case["state"]=="no_valid_navigation_start":category="geometry_exclusion"
            elif case["state"]=="execution_error":category="technical_error"
            else:raise ValueError("Unfinished generation campaign")
            attempts.append(dict(case,original_run=str(run),partition=partitions[case["house"]],outcome_category=category))
        sources.append(dict(run=str(run),plan_sha256=digest(run/"plan.json"),summary_sha256=digest(run/"summary.json")))
    if len(attempts)!=expected_attempts or len({c["house"] for c in attempts})!=len(attempts):
        raise ValueError("Expected distinct-house generation attempt count differs")
    selected=[a for a in attempts if a["outcome_category"]=="success"]
    if len(selected)!=expected_successes:raise ValueError("Successful mission count differs")
    output.mkdir(parents=True);provenance.mkdir(parents=True)
    save(output/"status.json",dict(state="building",selected=len(selected)))
    (provenance/"attempts.jsonl").write_text("".join(json.dumps(c)+"\n" for c in attempts))
    save(provenance/"summary.json",dict(attempts=len(attempts),outcomes=dict(Counter(c["outcome_category"] for c in attempts)),
        original_runs=sources,original_recordings_preserved=True,house_split=str(house_split),
        house_split_sha256=digest(house_split),success_corpus=str(output),
        attempts_sha256=digest(provenance/"attempts.jsonl")))
    (provenance/"source_manifests").mkdir()
    for source in sources:
        run=Path(source["run"])
        for name in ("plan.json","summary.json"):
            shutil.copy2(run/name,provenance/"source_manifests"/(run.name+"_"+name))
    curated=[]
    for i,case in enumerate(selected,1):
        source=Path(case["original_run"])/"episodes"/case["case_id"]
        if (json.loads((source/"status.json").read_text())["state"]!="complete"
                or json.loads((source/"result.json").read_text()).get("full_chain_success") is not True):
            raise ValueError("Generation summary and recorded success disagree")
        original=source/"mission/trajectory.h5";identity=recording_identity(original)
        if identity["house"]!=case["house"] or identity["source_split"]!="train":
            raise ValueError("Wrong source house or split")
        destination=output/"episodes"/case["case_id"]
        (destination/"mission").mkdir(parents=True)
        # These are immutable training inputs. Hard links share file bytes;
        # no HDF5 file is reopened for writing or chmod'ed in this workflow.
        os.link(original,destination/"mission/trajectory.h5")
        if not os.path.samefile(original,destination/"mission/trajectory.h5"):
            raise RuntimeError("Hard-link identity check failed")
        for name in ("status.json","result.json"):shutil.copy2(source/name,destination/name)
        entry=dict(case_id=case["case_id"],house=case["house"],partition=case["partition"],
            instruction=case["instruction"],success=True,original_run=case["original_run"],
            original_recording=str(original),recording_directory=str(destination),
            trajectory=str((destination/"mission/trajectory.h5").relative_to(output)),
            result_sha256=digest(destination/"result.json"),recording_identity=identity)
        save(destination/"provenance.json",entry);curated.append(entry)
        save(output/"status.json",dict(state="building",recordings_finished=i,recordings_total=len(selected)))
        if i%25==0:print(json.dumps(dict(linked=i,total=len(selected))),flush=True)
    save(output/"split.json",dict(parent=str(house_split),parent_sha256=digest(house_split),
        cases=[{k:c[k] for k in ("case_id","house","partition")} for c in curated],
        assignments_changed=False,outcome_filter_applied=True,official_val_used=False))
    manifest=dict(schema=SCHEMA,state="ready",successful_only=True,recordings=len(curated),cases=curated,
        partitions=dict(Counter(c["partition"] for c in curated)),
        logical_trajectory_bytes=sum(c["recording_identity"]["bytes"] for c in curated),
        trajectory_storage="hard_links_to_original_recordings",additional_trajectory_bytes=0,
        integrity="same filesystem/inode plus size, modification time, HDF5 metadata/outcome hashes and final success",
        original_runs=sources,provenance=str(provenance),official_val_used=False)
    save(output/"manifest.json",manifest)
    save(output/"receipt.json",dict(manifest_sha256=digest(output/"manifest.json"),split_sha256=digest(output/"split.json"),
        builder_sha256=digest(__file__),provenance_summary_sha256=digest(provenance/"summary.json")))
    validate_clean(output)
    save(output/"status.json",dict(state="ready",recordings=len(curated),partitions=manifest["partitions"]))
    return manifest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',type=Path,nargs='+',required=True)
    for name in ('house-split','output','provenance'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();value=build(a.runs,a.house_split,a.output,a.provenance)
    print(json.dumps({k:v for k,v in value.items() if k!='cases'},indent=2))


if __name__=='__main__':main()
