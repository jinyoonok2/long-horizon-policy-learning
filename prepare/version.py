"""Frozen dataset versions of the baseline (DATASET.md, "Dataset versions").

A version is a list of folders of $PART_BASELINE_ROOT with every file's size, written once:
versions/<name>/version.json (folders, counts, notes, code commit) and files.tsv.gz (size and path per file;
sha256 for the small files that define the examples: manifests, rows, summaries, records). Nothing is copied or
moved. Files of a frozen version are never edited, overwritten or deleted; a fix or new data gets a new version,
which may list folders of an earlier one again.

    python -m prepare.version freeze v1 --folders datasets/chain_wave1_20261206 ... prepared/pointing --notes "..."
    python -m prepare.version check v1 [--hashes]     # exit 1 if a file is missing, added or changed
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import time

STORE = Path(os.environ.get("PART_BASELINE_ROOT", "/bigtemp/xna8aw/long-horizon-policy-learning/baseline"))
HASHED = (".json", ".jsonl")


def walk(folder: Path) -> list[tuple[str, int]]:
    if folder.is_file():
        return [(str(folder.relative_to(STORE)), folder.stat().st_size)]
    found, level = [], [folder]
    with ThreadPoolExecutor(8) as pool:
        while level:
            below = []
            for files, folders in pool.map(scan, level):
                found += files
                below += folders
            level = below
    return found


def scan(folder: Path):
    files, folders = [], []
    for entry in os.scandir(folder):
        if entry.is_dir(follow_symlinks=False):
            folders.append(Path(entry.path))
        else:
            files.append((str(Path(entry.path).relative_to(STORE)), entry.stat(follow_symlinks=False).st_size))
    return files, folders


def sha(path: str) -> str:
    return hashlib.sha256((STORE / path).read_bytes()).hexdigest()


def hashes(files) -> dict[str, str]:
    wanted = [p for p, _ in files if p.endswith(HASHED)]
    with ThreadPoolExecutor(8) as pool:
        return dict(zip(wanted, pool.map(sha, wanted)))


def freeze(args):
    from chain_data.pilot import git_state
    folder = STORE / "versions" / args.name
    if (folder / "version.json").exists():
        raise FileExistsError(f"{args.name} is frozen; make a new version")
    listed, parts = [], {}
    for name in args.folders:
        files = sorted(walk(STORE / name))
        if not files:
            raise FileNotFoundError(STORE / name)
        temporary = [p for p, _ in files if p.endswith(".tmp")]
        if temporary:
            raise RuntimeError(f"unfinished files in {name}: {temporary[:3]}")
        parts[name] = dict(files=len(files), gigabytes=round(sum(s for _, s in files) / 1e9, 2))
        listed += files
        print(name, parts[name], flush=True)
    digest = hashes(listed)
    folder.mkdir(parents=True, exist_ok=True)
    with gzip.open(folder / "files.tsv.gz", "wt") as out:
        for path, size in listed:
            out.write(f"{size}\t{digest.get(path, '-')}\t{path}\n")
    record = dict(name=args.name, frozen=time.strftime("%Y-%m-%d %H:%M:%S %Z"), notes=args.notes, folders=parts,
                  files=len(listed), gigabytes=round(sum(s for _, s in listed) / 1e9, 1), hashed_files=len(digest),
                  counts=json.loads(Path(args.counts).read_text()) if args.counts else None, git=git_state())
    (folder / "version.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({k: record[k] for k in ("name", "frozen", "files", "gigabytes", "hashed_files")}))


def check(args) -> int:
    folder = STORE / "versions" / args.name
    record = json.loads((folder / "version.json").read_text())
    frozen, digest = {}, {}
    with gzip.open(folder / "files.tsv.gz", "rt") as lines:
        for line in lines:
            size, code, path = line.rstrip("\n").split("\t")
            frozen[path] = int(size)
            if code != "-":
                digest[path] = code
    now = dict(f for name in record["folders"] for f in walk(STORE / name))
    problems = [f"missing {p}" for p in frozen.keys() - now.keys()] + [f"added {p}" for p in now.keys() - frozen.keys()]
    problems += [f"size changed {p}" for p in frozen.keys() & now.keys() if frozen[p] != now[p]]
    if args.hashes:
        current = hashes([(p, 0) for p in digest if p in now])
        problems += [f"content changed {p}" for p, code in current.items() if code != digest[p]]
    print(f"{args.name}: {len(frozen)} files, {len(problems)} problems")
    print("\n".join(sorted(problems)[:20]))
    return int(bool(problems))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("name")
    f.add_argument("--folders", nargs="+", required=True, help="folders or files below $PART_BASELINE_ROOT")
    f.add_argument("--notes", default="")
    f.add_argument("--counts", help="json file with example counts to keep in version.json")
    c = sub.add_parser("check")
    c.add_argument("name")
    c.add_argument("--hashes", action="store_true")
    args = parser.parse_args()
    sys.exit(check(args) if args.cmd == "check" else freeze(args))


if __name__ == "__main__":
    main()
