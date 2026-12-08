#!/usr/bin/env python3
"""Shared on-cluster store for large, gitignored outputs, with provenance.

Every checkout and worktree reaches the store through symlinks, so all branches read
the same files at the same time (docs/pipeline.md, "Shared store"):
    data/embeddings, data/cache, data/external, runs, models, external
        -> /faststorage/project/aura_thymus/student_store/<same path>
Embedding files are write-once:
  - save_npz() refuses a path that exists, writes <name>.tmp-<pid>, then renames it into
    place, so a reader never sees half a file;
  - register() writes a provenance sidecar <file>.json (producer command, git branch and
    commit, Slurm job, cohort.csv md5, sha256, array keys/shapes) and makes the file and
    its sidecar read-only. To redo a file, write it under a new name.

Usage:
    env/.venv/bin/python -m lungcancer.store catalog              # every embedding file + provenance
    env/.venv/bin/python -m lungcancer.store verify [FILE ...]     # recompute sha256 against sidecars
    env/.venv/bin/python -m lungcancer.store register FILE [--notes ...] [--producer-json '{...}']
"""
from __future__ import annotations

import argparse
import datetime as dt
import getpass
import hashlib
import json
import os
import socket
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
from lungcancer.nlst import COHORT_CSV, DATA, PROJECT

STORE = Path("/faststorage/project/aura_thymus/student_store")
EMB_DIR = DATA / "embeddings"


def sidecar(path: Path) -> Path:
    return path.with_name(path.name + ".json")


def file_hash(path: Path, algo: str = "sha256") -> str:
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def describe(path: Path) -> dict:
    """Array keys -> shape/dtype, read from the .npy headers only (no data loaded)."""
    def header(f) -> dict:
        major, _ = np.lib.format.read_magic(f)
        read = np.lib.format.read_array_header_1_0 if major == 1 else np.lib.format.read_array_header_2_0
        shape, _, dtype = read(f)
        return {"shape": list(shape), "dtype": str(dtype)}

    if path.suffix == ".npz":
        with zipfile.ZipFile(path) as zf:
            out = {}
            for name in zf.namelist():
                with zf.open(name) as f:
                    out[name.removesuffix(".npy")] = header(f)
            return out
    if path.suffix == ".npy":
        with open(path, "rb") as f:
            return {"array": header(f)}
    return {}


def git_info(repo: Path = PROJECT) -> dict:
    def git(*args) -> str:
        r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
        return r.stdout.strip()
    return {"branch": git("rev-parse", "--abbrev-ref", "HEAD"), "commit": git("rev-parse", "--short", "HEAD"),
            "dirty": bool(git("status", "--porcelain", "--untracked-files=no"))}


def this_process() -> dict:
    """Provenance of the running process (what produced the file being registered)."""
    job = os.environ.get("SLURM_ARRAY_JOB_ID")
    job = f"{job}_{os.environ['SLURM_ARRAY_TASK_ID']}" if job else os.environ.get("SLURM_JOB_ID")
    return {"command": " ".join(sys.argv), "cwd": os.getcwd(), "git": git_info(), "slurm_job": job,
            "host": socket.gethostname(), "user": getpass.getuser()}


def register(path, producer: dict | None = None, notes: str = "", extra: dict | None = None) -> dict:
    """Write the provenance sidecar of a finished file and make both read-only."""
    path = Path(path)
    side = sidecar(path)
    if side.exists():
        raise FileExistsError(f"{side} exists: {path.name} is already registered")
    now = dt.datetime.now().isoformat(timespec="seconds")
    meta = {"file": path.name, "bytes": path.stat().st_size, "sha256": file_hash(path),
            "written": dt.datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds"),
            "registered": now, "cohort_md5": file_hash(COHORT_CSV, "md5"), "arrays": describe(path),
            "producer": producer or this_process(), "notes": notes, **(extra or {})}
    tmp = side.with_name(f"{side.name}.tmp-{os.getpid()}")
    tmp.write_text(json.dumps(meta, indent=1) + "\n")
    os.rename(tmp, side)
    for p in (path, side):
        p.chmod(0o444)
    return meta


def save_npz(path, *, register_file: bool = True, notes: str = "", extra: dict | None = None,
             **arrays) -> Path:
    """np.savez, but write-once and atomic; registers the file unless register_file=False."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} exists; outputs are write-once -- choose a new name")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    with open(tmp, "wb") as f:                # a file object, so numpy does not append ".npz"
        np.savez(f, **arrays)
    if path.exists():
        tmp.unlink()
        raise FileExistsError(f"{path} appeared while writing; kept the other writer's file")
    os.rename(tmp, path)
    if register_file:
        register(path, notes=notes, extra=extra)
    return path


def catalog(directory: Path = EMB_DIR) -> None:
    rows = []
    for p in sorted(directory.iterdir()):
        if p.suffix not in (".npz", ".npy") or ".tmp-" in p.name:
            continue
        side = sidecar(p)
        if not side.exists():
            rows.append((p.name, p.stat().st_size / 1e9, "", "UNREGISTERED", "", ""))
            continue
        m = json.loads(side.read_text())
        g = m["producer"].get("git", {})
        code = f"{g.get('branch', '?')}@{g.get('commit', '?')}{'+dirty' if g.get('dirty') else ''}"
        rows.append((p.name, m["bytes"] / 1e9, m["written"][:16], code, m["producer"].get("slurm_job") or "",
                     m.get("notes", "")))
    w = max(len(r[0]) for r in rows) if rows else 10
    print(f"{'file':<{w}}  {'GB':>6}  {'written':<16}  {'code':<34}  {'job':<12}  notes")
    for name, gb, written, code, job, notes in rows:
        print(f"{name:<{w}}  {gb:6.2f}  {written:<16}  {code:<34}  {str(job):<12}  {notes}")


def verify(files) -> bool:
    ok = True
    for f in files or sorted(p for p in EMB_DIR.iterdir() if p.suffix in (".npz", ".npy")):
        f = Path(f)
        side = sidecar(f)
        if not side.exists():
            print(f"{f.name}: no sidecar")
            ok = False
            continue
        good = file_hash(f) == json.loads(side.read_text())["sha256"]
        ok &= good
        print(f"{f.name}: {'ok' if good else 'SHA256 MISMATCH'}")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("catalog")
    v = sub.add_parser("verify")
    v.add_argument("files", nargs="*")
    r = sub.add_parser("register")
    r.add_argument("file")
    r.add_argument("--notes", default="")
    r.add_argument("--producer-json", help="provenance of a file made earlier (default: this process)")
    a = ap.parse_args()
    if a.cmd == "catalog":
        catalog()
    elif a.cmd == "verify":
        sys.exit(0 if verify(a.files) else 1)
    else:
        meta = register(a.file, json.loads(a.producer_json) if a.producer_json else None, a.notes)
        print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
