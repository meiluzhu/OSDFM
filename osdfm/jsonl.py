"""Result logs (results/<kind>/results.jsonl) written by many Slurm jobs at the same time.

Appending to one shared file from several nodes interleaves the records on Lustre (11-09: 1011 of the 45,413 lines
of results/linear/results.jsonl were broken: one record cut off by another). So every process now writes its own
shard <stem>.d/<host>_<pid>_<time>.jsonl next to the old single file, and readers merge both. Standard library only
(scripts that read the logs do not need torch).
"""
import json
import os
import socket
import time
from pathlib import Path

_OPEN = {}


def append(path, rec):
    """append one record to this process's shard of `path`"""
    path = Path(path)
    f = _OPEN.get(path)
    if f is None:
        d = path.parent / (path.stem + ".d")
        d.mkdir(parents=True, exist_ok=True)
        f = _OPEN[path] = open(d / f"{socket.gethostname()}_{os.getpid()}_{time.time_ns()}.jsonl", "a",
                               encoding="utf-8")
    f.write(json.dumps(rec) + "\n")
    f.flush()


def _records(text, dec=json.JSONDecoder()):
    """records of one file; two records on one line are split, a cut-off record is counted as bad"""
    out, bad = [], 0
    for line in text.splitlines():
        line, i = line.strip(), 0
        while i < len(line):
            try:
                r, i = dec.raw_decode(line, i)
            except json.JSONDecodeError:
                bad += 1
                break
            out.append(r)
            while i < len(line) and line[i] in " \t,":
                i += 1
    return out, bad


def read(path):
    """(records, n_bad): the old single file first, then the shards in time order (so 'last record wins' still holds)"""
    path = Path(path)
    recs, bad = [], 0
    files = [path] if path.exists() else []
    d = path.parent / (path.stem + ".d")
    if d.is_dir():
        files += sorted(d.glob("*.jsonl"), key=lambda f: (f.stat().st_mtime, f.name))
    for f in files:
        r, b = _records(f.read_text(encoding="utf-8", errors="replace"))
        recs += [x for x in r if isinstance(x, dict)]
        bad += b
    return recs, bad
