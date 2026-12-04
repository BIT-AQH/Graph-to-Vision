"""Strict JSONL and atomic, non-destructive output utilities."""

import hashlib
import json
import os
from pathlib import Path
import tempfile


def digest(value):
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path):
    rows = []
    with Path(path).open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if line.strip():
                try:
                    row = json.loads(line)
                except ValueError:
                    raise ValueError(f"Invalid JSON at line {line_no}") from None
                if not isinstance(row, dict):
                    raise ValueError(f"Expected object at line {line_no}")
                rows.append(row)
    return rows


def atomic_text(path, text, *, overwrite=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".g2v-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        if overwrite:
            os.replace(tmp, path)
        else:
            # Atomic create-if-absent: avoid the exists()/replace() race.
            os.link(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def write_json(path, value, *, overwrite=False):
    atomic_text(path, json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                overwrite=overwrite)


def write_jsonl(path, rows, *, overwrite=False):
    atomic_text(path, "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n"
                             for r in rows), overwrite=overwrite)


def index_unique(rows, key="sample_id"):
    result = {}
    for row in rows:
        k = row[key]
        if not isinstance(k, str) or not k or k in result:
            raise ValueError(f"Missing or duplicate {key}")
        result[k] = row
    return result
