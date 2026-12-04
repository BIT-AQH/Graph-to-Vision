#!/usr/bin/env python3
"""Audit portable source for common identity/credential artifacts. Never print matches."""

import argparse
import json
from pathlib import Path
import re

RULES = {
    "private_key": re.compile(r"BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY"),
    "credential_token": re.compile(r"(?:sk-[A-Za-z0-9_-]{16,}|hf_[A-Za-z0-9]{20,}|AKIA[A-Z0-9]{16})"),
    "email": re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}"),
    "machine_path": re.compile(r"/(?:Users|home|root|nas|opt/tiger)/[\w.~-]+"),
    "windows_profile": re.compile(r"[A-Za-z]:[/\\]Users[/\\][\w.-]+"),
    "ipv4_address": re.compile(r"\b(?:[0-9]{1,3}\.){3}[0-9]{1,3}\b"),
}
EXCLUDED = {".git", ".venv", "__pycache__", ".pytest_cache", ".ruff_cache", "build", "dist"}
TEXT = {".py", ".sh", ".md", ".json", ".jsonl", ".toml", ".yaml", ".yml", ".txt", ".cff"}


def audit(root, deny_tokens=()):
    root = Path(root)
    findings, checked = [], 0
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if any(p in EXCLUDED or p.endswith(".egg-info") for p in rel.parts):
            continue
        if path.is_symlink():
            findings.append({"file": str(rel), "rule": "symlink"})
            continue
        if not path.is_file():
            continue
        if path.name in {".env", "api_key.json"} or path.suffix in {".ipynb", ".pem", ".key"}:
            findings.append({"file": str(rel), "rule": "private_or_unreviewed_file"})
        if path.suffix not in TEXT and path.name not in {"LICENSE", ".env.example", ".gitignore"}:
            continue
        checked += 1
        for number, line in enumerate(path.read_text("utf-8").splitlines(), 1):
            for name, pattern in RULES.items():
                if pattern.search(line):
                    findings.append({"file": str(rel), "line": number, "rule": name})
            if any(token.casefold() in line.casefold() for token in deny_tokens if token):
                findings.append({"file": str(rel), "line": number, "rule": "custom_identity"})
    return {"checked_text_files": checked, "findings": findings, "passed": not findings}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", nargs="?", default=".")
    p.add_argument("--deny-token", action="append", default=[])
    a = p.parse_args()
    result = audit(a.root, a.deny_token)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["passed"] else 1)
