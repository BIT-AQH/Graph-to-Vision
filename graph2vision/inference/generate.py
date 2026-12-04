"""Generate model answers for benchmark samples or ablation variants."""

import argparse
import json
import os
from pathlib import Path

from graph2vision.models import load_model
from graph2vision.utils.io import read_jsonl
from .runner import run


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Benchmark or ablation JSONL")
    parser.add_argument("--config", required=True, help="Model configuration JSON")
    parser.add_argument("--output", required=True, help="Answer JSONL, resumable")
    parser.add_argument("--data-root", default=os.environ.get("G2V_DATA_ROOT"))
    parser.add_argument("--retry-errors", action="store_true")
    args = parser.parse_args(argv)
    if not args.data_root:
        parser.error("Set G2V_DATA_ROOT or provide --data-root")
    model = load_model(json.loads(Path(args.config).read_text("utf-8")))
    result = run(read_jsonl(args.data), args.data_root, model, args.output,
                 retry_errors=args.retry_errors)
    print(json.dumps(result, indent=2))
    return 1 if result["errors"] else 0
