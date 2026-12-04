"""Score model answers using an image-aware judge and the complete original graph set."""

import argparse
import json
import os
from pathlib import Path

from graph2vision.inference.runner import run
from graph2vision.models import load_model
from graph2vision.utils.io import read_jsonl


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--answers", required=True, help="Model answer JSONL")
    parser.add_argument("--data", required=True, help="Original benchmark JSONL")
    parser.add_argument("--config", required=True, help="Judge configuration JSON")
    parser.add_argument("--output", required=True, help="Judge result JSONL, resumable")
    parser.add_argument("--round-id", required=True, help="Shared scoring round for comparable runs")
    parser.add_argument("--data-root", default=os.environ.get("G2V_DATA_ROOT"))
    parser.add_argument("--retry-errors", action="store_true")
    args = parser.parse_args(argv)
    if not args.data_root:
        parser.error("Set G2V_DATA_ROOT or provide --data-root")
    judge = load_model(json.loads(Path(args.config).read_text("utf-8")))
    result = run(read_jsonl(args.answers), args.data_root, judge, args.output,
                 references=read_jsonl(args.data), round_id=args.round_id,
                 retry_errors=args.retry_errors)
    print(json.dumps(result, indent=2))
    return 1 if result["errors"] else 0
