"""Report benchmark scores, paired ablations, or a multi-model comparison."""

import argparse
import json
from pathlib import Path

from graph2vision.evaluation.metrics import ablation_contrasts, leaderboard, summarize
from graph2vision.evaluation.reporting import save_report
from graph2vision.utils.io import read_jsonl, write_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", help="Scored model answers")
    source.add_argument("--models", help="JSON mapping of model labels to scored files")
    parser.add_argument("--analysis", choices=["summary", "ablations"], default="summary")
    parser.add_argument("--output", required=True, help="Result JSON")
    parser.add_argument("--markdown", help="Optional Markdown table")
    args = parser.parse_args(argv)
    if args.models:
        if args.analysis != "summary":
            parser.error("--models is for the main benchmark comparison")
        paths = json.loads(Path(args.models).read_text("utf-8"))
        result = leaderboard({name: read_jsonl(path) for name, path in paths.items()})
    else:
        analyze = summarize if args.analysis == "summary" else ablation_contrasts
        result = analyze(read_jsonl(args.input))
    write_json(args.output, result)
    if args.markdown:
        save_report(args.markdown, result)
    print(json.dumps({"written": True}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
