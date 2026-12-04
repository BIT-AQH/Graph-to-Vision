"""Command line entry point. Model execution is always an explicit command."""

import argparse
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import shlex

from . import __version__
from graph2vision.datasets import audit_splits, lineage_map, normalize, split_train_valid, validate
from graph2vision.utils.io import read_jsonl, write_json, write_jsonl


def load_json(path):
    return json.loads(Path(path).read_text("utf-8"))


def data_root(args):
    root = args.data_root or os.environ.get("G2V_DATA_ROOT")
    if not root:
        raise ValueError("Supply --data-root or set G2V_DATA_ROOT")
    return root


def parser():
    p = argparse.ArgumentParser(description="Graph-to-Vision multi-graph reasoning toolkit")
    p.add_argument("--version", action="version", version=__version__)
    commands = p.add_subparsers(dest="command", required=True)

    def add(name, help_text, *, inp=False, out=False, root=False, config=False):
        sub = commands.add_parser(name, help=help_text)
        if inp:
            sub.add_argument("--input", required=True)
        if out:
            sub.add_argument("--out", required=True)
        if root:
            sub.add_argument("--data-root")
        if config:
            sub.add_argument("--config", required=True)
        return sub

    add("doctor", "Report installed dependency versions without loading models")
    sub = add("migrate", "Normalize manifests and remove machine metadata", inp=True, out=True)
    sub.add_argument("--strip-prefix", action="append", default=[])
    sub.add_argument("--lineage")
    sub = add("validate", "Validate a canonical manifest", inp=True, root=True)
    sub.add_argument("--check-images", action="store_true")
    sub = add("audit-splits", "Check sample, cluster, lineage, question and image leakage", root=True)
    for name in ("train", "valid", "test"):
        sub.add_argument("--"+name, required=True)
    sub.add_argument("--hash-images", action="store_true")
    sub.add_argument("--out")
    sub = add("split", "Create a new train/valid split around an immutable test set", inp=True, out=True)
    sub.add_argument("--test", required=True)
    sub.add_argument("--seed", type=int, default=2026)
    sub.add_argument("--valid-counts", help="JSON mapping of canonical graph types to cluster counts")
    for command in ("infer", "judge"):
        sub = add(command, "Run resumable " + command, inp=True, out=True, root=True, config=True)
        sub.add_argument("--retry-errors", action="store_true")
        if command == "judge":
            sub.add_argument("--references", required=True)
            sub.add_argument("--round-id", required=True)
    sub = add("ablate", "Build subject inputs while preserving original judge inputs", inp=True, out=True)
    sub.add_argument("--conditions", nargs="+", default=["full", "keep1", "remove", "replace",
                                                        "pad4", "pad6", "noimg"])
    sub.add_argument("--pool")
    sub.add_argument("--graph-text")
    sub.add_argument("--seed", type=int, default=42)
    sub.add_argument("--max-text-chars", type=int, default=9000)
    sub.add_argument("--type-scope", choices=["group", "image"], default="group")
    sub = add("author", "Generate review candidates or image-derived text", inp=True, out=True,
              root=True, config=True)
    sub.add_argument("--task", required=True, choices=["qa", "ocr", "structured", "labels"])
    sub.add_argument("--test")
    sub = add("merge-text", "Combine OCR/structure/label extraction maps", out=True)
    sub.add_argument("--inputs", nargs="+", required=True)
    sub = add("embed", "Encode graph element labels with BERT", inp=True, out=True)
    sub.add_argument("--model", default="bert-base-uncased")
    sub.add_argument("--allow-download", action="store_true")
    sub = add("label-records", "Convert extraction maps to typed graph records", inp=True, out=True)
    sub.add_argument("--graph-text", required=True)
    sub = add("group", "Create explicitly labelled graph grouping recipes", inp=True, out=True)
    sub.add_argument("--neighbors", type=int, default=1)
    sub.add_argument("--group-kind", choices=["homogeneous", "heterogeneous"], default="homogeneous")
    sub.add_argument("--anchor-type", choices=["flowchart", "knowledge_graph", "mindmap"])
    sub = add("crop", "Create non-destructive overlapping route-map crops", inp=True, out=True)
    sub.add_argument("--mode", choices=["horizontal", "vertical", "diagonal", "four-corner"], default="diagonal")
    sub.add_argument("--overlap", type=float, default=.25)
    for command in ("summarize", "contrasts"):
        sub = add(command, "Aggregate validated judge results", inp=True, out=True)
        sub.add_argument("--markdown")
        if command == "contrasts":
            sub.add_argument("--pairs", help="JSON array of [before, after] condition pairs")
    sub = add("multiseed", "Pair baseline with per-item averages over training seeds", out=True)
    sub.add_argument("--baseline", required=True)
    sub.add_argument("--seeds", required=True, help="JSON mapping of seed labels to result files")
    sub.add_argument("--markdown")
    sub = add("agreement", "Measure human/automatic score agreement", inp=True, out=True)
    sub.add_argument("--human", required=True)
    sub = add("leaderboard", "Compare models on an identical judged sample set", out=True)
    sub.add_argument("--models", required=True, help="JSON mapping of model labels to scored files")
    sub.add_argument("--markdown")
    sub = add("plot", "Export a PDF/PNG score histogram", inp=True, out=True)
    sub.add_argument("--condition", default="full")
    sub = add("swift-data", "Export ms-swift JSONL with aligned image placeholders", inp=True, out=True, root=True)
    sub.add_argument("--inference", action="store_true")
    for command in ("train-plan", "swift-infer-plan"):
        sub = add(command, "Print a paper-protocol ms-swift command")
        sub.add_argument("--name", required=True)
        sub.add_argument("--model-path", required=True)
        sub.add_argument("--out", required=True)
        sub.add_argument("--local-repo")
        if command == "train-plan":
            sub.add_argument("--train", required=True)
            sub.add_argument("--valid", required=True)
            sub.add_argument("--seed", type=int, default=42)
            sub.add_argument("--epochs", type=int, default=1)
            sub.add_argument("--execute", action="store_true")
        else:
            sub.add_argument("--dataset", required=True)
            sub.add_argument("--adapter")
    sub = add("import-swift", "Join Swift outputs by question and ordered image paths", inp=True, out=True, root=True)
    sub.add_argument("--manifest", required=True)
    sub.add_argument("--model", required=True)
    sub.add_argument("--variant", required=True)
    return p


def dispatch(a):
    c = a.command
    rows = read_jsonl(a.input) if hasattr(a, "input") and c != "crop" else None
    if c == "doctor":
        result = {"graph2vision": __version__}
        for name in ("numpy", "Pillow", "scipy", "openai", "anthropic", "google-genai",
                     "torch", "transformers", "ms-swift", "pytest"):
            try:
                result[name] = version(name)
            except PackageNotFoundError:
                result[name] = None
        return result
    if c == "migrate":
        lineage = lineage_map(load_json(a.lineage)) if a.lineage else None
        output = [normalize(r, a.strip_prefix, lineage) for r in rows]
        report = validate(output)
        write_jsonl(a.out, output)
        return report
    if c == "validate":
        return validate(rows, data_root(a) if a.check_images else None)
    if c == "audit-splits":
        report = audit_splits({n: read_jsonl(getattr(a, n)) for n in ("train", "valid", "test")},
                              data_root(a) if a.hash_images else None, a.hash_images)
        if a.out:
            write_json(a.out, report)
        return report
    if c == "split":
        output = split_train_valid(rows, read_jsonl(a.test),
                                   load_json(a.valid_counts) if a.valid_counts else None, a.seed)
        path = Path(a.out)
        if path.exists():
            raise FileExistsError("Split output directory must be new")
        for name, records in output.items():
            write_jsonl(path / (name+".jsonl"), records)
        return {n: len(v) for n, v in output.items()}
    if c in {"infer", "judge", "author"}:
        from graph2vision.models import load_model
        provider = load_model(load_json(a.config))
        if c == "author":
            from graph2vision.construction.annotations import author
            return author(rows, data_root(a), provider, a.out, task=a.task,
                          test_manifest=read_jsonl(a.test) if a.test else None)
        from graph2vision.inference.runner import run
        return run(rows, data_root(a), provider, a.out,
                   references=read_jsonl(a.references) if c == "judge" else None,
                   round_id=a.round_id if c == "judge" else None, retry_errors=a.retry_errors)
    if c == "ablate":
        from graph2vision.construction.ablations import make_variants
        output = make_variants(rows, conditions=a.conditions,
                               pool=read_jsonl(a.pool) if a.pool else None,
                               graph_text=load_json(a.graph_text) if a.graph_text else None,
                               seed=a.seed, max_text_chars=a.max_text_chars, type_scope=a.type_scope)
    elif c == "merge-text":
        output = {}
        for path in a.inputs:
            for image, entry in load_json(path).items():
                dst = output.setdefault(image, {})
                for key in ("ocr", "structured", "labels"):
                    if key in entry:
                        if key in dst:
                            raise ValueError("Duplicate image/text mode during merge")
                        dst[key] = entry[key]
                dst.setdefault("provenance", []).append({k: v for k, v in entry.items()
                                                         if k not in {"ocr", "structured", "labels"}})
        write_json(a.out, output)
        return {"images": len(output)}
    elif c == "embed":
        from graph2vision.construction import encode_labels
        output = encode_labels(rows, a.model, allow_download=a.allow_download)
    elif c == "label-records":
        from graph2vision.construction.ablations import image_types
        text = load_json(a.graph_text)
        records = {}
        for r in rows:
            for image, kind in zip(r["images"], image_types(r)):
                value = {"image": image, "type": kind, "labels": text[image]["labels"]}
                if image in records and records[image] != value:
                    raise ValueError("Inconsistent type/labels for one image")
                records[image] = value
        output = list(records.values())
    elif c == "group":
        from graph2vision.construction import group_graphs
        output = group_graphs(rows, neighbors=a.neighbors, group_kind=a.group_kind, anchor_type=a.anchor_type)
    elif c == "crop":
        from graph2vision.construction import crop_map
        return crop_map(a.input, a.out, mode=a.mode, overlap=a.overlap)
    elif c in {"summarize", "contrasts", "multiseed", "agreement", "leaderboard"}:
        from graph2vision.evaluation import metrics as s
        if c == "summarize":
            report = s.summarize(rows)
        elif c == "contrasts":
            report = s.ablation_contrasts(rows, load_json(a.pairs) if a.pairs else None)
        elif c == "multiseed":
            report = s.multiseed(read_jsonl(a.baseline), {k: read_jsonl(v) for k, v in load_json(a.seeds).items()})
        elif c == "leaderboard":
            report = s.leaderboard({k: read_jsonl(v) for k, v in load_json(a.models).items()})
        else:
            report = s.agreement(read_jsonl(a.human), rows)
        write_json(a.out, report)
        if getattr(a, "markdown", None):
            from graph2vision.evaluation.reporting import save_report
            save_report(a.markdown, report)
        return {"written": True}
    elif c == "plot":
        from graph2vision.evaluation.reporting import plot_distribution
        plot_distribution(rows, a.out, a.condition)
        return {"written": True}
    elif c == "swift-data":
        from graph2vision.training.swift import swift_data
        output = swift_data(rows, data_root(a), inference=a.inference)
    elif c in {"train-plan", "swift-infer-plan"}:
        from graph2vision.training.swift import execute_training, inference_command, training_command
        if c == "train-plan":
            command = training_command(a.name, a.model_path, a.train, a.valid, a.out,
                                       seed=a.seed, epochs=a.epochs, local_repo=a.local_repo)
            print(shlex.join(command))
            if a.execute:
                execute_training(command)
        else:
            print(shlex.join(inference_command(a.name, a.model_path, a.dataset, a.out,
                                               adapter=a.adapter, local_repo=a.local_repo)))
        return None
    elif c == "import-swift":
        from graph2vision.training.swift import import_swift
        output = import_swift(rows, read_jsonl(a.manifest), data_root(a), model=a.model, variant=a.variant)
    else:
        raise ValueError("Unknown command")
    write_jsonl(a.out, output)
    return {"rows": len(output)}


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        result = dispatch(args)
    except (ValueError, OSError, KeyError, ImportError, RuntimeError) as exc:
        # File and vendor exception messages may include private endpoints or paths.
        if isinstance(exc, (ValueError, RuntimeError)):
            print(f"Error: {exc}")
        else:
            print(f"Error: {type(exc).__name__}; check input schema, paths and optional dependencies")
        raise SystemExit(2) from None
    if result is not None:
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
        if result.get("errors"):
            raise SystemExit(1)
