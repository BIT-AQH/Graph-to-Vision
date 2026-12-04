#!/usr/bin/env python3
"""A complete synthetic/offline workflow. Its generated scores are NOT benchmark results."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw

from graph2vision.construction.ablations import make_variants
from graph2vision.datasets import normalize, validate
from graph2vision.utils.io import read_jsonl, write_json, write_jsonl
from graph2vision.models.base import ModelResponse
from graph2vision.evaluation.reporting import save_report
from graph2vision.inference.runner import run
from graph2vision.evaluation.metrics import ablation_contrasts
from graph2vision.training.swift import swift_data


class SyntheticProvider:
    public_config = {"backend": "offline-synthetic", "model": "not-a-benchmark-model"}

    def complete(self, prompt, images, *, schema=None, system=None):
        text = json.dumps({"gpa": 3, "ira": 3, "rcc": 3}) if schema else "Synthetic response for plumbing verification."
        return ModelResponse(text, "not-a-benchmark-model", "stop")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=False)
    rows = []
    for i in range(8):
        images = []
        for j in range(2):
            img = Image.new("RGB", (320, 140), "white")
            draw = ImageDraw.Draw(img)
            labels = ("A", "B") if j == 0 else ("B", "C")
            for x, label in zip((55, 225), labels):
                draw.rectangle((x-20, 40, x+30, 90), outline="#3f6e94", width=3)
                draw.text((x, 55), label, fill="black")
            draw.line((85, 65, 205, 65), fill="black", width=2)
            draw.polygon([(205, 65), (195, 60), (195, 70)], fill="black")
            draw.text((10, 110), f"Synthetic graph {i}/{j}", fill="black")
            name = f"toy_{i}_{j}.png"
            img.save(root / name)
            images.append(name)
        rows.append(normalize({"type": "flowchart", "cluster": f"toy{i}", "images": images,
                               "question": f"In toy group {i}, what path connects A to C?",
                               "reference": "A -> B -> C", "difficulty": "easy"}))
    write_jsonl(root / "samples.jsonl", rows)
    validate(rows, root)
    variants = make_variants(rows, conditions=["full", "keep1", "remove", "replace", "pad4", "pad6", "noimg"])
    write_jsonl(root / "variants.jsonl", variants)
    run(variants, root, SyntheticProvider(), root / "predictions.jsonl")
    run(read_jsonl(root / "predictions.jsonl"), root, SyntheticProvider(), root / "scores.jsonl",
        references=rows, round_id="SYNTHETIC-OFFLINE-ONLY")
    report = ablation_contrasts(read_jsonl(root / "scores.jsonl"))
    report["notice"] = "Synthetic software check. Not a scientific result."
    write_json(root / "summary.json", report)
    save_report(root / "summary.md", report)
    write_jsonl(root / "swift.jsonl", swift_data(rows, root))
    print(json.dumps({"synthetic_items": len(rows), "variants": len(variants), "ok": True}))


if __name__ == "__main__":
    main()
