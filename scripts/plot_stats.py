#!/usr/bin/env python3
"""Plot the released statistics, or count three JSONL manifests before plotting."""

import argparse
from collections import Counter
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator


ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "valid", "test")
SPLIT_NAMES = ("Train", "Validation", "Test")
TYPES = ("knowledge_graph", "flowchart", "routemap", "mindmap", "heterogeneous")
TYPE_NAMES = ("Knowledge graph", "Flowchart", "Route map", "Mind map", "Heterogeneous")
DIFFICULTIES = ("easy", "medium", "difficult")
TYPE_COLORS = ("#99BBD0", "#C5B6D9", "#B5C8B0", "#E2C698", "#D5A59E")
DIFFICULTY_COLORS = ("#C6DACD", "#B8CEE1", "#D4C5DE")
INK, MUTED = "#2D3038", "#71757E"


def count_manifest(path):
    types, difficulty, image_count = Counter(), Counter(), Counter()
    clusters, images = set(), set()
    aliases = {"heterogeneous_graph": "heterogeneous", "异构图": "heterogeneous"}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        kind = aliases.get(row["type"], row["type"])
        if kind not in TYPES or row["difficulty"] not in DIFFICULTIES:
            raise ValueError("Unrecognized graph type or difficulty")
        pictures = row["images"]
        if not isinstance(pictures, list) or not pictures or any(
            not isinstance(p, str) or not p for p in pictures
        ) or len(set(pictures)) != len(pictures):
            raise ValueError("Each item must have a nonempty list of distinct image paths")
        types[kind] += 1
        difficulty[row["difficulty"]] += 1
        image_count[str(len(pictures))] += 1
        # Preserve the namespaces of the two original mixed-graph collections.
        clusters.add((row["type"], str(row["cluster"])))
        images.update(pictures)
    return {
        "qa_pairs": sum(types.values()),
        "graph_groups": len(clusters),
        "referenced_images": len(images),
        "graph_type": {key: types[key] for key in TYPES},
        "difficulty": {key: difficulty[key] for key in DIFFICULTIES},
        "image_count": dict(sorted(image_count.items(), key=lambda pair: int(pair[0]))),
    }


def validate(statistics):
    for split in SPLITS:
        values = statistics["splits"][split]
        total = values["qa_pairs"]
        if not isinstance(total, int) or total <= 0:
            raise ValueError("Each split must contain at least one QA pair")
        for field in ("graph_type", "difficulty", "image_count"):
            if any(not isinstance(n, int) or n < 0 for n in values[field].values()):
                raise ValueError("Counts must be nonnegative integers")
            if sum(values[field].values()) != total:
                raise ValueError(f"{split}: {field} does not sum to the split size")
        if set(values["graph_type"]) != set(TYPES):
            raise ValueError("Use the five canonical graph-group types")
        if set(values["difficulty"]) != set(DIFFICULTIES):
            raise ValueError("Use the three canonical difficulty levels")
        if any(int(k) < 1 for k in values["image_count"]):
            raise ValueError("Image counts must be positive")


def plot(statistics, output_dir):
    validate(statistics)
    splits = statistics["splits"]
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": False, "axes.spines.bottom": True,
        "axes.edgecolor": "#D6D9DE", "axes.linewidth": 0.7,
        "svg.fonttype": "path", "svg.hashsalt": "graph2vision-stats",
    })
    fig = plt.figure(figsize=(12.6, 3.7), facecolor="white")
    total = sum(splits[s]["qa_pairs"] for s in SPLITS)
    for x, letter, title in (
        (0.023, "a", "Graph-group composition"),
        (0.443, "b", "Splits and difficulty"),
        (0.780, "c", "Images per sample"),
    ):
        fig.text(x, 0.925, f"({letter})", fontsize=11.5, weight="bold")
        fig.text(x + 0.030, 0.925, title, fontsize=11.5, weight="normal")

    # A compact category view; exact counts and shares remain outside the arcs.
    counts = [sum(splits[s]["graph_type"][t] for s in SPLITS) for t in TYPES]
    ax = fig.add_axes([0.009, 0.185, 0.211, 0.615])
    ax.pie(counts, colors=TYPE_COLORS, startangle=90, counterclock=False,
           radius=1, wedgeprops={"width": 0.29, "edgecolor": "white", "linewidth": 2})
    ax.text(0, 0.06, f"{total:,}", ha="center", va="center", fontsize=23,
            weight="normal", fontfamily="DejaVu Sans")
    ax.text(0, -0.18, "QA pairs", ha="center", va="center", fontsize=10, color=MUTED)
    for y, name, n, color in zip(np.linspace(0.755, 0.25, len(TYPES)),
                                TYPE_NAMES, counts, TYPE_COLORS):
        fig.add_artist(Line2D([0.236], [y], marker="o", markersize=7, color=color,
                              linestyle="none", transform=fig.transFigure))
        fig.text(0.249, y, name, fontsize=10.5, va="center")
        fig.text(0.249, y - 0.046, f"{n:,}  /  {n / total:.1%}",
                 fontsize=9.3, color=MUTED, va="center")
    fig.text(0.023, 0.072, "All splits · five graph-group types", fontsize=9, color=MUTED)

    # Equal-length bars encode difficulty proportions within each split, not split size.
    # The split size and its share of the full benchmark are stated above each bar.
    x0, width, height = 0.445, 0.272, 0.095
    for x, difficulty, color in zip((0.445, 0.529, 0.627), DIFFICULTIES,
                                     DIFFICULTY_COLORS):
        fig.add_artist(Rectangle((x, 0.803), 0.010, 0.024,
                                  transform=fig.transFigure, color=color, linewidth=0))
        fig.text(x + 0.015, 0.814, difficulty.capitalize(),
                 fontsize=9.3, va="center")
    for y, split, name in zip((0.633, 0.405, 0.177), SPLITS, SPLIT_NAMES):
        n = splits[split]["qa_pairs"]
        fig.text(x0, y + height + 0.027, name, fontsize=10.3)
        fig.text(x0 + width, y + height + 0.027, f"{n:,}  ({n / total:.1%})",
                 fontsize=9.3, ha="right", color=MUTED)
        left = 0
        for difficulty, color in zip(DIFFICULTIES, DIFFICULTY_COLORS):
            count = splits[split]["difficulty"][difficulty]
            fraction = count / n
            fig.add_artist(Rectangle((x0 + left * width, y), fraction * width, height,
                                      transform=fig.transFigure, facecolor=color,
                                      edgecolor="white", linewidth=1))
            if fraction >= 0.1:
                fig.text(x0 + (left + fraction / 2) * width, y + height / 2,
                         f"{count:,}", fontsize=10, ha="center", va="center")
            left += fraction
    fig.text(x0, 0.072, "Within-split proportions; labels are QA counts", fontsize=9, color=MUTED)

    # A linear baseline preserves the long tail: 4–6 image items are genuinely rare.
    ax = fig.add_axes([0.801, 0.245, 0.182, 0.50])
    sizes = sorted(int(k) for k in splits["test"]["image_count"])
    counts = [splits["test"]["image_count"][str(k)] for k in sizes]
    bars = ax.bar([str(k) for k in sizes], counts, color="#A7BDCD", width=0.57,
                  edgecolor="#7E9CB1", linewidth=0.55)
    ax.bar_label(bars, padding=4, fontsize=10, color=INK)
    ax.set_ylim(0, max(counts) * 1.2)
    ax.set_xlabel("Number of graph images", fontsize=9.5, labelpad=8)
    ax.tick_params(length=0, labelsize=9.5, pad=6)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10], integer=True))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#ECEEF1", linewidth=0.65)
    fig.text(0.780, 0.812, f"Test split · {splits['test']['qa_pairs']:,} QA pairs",
             fontsize=9.3, color=MUTED)
    fig.text(0.780, 0.072, "Native inputs, before ablations", fontsize=9, color=MUTED)

    output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "svg"):
        metadata = {"Date": None} if extension == "svg" else {}
        fig.savefig(output_dir / f"dataset_statistics.{extension}", dpi=220,
                    facecolor="white", metadata=metadata)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--statistics", type=Path,
                        default=ROOT / "assets" / "dataset_statistics.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "assets")
    for split in SPLITS:
        parser.add_argument(f"--{split}", type=Path)
    args = parser.parse_args()
    manifests = [getattr(args, s) for s in SPLITS]
    if any(manifests) and not all(manifests):
        parser.error("Provide --train, --valid and --test together")
    if all(manifests):
        statistics = {
            "schema_version": 1,
            "source": "Counts from the three supplied JSONL manifests",
            "splits": {s: count_manifest(p) for s, p in zip(SPLITS, manifests)},
        }
    else:
        statistics = json.loads(args.statistics.read_text(encoding="utf-8"))
    plot(statistics, args.output_dir)
    (args.output_dir / "dataset_statistics.json").write_text(
        json.dumps(statistics, indent=2) + "\n", encoding="utf-8")
    print(f"Saved dataset statistics to {args.output_dir}")


if __name__ == "__main__":
    main()
