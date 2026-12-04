#!/usr/bin/env python3
"""Build a Hugging Face release for Graph-to-Vision from raw manifests and images."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import textwrap
from pathlib import Path

from PIL import Image as PILImage, ImageDraw, ImageFont, ImageOps

from graph2vision.datasets.records import normalize, relative_path, validate
from graph2vision.datasets.splits import audit_splits, lineage_map
from graph2vision.utils.io import read_jsonl, write_jsonl

EXPECTED_COUNTS = {
    "train": {"items": 3361, "clusters": 1121, "images": 2748},
    "valid": {"items": 360, "clusters": 120, "images": 294},
    "test": {"items": 300, "clusters": 277, "images": 685},
}

TYPE_DISPLAY = {
    "knowledge_graph": "Knowledge Graph",
    "flowchart": "Flowchart",
    "mindmap": "Mind Map",
    "routemap": "Route Map",
    "heterogeneous": "Heterogeneous",
}


def slugify_zh_cluster(cluster: str) -> str:
    """Convert bilingual cluster name into a clean ASCII directory slug."""
    s = cluster.strip()
    is_r2 = s.endswith("_r2")
    if is_r2:
        s = s[:-3]
    en = s.split("(")[0].strip()
    slug = re.sub(r"[^A-Za-z0-9]+", "_", en).strip("_").lower()
    if not slug:
        raise ValueError(f"Empty ASCII slug for cluster: {cluster!r}")
    return f"{slug}_r2" if is_r2 else slug


def resolve_source_file(rel: str, image_root: Path, raw_map: dict) -> Path:
    """Resolve a stripped relative path to an existing local image file."""
    direct = image_root / rel
    if direct.is_file():
        return direct
    parts = rel.split("/", 2)
    if len(parts) == 3:
        key = f"{parts[0]}/{parts[1]}"
        if key in raw_map:
            entry = raw_map[key]
            src_cluster = entry["source_cluster"] if isinstance(entry, dict) else entry
            mapped = image_root / src_cluster / parts[2]
            if mapped.is_file():
                return mapped
    raise FileNotFoundError(f"Cannot locate source image for {rel}")


def detect_clean_ext(src: Path) -> tuple[str, str]:
    """Return (detected PIL format, normalized lowercase extension)."""
    with PILImage.open(src) as im:
        fmt = (im.format or "").upper()
        im.verify()
    if fmt == "JPEG":
        return fmt, ".jpg"
    return fmt, ".png"


def export_clean_image(src: Path, dst: Path, fmt: str) -> None:
    """Copy JPEG/PNG losslessly or convert GIF/WEBP/other to static RGB/RGBA PNG."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if fmt in {"JPEG", "PNG"}:
        shutil.copyfile(src, dst)
        return
    with PILImage.open(src) as im:
        im.seek(0)
        has_alpha = im.mode in {"RGBA", "LA"} or (im.mode == "P" and "transparency" in im.info)
        converted = im.convert("RGBA" if has_alpha else "RGB")
        converted.save(dst, format="PNG")


def assign_clean_paths(
    all_orig_rels: list[str],
    image_root: Path,
    raw_map: dict,
) -> dict[str, tuple[Path, str, str]]:
    """Map every stripped relative path to (source_file, clean_rel_path, detected_format)."""
    # Group bilingual heterogeneous images by cluster so img_01..img_NN numbering is deterministic.
    zh_groups: dict[str, list[str]] = {}
    for rel in sorted(set(all_orig_rels)):
        top, cluster, _ = rel.split("/", 2)
        if top not in {"flowchart", "knowledge_graph", "mindmap", "routemap", "heterogeneous_graph"}:
            zh_groups.setdefault(cluster, []).append(rel)

    zh_index: dict[str, str] = {}
    for cluster, rels in zh_groups.items():
        slug = slugify_zh_cluster(cluster)
        for idx, rel in enumerate(sorted(rels), start=1):
            zh_index[rel] = f"heterogeneous/mixed-b--{slug}/img_{idx:02d}"

    orig_to_info: dict[str, tuple[Path, str, str]] = {}
    used_targets: dict[str, str] = {}

    for rel in sorted(set(all_orig_rels)):
        src = resolve_source_file(rel, image_root, raw_map)
        fmt, clean_ext = detect_clean_ext(src)
        top, cluster, tail = rel.split("/", 2)
        stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(tail).stem).strip("_") or "image"

        if top in {"flowchart", "knowledge_graph", "mindmap", "routemap"}:
            base = f"{top}/{cluster}/{stem}"
        elif top == "heterogeneous_graph":
            base = f"heterogeneous/mixed-a--{cluster}/{stem}"
        else:
            base = zh_index[rel]

        target = f"{base}{clean_ext}"
        suffix_idx = 2
        while target in used_targets and used_targets[target] != rel:
            target = f"{base}_{suffix_idx}{clean_ext}"
            suffix_idx += 1

        if not target.isascii() or " " in target:
            raise ValueError(f"Non-ASCII or whitespace in target path: {target!r}")
        relative_path(target)
        used_targets[target] = rel
        orig_to_info[rel] = (src, target, fmt)

    return orig_to_info


def _load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = (
        [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for fp in candidates:
        if Path(fp).is_file():
            try:
                return ImageFont.truetype(fp, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def build_samples_figure(test_rows: list[dict], images_dir: Path, out_path: Path) -> None:
    """Create a 5-row publication-style sample showcase across all graph group types."""
    order = ["knowledge_graph", "flowchart", "mindmap", "routemap", "heterogeneous"]
    chosen = []
    for kind in order:
        candidates = [
            r
            for r in test_rows
            if r["type"] == kind
            and 2 <= len(r["images"]) <= 3
            and r["question"].isascii()
            and r["reference"].isascii()
        ]
        if not candidates:
            candidates = [r for r in test_rows if r["type"] == kind and 2 <= len(r["images"]) <= 3]
        # Prefer medium or easy items with moderate question length for crisp display.
        candidates.sort(key=lambda r: (len(r["images"]), abs(len(r["question"]) - 120), r["sample_id"]))
        if not candidates:
            candidates = [r for r in test_rows if r["type"] == kind]
        chosen.append(candidates[0])

    width = 1600
    row_h = 250
    header_h = 84
    pad = 24
    height = header_h + len(chosen) * row_h + pad

    canvas = PILImage.new("RGB", (width, height), (250, 251, 253))
    draw = ImageDraw.Draw(canvas)

    font_title = _load_font(28, bold=True)
    font_sub = _load_font(16, bold=False)
    font_badge = _load_font(16, bold=True)
    font_body = _load_font(16, bold=False)
    font_small = _load_font(13, bold=False)

    draw.text((pad, 20), "Graph-to-Vision (MGVR) Benchmark Examples", fill=(18, 24, 38), font=font_title)
    draw.text(
        (pad, 54),
        "Representative test items across all five graph-group categories (2-3 input diagrams per question).",
        fill=(85, 95, 112),
        font=font_sub,
    )

    thumb_area_w = 880
    text_x = pad + thumb_area_w + 28
    text_w = width - text_x - pad

    for idx, row in enumerate(chosen):
        y0 = header_h + idx * row_h
        y1 = y0 + row_h - 14
        draw.rounded_rectangle(
            [pad, y0, width - pad, y1],
            radius=12,
            fill=(255, 255, 255),
            outline=(220, 226, 235),
            width=1,
        )

        imgs = row["images"][:3]
        n_imgs = len(imgs)
        gap = 12
        slot_w = (thumb_area_w - 24 - gap * (n_imgs - 1)) // n_imgs
        slot_h = (y1 - y0) - 24

        for j, rel in enumerate(imgs):
            tx = pad + 14 + j * (slot_w + gap)
            ty = y0 + 12
            draw.rounded_rectangle(
                [tx, ty, tx + slot_w, ty + slot_h],
                radius=8,
                fill=(246, 248, 251),
                outline=(226, 231, 238),
                width=1,
            )
            with PILImage.open(images_dir / rel) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB")
                rgb.thumbnail((slot_w - 10, slot_h - 10), PILImage.Resampling.LANCZOS)
                px = tx + (slot_w - rgb.width) // 2
                py = ty + (slot_h - rgb.height) // 2
                canvas.paste(rgb, (px, py))

        label = f"{TYPE_DISPLAY[row['type']]}  |  {row['difficulty'].title()}  |  {len(row['images'])} images"
        draw.text((text_x, y0 + 18), label, fill=(28, 78, 168), font=font_badge)

        q_all = textwrap.wrap(f"Q: {row['question']}", width=60)
        q_wrapped = q_all[:4]
        if len(q_all) > 4:
            q_wrapped[-1] = q_wrapped[-1].rstrip() + "..."
        a_all = textwrap.wrap(f"Ref: {row['reference']}", width=60)
        a_wrapped = a_all[:3]
        if len(a_all) > 3:
            a_wrapped[-1] = a_wrapped[-1].rstrip() + "..."

        cur_y = y0 + 50
        for line in q_wrapped:
            draw.text((text_x, cur_y), line, fill=(24, 30, 42), font=font_body)
            cur_y += 22
        cur_y += 8
        for line in a_wrapped:
            draw.text((text_x, cur_y), line, fill=(75, 85, 102), font=font_small)
            cur_y += 19

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG")


def export_parquet(splits: dict[str, list[dict]], images_dir: Path, out_data_dir: Path, train_shards: int) -> None:
    """Export train, validation, and test Parquet files with embedded Sequence(Image())."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from datasets import Features, Image, Sequence, Value

    features = Features(
        {
            "sample_id": Value("string"),
            "type": Value("string"),
            "cluster": Value("string"),
            "lineage_id": Value("string"),
            "difficulty": Value("string"),
            "question": Value("string"),
            "reference": Value("string"),
            "images": Sequence(Image()),
            "image_paths": Sequence(Value("string")),
        }
    )
    hf_meta = json.dumps({"info": {"features": features.to_dict()}}).encode("utf-8")
    pa_schema = features.arrow_schema.with_metadata({b"huggingface": hf_meta})
    out_data_dir.mkdir(parents=True, exist_ok=True)

    def write_split_parquet(rows: list[dict], out_path: Path) -> None:
        cols = {
            "sample_id": [r["sample_id"] for r in rows],
            "type": [r["type"] for r in rows],
            "cluster": [r["cluster"] for r in rows],
            "lineage_id": [r["lineage_id"] for r in rows],
            "difficulty": [r["difficulty"] for r in rows],
            "question": [r["question"] for r in rows],
            "reference": [r["reference"] for r in rows],
            "images": [
                [{"bytes": (images_dir / rel).read_bytes(), "path": rel} for rel in r["images"]]
                for r in rows
            ],
            "image_paths": [list(r["images"]) for r in rows],
        }
        table = pa.table(cols, schema=pa_schema)
        pq.write_table(table, str(out_path))

    train_rows = splits["train"]
    n = len(train_rows)
    for i in range(train_shards):
        start = (i * n) // train_shards
        end = ((i + 1) * n) // train_shards
        write_split_parquet(train_rows[start:end], out_data_dir / f"train-{i:05d}-of-{train_shards:05d}.parquet")

    write_split_parquet(splits["valid"], out_data_dir / "validation-00000-of-00001.parquet")
    write_split_parquet(splits["test"], out_data_dir / "test-00000-of-00001.parquet")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", required=True, help="Directory containing raw JSONL manifests")
    parser.add_argument("--image-root", required=True, help="Root directory of raw graph image folders")
    parser.add_argument("--lineage", required=True, help="Path to augmentation mapping JSON")
    parser.add_argument("--strip-prefix", action="append", required=True, help="Prefix to strip from raw image paths")
    parser.add_argument("--assets-dir", default="assets", help="Directory containing static PNG figures")
    parser.add_argument("--out", required=True, help="Output directory for staged HF release")
    parser.add_argument("--train-shards", type=int, default=3, help="Number of train Parquet shards")
    parser.add_argument("--no-parquet", action="store_true", help="Skip Parquet export")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    image_root = Path(args.image_root)
    out = Path(args.out)
    images_dir = out / "images"
    ann_dir = out / "annotations"

    raw_map = json.loads(Path(args.lineage).read_text("utf-8"))
    lmap = lineage_map(raw_map)

    test_file = raw_dir / ("test_300.jsonl" if (raw_dir / "test_300.jsonl").is_file() else "test.jsonl")
    split_files = {
        "train": raw_dir / "train.jsonl",
        "valid": raw_dir / "valid.jsonl",
        "test": test_file,
    }

    normalized_splits: dict[str, list[dict]] = {}
    all_orig_rels: list[str] = []
    for split, path in split_files.items():
        rows = [normalize(r, prefixes=args.strip_prefix, lineage=lmap) for r in read_jsonl(path)]
        normalized_splits[split] = rows
        for r in rows:
            all_orig_rels.extend(r["images"])

    orig_to_info = assign_clean_paths(all_orig_rels, image_root, raw_map)
    for src, target_rel, fmt in orig_to_info.values():
        export_clean_image(src, images_dir / target_rel, fmt)

    clean_splits: dict[str, list[dict]] = {}
    for split, rows in normalized_splits.items():
        updated = []
        for r in rows:
            item = dict(r)
            item["images"] = [orig_to_info[p][1] for p in r["images"]]
            updated.append(item)
        clean_splits[split] = updated
        write_jsonl(ann_dir / f"{split}.jsonl", updated)

    for split, rows in clean_splits.items():
        summary = validate(rows, root=images_dir)
        expected = EXPECTED_COUNTS[split]
        for key, val in expected.items():
            if summary[key] != val:
                raise AssertionError(f"{split} {key}: got {summary[key]}, expected {val}")

    audit = audit_splits(clean_splits)
    if not audit.get("disjoint"):
        raise AssertionError("Cross-split audit failed")

    assets_src = Path(args.assets_dir)
    assets_dst = out / "assets"
    assets_dst.mkdir(parents=True, exist_ok=True)
    for fig_name in ("benchmark_construction.png", "dataset_statistics.png"):
        fig_path = assets_src / fig_name
        if fig_path.is_file():
            shutil.copyfile(fig_path, assets_dst / fig_name)
    build_samples_figure(clean_splits["test"], images_dir, assets_dst / "dataset_samples.png")

    if not args.no_parquet:
        export_parquet(clean_splits, images_dir, out / "data", args.train_shards)

    print(
        json.dumps(
            {
                "unique_images": len(orig_to_info),
                "splits": {k: len(v) for k, v in clean_splits.items()},
                "disjoint": audit["disjoint"],
                "out": str(out),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
