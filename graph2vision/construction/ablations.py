"""Subject-only manipulations with exhaustive variants and immutable judge context."""

from collections import defaultdict
import itertools
from pathlib import PurePosixPath
import random

from graph2vision.datasets import cluster_id, normalize_type, validate
from graph2vision.utils.io import digest


def image_types(item):
    if "image_types" in item:
        return item["image_types"]
    if item["type"] != "heterogeneous":
        return [item["type"]] * len(item["images"])
    result = []
    for path in item["images"]:
        tokens = [*PurePosixPath(path).parts[:-1], PurePosixPath(path).stem]
        kinds = set()
        for token in tokens:
            try:
                kind = normalize_type(token)
                if kind != "heterogeneous":
                    kinds.add(kind)
            except ValueError:
                pass
        if len(kinds) != 1:
            raise ValueError("Heterogeneous rows need explicit image_types when paths are ambiguous")
        result.append(kinds.pop())
    return result


def make_variants(rows, *, conditions=("full", "keep1", "remove", "replace", "pad4", "pad6",
                                       "noimg"), pool=None, graph_text=None, seed=42,
                  max_text_chars=9000, type_scope="group"):
    validate(rows)
    allowed = {"full", "keep1", "remove", "replace", "pad4", "pad6", "pad4_shuf", "pad6_shuf",
               "swap_all", "noimg", "text_ocr", "text_struct", "text_gt", "img_text_struct"}
    if set(conditions) - allowed:
        raise ValueError("Unknown ablation condition")
    if type_scope not in {"group", "image"}:
        raise ValueError("Distractor type scope must be group or image")

    def kinds_for(item):
        return image_types(item) if type_scope == "image" else [item["type"]] * len(item["images"])
    needs_pool = any(c in conditions for c in {"replace", "swap_all", "pad4", "pad6",
                                              "pad4_shuf", "pad6_shuf"})
    by_type = defaultdict(lambda: defaultdict(set))
    if needs_pool:
        for r in pool if pool is not None else rows:
            for path, kind in zip(r["images"], kinds_for(r)):
                by_type[kind][(cluster_id(r), r["lineage_id"])].add(path)

    def distractors(item, kinds):
        rng = random.Random(f"{seed}|distract|{item['sample_id']}")
        used_clusters, used_images, found = set(), set(item["images"]), []
        for kind in kinds:
            candidates = sorted(k for k in by_type[kind]
                                if k[0] != cluster_id(item) and k[1] != item["lineage_id"]
                                and k not in used_clusters
                                and by_type[kind][k] - used_images)
            if not candidates:
                raise ValueError("Insufficient same-type distractors from distinct foreign clusters")
            group = rng.choice(candidates)
            path = rng.choice(sorted(by_type[kind][group] - used_images))
            found.append(path)
            used_clusters.add(group)
            used_images.add(path)
        return found

    out = []
    for item in rows:
        k, q = len(item["images"]), item["question"]

        def emit(condition, imgs, *, idx=0, count=1, relevant=None, prompt=q, **extra):
            out.append({**item, "variant_id": digest([item["sample_id"], condition, idx])[:32],
                        "condition": condition, "variant_index": idx, "variant_count": count,
                        "images_given": list(imgs), "prompt": prompt,
                        "n_relevant": len(imgs) if relevant is None else relevant,
                        "n_given": len(imgs), "k": k, "construction_seed": seed,
                        "distractor_type_scope": type_scope, **extra})

        if "full" in conditions:
            emit("full", item["images"])
        if "noimg" in conditions:
            emit("noimg", [], relevant=0)
        if "keep1" in conditions:
            for i, path in enumerate(item["images"]):
                emit("keep1", [path], idx=i, count=k, kept_positions=[i])
        if "remove" in conditions:
            for m in range(1, k):
                subsets = list(itertools.combinations(range(k), m))
                for i, subset in enumerate(subsets):
                    emit(f"remove{m}", [p for j, p in enumerate(item["images"]) if j not in subset],
                         idx=i, count=len(subsets), removed_positions=list(subset))
        if "replace" in conditions or "swap_all" in conditions:
            replacements = distractors(item, kinds_for(item))
            if "replace" in conditions:
                for m in range(1, k):
                    subsets = list(itertools.combinations(range(k), m))
                    for i, subset in enumerate(subsets):
                        emit(f"replace{m}", [replacements[j] if j in subset else p
                                             for j, p in enumerate(item["images"])],
                             idx=i, count=len(subsets), relevant=k-m,
                             replaced_positions=list(subset))
            if "swap_all" in conditions:
                emit("swap_all", replacements, relevant=0)
        for target in (4, 6):
            names = [c for c in (f"pad{target}", f"pad{target}_shuf") if c in conditions]
            if not names or k >= target:
                continue
            kinds = kinds_for(item)
            extras = distractors(item, [kinds[i % k] for i in range(target-k)])
            pairs = [(p, True) for p in item["images"]] + [(p, False) for p in extras]
            for name in names:
                ordered = list(pairs)
                if name.endswith("_shuf"):
                    random.Random(f"{seed}|order|{item['sample_id']}|{target}").shuffle(ordered)
                emit(name, [p for p, _ in ordered], relevant=k,
                     relevant_positions=[i for i, (_, yes) in enumerate(ordered) if yes])
        for condition in ("text_gt", "text_ocr", "text_struct", "img_text_struct"):
            if condition not in conditions:
                continue
            mode = {"text_gt": "labels", "text_ocr": "ocr"}.get(condition, "structured")
            blocks, clipped = [], []
            for i, path in enumerate(item["images"]):
                value = (graph_text or {}).get(path, {}).get(mode)
                if isinstance(value, list):
                    value = "\n".join(f"- {v}" for v in value)
                if not isinstance(value, str) or not value.strip():
                    raise ValueError("Requested text baseline has missing graph text")
                clipped.append(len(value) > max_text_chars)
                blocks.append(f"--- Graph {i+1} ---\n{value[:max_text_chars]}")
            text = "\n\n".join(blocks) + "\n\n" + q
            emit(condition, item["images"] if condition == "img_text_struct" else [],
                 relevant=k, prompt=text, text_clipped=clipped, max_text_chars=max_text_chars)
    return out
