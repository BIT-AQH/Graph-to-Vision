"""Cluster-atomic splits and cross-split validation."""
from collections import Counter, defaultdict
import random

from .records import (TYPES, DIFFICULTIES, cluster_id, image_path, normalize_type,
                      normalize_cluster, validate)
from graph2vision.utils.io import file_digest


def lineage_map(mapping):
    """Resolve transitive augmentation parents, reject cycles and normalize type aliases."""
    def canonical(key):
        kind, cluster = key.split("/", 1)
        return normalize_type(kind) + "/" + normalize_cluster(kind, cluster)
    parents = {canonical(k): canonical(v["source_cluster"] if isinstance(v, dict) else v)
               for k, v in mapping.items()}
    result = {}
    for key in parents:
        seen, cur = set(), key
        while cur in parents:
            if cur in seen:
                raise ValueError("Cycle in augmentation lineage")
            seen.add(cur)
            cur = parents[cur]
        result[key] = cur
    return result


def audit_splits(splits, root=None, hash_images=False):
    summaries = {name: validate(rows, root) for name, rows in splits.items()}
    seen = defaultdict(dict)
    hashes = {}
    for name, rows in splits.items():
        for row in rows:
            checks = {"sample": [row["sample_id"]], "cluster": [cluster_id(row)],
                      "lineage": [row["lineage_id"]], "question": [row["question"].strip()],
                      "image_path": row["images"]}
            if hash_images:
                if root is None:
                    raise ValueError("Content hashing requires data root")
                for p in row["images"]:
                    if p not in hashes:
                        hashes[p] = file_digest(image_path(root, p))
                checks["image_content"] = [hashes[p] for p in row["images"]]
            for kind, values in checks.items():
                for value in values:
                    if value in seen[kind] and seen[kind][value] != name:
                        raise ValueError(f"Cross-split {kind} overlap: {seen[kind][value]} / {name}")
                    seen[kind][value] = name
    return {"splits": summaries, "disjoint": True, "image_content_checked": hash_images}


def split_train_valid(rows, test, valid_counts=None, seed=2026):
    """New split recipe; frozen released splits take priority for paper reproduction."""
    validate(rows)
    validate(test)
    valid_counts = valid_counts or {t: (40 if t == "heterogeneous" else 20) for t in TYPES}
    excluded = {r["lineage_id"] for r in test}
    excluded_clusters = {cluster_id(r) for r in test}
    by_cluster = defaultdict(list)
    for r in rows:
        if r["lineage_id"] not in excluded and cluster_id(r) not in excluded_clusters:
            by_cluster[cluster_id(r)].append(r)
    lineages = Counter(next(iter(v))["lineage_id"] for v in by_cluster.values())
    rng = random.Random(seed)
    chosen = set()
    for kind, count in sorted(valid_counts.items()):
        candidates = sorted(k for k, v in by_cluster.items() if v[0]["type"] == kind
                            and lineages[v[0]["lineage_id"]] == 1
                            and v[0]["lineage_id"] == k
                            and sorted(r["difficulty"] for r in v) == sorted(DIFFICULTIES))
        if len(candidates) < count:
            raise ValueError(f"Insufficient eligible validation clusters for {kind}")
        rng.shuffle(candidates)
        chosen.update(candidates[:count])
    result = {"train": [], "valid": [], "test": test}
    for key, group in sorted(by_cluster.items()):
        result["valid" if key in chosen else "train"].extend(group)
    rng.shuffle(result["train"])
    rng.shuffle(result["valid"])
    audit_splits(result)
    return result
