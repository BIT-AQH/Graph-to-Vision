"""Canonical records, explicit path normalization and split leakage checks."""

from collections import Counter
from pathlib import Path, PurePosixPath, PureWindowsPath

from graph2vision.utils.io import digest, index_unique

TYPES = ("knowledge_graph", "flowchart", "mindmap", "routemap", "heterogeneous")
DIFFICULTIES = ("easy", "medium", "difficult")
ALIASES = {"knowledge graph": "knowledge_graph", "route map": "routemap",
           "heterogeneous_graph": "heterogeneous", "异构图": "heterogeneous"}


def relative_path(value):
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError("Image paths must be nonempty POSIX relative paths")
    p = PurePosixPath(value)
    if p.is_absolute() or PureWindowsPath(value).drive or ".." in p.parts or ":" in value:
        raise ValueError("Absolute paths, URLs and parent traversal are forbidden in manifests")
    if value != p.as_posix() or value == ".":
        raise ValueError("Use canonical relative image paths")
    return value


def image_path(root, value):
    root = Path(root).resolve()
    path = (root / relative_path(value)).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Image symlink escapes data root")
    if not path.is_file():
        raise FileNotFoundError("A manifest image is missing under the configured data root")
    return path


def normalize_type(value):
    value = ALIASES.get(value, value)
    if value not in TYPES:
        raise ValueError("Unknown graph type")
    return value


def cluster_id(row):
    return f"{row['type']}/{row['cluster']}"


def normalize_cluster(kind, cluster):
    # The two heterogeneous collections reuse cluster numbers.
    prefix = {"heterogeneous_graph": "mixed-a--", "异构图": "mixed-b--"}.get(kind, "")
    return prefix + str(cluster)


def normalize(row, prefixes=(), lineage=None):
    """Whitelist benchmark fields; never propagate provider keys or machine metadata."""
    graph_type = normalize_type(row["type"])
    cluster = normalize_cluster(row["type"], row["cluster"])
    question = row["question"]
    reference = row.get("reference", row.get("answer", ""))
    difficulty = {"hard": "difficult", "moderate": "medium"}.get(
        row.get("difficulty"), row.get("difficulty"))
    images = []
    for original in row["images"]:
        value = original.replace("\\", "/")
        for prefix in sorted(prefixes, key=len, reverse=True):
            prefix = prefix.replace("\\", "/").rstrip("/") + "/"
            if value.startswith(prefix):
                value = value[len(prefix):]
                break
        images.append(relative_path(value))
    result = dict(sample_id=digest([graph_type, cluster, question])[:24], type=graph_type,
                  cluster=cluster, question=question, reference=reference,
                  difficulty=difficulty, images=images)
    key = cluster_id(result)
    result["lineage_id"] = (lineage or {}).get(key, row.get("lineage_id", key))
    if "image_types" in row:
        result["image_types"] = [normalize_type(t) for t in row["image_types"]]
    validate_sample(result)
    return result


def validate_sample(row):
    for key in ("sample_id", "cluster", "question", "reference", "lineage_id"):
        if not isinstance(row.get(key), str) or not row[key].strip():
            raise ValueError(f"Missing or empty {key}")
    if any(c in row['cluster'] for c in "/\\"):
        raise ValueError("Cluster must be a local identifier")
    if row.get("type") not in TYPES or row.get("difficulty") not in DIFFICULTIES:
        raise ValueError("Noncanonical type or difficulty")
    imgs = row.get("images")
    if not isinstance(imgs, list) or not imgs or len(set(imgs)) != len(imgs):
        raise ValueError("Images must be a nonempty list without duplicates")
    for path in imgs:
        relative_path(path)
    if "image_types" in row:
        if len(row["image_types"]) != len(imgs) or any(t not in TYPES for t in row["image_types"]):
            raise ValueError("image_types must align with the ordered image list")


def validate(rows, root=None):
    if not rows:
        raise ValueError("Empty manifest")
    index_unique(rows)
    for row in rows:
        validate_sample(row)
        if root is not None:
            for path in row["images"]:
                image_path(root, path)
    return {"items": len(rows), "clusters": len({cluster_id(r) for r in rows}),
            "images": len({p for r in rows for p in r["images"]}),
            "types": dict(Counter(r["type"] for r in rows)),
            "difficulty": dict(Counter(r["difficulty"] for r in rows))}
