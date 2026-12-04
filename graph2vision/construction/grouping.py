"""Graph construction primitives; regenerated groups are not frozen benchmark splits."""


import numpy as np


def _matrix(value):
    x = np.asarray(value, dtype=float)
    if x.ndim != 2 or not all(x.shape) or not np.isfinite(x).all():
        raise ValueError("Embeddings must be a nonempty finite [elements, hidden] matrix")
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if (norms == 0).any():
        raise ValueError("Zero embeddings have undefined cosine similarity")
    return x / norms


def bimaxsim(a, b):
    """Mean of both directed mean-max cosine similarities (supplement Eq. 5)."""
    a, b = _matrix(a), _matrix(b)
    if a.shape[1] != b.shape[1]:
        raise ValueError("Embedding dimensions disagree")
    cosine = np.clip(a @ b.T, -1, 1)
    return float((cosine.max(axis=1).mean() + cosine.max(axis=0).mean()) / 2)


def encode_labels(records, model_name="bert-base-uncased", *, allow_download=False):
    """Final BERT layer, mean WordPieces per element including special tokens.

    Retain one vector per graph element for BiMaxSim. Inference mode disables dropout.
    """
    import torch
    from transformers import AutoModel, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=not allow_download)
    model = AutoModel.from_pretrained(model_name, local_files_only=not allow_download).eval()
    output = []
    for record in records:
        labels = record["labels"]
        if not labels or any(not isinstance(s, str) or not s.strip() for s in labels):
            raise ValueError("Each graph needs nonempty node/edge label strings")
        vectors = []
        for label in labels:
            tokens = tokenizer(label, return_tensors="pt", truncation=False)
            if tokens["input_ids"].shape[1] > model.config.max_position_embeddings:
                raise ValueError("Element exceeds BERT context; do not silently truncate")
            with torch.inference_mode():
                vector = model(**tokens).last_hidden_state.mean(dim=1)[0].tolist()
            vectors.append(vector)
        output.append({**record, "embeddings": vectors, "encoder": model_name,
                       "pooling": "last-layer-mean-wordpieces-per-element-with-special-tokens"})
    return output


def group_graphs(records, *, neighbors=1, group_kind="homogeneous", anchor_type=None):
    """CIGG groups ranked by bidirectional element MaxSim."""
    from graph2vision.utils.io import index_unique
    from graph2vision.datasets import normalize_type, relative_path
    index_unique(records, "image")
    records = sorted(records, key=lambda r: r["image"])
    for r in records:
        relative_path(r["image"])
        if normalize_type(r["type"]) not in {"flowchart", "mindmap", "knowledge_graph"}:
            raise ValueError("CIGG accepts individual diagram types; route maps use cropping")
        _matrix(r["embeddings"])
    if not 1 <= neighbors < len(records):
        raise ValueError("Specify a feasible number of neighbors")
    groups, seen = [], set()
    if group_kind not in {"homogeneous", "heterogeneous"}:
        raise ValueError("Unknown group kind")
    anchors = [r for r in records if anchor_type is None or r["type"] == anchor_type]
    if not anchors:
        raise ValueError("No anchor graphs")
    for anchor in anchors:
        target_types = sorted({r["type"] for r in records} - {anchor["type"]}) if group_kind == "heterogeneous" else [anchor["type"]]
        if not target_types:
            raise ValueError("Heterogeneous grouping needs at least two graph types")
        scores = []
        for kind in target_types:
            ranked = sorted(((bimaxsim(anchor["embeddings"], candidate["embeddings"]), candidate["image"])
                             for candidate in records if candidate["image"] != anchor["image"]
                             and candidate["type"] == kind), key=lambda p: (-p[0], p[1]))
            if len(ranked) < neighbors:
                raise ValueError("Insufficient same-type candidates")
            scores.extend(ranked[:neighbors])
        images = [anchor["image"]] + [path for _, path in scores]
        key = tuple(sorted(images))
        if key in seen:
            continue
        seen.add(key)
        groups.append({"cluster": f"group{len(groups):04d}", "method": "bimaxsim",
                       "group_kind": group_kind, "anchor_type": anchor["type"],
                       "type": "heterogeneous" if group_kind == "heterogeneous" else anchor["type"],
                       "images": images,
                       "similarities": [s for s, _ in scores]})
    return _group_lineages(groups, records)


def _group_lineages(groups, records):
    """Any groups sharing an image belong to one transitive split-atomic component."""
    from graph2vision.utils.io import digest
    parent = {r["image"]: r["image"] for r in records}
    kinds = {r["image"]: r["type"] for r in records}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for group in groups:
        if not group["images"]:
            raise ValueError("Empty graph group")
        for image in group["images"][1:]:
            parent[find(image)] = find(group["images"][0])
    components = {}
    for image in parent:
        components.setdefault(find(image), []).append(image)
    counts = {}
    for group in groups:
        key = find(group["images"][0])
        counts[key] = counts.get(key, 0) + 1
    for group in groups:
        key = find(group["images"][0])
        members = sorted(components[key])
        group["lineage_id"] = (group["type"] + "/" + group["cluster"] if counts[key] == 1
                               else "component-" + digest(members)[:24])
        group["image_types"] = [kinds[p] for p in group["images"]]
    return groups
