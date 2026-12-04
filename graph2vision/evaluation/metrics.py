"""Item-level aggregation, paired analyses and explicit judge/round identity."""

from collections import defaultdict
import math

import numpy as np
from scipy import stats

from graph2vision.evaluation.judge import METRICS, parse_scores
from graph2vision.utils.io import digest, index_unique


def ci_half(values, *, normal=False):
    a = np.asarray(values, dtype=float)
    if len(a) < 2:
        return None
    factor = 1.96 if normal else stats.t.ppf(0.975, len(a)-1)
    return float(factor * a.std(ddof=1) / math.sqrt(len(a)))


def paired(before, after, *, normal_ci=False):
    a, b = np.asarray(before, dtype=float), np.asarray(after, dtype=float)
    if a.ndim != 1 or a.shape != b.shape or not len(a) or not np.isfinite([a, b]).all():
        raise ValueError("Paired analysis needs aligned, nonempty finite vectors")
    delta = b-a
    sd = delta.std(ddof=1) if len(delta) > 1 else None
    return {"n": len(a), "before": float(a.mean()), "after": float(b.mean()),
            "delta": float(delta.mean()), "delta_ci95_half": ci_half(delta, normal=normal_ci),
            "p_wilcoxon": float(stats.wilcoxon(delta, zero_method="wilcox").pvalue)
            if np.any(delta) else 1.0,
            "cohen_dz": float(delta.mean()/sd) if sd else None,
            "wins": int((delta > 0).sum()), "ties": int((delta == 0).sum()),
            "losses": int((delta < 0).sum())}


def holm(values):
    result, running, n = {}, 0.0, len(values)
    for i, (key, p) in enumerate(sorted(values.items(), key=lambda v: v[1])):
        running = max(running, min(1.0, (n-i)*p))
        result[key] = running
    return result


def identity(rows):
    if not rows:
        raise ValueError("Empty score set")
    index_unique(rows, "result_id")
    signatures, actual = set(), set()
    for row in rows:
        if row.get("status") != "ok":
            raise ValueError("Resolve failed rows before analysis; never impute failure scores")
        parse_scores(row["scores"])
        meta = row["run_metadata"]
        if meta["stage"] != "judge" or not meta["round_id"]:
            raise ValueError("Scores need explicit judge and round provenance")
        signatures.add(digest(meta))
        actual.add(row["actual_model"])
    if len(signatures) != 1 or len(actual) != 1:
        raise ValueError("Mixed judges, rubrics, settings, served models or rounds")
    return {**rows[0]["run_metadata"], "actual_model": next(iter(actual))}


def aggregate(rows):
    """Each item has weight one; require all enumerated variants for that item."""
    groups = defaultdict(list)
    for row in rows:
        item = row["item"]
        groups[(item.get("condition", "full"), item["sample_id"])].append(row)
    result = defaultdict(dict)
    for (condition, sid), group in groups.items():
        expected = {r["item"].get("variant_count", 1) for r in group}
        indices = [r["item"].get("variant_index", 0) for r in group]
        if len(expected) != 1 or set(indices) != set(range(next(iter(expected)))) or len(set(indices)) != len(group):
            raise ValueError("Incomplete or duplicate variants; item average would be biased")
        result[condition][sid] = {m: float(np.mean([r["scores"][m] for r in group]))
                                  for m in METRICS}
    return dict(result)


def summarize(rows):
    meta = identity(rows)
    by = aggregate(rows)
    subjects = {digest(r["subject"]): r["subject"] for r in rows}
    if len(subjects) != 1:
        raise ValueError("Use a separate summary for each subject model/configuration")
    slices = {}
    items = {r["item"]["sample_id"]: r["item"] for r in rows}
    for condition, scores in by.items():
        slices[condition] = {}
        for field in ("type", "difficulty", "image_count"):
            groups = defaultdict(list)
            for sid, values in scores.items():
                label = str(len(items[sid]["images"])) if field == "image_count" else items[sid][field]
                groups[label].append(values)
            slices[condition][field] = {label: {"n_items": len(vals), "metrics": {
                m: float(np.mean([v[m] for v in vals])) for m in METRICS}}
                for label, vals in sorted(groups.items())}
    return {"judge": meta, "subject": next(iter(subjects.values())), "slices": slices, "conditions": {
        cond: {"n_items": len(items), "metrics": {
            m: {"mean": float(np.mean([r[m] for r in items.values()])),
                "ci95_half": ci_half([r[m] for r in items.values()])} for m in METRICS}}
        for cond, items in sorted(by.items())}}


def leaderboard(models):
    """Compare subjects on the exact same full-image samples under one judge/round."""
    if not models:
        raise ValueError("No model result files")
    reference_identity, reference_ids, result = None, None, {}
    for label, rows in models.items():
        report = summarize(rows)
        scores = aggregate(rows)
        if set(scores) != {"full"}:
            raise ValueError("Main leaderboard accepts full-image results only")
        ids = set(scores["full"])
        if reference_identity is None:
            reference_identity, reference_ids = report["judge"], ids
        elif report["judge"] != reference_identity or ids != reference_ids:
            raise ValueError("Leaderboard requires identical judge provenance and sample sets")
        result[label] = {"subject": report["subject"], **report["conditions"]["full"],
                         "slices": report["slices"]["full"]}
    return {"judge": reference_identity, "models": result}


def ablation_contrasts(rows, contrasts=None):
    summary = summarize(rows)
    by = aggregate(rows)
    contrasts = contrasts or [("full", c) for c in sorted(by) if c != "full"]
    results = {}
    for before, after in contrasts:
        keys = sorted(set(by[before]) & set(by[after]))
        if not keys:
            raise ValueError("No shared items for contrast")
        label = before + " -> " + after
        if label in results:
            raise ValueError("Duplicate contrast")
        results[label] = {"before_only": len(set(by[before])-set(keys)),
                          "after_only": len(set(by[after])-set(keys)), "metrics": {
            m: paired([by[before][k][m] for k in keys], [by[after][k][m] for k in keys])
            for m in METRICS}}
    for m in METRICS:
        adjusted = holm({k: v["metrics"][m]["p_wilcoxon"] for k, v in results.items()})
        for k, p in adjusted.items():
            results[k]["metrics"][m]["p_holm"] = p
    return {**summary, "contrasts": results, "correction": "Holm within each dimension"}


def multiseed(baseline, seeds):
    if len(seeds) < 2:
        raise ValueError("At least two distinct training seeds are required")
    meta = identity(baseline)
    base = aggregate(baseline)
    if set(base) != {"full"}:
        raise ValueError("Fine-tuning baseline must use the full-image condition")
    base = base["full"]
    arrays, provenance = {}, set()
    for seed, rows in seeds.items():
        if identity(rows) != meta:
            raise ValueError("Fine-tuning comparisons require the same judge settings and round")
        scores = aggregate(rows)
        if set(scores) != {"full"} or set(scores["full"]) != set(base):
            raise ValueError("Baseline and every seed must contain exactly the same items")
        signature = digest(sorted((r["result_id"], digest(r.get("subject")), r.get("fingerprint"))
                                  for r in rows))
        if signature in provenance:
            raise ValueError("Repeated seed artifact; each seed needs distinct recorded provenance")
        provenance.add(signature)
        originals = {r["item"]["sample_id"]: r["item"] for r in baseline}
        for row in rows:
            before_item = originals[row["item"]["sample_id"]]
            if any(row["item"][f] != before_item[f] for f in ("question", "reference", "images")):
                raise ValueError("Paired seed manifests disagree on original sample content")
        arrays[seed] = scores["full"]
    keys = sorted(base)
    result = {"judge": meta, "seeds": list(seeds), "n_items": len(keys), "metrics": {},
              "correction": "none (submitted fine-tuning protocol)"}
    for m in METRICS:
        before = [base[k][m] for k in keys]
        seed_arrays = np.array([[a[k][m] for k in keys] for a in arrays.values()])
        means = seed_arrays.mean(axis=1)
        result["metrics"][m] = {
            **paired(before, seed_arrays.mean(axis=0), normal_ci=True),
            "per_seed_mean": dict(zip(seeds, map(float, means))),
            "seed_mean": float(means.mean()), "seed_sd": float(means.std(ddof=1)),
            "seed_ci95_half": ci_half(means),
            "per_seed_p": {seed: paired(before, arr)["p_wilcoxon"]
                           for seed, arr in zip(seeds, seed_arrays)}}
    return result


def agreement(human, automatic):
    """Human input: sample_id and scores; aggregate annotators before calling."""
    meta = identity(automatic)
    h = index_unique(human)
    a = aggregate(automatic)
    if set(a) != {"full"} or set(h) != set(a["full"]):
        raise ValueError("Agreement requires exactly matched full-condition sample IDs")
    a = a["full"]
    result = {"judge": meta, "n": len(h), "bias_definition": "automatic minus human", "metrics": {}}
    for m in METRICS:
        x = np.array([h[k]["scores"][m] for k in sorted(h)], dtype=float)
        y = np.array([a[k][m] for k in sorted(h)], dtype=float)
        if not np.isfinite(x).all() or np.any((x < 1) | (x > 5)):
            raise ValueError("Human ratings must be finite and within 1 to 5")
        ok = len(x) >= 2 and x.std() > 0 and y.std() > 0
        result["metrics"][m] = {"pearson": float(stats.pearsonr(x, y).statistic) if ok else None,
                                 "spearman": float(stats.spearmanr(x, y).statistic) if ok else None,
                                 "mae": float(np.abs(y-x).mean()), "bias": float((y-x).mean())}
    return result
