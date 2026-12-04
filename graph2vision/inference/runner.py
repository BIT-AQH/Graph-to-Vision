"""Resumable inference/judging; no monkey patches, silent image skips or error-as-answer."""

from contextlib import contextmanager
from pathlib import Path
import os

from graph2vision.datasets import image_path, validate, validate_sample
from graph2vision.evaluation.judge import SCORE_SCHEMA, judge_prompt, parse_scores
from graph2vision.utils.io import digest, file_digest, index_unique, read_jsonl, write_jsonl


@contextmanager
def output_lock(path):
    """Local/NFS create-exclusive lock. Remove stale .lock only after checking the writer."""
    lock = Path(str(path) + ".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        os.close(fd)
        yield
    finally:
        lock.unlink()


def result_id(row):
    return row.get("variant_id", row["sample_id"])


def run(rows, root, provider, output, *, references=None, round_id=None, retry_errors=False):
    """Input variants retain full images; only inference uses images_given/prompt.

    For judging, references is an independent canonical manifest, joined by sample_id.
    Every requested image is checked before the first network request. A resume refuses
    changed prompts/configuration/data/images, including failed records.
    """
    if not rows:
        raise ValueError("No input rows")
    judging = references is not None
    if judging and not round_id:
        raise ValueError("Judging requires an explicit round ID")
    refs = index_unique(references) if judging else None
    if judging:
        validate(references, root)
    records, plans, hashes = {}, [], {}
    for row in rows:
        if judging:
            if row.get("status") != "ok":
                raise ValueError("Failed inference rows must be resolved before judging")
            item = row["item"]
            original = refs[item["sample_id"]]
            for field in ("question", "reference", "images", "cluster", "type", "lineage_id"):
                if item[field] != original[field]:
                    raise ValueError("Prediction and reference manifest disagree")
            prompt = judge_prompt(original, row["prediction"])
            images = original["images"]
        else:
            item = row
            validate_sample(item)
            prompt = item.get("prompt", item["question"])
            images = item.get("images_given", item["images"])
        rid = result_id(item)
        if rid in records:
            raise ValueError("Duplicate result ID")
        records[rid] = None
        paths = [image_path(root, p) for p in images]
        # Include original images too: the reference context is part of run identity.
        for p in set(images + item["images"]):
            if p not in hashes:
                hashes[p] = file_digest(image_path(root, p))
        metadata = {"stage": "judge" if judging else "infer", "provider": provider.public_config,
                    "round_id": round_id, "rubric": "judge_v1" if judging else None}
        fp = digest({"item": item, "prompt": prompt, "metadata": metadata,
                     "subject": row.get("run_metadata") if judging else None,
                     "images": {p: hashes[p] for p in images + item["images"]}})
        plans.append((rid, row, item, prompt, paths, metadata, fp))
    output = Path(output)
    with output_lock(output):
        existing = index_unique(read_jsonl(output), "result_id") if output.exists() else {}
        if set(existing) - set(records):
            raise ValueError("Output contains results outside this input manifest")
        for rid, _, _, _, _, _, fp in plans:
            if rid in existing and existing[rid]["fingerprint"] != fp:
                raise ValueError("Resume fingerprint mismatch; select a new output file")
        for rid, row, item, prompt, paths, metadata, fp in plans:
            if rid in existing and (existing[rid]["status"] == "ok" or not retry_errors):
                continue
            out = {"result_id": rid, "item": item, "run_metadata": metadata, "fingerprint": fp}
            try:
                answer = provider.complete(prompt, paths, schema=SCORE_SCHEMA if judging else None,
                                           system="Extract the structured score." if judging else None)
                out.update(status="ok", actual_model=answer.model, finish_reason=answer.finish_reason)
                if judging:
                    out["scores"] = parse_scores(answer.text)
                    out["prediction"] = row["prediction"]
                    out["subject"] = row["run_metadata"]["provider"]
                else:
                    out["prediction"] = answer.text
            except Exception as exc:
                # Vendor exceptions can contain keys, URLs and request payloads.
                out.update(status="error", error_type=type(exc).__name__)
            existing[rid] = out
            write_jsonl(output, [existing[p[0]] for p in plans if p[0] in existing], overwrite=True)
        return {"total": len(plans), "ok": sum(r["status"] == "ok" for r in existing.values()),
                "errors": sum(r["status"] != "ok" for r in existing.values())}
