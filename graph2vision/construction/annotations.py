"""Candidate generation and graph-text extraction. Human review remains a separate step."""

from importlib.resources import files
import json
from pathlib import Path

from graph2vision.datasets import DIFFICULTIES, cluster_id, image_path
from graph2vision.utils.io import digest, file_digest, write_json
from graph2vision.inference.runner import output_lock


def author(records, root, provider, output, *, task, test_manifest=None):
    """Persist every completed request; resumptions bind both image content and prompt."""
    prompts = files("graph2vision").joinpath("prompts")
    if task not in {"qa", "ocr", "structured", "labels"}:
        raise ValueError("Unknown authoring task")
    excluded = {r["lineage_id"] for r in test_manifest or []}
    excluded_clusters = {cluster_id(r) for r in test_manifest or []}
    jobs = {}
    for record in records:
        if task == "qa":
            # Require an explicit test set, even an explicitly supplied empty set for a new dataset.
            if test_manifest is None:
                raise ValueError("QA authoring requires an explicit frozen test manifest")
            if record["lineage_id"] in excluded or cluster_id(record) in excluded_clusters:
                raise ValueError("QA augmentation must not use test clusters or their lineage")
            key, imgs = cluster_id(record), record["images"]
            prompt = prompts.joinpath("qa_candidates.txt").read_text("utf-8").format(
                previous_qa=json.dumps(record.get("previous_qa", []), ensure_ascii=False))
            if key in jobs:
                raise ValueError("Supply one QA job per cluster")
            jobs[key] = (record, imgs, prompt)
        else:
            prompt = prompts.joinpath(f"{task}.txt").read_text("utf-8")
            for path in record["images"]:
                jobs[path] = (None, [path], prompt)
    # Preflight all image access before paying for any requests.
    for _, imgs, _ in jobs.values():
        for path in imgs:
            image_path(root, path)
    with output_lock(output):
        result = json.loads(Path(output).read_text()) if Path(output).exists() else {}
        if set(result) - set(jobs):
            raise ValueError("Existing authoring output belongs to different input jobs")
        plans = []
        for key, (record, imgs, prompt) in jobs.items():
            paths = [image_path(root, p) for p in imgs]
            fingerprint = digest([prompt, record, provider.public_config, [file_digest(p) for p in paths]])
            if key in result and result[key]["fingerprint"] != fingerprint:
                raise ValueError("Authoring resume fingerprint mismatch")
            plans.append((key, record, prompt, paths, fingerprint))
        for key, record, prompt, paths, fingerprint in plans:
            if key in result:
                continue
            try:
                response = provider.complete(prompt, paths)
            except Exception as exc:
                raise RuntimeError(f"Authoring request failed ({type(exc).__name__}); completed jobs are saved") from None
            if task == "qa":
                obj = json.loads(response.text)
                questions = obj["questions"]
                if sorted(q["difficulty"] for q in questions) != sorted(DIFFICULTIES):
                    raise ValueError("Expected exactly one QA pair at each difficulty")
                for q in questions:
                    if not q["question"].strip() or not q["answer"].strip():
                        raise ValueError("Empty candidate question or answer")
                value = {"questions": questions, "lineage_id": record["lineage_id"],
                         "images": record["images"], "review_status": "pending"}
            elif task == "labels":
                value = json.loads(response.text)
                if not isinstance(value.get("labels"), list) or not value["labels"]:
                    raise ValueError("Missing extracted node/edge labels")
            else:
                value = {task: response.text}
            result[key] = {**value, "fingerprint": fingerprint, "actual_model": response.model,
                           "provider": provider.public_config}
            write_json(output, result, overwrite=True)
    return {"completed": len(result), "task": task}
