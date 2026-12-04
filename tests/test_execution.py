import json

import pytest
from PIL import Image

from graph2vision.construction.ablations import make_variants
from graph2vision.utils.io import read_jsonl
from graph2vision.models.base import ModelResponse
from graph2vision.inference.runner import run
from graph2vision.training.swift import import_swift, swift_data, training_command


class FakeProvider:
    public_config = {"backend": "offline-test", "model": "synthetic-only"}

    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail

    def complete(self, prompt, images, *, schema=None, system=None):
        self.calls.append((prompt, images, schema, system))
        if self.fail:
            raise RuntimeError("private exception contents must not be persisted")
        return ModelResponse(json.dumps({"gpa": 3, "ira": 4, "rcc": 2}) if schema else "synthetic answer",
                          "synthetic-only", "stop")


def test_resume_identity_and_judge_full_context(samples):
    rows, root = samples
    variants = make_variants(rows[:1], conditions=["keep1"])
    provider = FakeProvider()
    p, j = root / "pred.jsonl", root / "judge.jsonl"
    assert run(variants, root, provider, p)["ok"] == 3
    assert all(len(images) == 1 for _, images, _, _ in provider.calls)
    run(variants, root, provider, p)
    assert len(provider.calls) == 3
    judge = FakeProvider()
    run(read_jsonl(p), root, judge, j, references=rows[:1], round_id="test-round")
    assert all(len(images) == 3 for _, images, _, _ in judge.calls)
    Image.new("RGB", (16, 16), "red").save(root / rows[0]["images"][0])
    with pytest.raises(ValueError, match="fingerprint"):
        run(variants, root, provider, p)


def test_missing_image_preflight_makes_no_network_calls(samples):
    rows, root = samples
    (root / rows[-1]["images"][-1]).unlink()
    provider = FakeProvider()
    with pytest.raises(FileNotFoundError):
        run(rows, root, provider, root / "results.jsonl")
    assert not provider.calls


def test_errors_never_become_answers_and_retry_is_explicit(samples):
    rows, root = samples
    p = root / "results.jsonl"
    report = run(rows[:1], root, FakeProvider(fail=True), p)
    assert report["errors"] == 1
    bad = read_jsonl(p)[0]
    assert "prediction" not in bad and "private exception" not in p.read_text()
    provider = FakeProvider()
    run(rows[:1], root, provider, p)
    assert not provider.calls
    assert run(rows[:1], root, provider, p, retry_errors=True)["ok"] == 1


def test_swift_output_is_joined_by_content_not_order(samples):
    rows, root = samples
    swift = swift_data(rows[:2], root, inference=True)
    raw = [{**r, "response": "answer"} for r in reversed(swift)]
    output = import_swift(raw, rows[:2], root, model="toy", variant="seed42")
    assert output[0]["item"]["sample_id"] == rows[1]["sample_id"]
    with pytest.raises(ValueError, match="complete"):
        import_swift(raw[:1], rows[:2], root, model="toy", variant="seed42")


def test_training_plan_matches_paper(tmp_path):
    cmd = training_command("InternVL2-1B", "model", "train.jsonl", "valid.jsonl", tmp_path, seed=43)
    opts = dict(zip(cmd[2::2], cmd[3::2]))
    assert opts["--seed"] == opts["--data_seed"] == "43"
    assert opts["--max_length"] == "16384"
    assert opts["--lora_rank"] == "8" and opts["--lora_alpha"] == "32"
    assert opts["--learning_rate"] == "0.0002"
