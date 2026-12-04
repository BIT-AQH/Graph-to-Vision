import importlib.util
import json
from pathlib import Path

from graph2vision.evaluation import generate as judging
from graph2vision.inference import generate as inference
from graph2vision.utils.io import write_jsonl
from test_execution import FakeProvider


def test_paper_entrypoints_run_the_complete_pipeline(samples, monkeypatch):
    rows, root = samples
    write_jsonl(root / "test.jsonl", rows)
    (root / "config.json").write_text("{}")
    monkeypatch.setattr(inference, "load_model", lambda config: FakeProvider())
    monkeypatch.setattr(judging, "load_model", lambda config: FakeProvider())
    assert inference.main([
        "--data", str(root / "test.jsonl"), "--config", str(root / "config.json"),
        "--output", str(root / "answers.jsonl"), "--data-root", str(root),
    ]) == 0
    assert judging.main([
        "--answers", str(root / "answers.jsonl"), "--data", str(root / "test.jsonl"),
        "--config", str(root / "config.json"), "--output", str(root / "scores.jsonl"),
        "--round-id", "test-round", "--data-root", str(root),
    ]) == 0
    path = Path(__file__).resolve().parents[1] / "show_results.py"
    spec = importlib.util.spec_from_file_location("show_results", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.main(["--input", str(root / "scores.jsonl"), "--output", str(root / "summary.json"),
                        "--markdown", str(root / "summary.md")]) == 0
    report = json.loads((root / "summary.json").read_text())
    assert report["conditions"]["full"]["n_items"] == len(rows)
    assert "synthetic-only" in (root / "summary.md").read_text()
