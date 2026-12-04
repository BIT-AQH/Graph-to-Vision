import copy

import pytest

from graph2vision.datasets import audit_splits, image_path, lineage_map, normalize, relative_path, validate
from graph2vision.utils.io import write_jsonl


@pytest.mark.parametrize("path", ["/absolute.png", "../outside.png", "C:/private.png", "https://host/img.png",
                                  "nested/../../image.png", "a\\b.png", "./a.png", "a//b.png"])
def test_nonportable_paths_rejected(path):
    with pytest.raises(ValueError):
        relative_path(path)


def test_aliases_keep_distinct_cluster_namespaces(samples):
    rows, _ = samples
    a = normalize({**rows[0], "type": "heterogeneous_graph"})
    b = normalize({**rows[0], "type": "异构图"})
    assert a["type"] == b["type"] == "heterogeneous"
    assert a["sample_id"] != b["sample_id"]
    assert a["cluster"] != b["cluster"]


def test_migration_whitelists_fields(samples):
    rows, _ = samples
    r = normalize({**rows[0], "images": ["/source/data/image.png"], "private_metadata": "secret"},
                  prefixes=["/source/data"])
    assert r["images"] == ["image.png"]
    assert "private_metadata" not in r


def test_lineage_resolution_and_cycles():
    m = lineage_map({"异构图/c3": {"source_cluster": "异构图/c2"}, "异构图/c2": "异构图/c1"})
    assert m["heterogeneous/mixed-b--c3"] == "heterogeneous/mixed-b--c1"
    with pytest.raises(ValueError, match="Cycle"):
        lineage_map({"flowchart/a": "flowchart/b", "flowchart/b": "flowchart/a"})


def test_leakage_including_duplicate_content(samples):
    rows, root = samples
    a, b = copy.deepcopy(rows[:2])
    audit_splits({"train": [a], "test": [b]}, root, True)
    b["lineage_id"] = a["lineage_id"]
    with pytest.raises(ValueError, match="lineage"):
        audit_splits({"train": [a], "test": [b]})
    b["lineage_id"] = "flowchart/new"
    (root / b["images"][0]).write_bytes((root / a["images"][0]).read_bytes())
    with pytest.raises(ValueError, match="image_content"):
        audit_splits({"train": [a], "test": [b]}, root, True)


def test_symlinks_and_missing_images_fail(samples, tmp_path):
    rows, root = samples
    outside = root.parent / (root.name + "-outside.png")
    outside.write_bytes(b"x")
    (root / "escape.png").symlink_to(outside)
    with pytest.raises(ValueError, match="escapes"):
        image_path(root, "escape.png")
    (root / rows[0]["images"][0]).unlink()
    with pytest.raises(FileNotFoundError):
        validate(rows, root)


def test_no_clobber(tmp_path):
    p = tmp_path / "rows.jsonl"
    write_jsonl(p, [{"n": 1}])
    with pytest.raises(FileExistsError):
        write_jsonl(p, [{"n": 2}])
    assert '"n": 1' in p.read_text()
