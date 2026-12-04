import pytest

from graph2vision.construction import group_graphs
from graph2vision.datasets import normalize, split_train_valid
from graph2vision.evaluation.metrics import multiseed


def test_heterogeneous_nearest_and_connected_lineage():
    records = [{"image": "mind.png", "type": "mindmap", "embeddings": [[1, 0]]},
               {"image": "flow.png", "type": "flowchart", "embeddings": [[1, 0]]},
               {"image": "graph.png", "type": "knowledge_graph", "embeddings": [[0, 1]]},
               {"image": "mind2.png", "type": "mindmap", "embeddings": [[0, 1]]}]
    groups = group_graphs(records, group_kind="heterogeneous", anchor_type="mindmap")
    assert len(groups) == 2
    assert all(len(g["images"]) == 3 and g["type"] == "heterogeneous" for g in groups)
    assert groups[0]["lineage_id"] == groups[1]["lineage_id"]
    assert set(groups[0]["image_types"]) == {"mindmap", "knowledge_graph", "flowchart"}


def test_split_respects_test_lineage_and_triplets():
    def row(cluster, difficulty, lineage=None):
        return normalize({"type": "flowchart", "cluster": cluster, "difficulty": difficulty,
                          "question": f"{cluster}-{difficulty}", "reference": "A",
                          "images": [f"{cluster}.png"], "lineage_id": lineage or f"flowchart/{cluster}"})
    test = [row("test", "easy")]
    pool = [row(c, d) for c in ("a", "b", "c") for d in ("easy", "medium", "difficult")]
    pool += [row("test-copy", "easy", "flowchart/test")]
    splits = split_train_valid(pool, test, {"flowchart": 1})
    assert len(splits["valid"]) == 3 and len(splits["train"]) == 6
    assert all(r["cluster"] != "test-copy" for r in splits["train"])


def test_same_seed_file_cannot_count_as_independent_runs(samples):
    from test_protocol import scored
    rows, _ = samples
    baseline = scored(rows[:3], [1, 2, 3])
    after = scored(rows[:3], [2, 3, 4], seed=42)
    with pytest.raises(ValueError, match="Repeated seed"):
        multiseed(baseline, {"42": after, "43": after})
