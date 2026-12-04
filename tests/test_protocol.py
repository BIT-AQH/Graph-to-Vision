from collections import Counter
import copy
import json

import pytest

from graph2vision.construction.ablations import make_variants
from graph2vision.construction import bimaxsim, crop_boxes, crop_map
from graph2vision.evaluation.judge import judge_prompt, parse_scores
from graph2vision.evaluation.metrics import aggregate, holm, multiseed, paired


def test_bimaxsim_matches_hand_computation():
    a = [[1, 0], [0, 1]]
    b = [[1, 0]]
    assert bimaxsim(a, b) == pytest.approx(.75)
    assert bimaxsim(b, a) == pytest.approx(.75)
    with pytest.raises(ValueError):
        bimaxsim([[0, 0]], b)


def test_crop_overlap_and_source_preserved(samples):
    rows, root = samples
    boxes = crop_boxes(100, 100, "diagonal", .25)
    a, b = boxes
    overlap = (a[2]-b[0])*(a[3]-b[1])
    assert overlap/10000 == .25
    for mode in ("horizontal", "vertical", "four-corner"):
        assert all(0 <= x <= 100 for b in crop_boxes(100, 100, mode) for x in b)
    source = root / rows[0]["images"][0]
    before = source.read_bytes()
    crop_map(source, root / "crops")
    assert source.read_bytes() == before


def test_exhaustive_variants_and_nested_same_type_distractors(samples):
    rows, _ = samples
    variants = make_variants(rows[:1], pool=rows, conditions=["full", "keep1", "remove", "replace", "pad6", "noimg"])
    assert Counter(v["condition"] for v in variants) == {
        "full": 1, "keep1": 3, "remove1": 3, "remove2": 3,
        "replace1": 3, "replace2": 3, "pad6": 1, "noimg": 1}
    for v in variants:
        assert v["question"] == rows[0]["question"]
        assert v["images"] == rows[0]["images"]
        assert v["prompt"] == rows[0]["question"]
    replacement = {}
    for v in variants:
        for pos in v.get("replaced_positions", []):
            p = v["images_given"][pos]
            assert p not in rows[0]["images"]
            assert replacement.setdefault(pos, p) == p
    shuffled_pool = list(reversed(rows))
    assert variants == make_variants(rows[:1], pool=shuffled_pool,
                                     conditions=["full", "keep1", "remove", "replace", "pad6", "noimg"])


@pytest.mark.parametrize("value", [{"gpa": 0, "ira": 2, "rcc": 2}, {"gpa": True, "ira": 2, "rcc": 2},
                                    {"gpa": 2.0, "ira": 2, "rcc": 2}, {"gpa": 2, "ira": 2},
                                    {"gpa": 2, "ira": 2, "rcc": 2, "extra": 1}])
def test_invalid_scores_rejected(value):
    with pytest.raises(ValueError):
        parse_scores(value)


def test_rubric_interpolation_does_not_reinterpret_content(samples):
    item = {**samples[0][0], "question": "@@STANDARD_ANS@@"}
    prompt = judge_prompt(item, "answer")
    assert "Question: @@STANDARD_ANS@@" in prompt
    assert "Reference answer: A" in prompt
    assert parse_scores(json.dumps({"gpa": 1, "ira": 5, "rcc": 3}))["ira"] == 5


def test_holm_and_ties():
    assert holm({"a": .01, "b": .04, "c": .03}) == {"a": .03, "c": .06, "b": .06}
    p = paired([1, 2, 3], [1, 2, 3])
    assert p["p_wilcoxon"] == 1 and p["ties"] == 3 and p["delta"] == 0
    with pytest.raises(ValueError):
        paired([], [])


def scored(samples, values, *, seed=None):
    return [{"result_id": r["sample_id"], "item": r, "status": "ok", "actual_model": "test-judge",
             "subject": {"model": "toy", "seed": seed},
             "scores": {m: value for m in ("gpa", "ira", "rcc")},
             "run_metadata": {"stage": "judge", "round_id": "test-round", "rubric": "judge_v1",
                              "provider": {"model": "test-judge"}}}
            for r, value in zip(samples, values)]


def test_seed_statistics_are_item_paired_not_pseudoreplicated(samples):
    rows, _ = samples
    base = scored(rows[:3], [1, 2, 3])
    seeds = {"42": scored(rows[:3], [2, 3, 4], seed=42),
             "43": scored(rows[:3], [3, 4, 5], seed=43),
             "44": scored(rows[:3], [1, 2, 3], seed=44)}
    report = multiseed(base, seeds)
    assert report["n_items"] == 3
    assert report["metrics"]["gpa"]["delta"] == 1
    assert report["metrics"]["gpa"]["seed_sd"] == 1
    seeds["44"].pop()
    with pytest.raises(ValueError, match="same items"):
        multiseed(base, seeds)


def test_incomplete_variants_rejected(samples):
    rows, _ = samples
    variants = make_variants(rows[:1], conditions=["keep1"])
    records = scored(variants, [1, 3, 5])
    assert aggregate(records)["keep1"][rows[0]["sample_id"]]["gpa"] == 3
    with pytest.raises(ValueError, match="Incomplete"):
        aggregate(records[:-1])


def test_mixed_judges_rejected(samples):
    from graph2vision.evaluation.metrics import identity
    records = scored(samples[0][:2], [1, 2])
    records[1] = copy.deepcopy(records[1])
    records[1]["run_metadata"]["provider"]["model"] = "another-judge"
    with pytest.raises(ValueError, match="Mixed"):
        identity(records)


def test_leaderboard_requires_matched_items_and_exposes_slices(samples):
    from graph2vision.evaluation.metrics import leaderboard
    rows, _ = samples
    a, b = scored(rows[:3], [1, 2, 3]), scored(rows[:3], [3, 4, 5])
    report = leaderboard({"A": a, "B": b})
    assert report["models"]["B"]["metrics"]["gpa"]["mean"] == 4
    assert report["models"]["A"]["slices"]["image_count"]["3"]["n_items"] == 3
    with pytest.raises(ValueError, match="sample sets"):
        leaderboard({"A": a, "B": b[:-1]})
