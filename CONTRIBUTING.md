# Contributing

Install `.[dev]`, run `ruff check .` and `pytest -q`, and run the offline demo before
proposing a change. CI is fully offline after dependency installation and uses no secrets.

For a protocol change, explain the estimand, affected data and denominator, reference
context, randomness and comparison with the previous behavior. Add tests for scientific
invariants rather than copying implementation details into assertions.

Keep credentials, raw notebooks, benchmark assets, model weights and local output out of
source control. Run `tools/check_release.py` before sharing a source release.
Report implementation or reproducibility limitations honestly; do not encode paper result
numbers as expected outputs of synthetic tests.
