#!/usr/bin/env python3
"""Download the Graph-to-Vision benchmark manifests and images from Hugging Face."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from huggingface_hub import snapshot_download

DEFAULT_REPO_ID = "PG23/Graph-to-Vision"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="data", help="Local target data directory")
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID, help="Hugging Face dataset repo ID")
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    snapshot_download(
        repo_id=args.repo_id,
        repo_type="dataset",
        local_dir=str(out),
        allow_patterns=["annotations/*.jsonl", "images/**/*"],
    )

    ann_dir = out / "annotations"
    for split in ("train", "valid", "test"):
        src = ann_dir / f"{split}.jsonl"
        if src.is_file():
            shutil.copyfile(src, out / f"{split}.jsonl")

    print(f"Downloaded Graph-to-Vision data to {out}")
    print("Verify with:")
    print(f'  export G2V_DATA_ROOT="{out.resolve() / "images"}"')
    print(f'  g2v validate --input "{out / "test.jsonl"}" --check-images')


if __name__ == "__main__":
    main()
