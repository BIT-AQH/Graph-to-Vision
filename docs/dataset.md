# Dataset Preparation

## Download from Hugging Face

The released benchmark manifests and reorganized images are hosted at
**[PG23/Graph-to-Vision](https://huggingface.co/datasets/PG23/Graph-to-Vision)**:

```bash
pip install -U huggingface_hub
python scripts/download_data.py --output-dir data
```

For direct exploration or data-loader integration, you can also load the embedded Parquet splits via
`datasets.load_dataset("PG23/Graph-to-Vision")`.

## Dataset Statistics

The README figure is generated from `assets/dataset_statistics.json`, a counts-only
snapshot of the manifests accompanying the revised TMM manuscript. Split and graph-type
totals match manuscript Table I and supplementary Appendix C. The two heterogeneous
source collections are combined for type counts while retaining distinct group IDs.

```bash
python -m pip install -e '.[plots]'
python scripts/plot_stats.py
```

The figure combines graph-group composition, split sizes with within-split difficulty
proportions, and the native test-set image-count distribution. The README embeds the
vector SVG; the PNG export is also included. SVG text is outlined for consistent rendering
without requiring readers to install a font.

To count a new set of JSONL manifests and save its JSON, PNG, and SVG statistics:

```bash
python scripts/plot_stats.py \
  --train data/train.jsonl --valid data/valid.jsonl --test data/test.jsonl \
  --output-dir results/statistics
```

Counts are per QA item. Group counts use `(type, cluster)`; image counts use distinct
referenced paths within each split and do not identify duplicate image content. Native
image-count distributions describe the benchmark inputs, before any ablation transforms.
The reasoning-category table in the README comes from the supplementary material's
manual test-set taxonomy, not an automatic classification by this script.

## Data Format

Each JSONL line is one object:

```json
{
  "sample_id": "stable-unique-identifier",
  "type": "flowchart",
  "cluster": "group0001",
  "lineage_id": "flowchart/group0001",
  "difficulty": "medium",
  "question": "What path connects A to C across the two diagrams?",
  "reference": "A connects to B in the first diagram; B connects to C in the second.",
  "images": ["flowchart/group0001/first.png", "flowchart/group0001/second.png"]
}
```

Types are `knowledge_graph`, `flowchart`, `mindmap`, `routemap`, `heterogeneous`.
Difficulty is `easy`, `medium`, or `difficult`. References cannot be empty. Preserve image
order. For mixed groups, supply `image_types` in the same order when names do not
unambiguously identify each image's type. A canonical ID must remain stable across
predictions, judges, ablations and fine-tuning seeds.

Images are relative to `G2V_DATA_ROOT`, using `/` separators. Absolute paths, URLs,
parent traversal and symlinks escaping the data root are rejected. No extension fallback
or silent file renaming is performed. Correct manifests or convert files explicitly.

## Prepare Manifests

```bash
g2v migrate --input private/train.jsonl --out data/train.jsonl \
  --strip-prefix "$LEGACY_IMAGE_ROOT" --lineage private/augmentation_mapping.json
```

Repeat `--strip-prefix` if several former image roots occur. The matching prefix is removed;
it is not saved in the output. The command retains only benchmark fields and computes an
ID from canonical type, namespaced cluster and the full question. Raw predictions,
credentials, notebook state and machine metadata are not copied.

Two mixed-graph collections share cluster numbers. Their cluster IDs gain
`mixed-a--` and `mixed-b--` prefixes while both become type `heterogeneous`. Image paths
retain their relative directory names, so existing images need not be moved. The
augmentation mapping undergoes the same namespace conversion, including transitive
parent resolution. Cycles and duplicate sample IDs are errors.

## Validate Splits

```bash
g2v audit-splits --train data/train.jsonl --valid data/valid.jsonl --test data/test.jsonl \
  --hash-images --out runs/split-audit.json
```

Checks cover sample IDs, clusters, augmentation lineage, exact stripped question text,
relative image paths, and optionally SHA-256 image contents across splits. Hashing catches
copied identical files but does not establish visual/perceptual uniqueness or semantic
independence. Annotation quality still requires human review.

The paper reports 3361/360/300 train/valid/test items, 1121/120/277 clusters and
2748/294/685 distinct referenced image paths. `configs/benchmark.json` records the
reported counts. These counts are reference values, not overrides of observed denominators.

The `split` command creates a **new** split around a supplied frozen test manifest. It
keeps transitive augmentation lineages together, excludes test lineage from development,
and chooses complete easy/medium/difficult triplets for validation. Defaults are 20
validation clusters per homogeneous type and 40 mixed clusters. New sampling does not
recreate the original annotation or selection history. Shared images/questions across
candidate splits cause an error rather than being silently discarded.

## Construction Recipes

Image collection, source-license review, yEd Live rendering, map screenshots, annotation
and human refinement were external steps. They are not automatically reproduced here.

### Extract and Group Graph Elements

For graph images, author node/edge labels, convert the extraction map to typed JSONL,
and encode labels with BERT:

```bash
g2v author --input data/source_manifest.jsonl --task labels \
  --config configs/construction/gpt4o.json --out runs/labels.json
g2v label-records --input data/source_manifest.jsonl --graph-text runs/labels.json \
  --out runs/label_records.jsonl
g2v embed --input runs/label_records.jsonl --model "$BERT_MODEL_DIR" \
  --out runs/embeddings.jsonl
g2v group --input runs/embeddings.jsonl \
  --group-kind heterogeneous --anchor-type mindmap --neighbors 1 --out runs/groups.jsonl
```

Authoring extraction inputs may also be inventory rows with just `type`, `cluster` and
`images`; optional `image_types` removes ambiguity. `label-records` uses no QA fields.
Model downloads require explicit `--allow-download`. Embedding retains one vector per
element, mean-pooling BERT's final layer over its WordPieces including special tokens.
`bimaxsim` applies the bidirectional mean-max formula to these vectors. Inference mode
disables dropout. `--group-kind homogeneous` selects neighbors of the anchor's type;
`heterogeneous` selects neighbors of each other diagram type. Identical image sets are
deduplicated. Neighbor groups can overlap: the tool assigns one split-atomic lineage to every connected
component of groups sharing an image. A very large component may make a desired split
impossible; revise grouping rather than breaking lineage isolation.

### Split Route Maps

Route maps use a separate non-destructive crop operation:

```bash
g2v crop --input private/map.png --out data/map_crops --mode diagonal --overlap 0.25
```

`horizontal` and `vertical` make overlapping two-part crops; `diagonal` uses upper-left
and lower-right rectangular crops; `four-corner` uses four rectangles. Overlap means shared
area divided by original area (the common central area for four corners). Integer pixel
rounding is recorded through exact bounding boxes. Adjacent pairs of four-corner crops
have different overlap from the common intersection. This is an explicit implementation
convention. Original images are never deleted.

### Generate Question–Answer Pairs

QA augmentation requires group rows with `type`, `cluster`, `lineage_id`, `images`, and
optional `previous_qa`. The frozen test manifest is required to exclude test lineage:

```bash
g2v author --input runs/groups.jsonl --task qa --test data/test.jsonl \
  --config configs/construction/gpt4o.json --out runs/qa_candidates.json
```

New datasets may provide an explicitly empty test JSONL. Candidate QA is marked
`review_status: pending`. A human must check cross-image dependency, answer correctness,
difficulty and source permissions, then curate canonical sample rows. There is no automatic
"approved" transition. For augmentation, keep the original group's lineage; do not assign
new lineage IDs to copied images to bypass the test exclusion.
