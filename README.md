<div align="center">

# Graph-to-Vision
### Benchmarking Multi-Graph Visual Reasoning with Vision-Language Models

[![arXiv](https://img.shields.io/badge/arXiv-2503.21435-b31b1b.svg)](https://arxiv.org/abs/2503.21435)
[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-Hugging%20Face-yellow.svg)](https://huggingface.co/datasets/PG23/Graph-to-Vision)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Citation](https://img.shields.io/badge/%F0%9F%93%9A%20Citation-BibTeX-6f42c1.svg)](#citation)

[Overview](#overview) · [Dataset](#dataset) · [Dataset Statistics](#dataset-statistics) · [Evaluation](#evaluation) · [Ablations](#ablation-studies) · [Fine-tuning](#fine-tuning) · [Citation](#citation)

</div>

**Graph-to-Vision** studies whether vision-language models can integrate information across
multiple graph images. This repository provides the benchmark construction pipeline,
model inference, image-aware evaluation, controlled ablations, and fine-tuning code.

<p align="center">
  <img src="assets/benchmark_construction.png" width="880" alt="The paper's benchmark construction pipeline: collect four types of graph images, form related graph groups with ColBERT-inspired matching or route-map splitting, and generate instruction-response pairs with GPT-4o followed by human refinement.">
</p>
<p align="center"><em>Overview of the benchmark construction pipeline, reproduced from the paper.</em></p>

## Overview

The **Multi-Graph Visual Reasoning (MGVR)** benchmark contains **4,021 question–answer
pairs** over knowledge graphs, flowcharts, mind maps, and route maps. Questions cover
homogeneous and heterogeneous graph groups at three difficulty levels.

- **Benchmark construction:** BERT-based bidirectional MaxSim grouping, overlapping route-map
  crops, and graph-grounded QA generation followed by human refinement.
- **Evaluation:** VLM-as-a-Judge rates Graph Parsing Accuracy (**GPA**), Instructional
  Reasoning Accuracy (**IRA**), and Reasoning Consistency and Completeness (**RCC**) on a 1–5 scale.
- **Ablations:** single-image inputs, graph removal and replacement, irrelevant-image padding,
  text baselines, and image-plus-text inputs.
- **Fine-tuning:** LoRA adaptation of six lightweight VLMs with three training seeds.

## Installation

Use Python 3.10 or newer. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[api]'
```

Additional dependencies are grouped by use case:

```bash
python -m pip install -e '.[construction]'  # BERT graph grouping
python -m pip install -e '.[plots]'         # Figure export
python -m pip install -e '.[dev]'           # Development and tests
```

Fine-tuning uses a separate environment; see [Fine-tuning](#fine-tuning).

## Dataset

### Dataset Statistics

<p align="center">
  <img src="assets/dataset_statistics.svg" width="100%" alt="Three-panel dataset statistics: graph-group composition across 4,021 QA pairs; split sizes and within-split difficulty proportions; the native image-count distribution of the 300 test items.">
</p>
<p align="center"><em>Graph-group composition, split and difficulty balance, and the number of graph images per test item.</em></p>

The benchmark contains **4,021 QA pairs** from **1,518 graph groups**, with **2–6 images
per sample**. Four graph families form five group types: knowledge graphs, flowcharts,
route maps, mind maps, and heterogeneous groups that mix the first, second, and fourth
families. The counts below follow the revised TMM manuscript and its frozen manifests.

| Split | QA pairs | Graph groups | Referenced images |
|:--|--:|--:|--:|
| Train | 3,361 | 1,121 | 2,748 |
| Validation | 360 | 120 | 294 |
| Test | 300 | 277 | 685 |

Image counts refer to distinct image paths within each split; QA pairs can share a graph
group. Graph-group composition is reported below, with the two heterogeneous source
collections combined into one category as in the paper.

| Graph-group type | Train | Validation | Test | Total |
|:--|--:|--:|--:|--:|
| Knowledge graph | 555 | 60 | 50 | 665 |
| Flowchart | 555 | 60 | 50 | 665 |
| Route map | 552 | 60 | 50 | 662 |
| Mind map | 565 | 60 | 49 | 674 |
| Heterogeneous | 1,134 | 120 | 101 | 1,355 |
| **Total** | **3,361** | **360** | **300** | **4,021** |

The validation set contains **120 easy / 120 medium / 120 difficult** items; the test set
contains **100 / 100 / 100**. Test samples contain 2, 3, 4, 5, or 6 images in **173, 118,
5, 1, and 3** cases, respectively. These are native benchmark inputs; images added in
padding ablations are counted separately.

The supplementary material also characterizes what the 300 test questions require:

| Reasoning category | Test QA pairs | Share |
|:--|--:|--:|
| Cross-graph structural reasoning | 191 | 63.7% |
| Single-graph structural reasoning | 57 | 19.0% |
| Text extraction only | 45 | 15.0% |
| Ordinary multi-image reasoning | 7 | 2.3% |

Regenerate the figure from the included [statistics snapshot](assets/dataset_statistics.json):

```bash
python -m pip install -e '.[plots]'
python scripts/plot_stats.py
```

To compute statistics from your own manifests, see [Dataset Statistics](docs/dataset.md#dataset-statistics).

### Data Preparation

Download the official benchmark dataset from
**[PG23/Graph-to-Vision](https://huggingface.co/datasets/PG23/Graph-to-Vision)** on Hugging Face:

```bash
pip install -U huggingface_hub
python scripts/download_data.py --output-dir data
```

Or load the Parquet splits directly with 🤗 `datasets`:

```python
from datasets import load_dataset

ds = load_dataset("PG23/Graph-to-Vision")
```

After downloading via `scripts/download_data.py`, your directory is arranged as follows:

```text
data/
├── train.jsonl
├── valid.jsonl
├── test.jsonl
└── images/
```

Each sample stores a stable ID, graph type, group, question, reference answer, difficulty,
and an ordered list of image paths relative to the image root. The code distribution does
not bundle the benchmark images or model weights.

```bash
export G2V_DATA_ROOT="$PWD/data/images"
g2v validate --input data/test.jsonl --check-images
```

See [Dataset Preparation](docs/dataset.md) for the schema, path conversion, and split checks.

## Evaluation

<p align="center">
  <img src="assets/overview.svg" width="100%" alt="Evaluation protocol: the VLM under evaluation answers a question using the graph images. A separate VLM-as-a-Judge receives the model answer, complete original graph set, question and reference answer, and scores GPA, IRA and RCC.">
</p>
<p align="center"><em>The VLM under evaluation produces an answer; VLM-as-a-Judge scores it against the complete original evidence.</em></p>

### 1. Configure Models and the Judge

Model settings are in [`configs/models/`](configs/models/); judge settings are in
[`configs/judges/`](configs/judges/). Supported backends are OpenAI Responses,
OpenAI-compatible chat (including vLLM), Anthropic Messages, and Google GenAI.

Set the API keys and service addresses named in the selected configuration. The subject
and judge use separate endpoint variables; [.env.example](.env.example) lists them.
The main evaluation uses **Qwen3.8-27B** as the judge.

### 2. Generate Model Answers

```bash
python generate_answers.py \
  --data data/test.jsonl \
  --config configs/models/qwen35_27b.json \
  --output results/qwen35_27b/answers.jsonl
```

### 3. Generate Judge Scores

```bash
python generate_judgments.py \
  --answers results/qwen35_27b/answers.jsonl \
  --data data/test.jsonl \
  --config configs/judges/qwen38_27b.json \
  --round-id main-01 \
  --output results/qwen35_27b/scores.jsonl
```

The judge receives the **complete original image set**, question, reference answer, and
model answer. Use the same judge configuration and round ID for comparable runs.

### 4. Report Results

```bash
python show_results.py \
  --input results/qwen35_27b/scores.jsonl \
  --output results/qwen35_27b/summary.json \
  --markdown results/qwen35_27b/summary.md
```

Results include overall scores and breakdowns by graph type, difficulty, and image count.
To compare models, pass a JSON mapping of model names to scored files with `--models`.
All models must cover the same samples under the same judge.

The three stages are also available through [`scripts/evaluate.sh`](scripts/evaluate.sh).
Answer generation and judging resume from completed samples. Use `--retry-errors` to retry
failed requests; changed inputs or run settings require a new output file.

## Ablation Studies

```bash
g2v ablate --input data/test.jsonl --out results/ablations/inputs.jsonl \
  --conditions full keep1 remove replace pad4 pad6 noimg
```

Run `generate_answers.py` on the generated variants, then `generate_judgments.py` with
the **original** test manifest. Summarize with `show_results.py --analysis ablations`.
[`scripts/run_ablations.sh`](scripts/run_ablations.sh) runs this sequence.

Variants are averaged within each original sample before computing benchmark means.
Paired comparisons use Wilcoxon tests with Holm correction within each evaluation dimension.
See [Ablation Protocol](docs/experiments.md#ablation-studies) for text baselines,
distractor sampling, and the interpretation of padded inputs.

## Fine-tuning

The training recipe uses ms-swift 3.12.6, PyTorch 2.5.1, LoRA rank 8 / alpha 32,
a learning rate of 2e-4, and seeds 42, 43, and 44.

```bash
g2v swift-data --input data/train.jsonl --out results/swift/train.jsonl
g2v swift-data --input data/valid.jsonl --out results/swift/valid.jsonl
bash scripts/train_lora.sh InternVL2-1B "$MODEL_DIR" \
  results/swift/train.jsonl results/swift/valid.jsonl results/adapters
```

The script prints the three training commands; set `EXECUTE=1` to launch them.
See [Fine-tuning Recipes](docs/experiments.md#fine-tuning) for supported models,
adapter inference, and the three-seed statistical analysis.

## Benchmark Construction

The [construction overview](#graph-to-vision) follows the paper's three stages:
image collection, graph grouping, and instruction-response construction with human
refinement. Knowledge graphs, flowcharts, and mind maps use ColBERT-inspired matching;
route maps use overlapping subgraph splitting.

Construction code is in [`graph2vision/construction/`](graph2vision/construction/):
`grouping.py` implements BERT element encoding and bidirectional MaxSim; `maps.py`
generates overlapping route-map crops; `annotations.py` handles graph-text extraction
and candidate QA; `ablations.py` constructs controlled inputs.

See [Construction Recipes](docs/dataset.md#construction-recipes) for the complete workflow.

## Code Structure

```text
graph2vision/
├── datasets/          # Sample format, image paths, and split utilities
├── models/            # Model interface, registry, and API backends
├── inference/         # Answer generation and resumable execution
├── evaluation/        # Judge rubric, metrics, comparisons, and figures
├── construction/      # Graph grouping, map crops, QA, and ablations
├── training/          # LoRA recipes and ms-swift integration
├── prompts/           # Versioned judge and construction prompts
└── utils/             # Shared I/O utilities
configs/               # Model, judge, and construction configurations
scripts/               # Evaluation, ablation, training, and serving recipes
docs/                  # Dataset format, experiment protocols, and configuration
tests/                 # Protocol and execution tests
```

To add a model backend, see [Adding a Model](docs/adding_models.md).

## Citation

If you use this benchmark or code, please cite our
[Graph-to-Vision paper](https://arxiv.org/abs/2503.21435):

```bibtex
@misc{ai2026graphtovisionbenchmarkingmultigraphvisual,
      title={Graph-to-Vision: Benchmarking Multi-Graph Visual Reasoning with Vision-Language Models}, 
      author={Qihang Ai and Ruizhou Li and Menghui Wang and Haiyun Jiang},
      year={2026},
      eprint={2503.21435},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2503.21435}, 
}
```

## License

Project code is released under the [MIT License](LICENSE). Datasets, third-party models,
and external assets retain their respective terms.
