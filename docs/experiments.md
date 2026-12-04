# Experiment Recipes

Experiment recipes for the paper's construction, evaluation, ablation and fine-tuning
protocols. Use released sample manifests for benchmark comparisons; newly constructed
datasets should have separate experiment identifiers.

## Benchmark Evaluation

The benchmark contains homogeneous and heterogeneous groups drawn from four image
types. Subject models answer the question using its ordered image list. The judge receives
the question, complete original image set, reference answer and subject answer. The
three integer dimensions are GPA, IRA and RCC, each in [1, 5].

`prompts/judge_v1.txt` contains the image-aware evaluator rubric. GPA checks graph structure
against the image; IRA checks task compliance;
RCC checks coherent, complete reasoning. The main judge is Qwen3.8-27B. Alternative
GPT-4o cross-checks must retain their actual judge labels. Different judge scales cannot
be averaged or combined into one main table.

The main comparison includes GPT-5.4, Gemini-3.1-Pro, Claude-Sonnet-4.6 and
three Qwen3.5 sizes (122B-A10B, 35B-A3B, 27B). Provider examples are **templates**, not a
universal provider configuration. Record model version, backend settings,
prompt hash, image hashes, dependency environment and date for a fresh experiment.
Qwen ablations and fine-tuning inference use greedy decoding. Keep decoding settings
consistent within each experiment and record changes as separate runs.

`scripts/evaluate.sh` runs inference, judging and aggregation. It does
not launch services or install dependencies. Missing or truncated responses remain errors;
the toolkit does not assign them floor scores. Resolve errors before producing complete
benchmark tables, or report an explicitly
labelled missing-response sensitivity analysis.

For a main comparison table, create a JSON mapping of model labels to their scored JSONL
files and run `g2v leaderboard --models runs/models.json --out runs/leaderboard.json
--markdown runs/leaderboard.md`. All models must cover identical sample IDs under the same
judge settings and round. JSON summaries also contain breakdowns by graph type, difficulty
and original image count.

## Ablation Studies

```bash
g2v ablate --input data/test.jsonl --out runs/ablation/inputs.jsonl \
  --conditions full keep1 remove replace pad4 pad6 pad4_shuf pad6_shuf swap_all noimg
g2v infer --input runs/ablation/inputs.jsonl --config configs/models/qwen35_27b.json \
  --out runs/ablation/predictions.jsonl
g2v judge --input runs/ablation/predictions.jsonl --references data/test.jsonl \
  --config configs/judges/qwen38_27b.json --round-id ablation-01 --out runs/ablation/scores.jsonl
g2v contrasts --input runs/ablation/scores.jsonl --out runs/ablation/contrasts.json \
  --markdown runs/ablation/contrasts.md
```

| Condition | Subject input | Aggregation |
|---|---|---|
| full | All k original images | One variant |
| keep1 | Each original image individually | Mean across all k variants within item |
| remove m | Every size-m subset removed | Mean across all position subsets within item |
| replace m | Every size-m subset replaced with same-type distractors | Mean within item |
| pad4 / pad6 | k relevant + n−k irrelevant images, only when k < n | One variant per item |
| pad4_shuf / pad6_shuf | Same padding, shuffled positions | One variant per item |
| swap_all | All images replaced | One variant per item |
| noimg | Question only | One variant per item |
| text_ocr / text_struct / text_gt | OCR / extracted structure / node labels | One variant per item |
| img_text_struct | Original images plus extracted structure | One variant per item |

Every row retains original `question`, `images` and `reference` for judging. Only the
subject's `prompt` and `images_given` change. Image-only questions stay byte-identical.
The judge joins the independent reference manifest and checks its original context.

Replacement distractors are seeded per item, sampled from other clusters and lineages,
and matched to graph-group types. Mixed groups are their own category.
Optional `--type-scope image` matches individual image types and requires complete
`image_types` metadata when filenames are ambiguous. A given position uses the same substitute across
replacement counts. Padding uses distinct foreign clusters and records relevant positions.
Insufficient pools are errors. Record and freeze generated inputs, the seed, the pool and
the selected type scope before model inference.

Summaries require all variants for each item, average within item before averaging across
items, and expose denominators. Paired Wilcoxon signed-rank tests use item differences,
with Holm correction across the selected contrasts **within each dimension**. `--pairs`
accepts a JSON array such as `[["noimg", "swap_all"], ["text_ocr", "text_struct"]`; this
defines the correction family. Reports include paired effect size dz and win/tie/loss.
Undefined dz for zero difference variance is JSON null. All-tie Wilcoxon p is 1.

The paper's |Δ| < 0.10 noise floor is an empirical result of its repeated decoding runs,
not a universal cutoff encoded into this toolkit. Only nine test items have at least four
graphs; padding does not turn the benchmark into a native four- or six-relevant-image set.

To construct text baselines, run `author` separately with `--task ocr` and `--task structured`,
then `merge-text --inputs OCR_JSON STRUCTURE_JSON --out runs/graph_text.json`. Pass this
map with `ablate --graph-text`. Extraction prompts are versioned with the package. Text is
capped at 9000 characters **per graph** by default; every clipping event is recorded. Set
`--max-text-chars` explicitly for a truncation sensitivity study. Missing text never silently
reduces the number of conditions.

## Fine-tuning

Use a separate ms-swift 3.12.6 / torch 2.5.1 / transformers 4.47.1 environment. Do not use
the model-serving environment for training by accident. Six supported backbones are listed
in `graph2vision.training.swift.MODELS`. Model weights and required upstream code are not included.

```bash
g2v swift-data --input data/train.jsonl --out runs/swift/train.jsonl
g2v swift-data --input data/valid.jsonl --out runs/swift/valid.jsonl
g2v swift-data --input data/test.jsonl --inference --out runs/swift/test.jsonl
g2v train-plan --name InternVL2-1B --model-path "$MODEL_DIR" \
  --train runs/swift/train.jsonl --valid runs/swift/valid.jsonl \
  --seed 42 --out runs/adapters/seed42
```

`train-plan` only prints the command. Add `--execute` to run after checking the environment.
`scripts/train_lora.sh` prints commands for seeds 42/43/44; `EXECUTE=1` runs them
sequentially. Both optimizer and data seeds are set. Select the GPU through the standard
`CUDA_VISIBLE_DEVICES` environment variable. The original budget was one A100 80GB per run.

| Setting | Paper value |
|---|---|
| LoRA | rank 8, alpha 32, all-linear |
| Learning rate / warmup | 2e-4 / 0.05 |
| Precision | bfloat16 |
| Train / eval batch size | 1 / 1 |
| Gradient accumulation | 16 |
| Maximum length | 16384 |
| Epochs | 1; extra mPLUG 3-epoch variant |
| Seeds | 42, 43, 44 for both seed and data_seed |

The configured maximum length is 16384. Inspect effective tokenized counts, truncation
policy and the longest multi-image examples for the selected framework/model combination.
Multi-image tiling can expand context substantially; report any discarded samples explicitly.

For baseline and adapter inference, print a command with `swift-infer-plan`; pass `--adapter`
only for the adapted run. Use the best validation-loss checkpoint established by the
training logs, rather than silently choosing the latest directory. The toolkit does not
guess checkpoints. Swift decoding uses 1024 output tokens, temperature 0 and the same
model template for baseline and adapter. Import output using `import-swift --manifest`;
it joins exact question text plus ordered image paths instead of assuming output order.

Judge baseline and all three seeds with the same judge settings and `--round-id`. Create
a JSON map of seed labels to judged files and run:

```bash
g2v multiseed --baseline runs/baseline/scores.jsonl --seeds runs/seed_files.json \
  --out runs/finetuning_summary.json --markdown runs/finetuning_summary.md
```

After = mean ± **sample SD of the three seed means**. The paired analysis compares each
item's mean across seeds with its baseline, giving n=300 rather than n=900. All item sets
must match exactly. Fine-tuning item intervals use the normal 1.96 factor;
seed intervals use Student's t. The submitted fine-tuning tests have no reported
multiple-comparison correction. Ablation intervals use Student's t.

## Human Agreement and Figures

`agreement --human HUMAN_JSONL --input SCORES_JSONL --out REPORT_JSON` reports Pearson,
Spearman, MAE and signed bias (automatic minus human). Human rows contain `sample_id`
and `scores`; multiple annotators must be aggregated according to the study protocol first.
Inputs must cover exactly the same reviewed subset. Constant vectors yield null correlation.
`plot --input SCORES_JSONL --out FIGURE.pdf` exports score histograms with the judge and n
in the caption. Install the `plots` dependency group to use it.
