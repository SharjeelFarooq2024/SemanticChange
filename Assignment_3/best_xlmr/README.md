# Main Assignment 3 model: XLM-R only

**Recorded official F1: `0.7632764947919356` (76.3276%).** This is the best observed XLM-R-only development candidate. It uses five grouped outer folds and three grouped inner folds for threshold calibration. It is not a separate final test-set score, and the fixed architecture was selected during earlier development experiments.

Repeated full-model CV across seeds 42, 100 and 2026 gives **74.6037% mean F1, SD 1.4943 percentage points**. The 76.3276% reference value is seed 42, not that mean. [Ablation requirements, matched final-model results and interpretation](ABLATIONS.md).

This folder contains the complete implementation, exact configuration, reference predictions and commands to reproduce that model. It does not import the exploratory training scripts or require any other encoder.

## Exact model

| Component | Setting |
|---|---|
| Encoder | Frozen `FacebookAI/xlm-roberta-base` |
| Revision | `e73636d4f797dec63c3081bb6ed5c7b0bb3f2089` |
| Encoder device | CPU; 2 Torch threads; batch size 2 |
| Input | Annotated target occurrence plus up to 160 characters on each side |
| Tokenization | Pinned fast tokenizer; maximum 512 tokens |
| Target representation | Mean target-subword states over layers 9–12, concatenated with the mean over layers 5–8 |
| Normalization | L2-normalize the concatenated 1,536-dimensional vector |
| Classifier | One `StandardScaler` + polynomial SVM per target word |
| SVM | `C=1`, degree 2, `coef0=1`, `gamma="scale"`, `class_weight="balanced"`, seed 42 |
| Grouping | Token-set Jaccard threshold 0.80; same grouping policy as the recorded experiment |
| Outer split | `StratifiedGroupKFold(5, shuffle=True, random_state=42)`, stratified by word × label |
| Inner split | 3 folds; seed `42 + 10 * outer_fold`, with zero-based outer fold |
| Thresholds | Fit on inner OOF scores; 50% local-word threshold + 50% global threshold |
| Official metric | Two-class macro F1 within each word, then an equal-weight mean across words |

All settings and encoder file hashes are in [config.json](config.json). The classifier uses the target word's identity to select a trained head. It requires labelled training examples for every word to be predicted; it does not provide zero-shot unseen-word classification.

## 1. Get the code and data

Copy/clone this repository onto your PC, or extract `Assignment_3/Assignment_3.zip` into your project root. Run the following commands from the project root, the directory containing `Assignment_3` and `data`. The ZIP contains the entire Assignment 3 folder, including trained classifier checkpoints, frozen features and ablation evidence. The dataset in `data/raw/dev/SV/` is outside Assignment 3 and must be supplied separately. Pretrained encoder weights are downloaded separately at the pinned revision.

The supplied dataset is `data/raw/dev/SV/`. You need both:

- `usages.jsonl`: `word`, `sentence_id`, `text`, `start`, `end`; optional period/POS/year fields.
- `subtask2.jsonl`: exactly one binary `label` (0 or 1) for every `(word, sentence_id)` in usages.

Offsets are **zero-based, half-open Python character offsets**: `text[start:end]` is the annotated target occurrence. Do not replace offsets with a dictionary-form string search. Use data you are permitted to access and share.

## 2. Install the tested environment

The recorded environment is Python **3.10.11**, Windows x64, CPU. Direct dependency versions are pinned in [requirements.txt](requirements.txt). Use a separate virtual environment; activation is not needed.

PowerShell:

```powershell
py -3.10 -m venv .venv-xlmr
.\.venv-xlmr\Scripts\python.exe -m pip install --upgrade pip
.\.venv-xlmr\Scripts\python.exe -m pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv-xlmr\Scripts\python.exe -m pip install -r Assignment_3/best_xlmr/requirements.txt
```

Linux CPU equivalent:

```bash
python3.10 -m venv .venv-xlmr
.venv-xlmr/bin/python -m pip install --upgrade pip
.venv-xlmr/bin/python -m pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
.venv-xlmr/bin/python -m pip install -r Assignment_3/best_xlmr/requirements.txt
```

No GPU or paid service is required. The encoder download is approximately 1.12 GB. An 8 GB RAM PC was used; the loader maps the frozen weights read-only to reduce memory pressure. Other operating systems/CPU builds have not been separately validated; numerical differences are checked against the supplied reference predictions.

## 3. Reproduce the score and train the prediction checkpoint

PowerShell:

```powershell
.\.venv-xlmr\Scripts\python.exe Assignment_3/best_xlmr/run.py reproduce --data-dir data/raw/dev/SV --allow-download
```

Linux: replace `.\.venv-xlmr\Scripts\python.exe` with `.venv-xlmr/bin/python`.

This one command:

1. Finds the exact encoder in a local Hugging Face cache or downloads the pinned revision into this folder's `model_cache/`.
2. Verifies encoder/tokenizer hashes and extracts label-free target features.
3. Trains/evaluates the fixed model on the five held-out outer folds, with training-only inner calibration.
4. Saves and replays all five fold checkpoints and checks against `reference/predictions.csv`.
5. Trains `artifacts/model.joblib` on all supplied training rows for future inference, with a new training-only inner calibration.

Expected headline on the supplied reference dataset:

```text
Official grouped development CV F1: 0.7632764947919356 (76.3276%)
Reference prediction check: exact_match
```

`reproduce` never measures the headline F1 by predicting the data with the full-data checkpoint. The headline is calculated from held-out outer-fold predictions. Full-data checkpoint fitting prints no test F1.

To regenerate features rather than reuse a verified cache:

```powershell
.\.venv-xlmr\Scripts\python.exe Assignment_3/best_xlmr/run.py reproduce --data-dir data/raw/dev/SV --allow-download --force-features
```

Feature caches are keyed by complete word/text/offset/ID content and encoder configuration. A reused sentence ID with changed text cannot select old features. `--model-dir PATH` selects an existing directory containing the pinned model files. A checkpoint without cached encoder weights still needs those weights to encode new inputs.

## 4. Separate operations

```powershell
# Encoder features only
.\.venv-xlmr\Scripts\python.exe Assignment_3/best_xlmr/run.py prepare --data-dir data/raw/dev/SV --allow-download

# Recompute held-out development CV results
.\.venv-xlmr\Scripts\python.exe Assignment_3/best_xlmr/run.py evaluate --data-dir data/raw/dev/SV

# Fit the full-data inference checkpoint; no test score is reported
.\.venv-xlmr\Scripts\python.exe Assignment_3/best_xlmr/run.py train --data-dir data/raw/dev/SV

# Replay fold checkpoints and verify the reference predictions
.\.venv-xlmr\Scripts\python.exe Assignment_3/best_xlmr/run.py verify --data-dir data/raw/dev/SV
```

Commands also accept `--artifacts PATH`, `--output PATH` and `--features PATH`. Use `--data-dir PATH` with your own identically formatted labelled dataset; the resulting F1 belongs to that dataset and is not expected to be 76.3276%.

## 5. Predict new usages

Input is JSONL with the usage fields described above; labels are unnecessary. Example:

```json
{"word":"kvinna","sentence_id":"example_1","text":"En kvinna gick hem.","start":3,"end":9}
```

```powershell
.\.venv-xlmr\Scripts\python.exe Assignment_3/best_xlmr/run.py predict --checkpoint Assignment_3/best_xlmr/artifacts/model.joblib --input my_usages.jsonl --predictions my_predictions.jsonl

# Existing Assignment 3 inference entry point now defaults to this same model
.\.venv-xlmr\Scripts\python.exe Assignment_3/scripts/infer.py --input my_usages.jsonl --output my_predictions.jsonl
```

Output contains `word`, `sentence_id`, `label` in official JSONL format. This command reports training-context overlap and never calls its predictions a held-out score. The demo input in this folder contains training examples and demonstrates input-to-output behavior, not final test performance.

## Outputs and validation

To reproduce the matched final-model ablations and three-seed reliability analysis after the main reproduction:

```powershell
python -B Assignment_3/best_xlmr/ablations.py --data-dir data/raw/dev/SV --seeds 42 100 2026 --save-checkpoints
```

Use the installed virtual-environment Python path from the setup section. The frozen features are reused. See [ABLATIONS.md](ABLATIONS.md) for the distinction between original retrieval ablations and the new classifier controls, hypotheses, outcomes and statistical limitations.

| Location | Contents |
|---|---|
| `reference/` | Original XLM-R-only predictions and exact reference score |
| `results/metrics.json` | Official F1, secondary metrics, per-word/fold scores, settings, versions and timings |
| `results/predictions.csv`, `predictions.jsonl`, `gold.jsonl` | Complete outer OOF predictions and official-format files |
| `results/splits.csv` | Row identities, labels, near-duplicate groups and outer fold assignment |
| `results/verification.json` | Checkpoint replay and reference/official-scorer verification |
| `results/run.log` | Execution log |
| `artifacts/features.npz` | Verified label-free target features |
| `artifacts/folds/` | Five fitted fold checkpoints, calibration metadata and inner OOF scores |
| `artifacts/model.joblib` | Full-data prediction model, scalers, per-word heads and thresholds |

The unchanged official scorer is used for parity verification when the repository's `Assignment_3/vendor/official/` is present. Encoder weights and generated binary checkpoints/caches are not committed; the current ZIP includes the fitted classifiers and frozen features, and the commands above regenerate them. Keep the source package and permitted input data together when moving to another PC. Historical comparison systems remain elsewhere in Assignment 3 and are retained in the current archive.
