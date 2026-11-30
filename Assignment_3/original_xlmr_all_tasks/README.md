# All three evaluations with the original XLM-R model

This pipeline reuses the original frozen XLM-R target features and keeps the original Subtask 2 checkpoints and thresholds unchanged. It adds label-free sense clustering for Subtask 1a and sense-distribution change for Subtask 1b. No new encoder, classifier fitting, PCA, whitening or English-trained metric is used.

| Evaluation | Swedish development result | Protocol |
|---|---:|---|
| 1a: sense assignments | **66.9438% B-cubed F1** | Joint clustering of 1,983 unlabeled usages across 10 words |
| 1b: semantic change | **0.422876 Spearman** | Official adjacent-period Jensen-Shannon distances; 60 eligible pairs |
| 2: target-sense classification | **76.3276% official F1** | Replay of the original five outer CV checkpoints and training-only inner calibration |

The metrics are separate. Subtask 1 is transductive over each word's unlabeled development corpus; Subtask 2 is held-out usage CV. The scores are not one combined metric and do not establish hidden-test or six-language performance. The unchanged full-data Subtask 2 checkpoint is used for future inference; the recorded F1 comes from its separate original held-out fold checkpoints.

The main web dashboard now displays these scores, predicted sense distributions, adjacent-period temporal change and [task-specific ablations](ABLATIONS.md). Start it from the project root with `python -B ui/server.py --open-browser`, then open **Senses & Change** or **Ablations & Stats**. Run `python -B Assignment_3/original_xlmr_all_tasks/ablations.py` to regenerate the six matched task-1 controls; the binary ablations remain unchanged.

## Architecture

1. **Original features:** pinned `FacebookAI/xlm-roberta-base`, revision `e73636d4f797dec63c3081bb6ed5c7b0bb3f2089`; target-subword pooling from layers 9–12 and 5–8; concatenate and L2-normalize to 1,536 dimensions. Original annotated offsets and context settings are retained.
2. **Subtask 1a:** cosine-distance, average-linkage hierarchical clustering for each word, jointly across periods. Select the number of clusters by the highest unlabeled silhouette score among 2 through `min(40, n-1)`; use one cluster if separation is below 0.05. Gold senses, folder sense-counts, definitions and metadata never choose the clusters. These are fixed additions, not new learned word heads.
3. **Subtask 1b:** count the discovered senses per period, normalize their proportions and compute Jensen-Shannon **distance** (base 2) between adjacent observed periods. The unchanged official scorer evaluates ranking against gold sense distributions, including fractional counts for ambiguous gold annotations and its minimum of ten usages in both periods.
4. **Subtask 2:** load the exact original per-word polynomial SVMs, scalers and calibrated thresholds. No replacement shared classifier and no connection to the newer `general_xlmr` model.

Subtasks 1a and 1b can be run on previously unseen words. **The original Subtask 2 classifier still requires a fitted head for its target word.** If an input contains unsupported words, requesting all tasks fails before encoding/output creation, with instructions to use `--tasks 1`. It never silently substitutes another classifier or reports unsupported predictions.

## Installation and evaluation

Use the tested Python 3.10.11 environment from [the original installation instructions](../best_xlmr/README.md). Exact dependencies are in `../best_xlmr/requirements.txt`. The new additions use the same installed NumPy, SciPy and scikit-learn versions.

Run from the project root:

```powershell
# Score all three evaluations and replay the exact original predictions.
python -B Assignment_3/original_xlmr_all_tasks/run.py evaluate

# Optional explicit reference-data path and output location.
python -B Assignment_3/original_xlmr_all_tasks/run.py evaluate --data-dir data/raw/dev/SV --output Assignment_3/original_xlmr_all_tasks/results/swedish

# Regression checks (pytest must be installed).
python -B -m pytest -p no:cacheprovider Assignment_3/original_xlmr_all_tasks/test_pipeline.py -q
```

Evaluation requires the original fitted artifacts, feature cache and reference data. If they are absent, first reproduce them using the original package's documented command. Evaluation itself does not train or alter that package. It hashes all original files before and after, verifies feature and checkpoint checksums, replays every held-out fold and requires zero prediction differences from the recorded reference.

## Run all tasks on new input

```powershell
python -B Assignment_3/original_xlmr_all_tasks/run.py predict --input my_usages.jsonl --output Assignment_3/original_xlmr_all_tasks/results/my_data --language SV

# For a new word without an original binary head: run sense discovery and change only.
python -B Assignment_3/original_xlmr_all_tasks/run.py predict --input english_usages.jsonl --output Assignment_3/original_xlmr_all_tasks/results/english --language EN --tasks 1
```

Input JSONL contains `word` (or `lemma`), `text`, `start`, `end`, and preferably `sentence_id`. Missing IDs are generated independently of gold labels. Offsets are zero-based, half-open Python character offsets. Include `period_label`, or `year` converted to a period label, for temporal output. Process one language per invocation and provide multiple usages per target word for useful clustering.

Exact original corpus inputs reuse verified original vectors. Unseen contexts use the original feature extractor and may require the pinned encoder weights: pass `--allow-download` or `--model-dir PATH`. New feature caches and any downloaded weights stay in this separate folder/output area; the original package remains unchanged. The original reference data is also required for cache/provenance checks. CPU and memory requirements are those of the original encoder.

Subtask 2 prediction metadata reports training-context overlap and does not calculate a held-out score on arbitrary inference inputs. No F1 is assigned to unlabeled new inputs.

## Outputs

| File under the output folder | Contents |
|---|---|
| `SV_subtask1.jsonl` | Official-style anonymous sense assignments and original period labels; shared by 1a and 1b |
| `SV_subtask2.jsonl` | Original binary predictions; OOF in evaluation, full-data-checkpoint predictions in inference |
| `SV_cluster_assignments.csv` | Row-level cluster IDs |
| `SV_cluster_selection.json` | Unlabeled silhouette curves and chosen cluster counts |
| `SV_sense_distributions.csv` | Counts and proportions by word and period |
| `SV_temporal_change.csv` | Adjacent-period Jensen-Shannon distances |
| `metrics.json` | Three official evaluation scores, protocols and verification results |
| `original_files_before.json` | SHA256s of every protected original file before evaluation |
| `inference_metadata.json` | Inference-only scope, overlap and preservation checks |

Replace `SV` with the supplied language prefix. Cluster IDs are anonymous and corpus-specific; adding usages may change the clustering. Silhouette can reflect syntax or topic instead of semantic senses. All reported scores remain development evidence.

The original `best_xlmr/` source, artifacts, reference predictions and 76.3276% CV result are unchanged. Existing ZIPs are not rebuilt by these commands. See [RESULTS.md](RESULTS.md) and [results/swedish/metrics.json](results/swedish/metrics.json).
