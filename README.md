# Semantic Change Across Multiple Time Periods

Swedish sense discovery, semantic change and target-sense classification for SemEval-2027 Task 3.

**Current main model: XLM-R only, Subtask 2 development CV F1 76.3276%.** Complete source, pinned environment, exact reproduction, training and inference instructions: [Assignment_3/best_xlmr/README.md](Assignment_3/best_xlmr/README.md). Assignment 3's default inference uses this model. Earlier results below are historical experiments.

The original model now supports all three evaluations through [original_xlmr_all_tasks](Assignment_3/original_xlmr_all_tasks/README.md): **66.9438% B-cubed F1 (1a)**, **0.422876 Spearman (1b)** and the unchanged **76.3276% binary CV F1 (2)**. These are separate Swedish development scores. [Sense/change controls](Assignment_3/original_xlmr_all_tasks/ABLATIONS.md) and [binary three-seed ablations](Assignment_3/best_xlmr/ABLATIONS.md) use distinct protocols.

### Interactive Web Workbench (`SemEval-SV Workbench`)

Launch the three-task dashboard, predicted sense/temporal explorer, task-specific ablations, corpus/error explorer and live Subtask 2 studio:

```powershell
python -B ui/server.py --open-browser
```

Serves at `http://127.0.0.1:8765/` with zero external CDN or extra Python framework dependencies (`ui/server.py`, `ui/data_service.py`, `ui/static/`).

The dashboard reads the saved original-model results directly. **Senses & Change** shows predicted cluster proportions and annotated/predicted adjacent-period Jensen–Shannon distances; **Ablations & Stats** separates 1a/1b controls from Subtask 2's three-seed estimates. Downloads include the exact metrics, cluster assignments and OOF binary predictions. The single-sentence studio remains Subtask 2, restricted to the original trained words. English display glosses do not change the Swedish evaluation language.

```powershell
python -B Assignment_3/original_xlmr_all_tasks/run.py evaluate
python -B Assignment_3/original_xlmr_all_tasks/ablations.py
python -B -m pytest -p no:cacheprovider tests/test_ui.py -q
```

Regenerate the saved artifacts before starting/restarting the dashboard. The sense/change controls expose trade-offs: a one-cluster baseline has high clustering F1 but zero temporal correlation, so no combined or universally best three-task score is claimed.

## Separate-fix evaluation — 28 November 2026

The best observed **official F1 is 0.725168 (72.52%)**, using inner-selected target-token/sentence features, minority weighting, an SVM blend and per-word thresholds. The matched document-only baseline is **0.680829 (68.08%)**, a gain of **4.43 percentage points**. The paired 10-word bootstrap interval for this gain is **[+1.22, +7.30] percentage points**; this remains a development-data comparison, with no hidden-test or new LOPO/LOLO result.

Each comparison uses the same five outer folds and three inner folds, grouping near-duplicate contexts. Thresholds and combined-model choices use outer-training inner OOF predictions only. The table uses a separate matched control where needed to isolate the changed feature.

| Change | Matched control F1 | Result F1 | Change (percentage points) |
| :--- | ---: | ---: | ---: |
| Minority weighting only | 68.08% | 68.48% | +0.40 |
| Training-selected threshold shrinkage only | 68.08% | 68.45% | +0.37 |
| Annotated offsets instead of lemma search, sentence + window model | 68.73% | 69.57% | +0.84 |
| Target-token pooling instead of mean pooling of the same offset window | 65.99% | 72.28% | +6.29 |
| Offset correction in the existing ensemble | 68.85% | 70.18% | +1.34 |
| Combined, selected inside training folds | 68.08% | **72.52%** | **+4.43** |

The offset correction changes 701 of 1,983 windows. Unchanged re-encoded windows agree with the original features (maximum absolute difference `3.82e-6`). Target-token pooling gives the largest isolated gain. Weighting, shrinkage selection and window corrections individually have paired bootstrap intervals that include zero. The combined model still loses F1 on `herre` and `skär` relative to the matched baseline.

The historical **68.73% document-only** and **70.06% ensemble** figures below were not reproduced by this run. A separate run through the original feature-store/model/CV function confirms the new **68.08% document-only baseline exactly**. Historical result files and representation caches are preserved. See [baseline audit](results/separate_fixes/baseline_direct_audit.json), [all results](results/separate_fixes/summary_all.csv), [protocol](results/separate_fixes/protocol_all.json), and [per-word predictions/diagnostics](results/separate_fixes/).

```powershell
python -B scripts/prepare_fix_features.py --batch-size 2
python -B scripts/evaluate_separate_fixes.py --threads 2
python -B -m pytest tests -q
```

The experiment uses the existing pinned XLM-R weights locally and writes separate feature caches, predictions and fold selections under `results/separate_fixes/`. `predict.py --model auto` still uses the document-only model; the 72.52% result is the combined CV experiment. The corrected-window ensemble can be used explicitly with `--model ensemble_xlmr_svm --dense_cache results/separate_fixes/features/offset_features.npz`.

The follow-up [comparison/leakage audit](results/separate_fixes/audit/audit.json) checks all 55 component caches, all 15 inner folds, and exhaustive full-text and offset-window pairs at Jaccard >= 0.80. It finds no cross-fold pairs at that threshold or shared sentence-ID prefixes. These checks do not establish independence of articles/sources or absence of pretrained-corpus contamination.

The controls answer different questions: target pooling gains **6.29 points against window mean pooling**, and **4.20 points against the normal full-sentence baseline**. The combined model adds just **0.24 points over target pooling alone**, with an unadjusted paired-word 95% interval **[-1.61, +2.04] points**. Its superiority over that stronger control is not established. All bootstrap intervals above condition on the same OOF predictions across ten words; they do not measure retraining or development-selection uncertainty. As a conservative sensitivity check, exact two-sided word sign-flip tests followed by Holm correction over the six original comparisons give adjusted p-values **0.1055** for pooling versus window mean and **0.1660** for combined versus the sentence baseline. None of the six comparisons passes 0.05 under that test family. The numerical gains are promising development evidence, rather than confirmed improvement on untouched data.

The audit also replays all 50 selected outer-test prediction sets from the saved component probabilities and recorded thresholds. Separate [inference probes](results/separate_fixes/audit/inference_probes.json) reproduced a live-cache bug where an existing `(word, sentence_id)` could reuse a stale cached embedding when the input text changed, and a `predict.py` split-label heuristic based only on directory paths. Both inference issues have now been fixed in `scripts/stage3_definition_matching.py` (exact text/context cache validation) and `scripts/predict.py` (content-based overlap checks against `train_dir`), while the saved CV results in `results/separate_fixes/` remain preserved as audited.

```powershell
python -B scripts/audit_fix_comparisons.py
```

## Historical experiments

> **SemEval-2027 Task 3** — Swedish development set  
> Phases complete: **EDA** ✅ | **Baseline A (Classical ML)** ✅ | **Baseline B (Frozen XLM-R)** ✅ | **Assignment 2 (Core Retrieval & Evaluation)** ✅ | **Assignment 3 Part 1 (Experiments & Statistics)** ✅ | **Subtask 2 SOTA Audit & Calibration** ✅  
> Methodological fixes applied: **Dynamic k-selection (Subtask 1)** ✅ | **Morphological ablation masking (Subtask 2)** ✅ | **Leak-free near-duplicate grouping** ✅ | **Train-only threshold calibration** ✅

---

## Historical Subtask 2 audit: Dense Definition Interaction Head

Following a rigorous audit of SemEval-2027 Task 3, Subtask 2 (across all **10 historical periods**, `1880-1883` to `2022-2023`), we eliminated near-duplicate data leakage, enforced strict 3-fold inner out-of-fold threshold calibration, and added temporal/lemma generalization tracking via **Dense Definition Interaction Modeling (XLM-R)**:

| Architecture | 5×5 Strict CV F1 | Nested CV F1 | Cross-Period LOPO | Net Gain vs Reference | 95% Bootstrap CI | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Old Leaked Hybrid** | — | 0.6057 | — | -0.0079 (-0.79%) | — | **Rejected** |
| **Baseline Linear SVM** | — | 0.6136 | 0.6219 | *Reference* | — | **Benchmark** |
| **Calibrated Linear SVM** | 0.6358 | — | — | +0.0222 vs Baseline | [+0.0100, +0.0348] | **Adopted** |
| **Dense XLM-R Definition Head** | **0.6809** | **0.6873** | 0.6743 | **+0.0451 vs Cal. SVM** | **[+0.0085, +0.0800]** | **Adopted (SOTA)** |
| **Exploratory Blend (Dual-Ctx + LemmaSVM)** | — | **0.7006** | **0.7168** | +0.0133 vs Dense XLM-R | [-0.0220, +0.0455] | **Exploratory** |

> **Unbiased Nested CV (`Dense_XLM-R`, Docs C=0.1)**: Official Macro-F1 **0.6873** | Pooled Macro-F1 **0.8346** | Accuracy **0.8457** | LOLO **0.3990**.

### Quickstart & Reproduction:
```powershell
# Run predictions on dev or unlabeled test data (gracefully falls back to Calibrated SVM if dense cache is absent)
python scripts/predict.py --data_dir data/raw/dev/SV --train_dir data/raw/dev/SV --output_path results/subtask2_predictions.jsonl --model auto

# Master reproduction script (runs all audit and benchmark stages)
python scripts/reproduce_all.py
```
Detailed audit, generalization analysis, shuffled-definition ablation findings, and stage breakdown: see [`results/FINAL_REPORT.md`](results/FINAL_REPORT.md).

---

### Historical Assignment 3 comparison package (`advanced_hybrid`, superseded by `best_xlmr`)

The earlier archived hybrid model is preserved in `Assignment_3/runs/advanced_hybrid`. Its official F1 is **0.666339 ± 0.021437** across five grouped development splits. Pooled macro F1 is **0.828844** and accuracy is **0.844255**. These are distinct metrics; official F1 has not reached 0.8. The development splits were previously inspected, so these are not hidden-test results.

Use [Assignment 3 execution instructions](Assignment_3/RUNNING.md) and [historical model scores](Assignment_3/results/model_scores.csv). Default inference in `Assignment_3/scripts/infer.py` and `demo.py` now uses `Assignment_3/best_xlmr/artifacts/model.joblib`; pass `--checkpoint Assignment_3/runs/advanced_hybrid/checkpoints/seed_42.joblib` to invoke the historical hybrid explicitly. Baseline and ablation evidence remains in `Assignment_3/runs/completed` for the assignment comparisons. Discarded model trials and duplicate result packages have been removed.

Install dependencies with `python -m pip install -r requirements.txt`. Run commands from the repository root.

```powershell
# Default inference and demo now run the selected XLM-R model (pass --checkpoint to use advanced_hybrid).
python -B Assignment_3/scripts/infer.py --input Assignment_3/best_xlmr/demo_inputs.jsonl --output Assignment_3/results/demo_predictions.jsonl
python -B Assignment_3/scripts/demo.py

# Refresh historical comparison tables/check-replay (--legacy-package-zip builds the archived ZIP if needed).
python -B Assignment_3/scripts/finalize_results.py

python -B -m pytest tests Assignment_2/tests Assignment_3/tests -q
```

Earlier assignment source remains available:

- `src/eda/`: exploratory data processing and frozen embedding utilities.
- `src/baselines/` and `configs/baselines.yaml`: classical and frozen XLM-R baselines.
- `Assignment_2/`: BM25, dense retrieval, reciprocal rank fusion and evaluation.
- `Assignment_3/`: selected model, repeated-seed experiments, official evaluation, analysis tables, checkpoints and logs.
- `data/raw/dev/SV/`: original usages, definitions and labels; unchanged.

The fixed official evaluator is vendored with its pinned revision and hashes in `Assignment_3/vendor/official/`. It averages two-class macro F1 within each word, then across words. The five seeds are 42, 100, 2023, 2026 and 777. Exact-text grouping blocks duplicate contexts across training and evaluation; near-duplicate and source leakage are not ruled out.

No research paper, detailed report, slides or presentation is generated by the current Assignment 3 pipeline. Historical reports and retired source remain locally outside the final package.
