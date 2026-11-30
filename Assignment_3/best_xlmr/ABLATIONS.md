# Ablation coverage for the final XLM-R model

## Original Assignment 2 plan

The four original retrieval axes have recorded results. They remain evidence for the original retrieval system; they do not automatically explain the final supervised word-specific classifier.

| Original axis | Existing evidence | Applicability to final classifier |
|---|---|---|
| Candidate scope: per-word vs global | `Assignment_2/outputs/evaluation/ablation_scope.csv`; completed hypothesis table | Retrieval-specific. New shared-classifier control separately tests classifier specialization. |
| Encoder backbone: multilingual E5 vs XLM-R | `Assignment_3/runs/completed/tables/ablation_hypotheses.csv` (`encoder_backbone`) | Historical comparison retained. New experiments and the main model use XLM-R only. |
| RRF smoothing: 10, 30, 60, 100 | `Assignment_2/outputs/evaluation/ablation_fusion_k.csv`; completed hypothesis table | Original retrieval system uses RRF; final classifier has no RRF component. |
| Rank cutoff: fixed K=50 vs training-selected K | Completed hypothesis table and repeated-seed tables | Retained for retrieval. New score-threshold controls test the final classifier. |

[Original plan](../../report/assignment_2/sections/04_ablation_plan.tex) · [Completed retrieval hypotheses/results](../runs/completed/tables/ablation_hypotheses.csv)

Changing the model architecture and evaluation protocol required new matched controls. Merely retraining an identical configuration would not require repeating unrelated retrieval ablations. The paper should describe the final classifier as an extension/deviation from the original retrieval proposal and keep the two experimental protocols separate.

## New matched final-model ablations

All variants use the same 1,983 usages, pinned frozen XLM-R revision, 160-character context radius, near-duplicate grouping, official metric and outer/inner splits. Seeds are **42, 100 and 2026**. Model changes and hypotheses are declared in [ablations/plan.json](ablations/plan.json). No ablation is used to replace or retune the frozen main model.

Each seed runs five outer folds with three training-only inner folds for threshold calibration. Frozen encoder features are label-free. Target and whole-window pooling controls come from the **same encoder forward passes and layer groups**. Both feature blocks are L2-normalized after concatenation.

| Variant | Mean official F1 (%) | SD over split seeds (points) | Change vs full (points) |
|---|---:|---:|---:|
| full | 74.6037 | 1.4943 | +0.0000 |
| upper_only | 73.4605 | 1.7589 | -1.1432 |
| middle_only | 73.0958 | 1.0296 | -1.5079 |
| context_pooling | 71.5874 | 1.4598 | -3.0164 |
| linear_kernel | 73.4960 | 0.5600 | -1.1078 |
| no_class_balance | 73.8111 | 1.4501 | -0.7927 |
| no_scaling | 71.5394 | 0.4608 | -3.0644 |
| shared_classifier | 70.8795 | 0.6041 | -3.7242 |
| fixed_threshold | 71.3431 | 0.8800 | -3.2606 |
| global_threshold | 72.5864 | 2.1187 | -2.0173 |
| local_threshold | 74.6790 | 0.3200 | +0.0753 |

## Interpretation

- Keeping both layer groups improves the three-seed mean relative to either block alone. Both removals lose F1 on every seed.
- Target-subword pooling, within-word scaling and separate classifiers improve the mean relative to their matched removal controls. These are observed effects; they are not claims of established population-level superiority.
- Polynomial interactions and class balancing help the mean but do not win on every seed.
- Training-only calibration improves the mean relative to a fixed score cutoff of 0.5. A single global cutoff also underperforms the full model on every seed.
- The shrinkage hypothesis is **not supported consistently**: local thresholds without shrinkage improve the mean by only 0.0753 points and have lower observed split-seed SD, but lose on the reference seed. This small, uncertain effect does not change the frozen main configuration.
- The shared-classifier control retains word-specific scaling and within-word class-balanced sample weights. It removes separate SVM heads, not all word information. Its automatic gamma is fitted on the shared training matrix.
- Feature removal changes the fitted scaler/kernel geometry as part of the component interaction; all learned preprocessing is refitted strictly inside training folds.

## Reporting the score correctly

The reference configuration reproduces **76.32764947919356%** on seed 42. The same full model scores **73.80428245576830%** on seed 100 and **73.67924531532927%** on seed 2026. Report the repeated-run mean as **74.60372575009705% ± 1.4942701694903854 percentage points** (sample SD), alongside the reference score. Do not call the reference value a three-seed mean or a final hidden-test score.

The seeds reuse the same development rows and have overlapping training sets. Word bootstrap intervals and exact word sign-flip tests in `summary.csv` are conditional sensitivity analyses. None of the ten comparisons reaches 0.05 after Holm correction. These statistics do not capture independent retraining-population or final-test uncertainty.

## Reproduce

From the repository root, after following the installation instructions in [README.md](README.md):

```powershell
python -B Assignment_3/best_xlmr/run.py reproduce --data-dir data/raw/dev/SV --allow-download
python -B Assignment_3/best_xlmr/ablations.py --data-dir data/raw/dev/SV --seeds 42 100 2026 --save-checkpoints
```

Use the virtual-environment Python path shown in the README. Feature extraction prepares both target and context pooling views in one label-free pass. Existing verified caches are reused. If an older cache lacks pooling controls, run `reproduce --force-features` once.

`--save-checkpoints` saves fitted ablation classifiers for primary seed 42 under `ablations/checkpoints/`. Other seeds preserve predictions, settings and calibration traces; they can be refitted with the same command. Threshold-only controls share the full-model heads. The selected full-data prediction model remains `artifacts/model.joblib`; ablation checkpoints are research artifacts, not drop-in full-data prediction checkpoints.

## Saved evidence

- [Plan and hypotheses](ablations/plan.json)
- [Summary, uncertainty and corrected tests](ablations/summary.csv)
- [Per-seed official and secondary metrics](ablations/seed_metrics.csv)
- [Per-word metrics](ablations/per_word.csv)
- [Training-only calibration traces](ablations/calibrations.json)
- [Predictions](ablations/predictions/)
- [Primary-seed checkpoints](ablations/checkpoints/)
