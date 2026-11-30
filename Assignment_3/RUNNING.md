# Running the main XLM-R-only model

Use [best_xlmr/README.md](best_xlmr/README.md) for complete installation and exact reproduction of **76.3276% official development CV F1**.

```powershell
python -B Assignment_3/best_xlmr/run.py reproduce --data-dir data/raw/dev/SV --allow-download
python -B Assignment_3/best_xlmr/run.py verify --data-dir data/raw/dev/SV
python -B Assignment_3/scripts/infer.py --input my_usages.jsonl --output my_predictions.jsonl
```

New-input inference requires `word`, `sentence_id`, `text`, `start`, `end`; offsets identify the annotated target occurrence. Defaults use the new XLM-R checkpoint. The commands below describe the retained historical comparison package; explicitly pass its checkpoint to use it.

The current verified archive is `Assignment_3/Assignment_3.zip`. It contains the entire Assignment 3 folder, including hidden files and caches; only ZIP files and temporary caches (`__pycache__`, `*.pyc`, `*.partial.npz`, `*.tmp`) are excluded. Extract into your project root. Dataset files and shared project dependencies outside Assignment 3 are not bundled. Encoder weights require the pinned download described in the main README (or an already-present workspace snapshot in `data/processed/eda/embeddings/`). Rebuild with `python -B Assignment_3/scripts/package_xlmr.py` (or pass `--manifest-only` to refresh `PACKAGE_MANIFEST.json` without creating the ZIP); all archived file hashes are verified.

## Historical comparison package commands

Run commands from the repository root with Python 3.10. Install `Assignment_3/requirements.txt`. The local `.deps` folder supplies `bcubed` on this checkout; it is also pinned in the requirements.

```powershell
# Inference defaults to the selected seed-42 checkpoint.
python -B Assignment_3/scripts/infer.py --checkpoint Assignment_3/runs/advanced_hybrid/checkpoints/seed_42.joblib --input Assignment_3/runs/completed/demo_inputs.jsonl --output Assignment_3/results/demo_predictions.jsonl
python -B Assignment_3/scripts/demo.py --checkpoint Assignment_3/runs/advanced_hybrid/checkpoints/seed_42.joblib --input Assignment_3/runs/completed/demo_inputs.jsonl

# Historical pipeline only: recomputes its analysis (pass --legacy-package-zip to also write final_package.zip).
# Use package_xlmr.py above to build the current main-model archive.
python -B Assignment_3/scripts/finalize_results.py

# Evaluate the selected model with the fixed official evaluator.
python -B Assignment_3/scripts/evaluate_predictions.py --gold Assignment_3/runs/advanced_hybrid/official/seed_42/gold/SV/subtask2.jsonl --predictions Assignment_3/runs/advanced_hybrid/official/seed_42/SV_subtask2.jsonl

python -B -m pytest tests Assignment_2/tests Assignment_3/tests -q
```

Input JSONL needs `word` and `text`. Optional fields are `sentence_id`, `pos` and `period_label`; omitted metadata uses the same defaults as the fitted model. Use `--checkpoint Assignment_3/runs/advanced_hybrid/checkpoints/seed_100.joblib` to select another fitted seed explicitly. Seed 42 is the fixed demo default, not a choice made by its test score. Baseline checkpoints remain available via an explicit `--checkpoint` path.

For a complete refit, run:

```powershell
# Add --allow-download only if the pinned public pretrained weights are absent.
python -B Assignment_3/scripts/prepare_representations.py --allow-download
python -B Assignment_3/scripts/run_complete_experiments.py
python -B Assignment_3/scripts/run_advanced_hybrid.py
```

The first experiment command reproduces all required baselines and original retrieval ablations. The second fits the selected word-aware hybrid procedure over five seeds and publishes the final package. It compares word-class-balanced linear models, per-lemma experts, RBF classifiers, gradient boosting and predefined ensembles. Vocabulary, SVD, scaling, heads and thresholds are fitted inside grouped training folds. All five choices are frozen before outer evaluation. The full candidate search traces are required selection evidence, not additional final models.

Historical deliverables are in `Assignment_3/results/`. The historical model's raw predictions, five checkpoints, split definitions, official-format files and measured resource logs are in `Assignment_3/runs/advanced_hybrid/`. Required baseline/ablation results and frozen caches are in `Assignment_3/runs/completed/`; they are comparison evidence. `Assignment_3/Assignment_3.zip` includes these alongside the current `best_xlmr/` model and ablations. Older ZIPs are excluded. Rebuild the package after creating new output files.

Public pretrained weights are external because of their size. Models are `intfloat/multilingual-e5-small` and `FacebookAI/xlm-roberta-base`, with exact revisions in `configs/complete_experiments.json`. Cache identities, model hashes and representation hashes are in `runs/completed/artifacts/`. New text requires those cached model weights; existing corpus inputs can use the packaged frozen representations.

The unmodified official scorer averages two-class macro F1 within each word, then across words. The selected model achieves **0.666339 ± 0.021437 official F1**, **0.828844 pooled macro F1**, and **0.844255 accuracy** across seeds 42, 100, 2023, 2026 and 777. Five overlapping development splits measure split sensitivity, not independent population-level replications. The data was inspected during model development; no untouched hidden-test score or statistically established superiority over the lexical SVM is claimed. Frozen label-free full-corpus retrieval references retain the documented transductive protocol.

Wall/CPU time, sampled RSS and actual artifact sizes are measured. Monetary and energy cost are unavailable. Exact-text grouping blocks duplicate contexts, while source/near-duplicate leakage and unseen-lemma generalization remain limitations. No paper, detailed report or slides are generated.
