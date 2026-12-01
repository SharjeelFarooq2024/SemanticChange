# Assignment 3: main XLM-R-only model

> **Final submission:** see [SUBMISSION.md](SUBMISSION.md) for the checklist → evidence map and execution order. The paper is in [report/assignment_3_paper/](../report/assignment_3_paper/), the paper analysis in [paper_analysis/](paper_analysis/), and the demo fallback in [demo/](demo/).

The main model is **XLM-R target-layer features + per-word polynomial SVM**, with recorded official grouped development CV F1 **0.7632764947919356 (76.3276%)**. The encoder is exclusively `FacebookAI/xlm-roberta-base`.

**Start here: [best_xlmr/README.md](best_xlmr/README.md)** for the exact configuration, pinned installation instructions, a one-command reproduction, full-data training, checkpoint verification and prediction on new inputs. The implementation and reference predictions are in [best_xlmr/](best_xlmr/).

**All three evaluations using the original model:** [original_xlmr_all_tasks/README.md](original_xlmr_all_tasks/README.md) adds sense clustering and temporal change around the unchanged original encoder/classifier. Swedish development results are **66.9438% B-cubed F1 (1a)**, **0.422876 Spearman (1b)** and the preserved **76.3276% binary CV F1 (2)**. Run `python -B Assignment_3/original_xlmr_all_tasks/run.py evaluate`.

[Ablation coverage and results](best_xlmr/ABLATIONS.md) maps the four original retrieval requirements to existing evidence and reports ten new matched controls for the final XLM-R classifier over three seeds. The full model's three-seed mean is **74.6037% (SD 1.4943 percentage points)**; 76.3276% is the reference-seed CV result.

```powershell
python -B Assignment_3/best_xlmr/run.py reproduce --data-dir data/raw/dev/SV --allow-download
python -B Assignment_3/scripts/infer.py --input my_usages.jsonl --output my_predictions.jsonl
```

The inference default now points to `best_xlmr/artifacts/model.joblib`. The reported 76.3276% is held-out development CV, not a final hidden-test result. The original required comparison systems remain as historical experiment evidence below.

The current archive is [Assignment_3.zip](Assignment_3.zip): the entire `Assignment_3` folder, including hidden files, local dependencies, caches, checkpoints, documentation, ablations and retained historical comparisons. Only ZIP files themselves are excluded to avoid nested archives. No folders from elsewhere in the project are bundled. Extract into your project root; the main model still requires the reference dataset at `data/raw/dev/SV/` (see its README). Pretrained encoder weights are downloaded at the pinned revision using `--allow-download`. [PACKAGE_MANIFEST.json](PACKAGE_MANIFEST.json) lists bundled file hashes. Rebuild with `python -B Assignment_3/scripts/package_xlmr.py`.

## Historical comparison package

The selected model is `advanced_hybrid`: official F1 **0.666339 ± 0.021437** over five grouped development splits, pooled macro F1 **0.828844**, accuracy **0.844255**. The official 0.8 target remains unmet; these reused development splits do not establish hidden-test performance.

- [results/model_scores.csv](results/model_scores.csv): selected model and required baseline/ablation comparisons.
- [results/](results/): seed statistics, paired tests, per-word metrics, quantified errors, representative examples, figure and JSON findings.
- [runs/advanced_hybrid/](runs/advanced_hybrid/): five fitted model checkpoints, predictions, official JSONL, frozen selections, grouped splits, hardware and measured resource logs.
- [runs/completed/](runs/completed/): retained baseline and ablation evidence, frozen representations and comparison analyses.
- The current XLM-R archive above also retains this historical comparison evidence.
- [RUNNING.md](RUNNING.md): execution, inference and verification commands.

The historical hybrid remains available through an explicit checkpoint path. Current inference and demo defaults use the XLM-R-only model above. Baselines and original retrieval ablations are retained for assignment comparisons; the older ZIP has been superseded by the current archive.

The official scorer is unmodified and pinned in `vendor/official/`. Official F1 and secondary metrics remain separate. The final paper is in [report/assignment_3_paper/](../report/assignment_3_paper/).
