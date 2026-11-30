# Ablations for the original three-task pipeline

These new controls cover the added sense-discovery and temporal components. The existing binary-classifier ablations retain their separate three-seed CV protocol. The main configuration and original binary checkpoints are unchanged.

## Subtasks 1a and 1b

All controls use the same 1,983 Swedish usages, periods, pinned XLM-R weights, and official scorer. Upper, middle and context views come from the same previously verified encoder passes. No new encoder extraction, gold sense-count selection or classifier training is performed. Settings and hypotheses are recorded in [ablations/plan.json](ablations/plan.json).

| Variant | 1a B-cubed F1 | 1b Spearman | ? F1 (points) | ? Spearman |
|---|---:|---:|---:|---:|
| full | 66.9438% | 0.422876 | +0.0000 | +0.000000 |
| upper_only | 71.7869% | 0.352430 | +4.8431 | -0.070447 |
| middle_only | 58.6606% | 0.389284 | -8.2833 | -0.033592 |
| context_pooling | 73.5390% | 0.333946 | +6.5951 | -0.088930 |
| fixed_two_clusters | 68.8402% | 0.428060 | +1.8964 | +0.005183 |
| one_cluster | 75.6342% | 0.000000 | +8.6903 | -0.422876 |

These are deterministic matched development controls, not repeated-seed estimates or significance tests. The full control exactly reproduces the main cluster assignments. All 127 original package files retain their hashes.

Interpretation:

- Context pooling and upper layers alone improve B-cubed F1 while reducing temporal correlation relative to the reference.
- The single-cluster control has the highest B-cubed F1 in this comparison but predicts no semantic change. B-cubed alone is not evidence of a useful temporal model.
- Fixing two clusters slightly improves both development metrics. This is an observed control result, not an independent final-test gain; it does not replace the frozen reference.
- The task-specific results do not support claiming that the full reference is best on every evaluation.

## Subtask 2

The unchanged [binary model ablations](../best_xlmr/ABLATIONS.md) cover ten component removals across seeds 42, 100 and 2026. Their full-model mean is 74.6037% with SD 1.4943 percentage points. The 76.3276% headline is the reference-seed score, not that mean. None of the ten comparisons passes Holm-adjusted p < 0.05. These classifiers do not use the task-1 clustering output; task-1 ablations leave task 2 unchanged.

## Reproduce and inspect

```powershell
python -B Assignment_3/original_xlmr_all_tasks/ablations.py
python -B ui/server.py --open-browser
```

The dashboard displays both protocols in separate tables. Raw predictions for each task-1 control, official scores, source hashes and preservation checks are under [ablations/](ablations/).
