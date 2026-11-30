# Original XLM-R model extended to all three evaluations

| Evaluation | Swedish development result |
|---|---:|
| Subtask 1a: mean per-word B-cubed F1 | **66.9438%** |
| Subtask 1b: semantic-change Spearman | **0.422876** |
| Subtask 2: mean per-word binary macro-F1 | **76.3276%** |

The corpus contains **1983 usages and 10 Swedish words**. The official temporal score covers **60 adjacent-period pairs** with at least ten usages in both periods. These are three separate scores, not a combined score.

## What changed

The original frozen target embeddings now also feed label-free average-linkage cosine clustering. Anonymous cluster proportions across periods produce Jensen-Shannon distances for temporal change. Cluster counts use only unlabeled silhouette separation, with fixed settings recorded in `config.json`. No gold sense IDs or gold sense count choose clusters.

The binary branch loads the exact original fitted SVMs, scalers and thresholds. It is neither retrained nor replaced with the shared/general model. There is no PCA, whitening, English-trained metric or new pretrained encoder in this pipeline.

## Evaluation and preservation

- Subtask 1a and 1b use joint, transductive sense discovery over the unlabeled development corpus. Their scores come from the unmodified pinned official evaluator, including ambiguous gold label sets and minimum period support.
- Subtask 2 replays all five original outer-fold checkpoints. All **1983 held-out predictions** agree exactly with the original reference, with **zero disagreements** and no near-duplicate group overlap.
- The original full-data checkpoint is used for future inference. Its predictions on training-overlapping usages are not reported as a held-out F1.
- **All 127 original package files** have identical SHA256s before and after evaluation and inference.
- **Eight targeted tests pass**, covering clustering, label/period independence, input ordering, temporal distances, unsupported binary words, the saved original demo and stale-ID cache protection.
- A real four-row CLI inference run produced all task outputs, with binary predictions exactly matching the original saved demo. Metadata identifies all four rows as training-context overlaps and reports no test score.

Original full-data checkpoint SHA256:

```text
08a46eb6c815823862182ee967f60ce405df10723306851aa22f2d035999615e
```

## Limits

These are Swedish development results, with different evaluation protocols for sense induction and binary classification. They do not establish hidden-test performance, a combined three-task score, or performance across all six languages. Earlier architecture selection also used this development data.

Sense discovery and temporal change can process unseen words. The original binary classifier still needs a trained head for each target word; unsupported words are rejected rather than assigned invented predictions. Clusters may reflect topic or syntax and are anonymous/corpus-specific. New, unlabeled inference inputs receive outputs but no measured F1.

Run:

```powershell
python -B Assignment_3/original_xlmr_all_tasks/run.py evaluate
python -B Assignment_3/original_xlmr_all_tasks/run.py predict --input my_usages.jsonl --output Assignment_3/original_xlmr_all_tasks/results/my_data --language SV
```

Full setup, usage and output descriptions: [README.md](README.md). Exact metrics and verification: [results/swedish/metrics.json](results/swedish/metrics.json).
