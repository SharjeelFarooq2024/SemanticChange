"""All three task outputs using original XLM-R features and binary checkpoints."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(variable, "1")
sys.dont_write_bytecode = True
BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
sys.path.insert(0, str(BASE.parent))

from original_xlmr_all_tasks.pipeline import (
    ORIGINAL, check_task2_support, classify_original, discover, export_subtask1,
    export_subtask2, input_features, official_scorer, original_bundle,
    original_training_features, read_inputs, replay_original_oof, settings,
    sha256, snapshot_original, temporal_outputs, verify_original_unchanged, write_json,
)


def write_sense_outputs(frame, features, output, language):
    clusters, choices = discover(frame, features)
    clusters.to_csv(output / f"{language}_cluster_assignments.csv", index=False)
    export_subtask1(frame, clusters, output / f"{language}_subtask1.jsonl")
    change, proportions = temporal_outputs(frame, clusters)
    change.to_csv(output / f"{language}_temporal_change.csv", index=False)
    proportions.to_csv(output / f"{language}_sense_distributions.csv", index=False)
    write_json(output / f"{language}_cluster_selection.json", choices)
    return clusters


def evaluate(args):
    import numpy as np
    import pandas as pd
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    before = snapshot_original()
    write_json(output / "original_files_before.json", before)
    frame, features = original_training_features(args.data_dir)
    clusters = write_sense_outputs(frame, features, output, "SV")
    predictions, replay = replay_original_oof(frame, features)
    binary = output / "SV_subtask2.jsonl"
    export_subtask2(frame, predictions, binary)
    original_predictions = pd.read_csv(ORIGINAL / "results/predictions.csv")
    original_predictions.to_csv(output / "SV_subtask2_oof_predictions.csv", index=False)
    official = official_scorer()
    task1a, task1b = official.evaluate_subtask1(args.data_dir / "subtask1.jsonl", output / "SV_subtask1.jsonl")
    task2 = official.evaluate_subtask2(args.data_dir / "subtask2.jsonl", binary)
    if not np.isclose(task2, settings()["subtask2"]["expected_reference_f1"], rtol=0, atol=1e-12):
        raise AssertionError("Original reference F1 changed")
    from evaluation_utils import calculate_JSD_distances, load_subtask1_labels
    predicted_counts, gold_counts, predicted_labels, gold_labels = load_subtask1_labels(
        output / "SV_subtask1.jsonl", args.data_dir / "subtask1.jsonl")
    gold_changes = calculate_JSD_distances(gold_counts)
    eligible = official.filter_jsd_by_min_instances(gold_changes, gold_counts, min_instances=10)
    per_word = []
    for word, part in frame.groupby("word", sort=True):
        keys = [f"{word};{sid}" for sid in part.sentence_id]
        clustering = official.compute_bcubed({key: gold_labels[key] for key in keys},
                                             {key: predicted_labels[key] for key in keys}, word)
        selected = clusters[clusters.word == word]
        per_word.append({"word": word, "rows": len(part), "predicted_clusters": selected.cluster.nunique(),
                         "bcubed_precision": clustering["precision"], "bcubed_recall": clustering["recall"],
                         "bcubed_f1": clustering["fcubed"]})
    pd.DataFrame(per_word).to_csv(output / "SV_subtask1_per_word.csv", index=False)
    # A second inference pass verifies determinism and that extra gold fields
    # cannot change task-1 predictions; clustering sees vectors and IDs only.
    replayed_clusters, _ = discover(frame.assign(label=-999, sense_id="invalid_gold"), features)
    np.testing.assert_array_equal(clusters.cluster, replayed_clusters.cluster)
    protection = verify_original_unchanged(before)
    result = {"pipeline": settings()["name"], "dataset": str(args.data_dir), "language": "SV",
        "rows": len(frame), "words": int(frame.word.nunique()),
        "encoder": "FacebookAI/xlm-roberta-base", "original_feature_transform": "none",
        "new_training_performed": False, "general_xlmr_model_used": False,
        "subtask1a": {**task1a, "scope": "Label-free transductive clustering of all reference usages; development evaluation"},
        "subtask1b": {"spearman": task1b, "eligible_adjacent_period_pairs": len(eligible),
                        "minimum_instances_per_period": 10, "scope": "Official adjacent-period Jensen-Shannon distance ranking"},
        "subtask2": {"official_f1": task2, "scope": "Original five outer folds, training-only three-fold inner calibration; not hidden test",
                      **replay},
        "verification": {"original_package": protection, "cluster_replay_rows": len(frame),
                         "gold_label_changes_do_not_affect_clustering": True,
                         "checkpoint_sha256": sha256(ORIGINAL / "artifacts/model.joblib"),
                         "official_scorer_sha256": sha256(BASE.parent / "vendor/official/evaluation.py")},
        "limitations": ["There is no combined score across the three evaluations.",
            "Clustering is added processing, not a sense model learned by the original SVM.",
            "Subtask 2 still requires a trained head for each target word; no unseen-word/language claim.",
            "Silhouette clusters may follow topic or syntax rather than meaning.",
            "The original architecture and data were inspected in development; no untouched final-test claim."]}
    write_json(output / "metrics.json", result)
    print(json.dumps(result, indent=2), flush=True)


def predict(args):
    frame = read_inputs(args.input)
    # Never silently substitute the newer shared classifier for unsupported words.
    bundle = original_bundle() if "2" in args.tasks else None
    if bundle is not None:
        check_task2_support(frame, bundle)
    before = snapshot_original()
    args.output.mkdir(parents=True, exist_ok=True)
    features = input_features(frame, args.output / "features.npz", args.reference_dir,
                              model_dir=args.model_dir, allow_download=args.allow_download)
    report = {"input_rows": len(frame), "tasks_requested": args.tasks, "evaluation_performed": False,
              "original_feature_transform": "none"}
    if "1" in args.tasks:
        write_sense_outputs(frame, features, args.output, args.language)
    if bundle is not None:
        labels, metadata = classify_original(frame, features, bundle)
        export_subtask2(frame, labels, args.output / f"{args.language}_subtask2.jsonl")
        report["subtask2"] = metadata
    report["original_package"] = verify_original_unchanged(before)
    write_json(args.output / "inference_metadata.json", report)
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("evaluate", help="Score the original Swedish data on all three evaluations")
    p.add_argument("--data-dir", type=Path, default=ROOT / "data/raw/dev/SV")
    p.add_argument("--output", type=Path, default=BASE / "results/swedish")
    p.set_defaults(handler=evaluate)
    p = sub.add_parser("predict", help="Produce task outputs using original features/checkpoints")
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, default=BASE / "results/inference")
    p.add_argument("--reference-dir", type=Path, default=ROOT / "data/raw/dev/SV")
    p.add_argument("--language", default="SV", help="Output file prefix; process one language per invocation")
    p.add_argument("--tasks", nargs="+", choices=["1", "2"], default=["1", "2"], help="1 produces both 1a and 1b; 2 uses original binary heads")
    p.add_argument("--model-dir", type=Path)
    p.add_argument("--allow-download", action="store_true")
    p.set_defaults(handler=predict)
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
