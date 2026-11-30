"""Matched controls for the added sense-discovery and temporal components."""
import json
import os
from pathlib import Path
import sys

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")
sys.dont_write_bytecode = True
BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parent))

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import squareform
from sklearn.preprocessing import normalize

from original_xlmr_all_tasks.pipeline import (
    ORIGINAL, ROOT, discover, export_subtask1, official_scorer,
    original_training_features, settings, sha256, snapshot_original,
    verify_original_unchanged, write_json,
)


def control_clusters(frame, features, control):
    result = frame[["word", "sentence_id"]].copy()
    result["cluster"] = 0
    if control == "one_cluster":
        return result
    for _,part in frame.groupby("word", sort=True):
        idx = part.index.to_numpy()
        idx = idx[np.argsort(frame.loc[idx, "sentence_id"].to_numpy())]
        vectors = normalize(features[idx])
        distance = np.clip(1-vectors @ vectors.T, 0, 2)
        np.fill_diagonal(distance, 0)
        tree = linkage(squareform(distance, checks=False), method="average")
        result.loc[idx, "cluster"] = cut_tree(tree, n_clusters=[2])[:, 0]
    return result


def main():
    before = snapshot_original()
    frame, full = original_training_features(ROOT / "data/raw/dev/SV")
    source = ORIGINAL / "artifacts/features.npz"
    with np.load(source, allow_pickle=False) as cached:
        upper = normalize(cached["upper"])
        middle = normalize(cached["middle"])
        context = cached["context_features"]
    plan = {
        "tasks": ["1a", "1b"], "dataset": "Swedish development; same 1983 usages and periods",
        "parameters": settings()["subtask1"], "new_encoder_passes": 0, "classifier_retraining": False,
        "subtask2_ablations": "../best_xlmr/ablations/summary.csv (separate three-seed grouped CV protocol)",
        "hypotheses": {
            "full": "Reference: upper and middle target layers with unlabeled cluster-count selection.",
            "upper_only": "Remove the middle target-layer block.",
            "middle_only": "Remove the upper target-layer block.",
            "context_pooling": "Replace target-subword pooling with mean pooling of the same context/layers.",
            "fixed_two_clusters": "Replace unlabeled cluster-count selection with a fixed count of two, without gold sense counts.",
            "one_cluster": "Degenerate control: remove sense separation; predicted temporal change is zero.",
        },
        "interpretation": "Matched deterministic development controls; no seed SD, retraining uncertainty or significance claim. Task 2 is not rerun or changed.",
    }
    output = BASE / "ablations"
    output.mkdir(exist_ok=True)
    write_json(output / "plan.json", plan)
    official = official_scorer()
    rows = []
    variants = {"full": full, "upper_only": upper, "middle_only": middle,
                "context_pooling": context, "fixed_two_clusters": full, "one_cluster": full}
    for variant, features in variants.items():
        if variant in {"fixed_two_clusters", "one_cluster"}:
            clusters = control_clusters(frame, features, variant)
        else:
            clusters, _ = discover(frame, features)
        path = output / f"{variant}_subtask1.jsonl"
        export_subtask1(frame, clusters, path)
        score1, score2 = official.evaluate_subtask1(ROOT / "data/raw/dev/SV/subtask1.jsonl", path)
        row = {"variant": variant, "hypothesis": plan["hypotheses"][variant],
               "bcubed_f1": score1["fcubed"], "bcubed_precision": score1["precision"],
               "bcubed_recall": score1["recall"], "spearman": score2,
               "predicted_clusters_total": int(clusters.groupby("word").cluster.nunique().sum())}
        if variant == "full":
            main = pd.read_csv(BASE / "results/swedish/SV_cluster_assignments.csv")
            if not np.array_equal(clusters.cluster, main.cluster):
                raise AssertionError("Ablation full control differs from frozen main predictions")
        rows.append(row)
        print(f"{variant}: B-cubed F1={score1['fcubed']:.6f}, Spearman={score2:.6f}", flush=True)
    baseline = rows[0]
    for row in rows:
        row["bcubed_delta"] = row["bcubed_f1"]-baseline["bcubed_f1"]
        row["spearman_delta"] = row["spearman"]-baseline["spearman"]
    pd.DataFrame(rows).to_csv(output / "summary.csv", index=False)
    write_json(output / "results.json", {"plan": plan, "variants": rows,
        "source_features_sha256": sha256(source), "full_predictions_match_main": True,
        "original_package": verify_original_unchanged(before),
        "official_scorer_sha256": sha256(BASE.parent / "vendor/official/evaluation.py")})


if __name__ == "__main__":
    main()
