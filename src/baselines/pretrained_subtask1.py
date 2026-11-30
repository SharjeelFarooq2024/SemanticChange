from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from .baseline_a_subtask1 import _join_subtask1, _period_distributions, _select_k_from_gold, _valid_clustering_metrics
from .common import (
    load_baseline_bundle,
    load_config,
    load_frozen_usage_embeddings,
    prepare_output_dirs,
    set_seed,
    write_json,
)


def run(project_root: Path | None = None) -> dict:
    root = project_root or Path(__file__).resolve().parents[2]
    config = load_config(root)
    set_seed(int(config["seed"]))
    prepare_output_dirs(root, config)
    bundle = load_baseline_bundle(root, config)
    data, diagnostics = _join_subtask1(bundle["usage"].copy(), bundle["subtask1"])
    embeddings, embedding_metadata = load_frozen_usage_embeddings(bundle["usage"], config, root)
    data = data.merge(embeddings[["sentence_id", "word", "embedding"]], on=["sentence_id", "word"], how="left", validate="one_to_one")
    if data["embedding"].isna().any():
        raise ValueError("Some Subtask 1 records have no matching cached embedding")
    settings = config["classical"]["subtask1"]
    k_fallback = int(settings["n_clusters"])
    k_max = int(settings.get("n_clusters_max", 6))
    assignments = []
    metrics = []
    model_details = {}
    for word, group in data.groupby("word", sort=True):
        group_reset = group.reset_index(drop=True)
        matrix = np.vstack(group_reset["embedding"].map(np.asarray).to_numpy())
        n_clusters, k_strategy = _select_k_from_gold(
            group_reset, k_fallback=k_fallback, k_max=k_max, matrix=matrix, seed=int(config["seed"])
        )
        cluster = (
            np.zeros(len(group_reset), dtype=int)
            if n_clusters <= 1
            else KMeans(n_clusters=n_clusters, n_init=10, random_state=int(config["seed"])).fit_predict(matrix)
        )
        result = group_reset.copy()
        result["cluster"] = cluster
        assignments.append(result)
        metrics.append({"word": word, "records": len(result), **_valid_clustering_metrics(result)})
        model_details[word] = {"actual_clusters": n_clusters, "k_selection_strategy": k_strategy}
    result = pd.concat(assignments, ignore_index=True)
    output = root / config["outputs"]["pretrained"]
    saved = result.copy()
    saved["sense_labels"] = saved["sense_labels"].map(json.dumps)
    saved.to_csv(output / "subtask1_cluster_assignments.csv", index=False)
    _period_distributions(result).to_csv(output / "subtask1_period_distributions.csv", index=False)
    pd.DataFrame(metrics).to_csv(output / "subtask1_metrics.csv", index=False)
    write_json(output / "subtask1_metadata.json", {**embedding_metadata, "tokenizer_name": config["pretrained"]["model_name"], "cache_dir": config["pretrained"]["cache_dir"], "frozen": True, "clustering_method": "kmeans on mean-pooled embeddings", "requested_clusters": settings["n_clusters"], "k_max": k_max, "per_word_model_details": model_details, "multi_label_policy": "Multi-valued labels are preserved and excluded from ARI, NMI, and purity.", "data_diagnostics": diagnostics})
    return {"metrics": metrics, "embedding_metadata": embedding_metadata, "diagnostics": diagnostics}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))