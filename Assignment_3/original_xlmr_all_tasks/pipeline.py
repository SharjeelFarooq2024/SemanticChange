"""Task 1 additions around the original encoder and unchanged task 2 model."""
from __future__ import annotations

from collections import Counter, defaultdict
import importlib.util
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

BASE = Path(__file__).resolve().parent
ORIGINAL = BASE.parent / "best_xlmr"
ROOT = BASE.parents[1]
sys.path.insert(0, str(BASE.parent))

from best_xlmr.features import cached_features, feature_identity, prepare_features, resolve_model
from best_xlmr.pipeline import (
    apply_calibration, fingerprint, input_identity, load_training,
    near_duplicate_groups, sha256, training_context_hashes, validate_usages, write_json,
)


def settings():
    return json.loads((BASE / "config.json").read_text(encoding="utf-8"))


def original_settings():
    return json.loads((ORIGINAL / "config.json").read_text(encoding="utf-8"))


def snapshot_original():
    files = [p for p in ORIGINAL.rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    return {p.relative_to(ORIGINAL).as_posix(): sha256(p) for p in sorted(files)}


def verify_original_unchanged(before):
    after = snapshot_original()
    if after != before:
        changed = sorted(set(before) ^ set(after) | {p for p in before.keys() & after.keys() if before[p] != after[p]})
        raise AssertionError(f"Original package changed: {changed}")
    return {"files_checked": len(after), "changed_files": 0}


def original_training_features(data_dir):
    cfg = original_settings()
    data_dir = Path(data_dir)
    if sha256(data_dir / "usages.jsonl") != cfg["reference"]["usages_sha256"]:
        raise ValueError("Original CV checkpoints apply only to the exact reference usages")
    if sha256(data_dir / "subtask2.jsonl") != cfg["reference"]["labels_sha256"]:
        raise ValueError("Reference binary labels changed; original CV score cannot be reused")
    frame = load_training(data_dir)
    features = cached_features(ORIGINAL / "artifacts/features.npz", frame, cfg)
    if features is None:
        raise ValueError("Verified original feature cache is missing; reproduce best_xlmr first")
    return frame, features


def read_inputs(path):
    frame = pd.read_json(Path(path), lines=True)
    if "word" not in frame and "lemma" in frame:
        frame = frame.rename(columns={"lemma": "word"})
    if "sentence_id" not in frame and {"word", "text", "start", "end"}.issubset(frame):
        frame["sentence_id"] = [f"input_{i}_{fingerprint({k: r[k] for k in ['word','text','start','end']})[:16]}"
                                for i,r in enumerate(frame.to_dict("records"))]
    frame = validate_usages(frame)
    if "period_label" not in frame and "year" in frame:
        frame["period_label"] = frame.year.astype(str)
    return frame


def input_features(frame, cache, reference_dir, model_dir=None, allow_download=False):
    cfg = original_settings()
    old = cached_features(cache, frame, cfg)
    if old is not None:
        return old
    reference, vectors = original_training_features(reference_dir)
    lookup = {fingerprint(row): i for i,row in enumerate(input_identity(reference))}
    keys = [fingerprint(row) for row in input_identity(frame)]
    if all(key in lookup for key in keys):
        result = vectors[[lookup[key] for key in keys]]
        cache = Path(cache)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, features=result)
        write_json(cache.with_suffix(".json"), {"identity": feature_identity(frame, cfg),
            "features_sha256": sha256(cache), "source": "Content-verified original target features",
            "labels_used": False, "transformation": "none"})
        return result
    # Use precisely the original extractor. Every generated cache stays in the
    # new output folder; the original package and checkpoint are read-only.
    try:
        folder = resolve_model(cfg, model_dir=model_dir, allow_download=False)
    except FileNotFoundError:
        if not allow_download:
            raise
        folder = Path(model_dir) if model_dir else BASE / "model_cache" / cfg["encoder"]["revision"]
    return prepare_features(frame, cfg, cache, model_dir=folder, allow_download=allow_download)


def cluster_one(features, config):
    vectors = np.asarray(features)
    if vectors.ndim != 2 or not len(vectors) or not np.isfinite(vectors).all():
        raise ValueError("Supply a nonempty finite target-feature matrix")
    if np.any(np.linalg.norm(vectors, axis=1) == 0):
        raise ValueError("Zero target vectors cannot be compared with cosine distance")
    n = len(vectors)
    if n < 3:
        return np.zeros(n, dtype=int), {"clusters": 1, "reason": "Fewer than three usages; silhouette undefined"}
    vectors = normalize(vectors)
    distances = np.clip(1-vectors @ vectors.T, 0, 2)
    np.fill_diagonal(distances, 0)
    tree = linkage(squareform(distances, checks=False), method=config["linkage"])
    ks = list(range(2, min(config["max_clusters"], n-1)+1))
    partitions = cut_tree(tree, n_clusters=ks)
    curve, best_score, labels = [], -1.0, np.zeros(n, dtype=int)
    for column,k in enumerate(ks):
        current = partitions[:, column]
        if not 1 < len(np.unique(current)) < n:
            continue
        score = float(silhouette_score(distances, current, metric="precomputed"))
        curve.append({"clusters": k, "silhouette": score})
        if score > best_score:
            best_score, labels = score, current.copy()
    if best_score < config["minimum_silhouette"]:
        labels = np.zeros(n, dtype=int)
    return labels.astype(int), {"clusters": int(len(np.unique(labels))), "silhouette": best_score,
                               "selection_curve": curve, "gold_labels_used": False}


def discover(frame, features, config=None):
    config = settings()["subtask1"] if config is None else config
    result = frame[["word", "sentence_id"]].copy()
    result["cluster"] = -1
    decisions = {}
    grouping = ["language", "word"] if "language" in frame else "word"
    for key,part in frame.groupby(grouping, sort=True):
        idx = part.index.to_numpy()
        idx = idx[np.argsort(frame.loc[idx, "sentence_id"].to_numpy())]
        labels, decision = cluster_one(features[idx], config)
        result.loc[idx, "cluster"] = labels
        name = ":".join(map(str,key)) if isinstance(key,tuple) else str(key)
        decisions[name] = decision
    if (result.cluster < 0).any():
        raise AssertionError("Incomplete sense assignments")
    return result, decisions


def original_bundle():
    path = ORIGINAL / "artifacts/model.joblib"
    expected = settings()["subtask2"]["checkpoint_sha256"]
    if sha256(path) != expected:
        raise ValueError("Original full-data checkpoint checksum mismatch")
    return joblib.load(path)


def check_task2_support(frame, bundle):
    missing = sorted(set(frame.word)-set(bundle["model"].heads))
    if missing:
        raise ValueError(f"Original Subtask 2 has no trained heads for {missing}. Use --tasks 1 for sense discovery/change only.")


def classify_original(frame, features, bundle=None):
    bundle = original_bundle() if bundle is None else bundle
    check_task2_support(frame, bundle)
    with threadpool_limits(limits=bundle["config"]["evaluation"]["numerical_threads"]):
        scores = bundle["model"].predict_scores(features, frame.word.to_numpy())
    predictions = apply_calibration(frame.word.to_numpy(), scores, bundle["calibration"])
    known = set(bundle["training_context_hashes"])
    return predictions, {"checkpoint_sha256": settings()["subtask2"]["checkpoint_sha256"],
                         "training_context_overlap_rows": sum(key in known for key in training_context_hashes(frame)),
                         "held_out_score_measured": False}


def replay_original_oof(frame, features):
    table = pd.read_csv(ORIGINAL / "results/predictions.csv")
    if list(zip(table.word,table.sentence_id)) != list(zip(frame.word,frame.sentence_id)):
        raise ValueError("Original OOF row identities differ")
    np.testing.assert_array_equal(table.label, frame.label)
    groups = near_duplicate_groups(frame.text.tolist(), original_settings()["evaluation"]["near_duplicate_jaccard"])
    np.testing.assert_array_equal(groups, table.near_dup)
    prediction = np.full(len(frame), -1, dtype=int)
    for fold in sorted(table.outer_fold.unique()):
        path = ORIGINAL / "artifacts/folds" / f"fold_{fold}.joblib"
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if sha256(path) != meta["checkpoint_sha256"]:
            raise ValueError("Original fold checkpoint checksum mismatch")
        bundle = joblib.load(path)
        test = np.flatnonzero(table.outer_fold.to_numpy() == fold)
        with np.load(path.with_name(path.stem+"_oof.npz"), allow_pickle=False) as split:
            np.testing.assert_array_equal(split["test_indices"], test)
            if set(groups[split["train_indices"]]) & set(groups[test]):
                raise AssertionError("Original fold group overlap")
        with threadpool_limits(limits=2):
            scores = bundle["model"].predict_scores(features[test], frame.word.to_numpy()[test])
        prediction[test] = apply_calibration(frame.word.to_numpy()[test], scores, bundle["calibration"])
    np.testing.assert_array_equal(prediction, table.prediction)
    reference = pd.read_csv(ORIGINAL / "reference/predictions.csv")
    np.testing.assert_array_equal(prediction, reference.prediction)
    return prediction, {"folds_replayed": 5, "rows_replayed": len(frame),
                         "original_prediction_disagreements": 0, "group_overlap": 0}


def official_scorer():
    folder = BASE.parent / "vendor/official"
    for extra in (folder, BASE.parent / ".deps"):
        sys.path.insert(0, str(extra))
    spec = importlib.util.spec_from_file_location("original_all_tasks_official", folder / "evaluation.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def export_subtask1(frame, clusters, path):
    joined = frame.merge(clusters, on=["word", "sentence_id"], validate="one_to_one")
    with Path(path).open("w", encoding="utf-8") as stream:
        for row in joined.to_dict("records"):
            record = {"word": row["word"], "sentence_id": row["sentence_id"], "label": [int(row["cluster"])]}
            if "period_label" in row:
                record["period_label"] = str(row["period_label"])
            stream.write(json.dumps(record, ensure_ascii=False)+"\n")


def export_subtask2(frame, labels, path):
    with Path(path).open("w", encoding="utf-8") as stream:
        for row,label in zip(frame.itertuples(), labels):
            stream.write(json.dumps({"word": row.word, "sentence_id": row.sentence_id,
                                     "label": int(label)}, ensure_ascii=False)+"\n")


def temporal_outputs(frame, clusters):
    columns = ["word", "period_1", "period_2", "js_distance_base2"]
    if "period_label" not in frame:
        return pd.DataFrame(columns=columns), pd.DataFrame()
    official_scorer()  # Makes the pinned evaluation_utils importable.
    from evaluation_utils import calculate_JSD_distances
    joined = frame.merge(clusters, on=["word", "sentence_id"], validate="one_to_one")
    counts = defaultdict(lambda: defaultdict(Counter))
    groups = (["language"] if "language" in joined else [])+["word", "period_label"]
    distributions = joined.groupby(groups+["cluster"]).size().rename("count").reset_index()
    distributions["proportion"] = distributions["count"]/distributions.groupby(groups)["count"].transform("sum")
    for row in joined.to_dict("records"):
        word = f"{row['language']}:{row['word']}" if "language" in row else row["word"]
        counts[word][str(row["period_label"])][int(row["cluster"])] += 1
    eligible = {word: periods for word,periods in counts.items() if len(periods) >= 2}
    values = calculate_JSD_distances(eligible) if eligible else {}
    records = []
    for key,distance in values.items():
        word,left,right = key.rsplit("_",2)
        records.append({"word": word, "period_1": left, "period_2": right, "js_distance_base2": distance})
    return pd.DataFrame(records, columns=columns), distributions
