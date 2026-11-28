"""Standalone data, grouping, calibration and word-specific SVM implementation."""
from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1048576), b""):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def read_usages(path):
    return validate_usages(pd.read_json(path, lines=True))


def validate_usages(frame):
    frame = frame.copy().reset_index(drop=True)
    required = {"word", "sentence_id", "text", "start", "end"}
    if not required.issubset(frame):
        raise ValueError(f"Usages require columns {sorted(required)}; missing {sorted(required-set(frame))}")
    if frame.empty or frame[list(required)].isna().any().any():
        raise ValueError("Usages must be nonempty and required fields must not be null")
    for column in ["word", "sentence_id", "text"]:
        frame[column] = frame[column].astype(str)
    if frame.duplicated(["word", "sentence_id"]).any():
        raise ValueError("Duplicate (word, sentence_id) identities")
    for row in frame.itertuples():
        if isinstance(row.start, (bool, np.bool_)) or isinstance(row.end, (bool, np.bool_)):
            raise ValueError(f"Boolean character offsets for {row.sentence_id}")
        try:
            start, end = int(row.start), int(row.end)
            valid = float(row.start) == start and float(row.end) == end and 0 <= start < end <= len(row.text)
        except (TypeError, ValueError, OverflowError):
            valid = False
        if not valid or not row.text[start:end].strip():
            raise ValueError(f"Invalid half-open character offsets for {row.sentence_id}")
    frame["start"], frame["end"] = frame.start.astype(int), frame.end.astype(int)
    return frame


def input_identity(frame):
    return frame[["word", "sentence_id", "text", "start", "end"]].to_dict("records")


def training_context_hashes(frame):
    # Exclude IDs: copied training sentences with renamed IDs still overlap.
    return [fingerprint({"word": r.word, "text": r.text, "start": int(r.start), "end": int(r.end)})
            for r in frame.itertuples()]


def load_training(data_dir):
    data_dir = Path(data_dir)
    frame = read_usages(data_dir / "usages.jsonl")
    labels = pd.read_json(data_dir / "subtask2.jsonl", lines=True)
    if not {"word", "sentence_id", "label"}.issubset(labels):
        raise ValueError("subtask2.jsonl requires word, sentence_id and label")
    labels = labels[["word", "sentence_id", "label"]].copy()
    labels["word"], labels["sentence_id"] = labels.word.astype(str), labels.sentence_id.astype(str)
    if labels.duplicated(["word", "sentence_id"]).any() or not labels.label.isin([0, 1]).all():
        raise ValueError("Gold labels must have unique identities and binary labels 0/1")
    merged = frame.merge(labels, on=["word", "sentence_id"], how="outer", validate="one_to_one", indicator=True)
    if not (merged._merge == "both").all():
        raise ValueError("Usages and labels must have exactly the same identities; coverage cannot silently change")
    # Keep raw usage order, matching the original experiment's left merge.
    data = frame.merge(labels, on=["word", "sentence_id"], validate="one_to_one", sort=False)
    data["label"] = data.label.astype(int)
    if "period_label" not in data:
        data["period_label"] = "unknown"
    return data


def near_duplicate_groups(texts, threshold=0.8):
    """Same token-set candidate policy/components as the reference experiment."""
    clean = [re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", str(t).lower())).strip() for t in texts]
    tokens = [set(text.split()) for text in clean]
    parent = list(range(len(tokens)))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def join(a, b):
        a, b = find(a), find(b)
        parent[max(a, b)] = min(a, b)

    exact, inverted = defaultdict(list), defaultdict(list)
    for i, text in enumerate(clean):
        exact[text].append(i)
        for token in tokens[i]:
            inverted[token].append(i)
    for indices in exact.values():
        for index in indices[1:]:
            join(indices[0], index)
    candidates = set()
    for indices in inverted.values():
        if 1 < len(indices) < 300:
            candidates.update((indices[a], indices[b]) for a in range(len(indices)) for b in range(a+1, len(indices)))
    for i, j in candidates:
        common = len(tokens[i] & tokens[j])
        union = len(tokens[i]) + len(tokens[j]) - common
        if union and common / union >= threshold:
            join(i, j)
    mapping, result = {}, []
    for i in range(len(tokens)):
        root = find(i)
        if root not in mapping:
            mapping[root] = len(mapping)
        result.append(mapping[root])
    return np.array(result, dtype=int)


def binary_macro(y, prediction):
    prediction = np.asarray(prediction, dtype=bool)
    if prediction.ndim == 1:
        prediction = prediction[:, None]
    positive = np.asarray(y, dtype=bool)[:, None]
    tp = np.sum(positive & prediction, axis=0)
    tn = np.sum(~positive & ~prediction, axis=0)
    fp = np.sum(~positive & prediction, axis=0)
    fn = np.sum(positive & ~prediction, axis=0)
    pd, nd = 2*tp+fp+fn, 2*tn+fp+fn
    pf = np.divide(2*tp, pd, out=np.zeros_like(pd, dtype=float), where=pd > 0)
    nf = np.divide(2*tn, nd, out=np.zeros_like(nd, dtype=float), where=nd > 0)
    return (pf+nf) / ((pd > 0).astype(int) + (nd > 0).astype(int))


def fit_calibration(words, labels, scores, config):
    words, labels, scores = np.asarray(words), np.asarray(labels), np.asarray(scores)
    settings = config["evaluation"]
    grid = np.linspace(settings["global_threshold_start"], settings["global_threshold_end"], settings["global_threshold_points"])
    prediction = scores[:, None] >= grid[None, :]
    global_scores = np.mean([binary_macro(labels[words == w], prediction[words == w]) for w in np.unique(words)], axis=0)
    global_t = float(grid[np.argmax(global_scores)])
    thresholds = {}
    shrink = settings["threshold_shrinkage"]
    for word in np.unique(words):
        keep = words == word
        unique = np.unique(scores[keep])
        candidates = np.unique(np.r_[0.025, (unique[1:]+unique[:-1])/2, global_t, 0.975])
        local_pred = scores[keep, None] >= candidates[None, :]
        local_scores = binary_macro(labels[keep], local_pred)
        eligible = np.ones(len(candidates), dtype=bool)
        if len(np.unique(labels[keep])) == 2:
            counts = local_pred.sum(axis=0)
            eligible = (counts > 0) & (counts < keep.sum())
            local_scores[~eligible] = -1
        local_t = float(candidates[np.argmax(local_scores)]) if eligible.any() else global_t
        thresholds[str(word)] = shrink*global_t + (1-shrink)*local_t
    return {"global_threshold": global_t, "per_word": thresholds, "shrinkage": shrink}


def apply_calibration(words, scores, calibration):
    cutoffs = np.array([calibration["per_word"].get(str(w), calibration["global_threshold"]) for w in words])
    return (scores >= cutoffs).astype(int)


def official_f1(words, labels, prediction):
    words, labels, prediction = np.asarray(words), np.asarray(labels), np.asarray(prediction)
    per_word = {str(w): float(f1_score(labels[words == w], prediction[words == w], average="macro", zero_division=0))
                for w in np.unique(words)}
    return float(np.mean(list(per_word.values()))), per_word


def metrics(words, labels, prediction):
    score, per_word = official_f1(words, labels, prediction)
    return {"official_f1": score, "pooled_macro_f1": float(f1_score(labels, prediction, average="macro", zero_division=0)),
            "accuracy": float(accuracy_score(labels, prediction)), "per_word_f1": per_word}


class WordSVM:
    def __init__(self, config):
        self.config = config
        self.heads = {}

    def fit(self, features, words, labels):
        words, labels = np.asarray(words), np.asarray(labels)
        self.heads = {}
        settings = self.config["classifier"]
        for word in np.unique(words):
            keep = words == word
            y = labels[keep]
            if len(np.unique(y)) == 1:
                self.heads[str(word)] = {"constant": float(y[0])}
                continue
            scaler = StandardScaler()
            x = scaler.fit_transform(features[keep])
            model = SVC(C=settings["C"], kernel=settings["kernel"], degree=settings["degree"], coef0=settings["coef0"],
                        gamma=settings["gamma"], class_weight=settings["class_weight"], cache_size=settings["cache_size_mb"],
                        random_state=settings["random_state"])
            model.fit(x, y)
            self.heads[str(word)] = {"scaler": scaler, "model": model}
        return self

    def predict_scores(self, features, words):
        words = np.asarray(words)
        unknown = sorted(set(words) - set(self.heads))
        if unknown:
            raise ValueError(f"No trained word-specific head for {unknown}. Train with labelled examples of these words first.")
        result = np.full(len(words), np.nan)
        for word in np.unique(words):
            keep = words == word
            head = self.heads[str(word)]
            if "constant" in head:
                result[keep] = head["constant"]
            else:
                result[keep] = expit(head["model"].decision_function(head["scaler"].transform(features[keep])))
        if not np.isfinite(result).all():
            raise ValueError("Non-finite prediction scores")
        return result


def calibrated_fit(features, frame, groups, config, seed):
    words, labels = frame.word.to_numpy(), frame.label.to_numpy()
    strat = frame.word.astype(str) + "_" + frame.label.astype(str)
    inner = StratifiedGroupKFold(n_splits=config["evaluation"]["inner_folds"], shuffle=True, random_state=seed)
    oof = np.full(len(frame), np.nan)
    for fit, val in inner.split(frame, strat, groups):
        if set(groups[fit]) & set(groups[val]):
            raise AssertionError("Inner group leakage")
        head = WordSVM(config).fit(features[fit], words[fit], labels[fit])
        oof[val] = head.predict_scores(features[val], words[val])
    if not np.isfinite(oof).all():
        raise AssertionError("Incomplete inner OOF scores")
    calibration = fit_calibration(words, labels, oof, config)
    return WordSVM(config).fit(features, words, labels), calibration, oof
