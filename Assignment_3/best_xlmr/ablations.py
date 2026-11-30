"""Matched XLM-R-only component ablations for the fixed main model."""
from __future__ import annotations

import argparse
import copy
import itertools
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
PACKAGE = Path(__file__).resolve().parent
sys.path.insert(0, str(PACKAGE.parent))

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from best_xlmr.features import cached_features
from best_xlmr.pipeline import (WordSVM, apply_calibration, fit_calibration, load_training, metrics,
                                near_duplicate_groups, sha256, write_json)

PLAN = {
    "full": "Reference: fixed main XLM-R target-layer polynomial word classifiers.",
    "upper_only": "Removing middle-layer features loses complementary lexical information.",
    "middle_only": "Removing upper-layer features loses contextual information.",
    "context_pooling": "Target-subword pooling separates senses better than whole-window mean pooling.",
    "linear_kernel": "Polynomial feature interactions improve word-specific separation.",
    "no_class_balance": "Within-word class balancing improves the official minority-sensitive F1.",
    "no_scaling": "Within-word standardization improves polynomial kernel geometry.",
    "shared_classifier": "Separate word classifiers help beyond word-specific scaling and class weighting.",
    "fixed_threshold": "Train-only OOF threshold calibration improves over a fixed score cutoff of 0.5.",
    "global_threshold": "Word-specific cutoffs improve over a global training-only cutoff.",
    "local_threshold": "Shrinking local cutoffs toward a global cutoff improves stability.",
}


def svc(config, class_weight):
    settings = config["classifier"]
    return SVC(C=settings["C"], kernel=settings["kernel"], degree=settings["degree"], coef0=settings["coef0"],
               gamma=settings["gamma"], class_weight=class_weight, cache_size=settings["cache_size_mb"],
               random_state=settings["random_state"])


class NoScaleHead(WordSVM):
    def fit(self, features, words, labels):
        self.heads = {}
        words, labels = np.asarray(words), np.asarray(labels)
        for word in np.unique(words):
            keep = words == word
            if len(np.unique(labels[keep])) == 1:
                self.heads[str(word)] = {"constant": float(labels[keep][0])}
            else:
                model = svc(self.config, self.config["classifier"]["class_weight"]).fit(features[keep], labels[keep])
                self.heads[str(word)] = {"model": model}
        return self

    def predict_scores(self, features, words):
        words = np.asarray(words)
        unknown = sorted(set(map(str, np.unique(words))) - set(self.heads))
        if unknown:
            raise ValueError(f"No trained word-specific head for {unknown}. Train with labelled examples of these words first.")
        result = np.full(len(words), np.nan)
        for word in np.unique(words):
            keep = words == word
            head = self.heads[str(word)]
            result[keep] = head["constant"] if "constant" in head else expit(head["model"].decision_function(features[keep]))
        return result


class SharedHead:
    """Share only the classifier, retaining per-word scaling and loss weights."""
    def __init__(self, config):
        self.config = config

    def fit(self, features, words, labels):
        words, labels = np.asarray(words), np.asarray(labels)
        self.scalers, self.constant = {}, None
        transformed, weights = np.empty_like(features), np.ones(len(labels))
        for word in np.unique(words):
            keep = words == word
            scaler = StandardScaler()
            transformed[keep] = scaler.fit_transform(features[keep])
            self.scalers[str(word)] = scaler
            for label in np.unique(labels[keep]):
                cell = keep & (labels == label)
                weights[cell] = keep.sum() / (len(np.unique(labels[keep])) * cell.sum())
        if len(np.unique(labels)) == 1:
            self.constant = float(labels[0])
        else:
            self.model = svc(self.config, None).fit(transformed, labels, sample_weight=weights)
        return self

    def predict_scores(self, features, words):
        if self.constant is not None:
            return np.full(len(words), self.constant)
        words = np.asarray(words)
        unknown = sorted(set(map(str, np.unique(words))) - set(self.scalers))
        if unknown:
            raise ValueError(f"No trained word-specific scaler for {unknown}. Train with labelled examples of these words first.")
        transformed = np.empty_like(features)
        for word in np.unique(words):
            keep = words == word
            transformed[keep] = self.scalers[str(word)].transform(features[keep])
        return expit(self.model.decision_function(transformed))


def factory(name, config):
    altered = copy.deepcopy(config)
    if name == "linear_kernel":
        altered["classifier"]["kernel"] = "linear"
    if name == "no_class_balance":
        altered["classifier"]["class_weight"] = None
    if name == "no_scaling":
        return NoScaleHead(altered)
    if name == "shared_classifier":
        return SharedHead(altered)
    return WordSVM(altered)


def run(data_dir, output, seeds, save_checkpoints):
    output.mkdir(parents=True, exist_ok=True)
    config = json.loads((PACKAGE/"config.json").read_text())
    data = load_training(data_dir)
    features_path = PACKAGE/"artifacts/features.npz"
    full = cached_features(features_path, data, config)
    if full is None:
        raise ValueError("Run run.py reproduce first to prepare verified features and context-pooling controls.")
    with np.load(features_path) as cache:
        required = {"upper", "middle", "context_features"}
        if not required.issubset(cache.files):
            raise ValueError("Run run.py reproduce --force-features to generate the matched pooling control.")
        views = {"full": full, "upper_only": normalize(cache["upper"]), "middle_only": normalize(cache["middle"]),
                 "context_pooling": cache["context_features"]}
    words, labels = data.word.to_numpy(), data.label.to_numpy()
    groups = near_duplicate_groups(data.text.tolist(), config["evaluation"]["near_duplicate_jaccard"])
    strat = data.word.astype(str)+"_"+data.label.astype(str)
    plan = {"hypotheses": PLAN, "seeds": seeds, "reference_seed": 42, "config": config,
            "feature_sha256": sha256(features_path), "sources": {p.name: sha256(p) for p in PACKAGE.glob("*.py")},
            "selection": "Fixed component removals, not a new search or replacement of the main model.",
            "shared_head_control": "Keeps per-word scaling and within-word class-balanced sample weights; only the SVM is shared. Automatic gamma uses the shared training feature matrix.",
            "checkpoints": "Primary seed 42 ablation classifiers saved when --save-checkpoints is used. Other seeds retain predictions/calibrations.",
            "limits": "Three overlapping development split seeds measure sensitivity, not independent unseen-data replications."}
    write_json(output/"plan.json", plan)
    started, records, choices, word_rows = time.perf_counter(), [], [], []
    for seed in seeds:
        predictions = {name: np.full(len(data), -1, dtype=int) for name in PLAN}
        scores = {name: np.full(len(data), np.nan) for name in PLAN}
        folds = np.full(len(data), -1, dtype=int)
        outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        for fold, (train, test) in enumerate(outer.split(data, strat, groups)):
            assert not set(groups[train]) & set(groups[test])
            folds[test] = fold
            inner = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed+10*fold)
            inner_splits = list(inner.split(data.iloc[train], strat.iloc[train], groups[train]))
            for name in PLAN:
                if name in ["fixed_threshold", "global_threshold", "local_threshold"]:
                    continue
                matrix = views.get(name, full)
                inner_scores = np.full(len(train), np.nan)
                for fit, val in inner_splits:
                    a, b = train[fit], train[val]
                    assert not set(groups[a]) & set(groups[b])
                    model = factory(name, config).fit(matrix[a], words[a], labels[a])
                    inner_scores[val] = model.predict_scores(matrix[b], words[b])
                assert np.isfinite(inner_scores).all()
                calibration = fit_calibration(words[train], labels[train], inner_scores, config)
                model = factory(name, config).fit(matrix[train], words[train], labels[train])
                outer_scores = model.predict_scores(matrix[test], words[test])
                assert np.isfinite(outer_scores).all()
                predictions[name][test] = apply_calibration(words[test], outer_scores, calibration)
                scores[name][test] = outer_scores
                choices.append({"seed": seed, "fold": fold, "variant": name, "calibration": calibration})
                if save_checkpoints and seed == 42:
                    checkpoint = output/"checkpoints"/name/f"fold_{fold}.joblib"
                    checkpoint.parent.mkdir(parents=True, exist_ok=True)
                    joblib.dump({"model": model, "calibration": calibration, "config": config, "variant": name}, checkpoint, compress=3)
                if name == "full":
                    predictions["fixed_threshold"][test] = (outer_scores >= 0.5).astype(int)
                    scores["fixed_threshold"][test] = outer_scores
                    for threshold_name, shrinkage in [("global_threshold", 1.0), ("local_threshold", 0.0)]:
                        altered = copy.deepcopy(config)
                        altered["evaluation"]["threshold_shrinkage"] = shrinkage
                        cal = fit_calibration(words[train], labels[train], inner_scores, altered)
                        predictions[threshold_name][test] = apply_calibration(words[test], outer_scores, cal)
                        scores[threshold_name][test] = outer_scores
                        choices.append({"seed": seed, "fold": fold, "variant": threshold_name, "calibration": cal})
            print(f"Ablations seed {seed}, fold {fold+1}/5 completed", flush=True)
        for name, prediction in predictions.items():
            assert (prediction >= 0).all()
            result = metrics(words, labels, prediction)
            records.append({"seed": seed, "variant": name, "official_f1": result["official_f1"],
                            "pooled_macro_f1": result["pooled_macro_f1"], "accuracy": result["accuracy"]})
            for word, score in result["per_word_f1"].items():
                word_rows.append({"seed": seed, "variant": name, "word": word, "official_word_f1": score})
            frame = data[["word", "sentence_id", "label", "period_label"]].copy()
            frame["near_dup"], frame["outer_fold"], frame["prediction"], frame["score"] = groups, folds, prediction, scores[name]
            path = output/"predictions"/f"seed_{seed}_{name}.csv"
            path.parent.mkdir(exist_ok=True)
            frame.to_csv(path, index=False)
        if seed == 42:
            reference = pd.read_csv(PACKAGE/"reference/predictions.csv")
            np.testing.assert_array_equal(predictions["full"], reference.prediction)
            np.testing.assert_array_equal(folds, reference.outer_fold)
        pd.DataFrame(records).to_csv(output/"seed_metrics.csv", index=False)
        write_json(output/"calibrations.json", choices)
    pd.DataFrame(word_rows).to_csv(output/"per_word.csv", index=False)
    table, word_table = pd.DataFrame(records), pd.DataFrame(word_rows)
    full_mean = float(table[table.variant == "full"].official_f1.mean())
    summaries = []
    rng = np.random.default_rng(42)
    n_words = len(np.unique(words))
    boot = rng.integers(0, n_words, size=(10000, n_words))
    signs = np.array(list(itertools.product([-1, 1], repeat=n_words))) if n_words <= 20 else rng.choice([-1, 1], size=(100000, n_words))
    reference_words = word_table[word_table.variant == "full"].groupby("word").official_word_f1.mean()
    for name in PLAN:
        values = table[table.variant == name]
        mean = float(values.official_f1.mean())
        row = {"variant": name, "hypothesis": PLAN[name], "n_seeds": len(seeds), "mean_official_f1": mean,
               "std_over_split_seeds": float(values.official_f1.std(ddof=1)) if len(seeds) > 1 else 0.0,
               "delta_vs_full": mean-full_mean, "mean_pooled_macro_f1": float(values.pooled_macro_f1.mean()),
               "mean_accuracy": float(values.accuracy.mean())}
        if name != "full":
            differences = (word_table[word_table.variant == name].groupby("word").official_word_f1.mean()-reference_words).to_numpy()
            ci = np.quantile(differences[boot].mean(axis=1), [0.025, 0.975])
            row["paired_word_ci95"] = ci.tolist()
            row["exact_word_p"] = float(np.mean(np.abs((signs*differences).mean(axis=1)) >= abs(differences.mean())-1e-14))
        summaries.append(row)
    family = sorted([r for r in summaries if r["variant"] != "full"], key=lambda r: r["exact_word_p"])
    adjusted = 0.0
    for rank, row in enumerate(family):
        adjusted = max(adjusted, min(1.0, (len(family)-rank)*row["exact_word_p"]))
        row["holm_p"] = adjusted
    pd.DataFrame(summaries).to_csv(output/"summary.csv", index=False)
    write_json(output/"results.json", {"plan": plan, "summary": summaries, "elapsed_seconds": time.perf_counter()-started,
                                       "statistics_limits": "Paired word tests average fixed OOF results over reused development seeds; no retraining-population or untouched-test claim."})
    print(pd.DataFrame(summaries)[["variant", "mean_official_f1", "std_over_split_seeds", "delta_vs_full"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PACKAGE.parents[1]/"data/raw/dev/SV")
    parser.add_argument("--output", type=Path, default=PACKAGE/"ablations")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 100, 2026])
    parser.add_argument("--save-checkpoints", action="store_true")
    args = parser.parse_args()
    # Keep checkpoint class names importable outside this CLI's __main__ module.
    from best_xlmr.ablations import run as canonical_run
    with threadpool_limits(limits=2):
        canonical_run(args.data_dir, args.output, args.seeds, args.save_checkpoints)
