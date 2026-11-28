"""CPU-friendly word experts and nested train-only selection toward higher F1.

The official metric, original five outer folds, and three inner grouped folds
are retained. All old experiment artifacts are left intact.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Assignment_3/.deps"))

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler, normalize
from sklearn.svm import SVC, LinearSVC
from threadpoolctl import threadpool_limits

from eval_harness import official_f1, diagnostics
from scripts.stage1_measure import load_data
from src.eda.embedding_analysis import build_usage_context, usage_span


# Fixed before this run's outer scores. Full candidate grids and choices are saved.
SPECS = [
    {"name": f"local_lr_target_c{c}", "kind": "lr", "view": "target", "C": c, "local": True}
    for c in [0.01, 0.1, 1.0]
] + [
    {"name": f"local_rbf_{view}_c{c}", "kind": "rbf", "view": view, "C": c, "local": True}
    for view in ["target", "target_docs", "target_meta"] for c in [1.0, 10.0, 100.0]
] + [
    {"name": f"local_lexical_c{c}", "kind": "linear", "view": "lexical", "C": c, "local": True}
    for c in [0.1, 1.0]
] + [
    {"name": f"global_lr_meta_c{c}", "kind": "lr", "view": "target_meta", "C": c, "local": False}
    for c in [0.01, 0.1]
] + [
    {"name": "local_rbf_docs_c10", "kind": "rbf", "view": "docs", "C": 10.0, "local": True},
    {"name": "local_linear_dense_lexical", "kind": "linear", "view": "dense_lexical", "C": 0.1, "local": True},
]
SHRINKAGES = [0.0, 0.25, 0.5, 0.75, 1.0]
BLENDS = [0.0, 0.25, 0.5, 0.75, 1.0]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def binary_macro(y, prediction):
    """Vectorized sklearn-equivalent macro F1, with a column per threshold."""
    prediction = np.asarray(prediction, dtype=bool)
    if prediction.ndim == 1:
        prediction = prediction[:, None]
    positive = np.asarray(y, dtype=bool)[:, None]
    tp = np.sum(positive & prediction, axis=0)
    tn = np.sum(~positive & ~prediction, axis=0)
    fp = np.sum(~positive & prediction, axis=0)
    fn = np.sum(positive & ~prediction, axis=0)
    pd, nd = 2 * tp + fp + fn, 2 * tn + fp + fn
    pf = np.divide(2 * tp, pd, out=np.zeros_like(pd, dtype=float), where=pd > 0)
    nf = np.divide(2 * tn, nd, out=np.zeros_like(nd, dtype=float), where=nd > 0)
    return (pf + nf) / ((pd > 0).astype(int) + (nd > 0).astype(int))


def fit_thresholds(words, y, probs, shrinkage=0.5):
    """Fit cutoffs from TRAINING OOF scores only, using observed score boundaries."""
    words, y, probs = np.asarray(words), np.asarray(y), np.asarray(probs)
    grid = np.linspace(0.025, 0.975, 77)
    predictions = probs[:, None] >= grid[None, :]
    global_scores = np.mean([binary_macro(y[words == w], predictions[words == w]) for w in np.unique(words)], axis=0)
    global_t = float(grid[np.argmax(global_scores)])
    thresholds = {}
    for word in np.unique(words):
        keep = words == word
        unique = np.unique(probs[keep])
        candidates = (unique[1:] + unique[:-1]) / 2
        candidates = np.unique(np.r_[0.025, candidates, global_t, 0.975])
        local_predictions = probs[keep, None] >= candidates[None, :]
        local_scores = binary_macro(y[keep], local_predictions)
        eligible = np.ones(len(candidates), dtype=bool)
        if len(np.unique(y[keep])) == 2:
            counts = local_predictions.sum(axis=0)
            eligible = (counts > 0) & (counts < keep.sum())
            local_scores[~eligible] = -1
        local = float(candidates[np.argmax(local_scores)]) if eligible.any() else global_t
        thresholds[str(word)] = shrinkage * global_t + (1-shrinkage) * local
    return {"global_threshold": global_t, "per_word": thresholds, "shrinkage": shrinkage}


def predict_thresholds(words, probs, calibration):
    cutoffs = np.array([calibration["per_word"].get(str(w), calibration["global_threshold"]) for w in words])
    return (np.asarray(probs) >= cutoffs).astype(int)


def sample_weights(words, y):
    keys, inverse, counts = np.unique(np.array([f"{w}\t{label}" for w, label in zip(words, y)]), return_inverse=True, return_counts=True)
    weights = 1.0 / counts[inverse]
    return np.clip(weights / weights.mean(), 0.1, 20.0)


class FeatureBank:
    """Frozen, label-free vectors; train-fitted metadata and lexical transforms."""
    def __init__(self, data, path):
        raw = pd.read_json(ROOT / "data/raw/dev/SV/usages.jsonl", lines=True)
        position = {(str(r.word), str(r.sentence_id)): i for i, r in enumerate(raw.itertuples())}
        indices = np.array([position[(str(r.word), str(r.sentence_id))] for r in data.itertuples()])
        with np.load(path) as cache:
            if cache["doc_ids"].tolist() != raw.sentence_id.astype(str).tolist():
                raise ValueError("Frozen features do not match raw sentence identities")
            self.target = normalize(cache["target_tokens"][indices].astype(np.float32))
            self.docs = normalize(cache["documents"][indices].astype(np.float32))
        self.contexts = [build_usage_context(row) for row in data.to_dict("records")]
        self.metadata = data[["word", "pos", "period_label"]].fillna("").astype(str).copy()
        surfaces = []
        for row in data.to_dict("records"):
            span = usage_span(row)
            surfaces.append(str(row["text"])[span[0]:span[1]].lower() if span else "")
        self.metadata["surface"] = surfaces

    def views(self, fit_indices, target_indices):
        onehot = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        meta_fit = onehot.fit_transform(self.metadata.iloc[fit_indices]).astype(np.float32)
        meta_target = onehot.transform(self.metadata.iloc[target_indices]).astype(np.float32)
        result = {}
        for name, indices, meta in [("fit", fit_indices, meta_fit), ("target", target_indices, meta_target)]:
            target, docs = self.target[indices], self.docs[indices]
            result[name] = {"target": target, "docs": docs,
                            "target_docs": np.hstack([target, docs]) / np.sqrt(2),
                            "target_meta": np.hstack([target, docs, meta * 0.3])}
        word = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=30000, sublinear_tf=True)
        char = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=1, max_features=30000, sublinear_tf=True)
        word_fit = word.fit_transform([self.contexts[i] for i in fit_indices])
        char_fit = char.fit_transform([self.contexts[i] for i in fit_indices])
        lexical_fit = sparse.hstack([word_fit, char_fit], format="csr")
        lexical_target = sparse.hstack([word.transform([self.contexts[i] for i in target_indices]),
                                        char.transform([self.contexts[i] for i in target_indices])], format="csr")
        result["fit"]["lexical"], result["target"]["lexical"] = lexical_fit, lexical_target
        for side, indices, lexical in [("fit", fit_indices, lexical_fit), ("target", target_indices, lexical_target)]:
            result[side]["dense_lexical"] = sparse.hstack([
                lexical, sparse.csr_matrix(result[side]["target_meta"] * 0.75)], format="csr")
        return result


def train_predict(spec, train, test, views, seed):
    y, words = train.label.to_numpy(), train.word.to_numpy()
    test_words = test.word.to_numpy()
    x, z = views["fit"][spec["view"]], views["target"][spec["view"]]
    result = np.full(len(test), np.nan)
    partitions = np.unique(words) if spec["local"] else [None]
    for word in partitions:
        fit_mask = words == word if word is not None else np.ones(len(train), dtype=bool)
        test_mask = test_words == word if word is not None else np.ones(len(test), dtype=bool)
        if not test_mask.any():
            continue
        labels = y[fit_mask]
        if len(np.unique(labels)) == 1:
            result[test_mask] = float(labels[0])
            continue
        fit_x, test_x = x[fit_mask], z[test_mask]
        if spec["kind"] == "lr":
            scaler = StandardScaler()
            fit_x = scaler.fit_transform(fit_x)
            test_x = scaler.transform(test_x)
            model = LogisticRegression(C=spec["C"], class_weight="balanced" if word is not None else None,
                                       max_iter=2000, random_state=seed)
        elif spec["kind"] == "rbf":
            model = SVC(C=spec["C"], gamma="scale", class_weight="balanced", cache_size=32, random_state=seed)
        else:
            model = LinearSVC(C=spec["C"], class_weight="balanced", max_iter=20000, random_state=seed)
        kwargs = {} if word is not None else {"sample_weight": sample_weights(words[fit_mask], labels)}
        model.fit(fit_x, labels, **kwargs)
        result[test_mask] = (model.predict_proba(test_x)[:, 1] if spec["kind"] == "lr"
                             else expit(model.decision_function(test_x)))
    if not np.isfinite(result).all():
        raise AssertionError("Missing predictions; unsupported test word or invalid model output")
    return result


def component_outputs(data, bank, train_indices, test_indices, fold, specs, folder, signature):
    cached, missing = {}, []
    for spec in specs:
        path = folder / "cache" / f"fold_{fold}_{spec['name']}_{signature[:12]}.npz"
        if path.exists():
            with np.load(path) as old:
                np.testing.assert_array_equal(old["train_indices"], train_indices)
                np.testing.assert_array_equal(old["test_indices"], test_indices)
                cached[spec["name"]] = (old["inner_probs"], old["test_probs"])
        else:
            missing.append(spec)
    if not missing:
        return cached
    train, test = data.iloc[train_indices], data.iloc[test_indices]
    assert not set(train.near_dup) & set(test.near_dup)
    oof = {spec["name"]: np.full(len(train), np.nan) for spec in missing}
    inner = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42 + fold * 10)
    strat = train.word.astype(str) + "_" + train.label.astype(str)
    for inner_fold, (fit, val) in enumerate(inner.split(train, strat, train.near_dup)):
        assert not set(train.iloc[fit].near_dup) & set(train.iloc[val].near_dup)
        views = bank.views(train_indices[fit], train_indices[val])
        for spec in missing:
            oof[spec["name"]][val] = train_predict(spec, train.iloc[fit], train.iloc[val], views, 42 + fold * 10 + 1)
        print(f"Outer {fold+1}/5 inner {inner_fold+1}/3: {len(missing)} word-expert components fitted", flush=True)
    views = bank.views(train_indices, test_indices)
    for spec in missing:
        probs = train_predict(spec, train, test, views, 42 + fold)
        assert np.isfinite(oof[spec["name"]]).all()
        path = folder / "cache" / f"fold_{fold}_{spec['name']}_{signature[:12]}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, inner_probs=oof[spec["name"]], test_probs=probs,
                            train_indices=train_indices, test_indices=test_indices)
        cached[spec["name"]] = (oof[spec["name"]], probs)
    return cached


def old_reference_outputs(folder, fold, train_indices, test_indices):
    protocol = json.loads((folder / "protocol_all.json").read_text())
    collected = {}
    for name in ["docs_base", "target_base", "target_ensemble_dense", "docs_target_dense", "lemma_svm"]:
        spec = protocol["components"][name]
        identity = {"features": protocol["feature_signatures"].get(spec[0], "text_only"),
                    "code": protocol["code_signature"], "data": protocol["data_signature"]}
        key = hashlib.sha256(json.dumps({"identity": identity, "name": name, "fold": fold, "spec": spec}, sort_keys=True).encode()).hexdigest()
        with np.load(folder / "component_cache" / f"fold_{fold}_{name}_{key[:16]}.npz") as cache:
            np.testing.assert_array_equal(cache["train_indices"], train_indices)
            np.testing.assert_array_equal(cache["test_indices"], test_indices)
            collected["reference_" + name] = (cache["inner_probs"], cache["test_probs"])
    return collected


def main(output, feature_path):
    start = time.perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    data = load_data().reset_index(drop=True)
    previous = ROOT / "results/separate_fixes"
    previous_splits = pd.read_csv(previous / "outer_splits.csv")
    assert list(zip(previous_splits.word, previous_splits.sentence_id)) == list(zip(data.word, data.sentence_id))
    groups, labels, words = data.near_dup.to_numpy(), data.label.to_numpy(), data.word.to_numpy()
    np.testing.assert_array_equal(previous_splits.near_dup, groups)
    np.testing.assert_array_equal(previous_splits.label, labels)
    feature_manifest = json.loads(feature_path.with_name("feature_manifest.json").read_text())
    assert sha(feature_path) == feature_manifest["features_sha256"]
    assert sha(ROOT / "data/raw/dev/SV/usages.jsonl") == feature_manifest["identity"]["usages_sha256"]
    previous_protocol = json.loads((previous / "protocol_all.json").read_text())
    data_hash = hashlib.sha256(data[["word", "sentence_id", "text", "label", "near_dup"]].to_json().encode()).hexdigest()
    assert data_hash == previous_protocol["data_signature"]
    protocol = {"stage": "word_experts", "specs": SPECS, "shrinkages": SHRINKAGES, "blends": BLENDS,
                "outer_folds": 5, "inner_folds": 3, "outer_seed": 42,
                "script_sha256": sha(__file__), "features_sha256": sha(feature_path),
                "data_sha256": data_hash,
                "metric": "official equal-word macro-F1", "target": 0.8,
                "limitations": "Repeatedly inspected development data. No final untouched test set. No test-label fitting or threshold selection."}
    write_json(output / "protocol.json", protocol)
    signature = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    bank = FeatureBank(data, feature_path)
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    strat = data.word.astype(str) + "_" + data.label.astype(str)
    predicted = {name: np.full(len(data), -1, dtype=int) for name in ["best_global_candidate", "per_word_selected", "word_expert_blend"]}
    probabilities = {name: np.full(len(data), np.nan) for name in predicted}
    selected = []
    per_component = {}
    for fold, (train_indices, test_indices) in enumerate(outer.split(data, strat, groups)):
        np.testing.assert_array_equal(np.flatnonzero(previous_splits.outer_test_fold.to_numpy() == fold), test_indices)
        train, test = data.iloc[train_indices], data.iloc[test_indices]
        outputs = component_outputs(data, bank, train_indices, test_indices, fold, SPECS, output, signature)
        outputs.update(old_reference_outputs(previous, fold, train_indices, test_indices))
        options = {}
        for name, (inner_probs, test_probs) in outputs.items():
            local = fit_thresholds(train.word, train.label, inner_probs, 0.0)
            for shrink in SHRINKAGES:
                cal = {"global_threshold": local["global_threshold"], "shrinkage": shrink,
                       "per_word": {w: shrink * local["global_threshold"] + (1-shrink) * value for w, value in local["per_word"].items()}}
                p = predict_thresholds(train.word, inner_probs, cal)
                score, by_word = official_f1(train.word, train.label, p, per_word=True)
                options[(name, shrink)] = (score, by_word, cal)
            # A fixed .5-shrinkage diagnostic for each component; never used for model choice.
            if name not in per_component:
                per_component[name] = np.full(len(data), -1, dtype=int)
            per_component[name][test_indices] = predict_thresholds(test.word, test_probs, options[(name, 0.5)][2])
        best_key = max(options, key=lambda key: options[key][0])
        name, shrink = best_key
        calibration = options[best_key][2]
        predicted["best_global_candidate"][test_indices] = predict_thresholds(test.word, outputs[name][1], calibration)
        probabilities["best_global_candidate"][test_indices] = outputs[name][1]
        selected.append({"system": "best_global_candidate", "fold": fold, "component": name, "shrinkage": shrink, "calibration": calibration})
        for word in sorted(set(test.word)):
            keep_train, keep_test = train.word.to_numpy() == word, test.word.to_numpy() == word
            key = max(options, key=lambda key: options[key][1].get(word, -1))
            name, shrink = key
            cal = options[key][2]
            positions = test_indices[keep_test]
            predicted["per_word_selected"][positions] = predict_thresholds(test.word.to_numpy()[keep_test], outputs[name][1][keep_test], cal)
            probabilities["per_word_selected"][positions] = outputs[name][1][keep_test]
            selected.append({"system": "per_word_selected", "fold": fold, "word": word, "component": name,
                             "shrinkage": shrink, "threshold": cal["per_word"][word]})
            # Blends select components and thresholds using only this outer training partition.
            ref_inner, ref_test = outputs["reference_docs_target_dense"]
            best = None
            for component, (inner_probs, test_probs) in outputs.items():
                for alpha in BLENDS:
                    mixed = alpha * inner_probs[keep_train] + (1-alpha) * ref_inner[keep_train]
                    cal_local = fit_thresholds(train.word.to_numpy()[keep_train], train.label.to_numpy()[keep_train], mixed, 0.0)
                    score = float(binary_macro(train.label.to_numpy()[keep_train], predict_thresholds(train.word.to_numpy()[keep_train], mixed, cal_local))[0])
                    if best is None or score > best[0]:
                        best = (score, component, alpha, cal_local)
            _, component, alpha, cal_local = best
            mixed_test = alpha * outputs[component][1][keep_test] + (1-alpha) * ref_test[keep_test]
            predicted["word_expert_blend"][positions] = predict_thresholds(test.word.to_numpy()[keep_test], mixed_test, cal_local)
            probabilities["word_expert_blend"][positions] = mixed_test
            selected.append({"system": "word_expert_blend", "fold": fold, "word": word, "component": component,
                             "weight": alpha, "calibration": cal_local})
        write_json(output / "selections.json", selected)
        print(f"Outer {fold+1}/5 complete; all selections train-only; outer scores withheld.", flush=True)
    summary = []
    for name, preds in {**predicted, **{f"component_{name}": p for name, p in per_component.items()}}.items():
        assert (preds >= 0).all()
        score, by_word = official_f1(words, labels, preds, per_word=True)
        summary.append({"system": name, "official_f1": score, "target_reached": score >= 0.8, "per_word": by_word})
        frame = data[["word", "sentence_id", "period_label", "label", "near_dup"]].copy()
        frame["outer_fold"] = previous_splits.outer_test_fold.to_numpy()
        frame["prediction"] = preds
        if name in probabilities:
            frame["probability"] = probabilities[name]
            diagnostics(data, preds, probabilities[name]).to_csv(output / f"{name}_diagnostics.csv", index=False)
        frame.to_csv(output / f"{name}_predictions.csv", index=False)
    write_json(output / "results.json", {"protocol": protocol, "summary": summary, "elapsed_seconds": time.perf_counter()-start})
    pd.DataFrame([{k:v for k,v in row.items() if k != "per_word"} for row in summary]).sort_values("official_f1", ascending=False).to_csv(output / "summary.csv", index=False)
    print(pd.DataFrame(summary)[["system", "official_f1", "target_reached"]].sort_values("official_f1", ascending=False).to_string(index=False), flush=True)
    print(f"Elapsed: {time.perf_counter()-start:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/push_f1/word_experts")
    parser.add_argument("--features", type=Path, default=ROOT / "results/separate_fixes/features/offset_features.npz")
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        main(args.output, args.features)
