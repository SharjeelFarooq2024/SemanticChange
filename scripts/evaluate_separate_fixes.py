"""Run separate ablations on fixed 5-outer x 3-inner near-duplicate grouped splits.

All thresholds and combined-model choices use outer-training inner OOF outputs.
Original scores/caches are preserved. Interrupted component fits can be resumed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Assignment_3/.deps"))

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from eval_harness import apply_calibrated_thresholds, best_threshold, diagnostics, official_f1
from scripts.stage1_measure import load_data
from scripts.stage3_definition_matching import DenseDefinitionModel, LemmaBalancedSVM, _interaction_vectors


# This grid is declared before outer-test evaluation. Each dense component is
# fitted only once per split, then reused for blending and threshold ablations.
COMPONENTS = {
    "docs_base": ("docs", 0.1, False),
    "docs_weighted": ("docs", 0.1, True),
    "legacy_both_base": ("legacy_both", 0.1, False),
    "fixed_both_base": ("fixed_both", 0.1, False),
    "window_mean_base": ("window_mean", 0.1, False),
    "target_base": ("target", 0.1, False),
    "legacy_ensemble_dense": ("legacy_both", 0.05, True),
    "fixed_ensemble_dense": ("fixed_both", 0.05, True),
    "target_ensemble_dense": ("target", 0.05, True),
    "docs_target_dense": ("docs_target", 0.05, True),
    "lemma_svm": ("svm", None, True),
}
SHRINKAGES = [0.0, 0.25, 0.5, 0.75, 1.0]
COMBINED_COMPONENTS = ["docs_base", "docs_weighted", "fixed_both_base", "fixed_ensemble_dense",
                       "target_base", "target_ensemble_dense", "docs_target_dense"]
ABLATIONS = {
    "baseline_docs": ("docs_base", 1.0, 0.5, None),
    "minority_weighting_only": ("docs_weighted", 1.0, 0.5, "baseline_docs"),
    "threshold_selection_only": ("docs_base", 1.0, "select", "baseline_docs"),
    "legacy_context_control": ("legacy_both_base", 1.0, 0.5, "baseline_docs"),
    "context_offsets_only": ("fixed_both_base", 1.0, 0.5, "legacy_context_control"),
    "window_mean_control": ("window_mean_base", 1.0, 0.5, "baseline_docs"),
    "target_token_pooling_only": ("target_base", 1.0, 0.5, "window_mean_control"),
    "original_ensemble": ("legacy_ensemble_dense", 0.8, 0.5, "baseline_docs"),
    "offset_ensemble": ("fixed_ensemble_dense", 0.8, 0.5, "original_ensemble"),
    "combined_inner_selected": (None, None, None, "baseline_docs"),
}


def digest_bytes(value):
    return hashlib.sha256(value).hexdigest()


def dump_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def make_features(data, feature_path, original_only):
    original = ROOT / "Assignment_3/runs/completed/artifacts/xlmr_base.npz"
    with np.load(original) as cache:
        arrays = {key: cache[key] for key in cache.files}
    usages = pd.read_json(ROOT / "data/raw/dev/SV/usages.jsonl", lines=True)
    key_to_position = {(str(r.word), str(r.sentence_id)): i for i, r in enumerate(usages.itertuples())}
    indices = np.array([key_to_position[(str(r.word), str(r.sentence_id))] for r in data.itertuples()])
    if arrays["doc_ids"].tolist() != usages.sentence_id.astype(str).tolist():
        raise ValueError("Original cache identities do not match usages")
    if not original_only:
        from scripts.prepare_fix_features import sha256
        manifest = json.loads(feature_path.with_name("feature_manifest.json").read_text())
        if manifest["features_sha256"] != sha256(feature_path):
            raise ValueError("Corrected feature cache checksum mismatch")
        if manifest["identity"]["source_sha256"] != sha256(original):
            raise ValueError("Corrected features refer to a different original cache")
        if manifest["identity"]["usages_sha256"] != sha256(ROOT / "data/raw/dev/SV/usages.jsonl"):
            raise ValueError("Corrected features refer to different usages")
        with np.load(feature_path) as cache:
            arrays.update({key: cache[key] for key in cache.files})
        if arrays["doc_ids"].tolist() != usages.sentence_id.astype(str).tolist():
            raise ValueError("Corrected cache identities do not match usages")
    query_map = {str(word): arrays["queries"][i] for i, word in enumerate(arrays["query_words"])}
    queries = np.vstack([query_map[str(word)] for word in data.word])
    docs = _interaction_vectors(arrays["documents"][indices], queries)
    old_contexts = arrays.get("legacy_contexts", arrays["classifier_contexts"])[indices]
    features = {"docs": docs, "legacy_both": np.hstack([docs, _interaction_vectors(old_contexts, queries)])}
    if not original_only:
        fixed = _interaction_vectors(arrays["classifier_contexts"][indices], queries)
        mean = _interaction_vectors(arrays["reencoded_contexts"][indices], queries)
        target = _interaction_vectors(arrays["target_tokens"][indices], queries)
        features.update(fixed_both=np.hstack([docs, fixed]), window_mean=mean,
                        target=target, docs_target=np.hstack([docs, target]))
    return features


def check_isolation(train, validation):
    if set(train.near_dup) & set(validation.near_dup):
        raise AssertionError("Near-duplicate group crossed an evaluation boundary")


def component_predictions(name, data, train_indices, test_indices, fold, features, output, identity):
    feature, regularization, weighted = COMPONENTS[name]
    key = digest_bytes(json.dumps({"identity": identity, "name": name, "fold": fold,
                                  "spec": COMPONENTS[name]}, sort_keys=True).encode())
    path = output / "component_cache" / f"fold_{fold}_{name}_{key[:16]}.npz"
    if path.exists():
        with np.load(path) as cached:
            if not np.array_equal(cached["train_indices"], train_indices) or not np.array_equal(cached["test_indices"], test_indices):
                raise ValueError("Cached component has different split identities")
            return cached["inner_probs"], cached["test_probs"]
    train = data.iloc[train_indices]
    test = data.iloc[test_indices]
    check_isolation(train, test)
    inner = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42 + fold * 10)
    strat = train.word.astype(str) + "_" + train.label.astype(str)
    inner_probs = np.full(len(train), np.nan)
    factory = (lambda seed: LemmaBalancedSVM(seed=seed)) if feature == "svm" else (
        lambda seed: DenseDefinitionModel(features[feature], seed=seed, C=regularization, per_lemma_weights=weighted))
    start = time.perf_counter()
    for fit_indices, val_indices in inner.split(train, strat, train.near_dup):
        fit, validation = train.iloc[fit_indices], train.iloc[val_indices]
        check_isolation(fit, validation)
        model = factory(42 + fold * 10 + 1)
        model.fit(fit)
        inner_probs[val_indices] = model.predict_proba(validation)
    model = factory(42 + fold)
    model.fit(train)
    test_probs = model.predict_proba(test)
    if not np.isfinite(inner_probs).all() or not np.isfinite(test_probs).all():
        raise AssertionError("Incomplete OOF predictions")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, inner_probs=inner_probs, test_probs=test_probs,
                        train_indices=train_indices, test_indices=test_indices)
    print(f"Fold {fold + 1}/5: {name} fitted ({time.perf_counter() - start:.1f}s)", flush=True)
    return inner_probs, test_probs


def calibration_options(train, probs):
    # The expensive global/local searches are shared; only shrinkage changes.
    local = best_threshold(train.label.to_numpy(), probs, train.word.to_numpy(), shrinkage=0.0)
    options = {}
    for shrinkage in SHRINKAGES:
        calibration = {"global_threshold": local["global_threshold"], "shrinkage": shrinkage,
                       "per_word": {word: shrinkage * local["global_threshold"] + (1 - shrinkage) * threshold
                                    for word, threshold in local["per_word"].items()}}
        pred = apply_calibrated_thresholds(train.word.to_numpy(), probs, calibration)
        options[shrinkage] = (official_f1(train.word, train.label, pred), calibration)
    return options


def evaluate(output, feature_path, original_only=False):
    start_time = time.perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    data = load_data().reset_index(drop=True)
    features = make_features(data, feature_path, original_only)
    feature_signatures = {name: digest_bytes(matrix.tobytes()) for name, matrix in features.items()}
    source_hashes = {path: digest_bytes((ROOT / path).read_bytes()) for path in [
        "scripts/stage3_definition_matching.py", "eval_harness.py", "scripts/evaluate_separate_fixes.py",
        "scripts/prepare_fix_features.py", "src/eda/embedding_analysis.py"]}
    code_signature = digest_bytes(json.dumps(source_hashes, sort_keys=True).encode())
    data_signature = digest_bytes(data[["word", "sentence_id", "text", "label", "near_dup"]].to_json().encode())
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    strat = data.word.astype(str) + "_" + data.label.astype(str)
    splits = list(outer.split(data, strat, data.near_dup))
    selected_components = {name: spec for name, spec in COMPONENTS.items() if spec[0] in features or spec[0] == "svm"}
    selected_ablations = {name: spec for name, spec in ABLATIONS.items()
                          if spec[0] in selected_components or (name == "combined_inner_selected" and not original_only)}
    config = {"outer_folds": 5, "inner_folds": 3, "outer_seed": 42, "inner_seed": "42 + outer_fold * 10",
              "grouping": "near_dup_groups(Jaccard >= 0.80)", "headline_metric": "official equal-word macro-F1",
              "components": selected_components, "ablations": selected_ablations, "combined_components": COMBINED_COMPONENTS,
              "combined_dense_weights": [1.0, 0.8], "shrinkage_grid": SHRINKAGES,
              "feature_signatures": feature_signatures, "code_signature": code_signature,
              "source_sha256": source_hashes,
              "packages": {package: version(package) for package in ["numpy", "pandas", "scikit-learn", "scipy", "torch", "transformers"]},
              "rows": len(data), "near_duplicate_groups": int(data.near_dup.nunique()),
              "data_signature": data_signature, "original_only": original_only,
              "limitations": "Reused development data; outer splits were inspected previously. No hidden-test or untouched-holdout claim."}
    phase = "original" if original_only else "all"
    dump_json(output / f"protocol_{phase}.json", config)
    fold_ids = np.full(len(data), -1, dtype=int)
    for fold, (_, test_indices) in enumerate(splits):
        fold_ids[test_indices] = fold
    split_table = data[["word", "sentence_id", "near_dup", "label"]].copy()
    split_table["outer_test_fold"] = fold_ids
    split_table.to_csv(output / "outer_splits.csv", index=False)
    predictions = {name: np.full(len(data), -1, dtype=int) for name in selected_ablations}
    probabilities = {name: np.full(len(data), np.nan) for name in selected_ablations}
    selections = []
    for fold, (train_indices, test_indices) in enumerate(splits):
        train, test = data.iloc[train_indices], data.iloc[test_indices]
        outputs = {}
        for name, spec in selected_components.items():
            identity = {"features": feature_signatures.get(spec[0], "text_only"), "code": code_signature, "data": data_signature}
            outputs[name] = component_predictions(name, data, train_indices, test_indices, fold, features, output, identity)
        options_cache = {}

        def candidate(component, alpha):
            key = (component, alpha)
            if key not in options_cache:
                inner_probs, test_probs = outputs[component]
                if alpha < 1.0:
                    svm_inner, svm_test = outputs["lemma_svm"]
                    inner_probs = alpha * inner_probs + (1 - alpha) * svm_inner
                    test_probs = alpha * test_probs + (1 - alpha) * svm_test
                options_cache[key] = (test_probs, calibration_options(train, inner_probs))
            return options_cache[key]

        for name, (component, alpha, shrinkage, _) in selected_ablations.items():
            if name == "combined_inner_selected":
                choices = []
                for component_option in COMBINED_COMPONENTS:
                    for alpha_option in [1.0, 0.8]:
                        _, options = candidate(component_option, alpha_option)
                        for shrinkage_option, (score, _) in options.items():
                            choices.append((score, component_option, alpha_option, shrinkage_option))
                # Stable declaration order resolves ties; outer labels are never consulted.
                _, component, alpha, shrinkage = max(choices, key=lambda item: item[0])
            test_probs, options = candidate(component, alpha)
            if shrinkage == "select":
                shrinkage = max(SHRINKAGES, key=lambda value: options[value][0])
            inner_score, calibration = options[shrinkage]
            predictions[name][test_indices] = apply_calibrated_thresholds(test.word.to_numpy(), test_probs, calibration)
            probabilities[name][test_indices] = test_probs
            selections.append({"system": name, "outer_fold": fold, "component": component,
                               "dense_weight": alpha, "shrinkage": shrinkage, "inner_training_f1": inner_score,
                               "calibration": calibration})
        dump_json(output / f"selections_{phase}.json", selections)
        print(f"Fold {fold + 1}/5 selections frozen; outer scores withheld until all folds finish.", flush=True)
    summary = []
    per_word_scores = {}
    for name, (_, _, _, reference) in selected_ablations.items():
        preds, probs = predictions[name], probabilities[name]
        if (preds < 0).any() or not np.isfinite(probs).all():
            raise AssertionError(f"Incomplete predictions for {name}")
        score, word_scores = official_f1(data.word, data.label, preds, per_word=True)
        per_word_scores[name] = word_scores
        prediction_table = data[["word", "sentence_id", "period_label", "label", "near_dup"]].copy()
        prediction_table["outer_fold"] = fold_ids
        prediction_table["prediction"] = preds
        prediction_table["probability"] = probs
        folder = output / name
        folder.mkdir(exist_ok=True)
        prediction_table.to_csv(folder / "predictions.csv", index=False)
        diagnostics(data, preds, probs).to_csv(folder / "diagnostics.csv", index=False)
        fold_scores = [official_f1(data.iloc[indices].word, data.iloc[indices].label, preds[indices]) for _, indices in splits]
        summary.append({"system": name, "official_f1": score, "pooled_macro_f1": f1_score(data.label, preds, average="macro"),
                        "accuracy": accuracy_score(data.label, preds), "reference": reference,
                        "fold_f1": fold_scores})
    by_name = {row["system"]: row for row in summary}
    rng = np.random.default_rng(42)
    boot_indices = rng.integers(0, data.word.nunique(), size=(10000, data.word.nunique()))
    for row in summary:
        reference = row["reference"]
        if reference not in by_name:
            continue
        row["delta_vs_reference"] = row["official_f1"] - by_name[reference]["official_f1"]
        words = sorted(per_word_scores[row["system"]])
        differences = np.array([per_word_scores[row["system"]][w] - per_word_scores[reference][w] for w in words])
        interval = np.quantile(differences[boot_indices].mean(axis=1), [0.025, 0.975])
        row["paired_word_bootstrap_ci95"] = interval.tolist()
    dump_json(output / f"results_{phase}.json", {"protocol": config, "summary": summary,
                                               "per_word_f1": per_word_scores, "elapsed_seconds": time.perf_counter()-start_time})
    pd.DataFrame([{key: value for key, value in row.items() if key != "fold_f1"} for row in summary]).to_csv(
        output / f"summary_{phase}.csv", index=False)
    print(pd.DataFrame(summary)[["system", "official_f1", "reference"]].to_string(index=False), flush=True)
    print(f"Finished in {time.perf_counter() - start_time:.1f}s; results in {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/separate_fixes")
    parser.add_argument("--features", type=Path, default=ROOT / "results/separate_fixes/features/offset_features.npz")
    parser.add_argument("--original-only", action="store_true", help="Run cached-feature ablations while new features are prepared")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    with threadpool_limits(limits=args.threads):
        evaluate(args.output, args.features, args.original_only)
