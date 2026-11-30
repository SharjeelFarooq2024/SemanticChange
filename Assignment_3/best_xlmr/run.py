"""Prepare, reproduce, train and run the selected XLM-R-only model."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import sys
import time
from contextlib import redirect_stdout
from importlib.metadata import version
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
PACKAGE = Path(__file__).resolve().parent
sys.path.insert(0, str(PACKAGE.parent))

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from best_xlmr.features import cached_features, prepare_features
from best_xlmr.pipeline import (
    WordSVM, apply_calibration, calibrated_fit, fingerprint, input_identity,
    load_training, metrics, near_duplicate_groups, read_usages, sha256,
    training_context_hashes, validate_usages, write_json,
)


class Tee:
    def __init__(self, stream, handle):
        self.stream, self.handle = stream, handle
    def write(self, text):
        self.handle.write(text)
        self.handle.flush()
        return self.stream.write(text)
    def flush(self):
        self.handle.flush()
        self.stream.flush()


def environment():
    packages = ["numpy", "pandas", "scipy", "scikit-learn", "torch", "transformers", "tokenizers",
                "huggingface-hub", "safetensors", "joblib", "threadpoolctl"]
    return {"python": sys.version, "platform": platform.platform(), "processor": platform.processor(),
            "logical_cpus": os.cpu_count(), "device": "cpu", "packages": {name: version(name) for name in packages}}


def package_sources():
    return {path.name: sha256(path) for path in PACKAGE.glob("*.py")}


def save_checkpoint(path, head, calibration, frame, config, scope):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {"schema_version": 1, "model": head, "calibration": calibration, "config": config,
              "training_context_hashes": training_context_hashes(frame),
              "metadata": {"scope": scope, "training_rows": len(frame), "trained_words": sorted(head.heads),
                           "input_fingerprint": fingerprint(input_identity(frame)), "environment": environment(),
                           "source_sha256": package_sources()}}
    joblib.dump(bundle, path, compress=3)
    write_json(path.with_suffix(".json"), {**bundle["metadata"], "checkpoint_sha256": sha256(path),
                                           "bytes": path.stat().st_size, "calibration": calibration, "config": config})


def check_reference(frame, prediction, fold_ids, score):
    path = PACKAGE/"reference/predictions.csv"
    if not path.exists():
        return {"status": "reference_not_available"}
    reference = pd.read_csv(path)
    keys = list(zip(frame.word, frame.sentence_id))
    same = keys == list(zip(reference.word, reference.sentence_id)) and np.array_equal(frame.label, reference.label)
    if not same:
        return {"status": "different_dataset", "note": "Reference score applies only to the provided development data and configuration."}
    changed = int(np.sum(prediction != reference.prediction.to_numpy()))
    expected = metrics(reference.word, reference.label, reference.prediction)["official_f1"]
    folds_match = bool(np.array_equal(fold_ids, reference.outer_fold.to_numpy()))
    return {"status": "exact_match" if changed == 0 and folds_match and abs(score-expected) < 1e-12 else "mismatch",
            "prediction_disagreements": changed, "outer_folds_match": folds_match,
            "expected_official_f1": expected, "actual_official_f1": score, "difference": score-expected}


def vendored_score(frame, predictions):
    folder = PACKAGE.parent/"vendor/official"
    path = folder/"evaluation.py"
    if not path.exists():
        return None
    for extra in [folder, PACKAGE.parent/".deps"]:
        sys.path.insert(0, str(extra))
    spec = importlib.util.spec_from_file_location("best_xlmr_vendored_evaluation", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    gold = {f"{r.word};{r.sentence_id}": int(r.label) for r in frame.itertuples()}
    predicted = {f"{r.word};{r.sentence_id}": int(p) for r, p in zip(frame.itertuples(), predictions)}
    return float(module.compute_f1_score(gold, predicted, "best_xlmr_OOF"))


def export_official(path, frame, values):
    with Path(path).open("w", encoding="utf-8") as handle:
        for row, value in zip(frame.itertuples(), values):
            handle.write(json.dumps({"word": row.word, "sentence_id": row.sentence_id, "label": int(value)}, ensure_ascii=False)+"\n")


def evaluate(frame, features, groups, config, output, artifacts):
    output.mkdir(parents=True, exist_ok=True)
    settings = config["evaluation"]
    if len(np.unique(groups)) < settings["outer_folds"]:
        raise ValueError("Not enough independent groups for the configured outer CV")
    strat = frame.word.astype(str)+"_"+frame.label.astype(str)
    outer = StratifiedGroupKFold(n_splits=settings["outer_folds"], shuffle=True, random_state=settings["outer_seed"])
    prediction = np.full(len(frame), -1, dtype=int)
    scores = np.full(len(frame), np.nan)
    fold_ids = np.full(len(frame), -1, dtype=int)
    records, splits = [], []
    started = time.perf_counter()
    cpu_started = time.process_time()
    for fold, (train, test) in enumerate(outer.split(frame, strat, groups)):
        if set(groups[train]) & set(groups[test]):
            raise AssertionError("Outer group leakage")
        seed = settings["inner_seed_base"] + fold*settings["inner_seed_fold_multiplier"]
        head, calibration, inner_scores = calibrated_fit(features[train], frame.iloc[train], groups[train], config, seed)
        score = head.predict_scores(features[test], frame.word.to_numpy()[test])
        pred = apply_calibration(frame.word.to_numpy()[test], score, calibration)
        prediction[test], scores[test], fold_ids[test] = pred, score, fold
        score_info = metrics(frame.word.to_numpy()[test], frame.label.to_numpy()[test], pred)
        records.append({"fold": fold, "training_rows": len(train), "test_rows": len(test),
                        "official_f1": score_info["official_f1"], "inner_seed": seed, "calibration": calibration})
        save_checkpoint(artifacts/"folds"/f"fold_{fold}.joblib", head, calibration, frame.iloc[train], config, "outer_training_only")
        np.savez_compressed(artifacts/"folds"/f"fold_{fold}_oof.npz", train_indices=train, test_indices=test,
                            inner_scores=inner_scores, test_scores=score)
        print(f"Fold {fold+1}/{settings['outer_folds']} fitted and scored on held-out rows", flush=True)
    if (prediction < 0).any() or not np.isfinite(scores).all():
        raise AssertionError("Incomplete outer OOF predictions")
    table = frame[["word", "sentence_id", "period_label", "label"]].copy()
    table["near_dup"], table["outer_fold"], table["prediction"], table["score"] = groups, fold_ids, prediction, scores
    table.to_csv(output/"predictions.csv", index=False)
    table[["word", "sentence_id", "label", "near_dup", "outer_fold"]].to_csv(output/"splits.csv", index=False)
    export_official(output/"gold.jsonl", frame, frame.label)
    export_official(output/"predictions.jsonl", frame, prediction)
    result = metrics(frame.word, frame.label, prediction)
    vendor = vendored_score(frame, prediction)
    if vendor is not None and abs(vendor-result["official_f1"]) > 1e-12:
        raise AssertionError("Vendored official metric disagrees")
    reference = check_reference(frame, prediction, fold_ids, result["official_f1"])
    result.update({"scope": "Grouped development cross-validation", "rows": len(frame), "near_duplicate_groups": len(np.unique(groups)),
                   "outer_folds": settings["outer_folds"], "inner_folds": settings["inner_folds"], "folds": records,
                   "vendored_official_f1": vendor, "reference_check": reference, "config": config,
                   "source_sha256": package_sources(), "environment": environment(),
                   "wall_seconds": time.perf_counter()-started, "cpu_seconds": time.process_time()-cpu_started,
                   "limitations": "Fixed configuration selected during earlier development search; no untouched final-test score."})
    write_json(output/"metrics.json", result)
    pd.DataFrame([{"word": word, "official_word_f1": value} for word, value in result["per_word_f1"].items()]).to_csv(output/"per_word.csv", index=False)
    print(f"Official grouped development CV F1: {result['official_f1']:.16f} ({100*result['official_f1']:.4f}%)")
    print(f"Reference prediction check: {reference['status']}")
    if reference["status"] == "mismatch":
        raise AssertionError(f"Reference reproduction mismatch: {reference}. Check versions, configuration and input data.")
    return result


def train_full(frame, features, groups, config, artifacts):
    print("Fitting full-data checkpoint; this step does not measure test F1.", flush=True)
    started = time.perf_counter()
    head, calibration, inner_scores = calibrated_fit(features, frame, groups, config, config["evaluation"]["inner_seed_base"])
    path = artifacts/"model.joblib"
    save_checkpoint(path, head, calibration, frame, config, "full_training_data_for_inference")
    np.savez_compressed(artifacts/"full_training_oof.npz", inner_scores=inner_scores)
    print(f"Full-data checkpoint: {path} ({time.perf_counter()-started:.1f}s)", flush=True)


def verify(frame, features, config, output, artifacts):
    table = pd.read_csv(output/"predictions.csv")
    if list(zip(table.word, table.sentence_id)) != list(zip(frame.word, frame.sentence_id)):
        raise ValueError("Saved predictions do not match this dataset")
    np.testing.assert_array_equal(table.label, frame.label)
    groups = near_duplicate_groups(frame.text.tolist(), config["evaluation"]["near_duplicate_jaccard"])
    np.testing.assert_array_equal(table.near_dup, groups)
    replayed = 0
    for fold in sorted(table.outer_fold.unique()):
        test = np.flatnonzero(table.outer_fold.to_numpy() == fold)
        bundle = joblib.load(artifacts/"folds"/f"fold_{fold}.joblib")
        score = bundle["model"].predict_scores(features[test], frame.word.to_numpy()[test])
        prediction = apply_calibration(frame.word.to_numpy()[test], score, bundle["calibration"])
        np.testing.assert_array_equal(prediction, table.prediction.to_numpy()[test])
        with np.load(artifacts/"folds"/f"fold_{fold}_oof.npz") as cache:
            np.testing.assert_array_equal(cache["test_indices"], test)
            if set(groups[cache["train_indices"]]) & set(groups[test]):
                raise AssertionError("Group overlap in saved checkpoint split")
        replayed += len(test)
    result = metrics(frame.word, frame.label, table.prediction)
    reference = check_reference(frame, table.prediction.to_numpy(), table.outer_fold.to_numpy(), result["official_f1"])
    vendor = vendored_score(frame, table.prediction)
    if vendor is not None and abs(vendor-result["official_f1"]) > 1e-12:
        raise AssertionError("Official scorer mismatch")
    if reference["status"] == "mismatch":
        raise AssertionError(reference)
    write_json(output/"verification.json", {"replayed_prediction_rows": replayed, "group_leakage": False,
        "official_f1": result["official_f1"], "vendored_official_f1": vendor, "reference_check": reference,
        "checkpoint_sha256": sha256(artifacts/"model.joblib") if (artifacts/"model.joblib").exists() else None})
    print(f"Verified {replayed} checkpoint predictions; official F1 {result['official_f1']:.16f}")


def _ensure_local_hf_hub_cache(config, model_dir=None):
    """Reuse an already-verified workspace HF hub snapshot when default caches lack it."""
    if model_dir is not None or os.environ.get("HF_HUB_CACHE"):
        return
    encoder = config["encoder"]
    revision = encoder["revision"]
    required = list(encoder["files_sha256"])
    package_cache = PACKAGE / "model_cache" / revision
    if all((package_cache / name).is_file() for name in required):
        return
    default_hub = Path.home() / ".cache/huggingface/hub"
    for folder_name in ("models--FacebookAI--xlm-roberta-base", "models--xlm-roberta-base"):
        if all((default_hub / folder_name / "snapshots" / revision / name).is_file() for name in required):
            return
    repo_hub = PACKAGE.parents[1] / "data/processed/eda/embeddings"
    for folder_name in ("models--FacebookAI--xlm-roberta-base", "models--xlm-roberta-base"):
        if all((repo_hub / folder_name / "snapshots" / revision / name).is_file() for name in required):
            os.environ["HF_HUB_CACHE"] = str(repo_hub)
            return


def predict_frame(bundle, inputs, feature_path, model_dir=None, allow_download=False, force=False):
    config = bundle["config"]
    frame = validate_usages(inputs)
    unknown = sorted(set(frame.word)-set(bundle["model"].heads))
    if unknown:
        raise ValueError(f"Words absent from checkpoint training: {unknown}")
    _ensure_local_hf_hub_cache(config, model_dir)
    features = prepare_features(frame, config, feature_path, model_dir, allow_download, force)
    scores = bundle["model"].predict_scores(features, frame.word.to_numpy())
    labels = apply_calibration(frame.word.to_numpy(), scores, bundle["calibration"])
    return frame, labels, scores


def predict(args):
    bundle = joblib.load(args.checkpoint)
    config = bundle["config"]
    frame, labels, scores = predict_frame(bundle, read_usages(args.input), args.features,
                                        args.model_dir, args.allow_download, args.force_features)
    args.predictions.parent.mkdir(parents=True, exist_ok=True)
    export_official(args.predictions, frame, labels)
    overlap = int(sum(key in set(bundle["training_context_hashes"]) for key in training_context_hashes(frame)))
    write_json(args.predictions.with_suffix(".metadata.json"), {"rows": len(frame), "encoder": config["encoder"]["name"],
        "checkpoint_sha256": sha256(args.checkpoint), "training_context_overlap_rows": overlap,
        "evaluation_performed": False})
    print(f"Wrote {len(frame)} predictions to {args.predictions}; training-context overlap: {overlap} rows. No test F1 measured.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "evaluate", "train", "reproduce", "verify", "predict"])
    parser.add_argument("--config", type=Path, default=PACKAGE/"config.json")
    parser.add_argument("--data-dir", type=Path, default=PACKAGE.parents[1]/"data/raw/dev/SV")
    parser.add_argument("--artifacts", type=Path, default=PACKAGE/"artifacts")
    parser.add_argument("--output", type=Path, default=PACKAGE/"results")
    parser.add_argument("--features", type=Path)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--force-features", action="store_true")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--predictions", type=Path, default=PACKAGE/"results/new_predictions.jsonl")
    parser.add_argument("--checkpoint", type=Path, default=PACKAGE/"artifacts/model.joblib")
    args = parser.parse_args()
    args.features = args.features or args.artifacts/("predict_features.npz" if args.command == "predict" else "features.npz")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.command == "predict":
        if args.input is None:
            parser.error("predict requires --input usages.jsonl")
        with threadpool_limits(limits=config["evaluation"]["numerical_threads"]):
            predict(args)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    args.artifacts.mkdir(parents=True, exist_ok=True)
    with (args.output/"run.log").open("a", encoding="utf-8") as log, redirect_stdout(Tee(sys.stdout, log)):
        with threadpool_limits(limits=config["evaluation"]["numerical_threads"]):
            print(f"Command: {args.command}; config: {args.config}; data: {args.data_dir}", flush=True)
            frame = load_training(args.data_dir)
            _ensure_local_hf_hub_cache(config, args.model_dir)
            features = prepare_features(frame, config, args.features, args.model_dir, args.allow_download, args.force_features)
            if args.command == "prepare":
                return
            groups = near_duplicate_groups(frame.text.tolist(), config["evaluation"]["near_duplicate_jaccard"])
            if args.command in ["evaluate", "reproduce"]:
                evaluate(frame, features, groups, config, args.output, args.artifacts)
            if args.command in ["train", "reproduce"]:
                train_full(frame, features, groups, config, args.artifacts)
            if args.command in ["verify", "reproduce"]:
                verify(frame, features, config, args.output, args.artifacts)


if __name__ == "__main__":
    main()
