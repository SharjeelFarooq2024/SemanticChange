"""Thread-safe repository data loader and live offline XLM-R inference service."""
from __future__ import annotations

from collections import Counter
import csv
import json
from pathlib import Path
import sys
import threading
import time
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
A3_ROOT = ROOT / "Assignment_3"

for _path in (A3_ROOT, ROOT):
    _text = str(_path)
    if _text in sys.path:
        sys.path.remove(_text)
    sys.path.insert(0, _text)


ALL_PERIODS = [
    "1880-1883",
    "1888-1891",
    "1896-1899",
    "1904-1907",
    "1912-1915",
    "2006-2007",
    "2010-2011",
    "2014-2015",
    "2018-2019",
    "2022-2023",
]

MAX_TEXT_LENGTH = 8000


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _read_csv_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _safe_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        parsed = float(value)
        return parsed if np.isfinite(parsed) else None
    except (TypeError, ValueError):
        return None


def _safe_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


class ProjectDataService:
    """Loads verified SemEval-SV artifacts once and serves fast queries & live inference."""

    def __init__(self, root: Path = ROOT) -> None:
        self.root = Path(root)
        self._data_lock = threading.Lock()
        self._model_lock = threading.Lock()
        self._store: dict[str, Any] | None = None
        self._live_bundle: dict[str, Any] | None = None
        self._tokenizer: Any = None
        self._encoder: Any = None
        self._model_folder: Path | None = None

    def _ensure_loaded(self) -> dict[str, Any]:
        if self._store is not None:
            return self._store
        with self._data_lock:
            if self._store is not None:
                return self._store
            self._store = self._load_all()
            return self._store

    def _load_all(self) -> dict[str, Any]:
        raw_dir = self.root / "data/raw/dev/SV"
        xlmr_dir = self.root / "Assignment_3/best_xlmr"

        usages = pd.DataFrame(_read_jsonl(raw_dir / "usages.jsonl"))
        definitions = pd.DataFrame(_read_jsonl(raw_dir / "definitions.jsonl"))
        subtask2 = pd.DataFrame(_read_jsonl(raw_dir / "subtask2.jsonl")).rename(columns={"label": "gold"})
        subtask1 = pd.DataFrame(_read_jsonl(raw_dir / "subtask1.jsonl")).rename(columns={"label": "senses"})

        preds_path = xlmr_dir / "results/predictions.csv"
        preds = pd.read_csv(preds_path) if preds_path.exists() else pd.DataFrame()

        metrics_json = _read_json(xlmr_dir / "results/metrics.json")
        verif_json = _read_json(xlmr_dir / "results/verification.json")
        config_json = _read_json(xlmr_dir / "config.json")
        model_meta_path = xlmr_dir / "artifacts/model.json"
        model_meta = _read_json(model_meta_path) if model_meta_path.exists() else {}
        tasks_dir = self.root / "Assignment_3/original_xlmr_all_tasks/results/swedish"
        tasks_metrics_path = tasks_dir / "metrics.json"
        tasks_metrics = _read_json(tasks_metrics_path) if tasks_metrics_path.exists() else None
        cluster_rows = _read_csv_records(tasks_dir / "SV_cluster_assignments.csv")
        clusters = {(r["word"], r["sentence_id"]): _safe_int(r["cluster"]) for r in cluster_rows}
        task_word_rows = _read_csv_records(tasks_dir / "SV_subtask1_per_word.csv")
        task_distributions = _read_csv_records(tasks_dir / "SV_sense_distributions.csv")
        task_changes = _read_csv_records(tasks_dir / "SV_temporal_change.csv")
        sense_ablation_dir = self.root / "Assignment_3/original_xlmr_all_tasks/ablations"
        sense_ablations = _read_csv_records(sense_ablation_dir / "summary.csv")

        merged = usages.merge(subtask2, on=["word", "sentence_id"], how="left", validate="one_to_one")
        merged = merged.merge(
            subtask1[["word", "sentence_id", "senses"]],
            on=["word", "sentence_id"],
            how="left",
            validate="one_to_one",
        )
        if not preds.empty:
            merged = merged.merge(
                preds[["word", "sentence_id", "near_dup", "outer_fold", "prediction", "score"]],
                on=["word", "sentence_id"],
                how="left",
                validate="one_to_one",
            )
        else:
            merged["near_dup"] = np.arange(len(merged))
            merged["outer_fold"] = 0
            merged["prediction"] = None
            merged["score"] = None

        def_map = {str(r["word"]): str(r["definition"]) for r in definitions.to_dict("records")}
        fold_thresholds: dict[tuple[int, str], float] = {}
        for fold_entry in metrics_json.get("folds", []):
            fold_id = int(fold_entry["fold"])
            per_word_cal = fold_entry.get("calibration", {}).get("per_word", {})
            for w_name, th_val in per_word_cal.items():
                fold_thresholds[(fold_id, str(w_name))] = float(th_val)

        full_word_thresholds = {
            str(k): float(v)
            for k, v in model_meta.get("calibration", {}).get("per_word", {}).items()
        }

        ablation_rows = _read_csv_records(xlmr_dir / "ablations/summary.csv")
        ablation_seeds = _read_csv_records(xlmr_dir / "ablations/seed_metrics.csv")
        model_scores = _read_csv_records(self.root / "Assignment_3/results/model_scores.csv")
        error_taxonomy = _read_csv_records(self.root / "Assignment_3/runs/completed/tables/error_taxonomy_summary.csv")
        retrieval_metrics = _read_csv_records(self.root / "Assignment_2/outputs/evaluation/retrieval_metrics_comparison.csv")
        rrf_ablation = _read_csv_records(self.root / "Assignment_2/outputs/evaluation/ablation_fusion_k.csv")
        classical_rows = _read_csv_records(self.root / "outputs/baselines/tables/subtask2_comparison.csv")
        demo_inputs = _read_jsonl(xlmr_dir / "demo_inputs.jsonl") if (xlmr_dir / "demo_inputs.jsonl").exists() else []

        records: list[dict[str, Any]] = []
        for row in merged.to_dict("records"):
            gold = _safe_int(row.get("gold"))
            pred = _safe_int(row.get("prediction"))
            fold_id = _safe_int(row.get("outer_fold")) or 0
            word = str(row["word"])
            text = str(row["text"])
            start = int(row["start"])
            end = int(row["end"])
            senses = row.get("senses")
            if not isinstance(senses, list):
                senses = []
            if gold == 1 and pred == 1:
                outcome = "tp"
            elif gold == 0 and pred == 0:
                outcome = "tn"
            elif gold == 0 and pred == 1:
                outcome = "fp"
            elif gold == 1 and pred == 0:
                outcome = "fn"
            else:
                outcome = "unknown"

            records.append({
                "word": word,
                "sentence_id": str(row["sentence_id"]),
                "text": text,
                "start": start,
                "end": end,
                "target_surface": text[start:end] if 0 <= start < end <= len(text) else word,
                "pos": str(row.get("pos", "")),
                "period_label": str(row.get("period_label", "")),
                "year": str(row.get("year", "")),
                "gold": gold,
                "prediction": pred,
                "score": _safe_float(row.get("score")),
                "threshold": fold_thresholds.get((fold_id, word), full_word_thresholds.get(word, 0.5)),
                "near_dup": _safe_int(row.get("near_dup")),
                "outer_fold": fold_id,
                "outcome": outcome,
                "senses": [str(s) for s in senses],
                "predicted_cluster": clusters.get((word, str(row["sentence_id"]))),
            })

        return {
            "records": records,
            "definitions": def_map,
            "metrics": metrics_json,
            "verification": verif_json,
            "config": config_json,
            "model_meta": model_meta,
            "full_word_thresholds": full_word_thresholds,
            "ablation_rows": ablation_rows,
            "ablation_seeds": ablation_seeds,
            "model_scores": model_scores,
            "error_taxonomy": error_taxonomy,
            "retrieval_metrics": retrieval_metrics,
            "rrf_ablation": rrf_ablation,
            "classical_rows": classical_rows,
            "demo_inputs": demo_inputs,
            "tasks_metrics": tasks_metrics,
            "task_word_rows": task_word_rows,
            "task_distributions": task_distributions,
            "task_changes": task_changes,
            "sense_ablations": sense_ablations,
        }

    def health(self) -> dict[str, Any]:
        store = self._ensure_loaded()
        revision = store["config"]["encoder"]["revision"]
        required = list(store["config"]["encoder"]["files_sha256"])
        snapshot_dirs = [
            self.root / "Assignment_3/best_xlmr/model_cache" / revision,
            Path.home() / ".cache/huggingface/hub/models--FacebookAI--xlm-roberta-base/snapshots" / revision,
            self.root / "data/processed/eda/embeddings/models--FacebookAI--xlm-roberta-base/snapshots" / revision,
        ]
        offline_encoder_ready = any(all((d / name).is_file() for name in required) for d in snapshot_dirs)
        checkpoint_ready = (self.root / "Assignment_3/best_xlmr/artifacts/model.joblib").is_file()
        return {
            "status": "ok",
            "rows": len(store["records"]),
            "words": len(store["definitions"]),
            "offline_encoder_ready": offline_encoder_ready,
            "checkpoint_ready": checkpoint_ready,
            "live_encoder_loaded": self._encoder is not None,
            "three_task_results_ready": store["tasks_metrics"] is not None,
        }

    def get_overview(self) -> dict[str, Any]:
        store = self._ensure_loaded()
        records = store["records"]
        metrics = store["metrics"]
        ablation_full = next((r for r in store["ablation_rows"] if r.get("variant") == "full"), None)
        mean_3seed = _safe_float(ablation_full.get("mean_official_f1")) if ablation_full else None
        std_3seed = _safe_float(ablation_full.get("std_over_split_seeds")) if ablation_full else None

        by_word_raw: dict[str, list[dict[str, Any]]] = {}
        for rec in records:
            by_word_raw.setdefault(rec["word"], []).append(rec)

        per_word_f1 = metrics.get("per_word_f1", {})
        words_summary: list[dict[str, Any]] = []
        for word, items in sorted(by_word_raw.items()):
            total = len(items)
            pos_count = sum(1 for r in items if r["gold"] == 1)
            fp = sum(1 for r in items if r["outcome"] == "fp")
            fn = sum(1 for r in items if r["outcome"] == "fn")
            correct = sum(1 for r in items if r["outcome"] in ("tp", "tn"))
            periods = sorted({r["period_label"] for r in items if r["period_label"]})
            pos_tags = sorted({r["pos"] for r in items if r["pos"]})
            words_summary.append({
                "word": word,
                "definition": store["definitions"].get(word, ""),
                "official_f1": float(per_word_f1.get(word, 0.0)),
                "usage_count": total,
                "positive_count": pos_count,
                "positive_rate": pos_count / total if total else 0.0,
                "accuracy": correct / total if total else 0.0,
                "fp_count": fp,
                "fn_count": fn,
                "threshold": store["full_word_thresholds"].get(word, 0.5),
                "periods_present": len(periods),
                "first_period": periods[0] if periods else "",
                "last_period": periods[-1] if periods else "",
                "pos": ", ".join(pos_tags),
            })
        words_summary.sort(key=lambda item: item["official_f1"], reverse=True)

        by_period_raw: dict[str, list[dict[str, Any]]] = {p: [] for p in ALL_PERIODS}
        for rec in records:
            by_period_raw.setdefault(rec["period_label"], []).append(rec)
        periods_summary = []
        for period in ALL_PERIODS:
            items = by_period_raw.get(period, [])
            total = len(items)
            gold_pos = sum(1 for r in items if r["gold"] == 1)
            pred_pos = sum(1 for r in items if r["prediction"] == 1)
            periods_summary.append({
                "period": period,
                "era": "Historical (1880-1915)" if period.startswith(("18", "19")) else "Modern (2006-2023)",
                "usage_count": total,
                "unique_words": len({r["word"] for r in items}),
                "gold_positive": gold_pos,
                "gold_positive_rate": gold_pos / total if total else 0.0,
                "pred_positive": pred_pos,
                "pred_positive_rate": pred_pos / total if total else 0.0,
            })

        score_lookup = {row["system"]: row for row in store["model_scores"]}
        progression = []
        specs = [
            ("majority", "Majority Baseline", "Baseline (5-seed CV)", None),
            ("bm25_naive_k50", "BM25 Retrieval (K=50)", "Assignment 2 (5-seed CV)", None),
            ("dense_train_tuned", "Dense E5-small (Train K*)", "Assignment 2 (5-seed CV)", None),
            ("frozen_xlmr_logistic_regression", "Frozen XLM-R Sentence LR", "Assignment 1/3 (5-seed CV)", None),
            ("tfidf_logistic_regression", "Word TF-IDF + LR", "Classical (5-seed CV)", None),
            ("word_char_tfidf_linear_svm", "Word+Char TF-IDF SVM", "Classical (5-seed CV)", None),
            ("advanced_hybrid", "Word-Aware Hybrid (Archived)", "Assignment 3 (5-seed CV)", None),
        ]
        for key, label, stage, override_val in specs:
            row = score_lookup.get(key)
            if row:
                progression.append({
                    "id": key,
                    "label": label,
                    "stage": stage,
                    "official_f1": float(row["mean"]) if override_val is None else override_val,
                    "std": _safe_float(row.get("std")),
                    "ci95_lo": _safe_float(row.get("ci95_lo")),
                    "ci95_hi": _safe_float(row.get("ci95_hi")),
                    "is_selected": False,
                })
        if mean_3seed is not None:
            progression.append({
                "id": "best_xlmr_3seed",
                "label": "Best XLM-R Target-Layer SVM (3-Seed Mean)",
                "stage": "Assignment 3 Selected (Seeds 42/100/2026)",
                "official_f1": mean_3seed,
                "std": std_3seed,
                "ci95_lo": None,
                "ci95_hi": None,
                "is_selected": True,
            })
        progression.append({
            "id": "best_xlmr_seed42",
            "label": "Best XLM-R Target-Layer SVM (Seed-42 Ref)",
            "stage": "Assignment 3 Reference CV",
            "official_f1": float(metrics["official_f1"]),
            "std": None,
            "ci95_lo": None,
            "ci95_hi": None,
            "is_selected": True,
        })

        fp_sample = next((r for r in records if r["outcome"] == "fp"), None)
        fn_sample = next((r for r in records if r["outcome"] == "fn"), None)
        pos_sample = next((r for r in records if r["outcome"] == "tp" and r["word"] == "motiv"), None)
        presets = [
            {
                "title": f"Demo #{idx + 1}: {item['word']} ({item.get('sentence_id', '')})",
                "word": item["word"],
                "text": item["text"],
                "start": item["start"],
                "end": item["end"],
                "note": f"From best_xlmr/demo_inputs.jsonl ({item.get('period_label', 'dev')})",
            }
            for idx, item in enumerate(store["demo_inputs"][:3])
        ]
        for label_txt, sample in [("Modern target match (motiv TP)", pos_sample), ("Boundary false positive (dev)", fp_sample), ("Missed match (dev FN)", fn_sample)]:
            if sample:
                presets.append({
                    "title": f"{label_txt}: {sample['word']} ({sample['period_label']})",
                    "word": sample["word"],
                    "text": sample["text"],
                    "start": sample["start"],
                    "end": sample["end"],
                    "note": f"Dev gold={sample['gold']}, OOF score={sample['score']:.3f}",
                })

        return {
            "tasks": self.get_tasks_summary(),
            "headline": {
                "model_name": store["config"]["model_name"],
                "encoder_name": store["config"]["encoder"]["name"],
                "encoder_revision": store["config"]["encoder"]["revision"],
                "official_f1_seed42": float(metrics["official_f1"]),
                "official_f1_3seed_mean": mean_3seed,
                "official_f1_3seed_std": std_3seed,
                "pooled_macro_f1": float(metrics["pooled_macro_f1"]),
                "accuracy": float(metrics["accuracy"]),
                "rows": int(metrics["rows"]),
                "near_duplicate_groups": int(metrics["near_duplicate_groups"]),
                "outer_folds": int(metrics["outer_folds"]),
                "inner_folds": int(metrics["inner_folds"]),
                "global_threshold": store["model_meta"].get("calibration", {}).get("global_threshold"),
                "shrinkage": store["config"]["evaluation"]["threshold_shrinkage"],
                "group_leakage": bool(store["verification"].get("group_leakage", False)),
                "reference_status": store["verification"].get("reference_check", {}).get("status", "unknown"),
                "prediction_disagreements": store["verification"].get("reference_check", {}).get("prediction_disagreements"),
                "scope_note": "Swedish development: 1a/1b joint sense induction; 2 grouped CV. No combined or hidden-test score.",
            },
            "folds": [
                {
                    "fold": int(f["fold"]),
                    "training_rows": int(f["training_rows"]),
                    "test_rows": int(f["test_rows"]),
                    "official_f1": float(f["official_f1"]),
                    "global_threshold": float(f["calibration"]["global_threshold"]),
                }
                for f in metrics.get("folds", [])
            ],
            "progression": progression,
            "words": words_summary,
            "periods": periods_summary,
            "presets": presets,
        }

    def get_ablations(self) -> dict[str, Any]:
        store = self._ensure_loaded()
        ablations = []
        for row in store["ablation_rows"]:
            ci_raw = row.get("paired_word_ci95", "")
            ci_parsed = None
            if ci_raw:
                try:
                    ci_parsed = json.loads(ci_raw)
                except json.JSONDecodeError:
                    ci_parsed = None
            ablations.append({
                "variant": row["variant"],
                "hypothesis": row["hypothesis"],
                "n_seeds": _safe_int(row["n_seeds"]),
                "mean_official_f1": _safe_float(row["mean_official_f1"]),
                "std_over_split_seeds": _safe_float(row["std_over_split_seeds"]),
                "delta_vs_full": _safe_float(row["delta_vs_full"]),
                "mean_pooled_macro_f1": _safe_float(row["mean_pooled_macro_f1"]),
                "mean_accuracy": _safe_float(row["mean_accuracy"]),
                "paired_word_ci95": ci_parsed,
                "exact_word_p": _safe_float(row.get("exact_word_p")),
                "holm_p": _safe_float(row.get("holm_p")),
            })
        seeds = [
            {
                "seed": _safe_int(r["seed"]),
                "variant": r["variant"],
                "official_f1": _safe_float(r["official_f1"]),
                "pooled_macro_f1": _safe_float(r["pooled_macro_f1"]),
                "accuracy": _safe_float(r["accuracy"]),
            }
            for r in store["ablation_seeds"]
        ]
        retrieval = [
            {
                "system": r["system"],
                "mrr": _safe_float(r["mrr"]),
                "map": _safe_float(r["map"]),
                "ndcg10": _safe_float(r["ndcg@10"]),
                "p10": _safe_float(r["p@10"]),
                "recall50": _safe_float(r["recall@50"]),
                "recall100": _safe_float(r["recall@100"]),
            }
            for r in store["retrieval_metrics"]
        ]
        rrf = [
            {
                "k": _safe_int(r.get("k_parameter")),
                "variant": r["variant"],
                "mrr": _safe_float(r["mrr"]),
                "map": _safe_float(r["map"]),
                "ndcg10": _safe_float(r["ndcg@10"]),
            }
            for r in store["rrf_ablation"]
        ]
        error_tax = [
            {
                "protocol": r["protocol"],
                "category": r["category"],
                "mean_count": _safe_float(r["mean_count"]),
                "std_count": _safe_float(r["std_count"]),
                "mean_error_share": _safe_float(r["mean_error_share"]),
            }
            for r in store["error_taxonomy"]
            if r.get("protocol") == "grouped_text"
        ]
        classical = [
            {
                "model": r["model"],
                "representation": r["representation"],
                "accuracy": _safe_float(r["accuracy"]),
                "macro_f1": _safe_float(r["macro_f1"]),
                "balanced_accuracy": _safe_float(r["balanced_accuracy"]),
            }
            for r in store["classical_rows"]
        ]
        return {
            "ablations": ablations,
            "seed_metrics": seeds,
            "retrieval_metrics": retrieval,
            "rrf_ablation": rrf,
            "error_taxonomy": error_tax,
            "classical_subtask2": classical,
            "sense_ablations": [
                {"variant": row["variant"], "hypothesis": row["hypothesis"],
                 **{key: _safe_float(row.get(key)) for key in
                    ("bcubed_f1", "bcubed_precision", "bcubed_recall", "spearman", "bcubed_delta", "spearman_delta")},
                 "predicted_clusters_total": _safe_int(row.get("predicted_clusters_total"))}
                for row in store["sense_ablations"]
            ],
            "sense_protocol": "Tasks 1a/1b: deterministic matched controls on the same Swedish corpus; original encoder and binary checkpoint unchanged. No seed SD or significance claim.",
            "binary_protocol": "Task 2: three-seed mean over 42, 100, 2026; compare against the 74.6037% full-model mean, not the 76.3276% reference seed.",
        }

    def get_tasks_summary(self) -> dict[str, Any]:
        store = self._ensure_loaded()
        metrics = store["tasks_metrics"]
        if metrics is None:
            return {"available": False, "message": "Three-task results are unavailable. Run the original_xlmr_all_tasks evaluation first.", "tasks": []}
        first, change, binary = (metrics[key] for key in ("subtask1a", "subtask1b", "subtask2"))
        return {
            "available": True, "pipeline": metrics["pipeline"], "language": metrics["language"],
            "rows": metrics["rows"], "words": metrics["words"],
            "scope": "Swedish development results. The three metrics have different protocols and are not a combined score.",
            "tasks": [
                {"id": "1a", "title": "Sense discovery", "metric": "B-cubed F1", "value": first["fcubed"],
                 "format": "percent", "scope": "Joint clustering of unlabeled usages", "precision": first["precision"], "recall": first["recall"]},
                {"id": "1b", "title": "Change over time", "metric": "Spearman correlation", "value": change["spearman"],
                 "format": "correlation", "scope": f"{change['eligible_adjacent_period_pairs']} eligible adjacent-period pairs", "minimum_instances": change["minimum_instances_per_period"]},
                {"id": "2", "title": "Target-sense matching", "metric": "Binary macro-F1", "value": binary["official_f1"],
                 "format": "percent", "scope": "Original 5-fold grouped development CV"},
            ],
            "verification": metrics["verification"],
            "binary_scope": "Original per-word classifiers support the ten trained Swedish words. A single-sentence prediction is Subtask 2 only.",
        }

    def get_task_detail(self, word: str) -> dict[str, Any]:
        store = self._ensure_loaded()
        if word not in store["definitions"]:
            raise ValueError(f"Unknown target word '{word}'")
        if store["tasks_metrics"] is None:
            return {"available": False, "word": word, "message": "Saved sense-discovery results are unavailable."}
        items = [r for r in store["records"] if r["word"] == word]
        by_period = {p: [r for r in items if r["period_label"] == p] for p in ALL_PERIODS}
        gold = {}
        for period, rows in by_period.items():
            counts = Counter()
            for row in rows:
                if row["senses"]:
                    for sense in row["senses"]:
                        counts[sense] += 1/len(row["senses"])
            gold[period] = counts
        from scipy.spatial.distance import jensenshannon
        changes = []
        for row in store["task_changes"]:
            if row["word"] != word:
                continue
            left, right = row["period_1"], row["period_2"]
            labels = sorted(set(gold.get(left, {})) | set(gold.get(right, {})))
            a = np.array([gold[left][s] for s in labels], dtype=float)
            b = np.array([gold[right][s] for s in labels], dtype=float)
            gold_distance = float(jensenshannon(a/a.sum(), b/b.sum(), base=2)) if a.sum() and b.sum() else None
            n1, n2 = len(by_period.get(left, [])), len(by_period.get(right, []))
            changes.append({"period_1": left, "period_2": right, "predicted_distance": _safe_float(row["js_distance_base2"]),
                            "gold_distance": gold_distance, "count_1": n1, "count_2": n2,
                            "eligible": n1 >= 10 and n2 >= 10})
        distributions = [{"period": row["period_label"], "cluster": _safe_int(row["cluster"]),
                          "count": _safe_int(row["count"]), "proportion": _safe_float(row["proportion"])}
                         for row in store["task_distributions"] if row["word"] == word]
        score = next((r for r in store["task_word_rows"] if r["word"] == word), {})
        return {"available": True, "word": word, "definition": store["definitions"][word], "usage_count": len(items),
                "bcubed_f1": _safe_float(score.get("bcubed_f1")), "bcubed_precision": _safe_float(score.get("bcubed_precision")),
                "bcubed_recall": _safe_float(score.get("bcubed_recall")), "clusters": _safe_int(score.get("predicted_clusters")),
                "periods": [p for p in ALL_PERIODS if by_period[p]], "distributions": distributions, "changes": changes,
                "scope": "Anonymous predicted cluster IDs are not aligned with gold sense IDs. Gold change uses fractional counts for ambiguous annotations."}

    def export_artifact(self, name: str) -> tuple[str, bytes]:
        base = self.root / "Assignment_3/original_xlmr_all_tasks"
        exports = {
            "task_metrics": (base / "results/swedish/metrics.json", "application/json; charset=utf-8"),
            "clusters": (base / "results/swedish/SV_cluster_assignments.csv", "text/csv; charset=utf-8"),
            "temporal": (base / "results/swedish/SV_temporal_change.csv", "text/csv; charset=utf-8"),
            "predictions_1": (base / "results/swedish/SV_subtask1.jsonl", "application/x-ndjson; charset=utf-8"),
            "predictions_2": (base / "results/swedish/SV_subtask2.jsonl", "application/x-ndjson; charset=utf-8"),
            "sense_ablations": (base / "ablations/summary.csv", "text/csv; charset=utf-8"),
            "binary_ablations": (self.root / "Assignment_3/best_xlmr/ablations/summary.csv", "text/csv; charset=utf-8"),
        }
        if name not in exports:
            raise ValueError("Unknown result export")
        path, mime = exports[name]
        return mime, path.read_bytes()

    def get_word_detail(self, word: str) -> dict[str, Any]:
        store = self._ensure_loaded()
        if word not in store["definitions"]:
            raise ValueError(f"Unknown target word '{word}'. Choose from: {sorted(store['definitions'])}")
        items = [r for r in store["records"] if r["word"] == word]
        by_period: dict[str, list[dict[str, Any]]] = {p: [] for p in ALL_PERIODS}
        for rec in items:
            by_period.setdefault(rec["period_label"], []).append(rec)

        timeline = []
        era_senses: dict[str, Counter[str]] = {"historical": Counter(), "modern": Counter()}
        for period in ALL_PERIODS:
            p_items = by_period.get(period, [])
            n = len(p_items)
            gold_pos = sum(1 for r in p_items if r["gold"] == 1)
            pred_pos = sum(1 for r in p_items if r["prediction"] == 1)
            correct = sum(1 for r in p_items if r["outcome"] in ("tp", "tn"))
            era_key = "historical" if period.startswith(("18", "19")) else "modern"
            s_counts: Counter[str] = Counter()
            for r in p_items:
                for s in r["senses"]:
                    s_counts[s] += 1
                    era_senses[era_key][s] += 1
            timeline.append({
                "period": period,
                "count": n,
                "gold_positive": gold_pos,
                "gold_positive_rate": (gold_pos / n) if n else None,
                "pred_positive_rate": (pred_pos / n) if n else None,
                "accuracy": (correct / n) if n else None,
                "top_senses": dict(s_counts.most_common(4)),
            })

        total = len(items)
        return {
            "word": word,
            "definition": store["definitions"][word],
            "official_f1": float(store["metrics"].get("per_word_f1", {}).get(word, 0.0)),
            "usage_count": total,
            "positive_count": sum(1 for r in items if r["gold"] == 1),
            "threshold": store["full_word_thresholds"].get(word, 0.5),
            "confusion": {
                "tp": sum(1 for r in items if r["outcome"] == "tp"),
                "tn": sum(1 for r in items if r["outcome"] == "tn"),
                "fp": sum(1 for r in items if r["outcome"] == "fp"),
                "fn": sum(1 for r in items if r["outcome"] == "fn"),
            },
            "timeline": timeline,
            "era_senses": {
                "historical": dict(era_senses["historical"].most_common(6)),
                "modern": dict(era_senses["modern"].most_common(6)),
            },
        }

    def filter_usages(
        self,
        *,
        word: str | None = None,
        period: str | None = None,
        outcome: str | None = None,
        fold: int | None = None,
        query: str = "",
        offset: int = 0,
        limit: int = 25,
    ) -> dict[str, Any]:
        store = self._ensure_loaded()
        if word and word != "all" and word not in store["definitions"]:
            raise ValueError(f"Unknown target word '{word}'")
        if outcome and outcome not in ("all", "correct", "errors", "tp", "tn", "fp", "fn"):
            raise ValueError(f"Invalid outcome filter '{outcome}'")

        q = query.strip().casefold()
        filtered: list[dict[str, Any]] = []
        for rec in store["records"]:
            if word and word != "all" and rec["word"] != word:
                continue
            if period and period != "all" and rec["period_label"] != period:
                continue
            if fold is not None and rec["outer_fold"] != fold:
                continue
            if outcome == "errors" and rec["outcome"] not in ("fp", "fn"):
                continue
            if outcome == "correct" and rec["outcome"] not in ("tp", "tn"):
                continue
            if outcome in ("tp", "tn", "fp", "fn") and rec["outcome"] != outcome:
                continue
            if q and q not in rec["text"].casefold() and q not in rec["sentence_id"].casefold():
                continue
            filtered.append(rec)

        counts = Counter(r["outcome"] for r in filtered)
        safe_offset = max(0, offset)
        safe_limit = min(max(1, limit), 100)
        return {
            "total": len(filtered),
            "offset": safe_offset,
            "limit": safe_limit,
            "summary": {
                "tp": counts.get("tp", 0),
                "tn": counts.get("tn", 0),
                "fp": counts.get("fp", 0),
                "fn": counts.get("fn", 0),
            },
            "items": filtered[safe_offset : safe_offset + safe_limit],
        }

    def _ensure_live_models(self) -> tuple[dict[str, Any], Any, Any, Path]:
        if self._live_bundle is not None and self._tokenizer is not None and self._encoder is not None:
            assert self._model_folder is not None
            return self._live_bundle, self._tokenizer, self._encoder, self._model_folder

        with self._model_lock:
            if self._live_bundle is not None and self._tokenizer is not None and self._encoder is not None:
                assert self._model_folder is not None
                return self._live_bundle, self._tokenizer, self._encoder, self._model_folder

            import warnings
            import joblib
            import torch
            from best_xlmr.features import load_encoder, resolve_model
            from best_xlmr.run import _ensure_local_hf_hub_cache

            ckpt_path = self.root / "Assignment_3/best_xlmr/artifacts/model.joblib"
            if not ckpt_path.is_file():
                raise FileNotFoundError(f"Trained checkpoint not found at {ckpt_path}")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                bundle = joblib.load(ckpt_path)

            config = bundle["config"]
            _ensure_local_hf_hub_cache(config, model_dir=None)
            model_folder = resolve_model(config, model_dir=None, allow_download=False)
            torch.set_num_threads(int(config["features"]["torch_threads"]))
            tokenizer, encoder = load_encoder(model_folder, config)

            self._live_bundle = bundle
            self._tokenizer = tokenizer
            self._encoder = encoder
            self._model_folder = model_folder
            return bundle, tokenizer, encoder, model_folder

    def predict_live(self, word: str, text: str, start: int, end: int) -> dict[str, Any]:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Input text must be a non-empty string")
        if len(text) > MAX_TEXT_LENGTH:
            raise ValueError(f"Input text exceeds {MAX_TEXT_LENGTH} characters")
        if isinstance(start, bool) or isinstance(end, bool):
            raise ValueError("Offsets must be integers")
        try:
            start_i, end_i = int(start), int(end)
        except (TypeError, ValueError) as exc:
            raise ValueError("Offsets must be integers") from exc
        if start_i < 0 or end_i <= start_i or end_i > len(text) or not text[start_i:end_i].strip():
            raise ValueError("Invalid character offsets [start, end] within text")

        started = time.perf_counter()
        bundle, tokenizer, encoder, _ = self._ensure_live_models()
        if word not in bundle["model"].heads:
            raise ValueError(f"Unsupported word '{word}'. Trained words: {sorted(bundle['model'].heads)}")

        import torch
        from sklearn.preprocessing import normalize
        from threadpoolctl import threadpool_limits
        from best_xlmr.pipeline import apply_calibration, training_context_hashes

        config = bundle["config"]
        settings = config["features"]
        radius = int(settings["radius_characters"])
        left = max(0, start_i - radius)
        right = min(len(text), end_i + radius)
        context = text[left:right]
        span_start, span_end = start_i - left, end_i - left

        with self._model_lock:
            inputs = tokenizer(
                [context],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=int(settings["max_length"]),
                return_offsets_mapping=True,
            )
            offsets = inputs.pop("offset_mapping")
            mask = (
                (offsets[0, :, 0] < span_end)
                & (offsets[0, :, 1] > span_start)
                & (offsets[0, :, 1] > offsets[0, :, 0])
            )
            if not mask.any():
                raise ValueError("Selected span produced no non-empty subword tokens")
            mask_tensor = mask.unsqueeze(0).unsqueeze(-1)
            with torch.inference_mode():
                states = encoder(**inputs, output_hidden_states=True).hidden_states
                dtype = states[-1].dtype
                m = mask_tensor.to(dtype)
                upper = torch.stack([(states[layer] * m).sum(1) / m.sum(1) for layer in settings["upper_layers"]]).mean(0).numpy()
                middle = torch.stack([(states[layer] * m).sum(1) / m.sum(1) for layer in settings["middle_layers"]]).mean(0).numpy()

            features = normalize(np.hstack([upper, middle]).astype(np.float32))
            words_arr = np.array([word])
            with threadpool_limits(limits=int(config["evaluation"]["numerical_threads"])):
                score = float(bundle["model"].predict_scores(features, words_arr)[0])
            pred = int(apply_calibration(words_arr, np.array([score]), bundle["calibration"])[0])

        overlap_df = pd.DataFrame([{"word": word, "sentence_id": "ui_live", "text": text, "start": start_i, "end": end_i}])
        overlap = bool(training_context_hashes(overlap_df)[0] in set(bundle.get("training_context_hashes", [])))
        word_threshold = float(bundle["calibration"]["per_word"].get(word, bundle["calibration"]["global_threshold"]))
        global_threshold = float(bundle["calibration"]["global_threshold"])
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 1)

        store = self._ensure_loaded()
        return {
            "word": word,
            "definition": store["definitions"].get(word, ""),
            "target_surface": text[start_i:end_i],
            "start": start_i,
            "end": end_i,
            "context_window": context,
            "target_subwords": int(mask.sum().item()),
            "context_tokens": int(inputs["attention_mask"].sum().item()),
            "score": score,
            "word_threshold": word_threshold,
            "global_threshold": global_threshold,
            "margin_from_threshold": score - word_threshold,
            "prediction": pred,
            "prediction_label": (
                "Matches target definition (1)" if pred == 1 else "Does not match target definition (0)"
            ),
            "training_context_overlap": overlap,
            "latency_ms": elapsed_ms,
        }

    def run_retrieval(
        self,
        *,
        word: str,
        system: str = "hybrid",
        mode: str = "saved",
        definition: str | None = None,
        top_k: int = 8,
    ) -> dict[str, Any]:
        store = self._ensure_loaded()
        if word not in store["definitions"]:
            raise ValueError(f"Unknown word '{word}'. Choose from: {sorted(store['definitions'])}")
        if system not in ("bm25", "dense", "hybrid", "dense_xlmr"):
            raise ValueError(f"Unsupported retrieval system '{system}'")
        if mode not in ("saved", "live"):
            raise ValueError(f"Unsupported retrieval mode '{mode}'")
        top_k_i = int(top_k)
        if not 1 <= top_k_i <= 25:
            raise ValueError("top_k must be between 1 and 25")

        from Assignment_3.src.inference import retrieval_demo
        from Assignment_3.src.runtime import load_config

        config = load_config()
        output_dir = self.root / config["output_dir"]
        return retrieval_demo(config, output_dir, word, system=system, mode=mode, definition=definition, top_k=top_k_i)
