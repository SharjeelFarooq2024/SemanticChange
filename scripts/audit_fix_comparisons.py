"""Audit saved fix comparisons, split membership, overlap and conditional uncertainty.

This audits existing OOF predictions; it does not produce an untouched test set
or estimate uncertainty from retraining on new datasets.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from eval_harness import official_f1
from src.eda.embedding_analysis import build_usage_context


def digest(value):
    return hashlib.sha256(value).hexdigest()


def normalized(text):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", str(text).lower())).strip()


def overlap_audit(texts, folds, existing_groups, identifiers):
    """Check every eligible pair, including candidates skipped by the index."""
    clean = [normalized(text) for text in texts]
    tokens = [set(text.split()) for text in clean]
    lengths = np.array([len(token_set) for token_set in tokens])
    hits, crossed, omitted = [], [], []
    for i in range(len(tokens)):
        for j in range(i + 1, len(tokens)):
            smaller, larger = min(lengths[i], lengths[j]), max(lengths[i], lengths[j])
            if larger and smaller / larger < 0.80:
                continue
            if not larger:
                similarity = float(clean[i] == clean[j])
            else:
                common = len(tokens[i] & tokens[j])
                similarity = common / (lengths[i] + lengths[j] - common)
            if similarity < 0.80:
                continue
            pair = {"i": i, "j": j, "id_a": identifiers[i], "id_b": identifiers[j],
                    "jaccard": similarity, "exact_normalized": clean[i] == clean[j],
                    "fold_a": int(folds[i]), "fold_b": int(folds[j]),
                    "same_existing_group": bool(existing_groups[i] == existing_groups[j])}
            hits.append(pair)
            if not pair["same_existing_group"]:
                omitted.append(pair)
            if folds[i] != folds[j]:
                crossed.append(pair)
    affected = sorted({index for pair in crossed for index in [pair["i"], pair["j"]]})
    return {"pairs_at_jaccard_0_80": len(hits), "pairs_not_in_same_existing_group": len(omitted),
            "cross_outer_fold_pairs": len(crossed), "cross_outer_fold_exact_pairs": sum(p["exact_normalized"] for p in crossed),
            "affected_rows": affected, "cross_outer_fold_examples": crossed[:100],
            "omitted_group_examples": omitted[:100]}


def main():
    folder = ROOT / "results/separate_fixes"
    output = folder / "audit"
    output.mkdir(exist_ok=True)
    recorded = json.loads((folder / "results_all.json").read_text(encoding="utf-8"))
    protocol = recorded["protocol"]
    frames = {r["system"]: pd.read_csv(folder / r["system"] / "predictions.csv") for r in recorded["summary"]}
    base = frames["baseline_docs"]
    words, gold, folds, groups = (base[column].to_numpy() for column in ["word", "label", "outer_fold", "near_dup"])
    keys = list(zip(base.word, base.sentence_id))
    for name, frame in frames.items():
        assert list(zip(frame.word, frame.sentence_id)) == keys, name
        for column in ["label", "outer_fold", "near_dup"]:
            np.testing.assert_array_equal(base[column], frame[column])
    scorer_checks = {}
    for row in recorded["summary"]:
        name = row["system"]
        score = official_f1(words, gold, frames[name].prediction)
        assert abs(score - row["official_f1"]) < 1e-12
        scorer_checks[name] = score
    source_checks = {path: digest((ROOT / path).read_bytes()) == signature
                     for path, signature in protocol["source_sha256"].items()}
    if not all(source_checks.values()):
        changed = [path for path, ok in source_checks.items() if not ok]
        print(f"Note: source files updated after {folder.name} snapshot: {changed}")

    cache_checks, inner_folds_checked, selected_predictions_replayed = 0, 0, 0
    selections = json.loads((folder / "selections_all.json").read_text(encoding="utf-8"))
    for fold in range(5):
        train_indices, test_indices = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        assert not set(groups[train_indices]) & set(groups[test_indices])
        train = base.iloc[train_indices]
        splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42 + fold * 10)
        coverage = np.zeros(len(train), dtype=int)
        for fit, val in splitter.split(train, train.word.astype(str) + "_" + train.label.astype(str), train.near_dup):
            assert not set(train.iloc[fit].near_dup) & set(train.iloc[val].near_dup)
            coverage[val] += 1
            inner_folds_checked += 1
        assert (coverage == 1).all()
        fold_outputs = {}
        for name, spec in protocol["components"].items():
            identity = {"features": protocol["feature_signatures"].get(spec[0], "text_only"),
                        "code": protocol["code_signature"], "data": protocol["data_signature"]}
            key = digest(json.dumps({"identity": identity, "name": name, "fold": fold, "spec": spec}, sort_keys=True).encode())
            path = folder / "component_cache" / f"fold_{fold}_{name}_{key[:16]}.npz"
            with np.load(path) as cached:
                np.testing.assert_array_equal(cached["train_indices"], train_indices)
                np.testing.assert_array_equal(cached["test_indices"], test_indices)
                assert np.isfinite(cached["inner_probs"]).all() and np.isfinite(cached["test_probs"]).all()
                fold_outputs[name] = cached["test_probs"]
            cache_checks += 1
        for selection in [row for row in selections if row["outer_fold"] == fold]:
            probs = fold_outputs[selection["component"]]
            alpha = selection["dense_weight"]
            if alpha < 1:
                probs = alpha * probs + (1 - alpha) * fold_outputs["lemma_svm"]
            calibration = selection["calibration"]
            cutoffs = np.array([calibration["per_word"].get(word, calibration["global_threshold"])
                                for word in words[test_indices]])
            predicted = (probs >= cutoffs).astype(int)
            frame = frames[selection["system"]]
            np.testing.assert_array_equal(predicted, frame.prediction.to_numpy()[test_indices])
            np.testing.assert_allclose(probs, frame.probability.to_numpy()[test_indices], atol=1e-14, rtol=0)
            selected_predictions_replayed += 1

    pairs = [(r["system"], r["reference"], True) for r in recorded["summary"]
             if r.get("reference") and r["system"] not in ["legacy_context_control", "window_mean_control", "original_ensemble"]]
    pairs += [("target_token_pooling_only", "baseline_docs", False),
              ("combined_inner_selected", "target_token_pooling_only", False),
              ("combined_inner_selected", "offset_ensemble", False)]
    rng = np.random.default_rng(42)
    word_names = sorted(set(words))
    draws = rng.integers(0, len(word_names), size=(10000, len(word_names)))
    signs = np.array(list(itertools.product([-1, 1], repeat=len(word_names))))
    comparisons, by_word, by_fold = [], [], []
    for candidate, control, original_comparison in pairs:
        a, b = frames[candidate].prediction.to_numpy(), frames[control].prediction.to_numpy()
        score_a, per_a = official_f1(words, gold, a, per_word=True)
        score_b, per_b = official_f1(words, gold, b, per_word=True)
        differences = np.array([per_a[word] - per_b[word] for word in word_names])
        ci = np.quantile(differences[draws].mean(axis=1), [0.025, 0.975])
        exact_p = float(np.mean(np.abs((signs * differences).mean(axis=1)) >= abs(differences.mean()) - 1e-14))
        row = {"candidate": candidate, "control": control, "candidate_f1": score_a, "control_f1": score_b,
               "delta": score_a - score_b, "paired_word_ci95": ci.tolist(),
               "exact_word_signflip_p_two_sided": exact_p, "original_comparison": original_comparison,
               "words_improved": int((differences > 1e-12).sum()), "words_worsened": int((differences < -1e-12).sum()),
               "errors_corrected": int(((a == gold) & (b != gold)).sum()),
               "new_errors": int(((a != gold) & (b == gold)).sum())}
        for word in word_names:
            by_word.append({"candidate": candidate, "control": control, "word": word,
                            "control_f1": per_b[word], "candidate_f1": per_a[word], "delta": per_a[word]-per_b[word]})
        for fold in range(5):
            mask = folds == fold
            fold_a, fold_b = official_f1(words[mask], gold[mask], a[mask]), official_f1(words[mask], gold[mask], b[mask])
            by_fold.append({"candidate": candidate, "control": control, "fold": fold,
                            "control_f1": fold_b, "candidate_f1": fold_a, "delta": fold_a - fold_b})
        row["folds_improved"] = sum(r["delta"] > 0 for r in by_fold if r["candidate"] == candidate and r["control"] == control)
        comparisons.append(row)
    # A sensitivity check, not a claim of independent folds or untouched tests.
    family = sorted([r for r in comparisons if r["original_comparison"]], key=lambda r: r["exact_word_signflip_p_two_sided"])
    adjusted = 0.0
    for rank, row in enumerate(family):
        adjusted = max(adjusted, min(1.0, (len(family) - rank) * row["exact_word_signflip_p_two_sided"]))
        row["holm_adjusted_p_original_six_comparisons"] = adjusted

    raw = pd.read_json(ROOT / "data/raw/dev/SV/usages.jsonl", lines=True)
    lookup = {(str(r.word), str(r.sentence_id)): r._asdict() for r in raw.itertuples(index=False)}
    aligned = [lookup[(str(word), str(sid))] for word, sid in keys]
    identifiers = [str(row["sentence_id"]) for row in aligned]
    full_overlap = overlap_audit([row["text"] for row in aligned], folds, groups, identifiers)
    window_overlap = overlap_audit([build_usage_context(row) for row in aligned], folds, groups, identifiers)
    prefixes = defaultdict(list)
    for index, row in enumerate(aligned):
        prefixes[str(row["sentence_id"]).rsplit("_", 2)[0]].append(index)
    crossed_prefixes = {prefix: indices for prefix, indices in prefixes.items() if len({folds[i] for i in indices}) > 1}
    overlap_exclusions = sorted(set(full_overlap["affected_rows"]) | set(window_overlap["affected_rows"]))
    clean = np.ones(len(base), dtype=bool)
    clean[overlap_exclusions] = False
    subset_scores = {name: official_f1(words[clean], gold[clean], frame.prediction.to_numpy()[clean])
                     for name, frame in frames.items()} if clean.any() else {}
    report = {"scorer_checks": scorer_checks, "source_hashes_match": source_checks,
              "component_caches_checked": cache_checks, "inner_folds_checked": inner_folds_checked,
              "selected_test_prediction_sets_replayed": selected_predictions_replayed,
              "outer_group_intersections": 0, "inner_group_intersections": 0,
              "comparisons": comparisons, "full_text_exhaustive_overlap": full_overlap,
              "offset_window_exhaustive_overlap": window_overlap,
              "cross_fold_sentence_id_prefixes": crossed_prefixes,
              "prefix_caveat": "Identifier prefixes are candidate shared sentence identities, not verified article/document identifiers.",
              "excluded_overlap_rows": overlap_exclusions, "scores_excluding_overlap_rows": subset_scores,
              "statistics_caveat": "Fixed OOF predictions, ten reused known words, one outer split seed. Word bootstrap/sign flips do not capture retraining uncertainty, repeated development selection, or prove future-period/unseen-word generalization."}
    (output / "audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(comparisons).to_csv(output / "comparisons.csv", index=False)
    pd.DataFrame(by_word).to_csv(output / "per_word_differences.csv", index=False)
    pd.DataFrame(by_fold).to_csv(output / "per_fold_differences.csv", index=False)
    print(pd.DataFrame(comparisons)[["candidate", "control", "delta", "paired_word_ci95", "exact_word_signflip_p_two_sided", "folds_improved"]].to_string(index=False))
    print("Full-text cross-fold overlaps:", full_overlap["cross_outer_fold_pairs"])
    print("Window cross-fold overlaps:", window_overlap["cross_outer_fold_pairs"])
    print("Shared identifier prefixes across folds:", len(crossed_prefixes))
    print("Overlap-excluded subset scores:", json.dumps(subset_scores))


if __name__ == "__main__":
    main()
