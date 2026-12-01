"""Recompute every number and figure used in the Assignment 1 report.

Reads only the raw Swedish dev data and the saved baseline predictions /
cluster assignments; it never retrains a model and never writes to data/raw.

Outputs
  results/report_analysis.json          all numbers quoted in the report
  report/assignment_1/figures/*.pdf     figures used in the report
  outputs/eda/eda_report.pdf            the single EDA PDF required by the brief

Run:  python -m src.report_analysis
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from scipy.spatial.distance import jensenshannon
from scipy.stats import spearmanr
from sklearn.metrics import f1_score, normalized_mutual_info_score

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/dev/SV"
OUT_BASE = ROOT / "outputs/baselines"
FIG_DIR = ROOT / "report/assignment_1/figures"
EDA_PDF = ROOT / "outputs/eda/eda_report.pdf"
RESULTS = ROOT / "results/report_analysis.json"
SEED = 42

PERIODS = ["1880-1883", "1888-1891", "1896-1899", "1904-1907", "1912-1915",
           "2006-2007", "2010-2011", "2014-2015", "2018-2019", "2022-2023"]
HISTORICAL = PERIODS[:5]

# Light-mode palette (validated reference instance of the dataviz skill).
BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#b5b3ad"
INK, INK2 = "#0b0b0b", "#52514e"
SERIES = [BLUE, ORANGE, AQUA]

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 12, "axes.labelsize": 10,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": "#e4e3df",
    "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "figure.dpi": 150,
})


# ---------------------------------------------------------------- data

def read_jsonl(path: Path) -> pd.DataFrame:
    return pd.read_json(path, lines=True, dtype={"year": str})


def load() -> pd.DataFrame:
    usages = read_jsonl(RAW / "usages.jsonl")
    s1 = read_jsonl(RAW / "subtask1.jsonl").rename(columns={"label": "senses"})
    s2 = read_jsonl(RAW / "subtask2.jsonl").rename(columns={"label": "target_sense"})
    df = usages.merge(s1[["sentence_id", "word", "senses"]], on=["sentence_id", "word"], how="left")
    df = df.merge(s2[["sentence_id", "word", "target_sense"]], on=["sentence_id", "word"], how="left")
    df["senses"] = df["senses"].apply(lambda xs: [str(x) for x in xs])
    df["era"] = np.where(df["period_label"].isin(HISTORICAL), "1880-1915", "2006-2023")
    df["tokens"] = df["text"].str.split()
    df["n_tokens"] = df["tokens"].str.len()
    df["n_chars"] = df["text"].str.len()
    df["surface"] = df.apply(lambda r: r["text"][int(r["start"]):int(r["end"])], axis=1)
    df["rel_position"] = df["start"] / df["n_chars"].clip(lower=1)
    return df


# Pre-1906 Swedish orthography markers (hv-, -fv-, -dt, qv-, 'af'), e.g. hvad, öfver, godt, qvinna.
OLD_SPELLING = re.compile(r"^(hv\w+|\w*fv\w*|\w+dt|qv\w+|af)$")
# OCR-noise proxy: a token mixing letters and digits, or containing stray symbols.
OCR_NOISE = re.compile(r"([a-zåäö]\d|\d[a-zåäö]|[<>|^~»«■])")


def orthography_and_noise(df: pd.DataFrame) -> pd.DataFrame:
    lower = df["tokens"].apply(lambda ts: [t.lower() for t in ts])
    df["old_spelling_tokens"] = lower.apply(lambda ts: sum(bool(OLD_SPELLING.match(t)) for t in ts))
    df["has_old_spelling"] = df["old_spelling_tokens"] > 0
    df["ocr_noise_tokens"] = lower.apply(lambda ts: sum(bool(OCR_NOISE.search(t)) for t in ts))
    df["has_ocr_noise"] = df["ocr_noise_tokens"] > 0
    return df


# ---------------------------------------------------------------- metrics

def extended_bcubed(gold: list[set], pred: list[set]) -> tuple[float, float, float]:
    """Extended BCubed precision/recall/F1 for overlapping clusterings (Amigó et al., 2009).

    gold[i] and pred[i] are the sets of gold senses and predicted clusters of item i.
    """
    n = len(gold)
    precisions, recalls = [], []
    for i in range(n):
        p_vals, r_vals = [], []
        for j in range(n):
            shared_c = len(pred[i] & pred[j])
            shared_l = len(gold[i] & gold[j])
            if shared_c:
                p_vals.append(min(shared_c, shared_l) / shared_c)
            if shared_l:
                r_vals.append(min(shared_c, shared_l) / shared_l)
        precisions.append(np.mean(p_vals))
        recalls.append(np.mean(r_vals))
    p, r = float(np.mean(precisions)), float(np.mean(recalls))
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def _self_test_bcubed() -> None:
    gold = [{"a"}, {"a"}, {"b"}, {"b", "c"}]
    assert np.isclose(extended_bcubed(gold, gold)[2], 1.0)
    p, r, _ = extended_bcubed([{"a"}, {"a"}, {"b"}], [{0}, {1}, {2}])
    assert np.isclose(p, 1.0) and r < 1.0


def sense_distribution(senses_lists: list[list[str]], inventory: list[str]) -> np.ndarray:
    """Relative sense frequencies; a usage with k senses contributes 1/k to each."""
    counts = dict.fromkeys(inventory, 0.0)
    for senses in senses_lists:
        for s in senses:
            counts[s] += 1.0 / len(senses)
    vec = np.array([counts[s] for s in inventory])
    return vec / vec.sum()


def change_score(df_word: pd.DataFrame, column: str) -> float:
    """Mean JSD (base 2) between sense distributions of consecutive attested periods."""
    inventory = sorted({s for xs in df_word[column] for s in xs})
    attested = [p for p in PERIODS if (df_word["period_label"] == p).any()]
    dists = [sense_distribution(df_word.loc[df_word["period_label"] == p, column].tolist(), inventory)
             for p in attested]
    return float(np.mean([jensenshannon(a, b, base=2) ** 2 for a, b in zip(dists, dists[1:])]))


# ---------------------------------------------------------------- analyses

def dataset_section(df: pd.DataFrame) -> dict:
    s1_counts = df.groupby("word").agg(
        usages=("sentence_id", "size"),
        periods_attested=("period_label", "nunique"),
        gold_senses=("senses", lambda s: len({x for xs in s for x in xs})),
        multi_sense_usages=("senses", lambda s: int((s.str.len() > 1).sum())),
        label1_rate=("target_sense", "mean"),
    )
    entropy = {}
    for word, g in df.groupby("word"):
        inv = sorted({s for xs in g["senses"] for s in xs})
        dist = sense_distribution(g["senses"].tolist(), inv)
        entropy[word] = float(-(dist[dist > 0] * np.log2(dist[dist > 0])).sum())
        s1_counts.loc[word, "dominant_sense_share"] = float(dist.max())
    s1_counts["sense_entropy_bits"] = pd.Series(entropy)

    # Which gold sense does the Subtask-2 definition correspond to?
    mapping = {}
    for word, g in df.groupby("word"):
        pos = g[g["target_sense"] == 1]["senses"].explode().value_counts()
        neg = g[g["target_sense"] == 0]["senses"].explode().value_counts()
        top = pos.index[0] if len(pos) else None
        mapping[word] = {
            "target_sense_id": top,
            "share_of_label1_with_that_sense": float(g[g["target_sense"] == 1]["senses"].apply(lambda xs: top in xs).mean()) if top else None,
            "share_of_label0_with_that_sense": float(g[g["target_sense"] == 0]["senses"].apply(lambda xs: top in xs).mean()) if top else None,
        }

    length = df.groupby("era")["n_tokens"].describe()[["mean", "50%", "min", "max"]]
    surface_exact = (df["surface"].str.lower() == df["word"].str.lower())
    # How the baselines locate the target: first case-insensitive string match of the lemma.
    found_at = df.apply(lambda r: r["text"].lower().find(r["word"].lower()), axis=1)
    return {
        "n_usages": int(len(df)), "n_words": int(df["word"].nunique()),
        "n_periods": int(df["period_label"].nunique()),
        "year_min": int(df["year"].astype(int).min()), "year_max": int(df["year"].astype(int).max()),
        "label_counts": {str(k): int(v) for k, v in df["target_sense"].value_counts().items()},
        "label1_rate": float(df["target_sense"].mean()),
        "multi_sense_usages": int((df["senses"].str.len() > 1).sum()),
        "multi_sense_rate": float((df["senses"].str.len() > 1).mean()),
        "max_senses_on_one_usage": int(df["senses"].str.len().max()),
        "pos_counts": df["pos"].value_counts().to_dict(),
        "duplicate_sentence_ids": int(df["sentence_id"].duplicated().sum()),
        "duplicate_texts": int(df.duplicated(["word", "text"]).sum()),
        "empty_texts": int((df["text"].str.strip() == "").sum()),
        "very_short_usages_lt10_tokens": int((df["n_tokens"] < 10).sum()),
        "very_long_usages_gt80_tokens": int((df["n_tokens"] > 80).sum()),
        "tokens_overall": df["n_tokens"].describe()[["mean", "50%", "min", "max"]].to_dict(),
        "tokens_by_era": length.to_dict(orient="index"),
        "usages_by_era": df["era"].value_counts().to_dict(),
        "target_surface_equals_lemma_rate": float(surface_exact.mean()),
        "lemma_string_not_found_rate": float((found_at < 0).mean()),
        "lemma_string_found_at_wrong_offset_rate": float(((found_at >= 0) & (found_at != df["start"])).mean()),
        "lemma_string_not_found_rate_per_word": (found_at < 0).groupby(df["word"]).mean().round(4).to_dict(),
        "per_word": s1_counts.round(4).to_dict(orient="index"),
        "per_word_era_label1_rate": df.pivot_table(index="word", columns="era", values="target_sense", aggfunc="mean").round(4).to_dict(orient="index"),
        "subtask2_sense_mapping": mapping,
        "old_spelling_usage_rate_by_era": df.groupby("era")["has_old_spelling"].mean().round(4).to_dict(),
        "ocr_noise_usage_rate_by_era": df.groupby("era")["has_ocr_noise"].mean().round(4).to_dict(),
        "rel_position_by_label": df.groupby("target_sense")["rel_position"].median().round(4).to_dict(),
    }


def subtask1_section(df: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    systems = {
        "classical_tfidf_kmeans_k3": pd.read_csv(OUT_BASE / "classical/subtask1_cluster_assignments.csv", usecols=["word", "sentence_id", "cluster"]),
        "frozen_xlmr_kmeans_k3": pd.read_csv(OUT_BASE / "pretrained/subtask1_cluster_assignments.csv", usecols=["word", "sentence_id", "cluster"]),
    }
    rows = []
    for word, g in df.groupby("word"):
        gold = [set(xs) for xs in g["senses"]]
        baselines = {
            "all_in_one_cluster": [{0}] * len(g),
            "one_cluster_per_usage": [{i} for i in range(len(g))],
        }
        for name, assign in systems.items():
            m = g[["sentence_id"]].merge(assign[assign["word"] == word], on="sentence_id", how="left")
            assert m["cluster"].notna().all(), f"missing clusters for {word} in {name}"
            baselines[name] = [{int(c)} for c in m["cluster"]]
        for name, pred in baselines.items():
            p, r, f = extended_bcubed(gold, pred)
            rows.append({"word": word, "system": name, "precision": p, "recall": r, "f1": f})
    table = pd.DataFrame(rows)
    macro = table.groupby("system")[["precision", "recall", "f1"]].mean()

    # Subtask 1b (exploratory): gold vs predicted change scores and Spearman rho.
    change = {"gold": {w: change_score(g, "senses") for w, g in df.groupby("word")}}
    for name, assign in systems.items():
        merged = df.merge(assign, on=["word", "sentence_id"])
        merged["cluster_list"] = merged["cluster"].apply(lambda c: [str(int(c))])
        change[name] = {w: change_score(g, "cluster_list") for w, g in merged.groupby("word")}
    words = sorted(change["gold"])
    spearman = {}
    for name in systems:
        rho, pval = spearmanr([change["gold"][w] for w in words], [change[name][w] for w in words])
        spearman[name] = {"rho": float(rho), "p_value": float(pval)}

    # Do clusters follow era (a confound) more than sense? Words attested in both eras only;
    # usages with one gold sense only, so NMI is well defined.
    era_vs_sense = {}
    for name, assign in systems.items():
        merged = df.merge(assign, on=["word", "sentence_id"])
        for word, g in merged.groupby("word"):
            if g["era"].nunique() < 2:
                continue
            single = g[g["senses"].str.len() == 1]
            era_vs_sense.setdefault(word, {})[name] = {
                "nmi_cluster_era": float(normalized_mutual_info_score(single["era"], single["cluster"])),
                "nmi_cluster_sense": float(normalized_mutual_info_score(single["senses"].str[0], single["cluster"])),
                "nmi_sense_era": float(normalized_mutual_info_score(single["senses"].str[0], single["era"])),
            }

    return {
        "per_word": table.round(4).to_dict(orient="records"),
        "macro_avg": macro.round(4).to_dict(orient="index"),
        "cluster_era_vs_sense_nmi": era_vs_sense,
        "subtask1b_change_scores": {k: {w: round(v, 4) for w, v in d.items()} for k, d in change.items()},
        "subtask1b_spearman": spearman,
    }, table


def per_word_f1(frame: pd.DataFrame) -> dict:
    return {w: f1_score(g["label_value"], g["prediction"], zero_division=0) for w, g in frame.groupby("word")}


def _f1(tp, fp, fn):
    denom = 2 * tp + fp + fn
    return np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)


def _bootstrap(g: pd.DataFrame, boot_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised bootstrap of avg-per-word F1 and pooled macro-F1 (same resamples for every model)."""
    y, p = g["label_value"].to_numpy(), g["prediction"].to_numpy()
    word_codes, _ = pd.factorize(g["word"])
    ys, ps, ws = y[boot_idx], p[boot_idx], word_codes[boot_idx]
    per_word = []
    for w in range(word_codes.max() + 1):
        m = ws == w
        tp = ((ys == 1) & (ps == 1) & m).sum(1)
        fp = ((ys == 0) & (ps == 1) & m).sum(1)
        fn = ((ys == 1) & (ps == 0) & m).sum(1)
        per_word.append(_f1(tp, fp, fn))
    tp1 = ((ys == 1) & (ps == 1)).sum(1); fp1 = ((ys == 0) & (ps == 1)).sum(1); fn1 = ((ys == 1) & (ps == 0)).sum(1)
    tp0 = ((ys == 0) & (ps == 0)).sum(1)
    macro = (_f1(tp1, fp1, fn1) + _f1(tp0, fn1, fp1)) / 2
    return np.mean(per_word, axis=0), macro


def subtask2_section() -> tuple[dict, pd.DataFrame]:
    preds = pd.concat([
        pd.read_csv(OUT_BASE / "classical/subtask2_predictions.csv"),
        pd.read_csv(OUT_BASE / "pretrained/subtask2_predictions.csv"),
    ])
    rng = np.random.default_rng(SEED)
    first = preds[preds["model"] == preds["model"].iloc[0]].reset_index(drop=True)
    boot_idx = rng.integers(0, len(first), (1000, len(first)))

    out, per_word_rows = {}, []
    for model, g in preds.groupby("model"):
        g = g.set_index("sentence_id").loc[first["sentence_id"]].reset_index()
        pw = per_word_f1(g)
        for w, v in pw.items():
            per_word_rows.append({"model": model, "word": w, "f1": v})
        boot_word, boot_macro = _bootstrap(g, boot_idx)
        by_era = {}
        for era, periods in {"1880-1915": HISTORICAL, "2006-2023": PERIODS[5:]}.items():
            e = g[g["period_label"].isin(periods)]
            by_era[era] = float(np.mean(list(per_word_f1(e).values())))
        out[model] = {
            "official_avg_per_word_f1": float(np.mean(list(pw.values()))),
            "official_ci95": [float(np.percentile(boot_word, 2.5)), float(np.percentile(boot_word, 97.5))],
            "pooled_macro_f1": float(f1_score(g["label_value"], g["prediction"], average="macro", zero_division=0)),
            "pooled_macro_f1_ci95": [float(np.percentile(boot_macro, 2.5)), float(np.percentile(boot_macro, 97.5))],
            "pooled_positive_f1": float(f1_score(g["label_value"], g["prediction"], zero_division=0)),
            "avg_per_word_f1_by_era": by_era,
        }
    test = first.groupby("word")["label_value"].agg(["size", "sum"]).rename(columns={"size": "n_test", "sum": "n_pos"})
    return {"models": out, "test_composition": test.astype(int).to_dict(orient="index")}, pd.DataFrame(per_word_rows)


# ---------------------------------------------------------------- figures

def _save(fig, name: str, pdf: PdfPages | None = None) -> None:
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight")
    if pdf is not None:
        pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def heatmap(ax, matrix: pd.DataFrame, cbar_label: str, fmt: str, vmax=None):
    data = matrix.values.astype(float)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blue", ["#f4f8fd", BLUE, "#0d3466"])
    cmap.set_bad("#ffffff")
    im = ax.imshow(np.ma.masked_invalid(data), cmap=cmap, aspect="auto", vmin=0, vmax=vmax)
    ax.set_xticks(range(matrix.shape[1]), matrix.columns, rotation=45, ha="right")
    ax.set_yticks(range(matrix.shape[0]), matrix.index)
    ax.grid(False)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data[i, j]
            label = "–" if np.isnan(v) else format(v, fmt)
            dark = not np.isnan(v) and v > 0.55 * (vmax or np.nanmax(data))
            ax.text(j, i, label, ha="center", va="center", fontsize=8, color="white" if dark else INK)
    cb = plt.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label(cbar_label)


def eda_figures(df: pd.DataFrame, pdf: PdfPages) -> None:
    # 1. Coverage: which words exist in which periods?
    counts = df.pivot_table(index="word", columns="period_label", values="sentence_id", aggfunc="size").reindex(columns=PERIODS)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    heatmap(ax, counts, "Usages (count)", ".0f", vmax=30)
    ax.set(title="Usages per Target Word and Period (– = word not sampled)", xlabel="Period", ylabel="Target word")
    _save(fig, "eda_coverage_heatmap", pdf)

    # 2. Gold sense distribution over time (top-3 senses per word + Other).
    words = sorted(df["word"].unique())
    fig, axes = plt.subplots(2, 5, figsize=(14, 6), sharey=True)
    for ax, word in zip(axes.flat, words):
        g = df[df["word"] == word]
        inv = sorted({s for xs in g["senses"] for s in xs})
        overall = pd.Series(sense_distribution(g["senses"].tolist(), inv), index=inv).sort_values(ascending=False)
        top = list(overall.index[:3])
        attested = [p for p in PERIODS if (g["period_label"] == p).any()]
        bottom = np.zeros(len(attested))
        shares = {}
        for p in attested:
            d = pd.Series(sense_distribution(g.loc[g["period_label"] == p, "senses"].tolist(), inv), index=inv)
            shares[p] = [d.get(s, 0.0) for s in top] + [1 - sum(d.get(s, 0.0) for s in top)]
        x = np.arange(len(attested))
        rank_labels = ["most frequent sense", "2nd most frequent", "3rd most frequent", "all other senses"]
        for k, (label, colour) in enumerate(zip(rank_labels[:len(top)] + rank_labels[-1:], SERIES[:len(top)] + [GREY])):
            vals = np.array([shares[p][k] for p in attested])
            ax.bar(x, vals, bottom=bottom, color=colour, width=0.85, edgecolor="white", linewidth=1, label=label)
            bottom += vals
        ax.set_title(f"{word}  (senses {', '.join(top)})", fontsize=10)
        ax.set_xticks(x, [p[:4] for p in attested], rotation=90, fontsize=7)
        ax.grid(axis="x", visible=False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Share of usages (0–1)")
    for ax in axes[1, :]:
        ax.set_xlabel("Period start year")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Gold Sense Distribution per Period (Subtask 1 labels; sense IDs in panel titles, by frequency rank)", fontsize=12)
    _save(fig, "eda_sense_distribution", pdf)

    # 3. Subtask-2 positive rate by word and period: shortcut + genuine change.
    rate = df.pivot_table(index="word", columns="period_label", values="target_sense", aggfunc="mean").reindex(columns=PERIODS)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    heatmap(ax, rate, "Share of usages with label 1 (0–1)", ".2f", vmax=1.0)
    ax.set(title="Subtask 2: Share of Usages Expressing the Given Definition, per Word and Period", xlabel="Period", ylabel="Target word")
    _save(fig, "eda_label_rate_heatmap", pdf)

    # 4. Sense inventory size and multi-sense annotation per word.
    per_word = df.groupby("word").agg(
        senses=("senses", lambda s: len({x for xs in s for x in xs})),
        multi=("senses", lambda s: (s.str.len() > 1).mean() * 100),
    )
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
    a1.barh(per_word.index, per_word["senses"], color=BLUE, height=0.6)
    a1.set(title="Distinct Gold Senses per Target Word", xlabel="Number of distinct sense IDs", ylabel="Target word")
    a1.invert_yaxis()
    a2.barh(per_word.index, per_word["multi"], color=ORANGE, height=0.6)
    a2.set(title="Usages Annotated with More than One Sense", xlabel="Share of the word's usages (%)")
    a2.invert_yaxis()
    for a, col, fmt in [(a1, "senses", "{:.0f}"), (a2, "multi", "{:.1f}%")]:
        for i, v in enumerate(per_word[col]):
            a.text(v, i, " " + fmt.format(v), va="center", fontsize=8, color=INK2)
    _save(fig, "eda_sense_inventory", pdf)

    # 5. Sentence length by era.
    fig, ax = plt.subplots(figsize=(8, 4))
    bins = np.arange(0, 105, 4)
    for era, colour in [("1880-1915", BLUE), ("2006-2023", ORANGE)]:
        ax.hist(df.loc[df["era"] == era, "n_tokens"].clip(upper=100), bins=bins, alpha=0.55, color=colour,
                label=f"{era} (n={int((df['era'] == era).sum())})", density=True)
    ax.set(title="Usage Length Distribution by Era", xlabel="Usage length (whitespace tokens; >100 clipped)", ylabel="Density (share per token)")
    ax.legend(title="Era")
    _save(fig, "eda_length_by_era", pdf)

    # 6. Historical orthography and OCR noise per period.
    fig, ax = plt.subplots(figsize=(9, 4))
    old = df.groupby("period_label")["has_old_spelling"].mean().reindex(PERIODS) * 100
    noise = df.groupby("period_label")["has_ocr_noise"].mean().reindex(PERIODS) * 100
    x = np.arange(len(PERIODS))
    ax.plot(x, old.values, color=BLUE, marker="o", linewidth=2, markersize=6, label="pre-1906 spelling (hv-, -fv-, -dt, qv-, 'af')")
    ax.plot(x, noise.values, color=ORANGE, marker="s", linewidth=2, markersize=6, label="OCR-noise token (letter+digit mix, stray symbols)")
    ax.axvline(4.5, color=INK2, linestyle=":", linewidth=1)
    ax.text(4.55, ax.get_ylim()[1] * 0.92, "90-year gap", fontsize=8, color=INK2)
    ax.set_xticks(x, PERIODS, rotation=45, ha="right")
    ax.set(title="Spelling and Digitisation Artefacts per Period", xlabel="Period", ylabel="Usages containing marker (%)")
    ax.legend(loc="center right")
    _save(fig, "eda_orthography_noise", pdf)

    # 7. Target position in sentence by Subtask-2 label.
    fig, ax = plt.subplots(figsize=(8, 4))
    bins = np.linspace(0, 1, 21)
    for lab, colour, name in [(0, BLUE, "label 0 (other sense)"), (1, ORANGE, "label 1 (given definition)")]:
        ax.hist(df.loc[df["target_sense"] == lab, "rel_position"], bins=bins, alpha=0.55, color=colour, density=True, label=name)
    ax.set(title="Relative Position of the Target Word in the Usage, by Subtask 2 Label",
           xlabel="Target start offset / usage length (0 = start, 1 = end)", ylabel="Density")
    ax.legend()
    _save(fig, "eda_target_position", pdf)


def result_figures(s1_table: pd.DataFrame, s2_words: pd.DataFrame) -> None:
    names = {"all_in_one_cluster": "All-in-one (trivial)", "one_cluster_per_usage": "One-per-usage (trivial)",
             "classical_tfidf_kmeans_k3": "TF-IDF k-means (A)", "frozen_xlmr_kmeans_k3": "Frozen XLM-R k-means (B)"}
    colours = {"all_in_one_cluster": GREY, "one_cluster_per_usage": INK2,
               "classical_tfidf_kmeans_k3": BLUE, "frozen_xlmr_kmeans_k3": ORANGE}
    markers = {"all_in_one_cluster": "o", "one_cluster_per_usage": "x",
               "classical_tfidf_kmeans_k3": "s", "frozen_xlmr_kmeans_k3": "D"}
    words = sorted(s1_table["word"].unique())
    fig, ax = plt.subplots(figsize=(9, 4))
    for sys_name in names:
        t = s1_table[s1_table["system"] == sys_name].set_index("word").reindex(words)
        ax.plot(words, t["f1"], linestyle="none", marker=markers[sys_name], markersize=8, color=colours[sys_name], label=names[sys_name])
    ax.set(title="Subtask 1a: Extended BCubed F1 per Target Word", xlabel="Target word", ylabel="BCubed F1 (0–1)", ylim=(0, 1))
    ax.legend(loc="upper center", fontsize=8, ncol=4, bbox_to_anchor=(0.5, -0.18))
    _save(fig, "res_bcubed_per_word")

    show = {"eda_features_logistic_regression": ("TF-IDF+EDA LR (A)", BLUE, "s"),
            "ablated_no_word_id_logistic_regression": ("Ablated LR, no word ID (A)", AQUA, "^"),
            "frozen_xlmr_logistic_regression": ("Frozen XLM-R LR (B)", ORANGE, "D")}
    fig, ax = plt.subplots(figsize=(9, 4))
    for model, (label, colour, marker) in show.items():
        t = s2_words[s2_words["model"] == model].set_index("word").reindex(words)
        ax.plot(words, t["f1"], linestyle="none", marker=marker, markersize=8, color=colour, label=label)
    ax.set(title="Subtask 2: Positive-Class F1 per Target Word (held-out 20%)", xlabel="Target word", ylabel="F1 (0–1)", ylim=(-0.03, 1.03))
    ax.legend(loc="upper center", fontsize=8, ncol=3, bbox_to_anchor=(0.5, -0.18))
    _save(fig, "res_subtask2_per_word")


# ---------------------------------------------------------------- main

def main() -> None:
    _self_test_bcubed()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    df = orthography_and_noise(load())

    results = {"config": {"seed": SEED, "bootstrap_resamples": 1000, "data": str(RAW.relative_to(ROOT)),
                          "bcubed": "extended BCubed (Amigo et al. 2009), per word, macro-averaged",
                          "subtask2_official": "positive-class F1 per word, averaged over words",
                          "subtask1b": "mean squared JSD (base 2) between consecutive attested periods; exploratory"}}
    results["dataset"] = dataset_section(df)
    results["subtask1"], s1_table = subtask1_section(df)
    results["subtask2"], s2_words = subtask2_section()
    results["subtask2"]["per_word_f1"] = s2_words.round(4).to_dict(orient="records")

    with PdfPages(EDA_PDF) as pdf:
        eda_figures(df, pdf)
    result_figures(s1_table, s2_words)

    RESULTS.write_text(json.dumps(results, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    print(f"wrote {RESULTS.relative_to(ROOT)}, {EDA_PDF.relative_to(ROOT)}, figures in {FIG_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
