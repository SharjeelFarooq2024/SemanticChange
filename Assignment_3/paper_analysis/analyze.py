"""Paper analysis for the final Assignment 3 model (frozen XLM-R + per-word polynomial SVM).

Everything here is computed from SAVED predictions plus cheap direct baselines that are
re-scored on exactly the same five grouped outer folds as the final model. No encoder runs.

Run from the repository root:
    python -B Assignment_3/paper_analysis/analyze.py

Outputs
    Assignment_3/paper_analysis/results/*.csv|json   numbers quoted in the paper
    report/assignment_3_paper/figures/*.pdf           paper figures
    report/assignment_3_paper/tables/*.tex            paper tables
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/raw/dev/SV"
FINAL = ROOT / "Assignment_3/best_xlmr"
OUT = Path(__file__).resolve().parent / "results"
PAPER = ROOT / "report/assignment_3_paper"
FIG, TAB = PAPER / "figures", PAPER / "tables"
for d in (OUT, FIG, TAB):
    d.mkdir(parents=True, exist_ok=True)

SEED = 42
N_BOOT = 2000
WINDOW = 160  # same context radius as the final model
HISTORICAL = {"1880-1883", "1888-1891", "1896-1899", "1904-1907", "1912-1915"}

# Reference palette (dataviz skill, light mode).
BLUE, ORANGE, AQUA, YELLOW, GREY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#f2a600", "#9c9c9c", "#191919", "#666666"


# ----------------------------------------------------------------------------- metric
def official_f1(df: pd.DataFrame, pred: str = "prediction") -> float:
    """Exactly the vendored official scorer: two-class macro F1 per word, mean over words."""
    return float(np.mean([f1_score(g["label"], g[pred], average="macro") for _, g in df.groupby("word")]))


def per_word_f1(df: pd.DataFrame, pred: str) -> pd.Series:
    return df.groupby("word").apply(lambda g: f1_score(g["label"], g[pred], average="macro"), include_groups=False)


def boot_indices(df: pd.DataFrame, rng: np.random.Generator):
    """Stratified usage bootstrap: resample rows within each word, so every word stays present."""
    groups = [np.flatnonzero(df["word"].values == w) for w in sorted(df["word"].unique())]
    for _ in range(N_BOOT):
        yield np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in groups])


def fast_official(word_codes, y, p, n_words):
    """Vectorised official F1 for bootstrap replicates (macro over {0,1}, mean over words)."""
    scores = []
    for w in range(n_words):
        m = word_codes == w
        yy, pp = y[m], p[m]
        f = []
        for c in (0, 1):
            tp = np.sum((yy == c) & (pp == c))
            fp = np.sum((yy != c) & (pp == c))
            fn = np.sum((yy == c) & (pp != c))
            f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
        scores.append(np.mean(f))
    return float(np.mean(scores))


# ----------------------------------------------------------------------------- data
def load() -> pd.DataFrame:
    usages = pd.read_json(DATA / "usages.jsonl", lines=True)
    s1 = pd.read_json(DATA / "subtask1.jsonl", lines=True).rename(columns={"label": "senses"})
    pred = pd.read_csv(FINAL / "results/predictions.csv")
    df = pred.merge(usages[["word", "sentence_id", "text", "start", "end", "year"]], on=["word", "sentence_id"], validate="1:1")
    df = df.merge(s1[["word", "sentence_id", "senses"]], on=["word", "sentence_id"], how="left", validate="1:1")
    assert len(df) == 1983, len(df)
    gold = pd.read_json(DATA / "subtask2.jsonl", lines=True)
    chk = df.merge(gold, on=["word", "sentence_id"], suffixes=("", "_gold"))
    assert (chk["label"] == chk["label_gold"]).all(), "saved labels differ from gold"
    df["context"] = [t[max(0, s - WINDOW): e + WINDOW] for t, s, e in zip(df.text, df.start, df.end)]
    return df.sort_values(["word", "sentence_id"]).reset_index(drop=True)


def target_sense(df: pd.DataFrame) -> dict:
    """Recover the Subtask 1 sense id that the Subtask 2 definition corresponds to, per word."""
    out = {}
    for w, g in df.groupby("word"):
        cands = sorted({s for ss in g.senses for s in ss})
        best = max(cands, key=lambda s: np.mean([(s in ss) == bool(y) for ss, y in zip(g.senses, g.label)]))
        out[w] = (int(best), float(np.mean([(best in ss) == bool(y) for ss, y in zip(g.senses, g.label)])))
    return out


# ----------------------------------------------------------------------------- direct baselines
def run_baselines(df: pd.DataFrame) -> pd.DataFrame:
    """Score baselines on the final model's exact outer folds (direct comparison)."""
    rng = np.random.default_rng(SEED)
    df["all_positive"] = 1
    df["all_negative"] = 0
    df["word_majority"] = 0
    df["word_prior_random"] = 0
    df["tfidf_lr_word"] = 0
    df["tfidf_lr_shared"] = 0
    for k in sorted(df.outer_fold.unique()):
        tr, te = df.outer_fold != k, df.outer_fold == k
        prior = df[tr].groupby("word")["label"].mean()
        df.loc[te, "word_majority"] = (df.loc[te, "word"].map(prior) >= 0.5).astype(int)
        df.loc[te, "word_prior_random"] = (rng.random(te.sum()) < df.loc[te, "word"].map(prior).values).astype(int)

        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)
        Xtr = vec.fit_transform(df.loc[tr, "context"])
        Xte = vec.transform(df.loc[te, "context"])
        # Shared classifier: one LR over all words, with the word identity as extra one-hot features.
        from scipy.sparse import hstack, csr_matrix
        words = sorted(df.word.unique())
        def onehot(s):
            m = np.zeros((len(s), len(words)))
            m[np.arange(len(s)), [words.index(w) for w in s]] = 1
            return csr_matrix(m)
        clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000)
        clf.fit(hstack([Xtr, onehot(df.loc[tr, "word"])]), df.loc[tr, "label"])
        df.loc[te, "tfidf_lr_shared"] = clf.predict(hstack([Xte, onehot(df.loc[te, "word"])]))
        # Per-word classifiers: same structural choice as the final model, classical features.
        tr_idx, te_idx = np.flatnonzero(tr), np.flatnonzero(te)
        for w in words:
            a = tr_idx[df.word.values[tr_idx] == w]
            b = te_idx[df.word.values[te_idx] == w]
            ya = df.label.values[a]
            if len(np.unique(ya)) < 2:
                df.loc[b, "tfidf_lr_word"] = int(ya[0])
                continue
            m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000)
            m.fit(Xtr[np.searchsorted(tr_idx, a)], ya)
            df.loc[b, "tfidf_lr_word"] = m.predict(Xte[np.searchsorted(te_idx, b)])
    return df


SYSTEMS = [  # (column, label, family)
    ("all_negative", "All negative", "trivial"),
    ("all_positive", "All positive", "trivial"),
    ("word_majority", "Per-word majority", "trivial"),
    ("word_prior_random", "Per-word prior (random)", "trivial"),
    ("tfidf_lr_shared", "TF-IDF + LR (shared)", "classical"),
    ("tfidf_lr_word", "TF-IDF + LR (per word)", "classical"),
    ("prediction", "XLM-R + poly SVM (ours)", "proposed"),
]


def compare(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(SEED)
    codes = pd.Categorical(df.word).codes
    n_words = codes.max() + 1
    y = df.label.values
    boots = list(boot_indices(df, rng))
    rows, pw = [], {}
    final_rep = np.array([fast_official(codes[i], y[i], df["prediction"].values[i], n_words) for i in boots])
    for col, name, fam in SYSTEMS:
        p = df[col].values
        rep = final_rep if col == "prediction" else np.array([fast_official(codes[i], y[i], p[i], n_words) for i in boots])
        fold = [official_f1(df[df.outer_fold == k], col) for k in range(5)]
        diff = final_rep - rep
        pwf = per_word_f1(df, col)
        pw[name] = pwf
        wins = (pw.get("XLM-R + poly SVM (ours)", None))
        rows.append(dict(
            system=name, family=fam, official_f1=official_f1(df, col),
            ci_lo=np.percentile(rep, 2.5), ci_hi=np.percentile(rep, 97.5),
            fold_mean=np.mean(fold), fold_sd=np.std(fold, ddof=1),
            pooled_macro_f1=f1_score(y, p, average="macro"), accuracy=float(np.mean(y == p)),
            positive_f1=f1_score(y, p, pos_label=1, zero_division=0),
            delta_ci_lo=np.percentile(diff, 2.5) if col != "prediction" else np.nan,
            delta_ci_hi=np.percentile(diff, 97.5) if col != "prediction" else np.nan,
        ))
    res = pd.DataFrame(rows)
    pwdf = pd.DataFrame(pw)
    ours = pwdf["XLM-R + poly SVM (ours)"]
    for i, r in res.iterrows():
        if r.family == "proposed":
            continue
        d = ours - pwdf[r.system]
        res.loc[i, "words_won"] = int((d > 0).sum())
        # Exact two-sided sign-flip (permutation) test over the 10 words.
        obs = abs(d.mean())
        flips = np.array([[1 if (m >> j) & 1 else -1 for j in range(len(d))] for m in range(2 ** len(d))])
        res.loc[i, "word_signflip_p"] = float(np.mean(np.abs((flips * d.values).mean(1)) >= obs - 1e-12))
    # Holm correction across the six comparisons.
    m = res.word_signflip_p.notna()
    p = res.loc[m, "word_signflip_p"].values
    order = np.argsort(p)
    holm = np.empty_like(p)
    running = 0
    for rank, j in enumerate(order):
        running = max(running, min(1, (len(p) - rank) * p[j]))
        holm[j] = running
    res.loc[m, "holm_p"] = holm
    return res, pwdf


# ----------------------------------------------------------------------------- error analysis
# OCR noise proxy: tokens that mix letters with digits or stray symbols (e.g. "folkhög:ko", "vilkl<ld").
# Pure numbers and dates ("1994-1998") are NOT noise.
NOISE_TOKEN = re.compile(r"^(?=.*[A-Za-zÅÄÖåäö])(?=.*[0-9<>|\\/{}\[\]@#$%^*_=+~:])\S+$")


def noise_rate(text: str) -> float:
    toks = [t.strip(".,;!?()\"'„“”»«") for t in text.split()]
    toks = [t for t in toks if t]
    return sum(bool(NOISE_TOKEN.match(t)) for t in toks) / max(1, len(toks))
OLD_SPELL = re.compile(r"\b(?:hv|qv)|fv\b|öfver|\b\w+dt\b", re.I)


def error_analysis(df: pd.DataFrame, tsense: dict) -> dict:
    """Error categories are defined from metadata BEFORE looking at any example."""
    cal = json.load(open(FINAL / "results/metrics.json", encoding="utf8"))["folds"]
    thr = {}
    for f in cal:
        c = f["calibration"]
        for w, t in c["per_word"].items():
            thr[(f["fold"], w)] = t  # stored value is already the final shrunk cutoff (pipeline.fit_calibration)
    df["threshold"] = [thr[(k, w)] for k, w in zip(df.outer_fold, df.word)]
    assert ((df.score >= df.threshold).astype(int) == df.prediction).all(), "thresholds do not reproduce predictions"
    df["margin"] = df.score - df.threshold
    df["error"] = (df.prediction != df.label).astype(int)
    df["outcome"] = np.select([(df.label == 1) & (df.prediction == 1), (df.label == 0) & (df.prediction == 0),
                               (df.label == 0) & (df.prediction == 1)], ["TP", "TN", "FP"], "FN")
    prior = df.groupby("word").label.transform("mean")
    tok = df.text.str.split()  # whole annotated sentence, not the clipped window
    ts = df.word.map(lambda w: tsense[w][0])

    # Pre-registered attributes (non-exclusive). Hypothesis noted beside each.
    df["a_multi_sense"] = df.senses.apply(lambda s: isinstance(s, list) and len(s) > 1)          # annotation ambiguity
    df["a_mixed_target"] = [isinstance(s, list) and len(s) > 1 and t in s for s, t in zip(df.senses, ts)]  # target + other sense
    df["a_minority_label"] = np.where(prior >= 0.5, df.label == 0, df.label == 1)                # class imbalance within word
    df["a_historical"] = df.period_label.isin(HISTORICAL)                                         # pre-1916 language/OCR
    df["a_noisy_text"] = df.context.apply(noise_rate) >= 0.03                                      # OCR noise
    df["a_old_spelling"] = df.context.str.contains(OLD_SPELL)                                     # pre-reform orthography
    df["a_short_context"] = tok.str.len() < 12                                                    # little evidence
    df["a_near_duplicate"] = df.groupby("near_dup").word.transform("size") > 1                    # repeated contexts
    df["a_inflected"] = df.apply(lambda r: r.text[r.start:r.end].lower() != r.word, axis=1)       # surface form ≠ lemma

    attrs = {
        "a_multi_sense": "Several gold senses",
        "a_mixed_target": "Target sense + another sense",
        "a_minority_label": "Minority label for its word",
        "a_historical": "Historical period (1880-1915)",
        "a_noisy_text": "OCR-noisy text (>=3% garbled tokens)",
        "a_old_spelling": "Pre-1906 spelling cues",
        "a_short_context": "Short sentence (<12 tokens)",
        "a_inflected": "Inflected target form",
        "a_near_duplicate": "Has a near-duplicate context",
    }
    rows = []
    for a, lab in attrs.items():
        g1, g0 = df[df[a]], df[~df[a]]
        if len(g1) == 0:
            continue
        table = [[g1.error.sum(), len(g1) - g1.error.sum()], [g0.error.sum(), len(g0) - g0.error.sum()]]
        _, p = stats.fisher_exact(table)
        # Within-word comparison (Mantel-Haenszel style): mean per-word difference in error rate.
        dw = []
        for w, g in df.groupby("word"):
            if g[a].sum() >= 5 and (~g[a]).sum() >= 5:
                dw.append(g[g[a]].error.mean() - g[~g[a]].error.mean())
        rows.append(dict(attribute=lab, n=len(g1), share=len(g1) / len(df), err_rate=g1.error.mean(),
                         err_rate_rest=g0.error.mean(), risk_ratio=g1.error.mean() / max(1e-9, g0.error.mean()),
                         fisher_p=p, words_compared=len(dw), within_word_diff=np.mean(dw) if dw else np.nan,
                         n_errors=int(g1.error.sum()), share_of_errors=g1.error.sum() / df.error.sum()))
    attr_tab = pd.DataFrame(rows)

    # Error type breakdown per word.
    by_word = df.groupby("word").agg(n=("label", "size"), pos_rate=("label", "mean"), errors=("error", "sum"),
                                     FP=("outcome", lambda s: (s == "FP").sum()), FN=("outcome", lambda s: (s == "FN").sum()))
    by_word["err_rate"] = by_word.errors / by_word.n
    by_word = by_word.join(per_word_f1(df, "prediction").rename("official_f1"))

    # Which non-target senses do false positives come from? (sense confusion)
    conf = []
    for w, g in df[df.outcome == "FP"].groupby("word"):
        ts = tsense[w][0]
        for ss in g.senses:
            other = [s for s in ss if s != ts] if isinstance(ss, list) else []
            conf.append(dict(word=w, contains_target=isinstance(ss, list) and ts in ss, other=tuple(other)))
    conf = pd.DataFrame(conf)
    # For FPs: share whose gold sense set is a single neighbouring sense
    fp_sense = conf.groupby("word").other.agg(lambda s: pd.Series(s).value_counts().iloc[0] / len(s)).rename("top_sense_share_of_fp")

    # Confidence of errors
    conf_bins = pd.cut(df.margin.abs(), [0, .05, .1, .2, .3, 1.0], include_lowest=True)
    conf_tab = df.groupby(conf_bins, observed=True).agg(n=("error", "size"), err_rate=("error", "mean")).reset_index()
    conf_tab["margin_bin"] = conf_tab.margin.astype(str)

    # Mutually exclusive primary category for each error, assigned by a fixed priority order.
    order = [("a_mixed_target", "Mixed-sense usage (annotation ambiguity)"), ("a_noisy_text", "Noisy/OCR text"),
             ("a_short_context", "Short sentence"), ("a_minority_label", "Minority-label miss"),
             (None, "Neighbouring-sense confusion / other")]
    def primary(r):
        for a, lab in order:
            if a is None or r[a]:
                return lab
        return "Neighbouring-sense confusion / other"
    err = df[df.error == 1].copy()
    err["primary_category"] = err.apply(primary, axis=1)
    prim = (err.groupby(["primary_category", "outcome"]).size().unstack(fill_value=0)
            .reindex([lab for _, lab in order]).fillna(0).astype(int))
    prim["total"] = prim.sum(1)
    prim["share"] = prim.total / prim.total.sum()

    # Representative examples: per category, the most confident FP and FN (deterministic).
    ex = []
    for _, lab in order:
        for oc in ("FP", "FN"):
            g = err[(err.primary_category == lab) & (err.outcome == oc)]
            if len(g):
                r = g.loc[g.margin.abs().idxmax()]
                ex.append(dict(category=lab, outcome=oc, word=r.word, period=r.period_label, sentence_id=r.sentence_id,
                               target=r.text[r.start:r.end], gold=int(r.label), pred=int(r.prediction),
                               score=round(r.score, 3), threshold=round(r.threshold, 3), senses=r.senses,
                               target_sense=tsense[r.word][0],
                               context=r.text[max(0, r.start - 90): r.end + 90]))
    examples = pd.DataFrame(ex)

    # Seed stability of errors: which usages are wrong under all three seeds?
    seeds = {s: pd.read_csv(FINAL / f"ablations/predictions/seed_{s}_full.csv") for s in (42, 100, 2026)}
    merged = df[["word", "sentence_id", "label"]].copy()
    for s, p in seeds.items():
        merged = merged.merge(p[["word", "sentence_id", "prediction"]].rename(columns={"prediction": f"p{s}"}), on=["word", "sentence_id"])
    wrong = sum((merged[f"p{s}"] != merged.label).astype(int) for s in seeds)
    stability = {"always_wrong": int((wrong == 3).sum()), "sometimes_wrong": int(((wrong > 0) & (wrong < 3)).sum()),
                 "never_wrong": int((wrong == 0).sum()),
                 "seed42_matches_reference": bool((merged.p42 == df.prediction).all())}

    return dict(df=df, attr=attr_tab, by_word=by_word, fp_sense=fp_sense, conf=conf_tab, primary=prim,
                examples=examples, stability=stability)


# ----------------------------------------------------------------------------- seeds/measures
def robustness() -> pd.DataFrame:
    sm = pd.read_csv(FINAL / "ablations/seed_metrics.csv")
    out = sm.groupby("variant").agg(official_mean=("official_f1", "mean"), official_sd=("official_f1", "std"),
                                    pooled_mean=("pooled_macro_f1", "mean"), acc_mean=("accuracy", "mean")).reset_index()
    for col in ("official_mean", "pooled_mean", "acc_mean"):
        out[col.replace("_mean", "_rank")] = out[col].rank(ascending=False).astype(int)
    full = sm[sm.variant == "full"].set_index("seed").official_f1
    out["beats_full_on_seeds"] = out.variant.map(lambda v: int((sm[sm.variant == v].set_index("seed").official_f1 > full).sum()))
    return out.sort_values("official_mean", ascending=False)


# ----------------------------------------------------------------------------- figures
def figures(res, pwdf, ea, abl):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": GREY, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})

    # Fig 1: official F1 with 95% bootstrap CI, all direct systems.
    r = res.sort_values("official_f1")
    fig, ax = plt.subplots(figsize=(5.2, 2.8))
    colors = [BLUE if f == "proposed" else (ORANGE if f == "classical" else GREY) for f in r.family]
    y = np.arange(len(r))
    ax.hlines(y, r.ci_lo, r.ci_hi, color=colors, lw=2)
    ax.scatter(r.official_f1, y, color=colors, s=36, zorder=3, edgecolor="white", linewidth=1.5)
    for yy, v in zip(y, r.official_f1):
        ax.text(v, yy + 0.28, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, color=INK)
    ax.set_yticks(y, r.system)
    ax.set_xlabel("Official F1 (per-word macro F1, mean over words)")
    ax.set_xlim(0.18, 0.85)
    ax.grid(axis="x", color="#e5e5e5", lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(FIG / "fig_direct_comparison.pdf")
    plt.close(fig)

    # Fig 2: per-word F1, ours vs best classical vs majority (dot plot).
    order = pwdf["XLM-R + poly SVM (ours)"].sort_values().index
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    y = np.arange(len(order))
    series = [("Per-word majority", GREY, "s"), ("TF-IDF + LR (per word)", ORANGE, "D"), ("XLM-R + poly SVM (ours)", BLUE, "o")]
    lo = pwdf.loc[order, [s for s, _, _ in series]].min(1)
    hi = pwdf.loc[order, [s for s, _, _ in series]].max(1)
    ax.hlines(y, lo, hi, color="#e0e0e0", lw=1.5, zorder=1)
    for s, c, m in series:
        ax.scatter(pwdf.loc[order, s], y, color=c, marker=m, s=34, label=s.replace("XLM-R + poly SVM (ours)", "Ours"),
                   zorder=3, edgecolor="white", linewidth=1.2)
    pos = ea["by_word"].loc[order, "pos_rate"]
    ax.set_yticks(y, [f"{w}  ({p:.0%} pos.)" for w, p in zip(order, pos)])
    ax.set_xlabel("Official F1 for the word")
    ax.set_xlim(0.38, 1.0)
    ax.legend(frameon=True, framealpha=1, edgecolor="white", fontsize=7.5, loc="lower right", ncol=1)
    ax.grid(axis="x", color="#e5e5e5", lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(FIG / "fig_per_word.pdf")
    plt.close(fig)

    # Fig 3: ablation deltas (three-seed mean) with per-seed points.
    sm = pd.read_csv(FINAL / "ablations/seed_metrics.csv")
    full = sm[sm.variant == "full"].set_index("seed").official_f1
    sm["delta"] = sm.apply(lambda r: (r.official_f1 - full[r.seed]) * 100, axis=1)
    v = sm[sm.variant != "full"].groupby("variant").delta.mean().sort_values()
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    y = np.arange(len(v))
    ax.barh(y, v.values, color=[BLUE if x < 0 else ORANGE for x in v.values], height=0.55)
    for i, name in enumerate(v.index):
        pts = sm[sm.variant == name].delta
        ax.scatter(pts, [i] * len(pts), color=INK, s=9, zorder=3)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(y, [n.replace("_", " ") for n in v.index])
    ax.set_xlabel("Δ official F1 vs. full model (points)\nbar = 3-seed mean, dots = individual seeds")
    ax.grid(axis="x", color="#e5e5e5", lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(FIG / "fig_ablations.pdf")
    plt.close(fig)

    # Fig 4: error rate vs. confidence margin.
    c = ea["conf"]
    fig, ax = plt.subplots(figsize=(4.2, 2.4))
    x = np.arange(len(c))
    ax.bar(x, c.err_rate * 100, color=BLUE, width=0.6)
    for xx, (e, n) in enumerate(zip(c.err_rate, c.n)):
        ax.text(xx, e * 100 + 0.8, f"{e:.0%}\n(n={n})", ha="center", va="bottom", fontsize=7, color=INK)
    ax.set_xticks(x, ["0-.05", ".05-.10", ".10-.20", ".20-.30", ">.30"])
    ax.set_xlabel("|score − threshold|")
    ax.set_ylabel("Error rate (%)")
    ax.set_ylim(0, max(c.err_rate * 100) * 1.35)
    fig.tight_layout()
    fig.savefig(FIG / "fig_confidence.pdf")
    plt.close(fig)


# ----------------------------------------------------------------------------- LaTeX tables
def tex_escape(s: str) -> str:
    return str(s).replace("&", r"\&").replace("%", r"\%").replace("_", r"\_").replace("#", r"\#")


def tables(res, ea, abl_summary):
    lines = [r"\begin{tabular}{@{}llccccc@{}}", r"\toprule",
             r"System & Family & Official F1 [95\% CI] & Fold SD & Pooled F1 & Acc. & $\Delta$ vs.\ ours [95\% CI] \\", r"\midrule"]
    for _, r in res.sort_values("official_f1").iterrows():
        delta = "--" if r.family == "proposed" else f"{(r.official_f1 - res.loc[res.family=='proposed','official_f1'].item())*100:+.1f} [{-r.delta_ci_hi*100:+.1f}, {-r.delta_ci_lo*100:+.1f}]"
        name = r"\textbf{" + r.system + "}" if r.family == "proposed" else r.system
        lines.append(f"{tex_escape(name)} & {r.family} & {r.official_f1:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}] & {r.fold_sd:.3f} & "
                     f"{r.pooled_macro_f1:.3f} & {r.accuracy:.3f} & {delta} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "direct_comparison.tex").write_text("\n".join(lines), encoding="utf8")

    a = ea["attr"].sort_values("risk_ratio", ascending=False)
    lines = [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
             r"Attribute (defined a priori) & $n$ & Err.\ rate & Rest & RR & Fisher $p$ & Within-word $\Delta$ \\", r"\midrule"]
    for _, r in a.iterrows():
        ww = "--" if np.isnan(r.within_word_diff) else f"{r.within_word_diff*100:+.1f} ({int(r.words_compared)})"
        p = "$<$0.001" if r.fisher_p < 0.001 else f"{r.fisher_p:.3f}"
        name = tex_escape(r.attribute).replace(">=", r"$\geq$")
        lines.append(f"{name} & {r.n} & {r.err_rate*100:.1f}\\% & {r.err_rate_rest*100:.1f}\\% & {r.risk_ratio:.2f} & "
                     f"{p} & {ww} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "error_attributes.tex").write_text("\n".join(lines), encoding="utf8")

    p = ea["primary"]
    lines = [r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule", r"Primary category & FP & FN & Total & Share \\", r"\midrule"]
    for cat, r in p.iterrows():
        lines.append(f"{cat} & {int(r.get('FP', 0))} & {int(r.get('FN', 0))} & {int(r.total)} & {r.share:.1%} \\\\".replace("%", r"\%"))
    lines += [r"\midrule", f"All errors & {p.get('FP', pd.Series([0])).sum()} & {p.get('FN', pd.Series([0])).sum()} & {p.total.sum()} & 100\\% \\\\",
              r"\bottomrule", r"\end{tabular}"]
    (TAB / "error_primary.tex").write_text("\n".join(lines), encoding="utf8")

    bw = ea["by_word"].sort_values("official_f1")
    lines = [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule", r"Word & $n$ & Pos.\ rate & F1 & Errors & FP & FN \\", r"\midrule"]
    for w, r in bw.iterrows():
        lines.append(f"\\word{{{w}}} & {int(r.n)} & {r.pos_rate:.1%} & {r.official_f1:.3f} & {int(r.errors)} & {int(r.FP)} & {int(r.FN)} \\\\".replace("%", r"\%"))
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "per_word_errors.tex").write_text("\n".join(lines), encoding="utf8")

    s = abl_summary
    lines = [r"\begin{tabular}{@{}p{2.5cm}p{6.2cm}rrrr@{}}", r"\toprule",
             r"Variant & Hypothesis (pre-declared) & Mean F1 & SD & $\Delta$ & Holm $p$ \\", r"\midrule"]
    for _, r in s.iterrows():
        hp = "--" if pd.isna(r.holm_p) else f"{r.holm_p:.2f}"
        lines.append(f"{tex_escape(r.variant)} & {tex_escape(r.hypothesis)} & {r.mean_official_f1*100:.2f} & "
                     f"{r.std_over_split_seeds*100:.2f} & {r.delta_vs_full*100:+.2f} & {hp} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "ablations.tex").write_text("\n".join(lines), encoding="utf8")


# ----------------------------------------------------------------------------- all three split seeds
def seed_comparison(base: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Re-score every direct baseline on the outer folds of each split seed used for the full model."""
    rows, folds = [], []
    for s in (42, 100, 2026):
        p = pd.read_csv(FINAL / f"ablations/predictions/seed_{s}_full.csv")[["word", "sentence_id", "outer_fold", "prediction"]]
        d = base.drop(columns=["outer_fold", "prediction"]).merge(p, on=["word", "sentence_id"], validate="1:1")
        d = run_baselines(d)
        for col, name, fam in SYSTEMS:
            rows.append(dict(seed=s, system=name, family=fam, official_f1=official_f1(d, col)))
            for k in range(5):
                folds.append(dict(seed=s, fold=k, system=name, official_f1=official_f1(d[d.outer_fold == k], col)))
    rows, folds = pd.DataFrame(rows), pd.DataFrame(folds)
    summ = rows.groupby(["system", "family"]).official_f1.agg(["mean", "std"]).reset_index().sort_values("mean")
    f = folds.pivot_table(index=["seed", "fold"], columns="system", values="official_f1")
    ours = f["XLM-R + poly SVM (ours)"]
    summ["folds_won_by_ours"] = summ.system.map(lambda n: int((ours > f[n]).sum()) if n in f and n != ours.name else np.nan)
    return summ, rows


# ----------------------------------------------------------------------------- main
def main():
    df = load()
    tsense = target_sense(df)
    df = run_baselines(df)
    res, pwdf = compare(df)
    ea = error_analysis(df, tsense)
    rob = robustness()
    abl = pd.read_csv(FINAL / "ablations/summary.csv")

    assert abs(res.loc[res.family == "proposed", "official_f1"].item() - 0.7632764947919356) < 1e-12, "official F1 mismatch"

    res.to_csv(OUT / "direct_comparison.csv", index=False)
    pwdf.to_csv(OUT / "per_word_f1_direct.csv")
    ea["attr"].to_csv(OUT / "error_attributes.csv", index=False)
    ea["by_word"].to_csv(OUT / "per_word_errors.csv")
    ea["primary"].to_csv(OUT / "error_primary_categories.csv")
    ea["examples"].to_csv(OUT / "error_examples.csv", index=False)
    ea["conf"].drop(columns=["margin"]).to_csv(OUT / "error_by_confidence.csv", index=False)
    ea["fp_sense"].to_csv(OUT / "fp_sense_concentration.csv")
    rob.to_csv(OUT / "robustness_seeds_measures.csv", index=False)
    seed_summ, seed_rows = seed_comparison(load())
    seed_summ.to_csv(OUT / "direct_comparison_three_seeds.csv", index=False)
    seed_rows.to_csv(OUT / "direct_comparison_by_seed.csv", index=False)
    piv = seed_rows.pivot(index="system", columns="seed", values="official_f1")
    lines = [r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
             r"System & Seed 42 & Seed 100 & Seed 2026 & Mean $\pm$ SD & Folds won by ours \\", r"\midrule"]
    for _, r in seed_summ.iterrows():
        won = "--" if pd.isna(r.folds_won_by_ours) else f"{int(r.folds_won_by_ours)}/15"
        name = r"\textbf{" + r.system + "}" if r.family == "proposed" else r.system
        lines.append(f"{tex_escape(name)} & " + " & ".join(f"{piv.loc[r.system, s]:.3f}" for s in (42, 100, 2026))
                     + f" & {r['mean']:.3f} $\\pm$ {r['std']:.3f} & {won} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "direct_three_seeds.tex").write_text("\n".join(lines), encoding="utf8")
    print(seed_summ.round(4).to_string(index=False))
    ea["df"][["word", "sentence_id", "period_label", "outer_fold", "label", "prediction", "score", "threshold", "margin",
              "outcome"] + [c for c in ea["df"].columns if c.startswith("a_")]].to_csv(OUT / "annotated_predictions.csv", index=False)
    summary = dict(
        target_sense={w: {"sense": s, "agreement": a} for w, (s, a) in tsense.items()},
        n_errors=int(ea["df"].error.sum()), n_fp=int((ea["df"].outcome == "FP").sum()), n_fn=int((ea["df"].outcome == "FN").sum()),
        seed_stability=ea["stability"], n_boot=N_BOOT, seed=SEED,
        note="Direct baselines use the final model's exact five outer folds (splits.csv); thresholds 0.5, no tuning.",
    )
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf8")
    figures(res, pwdf, ea, abl)
    tables(res, ea, abl)

    pd.set_option("display.width", 200, "display.max_columns", 30)
    print(res.round(4).to_string(index=False))
    print(ea["attr"].round(3).to_string(index=False))
    print(ea["primary"])
    print(ea["by_word"].round(3))
    print(ea["fp_sense"].round(2))
    print(ea["conf"])
    print(rob.round(4).to_string(index=False))
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
