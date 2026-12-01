# Demo: input → output for the final Subtask 2 model

**Model:** frozen XLM-R target-layer features + one polynomial SVM per word + calibrated per-word threshold (`Assignment_3/best_xlmr`).

## Three ways to show it

| Mode | What it uses | Command | Needs |
|---|---|---|---|
| **Live** | Live model: encoder + full-data checkpoint | `python -B ui/server.py --open-browser`, then **Subtask 2 Studio** → pick a preset → *Run Live XLM-R Classification* | Pinned env (`best_xlmr/requirements.txt`, incl. CPU PyTorch). `best_xlmr/artifacts/model.joblib` built by `run.py reproduce` (git-ignored; about 1.1 GB encoder download on first run). |
| **CLI** | Saved checkpoint | `python -B Assignment_3/scripts/infer.py --input Assignment_3/best_xlmr/demo_inputs.jsonl --output my_predictions.jsonl` | Same as live |
| **Fallback (always works)** | Scripted examples from saved out-of-fold predictions plus screenshots | Read this file and show `0X_*.png` | Nothing |

The live mode refuses words without a trained head. It does not invent predictions for unseen words. Predictions on usages that were in the training data are not scores; the reported F1 comes only from out-of-fold predictions.

## Workflow (what to say)

1. **Input:** a Swedish sentence, the character offsets of the target word, and the word, e.g. `fru`. The definition is shown for the human audience; the model itself does not read it.
2. **Encode:** a window of up to 160 characters on each side of the target goes through frozen XLM-R. We average the target's sub-word vectors in layers 9–12 and 5–8 → 1,536-dim, L2-normalised.
3. **Classify:** the word's own scaler + polynomial SVM give a score in (0, 1).
4. **Decide:** the score is compared with the word's calibrated threshold τ (fitted on training folds only). Score ≥ τ → "expresses the target sense".
5. **Evaluate:** the official scorer computes macro F1 over both classes per word and averages over words. Our score: 0.763 on the reference seed, 0.746 ± 0.015 over three seeds.

## Scripted walkthrough (saved out-of-fold predictions, reference seed)

Every row below was predicted by a model that never saw the row in training.

### Successes

| Word | Usage (period) | Target sense | Score / τ | Result |
|---|---|---|---|---|
| fru | *…bland annat var Jill Biden och Volodymyr Zelenskyjs **fru**, Olena Zelenska, på plats i kyrkan…* "Zelensky's wife Olena Zelenska" (2022) | wife (any class) | 0.872 / 0.469 | ✅ TP |
| fru | *Hilde Wangel är ett äppelkindat litet barn i **Frun** från havet…* "…in *The Lady from the Sea*" (2018) | wife | 0.285 / 0.509 | ✅ TN: a play title, not a wife |
| förort | *…i Jiading, en **förort** till Shanghai, där Volvo Kina har sitt huvudkontor.* "a suburb of Shanghai" (2010) | immigrant-dense suburb (million-programme connotation) | 0.161 / 0.474 | ✅ TN: neutral geographic sense |
| herre | ***Herrar** delegare uti …fartygs-Aktiebolaget Skandinavien behagade sammanträaa…* [OCR, sic] "Gentlemen shareholders…" (1880) | upper-class man of privilege | 0.528 / 0.404 | ✅ TP, on the hardest word (7% positive) |

### Failures (from the paper's "Representative errors" table)

| Word | Usage (period) | Score / τ | Error | Why |
|---|---|---|---|---|
| fru | *…medverkade **fru** Jakobson samt kandidat och fru Lindeberg…* "Mrs Jakobson took part" (1912) | 0.859 / 0.494 | FP | Title use, not "wife": the historical sense the task tracks |
| fröken | *…en nattlig visit i **fröken** Hilma Peterssons … handelsbutik och stal* "Miss Hilma Petersson's shop" (1912) | 0.256 / 0.417 | FN | She runs a shop (positive), but the surface pattern "fröken + name" is usually negative (94%) |
| kvinna | *Tre av fyra **kvinnor** som blivit intervjuade i en utredning…* (2022) | 0.185 / 0.439 | FN | Annotated with both individual and generic senses (mixed-sense positive) |
| motiv | *…en rikedom af orientaliska **motiv** i Bndapestarkitektnren…* (1896) | 0.799 / 0.412 | FP | Decorative motif vs. subject of artistic depiction: neighbouring senses |

Errors cluster near the threshold: 37% of usages within 0.05 of τ are wrong, against 3% of those more than 0.3 away.

## Screenshots (fallback)

| File | Shows |
|---|---|
| `01_overview.png` | Three-task results, 3-seed mean, fold table |
| `02_tasks.png` | Subtask 1a/1b sense clusters and temporal change |
| `03_ablations.png` | Ablations for all three tasks with CIs |
| `04_corpus.png` | Corpus explorer (timelines, concordances) |
| `05_retrieval.png` | Assignment 2 retrieval systems (BM25 / dense / RRF) |

Regenerate: start `python -B ui/server.py --port 8765 --quiet`, then run `python -B Assignment_3/demo/capture_screenshots.py`.

## Data and privacy

Only the official SemEval-2027 Swedish development data is used. No credentials, API keys or external services are needed after the one-time public encoder download. Personal names in examples come from historical and news text in the released dataset.
