# Low-Resource NLU for Agricultural Advisory (Sinhala)

Comparative study of lightweight multilingual models for **offline mobile intent
classification** of Sinhala agricultural queries.

> **SC599 Independent Study** — M.Sc. Computer Science, PGIS, University of Peradeniya.

## Problem

Farmers ask agricultural questions in Sinhala (a low-resource language). This
project builds and evaluates intent-classification models small enough to run
**offline, on-device** in a Flutter mobile app — comparing a classical baseline
against lightweight multilingual transformers on accuracy, F1, latency, and size.

## Dataset

A hand-built Sinhala agricultural query dataset, paraphrase-expanded and split
with **no cluster leakage** (queries sharing an answer stay within one split).

| | Count |
|---|---|
| Intents | 7 (`crop_disease`, `fertilizer`, `pest_control`, `irrigation`, `planting_time`, `harvesting`, `general_other`) |
| Crops covered | 6 (paddy, tea, coconut, tomato, chili, vegetables) |
| Base queries (hand-written) | 263 |
| After paraphrase expansion | 1,238 |
| Train / Val / Test | 890 / 169 / 179 (≈70/15/15) |

Data files are in [`data/`](data/). Columns: `query, intent, crop, answer_id, answer`.
The `answer` column doubles as a retrieval knowledge base (88 unique answers).

> ⚠️ **Note:** answers are a starting knowledge base and must be verified against
> official sources (Sri Lanka Dept. of Agriculture, Govi Mithuru) and reviewed by
> a domain expert before any real deployment.

## Experiments

| # | Model | Script | Status |
|---|---|---|---|
| 1 | TF-IDF + Logistic Regression (**baseline**) | [`src/baseline_tfidf.py`](src/baseline_tfidf.py) | ✅ |
| 2 | MiniLM / DistilBERT (fine-tuned) | *coming* | ⏳ |
| 3 | XLM-R (fine-tuned) | *coming* | ⏳ |
| 4 | Quantization (INT8) + TFLite size/latency | *coming* | ⏳ |

## Results — Experiment 1 (Baseline)

| Metric | Value |
|---|---|
| Accuracy | 86.6% |
| Precision (macro) | 0.88 |
| Recall (macro) | 0.84 |
| F1 (macro) | 0.82 |
| Inference latency | ~0.06 ms/query |
| Model size | 0.32 MB |

Figures: [`results/baseline_confusion.png`](results/), [`results/baseline_f1.png`](results/).

The baseline confuses semantically similar intents (e.g. *fertilizer* vs
*irrigation*), which motivates evaluating context-aware transformer models.

## Reproduce

```bash
pip install -r requirements.txt
python src/baseline_tfidf.py
```

All experiments use a fixed seed (`random_state=42`) for reproducibility.

## Repository layout

```
data/        datasets (full, train, val, test, per-intent)
src/         experiment scripts
results/     metrics and figures
```

## License

Academic use — SC599 coursework.
