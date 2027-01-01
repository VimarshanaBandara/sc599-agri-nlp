# Experiment 2 — Comparative Study of Lightweight Multilingual Models

**SC599 — Low-Resource NLU for Agricultural Advisory (Sinhala)**

## Summary

We fine-tuned three lightweight multilingual transformers on the Sinhala
agricultural query dataset (890 train / 169 val / 179 test, 7 intents) and
compared them against the TF-IDF + Logistic Regression baseline from
Experiment 1. All models used the same train/validation/test split, the same
selection metric (validation macro-F1), and early stopping on the best
validation checkpoint.

## Results (test set)

| Model | Tokenizer | Accuracy | Macro F1 | Size (MB) | Latency (ms) |
|---|---|---|---|---|---|
| TF-IDF + Logistic Regression (baseline) | char n-grams | 86.6% | 82.4 | 0.3 | 0.13 |
| **XLM-R (base)** | **SentencePiece** | **94.4%** | **92.4** | 1061 | ~0.8 |
| DistilBERT (multilingual) | WordPiece | 29.1% | 31.0 | 516 | ~0.5 |
| mBERT | WordPiece | 28.5% | 30.6 | 678 | ~0.7 |

**XLM-R is the best model**, outperforming the strong TF-IDF baseline by
**+7.8% accuracy** and **+10 macro-F1 points**. It resolved the intent
confusions the baseline struggled with (e.g. *fertilizer* vs *irrigation*).

## Key finding: tokenizer–language alignment is decisive

DistilBERT and mBERT scored only ~29% — the size of the largest test class —
because they predicted essentially one class for every input. Extensive
hyperparameter tuning (learning rate 2e-5→5e-5, 8–20 epochs, fp16 and fp32,
gradient clipping, warmup) did **not** change this. The cause is not training
configuration but **tokenization**:

```
Sample Sinhala query: මිරිස් වපුරන්න කලින් පස සූදානම් කරන්නේ කොහොමද
DistilBERT tokens:    ['[UNK]', '[UNK]', '[UNK]', '[UNK]', '[UNK]',
                       '[UNK]', '[UNK]', '[UNK]', '[UNK]']
UNK token count:      9   (every word is unknown)
```

The DistilBERT/mBERT **WordPiece** vocabulary does not cover the Sinhala script,
so every Sinhala word maps to the `[UNK]` (unknown) token. The model therefore
receives no usable signal from the input and cannot learn — no amount of
fine-tuning can recover information that the tokenizer has already discarded.

XLM-R uses a **SentencePiece** tokenizer trained on CommonCrawl across 100
languages, including Sinhala. It segments Sinhala text into meaningful subword
units (no `[UNK]` collapse), which is why it trains successfully and reaches
94.4%.

## Interpretation for the thesis

This is a **positive scientific result**, not a failure:

> For low-resource Sinhala NLU, subword tokenization coverage is a prerequisite
> for transfer learning. Multilingual models whose tokenizer vocabulary omits
> the Sinhala script (mBERT, DistilBERT — WordPiece, Wikipedia-scale) collapse
> to near chance regardless of training effort, because the input is reduced to
> unknown tokens. A model with Sinhala-aware SentencePiece tokenization (XLM-R)
> achieves 94.4% accuracy on the same data. **Tokenizer–language alignment, not
> model size, is the deciding factor.**

This directly answers the study's comparison question and motivates the choice
of XLM-R (or another SentencePiece-based multilingual model) for the final
offline mobile system.

## Deployment note (motivates Experiment 3)

XLM-R's accuracy is excellent but its size (~1 GB fp32) is too large to ship
inside a mobile APK as-is. Experiment 3 addresses this with INT8 quantization
and TFLite conversion to shrink the model (target ~150–270 MB) while retaining
most of the accuracy — the size-vs-accuracy trade-off at the heart of offline
deployment.

## Reproducibility

- Data, code and results: https://github.com/VimarshanaBandara/sc599-agri-nlp
- Fixed seed (42); same split across all models; metrics computed on the held-out test set only.
- DistilBERT finding reproduced across multiple independent runs with different hyperparameters.

> Note: all generated dataset answers remain to be verified against Sri Lanka
> Department of Agriculture sources and reviewed by a domain expert before any
> real deployment.
