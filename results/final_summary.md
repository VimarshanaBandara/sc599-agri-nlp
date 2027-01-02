# SC599 — Final Results Summary

**Low-Resource NLU for Agricultural Advisory (Sinhala)** — all experiments.

Same dataset and split throughout: 890 train / 169 val / 179 test, 7 intents,
seed 42, best-validation-F1 checkpoint.

## Full model comparison

Accuracy is fp32; for the mobile models the INT8 (quantized) size is also shown.

| # | Model | Tokenizer | Accuracy | Macro F1 | Size fp32 | Size INT8 | Acc INT8 |
|---|---|---|---|---|---|---|---|
| 1 | TF-IDF + Logistic Regression (baseline) | char n-gram | 86.6% | 82.4 | 0.3 MB | — | — |
| 2 | **XLM-R** | SentencePiece | **94.4%** | **92.4** | 1061 MB | 816 MB | 82.7% |
| 2 | DistilBERT | WordPiece | 29.1% | 31.0 | 516 MB | — | — |
| 2 | mBERT | WordPiece | 28.5% | 30.6 | 678 MB | — | — |
| 2 | MuRIL | WordPiece | 33.5% | 32.2 | 950 MB | — | — |
| 4 | MiniLM | SentencePiece | 91.6% | 90.2 | 449 MB | 388 MB | 91.6% |
| 5 | **SinBERT-large** ⭐ | BPE (Sinhala) | 90.5% | 87.0 | 481 MB | **236 MB** | **91.1%** |
| 5 | SinBERT-small | BPE (Sinhala) | 86.6% | 83.7 | 254 MB | **131 MB** | 82.7% |

SinBERT (NLPC-UOM, University of Moratuwa; Dhananjaya et al., 2022) is a
Sinhala-specific RoBERTa model — fine-tuned here, not built by us.

## Three key findings

**1. Tokenizer–language alignment is decisive.**
The three WordPiece models (DistilBERT, mBERT, MuRIL) all collapsed to ~29–33%
because their vocabulary does not cover the Sinhala script — every Sinhala word
became `[UNK]` (9/9 tokens unknown). The SentencePiece/BPE models (XLM-R, MiniLM,
SinBERT) segment Sinhala correctly (0 UNK) and train successfully. This matches
prior work from the University of Moratuwa (Dhananjaya et al., 2022).

**2. Multilingual vs Sinhala-specific.**
XLM-R (multilingual, trained on far more data) holds the accuracy ceiling at
94.4%. The Sinhala-specific SinBERT-large reaches 90.5% fp32 — slightly lower —
but, crucially, **quantizes far more efficiently**: at INT8 it is 91.1% accuracy
in only 236 MB, vs XLM-R's 816 MB at 82.7%. For on-device use, the Sinhala model
wins the accuracy-per-MB race.

**3. SinBERT-large is the best deployable model.**
XLM-R has the highest accuracy (94.4%) but is ~1 GB — and INT8 quantization only
shrank it to 816 MB while *dropping* accuracy to 82.7% (its large embedding layer
is not quantized by dynamic quantization). MiniLM, distilled from XLM-R and
sharing its SentencePiece vocabulary, reaches **91.6%** — within ~2 points of
XLM-R — at **388 MB (INT8) and 25 ms/query**: 2.7× smaller and 4× faster, with
**no accuracy loss from quantization**.

## Recommendation for the offline mobile system

- **Accuracy ceiling:** XLM-R (94.4%) — the best achievable on this data.
- **Best deployable model:** **SinBERT-large INT8** (91.1%, **236 MB**) — the
  best accuracy-per-MB; within ~3 points of XLM-R at a quarter of its size.
- **Smallest model:** SinBERT-small INT8 (82.7%, 131 MB) — when size matters most.

| Model (INT8) | Accuracy | Model size | Est. APK* |
|---|---|---|---|
| XLM-R | 82.7% | 816 MB | ~900 MB ❌ |
| MiniLM | 91.6% | 388 MB | ~470 MB |
| **SinBERT-large** ⭐ | 91.1% | 236 MB | ~320 MB ✅ |
| SinBERT-small | 82.7% | 131 MB | ~215 MB ✅ |

*APK ≈ model + PyTorch Mobile runtime (~55 MB) + app (~30 MB). Further reduction
(vocabulary pruning, ONNX Runtime Mobile) is future work toward a ~150 MB APK.

## Answer to the research question

> *Can a lightweight model run offline on a mobile device for Sinhala
> agricultural intent classification?*

**Yes.** A SentencePiece/BPE model is required (WordPiece fails on Sinhala).
SinBERT-large gives 91.1% in a 236 MB quantized model — a practical offline
configuration (~320 MB APK) — while XLM-R sets the 94.4% accuracy ceiling. A
Sinhala-specific model delivered the best accuracy-per-MB for on-device use.

## Reproducibility
- All code, data, notebooks and results: https://github.com/VimarshanaBandara/sc599-agri-nlp
- Fixed seed, identical split across every model.

> Generated answers in the dataset still require verification against Sri Lanka
> Department of Agriculture sources and native-speaker review before deployment.
