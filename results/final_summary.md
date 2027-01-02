# SC599 — Final Results Summary

**Low-Resource NLU for Agricultural Advisory (Sinhala)** — all experiments.

Same dataset and split throughout: 890 train / 169 val / 179 test, 7 intents,
seed 42, best-validation-F1 checkpoint.

## Full model comparison

| # | Model | Tokenizer | Accuracy | Macro F1 | Size (MB) | Latency (ms) |
|---|---|---|---|---|---|---|
| 1 | TF-IDF + Logistic Regression (baseline) | char n-gram | 86.6% | 82.4 | 0.3 | 0.1 |
| 2 | **XLM-R** (fp32) | SentencePiece | **94.4%** | **92.4** | 1061 | 104 |
| 2 | DistilBERT | WordPiece | 29.1% | 31.0 | 516 | — |
| 2 | mBERT | WordPiece | 28.5% | 30.6 | 678 | — |
| 2 | MuRIL | WordPiece | 33.5% | 32.2 | 950 | — |
| 3 | XLM-R (INT8) | SentencePiece | 82.7% | 81.6 | 816 | 41 |
| 4 | **MiniLM** (fp32) | SentencePiece | 91.6% | 90.2 | 449 | 38 |
| 4 | **MiniLM (INT8)** ⭐ | SentencePiece | **91.6%** | **90.2** | **388** | **25** |

## Two key findings

**1. Tokenizer–language alignment is decisive.**
The three WordPiece models (DistilBERT, mBERT, MuRIL) all collapsed to ~29–33%
because their vocabulary does not cover the Sinhala script — every Sinhala word
became `[UNK]` (9/9 tokens unknown). The SentencePiece models (XLM-R, MiniLM)
segment Sinhala correctly (0 UNK) and train successfully. This matches prior work
from the University of Moratuwa (Dhananjaya et al., 2022).

**2. MiniLM is the deployment sweet spot.**
XLM-R has the highest accuracy (94.4%) but is ~1 GB — and INT8 quantization only
shrank it to 816 MB while *dropping* accuracy to 82.7% (its large embedding layer
is not quantized by dynamic quantization). MiniLM, distilled from XLM-R and
sharing its SentencePiece vocabulary, reaches **91.6%** — within ~2 points of
XLM-R — at **388 MB (INT8) and 25 ms/query**: 2.7× smaller and 4× faster, with
**no accuracy loss from quantization**.

## Recommendation for the offline mobile system

- **Accuracy ceiling:** XLM-R (94.4%) — the best achievable on this data.
- **Deployable model:** **MiniLM INT8** (91.6%, 388 MB, 25 ms) — the best
  accuracy-per-MB, suitable for an offline Flutter app.

Estimated APK with MiniLM INT8 ≈ 473 MB (model + PyTorch Mobile runtime + app).
Further reduction (ONNX Runtime Mobile, pruning, knowledge distillation) is
future work toward a smaller APK.

## Answer to the research question

> *Can a lightweight multilingual model run offline on a mobile device for Sinhala
> agricultural intent classification?*

**Yes.** A SentencePiece-based model is required (WordPiece fails on Sinhala).
MiniLM gives 91.6% accuracy in a 388 MB quantized model running in 25 ms/query —
a practical offline configuration — while XLM-R sets the 94.4% accuracy ceiling.

## Reproducibility
- All code, data, notebooks and results: https://github.com/VimarshanaBandara/sc599-agri-nlp
- Fixed seed, identical split across every model.

> Generated answers in the dataset still require verification against Sri Lanka
> Department of Agriculture sources and native-speaker review before deployment.
