# Experiment 2 — Raw Results

Test-set results (same 890/169/179 split, seed 42, best val-F1 checkpoint).

| Model | Tokenizer | Accuracy | Macro F1 | Size (MB) | Sinhala UNK |
|---|---|---|---|---|---|
| TF-IDF + LogReg (baseline) | char n-gram | 86.6% | 82.4 | 0.3 | — |
| XLM-R base | SentencePiece | **94.4%** | **92.4** | 1061 | none |
| DistilBERT multilingual | WordPiece | 29.1% | 31.0 | 516 | 9/9 |
| mBERT | WordPiece | 28.5% | 30.6 | 678 | 9/9 |
| MuRIL | WordPiece | 33.5% | 32.2 | 950 | 9/9 |

## Tokenizer evidence

For the sample query `මිරිස් වපුරන්න කලින් පස සූදානම් කරන්නේ කොහොමද`:

- **DistilBERT / mBERT / MuRIL (WordPiece):** `['[UNK]', '[UNK]', ... ]` — 9/9 unknown
- **XLM-R (SentencePiece):** segments into meaningful Sinhala subwords, no `[UNK]`

## Best model (XLM-R) per-intent — test set

| Intent | Precision | Recall | F1 |
|---|---|---|---|
| crop_disease | 1.00 | 1.00 | 1.00 |
| fertilizer | 0.77 | 0.67 | 0.71 |
| general_other | 1.00 | 1.00 | 1.00 |
| harvesting | 1.00 | 1.00 | 1.00 |
| irrigation | 1.00 | 1.00 | 1.00 |
| pest_control | 0.72 | 0.72 | 0.72 |
| planting_time | 1.00 | 1.00 | 1.00 |

(XLM-R macro F1 = 92.4; only the semantically close fertilizer/pest_control pair
shows minor confusion.)

See `experiment2_findings.md` for the full interpretation.
