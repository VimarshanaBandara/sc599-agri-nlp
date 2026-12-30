#!/usr/bin/env python3
"""
SC599 — Experiment 1: Baseline intent classifier.
TF-IDF (character n-grams) + Logistic Regression.

This is the benchmark the lightweight transformer models (XLM-R, MiniLM,
DistilBERT) are compared against in the comparative study.

Run:
    python src/baseline_tfidf.py

Outputs:
    results/baseline_results.txt     (metrics + per-intent report)
    results/baseline_confusion.png   (confusion matrix figure)
    results/baseline_f1.png          (per-intent F1 bar chart)

Reproducible: fixed random_state=42.
"""
import csv, os, time, pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             classification_report, confusion_matrix,
                             ConfusionMatrixDisplay)

SEED = 42
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
RESULTS = os.path.join(ROOT, "results")
os.makedirs(RESULTS, exist_ok=True)


def load(name):
    X, y = [], []
    with open(os.path.join(DATA, name), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            X.append(r["query"]); y.append(r["intent"])
    return X, y


def main():
    Xtr, ytr = load("train.csv")
    Xva, yva = load("val.csv")
    Xte, yte = load("test.csv")
    print(f"train={len(Xtr)}  val={len(Xva)}  test={len(Xte)}")
    print(f"classes: {sorted(set(ytr))}\n")

    # Character word-boundary n-grams suit Sinhala morphology and spelling variation.
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5),
                                  min_df=2, sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=2000, C=10,
                                   class_weight="balanced", random_state=SEED)),
    ])

    t0 = time.time(); pipe.fit(Xtr, ytr); train_time = time.time() - t0

    t0 = time.time(); pred = pipe.predict(Xte); infer = time.time() - t0
    latency_ms = infer / len(Xte) * 1000

    acc = accuracy_score(yte, pred)
    p, r, f1, _ = precision_recall_fscore_support(
        yte, pred, average="macro", zero_division=0)
    size_mb = len(pickle.dumps(pipe)) / (1024 * 1024)

    print("=" * 48)
    print("BASELINE RESULTS  (TF-IDF + Logistic Regression)")
    print("=" * 48)
    print(f"Accuracy          : {acc:.4f}  ({acc*100:.1f}%)")
    print(f"Precision (macro) : {p:.4f}")
    print(f"Recall (macro)    : {r:.4f}")
    print(f"F1 (macro)        : {f1:.4f}")
    print(f"Train time        : {train_time:.2f}s")
    print(f"Inference latency : {latency_ms:.3f} ms/query")
    print(f"Model size        : {size_mb:.2f} MB\n")
    report = classification_report(yte, pred, zero_division=0)
    print(report)

    labels = sorted(set(yte))

    # --- save text results ---
    with open(os.path.join(RESULTS, "baseline_results.txt"), "w", encoding="utf-8") as fo:
        fo.write("SC599 Baseline — TF-IDF + Logistic Regression\n")
        fo.write("=" * 48 + "\n")
        fo.write(f"Accuracy          : {acc:.4f} ({acc*100:.1f}%)\n")
        fo.write(f"Precision (macro) : {p:.4f}\n")
        fo.write(f"Recall (macro)    : {r:.4f}\n")
        fo.write(f"F1 (macro)        : {f1:.4f}\n")
        fo.write(f"Inference latency : {latency_ms:.3f} ms/query\n")
        fo.write(f"Model size        : {size_mb:.2f} MB\n\n")
        fo.write(report + "\n")

    # --- confusion matrix figure ---
    cm = confusion_matrix(yte, pred, labels=labels)
    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(
        ax=ax, cmap="Greens", colorbar=False, xticks_rotation=45)
    ax.set_title("Baseline — Confusion Matrix (Test set)")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS, "baseline_confusion.png"), dpi=150)
    plt.close()

    # --- per-intent F1 bar chart ---
    _, _, f1s, _ = precision_recall_fscore_support(
        yte, pred, labels=labels, average=None, zero_division=0)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(labels, f1s, color="#2e7d32")
    ax.set_ylim(0, 1); ax.set_ylabel("F1 score")
    ax.set_title("Baseline — Per-Intent F1")
    for i, v in enumerate(f1s):
        ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
    plt.xticks(rotation=45, ha="right"); plt.tight_layout()
    plt.savefig(os.path.join(RESULTS, "baseline_f1.png"), dpi=150)
    plt.close()

    print("Saved -> results/baseline_results.txt, baseline_confusion.png, baseline_f1.png")


if __name__ == "__main__":
    main()
