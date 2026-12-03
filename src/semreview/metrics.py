"""General classification metrics, as in scikit-learn's classification_report. Nothing here knows about
reviews or categories; evaluate.py turns the pipeline's output and the labels into what these take.

Multi-label (an item can have several labels, e.g. a review and the categories it covers):
    multilabel_report(predicted pairs, true pairs)
Multi-class (each item has exactly one label, e.g. the sentiment of a review on a category):
    classification_report(true labels, predicted labels), confusion_matrix(...)

Averages are over the labels that occur (in the truth or the predictions), as scikit-learn does when it
is not given a label list: a label nobody used neither helps nor hurts the macro average.
"""
from __future__ import annotations

import pandas as pd

SCORES = ["precision", "recall", "f1"]


def _f1(p: float, r: float) -> float:
    return 2 * p * r / (p + r) if p + r else 0.0


def precision_recall_f1(predicted: set, truth: set) -> dict[str, float]:
    """P/R/F1 of a set of predicted items against the set of true items (0 when undefined)."""
    hit = len(predicted & truth)
    p = hit / len(predicted) if predicted else 0.0
    r = hit / len(truth) if truth else 0.0
    return {"precision": p, "recall": r, "f1": _f1(p, r)}


def multilabel_report(predicted: set[tuple], truth: set[tuple], labels: list) -> pd.DataFrame:
    """(item, label) pairs -> one row per label in `labels` that occurs: precision, recall, f1, and
    support (true items); then "micro avg" (every pair pooled) and "macro avg" (the mean over labels)."""
    predicted = {x for x in predicted if x[1] in labels}
    truth = {x for x in truth if x[1] in labels}
    rows = {}
    for label in labels:
        p, t = {x for x in predicted if x[1] == label}, {x for x in truth if x[1] == label}
        if p or t:
            rows[label] = {**precision_recall_f1(p, t), "support": len(t)}
    report = pd.DataFrame.from_dict(rows, orient="index", columns=[*SCORES, "support"])
    report.loc["micro avg"] = {**precision_recall_f1(predicted, truth), "support": len(truth)}
    report.loc["macro avg"] = {**report.iloc[:-1][SCORES].mean(), "support": len(truth)}
    return report.astype({"support": int})


def confusion_matrix(y_true, y_pred, classes: list) -> pd.DataFrame:
    """How many items of each true class (rows) got each predicted class (columns)."""
    pairs = pd.DataFrame({"true": list(y_true), "predicted": list(y_pred)})
    return (pd.crosstab(pairs["true"], pairs["predicted"])
              .reindex(index=classes, columns=classes, fill_value=0))


def classification_report(y_true, y_pred, classes: list) -> pd.DataFrame:
    """One true and one predicted class per item -> one row per class that occurs: precision, recall,
    f1, support (true items); then "macro avg" (the mean over classes) and "accuracy" (in the f1 column)."""
    cm = confusion_matrix(y_true, y_pred, classes)
    rows = {}
    for c in classes:
        hit, said, true = cm.loc[c, c], cm[c].sum(), cm.loc[c].sum()
        if said or true:
            p, r = (hit / said if said else 0.0), (hit / true if true else 0.0)
            rows[c] = {"precision": p, "recall": r, "f1": _f1(p, r), "support": int(true)}
    report = pd.DataFrame.from_dict(rows, orient="index", columns=[*SCORES, "support"])
    n = int(cm.to_numpy().sum())
    report.loc["macro avg"] = {**report[SCORES].mean(), "support": n}
    report.loc["accuracy"] = {"precision": float("nan"), "recall": float("nan"),
                              "f1": cm.to_numpy().trace() / n if n else 0.0, "support": n}
    return report.astype({"support": int})
