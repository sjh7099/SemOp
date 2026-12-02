"""Scoring the opinion table against hand-made labels.

Label file (CSV): review_id, category, sentiment, one row per (category, sentiment) a review
expresses. A labeled review that mentions no category gets one row with category and sentiment
empty, so it still counts: an opinion predicted on it is a false positive.
"""
from __future__ import annotations

import pandas as pd

from .data import CATEGORIES, SENTIMENTS

DETECT = ["review_id", "category"]                     # was the category found?
SENTIMENT = ["review_id", "category", "sentiment"]     # ... and with the right sentiment?


def precision_recall_f1(predicted: set, truth: set) -> dict[str, float]:
    hit = len(predicted & truth)
    p = hit / len(predicted) if predicted else 0.0
    r = hit / len(truth) if truth else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}


def load_labels(path) -> pd.DataFrame:
    """Read and check a label file: unknown categories or sentiments, or one without the other, raise."""
    labels = pd.read_csv(path)
    has_category, has_sentiment = labels["category"].notna(), labels["sentiment"].notna()
    bad = labels[(has_category & ~labels["category"].isin(list(CATEGORIES)))
                 | (has_sentiment & ~labels["sentiment"].isin(list(SENTIMENTS)))
                 | (has_category != has_sentiment)]
    if not bad.empty:
        raise ValueError(f"bad label rows in {path}:\n{bad}")
    return labels


def _tuples(df: pd.DataFrame, columns: list[str]) -> set:
    return set(df[columns].itertuples(index=False, name=None))


def score(extracted: pd.DataFrame, labels: pd.DataFrame) -> dict:
    """P/R/F1 of category detection and of sentiment on the labeled reviews.

    `extracted` is SemAspectExtract's (or the baseline's) output. A failed review counts as
    predicting nothing, and the number of failed reviews is reported.
    """
    pred = extracted[extracted["review_id"].isin(labels["review_id"])]
    failed = pred["category"].isna()
    truth = labels.dropna(subset=["category"])
    return {"reviews": labels["review_id"].nunique(),
            "failed_reviews": pred.loc[failed, "review_id"].nunique(),
            "category": precision_recall_f1(_tuples(pred[~failed], DETECT), _tuples(truth, DETECT)),
            "sentiment": precision_recall_f1(_tuples(pred[~failed], SENTIMENT), _tuples(truth, SENTIMENT))}
