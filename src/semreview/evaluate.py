"""Scoring the aspect table against the labels: this file turns both into what metrics.py takes.

The labels are a table of their own (load_labels), apart from the review table the pipeline reads,
so no operator can see them. Its index is review_id and its columns are:

Category: review_category ("보상·복지; 워라밸"), one row per (review_id, category) (category_labels).
Sentiment: the column named after each category (긍정/부정/혼합/중립, empty when the review does not
cover it), one row per (review_id, category, sentiment) (sentiment_labels). 혼합 and 중립 are one
class (team decision), written 혼합 as in SENTIMENTS.
"""
from __future__ import annotations

import re

import pandas as pd

from .data import CATEGORIES, SENTIMENTS, review_sentiment
from .metrics import classification_report, confusion_matrix, multilabel_report

LABEL_COLUMNS = ["review_category", *CATEGORIES]
DETECT = ["review_id", "category"]                     # one item: a review and a category it covers


def load_labels(path) -> pd.DataFrame:
    """The label table of a CSV (the dev CSV itself, or a file of review_id and the label columns)."""
    labels = pd.read_csv(path, index_col="review_id", usecols=["review_id", *LABEL_COLUMNS])
    if labels.index.duplicated().any():
        raise ValueError(f"review_ids labeled twice in {path}: {list(labels.index[labels.index.duplicated()][:5])}")
    return labels


def category_labels(labels: pd.DataFrame) -> pd.DataFrame:
    """review_category ("보상·복지; 워라밸") -> one row per (review_id, category). Unknown categories raise."""
    category = labels["review_category"].fillna("").str.split(";").explode().str.strip()
    rows = category.mask(category == "").rename("category").reset_index()
    unknown = set(rows["category"].dropna()) - set(CATEGORIES)
    if unknown:
        raise ValueError(f"unknown categories in review_category: {sorted(unknown)}")
    return rows


def sentiment_labels(labels: pd.DataFrame) -> pd.DataFrame:
    """The per-category columns -> one row per (review_id, category, sentiment); 중립 becomes 혼합."""
    rows = (labels[list(CATEGORIES)].reset_index()
            .melt(id_vars="review_id", var_name="category", value_name="sentiment")
            .dropna(subset=["sentiment"]))
    rows["sentiment"] = rows["sentiment"].str.strip().replace({"중립": "혼합"})
    unknown = set(rows["sentiment"]) - set(SENTIMENTS)
    if unknown:
        raise ValueError(f"unknown sentiments in the category columns: {sorted(unknown)}")
    return rows.reset_index(drop=True)


def _tuples(df: pd.DataFrame, columns: list[str]) -> set:
    return set(df[columns].itertuples(index=False, name=None))


def verbatim(extracted: pd.DataFrame) -> float:
    """Share of rows whose extracted text is really in the review: every ' / ' piece, spaces ignored."""
    squeeze = lambda text: re.sub(r"\s+", "", str(text))
    ok = [all(squeeze(piece) in squeeze(review) for piece in str(text).split(" / "))
          for text, review in zip(extracted["extracted_review_text"], extracted["review_text"])]
    return sum(ok) / len(ok) if ok else 0.0


def score(aspects: pd.DataFrame, labels: pd.DataFrame, categories: list[str] | None = None) -> dict:
    """How well an aspect table matches `labels`, the label rows of the reviews it was made from
    (reviews without labels are not scored), on `categories` (default: all five).

    category: multi-label report of (review_id, category): P/R/F1 and support per category, micro and
        macro averages. A review whose call failed counts as finding nothing.
    verbatim: share of rows whose extracted_review_text is really in the review.
    With a sentiment column (not SemExtractCategory's output), on the (review_id, category) pairs found
    and labeled both (a missed category is counted in `category`, not here):
    sentiment: multi-class report over 긍정/부정/혼합: P/R/F1 and support per class, macro avg, accuracy.
    confusion: true sentiment (rows) x predicted sentiment (columns).
    sentiment_by_category: pairs (n) and accuracy per category.
    """
    categories = list(categories or CATEGORIES)
    pred = aspects[aspects["review_id"].isin(labels.index) & aspects["category"].isin(categories)]
    result = {"reviews": len(labels),
              "category": multilabel_report(_tuples(pred, DETECT), _tuples(category_labels(labels), DETECT), categories),
              "verbatim": verbatim(pred)}
    if "sentiment" not in pred:
        return result
    said = pred.dropna(subset=["sentiment"]).groupby(DETECT)["sentiment"].agg(review_sentiment)
    truth = sentiment_labels(labels).set_index(DETECT)["sentiment"]
    matched = said.index.intersection(truth.index)
    y_true, y_pred = truth[matched], said[matched]
    right = (y_true == y_pred).groupby(level="category").agg(["size", "mean"])
    return result | {
        "sentiment": classification_report(y_true, y_pred, list(SENTIMENTS)),
        "confusion": confusion_matrix(y_true, y_pred, list(SENTIMENTS)),
        "sentiment_by_category": (right.set_axis(["n", "accuracy"], axis=1).reindex(categories)
                                  .fillna({"n": 0}).astype({"n": int}))}
