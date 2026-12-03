"""Scoring the opinion table against the labels.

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

LABEL_COLUMNS = ["review_category", *CATEGORIES]
DETECT = ["review_id", "category"]                     # was the category found?
SENTIMENT = ["review_id", "category", "sentiment"]     # ... and with the right sentiment?


def precision_recall_f1(predicted: set, truth: set) -> dict[str, float]:
    hit = len(predicted & truth)
    p = hit / len(predicted) if predicted else 0.0
    r = hit / len(truth) if truth else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}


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


def _mean(right: pd.Series) -> float:
    return float(right.mean()) if len(right) else 0.0


def score(extracted: pd.DataFrame, labels: pd.DataFrame, categories: list[str] | None = None) -> dict:
    """How well an aspect table matches `labels`, the label rows of the reviews it was made from
    (reviews without labels are not scored), on `categories` (default: all five).

    category: P/R/F1 of (review_id, category). A review whose call failed counts as finding nothing.
    verbatim: share of rows whose extracted_review_text is really in the review.
    With a sentiment column (not SemExtractCategory's output):
    sentiment: P/R/F1 of (review_id, category, sentiment); a missed category is also a missed sentiment,
        and a row whose sentiment call failed predicts none.
    sentiment_accuracy: right sentiments among the `matched` (review_id, category) pairs found in both;
        uncertain_accuracy: the same among the `uncertain_matched` pairs the model marked uncertain.
    """
    categories = list(categories or CATEGORIES)
    pred = extracted[extracted["review_id"].isin(labels.index) & extracted["category"].isin(categories)]
    truth = category_labels(labels)
    result = {"reviews": len(labels),
              "category": precision_recall_f1(_tuples(pred, DETECT),
                                              _tuples(truth[truth["category"].isin(categories)], DETECT)),
              "verbatim": verbatim(pred)}
    if "sentiment" not in pred:
        return result
    said = (pred.dropna(subset=["sentiment"]).groupby(DETECT)
                .agg(sentiment=("sentiment", review_sentiment), uncertain=("uncertain", lambda u: bool(u.eq(True).any()))))
    truth = sentiment_labels(labels)
    truth = truth[truth["category"].isin(categories)].set_index(DETECT)["sentiment"]
    matched = said.index.intersection(truth.index)
    right = said.loc[matched, "sentiment"] == truth[matched]
    unsure = said.loc[matched, "uncertain"]
    return result | {
        "sentiment": precision_recall_f1(_tuples(said.reset_index(), SENTIMENT), _tuples(truth.reset_index(), SENTIMENT)),
        "sentiment_accuracy": _mean(right), "matched": len(matched),
        "uncertain_accuracy": _mean(right[unsure]), "uncertain_matched": int(unsure.sum())}
