"""Ordinary operators: no LLM. Each function returns a DataFrame -> DataFrame step for Apply."""
from __future__ import annotations

from typing import Callable

import pandas as pd

from .core import Context, Op
from .data import SENTIMENTS


class Apply(Op):
    """An ordinary Python step (select, sort, dedup, join, ...): DataFrame in, DataFrame out."""

    def __init__(self, fn: Callable[[pd.DataFrame], pd.DataFrame], name: str | None = None):
        self.fn, self.name = fn, name or getattr(fn, "__name__", "Apply")

    def run(self, df: pd.DataFrame, ctx: Context) -> pd.DataFrame:
        return self.fn(df)


def by_company(names: list[str]):
    """Reviews of the given companies (exact company_name)."""
    def by_company(df):
        return df[df["company_name"].isin(list(names))]
    return by_company


def by_period(since: str | None = None, until: str | None = None):
    """Reviews dated within [since, until], e.g. "2024-01-01"; None leaves that side open."""
    def by_period(df):
        keep = pd.Series(True, index=df.index)
        if since:
            keep &= df["date"] >= pd.Timestamp(since)
        if until:
            keep &= df["date"] <= pd.Timestamp(until)
        return df[keep]
    return by_period


def by_categories(categories: list[str]):
    """Opinions about the requested categories. A failed review (category missing) drops out here."""
    def by_categories(df):
        return df[df["category"].isin(list(categories))]
    return by_categories


AGG_COLUMNS = ["company_name", "category", "pos_ratio", "issue_id", "issue", "n_reviews",
               "n_pos", "n_neg", "n_neu", "n_uncertain", "issue_summary", "evidence"]


def _reviews_by_sentiment(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Distinct reviews per sentiment in each group: n_pos, n_neg, n_neu. A mixed review counts in each."""
    return (df.groupby(keys + ["sentiment"])["review_id"].nunique()
              .unstack("sentiment", fill_value=0)
              .reindex(columns=list(SENTIMENTS), fill_value=0)
              .rename(columns=lambda s: f"n_{SENTIMENTS[s]}"))


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    """Opinions tagged with issues -> one row per (company, category, issue): how many reviews raise
    it and with which sentiment, its summary and two pieces of evidence, and the category's
    pos_ratio = positive reviews / (positive + negative reviews). Neutral and uncertain are counted apart."""
    if df.empty:
        return pd.DataFrame(columns=AGG_COLUMNS)
    category = _reviews_by_sentiment(df, ["company_name", "category"])
    pos_ratio = (category["n_pos"] / (category["n_pos"] + category["n_neg"])).round(2).rename("pos_ratio")
    keys = ["company_name", "category", "issue_id"]
    groups = df.groupby(keys)
    issues = _reviews_by_sentiment(df, keys).join([
        groups["review_id"].nunique().rename("n_reviews"),
        df[df["uncertain"].eq(True)].groupby(keys)["review_id"].nunique().rename("n_uncertain"),
        groups[["issue", "issue_summary"]].first(),
        groups["evidence"].agg(lambda s: " | ".join(s.dropna().head(2))).rename("evidence"),
    ])
    out = issues.reset_index().merge(pos_ratio.reset_index(), on=["company_name", "category"])
    out["n_uncertain"] = out["n_uncertain"].fillna(0).astype(int)
    out = out.sort_values(["company_name", "category", "n_reviews"], ascending=[True, True, False])
    return out[AGG_COLUMNS].reset_index(drop=True)


def join_company_info(info: pd.DataFrame):
    """Attach per-company information (e.g. average salary, interview results) by company_name.

    `info` must have one row per company_name, or the rows multiply.
    TODO: names differ across the crawled tables; normalize them (data.py) before joining.
    """
    def join_company_info(df):
        return df.merge(info, on="company_name", how="left")
    return join_company_info
