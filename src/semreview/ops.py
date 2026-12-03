"""Ordinary operators: no LLM. Each function returns a DataFrame -> DataFrame step for Apply."""
from __future__ import annotations

import difflib
import re
from typing import Callable

import pandas as pd

from .core import Context, Op
from .data import CATEGORIES, SENTIMENTS


class Apply(Op):
    """An ordinary Python step (select, sort, dedup, join, ...): DataFrame in, DataFrame out."""

    def __init__(self, fn: Callable[[pd.DataFrame], pd.DataFrame], name: str | None = None):
        self.fn, self.name = fn, name or getattr(fn, "__name__", "Apply")

    def run(self, df: pd.DataFrame, ctx: Context) -> pd.DataFrame:
        return self.fn(df)


def company_key(name: str) -> str:
    """The name without (주), ㈜, 주식회사 and spaces: "(주)한국지엠", "한국지엠(주)", "한국지엠" -> "한국지엠"."""
    return re.sub(r"\(주\)|㈜|주식회사|\s", "", name)


def by_company(names: list[str] | None):
    """Reviews of the given companies, matched by company_key: "한국지엠" finds "한국지엠(주)"; no names keeps all.
    A name that matches no company raises, with similar names, instead of giving an empty answer."""
    keys = {company_key(n) for n in names or []}
    def by_company(df):
        if not keys:
            return df
        key = df["company_name"].map(company_key)
        unknown = keys - set(key)
        if unknown:
            similar = {k: difflib.get_close_matches(k, set(key), n=3) for k in sorted(unknown)}
            raise ValueError(f"no company with these names; similar ones: {similar}")
        return df[key.isin(keys)]
    return by_company


def by_period(since: str | None = None, until: str | None = None):
    """Reviews dated within [since, until]; None leaves that side open. Each is a year, month or day
    ("2025", "2025-03") and covers that whole period: since="2025", until="2025" is all of 2025.
    Review dates are months ("2025-03" is loaded as 2025-03-01), so since counts from its month's start."""
    def by_period(df):
        keep = pd.Series(True, index=df.index)
        if since:
            keep &= df["date"] >= pd.Period(since, freq="M").start_time
        if until:
            keep &= df["date"] <= pd.Period(until).end_time
        return df[keep]
    return by_period


def by_categories(categories: list[str]):
    """Rows about the requested categories. A failed review (category missing) drops out here.
    An unknown category raises here, when the pipeline is built and before any LLM call, instead of
    giving an empty answer after the calls."""
    categories = list(categories)
    unknown = [c for c in categories if c not in CATEGORIES]
    if unknown:
        raise ValueError(f"unknown categories {unknown}; choose from {list(CATEGORIES)}")
    def by_categories(df):
        return df[df["category"].isin(categories)]
    return by_categories


AGG_COLUMNS = ["company_name", "category", "n_reviews", "n_pos", "n_neg", "n_neu", "n_uncertain", "pos_ratio",
               "summary", "controversy"]


def _reviews_by_sentiment(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Distinct reviews per sentiment in each group: n_pos, n_neg, n_neu (혼합)."""
    return (df.groupby(keys + ["sentiment"])["review_id"].nunique()
              .unstack("sentiment", fill_value=0)
              .reindex(columns=list(SENTIMENTS), fill_value=0)
              .rename(columns=lambda s: f"n_{SENTIMENTS[s]}"))


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    """Aspect rows with their category's summary -> one row per (company, category): how many reviews,
    how many 긍정 (n_pos), 부정 (n_neg), 혼합 (n_neu) and uncertain, pos_ratio = 긍정 / (긍정 + 부정),
    and SemIssueGroup's summary and controversy. The counts are code, not the LLM."""
    if df.empty:
        return pd.DataFrame(columns=AGG_COLUMNS)
    keys = ["company_name", "category"]
    groups = df.groupby(keys)
    # start from every group: one whose sentiments all failed has no sentiment counts but must stay
    out = groups["review_id"].nunique().rename("n_reviews").to_frame().join([
        _reviews_by_sentiment(df, keys),
        df[df["uncertain"].eq(True)].groupby(keys)["review_id"].nunique().rename("n_uncertain"),
        groups[["summary", "controversy"]].first(),
    ]).reset_index()
    counts = [f"n_{s}" for s in SENTIMENTS.values()] + ["n_uncertain"]
    out[counts] = out[counts].fillna(0).astype(int)
    out["pos_ratio"] = (out["n_pos"] / (out["n_pos"] + out["n_neg"])).round(2)    # NaN when neither
    return out.sort_values(keys)[AGG_COLUMNS].reset_index(drop=True)


def join_company_info(info: pd.DataFrame):
    """Attach per-company information (e.g. average salary, interview results) by company_name.

    `info` must have one row per company_name, or the rows multiply.
    TODO: join on company_id (unified across the crawled tables) once the opinion rows carry it.
    """
    def join_company_info(df):
        return df.merge(info, on="company_name", how="left")
    return join_company_info
