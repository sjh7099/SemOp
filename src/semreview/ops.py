"""Ordinary operators: no LLM. Each function returns a DataFrame -> DataFrame step for Apply."""
from __future__ import annotations

import difflib
import re
from typing import Callable

import pandas as pd

from .core import Context, Op
from .data import CATEGORIES, SENTIMENTS, normalize_company_ids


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


GROUP_KEYS = ["company_name", "category"]
AGG_COLUMNS = ["company_id", *GROUP_KEYS, "n_reviews", "n_pos", "n_neg", "n_neu", "n_uncertain", "pos_ratio",
               "summary", "controversy"]


def company_category_keys(df: pd.DataFrame) -> list[str]:
    """Keep the company ID in review-derived groups. Standalone name-only tables also work."""
    return ["company_id", *GROUP_KEYS] if "company_id" in df else GROUP_KEYS


def _reviews_by_sentiment(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Distinct reviews per sentiment in each group: n_pos, n_neg, n_neu (혼합)."""
    sentiments = df[df["sentiment"].notna()]
    return (sentiments.groupby([*keys, "sentiment"], observed=True, dropna=False)["review_id"].nunique()
              .unstack("sentiment", fill_value=0)
              .reindex(columns=list(SENTIMENTS), fill_value=0)
              .rename(columns=lambda s: f"n_{SENTIMENTS[s]}"))


def review_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Count distinct reviews per company and category, including groups with missing sentiments."""
    keys = company_category_keys(df)
    groups = df.groupby(keys, observed=True, dropna=False)
    uncertain = df[df["uncertain"].eq(True)].groupby(keys, observed=True, dropna=False)["review_id"].nunique()
    counts = groups["review_id"].nunique().rename("n_reviews").to_frame().join([
        _reviews_by_sentiment(df, keys),
        uncertain.rename("n_uncertain"),
    ])
    return counts.fillna(0).astype(int)


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate pos_ratio as positive reviews divided by all distinct reviews in each group.

    Accepts group rows from SemIssueGroup or aspect rows with a summary and controversy per group.
    """
    columns = AGG_COLUMNS if "company_id" in df else AGG_COLUMNS[1:]
    if df.empty:
        return pd.DataFrame(columns=columns)
    if "review_id" in df:
        keys = company_category_keys(df)
        summaries = df.groupby(keys, observed=True, dropna=False)[["summary", "controversy"]].first()
        df = review_counts(df).join(summaries).reset_index()
    pos_ratio = (df["n_pos"] / df["n_reviews"]).round(2)
    return df.assign(pos_ratio=pos_ratio).sort_values(GROUP_KEYS, ignore_index=True)[columns]


def select_salaries(salaries: pd.DataFrame, occupation_level_1: str | None = None,
                    occupation_level_2: str | None = None) -> pd.DataFrame:
    """Select the requested occupations or return one overall salary per company."""
    levels = ["1차직종", "2차직종"]
    rows = salaries[["company_id", *levels, "평균연봉"]].copy()
    rows["company_id"] = normalize_company_ids(rows["company_id"])
    for level in levels:
        rows[level] = rows[level].astype("string").str.strip().replace("", pd.NA)
    amounts = rows["평균연봉"].astype("string").str.replace(",", "", regex=False)
    rows["평균연봉"] = pd.to_numeric(amounts, errors="coerce")
    rows = rows[rows["평균연봉"].abs().lt(float("inf"))].dropna(subset=["company_id"]).drop_duplicates()

    requested = [(level, value.strip()) for level, value in zip(levels, (occupation_level_1, occupation_level_2))
                 if value and value.strip()]
    if requested:
        for level, value in requested:
            rows = rows[rows[level].str.casefold().eq(value.casefold())]
        return rows

    overall = rows[rows["1차직종"].eq("전체 직종") & rows["2차직종"].isna()]
    reported = overall.groupby("company_id", as_index=False)["평균연봉"].mean()
    reported = reported.assign(**{"1차직종": "전체 직종", "2차직종": None})
    remaining = rows[~rows["company_id"].isin(reported["company_id"])]
    by_occupation = remaining.groupby(["company_id", *levels], dropna=False)["평균연봉"].mean()
    estimated = by_occupation.groupby(level="company_id").mean().reset_index()
    estimated = estimated.assign(**{"1차직종": "직종별 단순평균", "2차직종": None})
    return pd.concat([reported, estimated], ignore_index=True)[rows.columns]


def join_company_info(info: pd.DataFrame, *, records_column: str | None = None):
    """Left-join company information while keeping one output row per input row.

    With records_column, group rows by company_id into a JSON array in that column. Otherwise
    `info` must have one row per key. Existing tables with only company_name can use that key.
    """
    key = "company_id" if records_column is not None or "company_id" in info else "company_name"
    if key == "company_id":
        info = info.assign(company_id=normalize_company_ids(info["company_id"])).dropna(subset=[key])
        info = info.drop(columns="company_name", errors="ignore")
    if records_column is not None:
        fields = [column for column in info.columns if column != key]
        records = [(company_id, rows[fields].to_json(orient="records", force_ascii=False))
                   for company_id, rows in info.groupby(key, sort=False)]
        info = pd.DataFrame(records, columns=[key, records_column]).astype({key: "string"})

    def join_company_info(df):
        if key == "company_id":
            df = df.assign(company_id=normalize_company_ids(df["company_id"]))
        result = df.merge(info, on=key, how="left", validate="many_to_one")
        if records_column is not None:
            result[records_column] = result[records_column].fillna("[]")
        return result
    return join_company_info
