"""Early Join vs Late Join of the per-company side information (interview summary, salary).

The proposal lists this comparison under "Filter pushdown"; strictly it moves a join, not a filter:

    Late  (pipeline.py today): reviews -> extract -> by_categories -> group/count -> aggregate -> JOIN info
    Early:                     reviews -> JOIN info -> extract (carrying the info columns)
                               -> by_categories -> group/count (keeping info) -> aggregate (keeping info)

Both read the same `info` table (one row per company_id; company_info_table checks that, so a join
never multiplies review rows) and the LLM sees the same review text in both: the info columns are not
named in the extraction instruction. The LLM steps (extraction and the group summaries) are replayed
from a finished server run, so the measured time is the join and the relational processing around it,
not LLM inference.
"""
from __future__ import annotations

import gc
import statistics
import time
import tracemalloc

import pandas as pd

from .data import SENTIMENTS, normalize_company_ids
from .ops import AGG_COLUMNS, GROUP_KEYS, aggregate, by_categories, join_company_info, review_counts, select_salaries

INFO_COLUMNS = ["n_interview_reviews", "interview_summary", "company_salaries"]
KEYS = ["company_id", *GROUP_KEYS]


def company_info_table(interviews: pd.DataFrame, salaries: pd.DataFrame) -> pd.DataFrame:
    """One row per company: interview summary columns + selected salaries as a JSON array."""
    selected = select_salaries(salaries)
    salary_json = join_company_info(selected, records_column="company_salaries")
    info = salary_json(interviews.assign(company_id=normalize_company_ids(interviews["company_id"])))
    info = info[["company_id", *INFO_COLUMNS]]
    if info["company_id"].duplicated().any():
        raise ValueError("company info must have one row per company_id")
    return info.reset_index(drop=True)


def _mem(df: pd.DataFrame) -> int:
    return int(df.memory_usage(deep=True, index=True).sum())


class Replay:
    """The LLM outputs of a finished run: aspect rows per review and summaries per group."""

    def __init__(self, aspects: pd.DataFrame, summaries: pd.DataFrame):
        aspects = aspects.copy()
        aspects["company_id"] = normalize_company_ids(aspects["company_id"])
        self.aspects = aspects
        self.summaries = summaries.assign(company_id=normalize_company_ids(summaries["company_id"]))[
            [*KEYS, "summary", "controversy"]]

    def extract(self, reviews: pd.DataFrame, carry: list[str] | None = None) -> pd.DataFrame:
        """Aspect rows of `reviews` (like SemAspectExtract); with carry, also those review columns."""
        rows = self.aspects[self.aspects["review_id"].isin(reviews.index)]
        if carry:
            rows = rows.merge(reviews[carry], left_on="review_id", right_index=True, how="left",
                              validate="many_to_one")
        return rows.reset_index(drop=True)

    def group(self, aspects: pd.DataFrame, carry: list[str] | None = None) -> pd.DataFrame:
        """SemIssueGroup(include_counts=True) with its summaries replayed; carry keeps per-group columns."""
        counts = review_counts(aspects).reset_index()
        out = counts.merge(self.summaries, on=KEYS, how="left", validate="one_to_one")
        if carry:
            kept = aspects.groupby(KEYS, observed=True, dropna=False)[carry].first().reset_index()
            out = out.merge(kept, on=KEYS, how="left", validate="one_to_one")
        return out


def aggregate_keeping(df: pd.DataFrame, carry: list[str]) -> pd.DataFrame:
    """ops.aggregate for group rows, keeping the carried columns."""
    pos_ratio = (df["n_pos"] / df["n_reviews"]).round(2)
    return df.assign(pos_ratio=pos_ratio).sort_values(GROUP_KEYS, ignore_index=True)[[*AGG_COLUMNS, *carry]]


def late_join(reviews, replay: Replay, info, categories, timed=time.perf_counter_ns):
    t = {}
    sizes = {}
    t0 = timed(); aspects = replay.extract(reviews); t["extract_replay"] = timed() - t0
    t0 = timed(); picked = by_categories(categories)(aspects); t["by_categories"] = timed() - t0
    t0 = timed(); grouped = replay.group(picked); t["group"] = timed() - t0
    t0 = timed(); agg = aggregate(grouped); t["aggregate"] = timed() - t0
    t0 = timed(); result = join_company_info(info)(agg); t["join"] = timed() - t0
    sizes = {"join_left_rows": len(agg), "join_right_rows": len(info), "join_output_rows": len(result),
             "tables": {"after_join": result, "aspects": aspects, "picked": picked, "grouped": grouped, "aggregated": agg}}
    return result, t, sizes


def early_join(reviews, replay: Replay, info, categories, timed=time.perf_counter_ns):
    t = {}
    t0 = timed()
    joined = join_company_info(info)(reviews.reset_index()).set_index("review_id")
    t["join"] = timed() - t0
    t0 = timed(); aspects = replay.extract(joined, carry=INFO_COLUMNS); t["extract_replay"] = timed() - t0
    t0 = timed(); picked = by_categories(categories)(aspects); t["by_categories"] = timed() - t0
    t0 = timed(); grouped = replay.group(picked, carry=INFO_COLUMNS); t["group"] = timed() - t0
    t0 = timed(); result = aggregate_keeping(grouped, INFO_COLUMNS); t["aggregate"] = timed() - t0
    sizes = {"join_left_rows": len(reviews), "join_right_rows": len(info), "join_output_rows": len(joined),
             "tables": {"after_join": joined, "aspects": aspects, "picked": picked, "grouped": grouped, "aggregated": result}}
    return result, t, sizes


STRATEGIES = {"early_join": early_join, "late_join": late_join}
# tables made before the final result (the result itself is the same table in both strategies)
INTERMEDIATE = {"early_join": ["after_join", "aspects", "picked", "grouped"],
                "late_join": ["aspects", "picked", "grouped", "aggregated"]}


def canonical(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(KEYS, ignore_index=True)
    return df[sorted(df.columns)].astype({"company_id": "string"})


def same_result(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    a, b = canonical(a), canonical(b)
    try:
        pd.testing.assert_frame_equal(a, b, check_dtype=False)
        equal, detail = True, ""
    except AssertionError as e:
        equal, detail = False, str(e)[:500]
    digest = lambda df: pd.util.hash_pandas_object(df.astype(str), index=False).sum()
    return {"equal": equal, "detail": detail, "rows": [len(a), len(b)], "columns": list(a.columns),
            "hash_equal": bool(digest(a) == digest(b))}


def summarize_ns(values) -> dict:
    ms = [v / 1e6 for v in values]
    return {"n": len(ms), "mean_ms": statistics.fmean(ms), "median_ms": statistics.median(ms),
            "std_ms": statistics.stdev(ms) if len(ms) > 1 else 0.0, "min_ms": min(ms), "max_ms": max(ms),
            "p95_ms": sorted(ms)[max(0, int(round(0.95 * len(ms))) - 1)]}


def measure(reviews, replay, info, categories, repeats=300, warmup=20) -> dict:
    """Alternate the two strategies (ABBA order) `repeats` times each after `warmup` rounds; then one
    tracemalloc pass each for peak Python allocation (kept apart from the timed rounds)."""
    runs = {name: [] for name in STRATEGIES}
    order = list(STRATEGIES)
    for i in range(warmup + repeats):
        seq = order if i % 2 == 0 else order[::-1]
        for name in seq:
            gc.collect()
            total0 = time.perf_counter_ns()
            _, t, _ = STRATEGIES[name](reviews, replay, info, categories)
            total = time.perf_counter_ns() - total0
            if i >= warmup:
                runs[name].append({**t, "total": total})
    out = {}
    for name, rows in runs.items():
        frame = pd.DataFrame(rows)
        result, _, sizes = STRATEGIES[name](reviews, replay, info, categories)
        tables = sizes.pop("tables")
        gc.collect()
        tracemalloc.start()
        STRATEGIES[name](reviews, replay, info, categories)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        out[name] = {
            **sizes,
            "join_output_columns": int(tables["after_join"].shape[1]),
            "join_output_bytes": _mem(tables["after_join"]),
            "intermediate_bytes": {k: _mem(v) for k, v in tables.items()},
            "intermediate_rows": {k: int(len(v)) for k, v in tables.items()},
            "intermediate_tables": INTERMEDIATE[name],
            "intermediate_bytes_sum": sum(_mem(tables[k]) for k in INTERMEDIATE[name]),
            "intermediate_bytes_max": max(_mem(tables[k]) for k in INTERMEDIATE[name]),
            "result_bytes": _mem(result),
            "tracemalloc_peak_bytes": int(peak),
            "timing": {k: summarize_ns(frame[k]) for k in frame.columns},
            "result_rows": len(result),
        }
    return out
