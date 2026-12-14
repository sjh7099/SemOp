"""Optimization experiments (split vs joint, micro-batching) on one shared evaluation set.

Label policy "valid-only" (this module; benchmark.prepare_inputs keeps "error" and "complete-only"):
    - a review is evaluated if at least one category has a sentiment label (긍정/부정/혼합/중립);
    - a category whose label is unfinished (미완료, or listed in review_category with no sentiment)
      is masked: the (review_id, category) pair is removed from both the labels and the predictions,
      so it is neither a false positive nor a false negative in any score;
    - None / blank for an unlisted category stays a valid "not mentioned" label; 중립 -> 혼합.

Scores are the existing evaluate.score and benchmark.overall_scores on the masked tables, pooled over
all companies. Costs are per step (Pipeline trace) and per request (ExperimentLLM.records).
"""
from __future__ import annotations

import hashlib
import json
import logging
import platform
import subprocess
from dataclasses import asdict, replace
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from .benchmark import json_safe, overall_scores
from .core import Context, Pipeline
from .data import CATEGORIES, SENTIMENTS, load_reviews
from .evaluate import category_labels, load_labels, score, sentiment_labels
from .instrument import Staged
from .pipeline import build_pipeline

log = logging.getLogger("semreview")

VALID_SENTIMENTS = {*SENTIMENTS, "중립"}
EXTRACTION_STAGES = {"split": ["SemExtractCategory", "by_categories", "SemSentiment"],
                     "joint": ["SemAspectExtract", "by_categories"]}
SUMMARY_STAGE = "SemIssueGroup"
WARMUP_REVIEW = "[요약]\n예열용 리뷰입니다.\n[장점]\n없음\n[단점]\n없음"   # not from the dataset


# ---------------------------------------------------------------------------------- inputs
def label_state(path):
    """Labels of the CSV and a review x category table: 'valid', 'none' (not mentioned) or 'unfinished'."""
    labels = load_labels(path)
    category_labels(labels)                       # unknown category names raise
    values = labels[list(CATEGORIES)].apply(lambda col: col.astype("string").str.strip())
    unknown = set(values.stack().dropna()) - VALID_SENTIMENTS - {"미완료", ""}
    if unknown:
        raise ValueError(f"unknown sentiment labels: {sorted(unknown)}")
    listed = labels["review_category"].fillna("").map(lambda t: {p.strip() for p in t.split(";") if p.strip()})
    state = pd.DataFrame("none", index=labels.index, columns=list(CATEGORIES))
    for category in CATEGORIES:
        is_listed = listed.map(lambda names: category in names)
        value = values[category]
        blank = value.isna() | value.eq("").fillna(False)
        valid = value.isin(VALID_SENTIMENTS).fillna(False)
        unfinished = value.eq("미완료").fillna(False) | (is_listed & blank)
        if (valid & ~is_listed).any():
            raise ValueError(f"{category}: sentiment present but category not listed: "
                             f"{labels.index[valid & ~is_listed].tolist()[:5]}")
        state.loc[valid, category] = "valid"
        state.loc[unfinished, category] = "unfinished"
    return labels, state


def mask_labels(labels: pd.DataFrame, masked: set[tuple]) -> pd.DataFrame:
    """Remove masked (review_id, category) pairs from review_category and blank their sentiment cells."""
    labels = labels.copy()
    for review_id, category in masked:
        listed = [p.strip() for p in str(labels.at[review_id, "review_category"]).split(";") if p.strip()]
        labels.at[review_id, "review_category"] = "; ".join(c for c in listed if c != category) or None
        labels.at[review_id, category] = None
    return labels


def prepare_valid_inputs(path):
    """-> reviews (model input: no label columns), masked labels, audit, masked pairs."""
    labels, state = label_state(path)
    source_reviews = len(labels)
    reviews = load_reviews(path)
    labels, state = labels.loc[reviews.index], state.loc[reviews.index]
    has_valid = state.eq("valid").any(axis=1)
    reviews = reviews.loc[has_valid]
    state = state.loc[reviews.index]
    masked = {(rid, cat) for rid, row in state.iterrows() for cat in CATEGORIES if row[cat] == "unfinished"}
    partial = state.eq("unfinished").any(axis=1)
    labels = mask_labels(labels.loc[reviews.index], masked)
    gold_sentiment = sentiment_labels(labels)
    gold_category = category_labels(labels).dropna(subset=["category"])
    audit = {
        "label_policy": "valid-only",
        "source_reviews": int(source_reviews),
        "loaded_reviews": int(len(has_valid)),
        "dropped_empty_or_duplicate_reviews": int(source_reviews - len(has_valid)),
        "excluded_no_valid_label_reviews": int((~has_valid).sum()),
        "evaluated_reviews": int(len(reviews)),
        "evaluated_companies": int(reviews["company_id"].nunique()),
        "fully_labeled_reviews": int((~partial).sum()),
        "partially_labeled_reviews": int(partial.sum()),
        "masked_category_cells": len(masked),
        "gold_sentiment_pairs": int(len(gold_sentiment)),
        "gold_category_pairs": int(len(gold_category)),
        "scorable_review_category_cells": int(len(reviews) * len(CATEGORIES) - len(masked)),
        "evaluation_scope": "all_companies_pooled",
    }
    if reviews.empty:
        raise ValueError("no review has a valid label")
    return reviews, labels, audit, masked


def masked_predictions(aspects: pd.DataFrame, masked: set[tuple]) -> pd.DataFrame:
    if not masked or aspects.empty:
        return aspects
    keys = list(zip(aspects["review_id"], aspects["category"]))
    return aspects[[k not in masked for k in keys]]


def evaluate(aspects, labels, masked):
    pred = masked_predictions(aspects, masked)
    scores = score(pred, labels)
    return scores, overall_scores(pred, labels, scores)


# ---------------------------------------------------------------------------------- metadata
def git_state(repo: Path) -> dict:
    def run(*args):
        try:
            return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True,
                                  check=True).stdout.strip()
        except Exception:      # noqa: BLE001
            return None
    return {"commit": run("rev-parse", "HEAD"), "dirty_files": (run("status", "--porcelain") or "").splitlines()}


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_hashes() -> dict:
    return {f.name: sha256(f) for f in sorted(Path(__file__).parent.glob("*.py"))}


# ---------------------------------------------------------------------------------- request stats
def request_stats(records: list[dict], wall_seconds: float | None, n_reviews: int | None = None) -> dict:
    """Request-level cost and timing. Latency is client wall clock per request; prompt/eval time are
    Ollama's server-side prompt_eval_duration / eval_duration (from the reply's `timings`)."""
    if not records:
        return {"requests": 0}
    r = pd.DataFrame(records)
    lat = r["latency"].to_numpy()
    out = {
        "requests": int(len(r)),
        "successful_requests": int(r["ok"].sum()),
        "failed_requests": int((~r["ok"]).sum()),
        "retry_requests": int((r["attempt"] > 1).sum()),
        "failure_types": {k: int(v) for k, v in r.loc[~r["ok"], "error"].value_counts().items()},
        "truncated_replies": int(r["finish_reason"].eq("length").sum()),
        "prompt_tokens": int(r["prompt_tokens"].sum()),
        "completion_tokens": int(r["completion_tokens"].sum()),
        "total_tokens": int(r["prompt_tokens"].sum() + r["completion_tokens"].sum()),
        "cached_prompt_tokens": None if r["cached_tokens"].isna().all() else int(r["cached_tokens"].fillna(0).sum()),
        "latency_mean_sec": float(lat.mean()),
        "latency_median_sec": float(np.median(lat)),
        "latency_p95_sec": float(np.percentile(lat, 95)),
        "latency_max_sec": float(lat.max()),
        "latency_sum_sec": float(lat.sum()),
        "wall_clock_sec": wall_seconds,
        "first_request_start_to_last_end_sec": float(r["end"].max() - r["start"].min()),
        "items_per_request_mean": float(r["n_items"].mean()),
    }
    if r["eval_ms"].notna().any():
        ok = r[r["eval_ms"].notna()]
        prompt_sec, eval_sec = ok["prompt_eval_ms"].sum() / 1000, ok["eval_ms"].sum() / 1000
        out.update({
            "server_timings_available_requests": int(len(ok)),
            "prompt_eval_sec_sum": float(prompt_sec),
            "token_generation_sec_sum": float(eval_sec),
            "prompt_eval_sec_mean": float(prompt_sec / len(ok)),
            "token_generation_sec_mean": float(eval_sec / len(ok)),
            "prompt_eval_count_sum": int(ok["prompt_eval_count"].sum()),
            "eval_count_sum": int(ok["eval_count"].sum()),
            "generation_tokens_per_sec_server": float(ok["eval_count"].sum() / eval_sec) if eval_sec else None,
            "prompt_tokens_per_sec_server": float(ok["prompt_eval_count"].sum() / prompt_sec) if prompt_sec else None,
            "other_latency_sec_sum": float(ok["latency"].sum() - prompt_sec - eval_sec),
        })
        for col, key in [("server_total_ms", "server_total_sec_sum"), ("load_ms", "load_sec_sum")]:
            has = col in r and r[col].notna().any()
            out[key] = float(r[col].sum() / 1000) if has else None
    else:
        out.update(dict.fromkeys(["prompt_eval_sec_sum", "token_generation_sec_sum",
                                  "generation_tokens_per_sec_server"], None),
                   server_timings_note="N/A: the server reply had no timings field")
    if wall_seconds:
        out["completion_tokens_per_wall_sec"] = float(r["completion_tokens"].sum() / wall_seconds)
        if n_reviews:
            out["reviews_per_wall_sec"] = n_reviews / wall_seconds
    return out


# ---------------------------------------------------------------------------------- the run
def method_name(extractor: str, batch_size: int) -> str:
    return f"{extractor}_b{batch_size}"


def warmup(llm, extractor: str, batch_size: int):
    """One request of the method's first LLM step on a synthetic review (not in the dataset)."""
    df = pd.DataFrame({"company_id": ["warmup"], "company_name": ["warmup"], "date": [pd.NaT],
                       "review_text": [WARMUP_REVIEW]}, index=pd.Index(["warmup"], name="review_id"))
    first = build_pipeline(None, list(CATEGORIES), extractor=extractor, batch_size=batch_size).ops[2]
    llm.stage = "warmup"
    before = replace(llm.usage)
    mark = llm.mark()
    start = perf_counter()
    first.run(df, Context(llm, 1))
    sec = perf_counter() - start
    return {"enabled": True, "sec": sec, "operator": first.label, **asdict(llm.usage - before),
            "request_records": len(llm.records) - mark}


def run_experiment(data, out, llm, *, extractor="joint", batch_size=1, workers=2, runtime=None,
                   do_warmup=True, repo=None, log_file=True):
    """Run one method over every valid-labelled review and save the measured results to `out`.

    Timed (as in benchmark.run_joint_benchmark): input loading and the review pipeline
    (filter -> extraction [-> SemSentiment] -> by_categories -> SemIssueGroup -> aggregate).
    Excluded: warmup, scoring, writing files. No response cache; interview and salary joins are not
    part of this run (see joins.py).
    """
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"output directory is not empty: {out}; choose a new --out")
    if getattr(llm, "_cache", None) is not None:
        raise ValueError("experiments require a disabled response cache")
    out.mkdir(parents=True, exist_ok=True)
    handler = None
    if log_file:
        handler = logging.FileHandler(out / "run.log", encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logging.getLogger("semreview").addHandler(handler)
        logging.getLogger("semreview").setLevel(logging.INFO)
    try:
        return _run(data, out, llm, extractor, batch_size, workers, runtime, do_warmup, repo)
    finally:
        if handler:
            logging.getLogger("semreview").removeHandler(handler)
            handler.close()


def _run(data, out, llm, extractor, batch_size, workers, runtime, do_warmup, repo):
    name = method_name(extractor, batch_size)
    log.info("start %s on %s (workers=%d)", name, data, workers)
    warm = warmup(llm, extractor, batch_size) if do_warmup else {"enabled": False, "sec": 0.0}
    llm.stage = "load"
    mark = llm.mark()
    before = replace(llm.usage)
    start = perf_counter()
    reviews, labels, audit, masked = prepare_valid_inputs(data)
    pipeline = build_pipeline(None, list(CATEGORIES), extractor=extractor, batch_size=batch_size)
    result = Pipeline([Staged(op) for op in pipeline.ops]).run(reviews, Context(llm, workers))
    elapsed = perf_counter() - start
    usage = asdict(llm.usage - before)
    records = llm.records[mark:]
    log.info("done %s in %.1fs, %d requests", name, elapsed, len(records))

    steps = {s.name: s for s in result.steps}
    stage_names = EXTRACTION_STAGES[extractor]
    extraction_sec = sum(steps[n].seconds for n in stage_names)
    by_stage = {}
    for stage in [*dict.fromkeys(n for n in steps if n in {"SemExtractCategory", "SemSentiment",
                                                                "SemAspectExtract", SUMMARY_STAGE})]:
        rec = [r for r in records if r["stage"] == stage]
        by_stage[stage] = {"seconds": steps[stage].seconds, "usage": asdict(steps[stage].usage),
                           **request_stats(rec, steps[stage].seconds, len(reviews))}
    extraction_records = [r for r in records if r["stage"] in stage_names]
    extraction = {"stages": stage_names, "seconds": extraction_sec,
                  **request_stats(extraction_records, extraction_sec, len(reviews))}
    total = {"seconds": elapsed, **request_stats(records, elapsed, len(reviews))}

    aspect_step = result.steps[[s.name for s in result.steps].index(SUMMARY_STAGE) - 1]
    aspects = aspect_step.output
    scores, overall = evaluate(aspects, labels, masked)
    first = result.steps[2].output
    failed_reviews = int(first.loc[first["category"].isna(), "review_id"].nunique())
    batch_log = getattr(pipeline.ops[2], "log", None)

    expected_extraction_requests = (len(reviews) if batch_size == 1 else -(-len(reviews) // batch_size))
    run = {"type": "run", "experiment": name, "extractor": extractor, "batch_size": batch_size,
           "model": llm.model, "params": llm.params, "api": getattr(llm, "api", "openai"),
           "workers": workers, "cache_enabled": False,
           "data": str(data), "data_sha256": sha256(data), "categories": list(CATEGORIES),
           "in": len(reviews), "out": len(result.output), "sec": elapsed, **usage}
    evaluation = {"type": "evaluation", "labels": str(data), "input_reviews": len(reviews),
                  "label_policy": "valid-only", "masked_pairs": len(masked),
                  "scope": "all_companies_pooled", "overall": overall, **scores}
    step_records = [{"type": "step", **s} for s in result.summary(round_seconds=False).to_dict("records")]
    summary = json_safe({
        "status": "completed_with_failures" if usage["failures"] or failed_reviews else "completed",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "experiment": {"name": name, "extractor": extractor, "batch_size": batch_size, "workers": workers,
                       "expected_first_stage_requests_without_retry": expected_extraction_requests},
        "dataset": audit, "run": run, "warmup": warm,
        "performance": {
            "pipeline_seconds": elapsed, "extraction_seconds": extraction_sec,
            "sentiment_seconds": steps["SemSentiment"].seconds if "SemSentiment" in steps else None,
            "category_extraction_seconds": steps["SemExtractCategory"].seconds if "SemExtractCategory" in steps else None,
            "summarization_seconds": steps[SUMMARY_STAGE].seconds,
            "pipeline_reviews_per_second": len(reviews) / elapsed,
            "extraction_reviews_per_second": len(reviews) / extraction_sec,
            "extraction_usage": {k: sum(asdict(steps[n].usage)[k] for n in stage_names) for k in usage},
            "failed_extraction_reviews": failed_reviews,
            "extracted_category_rows": int(first["category"].notna().sum()),
        },
        "inference": {"extraction": extraction, "total": total, "by_stage": by_stage},
        "batching": ({"batches": len(batch_log), **{k: int(sum(e[k] for e in batch_log)) for k in
                      ["requests", "failed_requests", "splits", "missing", "duplicated", "unexpected",
                       "empty_aspects", "recovered", "unresolved"]}} if batch_log is not None else None),
        "evaluation": evaluation, "steps": step_records,
        "runtime": runtime or {},
        "environment": {"python": platform.python_version(), "client_platform": platform.platform(),
                        "packages": {n: version(n) for n in ["openai", "pandas", "pydantic"]}},
        "code": {**git_state(Path(repo or Path(__file__).resolve().parents[2])), "source_sha256": source_hashes()},
        "definitions": {
            "averaging": "Pool reviews from all companies; macro averages over classes, not companies.",
            "category": "Multi-label (review_id, category); micro and macro over the 5 categories.",
            "sentiment": "Conditional: only (review_id, category) pairs found by the model and labelled; "
                         "macro over 긍정/부정/혼합; 중립 is mapped to 혼합.",
            "joint_micro": "Exact (review_id, category, sentiment); missed categories and failed calls count as FN.",
            "masking": "Unfinished label cells are removed from labels and predictions (neither FP nor FN).",
            "timing": "Warmup excluded; input loading and pipeline included; scoring and export excluded.",
            "extraction": "split: SemExtractCategory + by_categories + SemSentiment; "
                          "joint: SemAspectExtract (or its micro-batched form) + by_categories.",
            "latency": "Client wall clock per HTTP request; sums exceed wall clock when requests run in parallel.",
            "server_timings": "prompt_eval/token_generation from Ollama's prompt_eval_duration/eval_duration "
                              "(OpenAI-compatible reply field `timings`); load_duration and total_duration "
                              "are not in that reply (N/A).",
            "scope": "Review pipeline only; interview summaries and salary joins are excluded.",
        },
    })

    for i, step in enumerate(result.steps, 1):
        step.output.to_csv(out / f"{i}_{step.name}.csv")
    pd.DataFrame(records).to_csv(out / "requests.csv", index=False)
    if batch_log is not None:
        pd.DataFrame(batch_log).to_csv(out / "batch_log.csv", index=False)
    pd.DataFrame({"review_id": reviews.index}).to_csv(out / "evaluated_review_ids.csv", index=False)
    pd.DataFrame(sorted(masked), columns=["review_id", "category"]).to_csv(out / "masked_pairs.csv", index=False)
    failures = [r for r in records if not r["ok"]]
    pd.DataFrame(failures, columns=list(records[0]) if records else None).to_csv(out / "failures.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                                      encoding="utf-8")
    with (out / "Summary.jsonl").open("w", encoding="utf-8") as stream:
        for record in [run, *step_records, evaluation]:
            stream.write(json.dumps(json_safe(record), ensure_ascii=False, allow_nan=False) + "\n")
    return summary
