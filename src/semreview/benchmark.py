"""Joint benchmark over all companies, with explicit label coverage and timing."""
from __future__ import annotations

import hashlib
import json
import platform
from dataclasses import asdict, replace
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import pandas as pd

from .core import Context
from .data import CATEGORIES, SENTIMENTS, load_reviews, review_sentiment
from .evaluate import category_labels, load_labels, score, sentiment_labels
from .metrics import precision_recall_f1
from .pipeline import build_pipeline
from .semantic import ASPECT_INSTRUCTION, ASPECT_SYSTEM, Aspects, messages


def prepare_inputs(path, label_policy="error"):
    """Never interpret unfinished annotations as negative category labels.

    complete-only excludes an entire review when any category is unfinished, so
    category recall and sentiment scores share the same fully labeled population.
    """
    if label_policy not in {"error", "complete-only"}:
        raise ValueError(f"unknown label policy: {label_policy}")
    labels = load_labels(path)
    category_labels(labels)  # reject unknown category names before calling a model
    categories = list(CATEGORIES)
    values = labels[categories].apply(lambda col: col.astype("string").str.strip())
    allowed = set(SENTIMENTS) | {"중립", "미완료", ""}
    unknown = set(values.stack().dropna()) - allowed
    if unknown:
        raise ValueError(f"unknown sentiment labels: {sorted(unknown)}")
    mentioned = labels["review_category"].fillna("").map(
        lambda text: {part.strip() for part in text.split(";") if part.strip()})
    unfinished = values.eq("미완료").fillna(False)
    for category in categories:
        listed = mentioned.map(lambda names: category in names)
        blank = values[category].isna() | values[category].eq("").fillna(False)
        unfinished[category] |= listed & blank
        inconsistent = ~listed & ~blank
        if inconsistent.any():
            raise ValueError(f"{category}: sentiment present but category not listed: "
                             f"{labels.index[inconsistent].tolist()[:5]}")
    incomplete = unfinished.any(axis=1)
    reviews = load_reviews(path)
    labels = labels.loc[reviews.index]
    incomplete = incomplete.loc[reviews.index]
    audit = {
        "source_reviews": len(mentioned),
        "loaded_reviews": len(reviews),
        "dropped_empty_or_duplicate_reviews": len(mentioned) - len(reviews),
        "source_companies": int(reviews["company_id"].nunique()),
        "incomplete_reviews": int(incomplete.sum()),
        "incomplete_category_cells": int(unfinished.loc[reviews.index].sum().sum()),
        "label_policy": label_policy,
    }
    if incomplete.any() and label_policy == "error":
        raise ValueError(f"{audit['incomplete_reviews']} reviews have incomplete labels; "
                         "finish labeling or explicitly use --label-policy complete-only")
    reviews = reviews.loc[~incomplete]
    labels = labels.loc[reviews.index]
    if reviews.empty:
        raise ValueError("no fully labeled reviews to evaluate")
    sentiment_labels(labels)  # validate exactly the labels used in scoring
    audit.update(evaluated_reviews=len(reviews),
                 evaluated_companies=int(reviews["company_id"].nunique()),
                 excluded_incomplete_reviews=int(incomplete.sum()),
                 evaluation_scope="all_companies_pooled")
    return reviews, labels, audit


def overall_scores(aspects, labels, scores):
    """Pooled scores; joint triples also penalize missing categories and failed calls."""
    pred = aspects.dropna(subset=["category", "sentiment"])
    pred = pred.groupby(["review_id", "category"])["sentiment"].agg(review_sentiment).reset_index()
    truth = sentiment_labels(labels)
    triples = lambda frame: set(frame[["review_id", "category", "sentiment"]].itertuples(index=False, name=None))
    predicted, expected = triples(pred), triples(truth)
    fields = ["precision", "recall", "f1"]
    return {
        "category_micro": scores["category"].loc["micro avg", fields].to_dict(),
        "category_macro": scores["category"].loc["macro avg", fields].to_dict(),
        "sentiment_macro_on_matched_categories": scores["sentiment"].loc["macro avg", fields].to_dict(),
        "sentiment_accuracy_on_matched_categories": float(scores["sentiment"].loc["accuracy", "f1"]),
        "sentiment_evaluated_pairs": int(scores["sentiment"].loc["accuracy", "support"]),
        "joint_micro": {**precision_recall_f1(predicted, expected),
                        "true_positives": len(predicted & expected),
                        "false_positives": len(predicted - expected),
                        "false_negatives": len(expected - predicted)},
    }


def json_safe(value):
    """DataFrame JSON converts undefined scores to null, never invalid JSON NaN."""
    if isinstance(value, pd.DataFrame):
        return json.loads(value.to_json(orient="index", force_ascii=False, double_precision=15))
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    if isinstance(value, float) and not pd.notna(value):
        return None
    return value


def run_joint_benchmark(data, out, llm, *, workers=4, label_policy="error", warmup=True):
    """Measure extraction and the full review pipeline; no cache or auxiliary joins.

    Warmup is reported separately. Timed execution includes input loading, excludes
    scoring and disk export, and uses the existing production joint operator.
    """
    if workers < 1:
        raise ValueError("workers must be positive")
    if getattr(llm, "_cache", None) is not None:
        raise ValueError("benchmark requires a disabled response cache")
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"output directory is not empty: {out}; choose a new --out")
    reviews, _, audit = prepare_inputs(data, label_policy)
    warmup_info = {"enabled": warmup, "sec": 0.0}
    if warmup:
        before = replace(llm.usage)
        start = perf_counter()
        llm.parse(messages(ASPECT_SYSTEM, ASPECT_INSTRUCTION, ["review_text"], reviews.iloc[0]), Aspects)
        warmup_info.update(sec=perf_counter() - start, **asdict(llm.usage - before))
    start = perf_counter()
    before = replace(llm.usage)
    reviews, labels, audit = prepare_inputs(data, label_policy)
    result = build_pipeline(None, list(CATEGORIES), extractor="joint").run(reviews, Context(llm, workers))
    elapsed = perf_counter() - start
    usage = asdict(llm.usage - before)
    extraction = next(step for step in result.steps if step.name == "SemAspectExtract")
    aspect_index = next(i for i, step in enumerate(result.steps) if step.name == "SemIssueGroup") - 1
    aspects = result.steps[aspect_index].output
    scores = score(aspects, labels)
    overall = overall_scores(aspects, labels, scores)
    failed_ids = extraction.output.loc[extraction.output["category"].isna(), "review_id"].unique().tolist()
    run = {
        "type": "run", "extractor": "joint", "model": llm.model, "params": llm.params,
        "workers": workers, "cache_enabled": False, "data": str(data),
        "data_sha256": hashlib.sha256(Path(data).read_bytes()).hexdigest(),
        "categories": list(CATEGORIES), "in": len(reviews), "out": len(result.output),
        "sec": elapsed, **usage,
    }
    evaluation = {"type": "evaluation", "labels": str(data), "input_reviews": len(reviews),
                  "scope": "all_companies_pooled", "overall": overall, **scores}
    steps = [{"type": "step", **step} for step in result.summary(round_seconds=False).to_dict("records")]
    summary = json_safe({
        "status": "completed_with_failures" if usage["failures"] else "completed",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": audit, "run": run, "warmup": warmup_info,
        "performance": {
            "pipeline_seconds": elapsed, "extraction_seconds": extraction.seconds,
            "pipeline_reviews_per_second": len(reviews) / elapsed,
            "extraction_reviews_per_second": len(reviews) / extraction.seconds,
            "extraction_usage": asdict(extraction.usage), "failed_extraction_reviews": len(failed_ids),
        },
        "evaluation": evaluation, "steps": steps,
        "environment": {"python": platform.python_version(), "client_platform": platform.platform(),
                        "packages": {name: version(name) for name in ["openai", "pandas", "pydantic"]}},
        "source_sha256": {file.name: hashlib.sha256(file.read_bytes()).hexdigest()
                          for file in sorted(Path(__file__).parent.glob("*.py"))},
        "definitions": {
            "averaging": "Pool reviews from all companies; macro averages over classes, not companies.",
            "joint_micro": "Exact (review_id, category, sentiment) matches; missed categories count as false negatives.",
            "sentiment": "Existing conditional scores use matched categories only; 중립 is mapped to 혼합.",
            "timing": "Warmup excluded; input loading and pipeline included; evaluation and export excluded.",
            "scope": "Review pipeline only; interview summaries and salary joins are excluded.",
        },
    })
    out.mkdir(parents=True, exist_ok=True)
    for i, step in enumerate(result.steps, 1):
        step.output.to_csv(out / f"{i}_{step.name}.csv")
    pd.DataFrame({"review_id": reviews.index}).to_csv(out / "evaluated_review_ids.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with (out / "Summary.jsonl").open("w", encoding="utf-8") as stream:
        for record in [run, *steps, evaluation]:
            stream.write(json.dumps(json_safe(record), ensure_ascii=False, allow_nan=False) + "\n")
    return summary
