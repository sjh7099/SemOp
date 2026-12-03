"""Run the representative query and print the trace (cost per step), the answer, and, with --labels,
how well the categories and their sentiments were found.

    python scripts/run_query.py --company 한국지엠 --since 2025 --until 2025 --categories 워라밸 조직문화

The LLM is an Ollama server (see README); on the cluster, run this through scripts/slurm_run.sh.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import openai

from semreview import (CATEGORIES, LLM, Context, build_pipeline, load_labels,
                       load_reviews, score)
from semreview.llm import DEFAULT_MODEL, OLLAMA_BASE_URL
from semreview.pipeline import EXTRACTORS


def main() -> None:
    p = argparse.ArgumentParser(description="Run the representative query on the review table.")
    p.add_argument("--data", default="data/company_reviews_dev.csv")
    p.add_argument("--company", nargs="+", help='company name; (주) and spaces are ignored, e.g. 한국지엠 (default: all)')
    p.add_argument("--categories", nargs="+", default=list(CATEGORIES), choices=list(CATEGORIES))
    p.add_argument("--since", help="first year or month, e.g. 2025 or 2025-01")
    p.add_argument("--until", help="last year or month, inclusive, e.g. 2025 or 2025-03")
    p.add_argument("--limit", type=int, help="only the first N reviews of each company (quick runs)")
    p.add_argument("--extractor", default="joint", choices=list(EXTRACTORS),
                   help="joint: SemAspectExtract; split: SemExtractCategory + SemSentiment; keyword: baseline")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--base-url", default=OLLAMA_BASE_URL)
    p.add_argument("--workers", type=int, default=4, help="LLM calls at once (= OLLAMA_NUM_PARALLEL)")
    p.add_argument("--cache", help="SQLite file; a repeated request is answered from it")
    p.add_argument("--out", help="directory to save each step's output as CSV")
    p.add_argument("--labels", help="CSV with review_id and the label columns (the dev CSV has them): print scores")
    args = p.parse_args()

    reviews = load_reviews(args.data)
    if args.limit:
        reviews = reviews.groupby("company_name").head(args.limit)
    pipeline = build_pipeline(args.company, args.categories, args.since, args.until, args.extractor)
    ctx = Context(llm=LLM(model=args.model, base_url=args.base_url, cache=args.cache), workers=args.workers)
    try:
        result = pipeline.run(reviews, ctx)
    except openai.APIConnectionError:
        sys.exit(f"cannot reach the LLM at {args.base_url}: is Ollama running? (see scripts/slurm_run.sh)")

    print(result.summary().to_string(index=False))
    print()
    print(result.output.to_string(index=False))
    if args.labels:
        # the reviews after by_period are what step 2 read; the table SemIssueGroup gets is the aspect
        # table with every extractor (joint, split, keyword), so all three are scored at the same point
        names = [step.name for step in result.steps]
        given = result.steps[names.index("by_period")].output
        aspects = result.steps[names.index("SemIssueGroup") - 1].output
        labels = load_labels(args.labels)
        print()
        print("vs labels:", score(aspects, labels[labels.index.isin(given.index)], args.categories))
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        for i, step in enumerate(result.steps, 1):
            step.output.to_csv(out / f"{i}_{step.name}.csv")


if __name__ == "__main__":
    main()
