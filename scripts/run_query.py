"""Run the representative query and print the trace (cost per step) and the answer.

    python scripts/run_query.py --company A기업 --categories 워라밸 조직문화 --limit 30

The LLM is an Ollama server (see README); on the cluster, run this through scripts/slurm_run.sh.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import openai

from semreview import CATEGORIES, LLM, Context, KeywordAspectExtract, build_pipeline, load_reviews
from semreview.llm import DEFAULT_MODEL, OLLAMA_BASE_URL


def main() -> None:
    p = argparse.ArgumentParser(description="Run the representative query on the review table.")
    p.add_argument("--data", default="data/company_reviews.csv")
    p.add_argument("--company", nargs="+", required=True, help="company_name, one or more")
    p.add_argument("--categories", nargs="+", default=list(CATEGORIES), choices=list(CATEGORIES))
    p.add_argument("--since", help="first date, e.g. 2023-01-01")
    p.add_argument("--until", help="last date, e.g. 2025-12-31")
    p.add_argument("--limit", type=int, help="only the first N reviews of each company (quick runs)")
    p.add_argument("--baseline", action="store_true", help="keyword rules instead of SemAspectExtract")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--base-url", default=OLLAMA_BASE_URL)
    p.add_argument("--workers", type=int, default=4, help="LLM calls at once (= OLLAMA_NUM_PARALLEL)")
    p.add_argument("--cache", help="SQLite file; a repeated request is answered from it")
    p.add_argument("--out", help="directory to save each step's output as CSV")
    args = p.parse_args()

    reviews = load_reviews(args.data)
    if args.limit:
        reviews = reviews.groupby("company_name").head(args.limit)
    pipeline = build_pipeline(args.company, args.categories, args.since, args.until,
                              extractor=KeywordAspectExtract() if args.baseline else None)
    ctx = Context(llm=LLM(model=args.model, base_url=args.base_url, cache=args.cache), workers=args.workers)
    try:
        result = pipeline.run(reviews, ctx)
    except openai.APIConnectionError:
        sys.exit(f"cannot reach the LLM at {args.base_url}: is Ollama running? (see scripts/slurm_run.sh)")

    print(result.summary().to_string(index=False))
    print()
    print(result.output.to_string(index=False))
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        for i, step in enumerate(result.steps, 1):
            step.output.to_csv(out / f"{i}_{step.name}.csv")


if __name__ == "__main__":
    main()
