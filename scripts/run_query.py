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


def when(value: str) -> str:
    """'2025' -> '2025년', '2025-03' -> '2025년 3월'; a day is shown as given."""
    parts = value.split("-")
    if len(parts) > 2:
        return value
    return f"{parts[0]}년" + (f" {int(parts[1])}월" if len(parts) == 2 else "")


def question(args) -> str:
    """The representative query with its blanks filled in from the arguments: what this run answers."""
    companies = ", ".join(args.company) if args.company else "전체 기업"
    if args.since and args.until:
        period = when(args.since) if args.since == args.until else f"{when(args.since)}~{when(args.until)}"
    else:
        period = f"{when(args.since)} 이후" if args.since else f"{when(args.until)}까지" if args.until else ""
    return (f"{companies}의 {period + ' ' if period else ''}리뷰 전체에서 {', '.join(args.categories)}에 대한 "
            "의견을 찾아, 긍/부정 언급 비율과 주요 이유를 보여줘.")


def show(answer) -> None:
    """One block per (company, category): the counts, then the summary and what the reviews disagree on."""
    for r in answer.itertuples():
        print(f"[{r.company_name} · {r.category}] 리뷰 {r.n_reviews}건: 긍정 {r.n_pos}, 부정 {r.n_neg}, "
              f"혼합 {r.n_neu} (불확실 {r.n_uncertain}) → 긍정 비율 {r.pos_ratio}")
        print(f"  요약: {r.summary}")
        print(f"  쟁점: {r.controversy or '(없음)'}")


def show_scores(s: dict) -> None:
    """score()'s tables, rounded."""
    print(f"리뷰 {s['reviews']}건, 발췌 충실도(verbatim) {s['verbatim']:.2f}")
    print("\n카테고리 판별 (multi-label)")
    print(s["category"].round(2).to_string())
    if "sentiment" in s:
        print("\n감정 분류 (카테고리를 맞힌 쌍만)")
        print(s["sentiment"].round(2).to_string())
        print("\n혼동행렬 (행: 정답, 열: 예측)")
        print(s["confusion"].to_string())
        print("\n카테고리별 감정 정확도")
        print(s["sentiment_by_category"].round(2).to_string())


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

    print(f"질의: {question(args)}\n")
    reviews = load_reviews(args.data)
    if args.limit:
        reviews = reviews.groupby("company_name").head(args.limit)
    pipeline = build_pipeline(args.company, args.categories, args.since, args.until, args.extractor)
    ctx = Context(llm=LLM(model=args.model, base_url=args.base_url, cache=args.cache), workers=args.workers)
    try:
        result = pipeline.run(reviews, ctx)
    except openai.APIConnectionError:
        sys.exit(f"cannot reach the LLM at {args.base_url}: is Ollama running? (see scripts/slurm_run.sh)")

    print("[단계별 행 수와 비용]")
    print(result.summary().to_string(index=False))
    print("\n[답]")
    show(result.output)
    if args.labels:
        # the reviews after by_period are what step 2 read; the table SemIssueGroup gets is the aspect
        # table with every extractor (joint, split, keyword), so all three are scored at the same point
        names = [step.name for step in result.steps]
        given = result.steps[names.index("by_period")].output
        aspects = result.steps[names.index("SemIssueGroup") - 1].output
        labels = load_labels(args.labels)
        print("\n[채점: 2단계 결과 vs 라벨]")
        show_scores(score(aspects, labels[labels.index.isin(given.index)], args.categories))
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "question.txt").write_text(question(args) + "\n")
        for i, step in enumerate(result.steps, 1):
            step.output.to_csv(out / f"{i}_{step.name}.csv")


if __name__ == "__main__":
    main()
