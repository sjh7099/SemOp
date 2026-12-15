"""Run the representative query and print the trace (cost per step), the answer, and, with --labels,
how well the categories and their sentiments were found.

    python scripts/run_query.py --company 한국지엠 --since 2025 --until 2025 --categories 워라밸 조직문화
    python scripts/run_query.py --query '한국지엠의 2025년 워라밸 리뷰를 요약해줘.'

The LLM is an Ollama server (see README); on the cluster, run this through scripts/slurm_run.sh.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter
from typing import Literal

import openai
import pandas as pd
from pydantic import BaseModel

from semreview import (CATEGORIES, LLM, Context, build_pipeline, load_labels,
                       load_reviews, score)
from semreview.data import INTERVIEW_COLUMNS, SALARY_COLUMNS, load_company_table
from semreview.llm import DEFAULT_MODEL, OLLAMA_BASE_URL
from semreview.pipeline import EXTRACTORS


class QueryFilters(BaseModel):
    companies: list[str]
    categories: list[Literal[tuple(CATEGORIES)]]
    since: str | None
    until: str | None
    error: str | None
    occupation_level_1: str | None = None
    occupation_level_2: str | None = None


def parse_question(text: str, llm: LLM, salaries: pd.DataFrame | None = None) -> QueryFilters:
    """Read the filters for the company review sentiment pipeline from one question."""
    instruction = (
        "기업 리뷰의 감정 비율과 주요 이유, 면접 후기, 연봉에 관한 질의에서 필터를 추출한다.\n"
        "companies는 질의에 나온 기업명을 원문 그대로 담는다. 전체 기업을 요청하면 빈 배열을 쓴다.\n"
        "categories는 스키마에 있는 이름을 사용한다. 카테고리 제한이 없으면 빈 배열을 쓴다.\n"
        "since와 until은 포함 범위의 양 끝을 YYYY 또는 YYYY-MM으로 쓴다. "
        "예를 들어 2025년 전체는 둘 다 2025이고, 2025년 3월만이면 둘 다 2025-03이다. "
        "끝이 열려 있거나 기간이 없으면 해당 값은 null이다.\n"
        "연봉의 직종 범위를 지정하면 occupation_level_1과 occupation_level_2에 해당 직종명을 담는다. "
        "지정되지 않은 직종 단계는 null이다. 데이터 명칭을 우선 사용하고 대응되는 명칭이 없으면 "
        "질의에 나온 직종명을 사용한다. 기업 전체 평균을 요청하면 두 필드 모두 null이다.\n"
        "이름이나 기간이 모호하거나 위 범위의 분석으로 답할 수 없으면 error에 이유를 쓰고, "
        "해석에 성공하면 error는 null이다. 스키마에 맞는 JSON으로 답한다."
    )
    if salaries is not None:
        jobs = salaries[["1차직종", "2차직종"]].dropna().drop_duplicates()
        names = [f"{major} / {minor}" for major, minor in jobs.itertuples(index=False, name=None)]
        instruction += "\n연봉 데이터의 1차 / 2차 직종 목록\n" + "\n".join(names)
    filters = llm.parse([
        {"role": "system", "content": instruction},
        {"role": "user", "content": text},
    ], QueryFilters)
    if filters.error:
        raise ValueError(filters.error)
    for bound in (filters.since, filters.until):
        if bound is not None and not re.fullmatch(r"[0-9]{4}(?:-(?:0[1-9]|1[0-2]))?", bound):
            raise ValueError(f"기간 {bound!r}은 YYYY 또는 YYYY-MM 형식이어야 합니다")
    return filters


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
    text = (f"{companies}의 {period + ' ' if period else ''}리뷰에서 {', '.join(args.categories)}에 대한 "
            "의견을 찾아, 카테고리별 전체 리뷰 중 긍정 비율과 주요 이유를 보여줘.")
    if args.salaries:
        occupation = " / ".join(value for value in (args.occupation_level_1, args.occupation_level_2) if value)
        text += f" {occupation or '전체 직종'}의 평균 연봉도 보여줘."
    if args.interviews:
        text += " 면접 후기도 요약해줘."
    return text


def show(answer) -> None:
    """One block per (company, category): the counts, then the summary and what the reviews disagree on."""
    for r in answer.fillna({"summary": "", "controversy": "", "interview_summary": ""}).itertuples():
        print(f"[{r.company_name} · {r.category}] 리뷰 {r.n_reviews}건: 긍정 {r.n_pos}, 부정 {r.n_neg}, "
              f"혼합 {r.n_neu} (불확실 {r.n_uncertain}) → 전체 리뷰 중 긍정 비율 {r.pos_ratio}")
        print("  요약")
        for line in (r.summary or "(없음)").splitlines():
            print(f"    {line}")
        print("  쟁점")
        for line in (r.controversy or "(없음)").splitlines():
            print(f"    {line}")
        if hasattr(r, "interview_summary"):
            print(f"  면접 후기 {r.n_interview_reviews}건 요약")
            for line in (r.interview_summary or "(없음)").splitlines():
                print(f"    {line}")
        if hasattr(r, "company_salaries"):
            salaries = json.loads(r.company_salaries)
            if not salaries:
                print("  해당 연봉 정보 없음")
            for salary in salaries:
                occupation = " / ".join(salary[level] for level in ("1차직종", "2차직종") if salary[level])
                amount = f"{salary['평균연봉']:,.2f}".rstrip("0").rstrip(".")
                print(f"  {occupation} 평균 연봉 {amount}")


def final_table(answer: pd.DataFrame) -> pd.DataFrame:
    """Project the answer to the columns shown in the final CSV."""
    return answer.drop(columns=["n_pos", "n_neg", "n_neu", "n_uncertain", "n_interview_reviews"], errors="ignore")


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
    p.add_argument("--interviews", help="interview reviews CSV to summarize per company")
    p.add_argument("--salaries", help="job salary CSV to attach by company_id")
    p.add_argument("--occupation-level-1", help="first-level occupation for salary lookup")
    p.add_argument("--occupation-level-2", help="second-level occupation for salary lookup")
    p.add_argument("--query", help="natural-language question; explicit company, category and date filters take precedence")
    p.add_argument("--company", nargs="+", help='company name; (주) and spaces are ignored, e.g. 한국지엠 (default: all)')
    p.add_argument("--categories", nargs="+", choices=list(CATEGORIES))
    p.add_argument("--since", help="first year or month, e.g. 2025 or 2025-01")
    p.add_argument("--until", help="last year or month, inclusive, e.g. 2025 or 2025-03")
    p.add_argument("--limit", type=int, help="only the first N reviews of each company (quick runs)")
    p.add_argument("--extractor", default="joint", choices=list(EXTRACTORS),
                   help="joint: SemAspectExtract; split: SemExtractCategory + SemSentiment; keyword: baseline")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--base-url", default=OLLAMA_BASE_URL)
    p.add_argument("--workers", type=int, default=4, help="LLM calls at once (= OLLAMA_NUM_PARALLEL)")
    p.add_argument("--cache", help="SQLite file; a repeated request is answered from it")
    p.add_argument("--out", help="directory for step CSVs and Summary.jsonl")
    p.add_argument("--labels", help="CSV with review_id and the label columns to score the predictions")
    args = p.parse_args()
    if args.query is not None and not args.query.strip():
        p.error("--query must contain a question")

    started = perf_counter()
    reviews = load_reviews(args.data)
    interviews = load_company_table(args.interviews, INTERVIEW_COLUMNS) if args.interviews else None
    salaries = load_company_table(args.salaries, SALARY_COLUMNS) if args.salaries else None
    if args.limit:
        reviews = reviews.groupby("company_name").head(args.limit)
    ctx = Context(llm=LLM(model=args.model, base_url=args.base_url, cache=args.cache), workers=args.workers)
    parsing_metrics = None
    try:
        explicit_filters = (args.company, args.categories, args.since, args.until)
        if args.query is not None and all(value is None for value in explicit_filters):
            before = replace(ctx.llm.usage)
            parse_started = perf_counter()
            try:
                filters = parse_question(args.query, ctx.llm, salaries)
            except ValueError as exc:
                p.error(f"질의를 해석할 수 없습니다. {exc}")
            parsing_metrics = {"step": "parse_question", "in": 1, "out": 1, "sec": perf_counter() - parse_started,
                               **asdict(ctx.llm.usage - before)}
            args.company, args.categories = filters.companies, filters.categories
            args.since, args.until = filters.since, filters.until
            args.occupation_level_1 = args.occupation_level_1 or filters.occupation_level_1
            args.occupation_level_2 = args.occupation_level_2 or filters.occupation_level_2
        if salaries is None and (args.occupation_level_1 or args.occupation_level_2):
            p.error("--salaries is required to select a salary occupation")
        args.categories = args.categories or list(CATEGORIES)
        query_text = args.query if args.query is not None else question(args)
        print(f"질의: {query_text}\n")
        pipeline = build_pipeline(args.company, args.categories, args.since, args.until, args.extractor,
                                  interviews=interviews, salaries=salaries, occupation_level_1=args.occupation_level_1,
                                  occupation_level_2=args.occupation_level_2)
        result = pipeline.run(reviews, ctx)
    except openai.APIConnectionError:
        sys.exit(f"cannot reach the LLM at {args.base_url}: is Ollama running? (see scripts/slurm_run.sh)")
    elapsed = perf_counter() - started
    trace = result.summary(round_seconds=False)
    if parsing_metrics is not None:
        trace = pd.concat([pd.DataFrame([parsing_metrics]), trace], ignore_index=True)

    print("[단계별 행 수와 비용]")
    print(trace.round({"sec": 2}).to_string(index=False))
    print("\n[답]")
    show(result.output)
    out = Path(args.out) if args.out else None
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        (out / "question.txt").write_text(query_text + "\n", encoding="utf-8")
        for i, step in enumerate(result.steps, 1):
            step.output.to_csv(out / f"{i}_{step.name}.csv")
        final_table(result.output).to_csv(out / "final_table.csv", index=False)
        run = {"type": "run", "model": args.model, "extractor": args.extractor, "workers": args.workers,
               "data": args.data, "categories": args.categories, "in": len(reviews), "out": len(result.output),
               "sec": elapsed, **asdict(ctx.llm.usage)}
        with (out / "Summary.jsonl").open("w", encoding="utf-8") as summary:
            print(json.dumps(run, ensure_ascii=False, allow_nan=False), file=summary)
            for step in trace.to_dict("records"):
                print(json.dumps({"type": "step", **step}, ensure_ascii=False, allow_nan=False), file=summary)
    if args.labels:
        # the reviews after by_period are what step 2 read; the table SemIssueGroup gets is the aspect
        # table with every extractor (joint, split, keyword), so all three are scored at the same point
        names = [step.name for step in result.steps]
        given = result.steps[names.index("by_period")].output
        aspects = result.steps[names.index("SemIssueGroup") - 1].output
        labels = load_labels(args.labels)
        scores = score(aspects, labels[labels.index.isin(given.index)], args.categories)
        print("\n[채점: 2단계 결과 vs 라벨]")
        show_scores(scores)
        if out is not None:
            evaluation = {"type": "evaluation", "labels": args.labels, "input_reviews": len(given)}
            for name, value in scores.items():
                if isinstance(value, pd.DataFrame):
                    value = json.loads(value.to_json(orient="index", force_ascii=False, double_precision=15))
                evaluation[name] = value
            with (out / "Summary.jsonl").open("a", encoding="utf-8") as summary:
                print(json.dumps(evaluation, ensure_ascii=False, allow_nan=False), file=summary)


if __name__ == "__main__":
    main()
