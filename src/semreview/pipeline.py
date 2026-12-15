"""Build the pipeline for the representative query.

    "{기업}의 {기간} 리뷰에서 {카테고리}에 대한 의견을 찾아, 카테고리별 전체 리뷰 중 긍정 비율과 주요 이유를 보여줘."
"""
from __future__ import annotations

import pandas as pd

from .baseline import KeywordAspectExtract
from .batching import SemAspectExtractBatch
from .core import Pipeline
from .data import INTERVIEW_COLUMNS, SALARY_COLUMNS
from .ops import Apply, aggregate, by_categories, by_company, by_period, join_company_info, select_salaries
from .semantic import SemAspectExtract, SemExtractCategory, SemInterviewSummary, SemIssueGroup, SemSentiment

# How step 2 turns reviews into the aspect table (one row per review and category, with its sentiment).
# `pick` keeps the requested categories: in "split" it runs before SemSentiment, so only those are judged.
EXTRACTORS = {
    "joint": lambda pick: [SemAspectExtract(), pick],                          # 1 call per review
    "split": lambda pick: [SemExtractCategory(), pick, SemSentiment()],        # 1 per review + 1 per row
    "keyword": lambda pick: [KeywordAspectExtract(), pick],                    # baseline, no LLM
}


def build_pipeline(companies: list[str] | None, categories: list[str], since: str | None = None,
                   until: str | None = None, extractor: str = "joint", *,
                   interviews: pd.DataFrame | None = None, salaries: pd.DataFrame | None = None,
                   occupation_level_1: str | None = None, occupation_level_2: str | None = None,
                   batch_size: int = 1) -> Pipeline:
    """extractor: "joint" (SemAspectExtract), "split" (SemExtractCategory + SemSentiment) or "keyword".
    batch_size > 1 (joint only): SemAspectExtractBatch, `batch_size` reviews per LLM request (micro-batching)."""
    pick = Apply(by_categories(categories))
    if batch_size > 1:
        if extractor != "joint":
            raise ValueError("micro-batching (batch_size > 1) is implemented for the joint extractor")
        extract = [SemAspectExtractBatch(batch_size), pick]
    else:
        extract = EXTRACTORS[extractor](pick)
    ops = [
        Apply(by_company(companies)),                               # 1 기업 선택
        Apply(by_period(since, until)),                             # 1 기간 선택 (since, until이 없으면 그대로)
        *extract,                                                   # 2 리뷰 -> 카테고리별 발췌·감정, 3 요청한 카테고리만
        SemIssueGroup(include_counts=True),                         # 4 (기업, 카테고리)마다 1행으로 요약하고 리뷰 수를 셈
        Apply(aggregate),                                         # 5 그룹별 전체 리뷰 중 긍정 비율 계산
    ]
    if interviews is not None:
        ops.append(SemInterviewSummary(interviews[INTERVIEW_COLUMNS]))
    if salaries is not None:
        selected = select_salaries(salaries[SALARY_COLUMNS], occupation_level_1, occupation_level_2)
        ops.append(Apply(join_company_info(selected, records_column="company_salaries"), name="join_company_salaries"))
    return Pipeline(ops)
