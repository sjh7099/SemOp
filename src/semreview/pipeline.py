"""The representative query as a pipeline:

    "{기업}의 리뷰 전체에서 {카테고리}에 대한 의견을 찾아, 긍/부정 언급 비율과 주요 이유를 보여줘."
"""
from __future__ import annotations

from .core import Op, Pipeline
from .ops import Apply, aggregate, by_categories, by_company, by_period
from .semantic import SemAspectExtract, SemIssueGroup


def build_pipeline(companies: list[str], categories: list[str], since: str | None = None,
                   until: str | None = None, extractor: Op | None = None) -> Pipeline:
    """extractor: SemAspectExtract() by default; KeywordAspectExtract() gives the baseline pipeline."""
    return Pipeline([
        Apply(by_company(companies)),         # 1 기업 선택
        Apply(by_period(since, until)),       # 1 기간 선택 (since, until이 없으면 그대로)
        extractor or SemAspectExtract(),      # 2 리뷰 -> 카테고리별 의견·감정·근거
        Apply(by_categories(categories)),     # 3 요청한 카테고리의 의견만
        SemIssueGroup(),                      # 4 (기업, 카테고리)마다 쟁점별로 묶기
        Apply(aggregate),                     # 5 쟁점별 리뷰 수, 카테고리 긍정 비율
    ])
