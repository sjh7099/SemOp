"""The representative query as a pipeline:

    "{기업}의 {기간} 리뷰 전체에서 {카테고리}에 대한 의견을 찾아, 긍/부정 언급 비율과 주요 이유를 보여줘."
"""
from __future__ import annotations

from .baseline import KeywordAspectExtract
from .core import Pipeline
from .ops import Apply, aggregate, by_categories, by_company, by_period
from .semantic import SemAspectExtract, SemExtractCategory, SemIssueGroup, SemSentiment

# How step 2 turns reviews into the aspect table (one row per review and category, with its sentiment).
# `pick` keeps the requested categories: in "split" it runs before SemSentiment, so only those are judged.
EXTRACTORS = {
    "joint": lambda pick: [SemAspectExtract(), pick],                          # 1 call per review
    "split": lambda pick: [SemExtractCategory(), pick, SemSentiment()],        # 1 per review + 1 per row
    "keyword": lambda pick: [KeywordAspectExtract(), pick],                    # baseline, no LLM
}


def build_pipeline(companies: list[str] | None, categories: list[str], since: str | None = None,
                   until: str | None = None, extractor: str = "joint") -> Pipeline:
    """extractor: "joint" (SemAspectExtract), "split" (SemExtractCategory + SemSentiment) or "keyword"."""
    return Pipeline([
        Apply(by_company(companies)),                               # 1 기업 선택
        Apply(by_period(since, until)),                             # 1 기간 선택 (since, until이 없으면 그대로)
        *EXTRACTORS[extractor](Apply(by_categories(categories))),   # 2 리뷰 -> 카테고리별 발췌·감정, 3 요청한 카테고리만
        SemIssueGroup(),                                            # 4 (기업, 카테고리)마다 요약과 상충되는 내용
        Apply(aggregate),                                           # 5 (기업, 카테고리)마다 1행: 리뷰 수, 긍정 비율, 요약
    ])
