"""Keyword-rule baseline for SemAspectExtract: the same aspect table, no LLM.

A category is found by keywords across the review sections. Sentiment comes from matches in pros (긍정)
and cons (부정), or 혼합 if both match. Matches confined to summary and advice leave sentiment empty.
"""
from __future__ import annotations

import pandas as pd

from .core import Context, Op
from .data import ASPECT_COLUMNS, REVIEW_KEYS, SECTIONS, review_sentiment

# TODO: grow these lists from the labeled reviews; they are a first guess.
KEYWORDS = {
    "보상·복지": ["연봉", "급여", "월급", "성과급", "보너스", "인센티브", "복지", "수당"],
    "워라밸": ["워라밸", "야근", "칼퇴", "퇴근", "주말", "휴가", "연차", "근무시간", "재택"],
    "성장·승진": ["성장", "승진", "커리어", "교육", "배울", "역량", "경력"],
    "조직문화": ["분위기", "문화", "소통", "수평", "수직", "꼰대", "동료", "상사", "군대"],
    "경영진·경영방향": ["경영진", "경영", "대표", "임원", "비전", "오너", "전망"],
}
COLUMN_SENTIMENT = {"pros": "긍정", "cons": "부정"}


class KeywordAspectExtract(Op):
    """Return one row per matched category with the matching sections and keywords as evidence."""

    def run(self, df: pd.DataFrame, ctx: Context) -> pd.DataFrame:
        rows = []
        for review_id, row in df.iterrows():
            review = {"review_id": review_id, **{k: row[k] for k in REVIEW_KEYS[1:]}}
            sections = {column: row.get(column) for column in SECTIONS.values()}
            sections = {column: text for column, text in sections.items() if isinstance(text, str) and text}
            for category, words in KEYWORDS.items():
                found = {column: [word for word in words if word in text] for column, text in sections.items()}
                found = {column: hits for column, hits in found.items() if hits}
                if not found:
                    continue

                sentiments = [sentiment for column, sentiment in COLUMN_SENTIMENT.items() if column in found]
                rows.append({
                    **review,
                    "category": category,
                    "extracted_review_text": " / ".join(sections[column] for column in found),
                    "sentiment": review_sentiment(sentiments) if sentiments else None,
                    "reason": "키워드: " + ", ".join(word for hits in found.values() for word in hits),
                    "uncertain": False,
                })
        return pd.DataFrame(rows, columns=ASPECT_COLUMNS)
