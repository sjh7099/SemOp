"""Keyword-rule baseline for SemAspectExtract: the same opinion table, no LLM.

A category is found by keywords; the sentiment comes from the column: pros(장점) -> 긍정, cons(단점) -> 부정.
"""
from __future__ import annotations

import pandas as pd

from .core import Context, Op
from .data import OPINION_COLUMNS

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
    """Review -> one row per (column, category) whose keywords appear in that column."""

    def run(self, df: pd.DataFrame, ctx: Context) -> pd.DataFrame:
        rows = []
        for review_id, row in df.iterrows():
            for column, sentiment in COLUMN_SENTIMENT.items():
                text = row[column]
                for category, words in KEYWORDS.items():
                    hits = [w for w in words if w in text]
                    if hits:
                        rows.append({"review_id": review_id, "company_name": row["company_name"],
                                     "category": category, "opinion": text, "sentiment": sentiment,
                                     "evidence": ", ".join(hits), "uncertain": False})
        return pd.DataFrame(rows, columns=OPINION_COLUMNS)
