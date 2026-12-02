"""The review table: CSV columns, categories, sentiments, the opinion table's columns, and loading.

shortcut: the CSV header in COLUMNS is assumed until the crawled CSV arrives; fix it here only.
"""
from __future__ import annotations

import pandas as pd

# CSV header -> our column name
COLUMNS = {
    "company_name": "company_name",   # 기업명
    "department": "department",       # 부서
    "status": "status",               # 재직상태
    "date": "date",                   # 작성일
    "summary": "summary",             # 한 줄 요약
    "pros": "pros",                   # 장점
    "cons": "cons",                   # 단점
    "advice": "advice",               # 경영진에 바라는 점
    "rating": "rating",               # 별점
}
TEXT_COLUMNS = ["summary", "pros", "cons", "advice"]

# category -> what it covers (shown to the LLM)
CATEGORIES = {
    "보상·복지": "연봉, 성과급, 복리후생",
    "워라밸": "근무 시간, 야근, 휴가 사용, 업무 강도",
    "성장·승진": "배울 기회, 교육, 경력 개발, 승진",
    "조직문화": "분위기, 소통 방식, 위계, 동료와 상사",
    "경영진·경영방향": "경영진의 판단과 소통, 회사 비전, 사업 전망",
}
# sentiment -> short name in aggregate's columns (n_pos, n_neg, n_neu)
SENTIMENTS = {"긍정": "pos", "부정": "neg", "중립": "neu"}

# The opinion table that SemAspectExtract and KeywordAspectExtract produce, one row per opinion.
OPINION_COLUMNS = ["review_id", "company_name", "category", "opinion", "sentiment", "evidence", "uncertain"]


def load_reviews(path) -> pd.DataFrame:
    """The crawled CSV as a review table indexed by review_id: text cleaned, empty and duplicate reviews removed."""
    raw = pd.read_csv(path)
    missing = [c for c in COLUMNS if c not in raw.columns]
    if missing:
        raise KeyError(f"columns {missing} are not in {path}; it has {list(raw.columns)}. Fix COLUMNS in data.py")
    df = raw[list(COLUMNS)].rename(columns=COLUMNS)
    # shortcut: review_id is the row number in the CSV, set before dedup so labels keep their ids;
    # if the crawler gives a review id, use it instead so labels survive a re-crawl.
    df.index = pd.RangeIndex(len(df), name="review_id")
    df[TEXT_COLUMNS] = df[TEXT_COLUMNS].fillna("").astype(str).apply(lambda s: s.str.strip())
    df["date"] = pd.to_datetime(df["date"], errors="coerce", format="mixed")   # unparsable -> NaT
    # TODO: normalize company_name (e.g. "(주)", spacing) before joining the salary/interview tables.
    df = df[df[TEXT_COLUMNS].ne("").any(axis=1)]                              # nothing to read
    return df.drop_duplicates(subset=["company_name", *TEXT_COLUMNS])
