"""The review table: CSV columns, categories, sentiments, the aspect table's columns, and loading."""
from __future__ import annotations

import re

import pandas as pd

# CSV header -> our column name
COLUMNS = {
    "company_id": "company_id",
    "company_name": "company_name",         # 기업명, e.g. "한국지엠(주)"
    "review_id": "review_id",
    "review_text": "review_text",           # [요약] ... [장점] ... [단점] ... [경영진에게 바라는 점] ...
    "date": "date",                         # "2020-01"
}
INTERVIEW_COLUMNS = ["company_id", "company_name", "질문 및 답변"]
SALARY_COLUMNS = ["company_id", "company_name", "1차직종", "2차직종", "평균연봉"]
COMPANY_COLUMN_ALIASES = {
    "question_and_answer": "질문 및 답변",
    "occupation_level_1": "1차직종",
    "occupation_level_2": "2차직종",
    "average_salary": "평균연봉",
}

# section header in review_text -> column load_reviews makes from it
SECTIONS = {"[요약]": "summary", "[장점]": "pros", "[단점]": "cons", "[경영진에게 바라는 점]": "advice"}
_SECTION_HEADER = re.compile("(" + "|".join(map(re.escape, SECTIONS)) + ")")

# category -> what it covers (shown to the LLM)
CATEGORIES = {
    "보상·복지": "연봉, 성과급, 복지 지원, 복리후생",
    "워라밸": "근무 시간, 야근, 휴가 사용, 업무 강도, 퇴근 후 연락",
    "성장·승진": "교육, 경력 개발, 승진 기회",
    "조직문화": "위계, 회식, 협업, 분위기, 소통 방식, 동료와 상사",
    "경영진·경영방향": "경영진 의사결정, 회사 비전, 경영 신뢰",
}
# sentiment -> short name in aggregate's columns (n_pos, n_neg, n_neu)
SENTIMENTS = {"긍정": "pos", "부정": "neg", "혼합": "neu"}

# The aspect table: one row per (review, category the review talks about).
REVIEW_KEYS = ["review_id", "company_id", "company_name", "date", "review_text"]       # copied from the review
CATEGORY_COLUMNS = [*REVIEW_KEYS, "category", "extracted_review_text"]                 # SemExtractCategory's output
ASPECT_COLUMNS = [*CATEGORY_COLUMNS, "sentiment", "reason", "uncertain"]               # SemAspectExtract's, SemSentiment's


def review_sentiment(sentiments) -> str:
    """One sentiment from several on the same category (two pieces of one review, or several opinions):
    the sentiment if they all agree, else 혼합 (e.g. 긍정 and 부정, or 긍정 and 혼합)."""
    s = set(sentiments)
    return s.pop() if len(s) == 1 else "혼합"


def split_sections(text: str) -> dict[str, str]:
    """'[요약]\\n...\\n[장점]\\n...' -> {"summary": ..., "pros": ..., "cons": ..., "advice": ...}; a missing section is ''."""
    parts = _SECTION_HEADER.split(text)                  # [before, header, body, header, body, ...]
    out = dict.fromkeys(SECTIONS.values(), "")
    for header, body in zip(parts[1::2], parts[2::2]):
        out[SECTIONS[header]] = body.strip()
    return out


def normalize_company_ids(values: pd.Series) -> pd.Series:
    """Keep company IDs as text, including leading zeros, and normalize blank IDs."""
    return values.astype("string").str.strip().replace("", pd.NA)


def load_company_table(path, columns: list[str]) -> pd.DataFrame:
    """Read the requested company CSV columns without losing leading zeros in IDs."""
    raw = pd.read_csv(path, dtype={"company_id": "string"})
    aliases = {name: column for name, column in COMPANY_COLUMN_ALIASES.items()
               if column in columns and column not in raw and name in raw}
    if aliases:
        raw = raw.rename(columns=aliases)
    missing = [c for c in columns if c not in raw.columns]
    if missing:
        raise KeyError(f"columns {missing} are not in {path}; it has {list(raw.columns)}")
    return raw[columns].assign(company_id=normalize_company_ids(raw["company_id"]))


def load_reviews(path) -> pd.DataFrame:
    """The crawled CSV as a review table indexed by review_id, with review_text also split into the
    section columns summary, pros, cons, advice. Empty and duplicate reviews are removed.
    Label columns, if the file has them, are not read: evaluate.load_labels reads them apart."""
    df = load_company_table(path, list(COLUMNS)).rename(columns=COLUMNS)
    df["review_text"] = df["review_text"].fillna("").astype(str).str.strip()
    df = df[df["review_text"] != ""]                                           # nothing to read
    df = df.drop_duplicates(subset=["company_id", "company_name", "review_text"])
    clash = df.loc[df["review_id"].duplicated(keep=False), "review_id"]
    if not clash.empty:
        raise ValueError(f"one review_id with different texts in {path}: {sorted(set(clash))[:5]}")
    df = df.set_index("review_id")
    sections = pd.DataFrame(df["review_text"].map(split_sections).tolist(), index=df.index)
    df[list(sections.columns)] = sections
    df["date"] = pd.to_datetime(df["date"], errors="coerce", format="mixed")   # "2020-01" -> 2020-01-01; unparsable -> NaT
    return df
