"""Semantic operators for reviews: relational operators whose function is a natural-language
instruction carried out by the LLM.

As in LOTUS, an instruction names the columns it reads in braces: "리뷰({review_text}) ...".
All are new to this project (the lab had sem_filter and sem_agg):

    SemAspectExtract    review -> one row per category it talks about,
                        with the verbatim text, sentiment, reason, uncertain     1 call per review
    SemExtractCategory  review -> one row per category, with the verbatim text   1 call per review
    SemSentiment        row -> the same row plus sentiment, reason, uncertain    1 call per row
    SemIssueGroup       rows -> one row per (company, category) with summary bullets
                        and what its reviews disagree on                         1 call per (company, category)
    SemInterviewSummary rows -> the same rows with a company-level interview summary

SemAspectExtract does in one call what SemExtractCategory followed by SemSentiment does in two
steps; both give the aspect table (data.ASPECT_COLUMNS), so either can feed the rest of the pipeline.
"""
from __future__ import annotations

from string import Formatter
from typing import Literal

import pandas as pd
from pydantic import BaseModel

from .core import Context, Op
from .data import (ASPECT_COLUMNS, CATEGORIES, CATEGORY_COLUMNS, REVIEW_KEYS, SENTIMENTS,
                   normalize_company_ids, review_sentiment)
from .llm import parallel
from .ops import company_category_keys, join_company_info, review_counts


def columns_in(instruction: str) -> list[str]:
    """'{summary} and {pros}' -> ['summary', 'pros']"""
    return list(dict.fromkeys(name for _, name, _, _ in Formatter().parse(instruction) if name))


def check_columns(instruction: str, df: pd.DataFrame) -> list[str]:
    columns = columns_in(instruction)
    if not columns:
        raise ValueError(f"the instruction names no column in braces, e.g. '{{summary}}': {instruction!r}")
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError(f"columns {missing} are not in the table; it has {list(df.columns)}")
    return columns


def plain(instruction: str) -> str:
    """'{summary}를 읽어라' -> 'summary를 읽어라'"""
    return instruction.format(**{c: c for c in columns_in(instruction)})


def render(row: pd.Series, columns: list[str]) -> str:
    return "\n".join(f"{c}: {row[c]}" for c in columns)


def messages(system: str, instruction: str, columns: list[str], row: pd.Series) -> list[dict]:
    return [{"role": "system", "content": system},
            {"role": "user", "content": f"{plain(instruction)}\n\n{render(row, columns)}"}]


# ---------------------------------------------------------------- schemas
# Field order is the order the model writes in: the text first, then why, then the sentiment.
class CategoryText(BaseModel):
    category: Literal[tuple(CATEGORIES)]
    extracted_review_text: str


class Judgment(BaseModel):
    reason: str
    sentiment: Literal[tuple(SENTIMENTS)]
    uncertain: bool


class Aspect(BaseModel):
    category: Literal[tuple(CATEGORIES)]
    extracted_review_text: str
    reason: str
    sentiment: Literal[tuple(SENTIMENTS)]
    uncertain: bool


class CategoryTexts(BaseModel):
    aspects: list[CategoryText]


class Aspects(BaseModel):
    aspects: list[Aspect]


# ---------------------------------------------------------------- prompts
# The same rules for both ways of working, so that comparing them compares one call with two, not two prompts.
SPLIT_RULES = (
    "카테고리:\n" + "\n".join(f"- {name}: {about}" for name, about in CATEGORIES.items()) + "\n"
    "규칙:\n"
    "- 리뷰가 다루는 카테고리마다 하나씩 낸다. 다루지 않은 카테고리는 내지 않고, 다룬 카테고리가 없으면 빈 목록을 낸다.\n"
    "- '정보 없음'처럼 내용이 없는 부분은 무시한다.\n"
    "- extracted_review_text: 그 카테고리에 대한 부분을 리뷰 원문에서 글자 그대로 옮긴다. 고치거나 요약하지 않는다. "
    "여러 군데면 ' / '로 잇는다. 한 문장이 두 카테고리를 다루면 각 카테고리에 해당하는 부분만 옮긴다.\n"
)
JUDGE_RULES = (
    "- reason: 감정을 그렇게 판단한 이유를 한 문장으로 쓴다.\n"
    f"- sentiment: {', '.join(SENTIMENTS)} 중 하나. 긍정과 부정이 함께 있거나 어느 쪽도 아니면 혼합.\n"
    "- uncertain: 판단하기 어려우면(반어, 대상이 불분명, 카테고리 경계 등) true.\n"
)

# Reads only review_text (with its [요약]/[장점]/[단점]/[경영진에게 바라는 점] headers). The labels are not in the table at all (evaluate.load_labels).
ASPECT_INSTRUCTION = "리뷰({review_text})를 카테고리별로 나누고, 각 부분의 감정을 판단하라."
ASPECT_SYSTEM = (
    "너는 기업 리뷰 분석기다. 리뷰 한 건을 읽고 카테고리별로 나눈 뒤, 카테고리마다 감정을 판단한다.\n"
    + SPLIT_RULES + JUDGE_RULES +
    'JSON으로만 답한다: {"aspects": [{"category": "...", "extracted_review_text": "...", "reason": "...", '
    '"sentiment": "...", "uncertain": false}]}'
)

CATEGORY_INSTRUCTION = "리뷰({review_text})를 카테고리별로 나눠라."
CATEGORY_SYSTEM = (
    "너는 기업 리뷰 분석기다. 리뷰 한 건을 읽고 카테고리별로 나눈다.\n"
    + SPLIT_RULES +
    'JSON으로만 답한다: {"aspects": [{"category": "...", "extracted_review_text": "..."}]}'
)

SENTIMENT_INSTRUCTION = "리뷰 중 {category}에 대한 부분({extracted_review_text})의 감정을 판단하라."
SENTIMENT_SYSTEM = (
    "너는 기업 리뷰 분석기다. 리뷰에서 한 카테고리에 대한 부분을 읽고 그 카테고리에 대한 감정을 판단한다.\n"
    "규칙:\n" + JUDGE_RULES +
    'JSON으로만 답한다: {"reason": "...", "sentiment": "...", "uncertain": false}'
)


# ---------------------------------------------------------------- SemAspectExtract, SemExtractCategory
def one_per_category(aspects: list[BaseModel]) -> list[dict]:
    """The model is told to give each category once; if it repeats one, the texts (and reasons) are
    joined with ' / ', the sentiments combined by review_sentiment, and uncertain if either is."""
    rows: dict[str, dict] = {}
    for aspect in aspects:
        new = aspect.model_dump()
        old = rows.setdefault(new["category"], new)
        if old is new:
            continue
        old["extracted_review_text"] += " / " + new["extracted_review_text"]
        if "sentiment" in new:
            old["reason"] += " / " + new["reason"]
            old["sentiment"] = review_sentiment([old["sentiment"], new["sentiment"]])
            old["uncertain"] = old["uncertain"] or new["uncertain"]
    return list(rows.values())


def split_reviews(df: pd.DataFrame, ctx: Context, instruction: str, system: str,
                  schema: type[BaseModel], columns: list[str]) -> pd.DataFrame:
    """One LLM call per review -> one row per category the review talks about, with `columns`.
    A review whose call failed gives one row with the category missing, so a failure is not read as
    "talks about nothing" (by_categories drops it; the trace counts it under failures)."""
    reads = check_columns(instruction, df)
    reviews = list(df.iterrows())

    def call(item):
        _, row = item
        return ctx.llm.parse(messages(system, instruction, reads, row), schema)

    # TODO(optimization: micro-batch): several reviews per call, the answer split back by review_id.
    # TODO(optimization: pushdown): list only the requested categories in the prompt and the schema.
    # TODO(optimization: cascade): qwen3.5:4b first; resend rows marked uncertain to qwen3.5:9b.
    results = parallel(call, reviews, ctx.workers)
    rows = []
    for (review_id, row), result in zip(reviews, results):
        review = {"review_id": review_id, **{k: row[k] for k in REVIEW_KEYS[1:]}}
        if result is None:
            rows.append({**review, "category": None})
        else:
            rows += [{**review, **aspect} for aspect in one_per_category(result.aspects)]
    return pd.DataFrame(rows, columns=columns)


class SemAspectExtract(Op):
    """Review -> one row per category it talks about: the verbatim text about it, the sentiment, why,
    and whether the model is unsure. All in one LLM call per review. Output: ASPECT_COLUMNS."""

    def __init__(self, instruction: str = ASPECT_INSTRUCTION):
        self.instruction = instruction

    def run(self, df: pd.DataFrame, ctx: Context) -> pd.DataFrame:
        return split_reviews(df, ctx, self.instruction, ASPECT_SYSTEM, Aspects, ASPECT_COLUMNS)


class SemExtractCategory(Op):
    """Review -> one row per category it talks about, with the verbatim text about it; no sentiment.
    One LLM call per review. Output: CATEGORY_COLUMNS. SemSentiment adds the sentiment."""

    def __init__(self, instruction: str = CATEGORY_INSTRUCTION):
        self.instruction = instruction

    def run(self, df: pd.DataFrame, ctx: Context) -> pd.DataFrame:
        return split_reviews(df, ctx, self.instruction, CATEGORY_SYSTEM, CategoryTexts, CATEGORY_COLUMNS)


# ---------------------------------------------------------------- SemSentiment
class SemSentiment(Op):
    """Rows with a category and its text -> the same rows plus sentiment, reason, uncertain.
    One LLM call per row; it reads only the category and the extracted text, not the whole review.

    A row whose call failed keeps its category with the three columns empty. A row without a
    category (a review SemExtractCategory failed on) is passed through without a call.
    """

    def __init__(self, instruction: str = SENTIMENT_INSTRUCTION):
        self.instruction = instruction

    def run(self, df: pd.DataFrame, ctx: Context) -> pd.DataFrame:
        reads = check_columns(self.instruction, df)
        todo = list(df[df["category"].notna()].iterrows())

        def call(item):
            _, row = item
            return ctx.llm.parse(messages(SENTIMENT_SYSTEM, self.instruction, reads, row), Judgment)

        # TODO(optimization: batch): all categories of one review in one call.
        judged = dict(zip([i for i, _ in todo], parallel(call, todo, ctx.workers)))
        return df.assign(**{c: [getattr(judged.get(i), c, None) for i in df.index]
                            for c in ["sentiment", "reason", "uncertain"]})


# ---------------------------------------------------------------- SemIssueGroup
class Controversy(BaseModel):
    topic: str          # what the reviews disagree on, e.g. 야근
    positive: str       # the positive side, one sentence
    negative: str       # the negative side, one sentence


class CategorySummary(BaseModel):
    summary: list[str]
    controversies: list[Controversy]


GROUP_INSTRUCTION = "이 카테고리에 대한 리뷰 발췌({extracted_review_text}, {sentiment})들을 요약하라."

GROUP_SYSTEM = (
    "너는 한 기업의 한 카테고리에 대한 리뷰 발췌들을 읽고 요약한다.\n"
    "규칙:\n"
    "- summary는 핵심 의견을 담은 문자열 배열이다. 항목마다 주제 하나를 짧은 한 문장으로 쓰고, "
    "많이 언급된 순서로 최대 3개를 낸다. 항목에 번호나 글머리 기호를 붙이지 않는다. "
    "리뷰에 없는 내용은 쓰지 않고 요약할 내용이 없으면 빈 배열을 낸다.\n"
    "- controversies에는 서로 다른 리뷰가 같은 구체적 질문에 반대 방향으로 답하는 쌍 중 가장 명확한 것 하나만 쓴다. "
    "양쪽 구절만 읽어도 평가 대상이 같아야 한다. 예를 들어 '휴가를 자유롭게 쓴다'와 '일 안 하는 사람이 많다'는 각각 휴가와 근무 태도에 관한 말이므로 제외한다. "
    "명확한 쌍이 없으면 빈 배열을 낸다.\n"
    "  - topic은 '야근 빈도'처럼 구체적인 평가 기준 한 가지를 짧게 쓴다. "
    "positive와 negative는 서로 다른 발췌에서 그 기준에 대한 핵심 구절 하나씩을 골라 각각 8어절 이내로 쓴다. "
    "감정 라벨은 참고하고 발췌문의 뜻을 따른다.\n"
    '쟁점 예시: {"topic": "야근 빈도", "positive": "야근이 드물다", "negative": "밤에 일하는 경우가 많다"}\n'
    'JSON으로만 답한다: {"summary": ["..."], "controversies": [{"topic": "...", "positive": "...", "negative": "..."}]}'
)


def group_messages(instruction: str, columns: list[str], group: pd.DataFrame) -> list[dict]:
    company = group["company_name"].iat[0]
    category = group["category"].iat[0]
    body = "\n\n".join(f"[{n}]\n{render(row, columns)}" for n, (_, row) in enumerate(group.iterrows(), 1))
    return [{"role": "system", "content": GROUP_SYSTEM},
            {"role": "user", "content": f"기업: {company}\n카테고리: {category}\n{plain(instruction)}\n\n리뷰 발췌:\n{body}"}]


def controversy_text(result: CategorySummary | None) -> str | None:
    """Format the first controversy, an empty string for no issues, or None for a failed call."""
    if result is None:
        return None
    if not result.controversies:
        return ""
    issue = result.controversies[0]
    return f'{issue.topic}: 긍정 "{issue.positive}" vs 부정 "{issue.negative}"'


def summary_bullets(points: list[str]) -> str:
    lines = [" ".join(point.split()) for point in points if point.strip()]
    return "\n".join(f"- {line}" for line in lines)


class SemIssueGroup(Op):
    """Collapse aspects into a row per company and category with a bullet summary and controversies.

    A failed LLM call leaves the group's summary and controversy empty. With include_counts,
    count distinct reviews and their sentiments from the input aspect rows.
    """

    def __init__(self, instruction: str = GROUP_INSTRUCTION, *, include_counts: bool = False):
        self.instruction = instruction
        self.include_counts = include_counts

    def run(self, df: pd.DataFrame, ctx: Context) -> pd.DataFrame:
        columns = check_columns(self.instruction, df)
        keys = company_category_keys(df)
        groups = list(df.groupby(keys, observed=True, dropna=False))

        def summarize(item):
            _, rows = item
            return ctx.llm.parse(group_messages(self.instruction, columns, rows), CategorySummary)

        # TODO(scale): a large company has hundreds of rows per category; summarize chunks that fit
        # num_ctx, then summarize the chunk summaries (map -> reduce).
        results = parallel(summarize, groups, ctx.workers)
        rows = []
        for (key, _), result in zip(groups, results):
            summary = summary_bullets(result.summary) if result is not None else None
            rows.append((*key, summary, controversy_text(result)))

        summaries = pd.DataFrame(rows, columns=[*keys, "summary", "controversy"])
        summaries = summaries.astype(df[keys].dtypes.to_dict())
        if self.include_counts:
            counts = review_counts(df).reset_index()
            return counts.merge(summaries, on=keys, how="left", validate="one_to_one")
        return summaries


class InterviewSummary(BaseModel):
    summary: list[str]


INTERVIEW_SYSTEM = (
    "한 기업의 면접 후기에서 지원자가 반복해서 마주친 질문 주제와 면접 진행 경험을 요약한다. "
    "제공된 내용에 근거해 핵심을 최대 세 항목으로 작성한다. 각 항목은 짧은 한 문장이다. "
    'JSON으로만 답한다: {"summary": ["..."]}'
)
INTERVIEW_BATCH_BYTES = 24_000


def interview_batches(notes: list[str]):
    """Keep interviews together when possible and bound each prompt for the 32K context."""
    batch = []
    size = 0
    for note in notes:
        parts = [note]
        if len(note.encode("utf-8")) > INTERVIEW_BATCH_BYTES:
            width = INTERVIEW_BATCH_BYTES // 4
            parts = [note[start:start + width] for start in range(0, len(note), width)]
        for part in parts:
            part_size = len(part.encode("utf-8"))
            if batch and size + 2 + part_size > INTERVIEW_BATCH_BYTES:
                yield "\n\n".join(batch)
                batch = []
                size = 0
            size += part_size + (2 if batch else 0)
            batch.append(part)
    if batch:
        yield "\n\n".join(batch)


class SemInterviewSummary(Op):
    """Summarize unique interview notes once per selected company and join the result by ID."""

    def __init__(self, interviews: pd.DataFrame):
        self.interviews = interviews[["company_id", "질문 및 답변"]].assign(
            company_id=normalize_company_ids(interviews["company_id"]),
            **{"질문 및 답변": interviews["질문 및 답변"].astype("string").str.strip().replace("", pd.NA)},
        ).dropna().drop_duplicates()

    def run(self, df: pd.DataFrame, ctx: Context) -> pd.DataFrame:
        selected = self.interviews[self.interviews["company_id"].isin(normalize_company_ids(df["company_id"]))]
        groups = selected.groupby("company_id", sort=False)["질문 및 답변"].agg(list)

        def summarize(text):
            return ctx.llm.parse([{"role": "system", "content": INTERVIEW_SYSTEM},
                                  {"role": "user", "content": text}], InterviewSummary).summary

        def summarize_company(notes):
            parts = [summarize(batch) for batch in interview_batches(notes)]
            points = parts[0]
            if len(parts) > 1:
                partials = "\n\n".join(summary_bullets(part) for part in parts)
                points = summarize(f"아래 면접 후기 부분 요약을 합쳐 기업별 핵심을 정리해라.\n\n{partials}")
            return summary_bullets(points)

        summaries = parallel(summarize_company, groups.tolist(), ctx.workers)
        info = pd.DataFrame({"company_id": groups.index, "n_interview_reviews": groups.map(len).tolist(),
                             "interview_summary": summaries}).astype({"interview_summary": "string"})
        out = join_company_info(info)(df)
        return out.assign(n_interview_reviews=out["n_interview_reviews"].fillna(0).astype(int))
