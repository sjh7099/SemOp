"""Semantic operators for reviews: relational operators whose function is a natural-language
instruction carried out by the LLM.

As in LOTUS, an instruction names the columns it reads in braces: "리뷰({review_text}) ...".
All are new to this project (the lab had sem_filter and sem_agg):

    SemAspectExtract    review -> one row per category it talks about,
                        with the verbatim text, sentiment, reason, uncertain     1 call per review
    SemExtractCategory  review -> one row per category, with the verbatim text   1 call per review
    SemSentiment        row -> the same row plus sentiment, reason, uncertain    1 call per row
    SemIssueGroup       rows -> the same rows plus the summary of their category
                        and what its reviews disagree on                         1 call per (company, category)

SemAspectExtract does in one call what SemExtractCategory followed by SemSentiment does in two
steps; both give the aspect table (data.ASPECT_COLUMNS), so either can feed the rest of the pipeline.
"""
from __future__ import annotations

from string import Formatter
from typing import Literal

import pandas as pd
from pydantic import BaseModel

from .core import Context, Op
from .data import ASPECT_COLUMNS, CATEGORIES, CATEGORY_COLUMNS, REVIEW_KEYS, SENTIMENTS, review_sentiment
from .llm import parallel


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
    summary: str
    controversies: list[Controversy]


GROUP_KEYS = ["company_name", "category"]
MAX_CONTROVERSIES = 3

GROUP_INSTRUCTION = "이 카테고리에 대한 리뷰 발췌({extracted_review_text}, {sentiment})들을 요약하라."

GROUP_SYSTEM = (
    "너는 한 기업의 한 카테고리에 대한 리뷰 발췌들을 읽고 요약한다.\n"
    "규칙:\n"
    "- summary: 리뷰들이 이 카테고리에 대해 주로 말하는 내용을 2~3문장으로 요약한다. "
    "많이 나온 내용을 먼저 쓰고, 리뷰에 없는 내용은 쓰지 않는다.\n"
    f"- controversies: 같은 대상에 대해 리뷰끼리 평가가 엇갈리는 것(예: 야근이 잦다 vs 야근이 거의 없다)만 "
    f"최대 {MAX_CONTROVERSIES}개 쓴다. 엇갈리는 것이 없으면 빈 목록을 낸다.\n"
    "  - topic: 평가가 엇갈리는 대상(예: 야근).\n"
    "  - positive: 긍정적인 쪽 의견을 한 문장으로.\n"
    "  - negative: 부정적인 쪽 의견을 한 문장으로.\n"
    'JSON으로만 답한다: {"summary": "...", "controversies": [{"topic": "...", "positive": "...", "negative": "..."}]}'
)


def group_messages(instruction: str, columns: list[str], key: tuple, group: pd.DataFrame) -> list[dict]:
    company, category = key
    body = "\n\n".join(f"[{n}]\n{render(row, columns)}" for n, (_, row) in enumerate(group.iterrows(), 1))
    return [{"role": "system", "content": GROUP_SYSTEM},
            {"role": "user", "content": f"기업: {company}\n카테고리: {category}\n{plain(instruction)}\n\n리뷰 발췌:\n{body}"}]


def controversy_text(result: CategorySummary | None) -> str | None:
    """'야근: 긍정 "…" vs 부정 "…" | …'; '' when there is none, None when the call failed."""
    if result is None:
        return None
    return " | ".join(f'{c.topic}: 긍정 "{c.positive}" vs 부정 "{c.negative}"'
                      for c in result.controversies[:MAX_CONTROVERSIES])


class SemIssueGroup(Op):
    """Aspect rows -> the same rows plus summary and controversy, the same for every row of a
    (company, category): what its reviews mostly say, and what they disagree on (at most three).
    One LLM call per (company, category); like a window function, it keeps the rows and aggregate
    collapses them. A group whose call failed gets summary and controversy None.
    """

    def __init__(self, instruction: str = GROUP_INSTRUCTION):
        self.instruction = instruction

    def run(self, df: pd.DataFrame, ctx: Context) -> pd.DataFrame:
        columns = check_columns(self.instruction, df)
        groups = list(df.groupby(GROUP_KEYS))

        def summarize(item):
            key, rows = item
            return ctx.llm.parse(group_messages(self.instruction, columns, key, rows), CategorySummary)

        # TODO(scale): a large company has hundreds of rows per category; summarize chunks that fit
        # num_ctx, then summarize the chunk summaries (map -> reduce).
        results = parallel(summarize, groups, ctx.workers)
        of_row = {i: result for (_, rows), result in zip(groups, results) for i in rows.index}
        return df.assign(summary=[getattr(of_row.get(i), "summary", None) for i in df.index],
                         controversy=[controversy_text(of_row.get(i)) for i in df.index])
