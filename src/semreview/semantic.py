"""Semantic operators for reviews: relational operators whose function is a natural-language
instruction carried out by the LLM.

As in LOTUS, an instruction names the columns it reads in braces: "리뷰({summary}, {pros}) ...".
Both operators are new to this project (the lab had sem_filter and sem_agg):

    SemAspectExtract  review -> one row per (category, opinion) it expresses    1 call per review
    SemIssueGroup     opinions -> the same rows, each tagged with an issue       1 call per (company, category)
"""
from __future__ import annotations

from string import Formatter
from typing import Literal

import pandas as pd
from pydantic import BaseModel

from .core import Context, Op
from .data import CATEGORIES, OPINION_COLUMNS, SENTIMENTS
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


# ---------------------------------------------------------------- SemAspectExtract
class Opinion(BaseModel):
    category: Literal[tuple(CATEGORIES)]
    opinion: str
    sentiment: Literal[tuple(SENTIMENTS)]
    evidence: str
    uncertain: bool


class Extraction(BaseModel):
    opinions: list[Opinion]


EXTRACT_INSTRUCTION = "리뷰({summary}, {pros}, {cons}, {advice})에서 카테고리별 의견을 모두 뽑아라."

# The reply format is stated even though Ollama enforces the schema: it also guides what to write.
EXTRACT_SYSTEM = (
    "너는 기업 리뷰 분석기다. 리뷰 한 건을 읽고, 리뷰가 아래 카테고리에 대해 말한 의견을 모두 뽑는다.\n"
    "카테고리:\n" + "\n".join(f"- {name}: {about}" for name, about in CATEGORIES.items()) + "\n"
    "규칙:\n"
    "- 리뷰가 다루지 않은 카테고리는 내지 않는다. 다룬 카테고리가 없으면 빈 목록을 낸다.\n"
    "- 한 카테고리에 다른 의견(예: 긍정과 부정)이 함께 있으면 각각 따로 낸다.\n"
    "- opinion: 의견을 한 문장으로 요약한다.\n"
    f"- sentiment: {', '.join(SENTIMENTS)} 중 하나.\n"
    "- evidence: 근거가 된 리뷰 원문 구절을 그대로 옮긴다.\n"
    "- uncertain: 카테고리나 감정을 판단하기 어려우면 true.\n"
    'JSON으로만 답한다: {"opinions": [{"category": "...", "opinion": "...", "sentiment": "...", '
    '"evidence": "...", "uncertain": false}]}'
)


def extract_messages(instruction: str, columns: list[str], row: pd.Series) -> list[dict]:
    return [{"role": "system", "content": EXTRACT_SYSTEM},
            {"role": "user", "content": f"{plain(instruction)}\n\n{render(row, columns)}"}]


class SemAspectExtract(Op):
    """Review -> one row per (category, opinion) it expresses. One LLM call per review.

    Output: OPINION_COLUMNS, index = opinion id. A review whose call failed gives one row with the
    category missing, so a failure is not read as "mentions no category" (by_categories drops it).
    """

    def __init__(self, instruction: str = EXTRACT_INSTRUCTION):
        self.instruction = instruction

    def run(self, df: pd.DataFrame, ctx: Context) -> pd.DataFrame:
        columns = check_columns(self.instruction, df)
        reviews = list(df.iterrows())

        def extract(item):
            _, row = item
            return ctx.llm.parse(extract_messages(self.instruction, columns, row), Extraction)

        # TODO(optimization: micro-batch): several reviews per call, the answer split back by review_id.
        # TODO(optimization: split): categories first, then sentiment per category; compare with this joint call.
        # TODO(optimization: pushdown): list only the requested categories in the prompt and the schema.
        # TODO(optimization: cascade): qwen3.5:4b first; resend reviews with uncertain opinions to qwen3.5:9b.
        results = parallel(extract, reviews, ctx.workers)
        rows = []
        for (review_id, row), result in zip(reviews, results):
            base = {"review_id": review_id, "company_name": row["company_name"]}
            if result is None:
                rows.append({**base, "category": None})
            else:
                rows += [{**base, **o.model_dump()} for o in result.opinions]
        return pd.DataFrame(rows, columns=OPINION_COLUMNS)


# ---------------------------------------------------------------- SemIssueGroup
class Issue(BaseModel):
    issue: str
    summary: str
    ids: list[int]


class Issues(BaseModel):
    issues: list[Issue]


GROUP_KEYS = ["company_name", "category"]

GROUP_INSTRUCTION = "같은 쟁점을 다루는 의견({opinion}, {sentiment})끼리 묶어라."

GROUP_SYSTEM = (
    "너는 한 기업의 한 카테고리에 대한 리뷰 의견들을 쟁점별로 묶는다.\n"
    "규칙:\n"
    "- 표현은 달라도 같은 쟁점(예: 잦은 야근, 연봉 인상률)을 다루는 의견은 한 쟁점으로 묶는다.\n"
    "- 모든 의견을 정확히 한 쟁점에 넣고, 의견은 [id: n]의 n으로 가리킨다.\n"
    "- issue: 쟁점의 짧은 이름.\n"
    "- summary: 그 쟁점의 대표 의견과, 상반된 평가가 있으면 그것까지 담은 한두 문장 요약.\n"
    'JSON으로만 답한다: {"issues": [{"issue": "...", "summary": "...", "ids": [0, 3]}]}'
)


def group_messages(instruction: str, columns: list[str], key: tuple, group: pd.DataFrame) -> list[dict]:
    company, category = key
    body = "\n\n".join(f"[id: {i}]\n{render(row, columns)}" for i, row in group.iterrows())
    return [{"role": "system", "content": GROUP_SYSTEM},
            {"role": "user", "content": f"기업: {company}\n카테고리: {category}\n{plain(instruction)}\n\n의견:\n{body}"}]


class SemIssueGroup(Op):
    """Opinions -> the same rows plus issue_id, issue, issue_summary. One LLM call per (company, category).

    Opinions the model leaves out, and those of a failed call, keep issue_id -1 and issue "(미분류)".
    """

    def __init__(self, instruction: str = GROUP_INSTRUCTION):
        self.instruction = instruction

    def run(self, df: pd.DataFrame, ctx: Context) -> pd.DataFrame:
        columns = check_columns(self.instruction, df)
        groups = list(df.groupby(GROUP_KEYS))

        def group(item):
            key, rows = item
            return ctx.llm.parse(group_messages(self.instruction, columns, key, rows), Issues)

        # TODO(scale): a large company has hundreds of opinions per category; split a big group into
        # chunks that fit num_ctx, group each chunk, then merge issues with the same name.
        results = parallel(group, groups, ctx.workers)
        out = df.assign(issue_id=-1, issue="(미분류)", issue_summary="")
        issue_id = 0
        for (_, rows), result in zip(groups, results):
            for issue in (result.issues if result else []):
                ids = [i for i in issue.ids if i in rows.index]   # ignore ids the model made up
                out.loc[ids, "issue_id"] = issue_id
                out.loc[ids, "issue"] = issue.issue
                out.loc[ids, "issue_summary"] = issue.summary
                issue_id += 1
        return out
