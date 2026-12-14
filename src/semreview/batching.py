"""SemAspectExtractBatch: SemAspectExtract with several reviews in one LLM request (micro-batching).

Micro-batching is not the same as parallel calls: `ctx.workers` requests still run at once, but
each request now carries `batch_size` reviews and the reply carries one result per review.

Prompt: the same category and sentiment rules as SemAspectExtract (SPLIT_RULES, JUDGE_RULES), with
each review labelled by a short key (R1, R2, ...) that the reply must copy. The schema lists the
batch's keys as an enum, so the model cannot invent a key; the code still checks the reply:

    key answered once                  -> accepted (an empty aspects list is a valid answer:
                                          "the review covers no category")
    key missing or answered twice      -> unresolved: resent (recovery request)
    key not in the batch               -> ignored and logged (cannot happen with the enum schema)
    request failed after its retry     -> the batch is split in half and each half resent
    (timeout, cut-off or invalid JSON, server error)

A review still unresolved alone in a request after `max_single_attempts` gets one row with the
category missing, as SemAspectExtract does for a failed call. Every request, including recovery
requests, counts in the usage and time of the step. The log of each batch is kept in `self.log`.
"""
from __future__ import annotations

import logging
from functools import lru_cache
from typing import Literal

import pandas as pd
from pydantic import BaseModel, create_model

from .core import Context, Op
from .data import ASPECT_COLUMNS, REVIEW_KEYS
from .llm import _fatal, parallel
from .semantic import JUDGE_RULES, SPLIT_RULES, Aspect, check_columns, one_per_category, plain, render

log = logging.getLogger("semreview")

BATCH_INSTRUCTION = "리뷰들({review_text})을 리뷰마다 따로 카테고리별로 나누고, 각 부분의 감정을 판단하라."
BATCH_SYSTEM = (
    "너는 기업 리뷰 분석기다. 리뷰 여러 건을 읽고, 리뷰마다 따로 카테고리별로 나눈 뒤 카테고리마다 감정을 판단한다.\n"
    "리뷰마다 [R1]처럼 review_key가 붙어 있다. 리뷰 하나에 결과 하나를 내고, review_key를 그대로 옮긴다. "
    "리뷰를 빠뜨리거나 합치지 않으며, 한 리뷰의 내용을 다른 리뷰의 결과에 넣지 않는다.\n"
    + SPLIT_RULES + JUDGE_RULES +
    'JSON으로만 답한다: {"reviews": [{"review_key": "R1", "aspects": [{"category": "...", '
    '"extracted_review_text": "...", "reason": "...", "sentiment": "...", "uncertain": false}]}]}'
)


def batch_keys(n: int) -> list[str]:
    return [f"R{i}" for i in range(1, n + 1)]


@lru_cache(maxsize=None)
def batch_schema(n: int) -> type[BaseModel]:
    """{"reviews": [{"review_key": "R1".."Rn", "aspects": [Aspect, ...]}, ...]}"""
    keys = tuple(batch_keys(n))
    review = create_model(f"ReviewAspects{n}", review_key=(Literal[keys], ...), aspects=(list[Aspect], ...))
    return create_model(f"BatchAspects{n}", reviews=(list[review], ...))


def batch_messages(instruction: str, columns: list[str], rows: list[pd.Series]) -> list[dict]:
    body = "\n\n".join(f"[{key}]\n{render(row, columns)}" for key, row in zip(batch_keys(len(rows)), rows))
    return [{"role": "system", "content": BATCH_SYSTEM},
            {"role": "user", "content": f"{plain(instruction)}\n\n{body}"}]


def match_reply(reply, n: int) -> tuple[dict[int, list], dict]:
    """Batch reply -> ({position: aspects} for keys answered exactly once, check counts)."""
    keys = batch_keys(n)
    seen: dict[str, list] = {}
    unexpected = 0
    for item in reply.reviews:
        if item.review_key in keys:
            seen.setdefault(item.review_key, []).append(item.aspects)
        else:
            unexpected += 1
    accepted = {i: seen[k][0] for i, k in enumerate(keys) if len(seen.get(k, [])) == 1}
    check = {"missing": sum(k not in seen for k in keys),
             "duplicated": sum(len(seen.get(k, [])) > 1 for k in keys),
             "unexpected": unexpected, "empty_aspects": sum(not a for a in accepted.values())}
    return accepted, check


class SemAspectExtractBatch(Op):
    """Like SemAspectExtract (output ASPECT_COLUMNS), with `batch_size` reviews per LLM request."""

    def __init__(self, batch_size: int, instruction: str = BATCH_INSTRUCTION, max_single_attempts: int = 2):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.batch_size = batch_size
        self.instruction = instruction
        self.max_single_attempts = max_single_attempts
        self.name = "SemAspectExtract"       # same step name as batch size 1, so the stages line up
        self.log: list[dict] = []

    def run(self, df: pd.DataFrame, ctx: Context) -> pd.DataFrame:
        reads = check_columns(self.instruction, df)
        reviews = list(df.iterrows())
        batches = [list(range(i, min(i + self.batch_size, len(reviews))))
                   for i in range(0, len(reviews), self.batch_size)]
        self.log = []

        def call(positions: list[int]):
            rows = [reviews[p][1] for p in positions]
            n_items = len(rows)
            return ctx.llm.parse(batch_messages(self.instruction, reads, rows), batch_schema(n_items),
                                 **({"n_items": n_items} if _takes_n_items(ctx.llm) else {}))

        def solve(batch_no: int, positions: list[int]) -> dict[int, list | None]:
            entry = {"batch": batch_no, "size": len(positions), "requests": 0, "failed_requests": 0,
                     "splits": 0, "missing": 0, "duplicated": 0, "unexpected": 0, "empty_aspects": 0,
                     "recovered": 0, "unresolved": 0}
            done: dict[int, list | None] = {}
            queue = [(positions, 1)]            # (reviews to send together, attempt for a single review)
            while queue:
                group, attempt = queue.pop(0)
                entry["requests"] += 1
                try:
                    reply = call(group)
                except Exception as e:          # noqa: BLE001
                    if _fatal(e):
                        raise
                    entry["failed_requests"] += 1
                    log.warning("batch %s (%d reviews) failed: %s", batch_no, len(group), type(e).__name__)
                    accepted, check = {}, None
                else:
                    accepted, check = match_reply(reply, len(group))
                    for name in ("missing", "duplicated", "unexpected", "empty_aspects"):
                        entry[name] += check[name]
                for i, aspects in accepted.items():
                    done[group[i]] = aspects
                if entry["requests"] > 1:                         # answered by a recovery request
                    entry["recovered"] += len(accepted)
                left = [p for i, p in enumerate(group) if i not in accepted]
                if not left:
                    continue
                if len(left) < len(group):
                    queue.append((left, 1))                       # resend only what is unresolved
                elif len(left) > 1:
                    half = len(left) // 2
                    entry["splits"] += 1
                    queue += [(left[:half], 1), (left[half:], 1)]
                elif attempt < self.max_single_attempts:
                    queue.append((left, attempt + 1))
                else:
                    done[left[0]] = None
                    entry["unresolved"] += 1
            self.log.append(entry)
            return done

        results = parallel(lambda item: solve(*item), list(enumerate(batches)), ctx.workers)
        answer: dict[int, list | None] = {}
        for batch, part in zip(batches, results):
            if part is None:                    # solve itself raised: count every review as failed
                part = dict.fromkeys(batch)
            answer.update(part)
        rows = []
        for p, (review_id, row) in enumerate(reviews):
            review = {"review_id": review_id, **{k: row[k] for k in REVIEW_KEYS[1:]}}
            aspects = answer.get(p)
            if aspects is None:
                rows.append({**review, "category": None})
            else:
                rows += [{**review, **aspect} for aspect in one_per_category(aspects)]
        self.log.sort(key=lambda e: e["batch"])
        return pd.DataFrame(rows, columns=ASPECT_COLUMNS)


def _takes_n_items(llm) -> bool:
    from .instrument import ExperimentLLM
    return isinstance(llm, ExperimentLLM)
