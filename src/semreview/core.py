"""Pipeline engine: Context, Op, Pipeline, and the per-step trace. A table is a pandas DataFrame.

Written for this project after the lab's toy engine, snusemo (reference only; not in this repository).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import Any

import pandas as pd


@dataclass
class Context:
    """What operators may use: the LLM (a semreview.LLM) and how many LLM calls may run at once."""
    llm: Any = None
    workers: int = 4


class Op:
    """A pipeline step: DataFrame in, DataFrame out."""
    name: str | None = None

    def run(self, df: pd.DataFrame, ctx: Context) -> pd.DataFrame:
        raise NotImplementedError

    @property
    def label(self) -> str:
        return self.name or type(self).__name__


@dataclass
class Step:
    name: str
    n_in: int
    n_out: int
    seconds: float
    usage: Any                # this step's Usage; None when the context has no LLM
    output: pd.DataFrame


@dataclass
class Result:
    steps: list[Step]

    @property
    def output(self) -> pd.DataFrame:
        return self.steps[-1].output

    def summary(self, *, round_seconds: bool = True) -> pd.DataFrame:
        """One row per step: rows in and out, seconds, and LLM cost (like EXPLAIN ANALYZE)."""
        cost = ["calls", "cache_hits", "failures", "prompt_tokens", "completion_tokens", "requests"]
        return pd.DataFrame([
            {"step": s.name, "in": s.n_in, "out": s.n_out,
             "sec": round(s.seconds, 2) if round_seconds else s.seconds,
             **{c: getattr(s.usage, c, 0) for c in cost}}
            for s in self.steps
        ])


class Pipeline:
    def __init__(self, ops: list[Op]):
        self.ops = ops

    def run(self, df: pd.DataFrame, ctx: Context) -> Result:
        """Run each op on the previous op's output, recording a Step for each."""
        counter = getattr(ctx.llm, "usage", None)
        steps = []
        for op in self.ops:
            before = replace(counter) if counter is not None else None   # a copy: the counter keeps changing
            start = time.perf_counter()
            out = op.run(df, ctx)
            seconds = time.perf_counter() - start
            usage = counter - before if counter is not None else None
            steps.append(Step(op.label, len(df), len(out), seconds, usage, out))
            df = out
        return Result(steps)
