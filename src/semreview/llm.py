"""LLM calls for bulk processing: one model behind an OpenAI-compatible API (a local Ollama by
default), with a rate limit, a SQLite cache, and usage counting for the cost comparison.

Written for this project after the lab's toy engine, snusemo (reference only; not in this repository).
Unlike the lab's client, this wraps the SDK instead of subclassing it: operators call
llm.parse(messages, schema) and get an instance of the schema back.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass

import openai
from pydantic import BaseModel

log = logging.getLogger("semreview")

_host = os.environ.get("OLLAMA_HOST", "127.0.0.1:11434")      # scripts/slurm_run.sh sets a port per job
OLLAMA_BASE_URL = (_host if "://" in _host else f"http://{_host}") + "/v1"
DEFAULT_MODEL = "qwen3.5-9b-32k"                                 # qwen3.5:9b + num_ctx 32768 (scripts/Modelfile)
# Repeatable answers, thinking off. qwen3.5 ships with presence_penalty 1.5, which can push a second
# opinion away from a category or sentiment the reply already used, so it is turned off here.
DEFAULT_PARAMS = {"temperature": 0, "presence_penalty": 0, "reasoning_effort": "none"}


@dataclass
class Usage:
    calls: int = 0              # requests the model answered
    cache_hits: int = 0         # answered from the cache: no tokens
    failures: int = 0           # requests that gave no usable answer
    prompt_tokens: int = 0
    completion_tokens: int = 0
    requests: int = 0           # uncached client invocations, including failures

    def __sub__(self, other: Usage) -> Usage:
        a, b = asdict(self), asdict(other)
        return Usage(**{k: a[k] - b[k] for k in a})


class LLM:
    """One model. parse(messages, schema) returns an instance of the pydantic schema.

    params  extra arguments for every call (default: temperature 0, thinking off)
    rpm     requests per minute, for rate-limited APIs (None: no limit, as for a local Ollama)
    cache   SQLite file: an identical request (model, params, messages, schema) is answered from it
    client  an openai.OpenAI-like object; tests pass a fake one
    """

    def __init__(self, model: str = DEFAULT_MODEL, base_url: str = OLLAMA_BASE_URL, api_key: str = "ollama",
                 params: dict | None = None, rpm: float | None = None, cache: str | None = None, client=None):
        self.model = model
        self.params = dict(DEFAULT_PARAMS if params is None else params)
        self.client = client or openai.OpenAI(base_url=base_url, api_key=api_key)   # Ollama accepts any key
        self.usage = Usage()
        self._interval = 60.0 / rpm if rpm else 0.0
        self._next_slot = 0.0
        self._lock = threading.Lock()
        self._cache = None
        if cache:
            self._cache = sqlite3.connect(cache, check_same_thread=False)
            self._cache.execute("CREATE TABLE IF NOT EXISTS c (k TEXT PRIMARY KEY, v TEXT)")

    def parse(self, messages: list[dict], schema: type[BaseModel]) -> BaseModel:
        key = self._key(messages, schema) if self._cache is not None else None
        if key:
            with self._lock:
                row = self._cache.execute("SELECT v FROM c WHERE k=?", (key,)).fetchone()
            if row:
                self._count(cache_hits=1)
                return schema.model_validate_json(row[0])
        self._wait_for_slot()
        self._count(requests=1)
        try:
            response = self.client.chat.completions.parse(
                model=self.model, messages=messages, response_format=schema, **self.params)
        except Exception:
            self._count(failures=1)
            raise
        u = response.usage
        self._count(calls=1, prompt_tokens=u.prompt_tokens if u else 0,
                    completion_tokens=u.completion_tokens if u else 0)
        parsed = response.choices[0].message.parsed
        if parsed is None:          # e.g. a refusal: the model answered, but not in the schema
            self._count(failures=1)
            raise ValueError("the reply does not match the schema")
        if key:
            with self._lock:
                self._cache.execute("INSERT OR REPLACE INTO c VALUES (?, ?)", (key, parsed.model_dump_json()))
                self._cache.commit()
        return parsed

    def _key(self, messages: list[dict], schema: type[BaseModel]) -> str:
        raw = json.dumps([self.model, self.params, messages, schema.model_json_schema()],
                         sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(raw.encode()).hexdigest()

    def _wait_for_slot(self):
        """Start requests at least 60/rpm seconds apart, across threads."""
        with self._lock:
            now = time.monotonic()
            slot = max(now, self._next_slot)
            self._next_slot = slot + self._interval
        if slot > now:
            time.sleep(slot - now)

    def _count(self, **deltas):
        with self._lock:
            for name, delta in deltas.items():
                setattr(self.usage, name, getattr(self.usage, name) + delta)


def _fatal(e: Exception) -> bool:
    """Errors that would repeat for every item: stop the operator instead of failing row by row."""
    if isinstance(e, openai.APIStatusError):
        return e.status_code in (401, 402, 403, 404)   # bad key, no credit, no permission, unknown model
    # the server is down or unreachable; a timeout on one slow request is not fatal
    return isinstance(e, openai.APIConnectionError) and not isinstance(e, openai.APITimeoutError)


def parallel(fn, items, workers: int = 4) -> list:
    """[fn(x) for x in items], `workers` at a time, in order. A failed item gives None (with a
    warning); a fatal error cancels the items not started yet and is raised."""
    def one(item):
        try:
            return fn(item)
        except Exception as e:
            if _fatal(e):
                raise
            log.warning("call failed (%s): %s", type(e).__name__, str(e)[:300])
            return None

    pool = ThreadPoolExecutor(workers)
    try:
        return list(pool.map(one, items))
    finally:
        pool.shutdown(cancel_futures=True)
