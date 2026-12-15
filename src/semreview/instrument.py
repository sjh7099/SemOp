"""Per-request measurement for the optimization experiments, on top of semreview.LLM.

Two transports, one request:

api="openai"  POST /v1/chat/completions, exactly the body LLM.parse sends through the OpenAI SDK
              (`chat.completions.parse` turns the pydantic schema into this strict json_schema
              response_format). A non-streaming reply has usage but no server timings.
api="ollama"  POST /api/chat with what Ollama's OpenAI layer (openai.FromChatRequest, v0.40.21) makes of
              that body: the same messages, format = the same strict JSON schema, options = temperature
              and presence_penalty, think = false for reasoning_effort "none", stream = false. Its reply
              adds total_duration, load_duration, prompt_eval_count/duration, eval_count/duration.

Each request is logged with: pipeline stage, schema, items in the request, attempt, client latency
(wall clock of the HTTP request), tokens, finish/done reason, error type and, with api="ollama", the
server timings. A failed attempt keeps whatever tokens its reply reported. Transient errors (timeouts,
server errors, replies that are cut off or do not match the schema) are retried `max_retries` times;
every attempt counts in requests, tokens and time.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import httpx
import openai
from openai.lib._parsing._completions import type_to_response_format_param
from pydantic import BaseModel, ValidationError

from .core import Context, Op
from .llm import LLM, _fatal


class TruncatedReply(ValueError):
    """finish_reason == "length": the reply hit num_predict or the context limit."""


class SchemaMismatch(ValueError):
    """The reply is not JSON of the requested schema."""


@dataclass
class _Reply:
    parsed: BaseModel


def _get(obj, name, default=None):
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    value = getattr(obj, name, None)
    if value is None:
        extra = getattr(obj, "model_extra", None) or {}
        value = extra.get(name, default)
    return default if value is None else value


class ExperimentLLM(LLM):
    """LLM without a cache that retries transient failures and logs every request."""

    def __init__(self, *args, max_retries: int = 1, api: str = "openai", native_url: str | None = None,
                 timeout: float = 900.0, http=None, **kwargs):
        if kwargs.get("cache"):
            raise ValueError("experiments run without the response cache")
        if api not in ("openai", "ollama"):
            raise ValueError("api must be 'openai' or 'ollama'")
        if api == "ollama":
            kwargs.setdefault("client", object())          # the OpenAI client is not used
        super().__init__(*args, **kwargs)
        self.api = api
        self.native_url = native_url
        self.http = http or (httpx.Client(timeout=timeout) if api == "ollama" else None)
        self.max_retries = max_retries
        self.stage = "unstaged"
        self.records: list[dict] = []
        self._t0 = time.perf_counter()
        self._seq = 0

    # ------------------------------------------------------------------ one HTTP request
    def _request(self, messages, schema) -> dict:
        """One HTTP request -> {content, finish_reason, prompt_tokens, completion_tokens, ...}."""
        response_format = type_to_response_format_param(schema)
        if self.api == "openai":
            reply = self.client.chat.completions.create(model=self.model, messages=messages,
                                                        response_format=response_format, **self.params)
            usage = _get(reply, "usage")
            timings = _get(reply, "timings")
            choice = reply.choices[0] if reply.choices else None
            return {"content": choice.message.content if choice else None,
                    "finish_reason": choice.finish_reason if choice else None,
                    "prompt_tokens": _get(usage, "prompt_tokens", 0),
                    "completion_tokens": _get(usage, "completion_tokens", 0),
                    "cached_tokens": _get(_get(usage, "prompt_tokens_details"), "cached_tokens"),
                    "prompt_eval_count": _get(timings, "prompt_n"), "prompt_eval_ms": _get(timings, "prompt_ms"),
                    "eval_count": _get(timings, "predicted_n"), "eval_ms": _get(timings, "predicted_ms")}
        return self._native(native_body(self.model, messages, response_format, self.params))

    def _native(self, body: dict) -> dict:
        try:
            response = self.http.post(f"{self.native_url.rstrip('/')}/api/chat", json=body)
        except httpx.TimeoutException as e:
            raise openai.APITimeoutError(request=e.request) from e
        except httpx.TransportError as e:
            raise openai.APIConnectionError(request=e.request) from e
        if response.status_code != 200:
            cls = openai.BadRequestError if response.status_code == 400 else openai.APIStatusError
            raise cls(f"{response.status_code}: {response.text[:300]}", response=response,
                                        body=None)
        r = response.json()
        ms = lambda key: r[key] / 1e6 if r.get(key) is not None else None
        return {"content": (r.get("message") or {}).get("content"), "finish_reason": r.get("done_reason"),
                "prompt_tokens": r.get("prompt_eval_count", 0) or 0, "completion_tokens": r.get("eval_count", 0) or 0,
                "cached_tokens": r.get("prompt_eval_cached_count"),
                "prompt_eval_count": r.get("prompt_eval_count"), "prompt_eval_ms": ms("prompt_eval_duration"),
                "eval_count": r.get("eval_count"), "eval_ms": ms("eval_duration"),
                "total_ms": ms("total_duration"), "load_ms": ms("load_duration")}

    def _record(self, **fields):
        with self._lock:
            self._seq += 1
            self.records.append({"seq": self._seq, "stage": self.stage, **fields})

    def parse(self, messages: list[dict], schema: type[BaseModel], *, n_items: int = 1) -> BaseModel:
        last = None
        for attempt in range(1, self.max_retries + 2):
            self._wait_for_slot()
            self._count(requests=1)
            start = time.perf_counter()
            reply = None
            error = None
            try:
                reply = self._request(messages, schema)
                if reply["finish_reason"] == "length":
                    raise TruncatedReply("the reply was cut off (finish_reason=length)")
                try:
                    parsed = schema.model_validate_json(reply["content"] or "")
                except ValidationError as e:
                    raise SchemaMismatch(str(e)[:300]) from e
            except Exception as e:      # noqa: BLE001 - logged, then retried or raised
                error = e
            end = time.perf_counter()
            info = reply or {}
            prompt_tokens = info.get("prompt_tokens", 0)
            completion_tokens = info.get("completion_tokens", 0)
            self._record(
                schema=schema.__name__, n_items=n_items, attempt=attempt,
                start=start - self._t0, end=end - self._t0, latency=end - start,
                ok=error is None, error=type(error).__name__ if error else None,
                finish_reason=info.get("finish_reason"),
                prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
                cached_tokens=info.get("cached_tokens"),
                prompt_eval_count=info.get("prompt_eval_count"), prompt_eval_ms=info.get("prompt_eval_ms"),
                eval_count=info.get("eval_count"), eval_ms=info.get("eval_ms"),
                server_total_ms=info.get("total_ms"), load_ms=info.get("load_ms"),
            )
            if reply is not None:
                self._count(calls=1, prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)
            if error is None:
                return parsed
            self._count(failures=1)
            last = error
            if _fatal(error) or isinstance(error, openai.BadRequestError):
                raise error             # would repeat on a retry (e.g. the prompt exceeds the context)
        raise last

    # ------------------------------------------------------------------ helpers for the runner
    def mark(self) -> int:
        """Index into records; records[mark:] are the requests made after this call."""
        with self._lock:
            return len(self.records)


def native_body(model: str, messages: list[dict], response_format: dict, params: dict) -> dict:
    """The /api/chat body Ollama's OpenAI layer builds from a chat.completions request (v0.40.21)."""
    params = dict(params)
    effort = params.pop("reasoning_effort", None)
    body = {"model": model, "messages": messages, "format": response_format["json_schema"]["schema"],
            "options": params, "stream": False}
    if effort == "none":
        body["think"] = False
    elif effort:
        body["think"] = effort
    return body


def make_llm(api: str, model: str, base_url: str, timeout: float = 900.0, max_retries: int = 1) -> ExperimentLLM:
    """base_url is the OpenAI-compatible URL (http://host:port/v1); the native API is at its host."""
    root = base_url.rstrip("/").removesuffix("/v1")
    if api == "ollama":
        return ExperimentLLM(model=model, api="ollama", native_url=root, timeout=timeout, max_retries=max_retries)
    client = openai.OpenAI(base_url=base_url, api_key="ollama", timeout=timeout, max_retries=0)
    return ExperimentLLM(model=model, api="openai", client=client, max_retries=max_retries)


class Staged(Op):
    """Run an op with ctx.llm.stage set to its name, so each logged request knows its pipeline step."""

    def __init__(self, op: Op):
        self.op = op
        self.name = op.label

    def run(self, df, ctx: Context):
        if hasattr(ctx.llm, "stage"):
            ctx.llm.stage = self.name
        return self.op.run(df, ctx)
