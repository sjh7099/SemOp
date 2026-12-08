"""LLM and parallel, with a fake OpenAI client: no GPU, no Ollama."""
from types import SimpleNamespace

import httpx
import openai
import pytest
from pydantic import BaseModel

from semreview.llm import LLM, parallel


class Answer(BaseModel):
    ok: bool


class FakeCompletions:
    def __init__(self):
        self.requests = 0

    def parse(self, *, model, messages, response_format, **params):
        self.requests += 1
        message = SimpleNamespace(parsed=response_format(ok=True))
        return SimpleNamespace(usage=SimpleNamespace(prompt_tokens=10, completion_tokens=2),
                               choices=[SimpleNamespace(message=message)])


def test_cache_answers_a_repeated_request(tmp_path):
    completions = FakeCompletions()
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    messages = [{"role": "user", "content": "같은 요청"}]
    cache = str(tmp_path / "cache.db")

    llm = LLM(client=client, cache=cache)
    assert llm.parse(messages, Answer).ok
    assert llm.parse(messages, Answer).ok
    assert LLM(client=client, cache=cache).parse(messages, Answer).ok   # a later run reuses the file
    assert completions.requests == 1
    u = llm.usage
    assert u.requests == 1
    assert (u.calls, u.cache_hits, u.failures, u.prompt_tokens, u.completion_tokens) == (1, 1, 0, 10, 2)


def test_parallel_keeps_order_and_isolates_failures():
    def f(x):
        if x == 2:
            raise ValueError("one bad row")
        return x * 10

    assert parallel(f, [1, 2, 3], workers=2) == [10, None, 30]


def test_parallel_stops_when_the_server_is_down():
    def f(x):
        raise openai.APIConnectionError(request=httpx.Request("POST", "http://127.0.0.1:11434/v1"))

    with pytest.raises(openai.APIConnectionError):
        parallel(f, range(100))
