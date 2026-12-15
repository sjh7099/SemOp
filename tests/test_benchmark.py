"""Benchmark validation and pooled scoring, including failed model requests."""
import json
from types import SimpleNamespace

import pandas as pd
import pytest

from semreview import LLM
from semreview.benchmark import prepare_inputs, run_joint_benchmark
from semreview.data import CATEGORIES
from semreview.semantic import Aspect, Aspects, CategorySummary


@pytest.fixture
def benchmark_data(tmp_path):
    rows = []
    for rid, company, text, sentiment in [
        ("a1", "A", "칼퇴 가능", "긍정"),
        ("a2", "A", "FAIL 야근 없음", "긍정"),
        ("b1", "B", "휴가 가능", "긍정"),
        ("b2", "B", "미라벨 리뷰", "미완료"),
    ]:
        rows.append({"review_id": rid, "company_id": company, "company_name": company,
                     "date": "2025-01", "review_text": text, "review_category": "워라밸",
                     **dict.fromkeys(CATEGORIES, "None"), "워라밸": sentiment})
    path = tmp_path / "reviews.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_incomplete_labels_require_explicit_policy(benchmark_data):
    with pytest.raises(ValueError, match="incomplete labels"):
        prepare_inputs(benchmark_data)
    reviews, labels, audit = prepare_inputs(benchmark_data, "complete-only")
    assert reviews.index.tolist() == ["a1", "a2", "b1"]
    assert labels.index.equals(reviews.index)
    assert audit["source_reviews"] == 4
    assert audit["evaluated_companies"] == 2
    assert audit["excluded_incomplete_reviews"] == 1
    assert not set(CATEGORIES) & set(reviews.columns)  # no labels sent to LLM


def test_blank_mentioned_sentiment_is_also_incomplete(benchmark_data):
    frame = pd.read_csv(benchmark_data)
    frame.loc[0, "워라밸"] = None
    frame.to_csv(benchmark_data, index=False)
    _, _, audit = prepare_inputs(benchmark_data, "complete-only")
    assert audit["incomplete_reviews"] == 2
    frame.loc[0, "워라밸"] = "긍적"
    frame.to_csv(benchmark_data, index=False)
    with pytest.raises(ValueError, match="unknown sentiment"):
        prepare_inputs(benchmark_data, "complete-only")


def test_joint_benchmark_pools_companies_counts_failures_and_excludes_warmup(benchmark_data, tmp_path):
    def parse(*, messages, response_format, **kwargs):
        body = messages[-1]["content"]
        assert "review_category" not in body and "미완료" not in body
        if response_format is Aspects:
            if "FAIL" in body:
                raise RuntimeError("failed review")
            text = "칼퇴 가능" if "칼퇴 가능" in body else "휴가 가능"
            result = Aspects(aspects=[Aspect(category="워라밸", extracted_review_text=text,
                                            sentiment="긍정" if "칼퇴" in body else "부정",
                                            reason="근거", uncertain=False)])
        else:
            assert response_format is CategorySummary
            result = CategorySummary(summary=["리뷰 요약"], controversies=[])
        return SimpleNamespace(usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
                               choices=[SimpleNamespace(message=SimpleNamespace(parsed=result))])

    llm = LLM(client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(parse=parse))))
    out = tmp_path / "joint"
    summary = run_joint_benchmark(benchmark_data, out, llm, workers=1, label_policy="complete-only")
    overall = summary["evaluation"]["overall"]
    # A has two reviews, B has one. Pooling yields 2/3 recall, not company-average 3/4.
    assert overall["category_micro"]["recall"] == pytest.approx(2 / 3)
    # One wrong sentiment and one failed call: 1 correct triple / 3 true triples.
    assert overall["joint_micro"]["precision"] == 0.5
    assert overall["joint_micro"]["recall"] == pytest.approx(1 / 3)
    assert overall["joint_micro"]["f1"] == pytest.approx(0.4)
    assert overall["sentiment_evaluated_pairs"] == 2
    assert summary["status"] == "completed_with_failures"
    assert summary["performance"]["failed_extraction_reviews"] == 1
    assert summary["performance"]["extraction_usage"]["requests"] == 3
    assert summary["warmup"]["requests"] == 1
    assert summary["run"]["requests"] == 5  # 3 reviews + 2 company summaries
    assert llm.usage.requests == 6  # including separately reported warmup
    assert summary["run"]["sec"] >= sum(step["sec"] for step in summary["steps"])
    saved = json.loads((out / "summary.json").read_text())
    assert saved == summary
    records = [json.loads(line) for line in (out / "Summary.jsonl").read_text().splitlines()]
    assert records[0] == saved["run"] and records[-1] == saved["evaluation"]
    with pytest.raises(ValueError, match="not empty"):
        run_joint_benchmark(benchmark_data, out, llm, label_policy="complete-only")


def test_benchmark_refuses_cached_timings(benchmark_data, tmp_path):
    llm = LLM(cache=str(tmp_path / "cache.db"))
    with pytest.raises(ValueError, match="disabled response cache"):
        run_joint_benchmark(benchmark_data, tmp_path / "out", llm, label_policy="complete-only")
