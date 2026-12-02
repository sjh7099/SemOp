"""The whole pipeline with a fake LLM that answers from fixed rules: no GPU, no Ollama."""
import re
from types import SimpleNamespace

import pandas as pd
import pytest

from semreview import LLM, Context, KeywordAspectExtract, build_pipeline, by_period, load_reviews, score
from semreview.ops import AGG_COLUMNS
from semreview.semantic import Extraction, Issue, Issues, Opinion

CSV = pd.DataFrame({
    "company_name": ["A사", "A사", "A사", "A사", "B사"],
    "department": ["개발", "영업", "개발", "개발", "인사"],
    "status": ["현직원", "전직원", "현직원", "현직원", "현직원"],
    "date": ["2024-03-01", "2024-05-10", "2023-11-20", "2024-03-01", "2024-01-15"],
    "summary": ["야근이 많다", "칼퇴 가능", "FAIL: 이 리뷰는 호출이 실패한다", "야근이 많다", "무난"],
    "pros": ["동료가 좋다", "칼퇴 보장, 분위기 좋음", "", "동료가 좋다", "연봉"],
    "cons": ["야근이 잦음", "연봉이 낮음", "", "야근이 잦음", ""],
    "advice": ["", "", "", "", ""],
    "rating": [3, 4, 2, 3, 3],
})   # row 3 repeats row 0

# (word in the review, category, sentiment) the fake model "finds"
RULES = [("야근", "워라밸", "부정"), ("칼퇴", "워라밸", "긍정"), ("분위기", "조직문화", "긍정"),
         ("연봉이 낮", "보상·복지", "부정")]


class FakeCompletions:
    def parse(self, *, model, messages, response_format, **params):
        text = messages[-1]["content"]
        if response_format is Extraction:
            if "FAIL" in text:
                raise RuntimeError("model error")
            parsed = Extraction(opinions=[Opinion(category=c, opinion=w, sentiment=s, evidence=w, uncertain=False)
                                          for w, c, s in RULES if w in text])
        else:   # Issues: every opinion in the prompt goes to one issue
            ids = [int(i) for i in re.findall(r"\[id: (\d+)\]", text)]
            parsed = Issues(issues=[Issue(issue="근무 시간", summary="야근이 잦다는 의견과 칼퇴가 된다는 의견이 갈린다", ids=ids)])
        return SimpleNamespace(usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20),
                               choices=[SimpleNamespace(message=SimpleNamespace(parsed=parsed))])


@pytest.fixture
def reviews(tmp_path):
    path = tmp_path / "company_reviews.csv"
    CSV.to_csv(path, index=False)
    return load_reviews(path)


@pytest.fixture
def ctx():
    return Context(llm=LLM(client=SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))), workers=2)


def test_load_reviews_dedups_and_keeps_row_ids(reviews):
    assert reviews.index.name == "review_id"
    assert list(reviews.index) == [0, 1, 2, 4]          # row 3 was a duplicate of row 0


def test_by_period(reviews):
    assert list(by_period(since="2024-01-01")(reviews).index) == [0, 1, 4]
    assert list(by_period(until="2023-12-31")(reviews).index) == [2]


def test_pipeline(reviews, ctx):
    result = build_pipeline(["A사"], ["워라밸"]).run(reviews, ctx)
    trace = result.summary()
    assert list(trace["step"]) == ["by_company", "by_period", "SemAspectExtract", "by_categories",
                                   "SemIssueGroup", "aggregate"]
    assert list(trace["out"]) == [3, 3, 5, 2, 2, 1]
    assert list(trace["calls"]) == [0, 0, 2, 0, 1, 0]
    assert list(trace["failures"]) == [0, 0, 1, 0, 0, 0]

    extracted = result.steps[2].output
    failed = extracted[extracted["category"].isna()]
    assert list(failed["review_id"]) == [2]             # a failed call is a row, not "no opinion"

    answer = result.output
    assert list(answer.columns) == AGG_COLUMNS
    row = answer.iloc[0]
    assert (row["issue"], row["n_reviews"], row["n_pos"], row["n_neg"], row["pos_ratio"]) == ("근무 시간", 2, 1, 1, 0.5)

    labels = pd.DataFrame({"review_id": [0, 1, 1, 1, 2],
                           "category": ["워라밸", "워라밸", "조직문화", "보상·복지", "워라밸"],
                           "sentiment": ["부정", "긍정", "긍정", "부정", "부정"]})
    s = score(extracted, labels)
    assert (s["reviews"], s["failed_reviews"]) == (3, 1)
    assert s["category"]["precision"] == 1.0 and s["category"]["recall"] == 0.8


def test_baseline_is_a_drop_in_extractor(reviews, ctx):
    result = build_pipeline(["A사"], ["워라밸"], extractor=KeywordAspectExtract()).run(reviews, ctx)
    extracted = result.steps[2].output
    assert result.summary()["calls"][2] == 0
    assert set(extracted[["review_id", "category", "sentiment"]].itertuples(index=False, name=None)) == {
        (0, "조직문화", "긍정"), (0, "워라밸", "부정"),
        (1, "워라밸", "긍정"), (1, "조직문화", "긍정"), (1, "보상·복지", "부정")}
    assert list(result.output["n_reviews"]) == [2]
