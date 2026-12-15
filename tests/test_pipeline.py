"""The whole pipeline with a fake LLM that answers from fixed rules: no GPU, no Ollama."""
import json
import re
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

import semreview
from semreview import (LLM, Context, SemIssueGroup, SemSentiment, aggregate, build_pipeline, by_categories, by_company, by_period, category_labels,
                       load_labels, load_reviews, score, sentiment_labels)
from semreview.data import ASPECT_COLUMNS, review_sentiment
from semreview.evaluate import LABEL_COLUMNS
from semreview.ops import AGG_COLUMNS
from semreview.semantic import (Aspect, Aspects, CategorySummary, CategoryText, CategoryTexts, Controversy,
                                InterviewSummary, Judgment, controversy_text)


def text(summary, pros, cons, advice=""):
    """A review_text in the crawled format."""
    return f"[요약]\n{summary}\n\n[장점]\n{pros}\n\n[단점]\n{cons}\n\n[경영진에게 바라는 점]\n{advice}"


CSV = pd.DataFrame({
    "company_id": ["c_a", "c_a", "c_a", "c_a", "c_b"],
    "company_name": ["A(주)", "A(주)", "A(주)", "A(주)", "(주)B"],
    "review_id": ["r0", "r1", "r2", "r3", "r4"],
    "review_text": [text("야근이 많다", "동료가 좋다", "야근이 잦음"),
                    text("칼퇴 가능", "칼퇴 보장, 분위기 좋음", "연봉이 낮음, 주말 출근 있음"),
                    text("FAIL: 이 리뷰는 호출이 실패한다", "", ""),
                    text("야근이 많다", "동료가 좋다", "야근이 잦음"),        # r3 repeats r0
                    text("무난", "연봉", "")],
    "review_category": ["워라밸; 조직문화", "워라밸; 조직문화; 보상·복지", "워라밸", "워라밸; 조직문화", "보상·복지"],
    "date": ["2024-03", "2024-05", "2023-11", "2024-03", "2024-01"],
    # human sentiment per category (labels); None = the review does not cover it
    "보상·복지": [None, "부정", None, None, "중립"],
    "워라밸": ["부정", "혼합", "부정", "부정", None],
    "성장·승진": [None] * 5,
    "조직문화": ["긍정", "중립", None, "긍정", None],
    "경영진·경영방향": [None] * 5,
})

# (word in the text, category, sentiment, uncertain) the fake model "finds"
RULES = [("야근", "워라밸", "부정", False), ("칼퇴", "워라밸", "긍정", False), ("주말 출근", "워라밸", "부정", False),
         ("분위기", "조직문화", "긍정", True), ("연봉이 낮", "보상·복지", "부정", False)]


SUMMARY_POINTS = ["야근이 잦다는 의견이 있다.", "칼퇴가 된다는 의견이 있다."]
SUMMARY = "- 야근이 잦다는 의견이 있다.\n- 칼퇴가 된다는 의견이 있다."
CONTROVERSY = '야근: 긍정 "칼퇴가 된다" vs 부정 "야근이 잦다"'
INTERVIEW_POINT = "경력과 프로젝트에 대한 질문이 있다."


def found(text):
    return [rule for rule in RULES if rule[0] in text]


class FakeCompletions:
    def parse(self, *, model, messages, response_format, **params):
        text = messages[-1]["content"]
        assert "review_category" not in text and "; " not in text      # the labels never reach the LLM
        if "FAIL" in text:
            raise RuntimeError("model error")
        if response_format is Aspects:              # SemAspectExtract: everything at once
            parsed = Aspects(aspects=[Aspect(category=c, extracted_review_text=w, reason=w, sentiment=s, uncertain=u)
                                      for w, c, s, u in found(text)])
        elif response_format is CategoryTexts:      # SemExtractCategory: no sentiment
            parsed = CategoryTexts(aspects=[CategoryText(category=c, extracted_review_text=w) for w, c, _, _ in found(text)])
        elif response_format is Judgment:           # SemSentiment: sees only the category and its text
            hits = found(text)
            parsed = Judgment(reason=" / ".join(w for w, *_ in hits), sentiment=review_sentiment(s for _, _, s, _ in hits),
                              uncertain=any(u for *_, u in hits))
        elif response_format is InterviewSummary:
            parsed = InterviewSummary(summary=[INTERVIEW_POINT])
        else:                                       # SemIssueGroup: a controversy when the rows disagree
            positive = re.search(r"sentiment: (긍정|혼합)", text)
            negative = re.search(r"sentiment: (부정|혼합)", text)
            parsed = CategorySummary(summary=SUMMARY_POINTS, controversies=[
                Controversy(topic="야근", positive="칼퇴가 된다", negative="야근이 잦다")] if positive and negative else [])
        return SimpleNamespace(usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20),
                               choices=[SimpleNamespace(message=SimpleNamespace(parsed=parsed))])


@pytest.fixture
def csv_path(tmp_path):
    path = tmp_path / "company_reviews.csv"
    CSV.to_csv(path, index=False)
    return path


@pytest.fixture
def reviews(csv_path):
    return load_reviews(csv_path)


@pytest.fixture
def labels(csv_path):
    return load_labels(csv_path)


@pytest.fixture
def ctx():
    return Context(llm=LLM(client=SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))), workers=2)


def before_grouping(result):
    """The aspect table SemIssueGroup gets (after by_categories): the same columns with every extractor."""
    names = [step.name for step in result.steps]
    return result.steps[names.index("SemIssueGroup") - 1].output


def test_load_reviews(reviews, tmp_path):
    assert reviews.index.name == "review_id"
    assert not set(LABEL_COLUMNS) & set(reviews.columns)              # the pipeline never sees the labels
    assert list(reviews.index) == ["r0", "r1", "r2", "r4"]          # r3 was a duplicate of r0
    assert reviews.loc["r1", ["summary", "pros", "cons", "advice"]].tolist() == [
        "칼퇴 가능", "칼퇴 보장, 분위기 좋음", "연봉이 낮음, 주말 출근 있음", ""]

    clash = CSV.assign(review_id=["r0", "r1", "r2", "r3", "r1"])     # one id, two different texts
    clash.to_csv(tmp_path / "clash.csv", index=False)
    with pytest.raises(ValueError):
        load_reviews(tmp_path / "clash.csv")


def test_by_company(reviews):
    for name in ["A", "A(주)", "(주)A", "㈜ A", "주식회사 A"]:
        assert list(by_company([name])(reviews).index) == ["r0", "r1", "r2"]
    assert list(by_company(["B"])(reviews).index) == ["r4"]              # stored as "(주)B"
    assert len(by_company(None)(reviews)) == len(reviews)                  # no names: every company
    with pytest.raises(ValueError):
        by_company(["C"])(reviews)                                       # no such company: an error, not an empty answer


def test_by_period(reviews):
    assert list(by_period(since="2024-01")(reviews).index) == ["r0", "r1", "r4"]
    assert list(by_period(until="2023-12")(reviews).index) == ["r2"]
    assert list(by_period("2024", "2024")(reviews).index) == ["r0", "r1", "r4"]       # a year is the whole year
    assert list(by_period("2024-03-15", "2024-05")(reviews).index) == ["r0", "r1"]    # dates are months


def test_by_categories():
    rows = pd.DataFrame({"category": ["워라밸", "조직문화", None, "워라밸"]})     # None: a review whose call failed
    assert list(by_categories(["워라밸"])(rows).index) == [0, 3]
    for wrong in (["워라벨"], "워라밸"):                                         # a typo; a string, not a list
        with pytest.raises(ValueError):
            build_pipeline(["A"], wrong)                                       # raised before any LLM call


def test_labels(labels):
    rows = category_labels(labels.loc[["r1"]])
    assert set(rows.itertuples(index=False, name=None)) == {("r1", "워라밸"), ("r1", "조직문화"), ("r1", "보상·복지")}
    with pytest.raises(ValueError):
        category_labels(labels.assign(review_category="워라벨"))       # a typo in the labels

    rows = sentiment_labels(labels.loc[["r1", "r4"]])
    assert set(rows.itertuples(index=False, name=None)) == {("r1", "보상·복지", "부정"), ("r1", "워라밸", "혼합"),
                                                            ("r1", "조직문화", "혼합"), ("r4", "보상·복지", "혼합")}  # 중립 = 혼합
    with pytest.raises(ValueError):
        sentiment_labels(labels.assign(워라밸="긍적"))

    assert [review_sentiment(s) for s in (["긍정", "긍정"], ["부정"], ["긍정", "부정"], ["긍정", "혼합"])] == ["긍정", "부정", "혼합", "혼합"]


def test_pipeline(reviews, labels, ctx):
    result = build_pipeline(["A"], ["워라밸"]).run(reviews, ctx)
    trace = result.summary()
    assert list(trace["step"]) == ["by_company", "by_period", "SemAspectExtract", "by_categories",
                                   "SemIssueGroup", "aggregate"]
    # r0 -> 워라밸; r1 -> 워라밸, 조직문화, 보상·복지; r2 failed -> 1 row without a category
    assert list(trace["out"]) == [3, 3, 5, 2, 1, 1]
    assert list(trace["requests"]) == [0, 0, 3, 0, 1, 0]
    assert list(trace["calls"]) == [0, 0, 2, 0, 1, 0]
    assert list(trace["failures"]) == [0, 0, 1, 0, 0, 0]

    extracted = result.steps[2].output
    assert list(extracted.columns) == ASPECT_COLUMNS
    assert extracted.loc[extracted["category"].isna(), "review_id"].tolist() == ["r2"]   # a failure is a row
    r1 = extracted[(extracted["review_id"] == "r1") & (extracted["category"] == "워라밸")].iloc[0]
    # 칼퇴 (긍정) and 주말 출근 (부정) came as two pieces of one category: one row, 혼합
    assert (r1["extracted_review_text"], r1["sentiment"], r1["reason"]) == ("칼퇴 / 주말 출근", "혼합", "칼퇴 / 주말 출근")
    assert (r1["company_id"], r1["review_text"]) == ("c_a", reviews.loc["r1", "review_text"])

    answer = result.output                              # one row per (company, category)
    assert list(answer.columns) == AGG_COLUMNS
    row = answer.iloc[0]
    # r0 부정, r1 혼합 (칼퇴 / 주말 출근), so pos_ratio = 0 / 2
    assert (row["company_name"], row["category"], row["n_reviews"], row["n_pos"], row["n_neg"], row["n_neu"],
            row["n_uncertain"], row["pos_ratio"]) == ("A(주)", "워라밸", 2, 0, 1, 1, 0, 0.0)
    assert (row["summary"], row["controversy"]) == (SUMMARY, CONTROVERSY)

    # all categories of the 3 reviews read: labels r0 2, r1 3, r2 1 (failed) = 6; found 4, all right
    s = score(extracted, labels.loc[["r0", "r1", "r2"]])
    cat = s["category"]
    assert list(cat.index) == ["보상·복지", "워라밸", "조직문화", "micro avg", "macro avg"]
    assert tuple(cat.loc["워라밸"]) == (1.0, pytest.approx(2 / 3), pytest.approx(0.8), 3)   # r2 failed
    assert tuple(cat.loc["조직문화"]) == (1.0, 0.5, pytest.approx(2 / 3), 2)                # r0's was missed
    assert (cat.loc["micro avg", "precision"], cat.loc["micro avg", "recall"]) == (1.0, pytest.approx(4 / 6))
    assert s["verbatim"] == 1.0
    # sentiments of the 4 pairs found and labeled: right on 3 (r1 조직문화 is labeled 중립 = 혼합, the model said 긍정)
    sent = s["sentiment"]
    assert (sent.loc["accuracy", "f1"], sent.loc["accuracy", "support"]) == (0.75, 4)
    assert tuple(sent.loc["부정"]) == (1.0, 1.0, 1.0, 2) and tuple(sent.loc["긍정"]) == (0.0, 0.0, 0.0, 0)
    assert s["confusion"].loc["혼합", "긍정"] == 1
    by_category = s["sentiment_by_category"]                  # all 5 categories; no pairs: n 0, accuracy NaN
    assert by_category["n"].tolist() == [1, 2, 0, 1, 0]
    assert by_category["accuracy"].dropna().to_dict() == {"보상·복지": 1.0, "워라밸": 1.0, "조직문화": 0.0}

    # what run_query scores: the table SemIssueGroup gets, on the requested categories only
    s = score(before_grouping(result), labels.loc[["r0", "r1", "r2"]], ["워라밸"])
    assert list(s["category"].index) == ["워라밸", "micro avg", "macro avg"]
    assert s["category"].loc["워라밸", "recall"] == pytest.approx(2 / 3) and s["sentiment"].loc["accuracy", "f1"] == 1.0


@pytest.mark.parametrize("explicit_filters", [True, False])
def test_query_cli(csv_path, ctx, monkeypatch, tmp_path, explicit_filters):
    question = ("A의 2024-05 리뷰에서 조직문화 의견을 찾아,\n전체 리뷰 중 긍정 비율과 주요 이유를 보여줘. "
                "개발 / 백엔드의 평균 연봉도 보여줘.")
    query_calls = []
    completions = ctx.llm.client.chat.completions
    parse_reviews = completions.parse

    def parse(*, messages, response_format, **kwargs):
        if messages[-1]["content"] == question:
            query_calls.append(question)
            parsed = response_format(companies=["A"], categories=["조직문화"], since="2024-05", until="2024-05",
                                     error=None, occupation_level_1="개발", occupation_level_2="백엔드")
            return SimpleNamespace(usage=SimpleNamespace(prompt_tokens=20, completion_tokens=5),
                                   choices=[SimpleNamespace(message=SimpleNamespace(parsed=parsed))])
        return parse_reviews(messages=messages, response_format=response_format, **kwargs)

    out = tmp_path / "results"
    salaries = tmp_path / "salaries.csv"
    pd.DataFrame({"company_id": "c_a", "company_name": "A", "1차직종": ["전체 직종", "개발", "개발"],
                  "2차직종": [None, "백엔드", "프런트엔드"], "평균연봉": [6000, 5100, 5200]}).to_csv(salaries, index=False)
    script = Path(__file__).resolve().parents[1] / "scripts/run_query.py"
    argv = [str(script), "--data", str(csv_path), "--labels", str(csv_path), "--query", question,
            "--salaries", str(salaries), "--out", str(out)]
    if explicit_filters:
        argv += ["--company", "A", "--categories", "조직문화", "--since", "2024-05", "--until", "2024-05",
                 "--occupation-level-1", "개발", "--occupation-level-2", "백엔드"]
    monkeypatch.setattr(completions, "parse", parse)
    monkeypatch.setattr(semreview, "LLM", lambda **kwargs: ctx.llm)
    monkeypatch.setattr(sys, "argv", argv)
    runpy.run_path(str(script), run_name="__main__")

    assert query_calls == ([] if explicit_filters else [question])
    assert (out / "question.txt").read_text(encoding="utf-8") == question + "\n"
    reviews = pd.read_csv(out / "2_by_period.csv")
    assert reviews["review_id"].tolist() == ["r1"]
    answer = pd.read_csv(out / "7_join_company_salaries.csv")
    assert answer[["company_name", "category", "n_reviews"]].values.tolist() == [["A(주)", "조직문화", 1]]
    assert json.loads(answer["company_salaries"].item()) == [{"1차직종": "개발", "2차직종": "백엔드", "평균연봉": 5100}]
    run, *steps, evaluation = [json.loads(line) for line in (out / "Summary.jsonl").read_text(encoding="utf-8").splitlines()]
    assert run["type"] == "run" and run["categories"] == ["조직문화"]
    assert run["sec"] >= sum(step["sec"] for step in steps)
    for metric in ("requests", "calls", "cache_hits", "failures", "prompt_tokens", "completion_tokens"):
        assert run[metric] == sum(step[metric] for step in steps)
    parser = [step for step in steps if step["step"] == "parse_question"]
    if explicit_filters:
        assert parser == []
    else:
        assert (parser[0]["requests"], parser[0]["prompt_tokens"], parser[0]["completion_tokens"]) == (1, 20, 5)
    assert evaluation["type"] == "evaluation" and evaluation["reviews"] == 1
    assert evaluation["category"]["micro avg"] == {"precision": 1, "recall": 1, "f1": 1, "support": 1}
    assert evaluation["sentiment"]["accuracy"]["precision"] is None


@pytest.mark.parametrize("english_headers", [False, True])
def test_cli_joins_interviews_and_salaries_by_company_id(ctx, monkeypatch, tmp_path, english_headers):
    reviews = tmp_path / "reviews.csv"
    interviews = tmp_path / "interviews.csv"
    salaries = tmp_path / "salaries.csv"
    out = tmp_path / "results"
    pd.DataFrame({"company_id": ["007", "007", "7", " "], "company_name": ["A(주)", "A(주)", "A(주)", "B"],
                  "review_id": ["r0", "r1", "r2", "r3"], "date": "2025-01",
                  "review_text": [text("칼퇴", "분위기 좋음", ""), text("칼퇴", "", "야근이 잦음"),
                                  text("야근", "", "야근이 잦음"), text("야근", "", "야근이 잦음")]}).to_csv(reviews, index=False)
    interview_rows = pd.DataFrame({"company_id": ["007", " 007 ", "007", "8", ""],
                                   "company_name": ["A", "(주)A", "A", "A(주)", "B"],
                                   "질문 및 답변": ["경력 질문", "프로젝트 질문\n답변", "경력 질문", "다른 ID", "누락 ID"]})
    salary_records = [{"1차직종": "개발", "2차직종": "백엔드", "평균연봉": 5000},
                      {"1차직종": "개발", "2차직종": "프런트엔드", "평균연봉": 5200}]
    salary_rows = pd.DataFrame(salary_records).assign(company_id="007", company_name="A")
    if english_headers:
        interview_rows = interview_rows.rename(columns={"질문 및 답변": "question_and_answer"})
        salary_rows = salary_rows.rename(columns={"1차직종": "occupation_level_1", "2차직종": "occupation_level_2",
                                                  "평균연봉": "average_salary"})
    interview_rows.to_csv(interviews, index=False)
    salary_rows.to_csv(salaries, index=False)

    interview_calls = []
    parse_reviews = ctx.llm.parse

    def parse(messages, schema):
        if schema is InterviewSummary:
            interview_calls.append(messages[-1]["content"])
        return parse_reviews(messages, schema)

    script = Path(__file__).resolve().parents[1] / "scripts/run_query.py"
    argv = [str(script), "--data", str(reviews), "--categories", "워라밸", "조직문화", "--interviews", str(interviews),
            "--salaries", str(salaries), "--out", str(out)]
    monkeypatch.setattr(ctx.llm, "parse", parse)
    monkeypatch.setattr(semreview, "LLM", lambda **kwargs: ctx.llm)
    monkeypatch.setattr(sys, "argv", argv)
    runpy.run_path(str(script), run_name="__main__")

    original = pd.read_csv(out / "6_aggregate.csv", dtype={"company_id": "string"})
    joined = pd.read_csv(out / "8_join_company_salaries.csv", dtype={"company_id": "string"})
    final_columns = ["company_id", "company_name", "category", "n_reviews", "pos_ratio", "summary", "controversy",
                     "interview_summary", "company_salaries"]
    final = pd.read_csv(out / "final_table.csv", dtype={"company_id": "string"})
    pd.testing.assert_frame_equal(final, joined[final_columns])
    records = [json.loads(line) for line in (out / "Summary.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["type"] for r in records] == ["run"] + ["step"] * 8
    assert len(joined) == 4
    pd.testing.assert_frame_equal(joined[original.columns], original)
    assert interview_calls == ["경력 질문\n\n프로젝트 질문\n답변"]
    matched = joined.loc[joined["company_id"].eq("007")]
    assert matched.loc[matched["category"].eq("워라밸"), "pos_ratio"].item() == 0.5  # one positive, one mixed
    assert matched["interview_summary"].tolist() == [f"- {INTERVIEW_POINT}"] * 2
    assert matched["n_interview_reviews"].tolist() == [2, 2]
    for cell in matched["company_salaries"]:
        assert json.loads(cell) == [{"1차직종": "직종별 단순평균", "2차직종": None, "평균연봉": 5100}]
    unmatched = joined.loc[joined["company_id"].ne("007").fillna(True)]
    assert unmatched["n_interview_reviews"].tolist() == [0, 0] and unmatched["interview_summary"].isna().all()
    assert unmatched["company_salaries"].tolist() == ["[]", "[]"]
    assert joined.loc[joined["company_name"].eq("B"), "summary"].item() == SUMMARY


def test_split_gives_the_same_table_as_joint(reviews, ctx):
    joint = build_pipeline(["A"], ["워라밸", "조직문화", "보상·복지"]).run(reviews, ctx)
    split = build_pipeline(["A"], ["워라밸", "조직문화", "보상·복지"], extractor="split").run(reviews, ctx)
    pd.testing.assert_frame_equal(before_grouping(joint).reset_index(drop=True),
                                  before_grouping(split).reset_index(drop=True), check_dtype=False)
    trace = split.summary().set_index("step")
    assert list(trace.index) == ["by_company", "by_period", "SemExtractCategory", "by_categories",
                                 "SemSentiment", "SemIssueGroup", "aggregate"]
    assert (trace.loc["SemExtractCategory", "calls"], trace.loc["SemSentiment", "calls"]) == (2, 4)

    # pushdown: by_categories runs before SemSentiment, so only the requested category is judged
    split = build_pipeline(["A"], ["워라밸"], extractor="split").run(reviews, ctx)
    assert split.summary().set_index("step").loc["SemSentiment", "calls"] == 2


def test_sem_issue_group(ctx):
    rows = pd.DataFrame({"company_name": ["A", "A", "A", "B"], "category": ["워라밸", "워라밸", "조직문화", "워라밸"],
                         "extracted_review_text": ["야근이 잦음", "칼퇴", "분위기 좋음", "FAIL"],
                         "sentiment": ["부정", "긍정", "긍정", "부정"]})
    out = SemIssueGroup().run(rows, ctx).set_index(["company_name", "category"])
    assert list(out.index) == [("A", "워라밸"), ("A", "조직문화"), ("B", "워라밸")]
    assert list(out.columns) == ["summary", "controversy"]
    assert out.loc[("A", "워라밸")].tolist() == [SUMMARY, CONTROVERSY]
    assert out.loc[("A", "조직문화"), "controversy"] == ""
    assert out.loc[("B", "워라밸")].isna().all()
    assert (ctx.llm.usage.calls, ctx.llm.usage.failures) == (2, 1)       # 3 groups, 3 calls, one failed


def test_controversy_text_keeps_only_the_first_issue():
    summary = CategorySummary(summary=[], controversies=[
        Controversy(topic="야근", positive="야근이 드물다", negative="야근이 잦다"),
        Controversy(topic="휴가", positive="연차를 자유롭게 쓴다", negative="연차를 쓰기 어렵다"),
    ])
    assert controversy_text(summary) == '야근: 긍정 "야근이 드물다" vs 부정 "야근이 잦다"'


def test_aggregate():
    rows = pd.DataFrame({"company_name": ["A"] * 4 + ["C"], "category": ["워라밸"] * 5,
                         "review_id": ["r1", "r2", "r3", "r4", "r5"],
                         "sentiment": ["긍정", "부정", "혼합", None, None],     # r4, r5: SemSentiment failed
                         "uncertain": [False, True, False, None, None],
                         "summary": ["S"] * 4 + ["S5"], "controversy": [""] * 5})
    out = aggregate(rows).set_index("company_name")
    assert out.loc["A", ["n_reviews", "n_pos", "n_neg", "n_neu", "n_uncertain", "pos_ratio"]].tolist() == [4, 1, 1, 1, 1, 0.25]
    assert out.loc["C", ["n_reviews", "n_pos", "n_neg", "pos_ratio"]].tolist() == [1, 0, 0, 0.0]  # one unclassified review


def test_sem_sentiment_failure_keeps_the_row(ctx):
    rows = pd.DataFrame({"category": ["워라밸", "워라밸", None], "extracted_review_text": ["야근이 잦음", "FAIL", None]})
    out = SemSentiment().run(rows, ctx)
    assert out["category"].notna().tolist() == [True, True, False]       # the failed row keeps its category
    assert out["sentiment"].tolist()[0] == "부정" and out["sentiment"].isna().tolist() == [False, True, True]
    assert (ctx.llm.usage.calls, ctx.llm.usage.failures) == (1, 1)      # no call for the row without a category


def test_keyword_baseline_is_a_drop_in_extractor(reviews, ctx):
    result = build_pipeline(["A"], ["워라밸"], extractor="keyword").run(reviews, ctx)
    extracted = result.steps[2].output
    assert result.summary()["calls"][2] == 0
    assert list(extracted.columns) == ASPECT_COLUMNS
    assert set(extracted[["review_id", "category", "sentiment"]].itertuples(index=False, name=None)) == {
        ("r0", "조직문화", "긍정"), ("r0", "워라밸", "부정"),
        ("r1", "워라밸", "혼합"), ("r1", "조직문화", "긍정"), ("r1", "보상·복지", "부정")}   # 칼퇴 in pros, 주말 in cons
    assert list(result.output["n_reviews"]) == [2]


def test_keyword_baseline_uses_summary_and_advice_to_detect_categories(tmp_path, ctx):
    summary = "연봉이 높고 야근도 잦다"
    advice = "교육 기회를 늘렸으면 한다"
    csv = CSV.iloc[[0]].copy()
    csv.loc[0, "review_text"] = text(summary, "동료가 좋다", "야근이 잦음", advice)
    csv.loc[0, "review_category"] = "보상·복지; 워라밸; 성장·승진; 조직문화"
    csv.loc[0, ["보상·복지", "성장·승진"]] = ["긍정", "중립"]
    path = tmp_path / "review.csv"
    csv.to_csv(path, index=False)

    result = build_pipeline(None, list(semreview.CATEGORIES), extractor="keyword").run(load_reviews(path), ctx)
    aspects = before_grouping(result).set_index("category")
    assert aspects.loc["워라밸", "sentiment"] == "부정"
    assert aspects.loc["조직문화", "sentiment"] == "긍정"
    assert aspects.loc[aspects["sentiment"].isna(), "extracted_review_text"].to_dict() == {
        "보상·복지": summary,
        "성장·승진": advice,
    }

    scores = score(aspects.reset_index(), load_labels(path))
    assert scores["category"].loc["micro avg", "f1"] == 1.0
    assert scores["sentiment_by_category"]["n"].sum() == 2
