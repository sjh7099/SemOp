"""The whole pipeline with a fake LLM that answers from fixed rules: no GPU, no Ollama."""
import re
from types import SimpleNamespace

import pandas as pd
import pytest

from semreview import (LLM, Context, SemIssueGroup, SemSentiment, aggregate, build_pipeline, by_categories, by_company, by_period, category_labels,
                       load_labels, load_reviews, score, sentiment_labels)
from semreview.data import ASPECT_COLUMNS, review_sentiment
from semreview.evaluate import LABEL_COLUMNS
from semreview.ops import AGG_COLUMNS
from semreview.semantic import (Aspect, Aspects, CategorySummary, CategoryText, CategoryTexts, Controversy,
                                Judgment)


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


SUMMARY = "야근이 잦다는 의견과 칼퇴가 된다는 의견이 있다"
CONTROVERSY = '야근: 긍정 "칼퇴가 된다" vs 부정 "야근이 잦다"'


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
        else:                                       # SemIssueGroup: a controversy when the rows disagree
            positive = re.search(r"sentiment: (긍정|혼합)", text)
            negative = re.search(r"sentiment: (부정|혼합)", text)
            parsed = CategorySummary(summary=SUMMARY, controversies=[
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
    assert list(trace["out"]) == [3, 3, 5, 2, 2, 1]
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
    # r0 부정, r1 혼합 (칼퇴 / 주말 출근): no 긍정, so pos_ratio = 0 / (0 + 1)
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
    out = SemIssueGroup().run(rows, ctx)
    assert list(out.index) == [0, 1, 2, 3]                                 # rows stay; aggregate collapses them
    assert out.loc[0, "summary"] == out.loc[1, "summary"] == SUMMARY       # one summary per (company, category)
    assert out.loc[0, "controversy"] == out.loc[1, "controversy"] == CONTROVERSY
    assert out.loc[2, "controversy"] == ""                                 # A 조직문화: nothing to disagree on
    assert out.loc[3, ["summary", "controversy"]].isna().all()             # B 워라밸: the call failed
    assert (ctx.llm.usage.calls, ctx.llm.usage.failures) == (2, 1)       # 3 groups, 3 calls, one failed


def test_aggregate():
    rows = pd.DataFrame({"company_name": ["A"] * 4 + ["C"], "category": ["워라밸"] * 5,
                         "review_id": ["r1", "r2", "r3", "r4", "r5"],
                         "sentiment": ["긍정", "부정", "혼합", None, None],     # r4, r5: SemSentiment failed
                         "uncertain": [False, True, False, None, None],
                         "summary": ["S"] * 4 + ["S5"], "controversy": [""] * 5})
    out = aggregate(rows).set_index("company_name")
    assert out.loc["A", ["n_reviews", "n_pos", "n_neg", "n_neu", "n_uncertain", "pos_ratio"]].tolist() == [4, 1, 1, 1, 1, 0.5]
    assert out.loc["C", ["n_reviews", "n_pos", "n_neg"]].tolist() == [1, 0, 0]    # no sentiment at all: still a row
    assert pd.isna(out.loc["C", "pos_ratio"])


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
