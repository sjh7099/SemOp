"""Optimization experiments with a fake model: valid-only labels and masking, request logging and
retries, micro-batch ID matching and recovery, split vs joint on one scoring rule, early vs late join.
No test here contacts a real model."""
import json
from types import SimpleNamespace

import pandas as pd
import pytest

from semreview.batching import SemAspectExtractBatch, batch_schema, match_reply
from semreview.core import Context
from semreview.data import CATEGORIES, load_reviews
from semreview.experiment import evaluate, prepare_valid_inputs, run_experiment
from semreview.instrument import ExperimentLLM
from semreview.joins import Replay, company_info_table, early_join, late_join, measure, same_result
from semreview.semantic import Aspects, CategorySummary, CategoryTexts, Judgment

LABEL_COLUMNS = {"review_category", *CATEGORIES}


# ------------------------------------------------------------------ data
def review(rid, company, text, labels: dict):
    row = {"review_id": rid, "company_id": company, "company_name": f"{company}사", "date": "2025-01",
           "review_text": text, **dict.fromkeys(CATEGORIES, "None")}
    row["review_category"] = "; ".join(labels)
    row.update(labels)
    return row


@pytest.fixture
def labelled_csv(tmp_path):
    rows = [
        review("a1", "A", "[장점] 칼퇴 가능 [단점] 연봉 낮음", {"워라밸": "긍정", "보상·복지": "부정"}),
        review("a2", "A", "[장점] 분위기 좋음", {"조직문화": "중립"}),                     # 중립 -> 혼합
        review("b1", "B", "[장점] 휴가 자유 [단점] 상사 별로", {"워라밸": "긍정", "조직문화": "미완료"}),   # partial
        review("b2", "B", "[장점] 아무것도", {"워라밸": "미완료"}),                       # no valid label
        review("b3", "B", "[장점] 승진 빠름", {}),                                      # all None: no valid label
    ]
    rows[2]["보상·복지"] = ""     # listed nowhere, blank: a normal "not mentioned"
    path = tmp_path / "reviews.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_valid_only_keeps_partial_reviews_and_masks_unfinished_cells(labelled_csv):
    reviews, labels, audit, masked = prepare_valid_inputs(labelled_csv)
    assert reviews.index.tolist() == ["a1", "a2", "b1"]
    assert audit["evaluated_reviews"] == 3 and audit["evaluated_companies"] == 2
    assert audit["partially_labeled_reviews"] == 1 and audit["fully_labeled_reviews"] == 2
    assert audit["excluded_no_valid_label_reviews"] == 2
    assert masked == {("b1", "조직문화")}
    assert audit["gold_sentiment_pairs"] == 4 and audit["gold_category_pairs"] == 4
    assert "조직문화" not in labels.at["b1", "review_category"]
    assert not LABEL_COLUMNS & set(reviews.columns)      # labels never reach the model input


def test_masked_pair_is_neither_false_positive_nor_false_negative(labelled_csv):
    reviews, labels, _, masked = prepare_valid_inputs(labelled_csv)
    base = {"company_id": "B", "company_name": "B사", "date": None, "review_text": "", "extracted_review_text": "x",
            "reason": "r", "uncertain": False}
    aspects = pd.DataFrame([
        {**base, "review_id": "a1", "category": "워라밸", "sentiment": "긍정"},
        {**base, "review_id": "a1", "category": "보상·복지", "sentiment": "부정"},
        {**base, "review_id": "a2", "category": "조직문화", "sentiment": "혼합"},
        {**base, "review_id": "b1", "category": "워라밸", "sentiment": "긍정"},
        {**base, "review_id": "b1", "category": "조직문화", "sentiment": "부정"},    # masked: ignored
    ])
    scores, overall = evaluate(aspects, labels, masked)
    assert overall["category_micro"] == {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    assert overall["joint_micro"]["f1"] == 1.0 and overall["joint_micro"]["false_positives"] == 0
    # without the prediction the score is unchanged too (not a false negative)
    scores2, overall2 = evaluate(aspects.iloc[:4], labels, masked)
    assert overall2 == overall


# ------------------------------------------------------------------ fake OpenAI-compatible server
def reply(obj, prompt=100, completion=20, finish="stop"):
    return SimpleNamespace(
        choices=[SimpleNamespace(finish_reason=finish, message=SimpleNamespace(content=obj))],
        usage=SimpleNamespace(prompt_tokens=prompt, completion_tokens=completion, prompt_tokens_details=None),
        timings={"prompt_n": prompt, "prompt_ms": 50.0, "predicted_n": completion, "predicted_ms": 200.0})


class FakeServer:
    """Answers by schema. `plan` maps a request number to a special behaviour for that request."""

    def __init__(self, plan=None):
        self.plan = plan or {}
        self.n = 0
        self.bodies = []

    def create(self, *, model, messages, response_format, **params):
        self.n += 1
        self.bodies.append({"messages": messages, "response_format": response_format, **params})
        body = messages[-1]["content"]
        for label in ["review_category", "미완료", "중립"]:
            assert label not in body
        action = self.plan.get(self.n)
        if action == "error":
            raise RuntimeError("server error")
        if action == "truncate":
            return reply('{"aspects": [', finish="length")
        if action == "badjson":
            return reply("not json")
        name = response_format["json_schema"]["name"]
        if name.startswith("BatchAspects"):
            n = int(name.removeprefix("BatchAspects"))
            keys = [f"R{i}" for i in range(1, n + 1)]
            if action == "drop_last":
                keys = keys[:-1]
            if action == "duplicate_first":
                keys = [keys[0], *keys]
            items = []
            for k in keys:
                text = body.split(f"[{k}]\nreview_text: ")[1].split("\n\n[R")[0]
                items.append({"review_key": k, "aspects": aspects_for(text)})
            return reply(json.dumps({"reviews": items}, ensure_ascii=False), prompt=100 * n, completion=20 * n)
        text = body.split("review_text: ")[-1]
        if name == "Aspects":
            return reply(json.dumps({"aspects": aspects_for(text)}, ensure_ascii=False))
        if name == "CategoryTexts":
            return reply(json.dumps({"aspects": [{k: a[k] for k in ("category", "extracted_review_text")}
                                                 for a in aspects_for(text)]}, ensure_ascii=False))
        if name == "Judgment":
            sentiment = "부정" if "낮음" in body or "별로" in body else "혼합" if "분위기" in body else "긍정"
            return reply(json.dumps({"reason": "r", "sentiment": sentiment, "uncertain": False}, ensure_ascii=False))
        if name == "CategorySummary":
            return reply(json.dumps({"summary": ["요약"], "controversies": []}, ensure_ascii=False))
        raise AssertionError(name)


def aspects_for(text):
    out = []
    if "칼퇴" in text or "휴가" in text:
        out.append(("워라밸", "칼퇴 가능" if "칼퇴" in text else "휴가 자유", "긍정"))
    if "연봉" in text:
        out.append(("보상·복지", "연봉 낮음", "부정"))
    if "분위기" in text or "상사" in text:
        out.append(("조직문화", "분위기 좋음" if "분위기" in text else "상사 별로", "혼합" if "분위기" in text else "부정"))
    return [{"category": c, "extracted_review_text": t, "reason": "r", "sentiment": s, "uncertain": False}
            for c, t, s in out]


def fake_llm(plan=None, **kw):
    server = FakeServer(plan)
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=server.create)))
    return ExperimentLLM(client=client, **kw), server


def test_request_log_counts_retries_tokens_and_server_timings():
    llm, server = fake_llm({1: "truncate", 3: "badjson", 4: "badjson"})
    msgs = [{"role": "user", "content": "review_text: [장점] 칼퇴 가능"}]
    assert llm.parse(msgs, Aspects).aspects[0].category == "워라밸"       # 1 truncated, 2 ok
    with pytest.raises(ValueError):
        llm.parse(msgs, Aspects)                                           # 3, 4 invalid JSON
    assert llm.usage.requests == 4 and llm.usage.failures == 3
    assert [r["attempt"] for r in llm.records] == [1, 2, 1, 2]
    assert [r["error"] for r in llm.records] == ["TruncatedReply", None, "SchemaMismatch", "SchemaMismatch"]
    assert sum(r["completion_tokens"] for r in llm.records) == 80        # failed replies' tokens are kept
    assert llm.records[1]["eval_ms"] == 200.0 and llm.records[1]["prompt_eval_count"] == 100
    # same request body as the SDK's parse(): strict json_schema of the pydantic model
    rf = server.bodies[0]["response_format"]
    assert rf["type"] == "json_schema" and rf["json_schema"]["strict"] is True
    assert server.bodies[0]["temperature"] == 0 and server.bodies[0]["reasoning_effort"] == "none"
    with pytest.raises(ValueError, match="cache"):
        ExperimentLLM(cache="x.db")


# ------------------------------------------------------------------ micro-batching
@pytest.fixture
def seven_reviews(tmp_path):
    texts = ["[장점] 칼퇴 가능", "[단점] 연봉 낮음", "[장점] 분위기 좋음", "[장점] 아무 말", "[장점] 휴가 자유",
             "[단점] 상사 별로", "[장점] 칼퇴 가능 [단점] 연봉 낮음"]
    rows = [review(f"r{i}", "A" if i < 4 else "B", t, {}) for i, t in enumerate(texts)]
    path = tmp_path / "seven.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return load_reviews(path)


def one_by_one(reviews):
    llm, _ = fake_llm()
    from semreview.semantic import SemAspectExtract
    return SemAspectExtract().run(reviews, Context(llm, 1))


def rows_of(df):
    return sorted(df[["review_id", "category", "sentiment"]].astype(str).itertuples(index=False, name=None))


def test_batches_map_back_to_their_reviews_with_a_short_last_batch(seven_reviews):
    llm, server = fake_llm()
    op = SemAspectExtractBatch(3)
    out = op.run(seven_reviews, Context(llm, 2))
    assert rows_of(out) == rows_of(one_by_one(seven_reviews))           # nothing mixed between reviews
    assert [e["size"] for e in op.log] == [3, 3, 1]                     # 7 = 3 + 3 + 1
    assert llm.usage.requests == 3 and sum(e["requests"] for e in op.log) == 3
    assert "r3" not in set(out["review_id"])                             # valid empty answer: no row, as joint
    assert sum(e["empty_aspects"] for e in op.log) == 1 and sum(e["missing"] for e in op.log) == 0


def test_batch_schema_only_allows_the_batch_keys():
    schema = batch_schema(2)
    with pytest.raises(Exception):
        schema.model_validate({"reviews": [{"review_key": "R3", "aspects": []}]})
    ok = schema.model_validate({"reviews": [{"review_key": "R1", "aspects": []}, {"review_key": "R1", "aspects": []}]})
    accepted, check = match_reply(ok, 2)
    assert accepted == {} and check["duplicated"] == 1 and check["missing"] == 1


@pytest.mark.parametrize("fault", ["drop_last", "duplicate_first", "error", "badjson"])
def test_missing_duplicate_and_failed_batches_are_recovered(seven_reviews, fault):
    llm, server = fake_llm({1: fault}, max_retries=0)
    op = SemAspectExtractBatch(7)
    out = op.run(seven_reviews, Context(llm, 1))
    assert rows_of(out) == rows_of(one_by_one(seven_reviews))
    entry = op.log[0]
    assert entry["requests"] == llm.usage.requests > 1                 # recovery requests are counted
    assert entry["unresolved"] == 0
    if fault == "drop_last":
        assert entry["missing"] == 1 and entry["recovered"] == 1 and llm.usage.requests == 2
    if fault == "duplicate_first":
        assert entry["duplicated"] == 1 and entry["recovered"] == 1
    if fault in ("error", "badjson"):
        assert entry["failed_requests"] == 1 and entry["splits"] == 1   # 7 -> 3 + 4
        assert llm.usage.requests == 3


def test_a_review_that_keeps_failing_becomes_a_failed_row(seven_reviews):
    llm, _ = fake_llm({n: "error" for n in range(1, 50)}, max_retries=0)
    op = SemAspectExtractBatch(4)
    out = op.run(seven_reviews.iloc[:4], Context(llm, 1))
    assert out["category"].isna().all() and len(out) == 4               # one failed row per review
    assert op.log[0]["unresolved"] == 4
    # 1 (4) + 2 (2+2) + 4 singles x 2 attempts = 11 requests
    assert llm.usage.requests == 11


# ------------------------------------------------------------------ split vs joint: one scoring rule
@pytest.mark.parametrize("extractor,batch", [("split", 1), ("joint", 1), ("joint", 2)])
def test_run_experiment_scores_every_method_the_same_way(labelled_csv, tmp_path, extractor, batch):
    llm, _ = fake_llm()
    out = tmp_path / f"{extractor}{batch}"
    s = run_experiment(labelled_csv, out, llm, extractor=extractor, batch_size=batch, workers=2, log_file=False)
    overall = s["evaluation"]["overall"]
    assert s["dataset"]["evaluated_reviews"] == 3 and s["evaluation"]["masked_pairs"] == 1
    assert overall["category_micro"]["f1"] == 1.0                       # b1's 조직문화 (masked) is ignored
    assert overall["joint_micro"]["true_positives"] == 4
    assert s["warmup"]["requests"] == 1                                 # excluded from the run
    expected_first = {"split": 3, "joint": 3 if batch == 1 else 2}[extractor]
    assert s["experiment"]["expected_first_stage_requests_without_retry"] == expected_first
    sentiment = 5 if extractor == "split" else 0                        # one per extracted row (5 rows)
    assert s["inference"]["extraction"]["requests"] == expected_first + sentiment
    assert s["run"]["requests"] == s["inference"]["total"]["requests"] == expected_first + sentiment + 5  # 5 groups
    # the JSON matches what the request log and step CSVs hold
    log = pd.read_csv(out / "requests.csv")
    assert len(log) == s["run"]["requests"] and log["completion_tokens"].sum() == s["run"]["completion_tokens"]
    assert s["inference"]["extraction"]["token_generation_sec_sum"] == pytest.approx(
        log[log["stage"] != "SemIssueGroup"]["eval_ms"].sum() / 1000)
    saved = json.loads((out / "summary.json").read_text())
    records = [json.loads(line) for line in (out / "Summary.jsonl").read_text().splitlines()]
    assert records[0] == saved["run"] and records[-1] == saved["evaluation"]


# ------------------------------------------------------------------ early vs late join
def test_early_and_late_join_give_the_same_table_without_multiplying_rows(labelled_csv, tmp_path):
    reviews, labels, _, _ = prepare_valid_inputs(labelled_csv)
    llm, _ = fake_llm()
    out = tmp_path / "joint"
    run_experiment(labelled_csv, out, llm, extractor="joint", workers=1, log_file=False)
    aspects = pd.read_csv(out / "3_SemAspectExtract.csv", index_col=0, dtype={"company_id": "string"})
    summaries = pd.read_csv(out / "5_SemIssueGroup.csv", index_col=0, dtype={"company_id": "string"})
    interviews = pd.DataFrame({"company_id": ["A", "B"], "n_interview_reviews": [3, 2],
                               "interview_summary": ["- 면접 A", "- 면접 B"]})
    salaries = pd.DataFrame({"company_id": ["A", "A", "A", "B", "B"],
                             "1차직종": ["전체 직종", "개발", "개발", "개발", "영업"],
                             "2차직종": [None, "웹", "앱", "웹", "국내"], "평균연봉": [5000, 5100, 5200, 4000, 4200]})
    info = company_info_table(interviews, salaries)
    assert len(info) == 2                                               # one row per company
    replay = Replay(aspects, summaries)
    early, _, es = early_join(reviews, replay, info, list(CATEGORIES))
    late, _, ls = late_join(reviews, replay, info, list(CATEGORIES))
    assert es["join_output_rows"] == len(reviews) == es["join_left_rows"]   # no review multiplied
    assert ls["join_output_rows"] == ls["join_left_rows"]
    assert same_result(early, late)["equal"]
    assert json.loads(late.loc[late["company_id"] == "A", "company_salaries"].iat[0])[0]["평균연봉"] == 5000
    original = pd.read_csv(out / "6_aggregate.csv", index_col=0, dtype={"company_id": "string"})
    assert same_result(late[list(original.columns)], original)["equal"]
    broken = late.copy()
    broken.loc[0, "n_pos"] += 1
    assert not same_result(early, broken)["equal"]
    m = measure(reviews, replay, info, list(CATEGORIES), repeats=3, warmup=1)
    assert m["early_join"]["timing"]["join"]["n"] == 3 and m["late_join"]["join_output_rows"] == len(late)
    with pytest.raises(ValueError, match="one row per company"):
        company_info_table(pd.concat([interviews, interviews]), salaries)


def test_native_transport_sends_the_openai_layer_request_and_reads_server_timings():
    import httpx
    from semreview.instrument import ExperimentLLM
    seen = []

    def handler(request):
        body = json.loads(request.content)
        seen.append(body)
        assert request.url.path == "/api/chat"
        if len(seen) == 1:
            return httpx.Response(500, text="busy")
        return httpx.Response(200, json={
            "message": {"role": "assistant", "content": json.dumps({"aspects": []})}, "done_reason": "stop",
            "prompt_eval_count": 300, "eval_count": 12, "prompt_eval_duration": 40_000_000,
            "eval_duration": 120_000_000, "total_duration": 170_000_000, "load_duration": 1_000_000})

    llm = ExperimentLLM(api="ollama", native_url="http://x", http=httpx.Client(transport=httpx.MockTransport(handler)))
    assert llm.parse([{"role": "user", "content": "review_text: 없음"}], Aspects).aspects == []
    body = seen[-1]
    assert body["think"] is False and body["stream"] is False
    assert body["options"] == {"temperature": 0, "presence_penalty": 0}
    assert body["format"]["additionalProperties"] is False and body["format"]["required"] == ["aspects"]
    assert [r["ok"] for r in llm.records] == [False, True] and llm.records[0]["error"] == "APIStatusError"
    last = llm.records[-1]
    assert (last["prompt_tokens"], last["completion_tokens"]) == (300, 12)
    assert (last["prompt_eval_ms"], last["eval_ms"], last["server_total_ms"], last["load_ms"]) == (40, 120, 170, 1)
    assert llm.usage.requests == 2 and llm.usage.calls == 1
