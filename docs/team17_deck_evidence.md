# BKMS1 팀 17 · 장표 수치 검증표

[장표 구성안](team17_deck_plan.md) · 저장소 루트 기준 상대 경로. **%**는 점수 또는 상대 변화, **%p**는 점수의 차이다. 실수는 마지막에 한 번만 소수점 셋째 자리로 반올림한다. 개별 건수와 정수인 평균 건수는 정수로 적었다. 비율의 평균은 회차별 점수를 먼저 구한 뒤 산술평균했다.

## 원본 위치

| 이하 표기 | 실제 경로 및 선택 조건 |
|---|---|
| S | `results/server_optimization/` |
| C · D · V · J | 각각 [comparison.csv](../results/server_optimization/comparison.csv), [comparison_deltas.csv](../results/server_optimization/comparison_deltas.csv), [verification.json](../results/server_optimization/verification.json), [join_comparison.json](../results/server_optimization/join_comparison.json) |
| E(m,r) | r1은 `results/server_optimization/<m>/summary.json`, r2·r3는 `results/server_optimization/repeats/r2/<m>/summary.json`, `results/server_optimization/repeats/r3/<m>/summary.json`. m은 split_b1, joint_b1, joint_b5, joint_b10 중 하나 |
| 요청·단계 원본 | E와 같은 디렉터리의 `requests.csv`(HTTP 시도별)와 `Summary.jsonl`(run, step, evaluation). Linux에서 summary.json과 대소문자·확장자가 다름 |
| K | `results/keyword_final_316_w1/`. [저장 예측](../results/keyword_final_316_w1/4_by_categories.csv), [실행 기록](../results/keyword_final_316_w1/Summary.jsonl), [집계 결과](../results/keyword_final_316_w1/6_aggregate.csv) |
| G | [data/company_reviews_final.csv](../data/company_reviews_final.csv). 현재 CSV SHA-256 `54a2ff1ef8833dcd81d9add05d230f3ea19ea38e46de5424f859c2664c37bb9f`, 서버 E.run.data_sha256와 동일 |

## 데이터·구현·실행 예시

| 장표·주장 | 장표 표기값 | 원본값·집계 방식 | 근거 파일·위치 | 계산식 또는 확인 사항 |
|---|---|---|---|---|
| 1–3 팀·과제 | 서정훈·조소소뜨·홍예진, 팀 17 | README 표제와 기획서 저자 대조. 분석문 작성자 홍예진 | docs/team17_proposal.pdf p.1, README.md, S/analysis.md 서두, git show 474c514·fa822e3·2864faf·fae7614 | 커밋 저자 계정과 개인 기여 범위는 분리. 미확인 항목은 [팀 확인 필요] |
| 3·8 R1–R5 | R1 대량 판정, R2-1 의미/R2-2 일반 연산, R3 호출 ≥3·의미 ≥2·깊이 ≥2, R4 최적화, R5 평가 | 요구사항 문구와 실제 단계 대조 | docs/Assignment3_SemOp.pdf §3.3 pp.4–5, §5.1 p.7 | 초반 기여와 실제 입력·중간·출력 예시까지 별도 확인 |
| 4–6 수집 풀 | 리뷰 68,161 / 연봉 3,738 / 면접 8,455 | 기획 시점 4개 플랫폼 CSV 행 수. 평가 계획 약 20×30=600건 | docs/team17_proposal.pdf pp.1–2 데이터 테이블·평가 데이터 구성 | 최종 파일까지의 추출 과정 [확인 필요] 수집·표본 추출 기록 |
| 6–7 최종 자료 | 20개사, 316 / 641 / 593행 | CSV 파서로 헤더를 빼고 행을 집계. 리뷰 company_id별 최소 10·최대 30 | G, data/company_salary.csv, data/interview_reviews.csv, S/company_info/summary.json의 companies·salary_rows·interview_rows | 본문의 플랫폼 귀속은 10.39.16 수집 초안. 면접 로컬 파일의 첫 헤더는 `  b nhnhbnnnnb company_id`로 손상. 593개 레코드는 읽히며 서버 기록도 593. 정상 키로 다시 실행하려면 정상 헤더 사본 [확인 필요] |
| 7–9 데이터·연산 계약 | 5개 카테고리, 리뷰 → 리뷰×카테고리 → 기업×카테고리 | data.CATEGORIES, REVIEW_KEYS, ASPECT_COLUMNS. 정답은 review_category와 5개 감정 열 | src/semreview/data.py의 load_reviews, evaluate.py의 load_labels, pipeline.py의 EXTRACTORS·build_pipeline, semantic.py의 one_per_category·SemIssueGroup, ops.py의 aggregate | 키는 review_id·company_id. date로 기간 필터. 추출 프롬프트 입력 review_text, Split 감정 입력 category와 extracted_review_text |
| 9 Split r1 행 수 | 316 → 924 → 924 → 97 → 97 | by_period.out=316, SemExtractCategory.out=924, by_categories.out=924, SemSentiment.out=924, SemIssueGroup.out=97, aggregate.out=97 | S/split_b1/Summary.jsonl의 type=step, in/out, type=run의 extractor=split | 20개사·전체 5개 항목 실행. 마스킹 전 추출 행 수와 평가 예측 수는 다름 |
| 9·11 최종 비율 | n_pos/n_reviews, 비율 소수 둘째 자리 저장 | review_counts는 그룹별 review_id.nunique(). 감정별·불확실 건수 별도 | src/semreview/ops.py의 _reviews_by_sentiment·review_counts·aggregate | 기획서 p.2는 긍정/(긍정+부정), 최종 코드는 긍정/전체 언급 리뷰. 기획의 issue_id 대신 실제 그룹 키별 summary·controversy·고유 건수 |
| 10 한국지엠 Split | 리뷰 30건, 요청 항목 발췌 47행 | 입력 316, 각 단계 출력 30 → 30 → 92 → 47 → 47 → 2 → 2, run.extractor=split, 실패 0 | `results/한국지엠_split_final/`의 question.txt, Summary.jsonl(run·step), 2_by_period.csv·3_SemExtractCategory.csv·4_by_categories.csv·5_SemSentiment.csv | Slurm 313906. 회사·두 항목 명시, 전체 기간. 원문과 발췌는 동일 review_id=r_6cc6f40d34fd9610_039114. 각 인용을 같은 원문과 대조 |
| 11 워라밸 | 고유 26건, 긍정 18·부정 2·혼합 6, 긍정 69.231% | 18/26 → 저장 pos_ratio=0.69 | `results/한국지엠_split_final/5_SemSentiment.csv`의 review_id·category·sentiment, 6_SemIssueGroup.csv의 summary·controversy, 7_aggregate.csv의 n_reviews·n_pos·n_neg·n_neu·pos_ratio | 카테고리별 전체 및 감정별 고유 ID를 독립 집계해 대조 |
| 11 조직문화 | 고유 21건, 긍정 9·부정 6·혼합 6, 긍정 42.857% | 9/21 → 저장 pos_ratio=0.43 | `results/한국지엠_split_final/5_SemSentiment.csv`의 review_id·category·sentiment, 6_SemIssueGroup.csv의 summary·controversy, 7_aggregate.csv의 n_reviews·n_pos·n_neg·n_neu·pos_ratio | 카테고리별 전체 및 감정별 고유 ID를 독립 집계해 대조 |
| 11 한국지엠 사람 라벨 | 워라밸 20/22=90.909%, 조직문화 14/23=60.870% | 한국지엠 30건. review_category에 워라밸/조직문화가 포함된 고유 리뷰는 각각 22/23건, 해당 감정 열이 긍정인 리뷰는 각각 20/14건. 두 항목의 미완료 라벨 0칸 | G의 company_id=c_058ac5830e561b07, review_id, review_category 및 워라밸·조직문화 열 | 모델 출력은 같은 표본에서 18/26, 9/21. 표본 내 기술 통계 |
| 10–11 과거 한국지엠 Joint 저장본 | 기존 Joint 결과의 분모 차이 | 한국지엠 전용 세 폴더 모두 3_SemAspectExtract.csv. 전용 Summary.jsonl은 세 곳 모두 없음 | results/test_한국지엠_joint/, results/test_한국지엠_bullets-306389/, results/test_한국지엠_bullets-306406/의 question.txt 및 단계 CSV, slurm_outputs/semreview-306389.out·semreview-306406.out, scripts/slurm_run.sh의 --extractor joint | 전용 저장본은 Joint 경로. historical Joint 워라밸 행은 n_pos=1, n_reviews=4, pos_ratio=0.5로 현재 식 0.25와 다름. 대표 질의 Split 숫자로 옮기지 않음 |
| 12–14 경로·배치 | Joint 배치 1/5/10, 병렬 2, 마지막 배치 1/6건 | E.experiment.batch_size·workers, joint_b5/batch_log.csv, joint_b10/batch_log.csv의 마지막 batch와 size | src/semreview/batching.py의 batch_keys·match_reply, pipeline.py, S/runtime.json | 316 mod 5=1, 316 mod 10=6. 회수 기대값 ceil(316/b). 재시도는 HTTP 로그에 별도 포함 |
| 15·27 평가 표본 | 정답 805쌍, 마스크 5칸, 채점 가능 1,575칸 | 316×5−5=1,575. 완전 311건 + 부분 5건. 완전 라벨에는 dev 97 + test 214 포함 | S/evaluation_dataset_summary.json의 fully_labeled_reviews·partially_labeled_reviews·masked_category_cells·gold_category_pairs·scorable_review_category_cells, V.dataset, S/analysis.md §6, README.md의 기존 분할 설명 | 594행 원본에서 정답이 유효한 표본을 옮겼다는 것은 서버의 same_gold_as_original_594_csv=true 검증 및 note에 근거. 로컬 서버 입력 G는 316행 |
| 16 점수 예시 | 카테고리 TP=1, FP=1, FN=1, 동시 TP=0 | 가상 정답 2쌍·예측 2쌍의 교집합·차집합 | src/semreview/metrics.py, evaluate.py의 score, benchmark.py의 overall_scores | 교육용 구성 예시. 서버 실험 건수와 구분 |
| 29 실제 저장 실행 | 전체 316 → 키워드 추출 678 → 그룹 99, 한국지엠 결과 두 행 발췌 | K/question.txt 전체 기업·5개 항목, K/Summary.jsonl의 run.extractor=keyword, by_period·KeywordAspectExtract·SemIssueGroup의 in/out | K/2_by_period.csv·4_by_categories.csv, review_id=r_6cc6f40d34fd9610_039208. K/6_aggregate.csv의 company_id=c_058ac5830e561b07, category=워라밸/조직문화 | 워라밸 13/15=0.866666… → 저장 0.87. 조직문화 11/20=0.55. 감정 공란=전체−긍정−부정−혼합, 각각 1·2. 요약 문구는 summary 축약 |

## Keyword 재채점과 마스킹

저장 예측은 K/4_by_categories.csv의 `review_id,category,sentiment`이며 추출 원본은 K/3_KeywordAspectExtract.csv다. 두 단계가 각각 678행임을 실행 기록에서 확인했다. G를 입력과 정답으로 분리한 뒤 아래 코드를 저장소 루트에서 `PYTHONPATH=src`로 실행하면 발표 수치를 다시 구할 수 있다.

```python
import pandas as pd
from semreview.experiment import prepare_valid_inputs, evaluate

reviews, labels, audit, masked = prepare_valid_inputs("data/company_reviews_final.csv")
pred = pd.read_csv("results/keyword_final_316_w1/4_by_categories.csv")
scores, overall = evaluate(pred, labels, masked)
print(audit, sorted(masked), overall)
print(scores["category"], scores["confusion"])
```

미완료 또는 목록에 기재되었으나 감정이 빈 쌍을 정답과 예측에서 함께 제거한다. 미언급 빈칸은 음성으로 유지하며 중립은 혼합으로 통합한다. 아래 ID 앞에는 공통 접두사 `r_6cc6f40d34fd9610_`이 붙는다.

| ID 끝 | 022868 | 038415 | 038790 | 041851 | 062479 |
|---|---|---|---|---|---|
| 마스킹 카테고리 | 보상·복지 | 조직문화 | 워라밸 | 경영진·경영방향 | 보상·복지 |

| 장표·주장 | 장표 표기값 | 원본값·집계 방식 | 근거 파일·위치 | 계산식 또는 확인 사항 |
|---|---|---|---|---|
| 17 Keyword 카테고리 P/R/F1 | 85.608 / 71.677 / 78.026% | 정답 805, 마스킹 후 고유 예측 674, TP=577, FP=97, FN=228 | K/4_by_categories.csv, G, 위 재채점 scores.category[micro avg] | P=577/674, R=577/805, F1=1,154/1,479. K/Summary.jsonl의 기존 evaluation은 support=810, micro F1=78.091%로 마스크 정책이 다름 |
| 18 Keyword 감정·완전 일치 | 68.036%, 501쌍, 56.827% | 조건부 macro F1=0.6803565901505791. triple TP/FP/FN=385/165/420 | 위 overall.sentiment_macro_on_matched_categories.f1, sentiment_evaluated_pairs, joint_micro | 완전 일치 F1=2×385/(770+165+420). 577개 카테고리 TP 중 76쌍은 예측 감정이 비어 조건부에서 제외 |
| 19 Keyword 요청 | 추출 0회 | K/Summary.jsonl에서 step=KeywordAspectExtract의 requests=0, SemIssueGroup.requests=99, run.workers=1 | K/Summary.jsonl | 0회는 규칙 기반 추출에 한정. 요약 포함 시간은 동일 서버 조건 비교에서 제외 |

## 서버 원본에서 다시 계산한 검증표

C의 각 `experiment=m, run=r1/r2/r3`을 E(m,r)의 해당 필드와 대조했다. 추출 요청 건수와 입력·출력 토큰은 해당 회차 requests.csv에서 추출 stage만 선택해 재집계했다. 평균은 세 원본의 산술평균이며 C의 `run=mean`과 일치했다. V의 `comparison_rows_match_summaries`, `mean_rows_recomputed`, 12개 `runs.*.all_ok`도 모두 true다. 원본값 열의 순서는 r1 / r2 / r3이다. 각 표에서 ‘평균’은 이 세 값을 반올림하기 전 계산한 값이다.

### split_b1 · 회차별 원본과 평균

| 장표·주장 | 장표 표기값 | 원본값·집계 방식 | 근거 파일·위치 | 계산식 또는 확인 사항 |
|---|---|---|---|---|
| 17·23–24 카테고리 P | 73.168% | 0.7334058759521219 / 0.7308108108108108 / 0.7308108108108108 | E(split_b1,r).`evaluation.overall.category_micro.precision` · C.`category_micro_precision` | 3회 평균 × 100 |
| 17·23–24 카테고리 R | 83.892% | 0.8372670807453416 / 0.8397515527950311 / 0.8397515527950311 | E(split_b1,r).`evaluation.overall.category_micro.recall` · C.`category_micro_recall` | 3회 평균 × 100 |
| 17·23–24 카테고리 F1 | 78.164% | 0.7819025522041764 / 0.7815028901734103 / 0.7815028901734103 | E(split_b1,r).`evaluation.overall.category_micro.f1` · C.`category_micro_f1` | 3회 평균 × 100 |
| 16·23–24 카테고리 macro F1 | 74.988% | 0.750862529870884 / 0.7493915275820189 / 0.7493915275820189 | E(split_b1,r).`evaluation.overall.category_macro.f1` · C.`category_macro_f1` | 3회 평균 × 100 |
| 18·20 조건부 감정 macro F1 | 65.331% | 0.6504330685365168 / 0.6527140966303578 / 0.6567960474937043 | E(split_b1,r).`evaluation.overall.sentiment_macro_on_matched_categories.f1` · C.`sentiment_macro_f1` | 3회 평균 × 100 |
| 18 조건부 채점 쌍 | 675.333쌍 | 674 / 676 / 676 | E(split_b1,r).`evaluation.overall.sentiment_evaluated_pairs` · C.`sentiment_pairs` | 3회 평균 |
| 18·20 완전 일치 micro F1 | 56.366% | 0.5626450116009281 / 0.5630057803468208 / 0.5653179190751445 | E(split_b1,r).`evaluation.overall.joint_micro.f1` · C.`joint_micro_f1` | 3회 평균 × 100 |
| 19·20·26 추출 요청 | 1,244회 | 1240 / 1246 / 1246 | E(split_b1,r).`inference.extraction.requests` · C.`extraction_requests` | 3회 평균 |
| 19·26 추출 입력 토큰 | 313,744개 | 313005 / 314119 / 314108 | E(split_b1,r).`inference.extraction.prompt_tokens` · C.`extraction_prompt_tokens` | 3회 평균 |
| 19·26 추출 출력 토큰 | 85,804.667개 | 85664 / 85908 / 85842 | E(split_b1,r).`inference.extraction.completion_tokens` · C.`extraction_completion_tokens` | 3회 평균 |
| 19·20·26 추출 시간 | 793.110초/316건 | 793.856512404047 / 791.7648796249414 / 793.7075621819822 | E(split_b1,r).`performance.extraction_seconds` · C.`extraction_sec` | 3회 평균 |
| 19·26 전체 시간 | 907.710초/316건 | 910.6048130339477 / 904.8659699080745 / 907.6600426529767 | E(split_b1,r).`performance.pipeline_seconds` · C.`total_sec` | 3회 평균 |
| 19·20 요청 지연 | 1.274초/요청 | 1.279773860388518 / 1.2701169811762842 / 1.2732141393730694 | E(split_b1,r).`inference.extraction.latency_mean_sec` · C.`extraction_latency_mean_sec` | 회차별 평균의 산술평균 |
| 19 프롬프트 처리 합계 | 318.527초 | 319.504376958 / 316.095364964 / 319.982150977 | E(split_b1,r).`inference.extraction.prompt_eval_sec_sum` · C.`extraction_prompt_eval_sec` | 3회 평균 |
| 19 생성 시간 합계 | 1231.027초 | 1230.223014983 / 1233.2735439869998 / 1229.583296989 | E(split_b1,r).`inference.extraction.token_generation_sec_sum` · C.`extraction_token_generation_sec` | 3회 평균 |
| 20·22 실패 시도 | 0회 | 0 / 0 / 0 | E(split_b1,r).`inference.extraction.failed_requests` · C.`extraction_failed` | 3회 평균 |
| 20·22 재시도 | 0회 | 0 / 0 / 0 | E(split_b1,r).`inference.extraction.retry_requests` · C.`extraction_retries` | 3회 평균 |
| 17 카테고리 TP | 675.333쌍 | 674 / 676 / 676 | V.runs.{split_b1,r2/split_b1,r3/split_b1}.recomputed.category_micro | tp · predicted−tp · gold−tp 중 해당 식 |
| 17 카테고리 FP | 247.667쌍 | 245 / 249 / 249 | V.runs.{split_b1,r2/split_b1,r3/split_b1}.recomputed.category_micro | tp · predicted−tp · gold−tp 중 해당 식 |
| 17 카테고리 FN | 129.667쌍 | 131 / 129 / 129 | V.runs.{split_b1,r2/split_b1,r3/split_b1}.recomputed.category_micro | tp · predicted−tp · gold−tp 중 해당 식 |

### joint_b1 · 회차별 원본과 평균

| 장표·주장 | 장표 표기값 | 원본값·집계 방식 | 근거 파일·위치 | 계산식 또는 확인 사항 |
|---|---|---|---|---|
| 17·23–24 카테고리 P | 69.138% | 0.6939571150097466 / 0.6856866537717602 / 0.6944990176817288 | E(joint_b1,r).`evaluation.overall.category_micro.precision` · C.`category_micro_precision` | 3회 평균 × 100 |
| 17·23–24 카테고리 R | 88.116% | 0.884472049689441 / 0.8807453416149068 / 0.8782608695652174 | E(joint_b1,r).`evaluation.overall.category_micro.recall` · C.`category_micro_recall` | 3회 평균 × 100 |
| 17·23–24 카테고리 F1 | 77.481% | 0.7777170944838887 / 0.7710712343665036 / 0.775644541963796 | E(joint_b1,r).`evaluation.overall.category_micro.f1` · C.`category_micro_f1` | 3회 평균 × 100 |
| 16·23–24 카테고리 macro F1 | 74.330% | 0.747047698627909 / 0.7394932629053559 / 0.7433595119652111 | E(joint_b1,r).`evaluation.overall.category_macro.f1` · C.`category_macro_f1` | 3회 평균 × 100 |
| 18·20 조건부 감정 macro F1 | 70.148% | 0.6965557954580324 / 0.7066430238672162 / 0.7012419426561212 | E(joint_b1,r).`evaluation.overall.sentiment_macro_on_matched_categories.f1` · C.`sentiment_macro_f1` | 3회 평균 × 100 |
| 18 조건부 채점 쌍 | 709.333쌍 | 712 / 709 / 707 | E(joint_b1,r).`evaluation.overall.sentiment_evaluated_pairs` · C.`sentiment_pairs` | 3회 평균 |
| 18·20 완전 일치 micro F1 | 58.183% | 0.5800109229929002 / 0.5829255029907559 / 0.5825562260010971 | E(joint_b1,r).`evaluation.overall.joint_micro.f1` · C.`joint_micro_f1` | 3회 평균 × 100 |
| 19·20·26 추출 요청 | 316회 | 316 / 316 / 316 | E(joint_b1,r).`inference.extraction.requests` · C.`extraction_requests` | 3회 평균 |
| 19·26 추출 입력 토큰 | 166,020개 | 166020 / 166020 / 166020 | E(joint_b1,r).`inference.extraction.prompt_tokens` · C.`extraction_prompt_tokens` | 3회 평균 |
| 19·26 추출 출력 토큰 | 103,629개 | 103997 / 104022 / 102868 | E(joint_b1,r).`inference.extraction.completion_tokens` · C.`extraction_completion_tokens` | 3회 평균 |
| 19·20·26 추출 시간 | 689.718초/316건 | 691.6804383539129 / 691.1929616399575 / 686.2819277069066 | E(joint_b1,r).`performance.extraction_seconds` · C.`extraction_sec` | 3회 평균 |
| 19·26 전체 시간 | 814.691초/316건 | 816.2977423790144 / 815.7027499979595 / 812.0737322580535 | E(joint_b1,r).`performance.pipeline_seconds` · C.`total_sec` | 3회 평균 |
| 19·20 요청 지연 | 4.359초/요청 | 4.3724034171617046 / 4.367390092370569 / 4.3361550598866545 | E(joint_b1,r).`inference.extraction.latency_mean_sec` · C.`extraction_latency_mean_sec` | 회차별 평균의 산술평균 |
| 19 프롬프트 처리 합계 | 99.977초 | 99.31034299800001 / 99.929024998 / 100.69130099899999 | E(joint_b1,r).`inference.extraction.prompt_eval_sec_sum` · C.`extraction_prompt_eval_sec` | 3회 평균 |
| 19 생성 시간 합계 | 1260.461초 | 1265.682834993 / 1262.9095849930002 / 1252.7914249939997 | E(joint_b1,r).`inference.extraction.token_generation_sec_sum` · C.`extraction_token_generation_sec` | 3회 평균 |
| 20·22 실패 시도 | 0회 | 0 / 0 / 0 | E(joint_b1,r).`inference.extraction.failed_requests` · C.`extraction_failed` | 3회 평균 |
| 20·22 재시도 | 0회 | 0 / 0 / 0 | E(joint_b1,r).`inference.extraction.retry_requests` · C.`extraction_retries` | 3회 평균 |
| 17 카테고리 TP | 709.333쌍 | 712 / 709 / 707 | V.runs.{joint_b1,r2/joint_b1,r3/joint_b1}.recomputed.category_micro | tp · predicted−tp · gold−tp 중 해당 식 |
| 17 카테고리 FP | 316.667쌍 | 314 / 325 / 311 | V.runs.{joint_b1,r2/joint_b1,r3/joint_b1}.recomputed.category_micro | tp · predicted−tp · gold−tp 중 해당 식 |
| 17 카테고리 FN | 95.667쌍 | 93 / 96 / 98 | V.runs.{joint_b1,r2/joint_b1,r3/joint_b1}.recomputed.category_micro | tp · predicted−tp · gold−tp 중 해당 식 |
| 20 시간 중앙값 | 691.193초 | 691.6804383539129 / 691.1929616399575 / 686.2819277069066 | E(joint_b1,r).performance.extraction_seconds | 회차별 전체 추출시간 3개 중 가운데 값 |

### joint_b5 · 회차별 원본과 평균

| 장표·주장 | 장표 표기값 | 원본값·집계 방식 | 근거 파일·위치 | 계산식 또는 확인 사항 |
|---|---|---|---|---|
| 17·23–24 카테고리 P | 67.109% | 0.6669784845650141 / 0.6771130104463438 / 0.6691871455576559 | E(joint_b5,r).`evaluation.overall.category_micro.precision` · C.`category_micro_precision` | 3회 평균 × 100 |
| 17·23–24 카테고리 R | 88.364% | 0.8857142857142857 / 0.8857142857142857 / 0.8795031055900621 | E(joint_b5,r).`evaluation.overall.category_micro.recall` · C.`category_micro_recall` | 3회 평균 × 100 |
| 17·23–24 카테고리 F1 | 76.283% | 0.7609391675560297 / 0.767491926803014 / 0.7600644122383252 | E(joint_b5,r).`evaluation.overall.category_micro.f1` · C.`category_micro_f1` | 3회 평균 × 100 |
| 16·23–24 카테고리 macro F1 | 72.812% | 0.7262894474956754 / 0.732802849761928 / 0.725279172816309 | E(joint_b5,r).`evaluation.overall.category_macro.f1` · C.`category_macro_f1` | 3회 평균 × 100 |
| 18·20 조건부 감정 macro F1 | 72.139% | 0.7300738417845575 / 0.7132241770629895 / 0.7208710239391537 | E(joint_b5,r).`evaluation.overall.sentiment_macro_on_matched_categories.f1` · C.`sentiment_macro_f1` | 3회 평균 × 100 |
| 18 조건부 채점 쌍 | 711.333쌍 | 713 / 713 / 708 | E(joint_b5,r).`evaluation.overall.sentiment_evaluated_pairs` · C.`sentiment_pairs` | 3회 평균 |
| 18·20 완전 일치 micro F1 | 59.301% | 0.6008537886872999 / 0.5909580193756728 / 0.5872249060654858 | E(joint_b5,r).`evaluation.overall.joint_micro.f1` · C.`joint_micro_f1` | 3회 평균 × 100 |
| 19·20·26 추출 요청 | 64.333회 | 65 / 64 / 64 | E(joint_b5,r).`inference.extraction.requests` · C.`extraction_requests` | 3회 평균 |
| 19·26 추출 입력 토큰 | 75,128개 | 75888 / 74748 / 74748 | E(joint_b5,r).`inference.extraction.prompt_tokens` · C.`extraction_prompt_tokens` | 3회 평균 |
| 19·26 추출 출력 토큰 | 116,167.333개 | 136586 / 105933 / 105983 | E(joint_b5,r).`inference.extraction.completion_tokens` · C.`extraction_completion_tokens` | 3회 평균 |
| 19·20·26 추출 시간 | 710.636초/316건 | 855.7682203070726 / 637.5153507810319 / 638.6247854629764 | E(joint_b5,r).`performance.extraction_seconds` · C.`extraction_sec` | 3회 평균 |
| 19·26 전체 시간 | 833.795초/316건 | 978.1380771569675 / 757.241589250043 / 766.0050562770339 | E(joint_b5,r).`performance.pipeline_seconds` · C.`total_sec` | 3회 평균 |
| 19·20 요청 지연 | 22.053초/요청 | 26.3231547156116 / 19.91991951936143 / 19.915361202616623 | E(joint_b5,r).`inference.extraction.latency_mean_sec` · C.`extraction_latency_mean_sec` | 회차별 평균의 산술평균 |
| 19 프롬프트 처리 합계 | 29.390초 | 30.100180999 / 28.880989999999997 / 29.189593999999996 | E(joint_b5,r).`inference.extraction.prompt_eval_sec_sum` · C.`extraction_prompt_eval_sec` | 3회 평균 |
| 19 생성 시간 합계 | 1383.416초 | 1673.154232999 / 1238.8530409969999 / 1238.2408239989998 | E(joint_b5,r).`inference.extraction.token_generation_sec_sum` · C.`extraction_token_generation_sec` | 3회 평균 |
| 20·22 실패 시도 | 0.333회 | 1 / 0 / 0 | E(joint_b5,r).`inference.extraction.failed_requests` · C.`extraction_failed` | 3회 평균 |
| 20·22 재시도 | 0.333회 | 1 / 0 / 0 | E(joint_b5,r).`inference.extraction.retry_requests` · C.`extraction_retries` | 3회 평균 |
| 17 카테고리 TP | 711.333쌍 | 713 / 713 / 708 | V.runs.{joint_b5,r2/joint_b5,r3/joint_b5}.recomputed.category_micro | tp · predicted−tp · gold−tp 중 해당 식 |
| 17 카테고리 FP | 348.667쌍 | 356 / 340 / 350 | V.runs.{joint_b5,r2/joint_b5,r3/joint_b5}.recomputed.category_micro | tp · predicted−tp · gold−tp 중 해당 식 |
| 17 카테고리 FN | 93.667쌍 | 92 / 92 / 97 | V.runs.{joint_b5,r2/joint_b5,r3/joint_b5}.recomputed.category_micro | tp · predicted−tp · gold−tp 중 해당 식 |
| 20 시간 중앙값 | 638.625초 | 855.7682203070726 / 637.5153507810319 / 638.6247854629764 | E(joint_b5,r).performance.extraction_seconds | 회차별 전체 추출시간 3개 중 가운데 값 |

### joint_b10 · 회차별 원본과 평균

| 장표·주장 | 장표 표기값 | 원본값·집계 방식 | 근거 파일·위치 | 계산식 또는 확인 사항 |
|---|---|---|---|---|
| 17·23–24 카테고리 P | 66.631% | 0.6695568400770713 / 0.6587901701323251 / 0.6705767350928641 | E(joint_b10,r).`evaluation.overall.category_micro.precision` · C.`category_micro_precision` | 3회 평균 × 100 |
| 17·23–24 카테고리 R | 86.046% | 0.8633540372670807 / 0.8658385093167702 / 0.8521739130434782 | E(joint_b10,r).`evaluation.overall.category_micro.recall` · C.`category_micro_recall` | 3회 평균 × 100 |
| 17·23–24 카테고리 F1 | 75.100% | 0.7542051003798156 / 0.7482555018786903 / 0.75054704595186 | E(joint_b10,r).`evaluation.overall.category_micro.f1` · C.`category_micro_f1` | 3회 평균 × 100 |
| 16·23–24 카테고리 macro F1 | 70.561% | 0.7098301376750208 / 0.69914893792364 / 0.7078604569383872 | E(joint_b10,r).`evaluation.overall.category_macro.f1` · C.`category_macro_f1` | 3회 평균 × 100 |
| 18·20 조건부 감정 macro F1 | 70.170% | 0.6948485564824841 / 0.7041121445443564 / 0.7061438911697088 | E(joint_b10,r).`evaluation.overall.sentiment_macro_on_matched_categories.f1` · C.`sentiment_macro_f1` | 3회 평균 × 100 |
| 18 조건부 채점 쌍 | 692.667쌍 | 695 / 697 / 686 | E(joint_b10,r).`evaluation.overall.sentiment_evaluated_pairs` · C.`sentiment_pairs` | 3회 평균 |
| 18·20 완전 일치 micro F1 | 56.597% | 0.5632121540965815 / 0.5646806226516371 / 0.5700218818380743 | E(joint_b10,r).`evaluation.overall.joint_micro.f1` · C.`joint_micro_f1` | 3회 평균 × 100 |
| 19·20·26 추출 요청 | 32회 | 32 / 32 / 32 | E(joint_b10,r).`inference.extraction.requests` · C.`extraction_requests` | 3회 평균 |
| 19·26 추출 입력 토큰 | 60,059개 | 60059 / 60059 / 60059 | E(joint_b10,r).`inference.extraction.prompt_tokens` · C.`extraction_prompt_tokens` | 3회 평균 |
| 19·26 추출 출력 토큰 | 108,062개 | 107717 / 111560 / 104909 | E(joint_b10,r).`inference.extraction.completion_tokens` · C.`extraction_completion_tokens` | 3회 평균 |
| 19·20·26 추출 시간 | 653.215초/316건 | 651.1658292498905 / 677.090372178005 / 631.389086128911 | E(joint_b10,r).`performance.extraction_seconds` · C.`extraction_sec` | 3회 평균 |
| 19·26 전체 시간 | 772.752초/316건 | 771.2290714699775 / 796.2669730369234 / 750.7589038360165 | E(joint_b10,r).`performance.pipeline_seconds` · C.`total_sec` | 3회 평균 |
| 19·20 요청 지연 | 40.441초/요청 | 40.302312361163786 / 41.7657168959704 / 39.25516671776131 | E(joint_b10,r).`inference.extraction.latency_mean_sec` · C.`extraction_latency_mean_sec` | 회차별 평균의 산술평균 |
| 19 프롬프트 처리 합계 | 20.031초 | 20.249490998000002 / 19.869479997000003 / 19.975466999000005 | E(joint_b10,r).`inference.extraction.prompt_eval_sec_sum` · C.`extraction_prompt_eval_sec` | 3회 평균 |
| 19 생성 시간 합계 | 1269.067초 | 1264.422604 / 1311.5505549989998 / 1231.227531 | E(joint_b10,r).`inference.extraction.token_generation_sec_sum` · C.`extraction_token_generation_sec` | 3회 평균 |
| 20·22 실패 시도 | 0회 | 0 / 0 / 0 | E(joint_b10,r).`inference.extraction.failed_requests` · C.`extraction_failed` | 3회 평균 |
| 20·22 재시도 | 0회 | 0 / 0 / 0 | E(joint_b10,r).`inference.extraction.retry_requests` · C.`extraction_retries` | 3회 평균 |
| 17 카테고리 TP | 692.667쌍 | 695 / 697 / 686 | V.runs.{joint_b10,r2/joint_b10,r3/joint_b10}.recomputed.category_micro | tp · predicted−tp · gold−tp 중 해당 식 |
| 17 카테고리 FP | 347쌍 | 343 / 361 / 337 | V.runs.{joint_b10,r2/joint_b10,r3/joint_b10}.recomputed.category_micro | tp · predicted−tp · gold−tp 중 해당 식 |
| 17 카테고리 FN | 112.333쌍 | 110 / 108 / 119 | V.runs.{joint_b10,r2/joint_b10,r3/joint_b10}.recomputed.category_micro | tp · predicted−tp · gold−tp 중 해당 식 |
| 20 시간 중앙값 | 651.166초 | 651.1658292498905 / 677.090372178005 / 631.389086128911 | E(joint_b10,r).performance.extraction_seconds | 회차별 전체 추출시간 3개 중 가운데 값 |

### 최적화 변화량과 예외 기록

| 장표·주장 | 장표 표기값 | 원본값·집계 방식 | 근거 파일·위치 | 계산식 또는 확인 사항 |
|---|---|---|---|---|
| 18–22 split_b1 → joint_b1, extraction_requests | 74.598% 감소율 | 1244.0 → 316.0 | C.extraction_requests, run=mean · D.extraction_requests_reduction_pct, basis=mean | 100×(1−후/전), 음수이면 증가 |
| 18–22 split_b1 → joint_b1, extraction_prompt_tokens | 47.084% 감소율 | 313744.0 → 166020.0 | C.extraction_prompt_tokens, run=mean · D.extraction_prompt_tokens_reduction_pct, basis=mean | 100×(1−후/전), 음수이면 증가 |
| 18–22 split_b1 → joint_b1, extraction_completion_tokens | -20.773% 감소율 | 85804.66666666667 → 103629.0 | C.extraction_completion_tokens, run=mean · D.extraction_completion_tokens_reduction_pct, basis=mean | 100×(1−후/전), 음수이면 증가 |
| 18–22 split_b1 → joint_b1, extraction_sec | 13.036% 감소율 | 793.1096514036568 → 689.7184425669257 | C.extraction_sec, run=mean · D.extraction_sec_reduction_pct, basis=mean | 100×(1−후/전), 음수이면 증가 |
| 18–22 split_b1 → joint_b1, total_sec | 10.248% 감소율 | 907.710275198333 → 814.6914082116758 | C.total_sec, run=mean · D.total_sec_reduction_pct, basis=mean | 100×(1−후/전), 음수이면 증가 |
| 18–22 split_b1 → joint_b1, extraction_sec | 1.150배 | 793.1096514036568 → 689.7184425669257 | C.extraction_sec, run=mean · D.extraction_speedup, basis=mean | 전/후 |
| 18–22 split_b1 → joint_b1, joint_micro_f1 | 1.817%p | 0.5636562370076311 → 0.5818308839949178 | C.joint_micro_f1, run=mean · D.joint_micro_f1_change_pp, basis=mean | 100×(후−전) |
| 18–22 joint_b1 → joint_b5, extraction_requests | 79.641% 감소율 | 316.0 → 64.33333333333333 | C.extraction_requests, run=mean · D.extraction_requests_reduction_pct, basis=mean | 100×(1−후/전), 음수이면 증가 |
| 18–22 joint_b1 → joint_b5, extraction_prompt_tokens | 54.748% 감소율 | 166020.0 → 75128.0 | C.extraction_prompt_tokens, run=mean · D.extraction_prompt_tokens_reduction_pct, basis=mean | 100×(1−후/전), 음수이면 증가 |
| 18–22 joint_b1 → joint_b5, extraction_completion_tokens | -12.099% 감소율 | 103629.0 → 116167.33333333333 | C.extraction_completion_tokens, run=mean · D.extraction_completion_tokens_reduction_pct, basis=mean | 100×(1−후/전), 음수이면 증가 |
| 18–22 joint_b1 → joint_b5, extraction_sec | -3.033% 감소율 | 689.7184425669257 → 710.6361188503603 | C.extraction_sec, run=mean · D.extraction_sec_reduction_pct, basis=mean | 100×(1−후/전), 음수이면 증가 |
| 18–22 joint_b1 → joint_b5, total_sec | -2.345% 감소율 | 814.6914082116758 → 833.7949075613482 | C.total_sec, run=mean · D.total_sec_reduction_pct, basis=mean | 100×(1−후/전), 음수이면 증가 |
| 18–22 joint_b1 → joint_b5, extraction_sec | 0.971배 | 689.7184425669257 → 710.6361188503603 | C.extraction_sec, run=mean · D.extraction_speedup, basis=mean | 전/후 |
| 18–22 joint_b1 → joint_b5, joint_micro_f1 | 1.118%p | 0.5818308839949178 → 0.5930122380428196 | C.joint_micro_f1, run=mean · D.joint_micro_f1_change_pp, basis=mean | 100×(후−전) |
| 18–22 joint_b1 → joint_b10, extraction_requests | 89.873% 감소율 | 316.0 → 32.0 | C.extraction_requests, run=mean · D.extraction_requests_reduction_pct, basis=mean | 100×(1−후/전), 음수이면 증가 |
| 18–22 joint_b1 → joint_b10, extraction_prompt_tokens | 63.824% 감소율 | 166020.0 → 60059.0 | C.extraction_prompt_tokens, run=mean · D.extraction_prompt_tokens_reduction_pct, basis=mean | 100×(1−후/전), 음수이면 증가 |
| 18–22 joint_b1 → joint_b10, extraction_completion_tokens | -4.278% 감소율 | 103629.0 → 108062.0 | C.extraction_completion_tokens, run=mean · D.extraction_completion_tokens_reduction_pct, basis=mean | 100×(1−후/전), 음수이면 증가 |
| 18–22 joint_b1 → joint_b10, extraction_sec | 5.292% 감소율 | 689.7184425669257 → 653.2150958522689 | C.extraction_sec, run=mean · D.extraction_sec_reduction_pct, basis=mean | 100×(1−후/전), 음수이면 증가 |
| 18–22 joint_b1 → joint_b10, total_sec | 5.148% 감소율 | 814.6914082116758 → 772.7516494476391 | C.total_sec, run=mean · D.total_sec_reduction_pct, basis=mean | 100×(1−후/전), 음수이면 증가 |
| 18–22 joint_b1 → joint_b10, extraction_sec | 1.056배 | 689.7184425669257 → 653.2150958522689 | C.extraction_sec, run=mean · D.extraction_speedup, basis=mean | 전/후 |
| 18–22 joint_b1 → joint_b10, joint_micro_f1 | -1.586%p | 0.5818308839949178 → 0.5659715528620977 | C.joint_micro_f1, run=mean · D.joint_micro_f1_change_pp, basis=mean | 100×(후−전) |
| 19 Split 추출 호출 분해 | 316 + 928 = 1,244회 | SemExtractCategory 316/316/316, SemSentiment 924/930/930 | E(split_b1,r).steps[].step·requests, 같은 위치 Summary.jsonl | 316 + mean(924,930,930) |
| 20 배치 5 r1 복구 | 실패 1회, 재시도 1회, 출력 31,628토큰, 지연 413.830초 | seq 63 attempt=1 length / TruncatedReply, latency=413.8303097420139. seq 65 attempt=2 stop, latency=30.019856480997987, ok=True | S/joint_b5/requests.csv의 seq·attempt·finish_reason·ok·completion_tokens·latency, E(joint_b5,r1).status | 반복 생성은 analysis.md §2의 해석, 절단·길이·재시도는 로그로 확인. status=completed_with_failures, failed_extraction_reviews=0 |
| 20 r1이 평균에 미친 영향 | 전체 710.636초 / r2·r3만 638.070초 | 710.6361188503603 / 638.0700681220042 | E(joint_b5,r).performance.extraction_seconds | 두 평균 차 72.566초. 참고용 비교이며, 병렬 실행에서 실패 지연 전체를 총시간에서 빼지 않음 |
| 13 배치 매칭 | 마지막 1 / 6건 | r1: joint_b5 batch=63, joint_b10 batch=31. size=1/6 | S/joint_b5/batch_log.csv, S/joint_b10/batch_log.csv. E.batching.missing·duplicated·unexpected | 논리 배치 수와 HTTP 시도 수 구분. 배치 5 r1은 논리 배치 64, 실제 HTTP 시도 65 |

### Join 시점 최적화

| 장표·주장 | 장표 표기값 | 원본값·집계 방식 | 근거 파일·위치 | 계산식 또는 확인 사항 |
|---|---|---|---|---|
| 14·21 결합 왼쪽 행 | 316 → 100행 | 316 → 100 | J.strategies.early_join / late_join.join_left_rows | 감소율 100×(1−후/전)=68.354% |
| 14·21 중간 테이블 크기 합계 | 6.692 → 3.360MB | 6692301 → 3359544 | J.strategies.early_join / late_join.intermediate_bytes_sum | bytes ÷ 1,000,000. 감소율 100×(1−후/전)=49.800% |
| 14·21 Join 중앙값 | 2.921 → 2.326ms | 2.921431 → 2.326005 | J.strategies.early_join / late_join.timing.join.median_ms | 감소율 100×(1−후/전)=20.381% |
| 14·21 관계형 구간 중앙값 | 16.038 → 11.190ms | 16.037758500000002 → 11.189599999999999 | J.strategies.early_join / late_join.timing.total.median_ms | 감소율 100×(1−후/전)=30.230% |
| 21 반복과 동일성 | 각 300회, 100행×14열 값·해시 일치 | repeats=300, warmup_rounds=20, rows=[100,100], columns 길이=14, equal=true, hash_equal=true | J.order·scope·llm_run·equivalence_early_vs_late·late_vs_original_aggregate | 같은 joint_b1 r1의 출력 재생. Late 핵심 집계도 원래 집계와 일치. 소요시간 차=16.0377585−11.1896=4.848ms |
| 14·21 메모리 범위 | 공통 부가정보 20행, 기업당 1행 | early: after_join+aspects+picked+grouped. late: aspects+picked+grouped+aggregated | J.one_to_many_check.company_info_rows·company_info_unique_ids, J.strategies.*.intermediate_tables·intermediate_bytes | 최종 결과 제외. 크기 합은 메모리 스냅숏 합산으로 피크 RSS와 다름 |

### 부록 스코어·환경과 기존 자료 차이

| 장표·주장 | 장표 표기값 | 원본값·집계 방식 | 근거 파일·위치 | 계산식 또는 확인 사항 |
|---|---|---|---|---|
| 23–24 카테고리별 표 | 5개 방식 × 5개 카테고리 | 정답 support 239 / 176 / 90 / 211 / 89. 각 방식·회차 P/R/F1을 항목별 산술평균 | E(m,r).evaluation.category[카테고리].precision·recall·f1·support, K 재채점 scores.category, G | TP=round(support×R), 예측=round(TP/P), FP=예측−TP, FN=support−TP. 회차별 정수 복원 후 평균. Keyword는 고유 예측 집합으로 직접 계산 |
| 17·23–24 경영진 Precision split_b1 | 34.769% | 0.347826086956522 / 0.347619047619048 / 0.347619047619048 | E(split_b1,r).evaluation.category[경영진·경영방향].precision | analysis.md의 약 0.33은 근삿값. Keyword는 TP 39 / 예측 67 = 58.209% |
| 17·23–24 경영진 Precision joint_b1 | 31.991% | 0.326359832635983 / 0.315573770491803 / 0.317796610169492 | E(joint_b1,r).evaluation.category[경영진·경영방향].precision | analysis.md의 약 0.33은 근삿값. Keyword는 TP 39 / 예측 67 = 58.209% |
| 17·23–24 경영진 Precision joint_b5 | 33.128% | 0.320675105485232 / 0.352173913043478 / 0.320987654320988 | E(joint_b5,r).evaluation.category[경영진·경영방향].precision | analysis.md의 약 0.33은 근삿값. Keyword는 TP 39 / 예측 67 = 58.209% |
| 17·23–24 경영진 Precision joint_b10 | 33.447% | 0.343220338983051 / 0.321285140562249 / 0.338912133891213 | E(joint_b10,r).evaluation.category[경영진·경영방향].precision | analysis.md의 약 0.33은 근삿값. Keyword는 TP 39 / 예측 67 = 58.209% |
| 25 감정 혼동행렬 | 긍정 / 부정 / 혼합 순서 | 표의 각 셀은 조건부 쌍 수, 행=실제, 열=예측. 각 행렬 합계는 해당 실행의 채점 쌍 수 | E(m,r1).evaluation.confusion[실제][예측] 및 evaluation.overall.sentiment_evaluated_pairs, Keyword 재채점 scores.confusion | 행렬은 r1 정수 건수. 18장의 점수는 회차별 macro F1 평균으로 별도 집계 |
| 26 회차별 비용 | 표의 12행 | 각 회차의 개별 비용. 원본 숫자는 위 조건별 검증표에 수록 | E(m,r).inference.extraction의 requests·prompt_tokens·completion_tokens·seconds, E.run.sec. 각 requests.csv의 stage | 토큰은 추출 요청별 합산, 전체 시간은 로딩부터 집계까지의 실제 경과 |
| 15·28 실험 환경 | A6000 한 장 / qwen3.5-9b-32k / 3회 / 동시 요청 2 | runtime.gpus, ollama.version=0.40.21, running_models.models[].context_length=32768, run.workers=2, temperature=0, cache_enabled=false | S/runtime.json의 per_experiment 및 E(m,r)의 runtime·run.params·warmup, S/analysis.md §0 | 응답 캐시와 서버 프롬프트 접두부 캐시는 별개. 추출·집계 실측, 결합은 재생 조건 |
| 기획 → 구현 | Join 시점 최적화 / 혼합 / 그룹 요약 | 기획서는 Filter pushdown, 중립, issue_id 기반 공통 쟁점을 제안 | docs/team17_proposal.pdf p.2 · J.scope, src/semreview/semantic.py의 CategorySummary·SemIssueGroup, data.py의 SENTIMENTS | 실험 변수는 결합 위치, 실제 클래스는 긍정·부정·혼합, 실제 결과는 기업×카테고리별 요약·상반 의견 |
| 분석 문서·기존 표 → 장표 | 비율 ×100 후 셋째 자리 반올림 | analysis.md에서 Split 출력 85,805 및 추출시간 793.11초. 실제 평균은 각각 85,804.66666666667, 793.1096514036568 | C의 split_b1·run=mean, extraction_completion_tokens·extraction_sec, D의 basis=mean | 기존 tables/01–06은 제목·레이아웃 참고. 장표는 원본 기반으로 정밀도를 통일하고 Keyword 재채점 및 범위를 명시 |
| 배치 5 기대 횟수 | 평균 64.333회 | analysis.md §2의 기대 64회, r1 65회, r2·r3 64회 | E(joint_b5,r).inference.extraction.requests, S/joint_b5/requests.csv | 논리 배치 64개와 실측 HTTP 65회(r1)를 구분. 재시도 비용 포함 |
| 의뢰 참조값과 대조 | A–E의 제시 수치와 셋째 자리까지 일치 | Keyword는 재채점, 서버는 12개 회차 대조. Join은 별도 replay 결과 | K, G, E, C, D, V, J | 같은 반올림값 확인. 평균 점수 차는 반올림 전 계산하므로 표의 점수를 뺀 값과 최대 마지막 자리 차이 가능 |
