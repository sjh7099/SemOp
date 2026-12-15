# SemOp

기업 리뷰에서 카테고리별 의견과 감정을 추출하고, **기업·카테고리당 한 행**으로 집계하는 Semantic Operator 파이프라인입니다. 면접 후기 요약과 직종별 연봉도 같은 결과 표에 붙일 수 있습니다.

> 한국지엠 리뷰에서 워라밸과 조직문화에 대한 의견을 찾아, 카테고리별 긍정 비율과 주요 이유를 보여줘.

BKMS1 과제 3 · 팀 17 (서정훈, 조소소뜨, 홍예진)

## 파이프라인

```mermaid
flowchart TD
    Reviews["기업 리뷰 CSV"] --> Filter["기업·기간 필터"]
    Query["질의 조건"] --> Filter
    Query -.-> Extract["카테고리 발췌·감정 판정"]
    Filter --> Extract
    Extract --> Aggregate["기업·카테고리별 요약과 집계"]
    Aggregate --> Join["선택 자료 결합"]
    Interviews["면접 후기 · 기업별 요약"] -->|company_id| Join
    Salaries["연봉 · 직종 선택 또는 기업 평균"] -->|company_id| Join
    Join --> Output["기업·카테고리별 결과 표"]
```

세 가지 추출 방식은 모두 리뷰·카테고리별 발췌 표를 만듭니다. `SemIssueGroup`은 기업·카테고리별 글머리표 요약과 상반 의견을 만들고, 코드로 고유 리뷰와 감정별 건수를 셉니다. `aggregate`는 이 건수로 긍정 비율을 계산합니다. [파이프라인 코드](src/semreview/pipeline.py)

| 방식 | 추출·감정 처리 | 해당 구간의 LLM 요청 |
| --- | --- | --- |
| `joint` (기본) | `SemAspectExtract`에서 발췌와 감정 판정을 함께 수행한 뒤 요청 카테고리를 선택 | 리뷰당 1회 |
| `split` | `SemExtractCategory` → 요청 카테고리 선택 → `SemSentiment` | 리뷰당 1회 + 선택된 발췌 행당 1회 |
| `keyword` | 네 구역의 키워드로 카테고리를 검출하고 장점·단점 매칭으로 감정 판정 | 0회 |

`pos_ratio`는 해당 기업·카테고리의 **긍정 리뷰 수 ÷ 전체 고유 리뷰 수**입니다. 전체에는 혼합이나 감정값이 비어 있는 리뷰도 포함됩니다. 중립은 채점할 때 혼합에 포함됩니다.

면접 후기는 기업별로 중복을 제거하고, 분량이 크면 나눠 요약한 뒤 합칩니다. 연봉은 지정 직종을 사용하고, 직종을 비우면 기업의 전체 직종 평균을 우선 사용합니다. 전체 직종 행이 없으면 직종별 평균을 단순평균합니다.

## 설치와 입력 데이터

Python 3.10 이상에서 저장소 루트를 기준으로 실행합니다. 테스트는 가짜 모델과 생성한 CSV를 사용합니다.

```bash
python -m pip install -r requirements.txt
python -m pytest -q
```

CSV는 `data/`에 준비하거나 실행 옵션으로 경로를 지정합니다. `data/`, `results/`, `slurm_outputs/`는 [Git 제외 대상](.gitignore)입니다.

| 입력 | 기본 배치의 파일 | 필수 열 |
| --- | --- | --- |
| 기업 리뷰 | `data/company_reviews_dev.csv` | `company_id`, `company_name`, `review_id`, `review_text`, `date` |
| 평가 라벨 (선택) | 기본값은 리뷰 CSV와 동일 | `review_id`, `review_category`, 카테고리별 감정 열 5개 |
| 면접 후기 (선택) | `data/interview_reviews_dev.csv` | `company_id`, `company_name`, `question_and_answer` |
| 연봉 (선택) | `data/company_salary_dev.csv` | `company_id`, `company_name`, `occupation_level_1`, `occupation_level_2`, `average_salary` |

- `review_id`로 리뷰와 라벨을 연결하고, `company_id`로 리뷰에 면접·연봉을 붙입니다. `date`는 `2025-03` 같은 연월을 받을 수 있습니다.
- 면접과 연봉의 한글 헤더 `질문 및 답변`, `1차직종`, `2차직종`, `평균연봉`도 지원합니다.
- 카테고리는 보상·복지, 워라밸, 성장·승진, 조직문화, 경영진·경영방향입니다. `review_category`에 `워라밸; 조직문화`처럼 적고, 각 감정 열에는 긍정·부정·혼합·중립 중 하나를 적습니다. 해당 주제가 없으면 그 열을 비웁니다.
- 리뷰의 `[요약]`, `[장점]`, `[단점]`, `[경영진에게 바라는 점]` 구역은 별도 열로도 읽습니다. `keyword`는 요약이나 경영진에게 바라는 점에서만 찾은 카테고리의 감정을 비워 둡니다. 정답 라벨은 채점 단계에서 따로 읽습니다.

## Slurm에서 질의 실행

[배치 스크립트](scripts/slurm_run.sh) 상단에서 클러스터의 GPU 설정과 `PYTHON_BIN`, `OLLAMA_DIR`를 맞춥니다. 배치는 `OLLAMA_DIR/bin/ollama`에서 서버를 시작하고 `OLLAMA_DIR/models`의 모델을 사용합니다. `qwen3.5-9b-32k`가 없으면 기본 모델 `qwen3.5:9b`를 사용해 [Modelfile](scripts/Modelfile)의 32K 컨텍스트 모델을 등록합니다. 이후 모델을 예열하고 질의를 실행합니다.

| 설정 | 용도 |
| --- | --- |
| `COMPANY`, `CATEGORIES`, `SINCE`, `UNTIL` | 대상 기업, 쉼표로 구분한 카테고리, 기간의 양 끝을 포함하는 연도 또는 연월 |
| `QUERY_TEMPLATE`, `QUERY` | 기본 질의 문장과 자연어 질의 |
| `REVIEWS_CSV`, `LABELS_CSV` | 리뷰와 라벨 파일. 라벨 없는 실행은 `LABELS_CSV=""` |
| `INTERVIEW_CSV`, `SALARY_CSV` | 선택한 보충 자료. 사용을 건너뛰려면 스크립트에서 빈 문자열로 지정 |
| `OCCUPATION_LEVEL_1`, `OCCUPATION_LEVEL_2` | 연봉 조회에 사용할 1차·2차 직종 |
| `CACHE_SEED`, `OUTPUT_DIR` | 복사할 기존 캐시와 작업별 출력 경로. 빈 캐시로 시작하려면 `CACHE_SEED=""` |

기본 실행은 스크립트의 설정값을 `QUERY_TEMPLATE`에 치환해 한국지엠의 워라밸·조직문화를 분석합니다. `QUERY`에 자연어 질의를 적으면 모델이 기업·기간·카테고리와 연봉 직종 조건을 해석합니다.

```bash
mkdir -p slurm_outputs
sbatch scripts/slurm_run.sh
```

이미 실행 중인 Ollama에 `qwen3.5-9b-32k` 모델이 등록돼 있으면 [Python 실행기](scripts/run_query.py)도 직접 사용할 수 있습니다.

```bash
python scripts/run_query.py --company 한국지엠 --categories 워라밸 조직문화 \
  --out results/local_joint
```

## 추출 방식 비교 실험

팀 개발셋은 기업 20곳의 리뷰 100건입니다. 아래 명령은 이 리뷰와 같은 라벨로 세 방식을 비교하며, 전체 기업·기간과 카테고리 5개를 사용합니다. `keyword`는 규칙 기반 품질 기준선이고, `split`은 `joint`의 호출 통합 효과를 비교하는 기준선입니다.

```bash
mkdir -p slurm_outputs
for extractor in keyword split joint; do
  sbatch scripts/slurm_run.sh python -u scripts/run_query.py \
    --data data/company_reviews_dev.csv \
    --labels data/company_reviews_dev.csv \
    --extractor "$extractor" \
    --out "results/dev100_$extractor"
done
```

시간과 비용을 비교할 때는 모델·GPU 종류·작업자 수를 맞추고 반복마다 다른 출력 폴더를 사용합니다. 위 비교는 면접·연봉 옵션을 생략하고 SQLite 캐시를 끕니다. `keyword`도 최종 카테고리 요약에 LLM을 사용하므로, 추출 단계 비용과 전체 비용을 함께 확인합니다.

## 결과와 채점

### 전체 기업 joint 평가

`scripts/run_joint_benchmark.py`는 기존 `SemAspectExtract`의 joint 파이프라인을
전체 기업·전체 기간·카테고리 5개에 실행합니다. 기업별 점수를 평균내지 않고 전체
리뷰를 합쳐 카테고리 micro/macro Precision·Recall·F1, 감정 macro Precision·Recall·F1과
정확도를 계산합니다. 카테고리와 감정을 모두 맞혀야 정답인 `joint_micro`도 함께
저장하여 카테고리 누락과 모델 호출 실패를 반영합니다.

```bash
# LLM 호출 없이 데이터·라벨 검사
python scripts/run_joint_benchmark.py \
  --data '../최종 dataset/company_reviews_final.csv' \
  --label-policy complete-only --check-only

# 실행 중인 Ollama를 사용한 전체 기업 평가
python scripts/run_joint_benchmark.py \
  --data '../최종 dataset/company_reviews_final.csv' \
  --label-policy complete-only --out results/joint_final
```

기본 라벨 정책은 `error`입니다. `미완료` 또는 언급 카테고리의 빈 감정값이 있으면
LLM 호출 전에 중단합니다. `complete-only`를 명시하면 미완료 리뷰 전체를 제외하고
카테고리·감정을 같은 표본으로 평가합니다. JSON에 전체·제외·평가 리뷰 수와 기업
수를 기록하므로, 부분 평가를 전체 594건의 평가로 해석하지 않도록 확인합니다.
완성된 라벨 파일에는 `--label-policy complete-only`를 생략해도 됩니다.

실행 결과 폴더에는 `summary.json`, 기존과 호환되는 `Summary.jsonl`, 단계별 CSV,
`evaluated_review_ids.csv`가 저장됩니다. `summary.json`은 전체 기업 통합 지표,
추출 단계/전체 파이프라인 시간·처리량·LLM 사용량, 실패 수, 데이터·코드 SHA-256,
모델 설정과 패키지 버전을 포함합니다. 기존 결과가 있는 폴더에는 덮어쓰지 않습니다.

응답 캐시는 사용하지 않으며 첫 리뷰로 모델을 예열한 호출은 별도로 기록하고
측정에서 제외합니다. 시간은 데이터 로딩부터 리뷰 파이프라인 완료까지이며 평가·저장은
제외합니다. 면접 요약·연봉 조인은 비교 실험에 포함하지 않습니다. 정훈의 split/keyword
결과와 비교할 때 데이터 표본, 모델, GPU, workers, 예열·캐시 조건을 맞춥니다.

Slurm에서는 서버에 데이터 파일을 준비한 뒤 기존 배치 스크립트로 실행할 수 있습니다.

```bash
mkdir -p slurm_outputs
sbatch scripts/slurm_run.sh python -u scripts/run_joint_benchmark.py \
  --data data/company_reviews_final.csv \
  --label-policy complete-only --out results/joint_final
```

### Joint 실측 결과 (2026-12-11)

[전체 측정 결과](results/joint_final/summary.json) ·
[실행 환경](results/joint_final/runtime.json) ·
[독립 검산 결과](results/joint_final/verification.json)

최종 CSV 594건 중 미완료 감정이 있는 283건을 제외한 **20개 기업·311개 리뷰**를
합쳐 평가했습니다. 원래 dev 97건과 test 214건의 합계이므로 별도 test-only 성능은
아닙니다. 중립은 기존 팀 기준에 따라 혼합으로 합쳤습니다.

| 평가 대상 | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| 카테고리 추출 micro | 0.6963 | 0.8878 | 0.7805 |
| 카테고리 추출 macro | 0.6994 | 0.8632 | 0.7530 |
| 감정 분류 macro (카테고리 일치 쌍) | 0.6994 | 0.7168 | 0.6899 |
| 카테고리·감정 동시 정답 micro | 0.5163 | 0.6583 | 0.5787 |

감정 정확도는 카테고리가 일치한 704쌍에서 74.15%입니다. 발췌의 원문 포함률은
85.95%이며, 이는 발췌의 의미적 타당성을 판정한 값은 아닙니다. 정답 카테고리 793쌍에
대해 1,011쌍을 예측했고 704쌍이 일치했습니다. 특히 경영진·경영방향의 precision은
0.3333, 혼합 감정의 F1은 0.4357로, 카테고리 과다 추출과 혼합 감정 구분이 주요
개선 지점입니다. 이 수치는 이번 고정 프롬프트의 측정 결과이며 평가 데이터를 보고
프롬프트를 재조정하지 않았습니다.

| 측정 | 값 |
| --- | ---: |
| joint 추출 시간 | 3,943.67초 (약 65분 44초) |
| 전체 리뷰 파이프라인 시간 | 4,664.94초 (약 77분 45초) |
| 전체 처리량 | 약 4.00 리뷰/분 |
| 추출 LLM 호출 | 311회 |
| 요약 포함 전체 LLM 호출 | 411회 |
| 전체 입력 / 출력 토큰 | 233,959 / 115,620 |
| 실패 / 캐시 적중 | 0 / 0 |

Apple M5·16 GiB에서 Ollama 0.40.21, Qwen3.5 9B **Q4_K_M**, Metal GPU,
32,768 컨텍스트, workers=2/서버 병렬=2로 실행했습니다. 예열 1회(22.36초)는
위 시간·호출·토큰 합계에서 제외했습니다. 서버의 412개 HTTP 응답(예열 포함)은
모두 성공했고 컨텍스트 잘림은 없었습니다. GPU 서버에서 수행한 split/keyword와
속도를 직접 비교하려면 동일한 장비와 실행 조건에서 다시 측정해야 합니다.

로컬 재현 시 모델 형식을 고정하려면 `qwen3.5:9b-q4_K_M`을 받아,
`FROM qwen3.5:9b-q4_K_M`과 `PARAMETER num_ctx 32768`로 모델을 생성합니다.
Ollama 서버의 `OLLAMA_NUM_PARALLEL=2` 설정과 아래 명령의 `--workers 2`를 맞춥니다.

```bash
python scripts/run_joint_benchmark.py \
  --data '../최종 dataset/company_reviews_final.csv' \
  --label-policy complete-only --workers 2 \
  --base-url http://127.0.0.1:11435/v1 --out results/joint_local_repeat
```

측정 요약 JSON 4개만 Git에 포함합니다. 리뷰 원문이 담긴 단계별 CSV와 모델 파일은
로컬에 보관합니다.

`--out` 폴더에는 입력 질의 `question.txt`, 단계별 CSV, `Summary.jsonl`과 최종 결과 표 `final_table.csv`가 저장됩니다. 감정별 리뷰 수와 불확실 판정 수, 면접 후기 수는 단계별 CSV에서 확인할 수 있습니다. 기본 배치의 결과는 `results/test_한국지엠_bullets-<job_id>/`에 저장됩니다.

Slurm 출력은 `slurm_outputs/semreview-<job_id>.out`, Ollama 로그는 `slurm_outputs/ollama-<job_id>.log`에서 확인할 수 있습니다.

| `Summary.jsonl` 레코드 | 내용 |
| --- | --- |
| `run` | 모델·추출 방식·데이터·카테고리, 전체 실행 시간과 LLM 집계 |
| `step` | 단계별 입력·출력 행 수, 시간, 요청·응답·캐시 적중·실패, 입력·출력 토큰 |
| `evaluation` | `--labels`로 채점한 Precision·Recall·F1, 채점 쌍 수, 감정 정확도·혼동행렬, 발췌 충실도 |

`requests`는 캐시 미적중 후 모델 클라이언트를 호출한 횟수이고 `calls`는 응답을 받은 횟수입니다. 전체 시간 `run.sec`은 데이터 로딩부터 최종 표 생성까지 측정합니다. Ollama 예열이 끝난 뒤 측정을 시작하고 채점과 파일 저장 전에 종료합니다.

채점은 `SemIssueGroup` 직전의 발췌 표를 사용합니다. 카테고리는 `(review_id, category)` 쌍을 비교하고, 감정은 카테고리를 맞히고 감정값을 낸 쌍에서 비교합니다. 감정 macro F1과 함께 채점 쌍 수도 확인하세요. 발췌 충실도는 공백을 무시한 원문 포함 검사이며, 현재 구현에서는 빈 발췌도 통과할 수 있습니다. [채점 코드](src/semreview/evaluate.py)

개발셋에서 `keyword`의 검출 범위를 장점·단점에서 네 구역으로 넓히면 카테고리 micro Precision은 0.9205에서 0.8868로 낮아지고, Recall은 0.5848에서 0.6787로, F1은 0.7152에서 0.7689로 높아집니다. 감정 macro F1은 장점·단점으로 판정하고 채점한 162쌍에서 0.6318입니다.

## 서버 최적화 실험 (Split vs Joint, 마이크로 배치, Join 시점)

과제 R4·R5용 최적화 전후 비교입니다. 같은 GPU 한 장에서 같은 모델과 설정으로 실험을 순차 실행하고, 정확도와 비용을 같은 기준으로 잽니다. 결과 해석은 [analysis.md](results/server_optimization/analysis.md), 발표용 표는 [tables/](results/server_optimization/tables/)에 있습니다.

| 실험 | 비교 | 실행 단위 |
| --- | --- | --- |
| A. 호출 구성 | `split` (SemExtractCategory → SemSentiment) vs `joint` (SemAspectExtract) | `split_b1`, `joint_b1` |
| B. 마이크로 배치 | joint 리뷰 1건 vs 5건 vs 10건을 LLM 요청 1회에 처리 (`SemAspectExtractBatch`) | `joint_b1`, `joint_b5`, `joint_b10` |
| C. Join 시점 | 면접 요약·연봉을 리뷰 분석 전에 결합(Early) vs 집계 후 결합(Late) | `early_join`, `late_join` |

**평가 표본 (`valid-only`)**: 유효한 감정 라벨(긍정·부정·혼합·중립)이 하나라도 있는 리뷰 316건(기업 20곳)을 평가합니다. 미완료 카테고리는 정답과 예측 양쪽에서 제외(마스킹)하므로 FP나 FN이 되지 않습니다. 정답 쌍은 805개이고 마스킹된 칸은 5개입니다. 기존 `complete-only`(311건)는 그대로 남아 있습니다. 채점은 기존 `score`·`overall_scores`를 그대로 사용하며, 20개 기업의 리뷰를 합쳐 계산합니다.

**계측**: `ExperimentLLM`은 기존 `LLM`을 상속하고 요청마다 클라이언트 지연시간, 토큰, 재시도, 실패를 기록합니다. 기본 전송은 Ollama 네이티브 `/api/chat`입니다. Ollama의 OpenAI 호환 계층이 만드는 것과 같은 요청을 보내므로 messages, strict JSON 스키마, temperature 0, presence_penalty 0, think=false가 동일하고, 그 결과 `prompt_eval_duration`, `eval_duration`, `total_duration`, `load_duration`을 받을 수 있습니다. OpenAI 호환 응답(비스트리밍)에는 이 값들이 없습니다. 전송 방식 동등성 점검 결과는 [transport_check.json](results/server_optimization/transport_check.json)에 있습니다.

**마이크로 배치**: 리뷰마다 `R1`…`Rn` 키를 붙이고, 응답 스키마의 키를 enum으로 제한합니다. 키 누락·중복은 해당 리뷰만 다시 보내고, 요청 실패·잘림·JSON 오류는 배치를 반으로 나눠 다시 보냅니다. 끝까지 실패한 리뷰는 기존 joint처럼 카테고리가 빈 실패 행으로 남습니다. 복구 요청도 호출 수, 토큰, 시간에 모두 포함됩니다. 병렬 요청 수(workers=2)와 배치 크기는 별개입니다.

```bash
# 환경 (서버): Python 3.11 독립 환경, Ollama 0.40.21 개인 설치
python -m pip install -r requirements.txt && python -m pytest -q

# 라벨 검사만 (모델 호출 없음): 316건, 20개 기업, 정답 805쌍, 마스킹 5칸
python scripts/run_optimization.py --data /path/company_reviews_final.csv --check-only

# 한 방식만 실행 (Ollama 실행 중일 때)
python scripts/run_optimization.py --data /path/company_reviews_final.csv \
  --extractor joint --batch-size 5 --workers 2 --base-url http://127.0.0.1:11434/v1 \
  --out results/server_optimization/joint_b5

# Slurm: GPU 1장에서 모든 실험을 순차 실행 (실험마다 Ollama 재시작 → 모델 적재 → 예열 1회 → 측정).
# summary.json이 있는 실험은 건너뛰므로 같은 명령으로 재제출하면 이어서 실행됩니다.
sbatch scripts/slurm_optimization.sh
EXPERIMENTS="split_b1 joint_b1 joint_b5 joint_b10 company_info join repeats/r2/joint_b10 ..." \
  EXTRA_STEPS="" sbatch scripts/slurm_optimization.sh

# 비교표, 독립 검산, 발표용 표 (PNG 300 dpi + PDF + SVG)
python scripts/compare_optimization.py --root results/server_optimization --data /path/company_reviews_final.csv
python scripts/make_tables.py --root results/server_optimization
```

실험 폴더마다 `summary.json`(지표, 단계별 비용, 요청 통계, 실행 환경, 코드·데이터 해시), 기존 형식과 호환되는 `Summary.jsonl`, `requests.csv`(요청별 시간과 토큰), `batch_log.csv`(배치 검사·복구 기록)가 저장됩니다. Git에는 원문이 없는 이 요약 파일만 포함합니다. 리뷰 원문이 담긴 단계별 CSV, 리뷰 ID 목록, 면접 요약은 서버에만 보관합니다.

## 디렉토리 구조

```text
SemOp/
├── src/semreview/
│   ├── pipeline.py       추출 방식과 파이프라인 조립
│   ├── semantic.py       발췌, 감정 판정, 리뷰·면접 요약
│   ├── ops.py            필터, 집계, 연봉 선택과 조인
│   ├── baseline.py       키워드 기준선
│   ├── data.py           CSV 로딩과 입력 스키마
│   ├── core.py           단계 실행과 비용 기록
│   ├── llm.py            Ollama API, SQLite 캐시와 병렬 호출
│   ├── evaluate.py       라벨 변환과 채점
│   ├── metrics.py        분류 평가 지표
│   ├── benchmark.py      joint 통합 평가 (complete-only)
│   ├── experiment.py     최적화 실험 실행기, valid-only 표본과 마스킹 채점
│   ├── instrument.py     요청별 시간·토큰 계측과 재시도 (Ollama 네이티브 API)
│   ├── batching.py       마이크로 배치 joint 추출 (SemAspectExtractBatch)
│   └── joins.py          Early/Late Join 비교
├── scripts/
│   ├── run_query.py      질의 실행, 채점과 산출물 저장
│   ├── slurm_run.sh      GPU 배치 실행
│   ├── Modelfile         Ollama 모델 설정
│   ├── run_optimization.py      최적화 실험 1회 실행
│   ├── slurm_optimization.sh    서버 GPU 순차 실행과 재개
│   ├── prepare_company_info.py  Join 실험용 기업별 면접 요약·연봉
│   ├── run_join_experiment.py   Early vs Late Join 측정
│   ├── compare_optimization.py  비교표와 독립 검산
│   └── make_tables.py           발표용 표 이미지
├── tests/                연산자, 파이프라인, 캐시와 채점 테스트
├── docs/                 과제 안내와 팀 제안서
├── pyproject.toml        패키지와 의존성 설정
└── requirements.txt      개발 환경 설치
```

후속 작업에는 쟁점별 근거 리뷰 집계, 큰 리뷰 그룹의 분할 요약, 마이크로배치와 조인 시점 비교, 제안서의 600건 최종 평가가 있습니다. [팀 제안서](docs/team17_proposal.pdf) · [과제 안내](docs/Assignment3_SemOp.pdf)
