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

`--out` 폴더에는 입력 질의 `question.txt`, 단계별 CSV, `Summary.jsonl`이 저장됩니다. 마지막 단계의 CSV가 최종 결과 표입니다. 기본 배치의 결과는 `results/test_한국지엠_bullets-<job_id>/`에 저장됩니다.

Slurm 출력은 `slurm_outputs/semreview-<job_id>.out`, Ollama 로그는 `slurm_outputs/ollama-<job_id>.log`에서 확인할 수 있습니다.

| `Summary.jsonl` 레코드 | 내용 |
| --- | --- |
| `run` | 모델·추출 방식·데이터·카테고리, 전체 실행 시간과 LLM 집계 |
| `step` | 단계별 입력·출력 행 수, 시간, 요청·응답·캐시 적중·실패, 입력·출력 토큰 |
| `evaluation` | `--labels`로 채점한 Precision·Recall·F1, 채점 쌍 수, 감정 정확도·혼동행렬, 발췌 충실도 |

`requests`는 캐시 미적중 후 모델 클라이언트를 호출한 횟수이고 `calls`는 응답을 받은 횟수입니다. 전체 시간 `run.sec`은 데이터 로딩부터 최종 표 생성까지 측정합니다. Ollama 예열이 끝난 뒤 측정을 시작하고 채점과 파일 저장 전에 종료합니다.

채점은 `SemIssueGroup` 직전의 발췌 표를 사용합니다. 카테고리는 `(review_id, category)` 쌍을 비교하고, 감정은 카테고리를 맞히고 감정값을 낸 쌍에서 비교합니다. 감정 macro F1과 함께 채점 쌍 수도 확인하세요. 발췌 충실도는 공백을 무시한 원문 포함 검사이며, 현재 구현에서는 빈 발췌도 통과할 수 있습니다. [채점 코드](src/semreview/evaluate.py)

개발셋에서 `keyword`의 검출 범위를 장점·단점에서 네 구역으로 넓히면 카테고리 micro Precision은 0.9205에서 0.8868로 낮아지고, Recall은 0.5848에서 0.6787로, F1은 0.7152에서 0.7689로 높아집니다. 감정 macro F1은 장점·단점으로 판정하고 채점한 162쌍에서 0.6318입니다.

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
│   └── metrics.py        분류 평가 지표
├── scripts/
│   ├── run_query.py      질의 실행, 채점과 산출물 저장
│   ├── slurm_run.sh      GPU 배치 실행
│   └── Modelfile         Ollama 모델 설정
├── tests/                연산자, 파이프라인, 캐시와 채점 테스트
├── docs/                 과제 안내와 팀 제안서
├── pyproject.toml        패키지와 의존성 설정
└── requirements.txt      개발 환경 설치
```

후속 작업에는 쟁점별 근거 리뷰 집계, 큰 리뷰 그룹의 분할 요약, 마이크로배치와 조인 시점 비교, 제안서의 600건 최종 평가가 있습니다. [팀 제안서](docs/team17_proposal.pdf) · [과제 안내](docs/Assignment3_SemOp.pdf)
