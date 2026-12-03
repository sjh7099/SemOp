# semreview: Semantic Operator 기반 기업 리뷰 카테고리별 감성 분석

BKMS1 과제3 · 팀17 (서정훈, 조소소뜨, 홍예진)

> 대표 질의: **"{A기업}의 리뷰 전체에서 {워라밸과 조직문화}에 대한 의견을 찾아, 긍/부정 언급 비율과 주요 이유를 보여줘."**

연산자, 파이프라인, LLM 호출 계층은 모두 이 저장소의 `src/semreview`에 직접 구현했습니다.
수업 실습 시스템(snusemo)은 참고만 했고 import하지 않습니다. 실습 자료는 이 저장소에 포함하지 않습니다.

## 파이프라인

| 단계 | 연산자 | 종류 | 하는 일 | 행 변화 |
|---|---|---|---|---|
| 1 | `Apply(by_company)`, `Apply(by_period)` | 일반 | 기업과 기간으로 리뷰 선택 (정형 열이라 LLM 불필요) | 리뷰 → 리뷰 |
| 2 | **`SemAspectExtract`** | semantic | 리뷰를 카테고리별로 나누고(원문 발췌) 감정·이유·불확실 여부까지 판단 (리뷰당 LLM 1회) | 리뷰 1건 → 카테고리 수만큼의 행 |
| 3 | `Apply(by_categories)` | 일반 | 요청한 카테고리의 행만 남김 | 행 → 행 |
| 4 | **`SemIssueGroup`** | semantic | (기업, 카테고리)마다 발췌들을 요약하고, 리뷰끼리 평가가 엇갈리는 내용(최대 3개)을 따로 기록 (그룹당 LLM 1회) | 행 → 행 + `summary`, `controversy` |
| 5 | `Apply(aggregate)` | 일반 | 리뷰 수, 긍정·부정·혼합 수, 긍정 비율을 코드로 세고 요약을 붙임 | 행 → (기업, 카테고리)별 1행 |

2단계는 두 단계로 나눠서도 할 수 있습니다(`--extractor split`). 정확도와 비용을 비교하기 위한 것입니다.

| `--extractor` | 2~3단계 | LLM 호출 |
|---|---|---|
| `joint` (기본) | `SemAspectExtract` → `by_categories` | 리뷰당 1회 |
| `split` | **`SemExtractCategory`**(카테고리별 원문 발췌) → `by_categories` → **`SemSentiment`**(발췌마다 감정·이유·불확실) | 리뷰당 1회 + 요청한 카테고리의 행당 1회 |
| `keyword` | `KeywordAspectExtract`(키워드 규칙, 베이스라인) → `by_categories` | 0 |

`split`은 `by_categories`를 `SemSentiment` 앞에 두어, 요청한 카테고리만 감정을 묻습니다(pushdown).
세 방식 모두 같은 열의 테이블(aspect 테이블)을 내므로 뒤 단계와 채점은 그대로입니다.

| aspect 테이블 열 | 내용 |
|---|---|
| `review_id`, `company_id`, `company_name`, `date`, `review_text` | 리뷰에서 복사 |
| `category` | 리뷰가 다루는 카테고리. 리뷰마다 카테고리당 1행 |
| `extracted_review_text` | 그 카테고리에 대한 부분을 **원문 그대로** 발췌(여러 군데면 ` / `로 연결) |
| `sentiment` | 긍정 / 부정 / 혼합 |
| `reason` | 감정을 그렇게 판단한 이유(LLM이 한 문장으로) |
| `uncertain` | 판단이 애매하면 True |

LLM 호출이 실패한 리뷰는 `category`가 빈 1행으로 남고(`by_categories`에서 빠짐), 감정 판정이 실패한 행은 카테고리를 유지한 채 감정 열이 비어 있습니다.

- 카테고리: 보상·복지, 워라밸, 성장·승진, 조직문화, 경영진·경영방향
- 긍정 비율 = 긍정 리뷰 수 / (긍정 + 부정 리뷰 수). 혼합과 불확실은 따로 셉니다.
- 최종 답은 (기업, 카테고리)마다 1행입니다: `n_reviews`, `n_pos`, `n_neg`, `n_neu`(혼합), `n_uncertain`, `pos_ratio`(긍/부정 언급 비율),
  `summary`(주요 내용 요약), `controversy`(평가가 엇갈리는 내용, 예: `야근: 긍정 "야근이 거의 없다" vs 부정 "마감 때 야근이 잦다"`; 없으면 빈칸).
  숫자는 코드가 세고, LLM은 요약과 엇갈리는 내용만 씁니다. `SemIssueGroup` 호출이 실패한 그룹은 요약 칸이 비어 있습니다.
- 기업명은 `(주)`, `㈜`, `주식회사`, 공백을 빼고 비교합니다: `한국지엠`, `(주)한국지엠`이 모두 `한국지엠(주)`를 찾습니다.
  없는 이름은 빈 결과 대신 비슷한 이름을 알려 주는 오류를 냅니다(`LG에너지솔루션` → `엘지에너지솔루션`).
- 기간은 연도나 연월로 주고, 그 기간 전체를 포함합니다: `--since 2025 --until 2025`는 2025년 1~12월입니다.

## 디렉토리

```
src/semreview/
  core.py       Context, Op, Pipeline, Result.summary() (단계별 행 수, 시간, 호출 수, 토큰)
  llm.py        LLM: OpenAI 호환 API(Ollama) + 캐시(SQLite) + 사용량 집계; parallel()
  data.py       CSV 열 이름(COLUMNS), 카테고리, 감정, aspect 테이블 열, review_sentiment(), load_reviews()
  ops.py        일반 연산자: Apply, by_company, by_period, by_categories, aggregate, join_company_info
  semantic.py   SemAspectExtract, SemExtractCategory, SemSentiment, SemIssueGroup (스키마와 프롬프트 포함)
  baseline.py   KeywordAspectExtract
  metrics.py    범용 분류 지표: precision_recall_f1(), multilabel_report(), classification_report(), confusion_matrix()
  evaluate.py   라벨과 aspect 테이블을 metrics.py 입력으로 바꿔 채점: load_labels(), category_labels(), sentiment_labels(), verbatim(), score()
  pipeline.py   build_pipeline(): 대표 질의를 파이프라인으로 조립 (EXTRACTORS: joint, split, keyword)
scripts/
  run_query.py  대표 질의 실행: 단계별 비용과 결과 출력, --out으로 중간 결과 저장
  Modelfile     qwen3.5:9b + 컨텍스트 32K
  slurm_run.sh  GPU 1장에서 Ollama 서버를 띄우고 명령 실행 후 종료
tests/          가짜 LLM으로 도는 테스트 (GPU·Ollama 불필요)
data/           크롤링 원본 CSV (git 제외)
```

## 설치

Python 3.10 이상.

```bash
python -m pip install -r requirements.txt   # semreview(편집 가능 설치) + openai, pydantic, pandas, pytest
python -m pytest                            # 가짜 LLM으로 전체 파이프라인 확인
```

## 데이터

개발용 데이터는 `data/company_reviews_dev.csv`(20개 기업 × 5건 = 100건)이고, `run_query.py`의 기본값입니다.
이 파일에는 리뷰와 정답 라벨이 함께 들어 있지만, 코드는 둘을 **다른 테이블로 읽습니다.**
파이프라인은 라벨이 없는 리뷰 테이블만 받으므로, 어떤 연산자도 라벨을 볼 수 없습니다.

| 테이블 | 읽는 함수 | 열 |
|---|---|---|
| 리뷰 (파이프라인 입력) | `load_reviews()` | `company_id`, `company_name`, `review_id`(index), `review_text`, `date` |
| 라벨 (채점 전용) | `load_labels()` | `review_id`(index), `review_category`, 카테고리별 감정 열 5개 |

| 열 | 내용 |
|---|---|
| `company_id`, `company_name` | 기업 ID와 이름(`한국지엠(주)`, `(주)엘지화학`처럼 `(주)`가 앞이나 뒤에 붙음). 둘은 1:1 |
| `review_id` | 리뷰 ID. 두 테이블의 index |
| `review_text` | `[요약]`, `[장점]`, `[단점]`, `[경영진에게 바라는 점]` 구역으로 된 본문. LLM은 이 열만 읽습니다 |
| `date` | 작성 연월(`2020-01`). 2020-01-01로 읽습니다 |
| `review_category` | **카테고리 판별의 정답 라벨**(`보상·복지; 워라밸`) |
| `보상·복지`, `워라밸`, `성장·승진`, `조직문화`, `경영진·경영방향` | **감정의 정답 라벨**: 사람이 단 그 카테고리의 감정(`긍정`/`부정`/`혼합`/`중립`), 다루지 않으면 `None` |

리뷰 열 이름은 `src/semreview/data.py`의 `COLUMNS`에 한 번만 적습니다.
라벨은 나중에 별도 파일(`review_id`와 라벨 열)로 나눠도 `load_labels()`가 그대로 읽습니다.

`load_reviews()`는 `review_text`를 구역별 열 `summary, pros, cons, advice`로도 나눕니다(키워드 베이스라인이 사용).
빈 리뷰와 중복 리뷰를 빼고, 같은 `review_id`에 본문이 다른 행이 있으면 오류를 냅니다.

## LLM: Ollama + qwen3.5:9b

로컬 무료 모델을 Ollama의 OpenAI 호환 API로 부릅니다. 모델은 Ollama의 `qwen3.5:9b`(9.0B, **Q4_K_M 4비트 양자화**)이고,
컨텍스트를 32K로 지정해 `qwen3.5-9b-32k`로 씁니다.
호출 기본 설정은 `temperature 0`, `presence_penalty 0`(모델 기본값 1.5를 끔), thinking 끔(`reasoning_effort: "none"`)이고,
응답은 pydantic 스키마로 강제합니다.

### 1회 준비 (master 노드, sudo 불필요)

`/data`는 모든 노드가 공유하므로 프로그램과 모델을 여기에 둡니다.

```bash
export OLLAMA_DIR=/data/jeonghoonseo/ollama
mkdir -p $OLLAMA_DIR
curl -fL https://ollama.com/download/ollama-linux-amd64.tar.zst | zstd -d | tar -xf - -C $OLLAMA_DIR

export OLLAMA_MODELS=$OLLAMA_DIR/models OLLAMA_HOST=127.0.0.1:11500
export CUDA_VISIBLE_DEVICES=-1          # master의 GPU는 다른 사용자가 사용 중: 다운로드와 생성에는 GPU가 필요 없음
$OLLAMA_DIR/bin/ollama serve > /dev/null 2>&1 &
$OLLAMA_DIR/bin/ollama pull qwen3.5:9b
$OLLAMA_DIR/bin/ollama create qwen3.5-9b-32k -f scripts/Modelfile
kill %1
```

### 실행 (계산 노드, A6000 1장)

`slurm_run.sh`가 그 노드에서만 접속되는 Ollama 서버를 작업마다 다른 포트로 띄우고, 명령이 끝나면 서버를 끕니다.
서버를 띄운 뒤 모델을 GPU에 미리 올리고(/data에서 약 2분) 작업이 끝날 때까지 내리지 않으므로, 첫 질의와 실행시간 측정에 로딩 시간이 섞이지 않습니다.
실행시간을 비교할 수 있도록 모든 실험을 A6000에서 돌립니다.

```bash
# 배치 작업
sbatch scripts/slurm_run.sh python scripts/run_query.py --company 한국지엠 --categories 워라밸 조직문화 \
    --labels data/company_reviews_dev.csv --cache cache.db --out results/한국지엠

# 한 번에 vs 두 단계 비교 (dev 100건 전체, 5개 카테고리 모두)
sbatch scripts/slurm_run.sh python scripts/run_query.py --extractor joint --labels data/company_reviews_dev.csv --cache joint.db
sbatch scripts/slurm_run.sh python scripts/run_query.py --extractor split --labels data/company_reviews_dev.csv --cache split.db

# 대화형: 서버가 떠 있는 셸이 열림
srun --gres=gpu:A6000:1 --pty bash scripts/slurm_run.sh bash
python scripts/run_query.py --company 한국지엠 --since 2025 --until 2025 --categories 워라밸
```

`run_query.py`의 주요 옵션은 다음과 같습니다.
- `--company`: 기업명(여러 개 가능). 빼면 모든 기업입니다.
- `--extractor joint|split|keyword`: 2단계 방식(위 표).
- `--cache`: 같은 요청을 다시 보내지 않습니다. NFS에 있으므로 동시에 도는 실험은 파일을 나눠 씁니다.
- `--since`, `--until`: 기간을 연도(`2025`)나 연월(`2025-03`)로 지정합니다. 양 끝을 포함합니다.
- `--labels`: 라벨 파일을 주면 `SemIssueGroup`에 들어가는 aspect 테이블을 요청한 카테고리에 대해 채점해 출력합니다(dev CSV는 라벨을 포함).
- `--out`: 단계별 중간 결과를 CSV로 저장합니다.

## 평가

`score(aspect 테이블, 라벨, 카테고리)`가 2단계에 들어간 리뷰의 라벨과 비교합니다. `run_query.py --labels`는 실행 후 이 점수를 출력합니다.

지표 계산은 `metrics.py`(리뷰를 모르는 범용 함수, scikit-learn의 classification_report와 같은 정의)가 하고, `evaluate.py`는 라벨과 aspect 테이블을 그 입력으로 바꿉니다. 평균은 정답이나 예측에 한 번이라도 나온 라벨에 대해서만 냅니다.

- **카테고리 판별** (`category`, multi-label): (review_id, category) 쌍으로 카테고리마다 P/R/F1과 support(정답 쌍 수), 그리고 micro avg(쌍 전체를 합쳐 계산)와 macro avg(카테고리 평균). 정답은 `review_category`(`category_labels()`).
- **감정 분류** (`sentiment`, multi-class 긍정/부정/혼합): 카테고리를 맞힌 (review_id, category) 쌍에서 클래스마다 P/R/F1과 support, macro avg, accuracy(`f1` 열). 정답은 카테고리별 열(`sentiment_labels()`).
  - 카테고리를 놓친 쌍은 `category`의 recall에서 셉니다. 감정 표에는 들어가지 않습니다.
  - `confusion`: 혼동행렬(행 정답, 열 예측). `sentiment_by_category`: 카테고리별 쌍 수(`n`)와 감정 정확도.
  - **혼합과 중립은 한 클래스(`혼합`)로 봅니다** (팀 결정). 모델도 `긍정`/`부정`/`혼합` 중에서 답합니다.
  - 모델이 한 카테고리를 두 번 내면 연산자가 하나로 합칩니다(`review_sentiment()`): 감정이 모두 같으면 그 감정, 다르면 혼합.
- **발췌 충실도** (`verbatim`): `extracted_review_text`의 조각이 모두 원문에 있는 행의 비율(공백 무시). 원문 그대로 발췌했는지 봅니다.
- **호출 실패**: trace의 `failures`. 실패한 리뷰는 아무것도 예측하지 않은 것으로 셉니다.
- **비용**: `Result.summary()`의 `calls`, `prompt_tokens`, `completion_tokens`, `sec`로 비교합니다.
- 참고 기준선(dev 100건, 키워드 베이스라인): 카테고리 micro P 0.92 R 0.58 F1 0.72, macro F1 0.65; 감정(162쌍) macro F1 0.63, accuracy 0.71; 발췌 충실도 1.0.

## 아직 구현하지 않은 것 (코드에 `TODO`로 표시)

- 최적화: 마이크로 배치, `SemSentiment`에서 한 리뷰의 카테고리를 한 번에 판정, 추출 단계 pushdown(요청 카테고리만 추출), cascade(qwen3.5:4b → 9b, `uncertain` 행 재판정)
- 큰 그룹 나눠 요약하기(SemIssueGroup: 조각마다 요약 → 요약들을 다시 요약), company_id로 연봉·면접 테이블 join, 키워드 목록 보강
- 평가셋 추출(20개 기업 × 30건)과 실험 실행 스크립트
