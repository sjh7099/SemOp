# semreview: Semantic Operator 기반 기업 리뷰 카테고리별 감성 분석

BKMS1 과제3 · 팀17 (서정훈, 조소소뜨, 홍예진)

> 대표 질의: **"{A기업}의 리뷰 전체에서 {워라밸과 조직문화}에 대한 의견을 찾아, 긍/부정 언급 비율과 주요 이유를 보여줘."**

연산자, 파이프라인, LLM 호출 계층은 모두 이 저장소의 `src/semreview`에 직접 구현했습니다.
수업 실습 시스템(snusemo)은 참고만 했고 import하지 않습니다. 실습 자료는 이 저장소에 포함하지 않습니다.

## 파이프라인

| 단계 | 연산자 | 종류 | 하는 일 | 행 변화 |
|---|---|---|---|---|
| 1 | `Apply(by_company)`, `Apply(by_period)` | 일반 | 기업과 기간으로 리뷰 선택 | 리뷰 → 리뷰 |
| 2 | **`SemAspectExtract`** | semantic | 리뷰마다 카테고리별 의견·감정·근거·불확실 여부 추출 (리뷰당 LLM 1회) | 리뷰 1건 → 의견 N행 |
| 3 | `Apply(by_categories)` | 일반 | 요청한 카테고리의 의견만 남김 | 의견 → 의견 |
| 4 | **`SemIssueGroup`** | semantic | (기업, 카테고리)마다 같은 쟁점의 의견을 묶고 요약 (그룹당 LLM 1회) | 의견 → 의견 + `issue_id` |
| 5 | `Apply(aggregate)` | 일반 | 쟁점별 리뷰 수, 긍정·부정·중립 수, 카테고리 긍정 비율 | 의견 → (카테고리, 쟁점)별 1행 |

- 카테고리: 보상·복지, 워라밸, 성장·승진, 조직문화, 경영진·경영방향
- 긍정 비율 = 긍정 리뷰 수 / (긍정 + 부정 리뷰 수). 중립과 불확실은 따로 셉니다.
- 베이스라인 `KeywordAspectExtract`(키워드 규칙)는 2단계와 출력 열이 같아서 그 자리에 그대로 넣을 수 있습니다.

## 디렉토리

```
src/semreview/
  core.py       Context, Op, Pipeline, Result.summary() (단계별 행 수, 시간, 호출 수, 토큰)
  llm.py        LLM: OpenAI 호환 API(Ollama) + 캐시(SQLite) + 사용량 집계; parallel()
  data.py       CSV 열 이름(COLUMNS), 카테고리, 감정, load_reviews()
  ops.py        일반 연산자: Apply, by_company, by_period, by_categories, aggregate, join_company_info
  semantic.py   SemAspectExtract, SemIssueGroup (스키마와 프롬프트 포함)
  baseline.py   KeywordAspectExtract
  evaluate.py   정답 라벨 대비 P/R/F1: load_labels(), score()
  pipeline.py   build_pipeline(): 대표 질의를 파이프라인으로 조립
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

`data/company_reviews.csv`에 둡니다. 열 이름은 `src/semreview/data.py`의 `COLUMNS`에 한 번만 적습니다.
**현재 열 이름은 가정값입니다**(`company_name, department, status, date, summary, pros, cons, advice, rating`).
실제 CSV가 오면 `COLUMNS`의 왼쪽(CSV 헤더)만 고치면 됩니다.
`review_id`는 CSV의 행 번호입니다. 정답 라벨이 이 번호를 쓰므로 CSV를 바꾸면 라벨도 다시 맞춰야 합니다.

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
실행시간을 비교할 수 있도록 모든 실험을 A6000에서 돌립니다.

```bash
# 배치 작업
sbatch scripts/slurm_run.sh python scripts/run_query.py --company A기업 --categories 워라밸 조직문화 \
    --limit 30 --cache cache.db --out results/A기업

# 대화형: 서버가 떠 있는 셸이 열림
srun --gres=gpu:A6000:1 --pty bash scripts/slurm_run.sh bash
python scripts/run_query.py --company A기업 --categories 워라밸 --limit 10
```

`run_query.py`의 주요 옵션은 다음과 같습니다.
- `--baseline`: 2단계를 키워드 규칙으로 바꿉니다.
- `--cache`: 같은 요청을 다시 보내지 않습니다. NFS에 있으므로 동시에 도는 실험은 파일을 나눠 씁니다.
- `--since`, `--until`: 기간을 지정합니다.
- `--out`: 단계별 중간 결과를 CSV로 저장합니다.

## 평가

정답 라벨 CSV는 `review_id, category, sentiment` 형식이고, 리뷰가 말한 (카테고리, 감정)마다 한 행입니다.
아무 카테고리도 언급하지 않은 리뷰는 category와 sentiment를 비운 한 행으로 둡니다.
`evaluate.score(추출 결과, 라벨)`이 카테고리 검출 P/R/F1, 감정 P/R/F1, 호출 실패 리뷰 수를 돌려줍니다.
비용은 `Result.summary()`의 `calls`, `prompt_tokens`, `completion_tokens`, `sec`로 비교합니다.

## 아직 구현하지 않은 것 (코드에 `TODO`로 표시)

- 최적화: 마이크로 배치, 추출·감정 판정 분리, 요청 카테고리만 추출(pushdown), cascade(qwen3.5:4b → 9b)
- 큰 그룹 나눠 보내기(SemIssueGroup), 기업명 정규화와 연봉·면접 테이블 join, 키워드 목록 보강
- 평가셋 추출(20개 기업 × 30건)과 실험 실행 스크립트
