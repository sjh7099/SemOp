#!/bin/bash
#SBATCH --job-name=semreview
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --exclude=master
#SBATCH --output=slurm_outputs/semreview-%j.out
set -euo pipefail

# Edit these settings and submit with sbatch scripts/slurm_run.sh from the repository root.
JOB_ID=${SLURM_JOB_ID:-$$}
PYTHON_BIN=python
OLLAMA_DIR=${OLLAMA_DIR:-/data/jeonghoonseo/ollama}
OLLAMA_MODEL=qwen3.5-9b-32k
OLLAMA_BASE_MODEL=qwen3.5:9b                    # FROM in the Modelfile used to register a missing model
OLLAMA_MODELFILE=scripts/Modelfile
export OLLAMA_MODELS="$OLLAMA_DIR/models"
export OLLAMA_HOST="127.0.0.1:$((20000 + JOB_ID % 10000))"
export OLLAMA_NUM_PARALLEL=4
export OLLAMA_KEEP_ALIVE=-1
export OLLAMA_NOPRUNE=true                      # multiple jobs use the shared model store

OUTPUT_DIR="results/test_한국지엠_bullets-$JOB_ID"
CACHE_SEED=results/cache.db                      # set to an empty string to start with an empty cache
REVIEWS_CSV=data/company_reviews_dev.csv
LABELS_CSV="$REVIEWS_CSV"                        # set to an empty string for unlabeled input
INTERVIEW_CSV="${INTERVIEW_CSV:-data/interview_reviews_dev.csv}"                # optional interview reviews CSV
SALARY_CSV="${SALARY_CSV:-data/company_salary_dev.csv}"                      # optional job salary CSV

COMPANY="${COMPANY:-한국지엠}"
CATEGORIES="${CATEGORIES:-워라밸, 조직문화}"
SINCE="${SINCE:-}"
UNTIL="${UNTIL:-}"
OCCUPATION_LEVEL_1="${OCCUPATION_LEVEL_1:-개발}"
OCCUPATION_LEVEL_2="${OCCUPATION_LEVEL_2:-웹개발}"
PERIOD="${SINCE:+${SINCE}부터 }${UNTIL:+${UNTIL}까지 }"
SALARY_SCOPE="${OCCUPATION_LEVEL_1:+${OCCUPATION_LEVEL_1}${OCCUPATION_LEVEL_2:+ / }}${OCCUPATION_LEVEL_2}"
SALARY_QUESTION="${SALARY_CSV:+ ${SALARY_SCOPE:-전체 직종}의 평균 연봉도 보여줘.}"
INTERVIEW_QUESTION="${INTERVIEW_CSV:+ 면접 후기도 요약해줘.}"
QUERY_TEMPLATE="${COMPANY}의 ${PERIOD}리뷰에서 ${CATEGORIES}에 대한 의견을 찾아, 카테고리별 전체 리뷰 중 긍정 비율과 주요 이유를 보여줘.${SALARY_QUESTION}${INTERVIEW_QUESTION}"
QUERY="${QUERY:-}"                               # set a full question here to derive filters from its text

QUERY_ARGS=(
    --data "$REVIEWS_CSV"
    --extractor joint
)

# Explicit commands passed to sbatch still run with the same Ollama server.
if (( $# == 0 )); then
    mkdir -p "$OUTPUT_DIR"
    cache_file="$OUTPUT_DIR/cache.db"
    if [[ -f "$CACHE_SEED" && ! -e "$cache_file" ]]; then
        cp -- "$CACHE_SEED" "$cache_file.tmp"
        mv -- "$cache_file.tmp" "$cache_file"
    fi
    if [[ -n "$QUERY" ]]; then
        QUERY_ARGS+=(--query "$QUERY")
    else
        read -r -a category_names <<< "${CATEGORIES//,/ }"
        QUERY_ARGS+=(--query "$QUERY_TEMPLATE" --company "$COMPANY" --categories "${category_names[@]}")
        [[ -z "$SINCE" ]] || QUERY_ARGS+=(--since "$SINCE")
        [[ -z "$UNTIL" ]] || QUERY_ARGS+=(--until "$UNTIL")
        [[ -z "$OCCUPATION_LEVEL_1" ]] || QUERY_ARGS+=(--occupation-level-1 "$OCCUPATION_LEVEL_1")
        [[ -z "$OCCUPATION_LEVEL_2" ]] || QUERY_ARGS+=(--occupation-level-2 "$OCCUPATION_LEVEL_2")
    fi
    [[ -z "$INTERVIEW_CSV" ]] || QUERY_ARGS+=(--interviews "$INTERVIEW_CSV")
    [[ -z "$SALARY_CSV" ]] || QUERY_ARGS+=(--salaries "$SALARY_CSV")
    [[ -z "$LABELS_CSV" ]] || QUERY_ARGS+=(--labels "$LABELS_CSV")
    set -- "$PYTHON_BIN" -u scripts/run_query.py --model "$OLLAMA_MODEL" --workers "$OLLAMA_NUM_PARALLEL" \
        --cache "$cache_file" --out "$OUTPUT_DIR" "${QUERY_ARGS[@]}"
fi

ollama="$OLLAMA_DIR/bin/ollama"
mkdir -p slurm_outputs
ollama_log="slurm_outputs/ollama-$JOB_ID.log"
"$ollama" serve > "$ollama_log" 2>&1 &
server_pid=$!
trap 'kill "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true' EXIT
for _ in {1..60}; do
    "$ollama" list >/dev/null 2>&1 && break
    kill -0 "$server_pid" 2>/dev/null || break
    sleep 1
done
if ! kill -0 "$server_pid" 2>/dev/null || ! "$ollama" list >/dev/null; then
    printf 'Ollama failed to start. See %s.\n' "$ollama_log" >&2
    exit 1
fi

# The model store is shared across Slurm nodes. Register a missing model only once.
if ! "$ollama" show "$OLLAMA_MODEL" >/dev/null 2>&1; then
    (
        flock 9
        if ! "$ollama" show "$OLLAMA_MODEL" >/dev/null 2>&1; then
            "$ollama" show "$OLLAMA_BASE_MODEL" >/dev/null
            "$ollama" create "$OLLAMA_MODEL" -f "$OLLAMA_MODELFILE"
        fi
    ) 9>"$OLLAMA_MODELS/.semreview-create.lock"
fi

# Warm up the configured model before timing the query.
"$PYTHON_BIN" - "$OLLAMA_MODEL" <<'PY'
import json
import os
import sys
import urllib.request

model = sys.argv[1]
url = "http://" + os.environ["OLLAMA_HOST"] + "/api/generate"
request = urllib.request.Request(url, json.dumps({"model": model}).encode(),
                                 headers={"Content-Type": "application/json"})
with urllib.request.urlopen(request, timeout=600) as response:
    response.read()
print(model, "loaded")
PY

"$@"
