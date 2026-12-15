#!/bin/bash
#SBATCH --job-name=semop-opt
#SBATCH --gres=gpu:A6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --exclude=master
#SBATCH --time=2-00:00:00
#SBATCH --output=slurm_outputs/semop-opt-%j.out
# Optimization experiments on one GPU, one after another, with identical server settings.
#
#   sbatch scripts/slurm_optimization.sh                      # all LLM experiments
#   EXPERIMENTS="joint_b5" sbatch scripts/slurm_optimization.sh
#
# Each experiment gets a fresh Ollama server (empty prompt cache), a timed model load, then
# run_optimization.py (its own warmup request, then the measured run). A finished experiment
# (summary.json present) is skipped, so resubmitting the script resumes the list; a partial
# output folder is moved aside to <dir>.incomplete-<time> and the experiment is rerun from the start,
# so no measurement mixes two runs.
set -euo pipefail

REPO=${REPO:-/data/yejinhong/bkms/SemOp}
PYTHON_BIN=${PYTHON_BIN:-/data/yejinhong/bkms/envs/semop/bin/python}
OLLAMA_DIR=${OLLAMA_DIR:-/data/yejinhong/bkms/ollama}          # private install: no shared model store
DATA=${DATA:-/data/yejinhong/bkms/semop_server/data/company_reviews_final.csv}
OUT_ROOT=${OUT_ROOT:-$REPO/results/server_optimization}
EXPERIMENTS=${EXPERIMENTS-"split_b1 joint_b1 joint_b5 joint_b10"}
EXTRA_STEPS=${EXTRA_STEPS-"company_info join"}                # interview summaries (LLM), then the join measurement
MODEL=${MODEL:-qwen3.5-9b-32k}
WORKERS=${WORKERS:-2}

cd "$REPO"
mkdir -p slurm_outputs "$OUT_ROOT/_server"
JOB_ID=${SLURM_JOB_ID:-$$}
export OLLAMA_MODELS="$OLLAMA_DIR/models"
export OLLAMA_HOST="127.0.0.1:$((20000 + JOB_ID % 10000))"
export OLLAMA_NUM_PARALLEL=$WORKERS
export OLLAMA_KEEP_ALIVE=-1
export OLLAMA_NO_CLOUD=1
export OLLAMA_NOPRUNE=true
BASE="http://$OLLAMA_HOST"
ollama="$OLLAMA_DIR/bin/ollama"
server_pid=""

stop_server() {
    if [[ -n "$server_pid" ]]; then
        kill "$server_pid" 2>/dev/null || true
        wait "$server_pid" 2>/dev/null || true
        server_pid=""
    fi
}
trap stop_server EXIT

start_server() {   # $1: log name
    "$ollama" serve > "$OUT_ROOT/_server/ollama-$JOB_ID-$1.log" 2>&1 &
    server_pid=$!
    for _ in {1..120}; do
        curl -sf "$BASE/api/version" >/dev/null && return 0
        kill -0 "$server_pid" 2>/dev/null || break
        sleep 1
    done
    echo "Ollama failed to start" >&2
    exit 1
}

load_model() {     # load the weights before timing; prints seconds
    "$PYTHON_BIN" - "$BASE" "$MODEL" <<'PY'
import json, sys, time, urllib.request
base, model = sys.argv[1:]
t = time.perf_counter()
req = urllib.request.Request(base + "/api/generate", json.dumps({"model": model, "keep_alive": -1}).encode(),
                             headers={"Content-Type": "application/json"})
body = json.loads(urllib.request.urlopen(req, timeout=900).read())
print(json.dumps({"load_request_sec": time.perf_counter() - t, "load_duration_ns": body.get("load_duration")}))
PY
}

runtime_json() {   # $1: output path; $2: load info json
    "$PYTHON_BIN" - "$BASE" "$MODEL" "$1" "$2" <<'PY'
import json, os, platform, subprocess, sys, urllib.request
base, model, path, load = sys.argv[1:]
get = lambda p: json.loads(urllib.request.urlopen(base + p, timeout=60).read())
post = lambda p, b: json.loads(urllib.request.urlopen(urllib.request.Request(
    base + p, json.dumps(b).encode(), headers={"Content-Type": "application/json"}), timeout=60).read())
smi = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version,uuid",
                      "--format=csv,noheader"], capture_output=True, text=True).stdout.strip().splitlines()
show = post("/api/show", {"model": model})
for k in ("license", "modelfile", "template"):
    show.pop(k, None)
mi = show.get("model_info", {})
show["model_info"] = {k: v for k, v in mi.items() if not k.startswith("tokenizer.ggml.") or not isinstance(v, list)}
info = {
    "hostname": platform.node(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    "gpus": [dict(zip(["name", "memory_total", "driver_version", "uuid"], [x.strip() for x in line.split(",")]))
             for line in smi],
    "ollama": {"version": get("/api/version")["version"], "binary": os.environ.get("OLLAMA_BIN", "")},
    "server_settings": {k: os.environ.get(k) for k in ["OLLAMA_NUM_PARALLEL", "OLLAMA_KEEP_ALIVE",
                                                       "OLLAMA_NO_CLOUD", "OLLAMA_HOST"]},
    "models": get("/api/tags"), "running_models": get("/api/ps"), "model": show,
    "model_load": json.loads(load),
}
json.dump(info, open(path, "w"), ensure_ascii=False, indent=2)
PY
}

run_one() {        # $1: [repeats/rN/]name with name split_b1, joint_b5, company_info, join
    local item=$1 out="$OUT_ROOT/$1" name
    name=$(basename "$item")
    if [[ $name == join ]]; then           # CPU only, no model: Early vs Late Join on the joint_b1 outputs
        if [[ -f "$OUT_ROOT/join_comparison.json" ]]; then
            echo "[$(date -Is)] skip join: join_comparison.json exists"; return 0
        fi
        echo "[$(date -Is)] run join"
        "$PYTHON_BIN" -u scripts/run_join_experiment.py --data "$DATA" --llm-run "$OUT_ROOT/joint_b1" \
            --company-info "$OUT_ROOT/company_info/company_info.csv" --out-root "$OUT_ROOT" \
            --repeats "${JOIN_REPEATS:-300}"
        echo "[$(date -Is)] done join"; return 0
    fi
    if [[ -f "$out/summary.json" ]]; then
        echo "[$(date -Is)] skip $name: $out/summary.json exists"
        return 0
    fi
    if [[ -d "$out" ]] && [[ -n "$(ls -A "$out")" ]]; then
        mv "$out" "$out.incomplete-$(date +%Y%m%d%H%M%S)"
    fi
    echo "[$(date -Is)] start server for $name"
    start_server "${item//\//_}"
    load=$(load_model)
    mkdir -p "$OUT_ROOT/_server" "$(dirname "$out")"
    rt="$OUT_ROOT/_server/runtime-${item//\//_}.json"
    OLLAMA_BIN="$ollama" runtime_json "$rt" "$load"
    echo "[$(date -Is)] run $name (model load: $load)"
    if [[ $name == company_info ]]; then
        "$PYTHON_BIN" -u scripts/prepare_company_info.py --base-url "$BASE/v1" --model "$MODEL" \
            --workers "$WORKERS" --runtime-json "$rt" --out "$out"
    else
        local extractor=${name%_b*} batch=${name##*_b}
        "$PYTHON_BIN" -u scripts/run_optimization.py --data "$DATA" --extractor "$extractor" --api "${API:-ollama}" \
            --batch-size "$batch" --workers "$WORKERS" --model "$MODEL" --base-url "$BASE/v1" \
            --runtime-json "$rt" --out "$out"
    fi
    cp "$rt" "$out/runtime.json"
    stop_server
    echo "[$(date -Is)] done $name"
}

echo "[$(date -Is)] job $JOB_ID on $(hostname), GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | tr '\n' ' ')"
for name in $EXPERIMENTS $EXTRA_STEPS; do
    run_one "$name"
done
echo "[$(date -Is)] all done"
