#!/bin/bash
#SBATCH --job-name=semreview
#SBATCH --gres=gpu:A6000:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --output=slurm_outputs/semreview-%j.out
#
# Run a command next to a private Ollama server on one GPU, then stop the server.
#   batch:        sbatch scripts/slurm_run.sh python scripts/run_query.py --company A기업 --limit 30
#   interactive:  srun --gres=gpu:A6000:1 --pty bash scripts/slurm_run.sh bash
# Every run uses the same GPU type (A6000), so run times can be compared.
set -euo pipefail

OLLAMA_DIR=${OLLAMA_DIR:-/data/jeonghoonseo/ollama}    # user-space install on /data, seen by every node (README)
OLLAMA=$OLLAMA_DIR/bin/ollama
export OLLAMA_MODELS=$OLLAMA_DIR/models
export OLLAMA_HOST=127.0.0.1:$((20000 + ${SLURM_JOB_ID:-0} % 10000))   # this node only, one port per job
export OLLAMA_NUM_PARALLEL=4                            # = run_query.py --workers
export OLLAMA_KEEP_ALIVE=-1                             # keep the model loaded while the job lasts (default: 5 min idle)

"$OLLAMA" serve > "ollama-${SLURM_JOB_ID:-local}.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER' EXIT
for _ in $(seq 60); do "$OLLAMA" list > /dev/null 2>&1 && break; sleep 1; done
"$OLLAMA" list > /dev/null                             # still down: stop here and read the ollama log
# Load the default model now (~2 min from /data), so neither the first query nor its timing includes it.
python -c '
import json, os, urllib.request
from semreview.llm import DEFAULT_MODEL
url = "http://" + os.environ["OLLAMA_HOST"] + "/api/generate"
request = urllib.request.Request(url, json.dumps({"model": DEFAULT_MODEL}).encode())
urllib.request.urlopen(request, timeout=600).read()      # an empty prompt only loads the model
print(DEFAULT_MODEL, "loaded")
'

"$@"
