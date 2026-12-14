"""Run one optimization experiment (split or joint, batch size 1/5/10) on the valid-labelled reviews.

    python scripts/run_optimization.py --data REVIEWS.csv --extractor joint --batch-size 5 \
        --workers 2 --base-url http://127.0.0.1:11434/v1 --runtime-json RUNTIME.json \
        --out results/server_optimization/joint_b5

    python scripts/run_optimization.py --data REVIEWS.csv --check-only    # labels only, no model
"""
import argparse
import json
from pathlib import Path

from semreview.experiment import prepare_valid_inputs, run_experiment
from semreview.instrument import make_llm
from semreview.llm import DEFAULT_MODEL, OLLAMA_BASE_URL


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="review CSV with the human labels")
    p.add_argument("--out", help="new or empty output directory")
    p.add_argument("--extractor", choices=["split", "joint"], default="joint")
    p.add_argument("--batch-size", type=int, default=1, help="reviews per extraction request (joint only)")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--base-url", default=OLLAMA_BASE_URL)
    p.add_argument("--workers", type=int, default=2, help="requests at once (= OLLAMA_NUM_PARALLEL)")
    p.add_argument("--max-retries", type=int, default=1, help="retries of a failed request")
    p.add_argument("--timeout", type=float, default=900.0, help="seconds per HTTP request")
    p.add_argument("--api", choices=["ollama", "openai"], default="ollama",
                   help="ollama: /api/chat with server timings (default); openai: /v1/chat/completions")
    p.add_argument("--runtime-json", help="server/GPU/model facts collected by the job script")
    p.add_argument("--skip-warmup", action="store_true")
    p.add_argument("--check-only", action="store_true", help="validate data and labels without the model")
    args = p.parse_args()

    _, _, audit, masked = prepare_valid_inputs(args.data)
    print(json.dumps(audit, ensure_ascii=False, indent=2), flush=True)
    if args.check_only:
        return
    if not args.out:
        p.error("--out is required")
    if args.workers < 1 or args.batch_size < 1:
        p.error("--workers and --batch-size must be positive")
    llm = make_llm(args.api, args.model, args.base_url, args.timeout, args.max_retries)
    runtime = json.loads(Path(args.runtime_json).read_text()) if args.runtime_json else None
    summary = run_experiment(args.data, args.out, llm, extractor=args.extractor, batch_size=args.batch_size,
                             workers=args.workers, runtime=runtime, do_warmup=not args.skip_warmup,
                             repo=Path(__file__).resolve().parents[1])
    print(json.dumps(summary["evaluation"]["overall"], ensure_ascii=False, indent=2))
    print(json.dumps(summary["performance"], ensure_ascii=False, indent=2))
    print(f"Saved: {Path(args.out) / 'summary.json'}")


if __name__ == "__main__":
    main()
