"""Evaluate joint on every company and save pooled quality/cost measurements."""
import argparse
import json
from pathlib import Path

from semreview import LLM
from semreview.benchmark import prepare_inputs, run_joint_benchmark
from semreview.llm import DEFAULT_MODEL, OLLAMA_BASE_URL


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="review CSV including human labels")
    parser.add_argument("--out", default="results/joint_final", help="new or empty output directory")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--base-url", default=OLLAMA_BASE_URL)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--label-policy", choices=["error", "complete-only"], default="error")
    parser.add_argument("--check-only", action="store_true", help="validate data without contacting the model")
    parser.add_argument("--skip-warmup", action="store_true", help="only when the server is already warm")
    args = parser.parse_args()
    try:
        _, _, audit = prepare_inputs(args.data, args.label_policy)
        print(json.dumps(audit, ensure_ascii=False, indent=2), flush=True)
        if args.check_only:
            return
        if args.workers < 1:
            parser.error("--workers must be positive")
        summary = run_joint_benchmark(
            args.data, args.out, LLM(model=args.model, base_url=args.base_url),
            workers=args.workers, label_policy=args.label_policy, warmup=not args.skip_warmup)
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(summary["evaluation"]["overall"], ensure_ascii=False, indent=2))
    print(json.dumps(summary["performance"], ensure_ascii=False, indent=2))
    print(f"Saved: {Path(args.out) / 'summary.json'}")


if __name__ == "__main__":
    main()
