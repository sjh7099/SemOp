"""Early Join vs Late Join on the server results: same reviews, same side information, LLM replayed.

    python scripts/run_join_experiment.py \
        --data REVIEWS.csv --llm-run results/server_optimization/joint_b1 \
        --company-info results/server_optimization/company_info/company_info.csv \
        --out-root results/server_optimization --repeats 300

Writes early_join/ and late_join/ (summary.json, result CSV) and join_comparison.json in --out-root.
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from semreview.benchmark import json_safe
from semreview.data import CATEGORIES, load_company_table, normalize_company_ids
from semreview.experiment import prepare_valid_inputs, sha256, source_hashes, git_state
from semreview.joins import INFO_COLUMNS, STRATEGIES, Replay, measure, same_result


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--llm-run", required=True, help="finished joint_b1 folder whose LLM outputs are replayed")
    p.add_argument("--company-info", required=True)
    p.add_argument("--salaries", default="/data/yejinhong/bkms/semop_server/data/company_salary.csv")
    p.add_argument("--interviews", default="/data/yejinhong/bkms/semop_server/data/interview_reviews.csv")
    p.add_argument("--out-root", required=True)
    p.add_argument("--repeats", type=int, default=300)
    p.add_argument("--warmup", type=int, default=20)
    args = p.parse_args()
    root = Path(args.out_root)
    for name in STRATEGIES:
        if (root / name).exists() and any((root / name).iterdir()):
            p.error(f"{root / name} is not empty")

    reviews, _, audit, _ = prepare_valid_inputs(args.data)
    run = Path(args.llm_run)
    aspects = pd.read_csv(next(run.glob("3_SemAspectExtract.csv")), index_col=0, dtype={"company_id": "string"})
    summaries = pd.read_csv(next(run.glob("5_SemIssueGroup.csv")), index_col=0, dtype={"company_id": "string"})
    info = pd.read_csv(args.company_info, dtype={"company_id": "string"})
    info["interview_summary"] = info["interview_summary"].astype("string")
    replay = Replay(aspects, summaries)
    categories = list(CATEGORIES)

    # one-to-many check: what a join of the raw tables would do to the review rows
    raw_salary = load_company_table(args.salaries, ["company_id", "company_name"])
    raw_interview = load_company_table(args.interviews, ["company_id", "company_name"])
    ids = normalize_company_ids(reviews["company_id"])
    naive = {
        "reviews": len(reviews),
        "reviews_x_raw_salary_rows": int(ids.map(raw_salary["company_id"].value_counts()).fillna(0).clip(lower=1).sum()),
        "reviews_x_raw_interview_rows": int(ids.map(raw_interview["company_id"].value_counts()).fillna(0).clip(lower=1).sum()),
        "reviews_x_company_info_rows": int(ids.map(info["company_id"].value_counts()).fillna(0).clip(lower=1).sum()),
        "company_info_rows": len(info), "company_info_unique_ids": int(info["company_id"].nunique()),
    }

    results = {name: fn(reviews, replay, info, categories)[0] for name, fn in STRATEGIES.items()}
    equivalence = same_result(results["early_join"], results["late_join"])
    # the late result must also equal the counts of the original LLM run (aggregate step)
    original = pd.read_csv(next(run.glob("6_aggregate.csv")), index_col=0, dtype={"company_id": "string"})
    base_cols = [c for c in original.columns]
    vs_original = same_result(results["late_join"][base_cols], original)
    measured = measure(reviews, replay, info, categories, repeats=args.repeats, warmup=args.warmup)

    common = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "scope": "Join and relational processing only. LLM outputs (extraction and group summaries) are "
                 "replayed from the server joint_b1 run, so LLM inference time is not included.",
        "dataset": audit, "llm_run": str(run), "company_info": str(args.company_info),
        "data_sha256": sha256(args.data), "company_info_sha256": sha256(args.company_info),
        "info_columns": INFO_COLUMNS, "repeats": args.repeats, "warmup_rounds": args.warmup,
        "order": "alternating (early, late), (late, early), ... with gc.collect() before each run",
        "code": {**git_state(Path(__file__).resolve().parents[1]), "source_sha256": source_hashes()},
    }
    comparison = json_safe({**common, "one_to_many_check": naive, "equivalence_early_vs_late": equivalence,
                            "late_vs_original_aggregate": vs_original, "strategies": measured})
    for name in STRATEGIES:
        out = root / name
        out.mkdir(parents=True, exist_ok=True)
        results[name].to_csv(out / "result.csv", index=False)
        summary = json_safe({**common, "strategy": name, **measured[name], "equivalence": equivalence})
        (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (root / "join_comparison.json").write_text(json.dumps(comparison, ensure_ascii=False, indent=2) + "\n",
                                               encoding="utf-8")
    print(json.dumps({"equivalence": equivalence, "naive": naive,
                      **{n: {"join_ms": m["timing"]["join"]["median_ms"], "total_ms": m["timing"]["total"]["median_ms"],
                             "rows": m["join_output_rows"]} for n, m in measured.items()}},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
