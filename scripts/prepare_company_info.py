"""Build the per-company side information shared by the Early and Late Join experiments.

One row per company_id: the interview summary (SemInterviewSummary, LLM) and the company's overall
salary (select_salaries without an occupation: the 전체 직종 average, else the mean over occupations),
as the existing pipeline attaches them. Both join strategies read this same table, so its LLM cost is a
common preparation cost and is reported here, apart from the join measurements.
"""
import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import pandas as pd

from semreview.benchmark import json_safe
from semreview.core import Context
from semreview.data import INTERVIEW_COLUMNS, SALARY_COLUMNS, load_company_table, load_reviews
from semreview.experiment import request_stats, sha256
from semreview.instrument import make_llm
from semreview.joins import company_info_table
from semreview.llm import DEFAULT_MODEL
from semreview.semantic import SemInterviewSummary

DATA_DIR = Path("/data/yejinhong/bkms/semop_server/data")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reviews", default=str(DATA_DIR / "company_reviews_final.csv"))
    p.add_argument("--interviews", default=str(DATA_DIR / "interview_reviews.csv"))
    p.add_argument("--salaries", default=str(DATA_DIR / "company_salary.csv"))
    p.add_argument("--base-url", required=True)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--runtime-json")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        p.error(f"output directory is not empty: {out}")
    out.mkdir(parents=True, exist_ok=True)

    reviews = load_reviews(args.reviews)
    companies = reviews.groupby("company_id", as_index=False)["company_name"].first()
    interviews = load_company_table(args.interviews, INTERVIEW_COLUMNS)
    salaries = load_company_table(args.salaries, SALARY_COLUMNS)

    llm = make_llm("ollama", args.model, args.base_url, 900.0, 1)
    llm.stage = "SemInterviewSummary"
    before = replace(llm.usage)
    start = perf_counter()
    summarized = SemInterviewSummary(interviews).run(companies, Context(llm, args.workers))
    interview_sec = perf_counter() - start
    start = perf_counter()
    info = company_info_table(summarized[["company_id", "n_interview_reviews", "interview_summary"]], salaries)
    salary_sec = perf_counter() - start

    info.to_csv(out / "company_info.csv", index=False)
    pd.DataFrame(llm.records).to_csv(out / "requests.csv", index=False)
    summary = json_safe({
        "type": "company_info", "companies": len(info), "rows_per_company_max": int(info["company_id"].value_counts().max()),
        "interview_rows": len(interviews), "salary_rows": len(salaries),
        "interview_rows_per_company": interviews.groupby("company_id").size().describe().to_dict(),
        "salary_rows_per_company": salaries.groupby("company_id").size().describe().to_dict(),
        "salary_rule": "select_salaries(occupation=None): 전체 직종 average if present, else mean over occupations",
        "interview_summary_seconds": interview_sec, "salary_selection_seconds": salary_sec,
        "interview_usage": asdict(llm.usage - before),
        "interview_requests": request_stats(llm.records, interview_sec),
        "data_sha256": {name: sha256(path) for name, path in
                        [("reviews", args.reviews), ("interviews", args.interviews), ("salaries", args.salaries)]},
        "runtime": json.loads(Path(args.runtime_json).read_text()) if args.runtime_json else {},
    })
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ["companies", "interview_summary_seconds", "interview_usage"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
