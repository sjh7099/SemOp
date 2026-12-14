"""Collect the server optimization runs into comparison.json/csv, verify them independently, and
write evaluation_dataset_summary.json, runtime.json and verification.json.

    python scripts/compare_optimization.py --root results/server_optimization \
        --data /data/yejinhong/bkms/semop_server/data/company_reviews_final.csv

Independent verification recomputes category/sentiment/joint scores from the saved step CSVs and the
raw label CSV with plain Python sets (no evaluate.py / metrics.py), and recomputes request totals from
requests.csv, then compares them with each summary.json.
"""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

RUNS = ["split_b1", "joint_b1", "joint_b5", "joint_b10"]
LABELS = {"split_b1": "Split", "joint_b1": "Joint (Batch 1)", "joint_b5": "Joint (Batch 5)",
          "joint_b10": "Joint (Batch 10)"}
CATS = ["보상·복지", "워라밸", "성장·승진", "조직문화", "경영진·경영방향"]
SENTS = ["긍정", "부정", "혼합"]


def reduction(base, new):
    if base in (None, 0) or new is None:
        return None
    return (base - new) / base * 100


def pp(base, new):
    return None if base is None or new is None else (new - base) * 100


# ---------------------------------------------------------------------- independent recomputation
def gold_from_csv(path):
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    cat_gold, sent_gold, masked, keep = set(), {}, set(), []
    for _, r in raw.iterrows():
        listed = {c.strip() for c in r["review_category"].split(";") if c.strip()}
        cells = {c: r[c].strip() for c in CATS}
        if not any(v in ("긍정", "부정", "혼합", "중립") for v in cells.values()):
            continue
        keep.append(r["review_id"])
        for c in CATS:
            v = cells[c]
            if v == "미완료" or (c in listed and v in ("", "None")):
                masked.add((r["review_id"], c))
            elif v in ("긍정", "부정", "혼합", "중립"):
                cat_gold.add((r["review_id"], c))
                sent_gold[(r["review_id"], c)] = "혼합" if v == "중립" else v
    return keep, cat_gold, sent_gold, masked


def prf(pred, gold):
    tp = len(pred & gold)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gold) if gold else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0, "tp": tp,
            "predicted": len(pred), "gold": len(gold)}


def recompute(run_dir: Path, gold):
    keep, cat_gold, sent_gold, masked = gold
    names = sorted(run_dir.glob("*_by_categories.csv"))
    step = names[0]
    # the table SemIssueGroup reads: split -> after SemSentiment, joint -> after by_categories
    sem = sorted(run_dir.glob("*_SemSentiment.csv"))
    table = pd.read_csv(sem[0] if sem else step, index_col=0, dtype=str, keep_default_na=False)
    table = table[table["category"].isin(CATS)]
    table = table[[(a, b) not in masked for a, b in zip(table["review_id"], table["category"])]]
    pred_cat = set(zip(table["review_id"], table["category"]))
    said = {}
    for rid, cat, s in zip(table["review_id"], table["category"], table["sentiment"]):
        if s in SENTS:
            said.setdefault((rid, cat), set()).add(s)
    said = {k: (v.pop() if len(v) == 1 else "혼합") for k, v in said.items()}
    matched = [k for k in said if k in sent_gold]
    acc = sum(said[k] == sent_gold[k] for k in matched) / len(matched) if matched else 0.0
    f1s = []
    for c in SENTS:
        tp = sum(1 for k in matched if said[k] == c and sent_gold[k] == c)
        np_ = sum(1 for k in matched if said[k] == c)
        nt = sum(1 for k in matched if sent_gold[k] == c)
        if np_ or nt:
            p = tp / np_ if np_ else 0.0
            r = tp / nt if nt else 0.0
            f1s.append(2 * p * r / (p + r) if p + r else 0.0)
    triples_pred = {(k[0], k[1], v) for k, v in said.items()}
    triples_gold = {(k[0], k[1], v) for k, v in sent_gold.items()}
    per_cat_f1 = []
    for c in CATS:
        x = prf({p for p in pred_cat if p[1] == c}, {g for g in cat_gold if g[1] == c})
        per_cat_f1.append(x["f1"])
    return {"category_micro": prf(pred_cat, cat_gold), "category_macro_f1": sum(per_cat_f1) / len(per_cat_f1),
            "sentiment_macro_f1": sum(f1s) / len(f1s) if f1s else 0.0, "sentiment_accuracy": acc,
            "sentiment_pairs": len(matched), "joint_micro": prf(triples_pred, triples_gold)}


def contamination(run_dir: Path) -> dict:
    """Excerpts (every ' / ' piece, spaces ignored) found in their own review, or only in another one:
    a sign that a micro-batch reply mixed reviews up."""
    first = sorted(run_dir.glob("3_*.csv"))[0]
    t = pd.read_csv(first, index_col=0, dtype=str, keep_default_na=False)
    t = t[t["category"] != ""]
    squeeze = lambda x: "".join(str(x).split())
    texts = {rid: squeeze(txt) for rid, txt in zip(t["review_id"], t["review_text"])}
    reviews = pd.read_csv(run_dir / "2_by_period.csv", dtype=str, keep_default_na=False)
    corpus = {rid: squeeze(txt) for rid, txt in zip(reviews["review_id"], reviews["review_text"])}
    own = other_only = 0
    for rid, excerpt in zip(t["review_id"], t["extracted_review_text"]):
        pieces = [squeeze(x) for x in str(excerpt).split(" / ") if squeeze(x)]
        if all(x in texts[rid] for x in pieces):
            own += 1
        elif any(all(x in body for x in pieces) for other, body in corpus.items() if other != rid):
            other_only += 1
    return {"aspect_rows": len(t), "verbatim_in_own_review": own, "verbatim_rate": own / len(t) if len(t) else None,
            "found_only_in_another_review": other_only}


# ---------------------------------------------------------------------- rows
def row_of(name, s):
    o = s["evaluation"]["overall"]
    perf, inf = s["performance"], s["inference"]
    ext, tot = inf["extraction"], inf["total"]
    summ = inf["by_stage"].get("SemIssueGroup", {})
    return {
        "experiment": name, "method": LABELS.get(name, name), "extractor": s["experiment"]["extractor"],
        "batch_size": s["experiment"]["batch_size"], "workers": s["experiment"]["workers"],
        "reviews": s["dataset"]["evaluated_reviews"], "companies": s["dataset"]["evaluated_companies"],
        "gold_pairs": s["dataset"]["gold_sentiment_pairs"], "masked_pairs": s["dataset"]["masked_category_cells"],
        "category_micro_precision": o["category_micro"]["precision"],
        "category_micro_recall": o["category_micro"]["recall"], "category_micro_f1": o["category_micro"]["f1"],
        "category_macro_precision": o["category_macro"]["precision"],
        "category_macro_recall": o["category_macro"]["recall"], "category_macro_f1": o["category_macro"]["f1"],
        "sentiment_macro_precision": o["sentiment_macro_on_matched_categories"]["precision"],
        "sentiment_macro_recall": o["sentiment_macro_on_matched_categories"]["recall"],
        "sentiment_macro_f1": o["sentiment_macro_on_matched_categories"]["f1"],
        "sentiment_accuracy": o["sentiment_accuracy_on_matched_categories"],
        "sentiment_pairs": o["sentiment_evaluated_pairs"],
        "joint_micro_precision": o["joint_micro"]["precision"], "joint_micro_recall": o["joint_micro"]["recall"],
        "joint_micro_f1": o["joint_micro"]["f1"],
        "extraction_requests": ext["requests"], "extraction_successful": ext["successful_requests"],
        "extraction_failed": ext["failed_requests"], "extraction_retries": ext["retry_requests"],
        "extraction_prompt_tokens": ext["prompt_tokens"], "extraction_completion_tokens": ext["completion_tokens"],
        "extraction_total_tokens": ext["total_tokens"], "extraction_sec": perf["extraction_seconds"],
        "category_extraction_sec": perf["category_extraction_seconds"], "sentiment_sec": perf["sentiment_seconds"],
        "summarization_sec": perf["summarization_seconds"], "summarization_requests": summ.get("requests"),
        "total_requests": tot["requests"], "total_successful": tot["successful_requests"],
        "total_failed": tot["failed_requests"], "total_retries": tot["retry_requests"],
        "total_prompt_tokens": tot["prompt_tokens"], "total_completion_tokens": tot["completion_tokens"],
        "total_tokens": tot["total_tokens"], "total_sec": perf["pipeline_seconds"],
        "cache_hits": s["run"]["cache_hits"],
        "extraction_reviews_per_sec": perf["extraction_reviews_per_second"],
        "total_reviews_per_sec": perf["pipeline_reviews_per_second"],
        "extraction_latency_mean_sec": ext["latency_mean_sec"], "extraction_latency_median_sec": ext["latency_median_sec"],
        "extraction_latency_p95_sec": ext["latency_p95_sec"], "extraction_latency_sum_sec": ext["latency_sum_sec"],
        "extraction_prompt_eval_sec": ext.get("prompt_eval_sec_sum"),
        "extraction_token_generation_sec": ext.get("token_generation_sec_sum"),
        "extraction_generation_tokens_per_sec": ext.get("generation_tokens_per_sec_server"),
        "extraction_completion_tokens_per_wall_sec": ext.get("completion_tokens_per_wall_sec"),
        "total_latency_mean_sec": tot["latency_mean_sec"], "total_latency_median_sec": tot["latency_median_sec"],
        "total_latency_p95_sec": tot["latency_p95_sec"], "total_latency_sum_sec": tot["latency_sum_sec"],
        "total_prompt_eval_sec": tot.get("prompt_eval_sec_sum"),
        "total_token_generation_sec": tot.get("token_generation_sec_sum"),
        "total_generation_tokens_per_sec": tot.get("generation_tokens_per_sec_server"),
        "extracted_category_rows": perf["extracted_category_rows"],
        "failed_extraction_reviews": perf["failed_extraction_reviews"],
        "batch_recovery": s.get("batching"),
    }


def deltas(base, new, label):
    out = {"comparison": label, "baseline": base["experiment"], "optimized": new["experiment"]}
    for k in ["category_micro_f1", "category_micro_precision", "category_micro_recall", "sentiment_macro_f1",
              "sentiment_accuracy", "joint_micro_f1"]:
        out[f"{k}_change_pp"] = pp(base[k], new[k])
    for k in ["extraction_requests", "extraction_prompt_tokens", "extraction_completion_tokens",
              "extraction_total_tokens", "extraction_sec", "total_requests", "total_tokens", "total_sec"]:
        out[f"{k}_reduction_pct"] = reduction(base[k], new[k])
    out["extraction_speedup"] = base["extraction_sec"] / new["extraction_sec"]
    out["total_speedup"] = base["total_sec"] / new["total_sec"]
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--original-594", help="optional: the original 594-review CSV, to cross-check the gold labels")
    args = p.parse_args()
    root = Path(args.root)
    summaries = {n: json.loads((root / n / "summary.json").read_text()) for n in RUNS if (root / n / "summary.json").exists()}
    rows = {n: row_of(n, s) for n, s in summaries.items()}
    # repeats: run 1 is the main folder, runs 2.. are repeats/rN/<name>
    run_dirs = {n: [root / n] + sorted(d / n for d in (root / "repeats").glob("r*") if (d / n / "summary.json").exists())
                for n in rows}
    all_rows = {n: [row_of(n, json.loads((d / "summary.json").read_text())) | {"run": d.parent.name if d.parent != root else "r1"}
                    for d in dirs] for n, dirs in run_dirs.items()}
    numeric = [k for k in (next(iter(rows.values())) if rows else {})
               if all(isinstance(r[k], (int, float, type(None))) and not isinstance(r[k], bool)
                      for rs in all_rows.values() for r in rs)]
    mean = {n: {k: (sum(r[k] for r in rs) / len(rs) if all(r[k] is not None for r in rs) else None) for k in numeric}
            | {"experiment": n, "method": rs[0]["method"], "n_runs": len(rs)} for n, rs in all_rows.items()}
    std = {n: {k: (pd.Series([r[k] for r in rs]).std(ddof=1) if len(rs) > 1 and all(r[k] is not None for r in rs) else None)
               for k in numeric} for n, rs in all_rows.items()}
    comps = []
    for label, src in (("run1", rows), ("mean", mean)):
        if {"split_b1", "joint_b1"} <= set(src):
            comps.append({"basis": label, **deltas(src["split_b1"], src["joint_b1"], "A: Split -> Joint")})
        for b in ("joint_b5", "joint_b10"):
            if {"joint_b1", b} <= set(src):
                comps.append({"basis": label, **deltas(src["joint_b1"], src[b], f"B: Joint batch 1 -> batch {int(src[b]['batch_size'])}")})
    join = json.loads((root / "join_comparison.json").read_text()) if (root / "join_comparison.json").exists() else None
    if join:
        e, l = join["strategies"]["early_join"], join["strategies"]["late_join"]
        comps.append({"basis": "join medians", "comparison": "C: Early Join -> Late Join", "baseline": "early_join", "optimized": "late_join",
                      "scope": join["scope"],
                      "join_rows_reduction_pct": reduction(e["join_output_rows"], l["join_output_rows"]),
                      "join_time_median_reduction_pct": reduction(e["timing"]["join"]["median_ms"], l["timing"]["join"]["median_ms"]),
                      "processing_time_median_reduction_pct": reduction(e["timing"]["total"]["median_ms"], l["timing"]["total"]["median_ms"]),
                      "intermediate_bytes_reduction_pct": reduction(e["intermediate_bytes_sum"], l["intermediate_bytes_sum"]),
                      "join_speedup_median": e["timing"]["join"]["median_ms"] / l["timing"]["join"]["median_ms"],
                      "processing_speedup_median": e["timing"]["total"]["median_ms"] / l["timing"]["total"]["median_ms"],
                      "result_equal": join["equivalence_early_vs_late"]["equal"]})

    # ------------------------------------------------------------------ verification
    gold = gold_from_csv(args.data)
    keep, cat_gold, sent_gold, masked = gold
    checks = {"dataset": {"reviews": len(keep), "gold_category_pairs": len(cat_gold),
                          "gold_sentiment_pairs": len(sent_gold), "masked_pairs": len(masked),
                          "expected": {"reviews": 316, "gold_pairs": 805, "masked_pairs": 5}}}
    checks["dataset"]["ok"] = (len(keep), len(sent_gold), len(cat_gold), len(masked)) == (316, 805, 805, 5)
    ref = Path("/data/yejinhong/bkms/semop_server/reference/evaluated_review_ids.csv")
    if ref.exists():
        old = pd.read_csv(ref)["review_id"].tolist()
        checks["dataset"]["contains_all_311_reference_ids_in_order"] = [i for i in keep if i in set(old)] == old
        checks["dataset"]["added_reviews"] = len(set(keep) - set(old))
    if args.original_594:
        g2 = gold_from_csv(args.original_594)
        checks["dataset"]["same_gold_as_original_594_csv"] = (g2[0] == keep and g2[1] == cat_gold and g2[2] == sent_gold and g2[3] == masked)
    runs = {}
    data_sha = hashlib.sha256(Path(args.data).read_bytes()).hexdigest()
    for n, d in ((n if d.parent == root else f"{d.parent.name}/{n}", d) for n, dirs in run_dirs.items() for d in dirs):
        s = json.loads((d / "summary.json").read_text())
        rc = recompute(d, gold)
        o = s["evaluation"]["overall"]
        log = pd.read_csv(d / "requests.csv")
        ids = pd.read_csv(d / "evaluated_review_ids.csv")["review_id"].tolist()
        close = lambda a, b: abs(a - b) < 1e-9
        runs[n] = {
            "same_review_ids_and_order": ids == keep,
            "data_sha256_matches": s["run"]["data_sha256"] == data_sha,
            "category_micro_matches": all(close(rc["category_micro"][k], o["category_micro"][k]) for k in ["precision", "recall", "f1"]),
            "category_macro_f1_matches": close(rc["category_macro_f1"], o["category_macro"]["f1"]),
            "sentiment_macro_f1_matches": close(rc["sentiment_macro_f1"], o["sentiment_macro_on_matched_categories"]["f1"]),
            "sentiment_accuracy_matches": close(rc["sentiment_accuracy"], o["sentiment_accuracy_on_matched_categories"]),
            "sentiment_pairs_match": rc["sentiment_pairs"] == o["sentiment_evaluated_pairs"],
            "joint_micro_matches": all(close(rc["joint_micro"][k], o["joint_micro"][k]) for k in ["precision", "recall", "f1"]),
            "request_count_matches": len(log) == s["run"]["requests"] == s["inference"]["total"]["requests"],
            "token_totals_match": int(log["prompt_tokens"].sum()) == s["run"]["prompt_tokens"]
                                  and int(log["completion_tokens"].sum()) == s["run"]["completion_tokens"],
            "failures_in_log": int((~log["ok"]).sum()), "truncated": int(log["finish_reason"].eq("length").sum()),
            "cache_hits": s["run"]["cache_hits"],
            "excerpt_check": contamination(d),
            "recomputed": rc,
        }
        runs[n]["all_ok"] = all(v for k, v in runs[n].items() if k.endswith(("matches", "match", "order")))
    checks["runs"] = runs
    checks["comparison_rows_match_summaries"] = all(
        rows[n]["joint_micro_f1"] == summaries[n]["evaluation"]["overall"]["joint_micro"]["f1"] for n in rows)
    checks["mean_rows_recomputed"] = all(
        abs(mean[n]["total_sec"] - sum(r["total_sec"] for r in all_rows[n]) / len(all_rows[n])) < 1e-9 for n in mean)
    if join:
        checks["join"] = {"early_late_equal": join["equivalence_early_vs_late"]["equal"],
                          "late_equals_original_aggregate": join["late_vs_original_aggregate"]["equal"],
                          "early_join_rows_equal_reviews": join["strategies"]["early_join"]["join_output_rows"] == len(keep),
                          "company_info_one_row_per_company": join["one_to_many_check"]["company_info_rows"]
                          == join["one_to_many_check"]["company_info_unique_ids"]}

    any_run = next(iter(summaries.values()), None)
    runtime = {n: s.get("runtime", {}) for n, s in summaries.items()}
    dataset = {"data": args.data, "data_sha256": data_sha, **(any_run["dataset"] if any_run else {}),
               "verification": checks["dataset"],
               "note": "The server CSV holds the 316 reviews with a valid label (594-row original with "
                       "unlabelled reviews removed). Its 5 unfinished cells are blank sentiments of listed "
                       "categories and are masked, exactly as 미완료 in the original."}
    out = {"runs": rows, "repeats": all_rows, "mean_over_runs": mean, "std_over_runs": std, "comparisons": comps, "join": join and {k: join[k] for k in ["scope", "one_to_many_check",
           "equivalence_early_vs_late", "late_vs_original_aggregate", "strategies"]}}
    (root / "comparison.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    flat = pd.DataFrame([{k: v for k, v in r.items() if k != "batch_recovery"} for rs in all_rows.values() for r in rs]
                        + [{**m, "run": "mean"} for m in mean.values()]
                        + [{**sd, "experiment": n, "method": mean[n]["method"], "run": "std"} for n, sd in std.items()])
    flat = flat[["experiment", "method", "run", *[c for c in flat.columns if c not in ("experiment", "method", "run")]]]
    flat.to_csv(root / "comparison.csv", index=False)
    pd.DataFrame(comps).to_csv(root / "comparison_deltas.csv", index=False)
    (root / "verification.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (root / "evaluation_dataset_summary.json").write_text(json.dumps(dataset, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    first = next(iter(runtime.values()), {})
    same = {k: len({json.dumps(r.get(k), sort_keys=True) for r in runtime.values()}) == 1
            for k in ["ollama", "server_settings"]}
    same["gpu_name"] = len({r.get("gpus", [{}])[0].get("name") for r in runtime.values()}) == 1
    same["model_digest"] = len({next((m["digest"] for m in r.get("models", {}).get("models", [])
                                      if m["name"].startswith("qwen3.5-9b-32k")), None) for r in runtime.values()}) == 1
    rt = {"per_experiment": runtime, "identical_across_experiments": same,
          "summary": {"gpu": first.get("gpus"), "hostname": {n: r.get("hostname") for n, r in runtime.items()},
                      "ollama_version": first.get("ollama", {}).get("version"),
                      "models": [{k: m[k] for k in ["name", "digest", "size"]} | {"details": m["details"]}
                                 for m in first.get("models", {}).get("models", [])],
                      "server_settings": first.get("server_settings"),
                      "model_parameters": first.get("model", {}).get("parameters"),
                      "running_context_length": [m.get("context_length") for m in first.get("running_models", {}).get("models", [])],
                      "request_params": any_run and any_run["run"]["params"],
                      "workers": any_run and any_run["run"]["workers"], "cache_enabled": False,
                      "client": any_run and any_run["environment"],
                      "code_commit": any_run and any_run["code"]["commit"]}}
    (root / "runtime.json").write_text(json.dumps(rt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"rows": list(rows), "verification_ok": {n: r["all_ok"] for n, r in runs.items()},
                      "dataset_ok": checks["dataset"]["ok"], "identical": same}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
