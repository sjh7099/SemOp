"""Presentation tables (PNG 300 dpi + PDF + SVG) from the measured results. No number is typed here:
every value is read from comparison.json, written by compare_optimization.py.

    python scripts/make_tables.py --root results/server_optimization

Values are the mean over the repeated runs (n is printed under each table); per-run values and
standard deviations are in comparison.csv.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

plt.rcParams.update({"font.family": ["Liberation Sans", "Noto Sans CJK KR", "DejaVu Sans"],
                     "svg.fonttype": "none", "pdf.fonttype": 42})

HEADER_FILL = "#DCE6F2"     # light blue
RULE = "#1F3A5F"            # navy
SECTION_FILL = "#F2F5F9"
TEXT = "#111111"
NOTE = "#444444"
FS, FS_HEAD, FS_TITLE, FS_NOTE = 11, 10.5, 13, 8.5
PAD_X, ROW_H, HEAD_PAD = 9, 21, 7          # points


def fmt(v, kind):
    if v is None:
        return "N/A"
    if kind == "acc":
        return f"{v:.4f}"
    if kind == "int":
        return f"{round(v):,}"
    if kind == "sec":
        return f"{v:,.2f}"
    if kind == "sec3":
        return f"{v:,.3f}"
    if kind == "ms":
        return f"{v:,.3f}"
    if kind == "pct":
        return f"{v:.2f}".replace("-", "−")
    if kind == "pp":
        return f"{v:+.2f}".replace("-", "−")
    if kind == "x":
        return f"{v:.2f}×"
    if kind == "mb":
        return f"{v:.3f}"
    return str(v)


def draw(path: Path, title: str, headers: list[str], rows: list[list[str]], *, bold=(), notes=(), sections=None,
         align=None, emphasis_rows=()):
    """A booktabs-style table: navy rules, light-blue header, black body, bold cells in `bold`.
    sections: {row_index: label} draws a full-width shaded label row before that row."""
    sections = sections or {}
    ncol = len(headers)
    align = align or (["left"] + ["right"] * (ncol - 1))
    fig = plt.figure(figsize=(20, 10), dpi=300)
    r = fig.canvas.get_renderer()

    def width(text, size, weight="normal"):
        t = fig.text(0, 0, text, fontsize=size, fontweight=weight)
        w = t.get_window_extent(renderer=r).width * 72 / fig.dpi
        t.remove()
        return w

    col_w = []
    for c in range(ncol):
        cells = [width(line, FS_HEAD, "bold") for line in headers[c].split("\n")]
        cells += [width(row[c], FS, "bold") for row in rows]
        col_w.append(max(cells) + 2 * PAD_X)
    head_lines = max(h.count("\n") + 1 for h in headers)
    head_h = head_lines * FS_HEAD * 1.25 + 2 * HEAD_PAD
    table_w = sum(col_w)
    title_h = FS_TITLE * 2.0
    n_body = len(rows) + len(sections)
    body_h = n_body * ROW_H
    note_lines = [line for note in notes for line in wrap(note, table_w, width)]
    notes_h = (len(note_lines) * FS_NOTE * 1.45 + 6) if note_lines else 0
    W, H = table_w + 4, title_h + head_h + body_h + notes_h + 6
    fig.set_size_inches(W / 72, H / 72)
    fig.clear()
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    x0 = 2
    y = 2
    ax.text(x0, y + FS_TITLE * 0.9, title, fontsize=FS_TITLE, fontweight="bold", color=TEXT, va="baseline")
    y = title_h
    ax.add_patch(Rectangle((x0, y), table_w, head_h, facecolor=HEADER_FILL, edgecolor="none"))
    ax.plot([x0, x0 + table_w], [y, y], color=RULE, lw=1.6)
    xs = [x0 + sum(col_w[:c]) for c in range(ncol)]
    for c, h in enumerate(headers):
        xa = xs[c] + PAD_X if align[c] == "left" else xs[c] + col_w[c] - PAD_X if align[c] == "right" else xs[c] + col_w[c] / 2
        ax.text(xa, y + head_h / 2, h, fontsize=FS_HEAD, fontweight="bold", color=RULE, ha=align[c], va="center",
                linespacing=1.25, multialignment=align[c])
    y += head_h
    ax.plot([x0, x0 + table_w], [y, y], color=RULE, lw=0.9)
    for i, row in enumerate(rows):
        if i in sections:
            ax.add_patch(Rectangle((x0, y), table_w, ROW_H, facecolor=SECTION_FILL, edgecolor="none"))
            ax.text(x0 + PAD_X, y + ROW_H / 2, sections[i], fontsize=FS_NOTE + 0.5, fontstyle="italic",
                    color=RULE, va="center")
            if i:
                ax.plot([x0, x0 + table_w], [y, y], color=RULE, lw=0.6)
            y += ROW_H
        if i in emphasis_rows:
            ax.plot([x0, x0 + table_w], [y, y], color=RULE, lw=0.6)
        for c, cell in enumerate(row):
            xa = xs[c] + PAD_X if align[c] == "left" else xs[c] + col_w[c] - PAD_X if align[c] == "right" else xs[c] + col_w[c] / 2
            ax.text(xa, y + ROW_H / 2, cell, fontsize=FS, color=TEXT, ha=align[c], va="center",
                    fontweight="bold" if (i, c) in bold else "normal")
        y += ROW_H
    ax.plot([x0, x0 + table_w], [y, y], color=RULE, lw=1.6)
    y += 6
    for line in note_lines:
        y += FS_NOTE * 1.45
        ax.text(x0, y, line, fontsize=FS_NOTE, color=NOTE, va="baseline")
    path.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=300, facecolor="white")
    plt.close(fig)


def wrap(text, max_w, width):
    words, lines, cur = text.split(" "), [], ""
    for w in words:
        trial = f"{cur} {w}".strip()
        if width(trial, FS_NOTE) > max_w and cur:
            lines.append(cur)
            cur = w
        else:
            cur = trial
    return lines + ([cur] if cur else [])


def best(rows_vals, col, higher=True):
    vals = [v for v in rows_vals if v is not None]
    if not vals:
        return set()
    target = max(vals) if higher else min(vals)
    return {i for i, v in enumerate(rows_vals) if v is not None and abs(v - target) < 1e-12}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default="results/server_optimization")
    args = p.parse_args()
    root = Path(args.root)
    cmp = json.loads((root / "comparison.json").read_text())
    ds = json.loads((root / "evaluation_dataset_summary.json").read_text())
    out = root / "tables"
    M = cmp["mean_over_runs"]
    order = [n for n in ["split_b1", "joint_b1", "joint_b5", "joint_b10"] if n in M]
    nruns = sorted({int(M[n]["n_runs"]) for n in order})
    runs_note = f"Mean of {nruns[0]} runs per method" if len(nruns) == 1 else f"Mean of {nruns} runs"
    sample = (f"Evaluation set: {ds['evaluated_reviews']} reviews from {ds['evaluated_companies']} companies, pooled "
              f"(not averaged per company); {ds['gold_sentiment_pairs']} labelled review×category pairs; "
              f"{ds['masked_category_cells']} unfinished label cells masked.")
    env = json.loads((root / "runtime.json").read_text())["summary"]
    gpu = env["gpu"][0]["name"] if env.get("gpu") else "GPU"
    setup = (f"{gpu}, Ollama {env['ollama_version']}, qwen3.5-9b-32k (Q4_K_M, ctx 32768), temperature 0, "
             f"workers = {env['workers']}, no response cache, warmup excluded.")
    label = {n: M[n]["method"] for n in order}

    # 1. classification -------------------------------------------------------------------
    cols = [("category_micro_precision", "Category\nPrecision"), ("category_micro_recall", "Category\nRecall"),
            ("category_micro_f1", "Category\nF1"), ("sentiment_macro_precision", "Sentiment\nPrecision"),
            ("sentiment_macro_recall", "Sentiment\nRecall"), ("sentiment_macro_f1", "Sentiment\nF1"),
            ("sentiment_accuracy", "Sentiment\nAccuracy")]
    rows, bold = [], set()
    for c, (k, _) in enumerate(cols, 1):
        bold |= {(i, c) for i in best([M[n][k] for n in order], c)}
    for n in order:
        rows.append([label[n], *[fmt(M[n][k], "acc") for k, _ in cols]])
    pairs = ", ".join(f"{label[n]} {M[n]['sentiment_pairs']:.0f}" for n in order)
    draw(out / "01_classification_performance", "Table 1. Classification Performance",
         ["Method", *[h for _, h in cols]], rows, bold=bold,
         notes=[sample, "Category: micro average over (review, category) pairs. Sentiment: macro average over "
                "positive / negative / mixed (neutral → mixed), scored only on pairs whose category was found "
                f"(mean scored pairs: {pairs}).", f"{runs_note}. Bold = best in column. {setup}"])

    # 2. split vs joint -------------------------------------------------------------------
    if {"split_b1", "joint_b1"} <= set(M):
        keys = [("extraction_requests", "LLM Calls", "int"), ("extraction_prompt_tokens", "Input Tokens", "int"),
                ("extraction_completion_tokens", "Output Tokens", "int"), ("extraction_total_tokens", "Total Tokens", "int"),
                ("extraction_sec", "Extraction\nTime (s)", "sec"), ("total_sec", "Total\nTime (s)", "sec")]
        s, j = M["split_b1"], M["joint_b1"]
        red = lambda k: (s[k] - j[k]) / s[k] * 100 if s[k] else None
        rows = [["Split", *[fmt(s[k], f) for k, _, f in keys]], ["Joint", *[fmt(j[k], f) for k, _, f in keys]],
                ["Reduction (%)", *[fmt(red(k), "pct") for k, _, _ in keys]]]
        bold = {(i, c) for c, (k, _, _) in enumerate(keys, 1) for i in best([s[k], j[k]], c, higher=False)}
        draw(out / "02_split_vs_joint_efficiency", "Table 2. Split vs Joint — Efficiency (batch size 1)",
             ["Method", *[h for _, h, _ in keys]], rows, bold=bold, emphasis_rows={2},
             notes=["Calls and tokens: extraction stage (Split: SemExtractCategory + SemSentiment; Joint: SemAspectExtract). "
                    "Extraction time: those steps plus the category filter. Total time: data loading → extraction → "
                    f"SemIssueGroup summaries → aggregate (summaries: {s['summarization_requests']:.0f} vs "
                    f"{j['summarization_requests']:.0f} calls). Reduction = (Split − Joint) / Split × 100; "
                    "negative = Joint uses more.", f"{runs_note}. {setup}"])

    # 3. micro-batching -------------------------------------------------------------------
    bs = [n for n in ["joint_b1", "joint_b5", "joint_b10"] if n in M]
    if len(bs) > 1:
        b1 = M["joint_b1"]
        keys = [("category_micro_f1", "Category\nF1", "acc", True), ("sentiment_macro_f1", "Sentiment\nF1", "acc", True),
                ("joint_micro_f1", "Joint\nF1", "acc", True), ("extraction_requests", "LLM\nCalls", "int", False),
                ("extraction_total_tokens", "Total\nTokens", "int", False), ("extraction_sec", "Extraction\nTime (s)", "sec", False)]
        rows, bold = [], set()
        for c, (k, _, _, hi) in enumerate(keys, 1):
            bold |= {(i, c) for i in best([M[n][k] for n in bs], c, hi)}
        sp = [b1["extraction_sec"] / M[n]["extraction_sec"] for n in bs]
        bold |= {(i, len(keys) + 1) for i in best(sp, 0)}
        for n, x in zip(bs, sp):
            rows.append([f"{M[n]['batch_size']:.0f}", *[fmt(M[n][k], f) for k, _, f, _ in keys], fmt(x, "x")])
        per_run = "; ".join(f"batch {M[n]['batch_size']:.0f}: " + " / ".join(f"{r['extraction_sec']:.1f}" for r in cmp["repeats"][n])
                            for n in bs)
        outliers = []
        for n in bs:
            for r in cmp["repeats"][n]:
                if r["extraction_failed"]:
                    run_dir = root / n if r["run"] == "r1" else root / "repeats" / r["run"] / n
                    import pandas as pd
                    log = pd.read_csv(run_dir / "requests.csv")
                    bad = log[(~log["ok"]) & (log["stage"] == "SemAspectExtract")]
                    for b in bad.itertuples():
                        outliers.append(f"batch {M[n]['batch_size']:.0f} run {r['run'][1:]}: one request ended by "
                                        f"{b.error} after {b.completion_tokens:,} output tokens ({b.latency:.0f} s) and "
                                        "was retried successfully; its cost is included")
        draw(out / "03_micro_batching", "Table 3. Micro-batching — Joint Extraction",
             ["Batch\nSize", *[h for _, h, _, _ in keys], "Speedup\n(×)"], rows, bold=bold, align=["center"] + ["right"] * 7,
             notes=["Batch size = reviews per LLM request (parallel requests stay at 2). Calls, tokens and time: "
                    "extraction stage, recovery requests included. Joint F1: exact (review, category, sentiment) match, "
                    "micro. Speedup = Batch-1 extraction time / batch-k extraction time.",
                    f"Extraction time per run (s) — {per_run}." + (" " + "; ".join(outliers) + "." if outliers else ""),
                    f"{runs_note}. {setup}"])

    # 4. join -----------------------------------------------------------------------------
    join = cmp.get("join")
    if join:
        st = join["strategies"]
        eq = "Identical" if join["equivalence_early_vs_late"]["equal"] else "DIFFERENT"
        rows = []
        for n, lab in (("early_join", "Early Join"), ("late_join", "Late Join")):
            s = st[n]
            rows.append([lab, f"{s['join_left_rows']:,} → {s['join_output_rows']:,}",
                         fmt(s["intermediate_bytes_sum"] / 1e6, "mb"), fmt(s["join_output_bytes"] / 1e6, "mb"),
                         fmt(s["timing"]["join"]["median_ms"], "ms"), fmt(s["timing"]["total"]["median_ms"], "ms"), eq])
        keys = [None, None, "intermediate_bytes_sum", "join_output_bytes", ("join",), ("total",)]
        bold = set()
        for c, k in enumerate(keys):
            if k is None:
                continue
            vals = [st[n][k] if isinstance(k, str) else st[n]["timing"][k[0]]["median_ms"] for n in ("early_join", "late_join")]
            bold |= {(i, c) for i in best(vals, c, higher=False)}
        e = st["early_join"]
        draw(out / "04_join_optimization", "Table 4. Early Join vs Late Join (LLM inference excluded)",
             ["Join Strategy", "Rows at Join\n(in → out)", "Intermediate\nMemory (MB)", "Joined Table\nSize (MB)",
              "Join Time\n(ms, median)", "Processing Time\n(ms, median)", "Result\nEquivalence"],
             rows, bold=bold, align=["left", "center", "right", "right", "right", "right", "center"],
             notes=[f"Side table: {join['one_to_many_check']['company_info_rows']} rows (one per company: interview "
                    "summary + selected salary), joined on company_id. LLM outputs (extraction, summaries) are replayed "
                    "from the server Joint (Batch 1) run, so times cover the join and relational processing only.",
                    f"Processing = replayed extraction → category filter → grouping/counting → aggregate → join. "
                    f"{e['timing']['total']['n']} timed runs each, alternating order; intermediate memory = pandas deep "
                    "size summed over the tables built before the final result."])

    # 5. inference breakdown --------------------------------------------------------------
    keys = [("extraction_latency_mean_sec", "Average\nLatency (s)", "sec3"),
            ("extraction_prompt_eval_sec", "Prompt Evaluation\nTime (s)", "sec"),
            ("extraction_token_generation_sec", "Token Generation\nTime (s)", "sec"),
            ("extraction_generation_tokens_per_sec", "Generation Speed\n(tokens/s)", "sec"),
            ("extraction_reviews_per_sec", "Throughput\n(reviews/s)", "sec3")]
    rows, bold = [], set()
    higher = {"extraction_generation_tokens_per_sec": True, "extraction_reviews_per_sec": True}
    for c, (k, _, _) in enumerate(keys, 1):
        bold |= {(i, c) for i in best([M[n][k] for n in order], c, higher.get(k, False))}
    for n in order:
        rows.append([label[n], *[fmt(M[n][k], f) for k, _, f in keys]])
    draw(out / "05_inference_breakdown", "Table 5. LLM Inference Breakdown — Extraction Stage",
         ["Method", *[h for _, h, _ in keys]], rows, bold=bold,
         notes=["Average latency: client wall clock per request. Prompt evaluation / token generation time: Ollama "
                "prompt_eval_duration / eval_duration summed over requests (2 requests overlap, so sums exceed wall-clock "
                "time). Generation speed = output tokens / token generation time (per request stream). "
                "Throughput = reviews / extraction wall-clock time.", f"{runs_note}. {setup}"])

    # 6. summary --------------------------------------------------------------------------
    comps = [c for c in cmp["comparisons"] if c.get("basis") == "mean"]
    rows = []
    for c in comps:
        base, opt = label.get(c["baseline"], c["baseline"]), label.get(c["optimized"], c["optimized"])
        rows.append([c["comparison"].split(": ")[1].replace("->", "→"), base, opt, fmt(c["joint_micro_f1_change_pp"], "pp"),
                     fmt(c["extraction_requests_reduction_pct"], "pct"), fmt(c["extraction_total_tokens_reduction_pct"], "pct"),
                     fmt(c["extraction_sec_reduction_pct"], "pct"), fmt(c["extraction_speedup"], "x")])
    sections = {0: "LLM pipeline — extraction stage (calls, tokens, time); F1 = joint exact-match micro F1"}
    jc = next((c for c in cmp["comparisons"] if c["comparison"].startswith("C:")), None)
    if jc:
        sections[len(rows)] = "Join placement — relational processing only (LLM inference excluded, results identical)"
        rows.append(["Early → Late Join", "Early Join", "Late Join", fmt(0.0, "pp") if jc["result_equal"] else "N/A",
                     "N/A", "N/A", fmt(jc["processing_time_median_reduction_pct"], "pct"),
                     fmt(jc["processing_speedup_median"], "x")])
    draw(out / "06_optimization_summary", "Table 6. Overall Optimization Summary",
         ["Optimization", "Baseline", "Optimized", "F1 Change\n(%p)", "Call\nReduction (%)", "Token\nReduction (%)",
          "Time\nReduction (%)", "Speedup\n(×)"], rows, sections=sections,
         align=["left", "left", "left", "right", "right", "right", "right", "right"],
         notes=["Reduction (%) = (Baseline − Optimized) / Baseline × 100; negative = higher cost. Speedup = baseline "
                "time / optimized time. F1 change in percentage points. LLM rows: mean of the repeated runs; "
                "join row: median processing time; no LLM calls or tokens are involved (N/A)."])
    print("tables written to", out)


if __name__ == "__main__":
    main()
