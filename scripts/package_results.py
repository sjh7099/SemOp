"""Bundle the presentation material into presentation_results.zip: table images, comparison CSV/JSON,
analysis, verification and runtime summaries, and the code that regenerates the tables.
No review text, review IDs, raw data, model files or caches go into the archive.

    python scripts/package_results.py --root results/server_optimization
"""
import argparse
import zipfile
from pathlib import Path

FILES = ["analysis.md", "comparison.csv", "comparison_deltas.csv", "comparison.json", "join_comparison.json",
         "evaluation_dataset_summary.json", "verification.json", "runtime.json", "transport_check.json"]
FORBIDDEN = ("review_text", "evaluated_review_ids", "r_6cc6f40d34fd9610_")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default="results/server_optimization")
    args = p.parse_args()
    root = Path(args.root)
    repo = Path(__file__).resolve().parents[1]
    target = root / "presentation_results.zip"
    members = [(root / f, f"presentation_results/{f}") for f in FILES if (root / f).exists()]
    members += [(f, f"presentation_results/tables/{f.name}") for f in sorted((root / "tables").glob("*"))]
    members += [(repo / "scripts" / s, f"presentation_results/code/{s}")
                for s in ["make_tables.py", "compare_optimization.py"]]
    for path, _ in members:
        if path.suffix in (".csv", ".json", ".md"):
            text = path.read_text(encoding="utf-8")
            bad = [f for f in FORBIDDEN if f in text]
            if bad:
                raise SystemExit(f"{path} contains {bad}: not packaged")
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        for path, name in members:
            z.write(path, name)
    print(f"{target}: {len(members)} files")
    for _, name in members:
        print(" ", name)


if __name__ == "__main__":
    main()
