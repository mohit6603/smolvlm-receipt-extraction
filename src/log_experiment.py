"""Add (or update) one row in results/experiments.csv from a scored run.

Usage (from the project folder, after src/evaluate.py has scored the run):
    .venv/bin/python src/log_experiment.py --run dev100_base_prompt_short --change "no fine-tuning, short prompt"

Reads results/<run>/summary.csv, outputs/<run>/timing.csv and outputs/<run>/raw/*.txt.
Columns: run, what changed, overall %, exact %, line-item F1 %, valid JSON %, mean seconds per receipt, peak memory (GB),
receipts that hit the token limit, receipts that looped, number of receipts.

"Looped" = hit the token limit and the last 800 characters repeat with a period of at most 400 characters
(95% of characters equal to the one a period earlier), e.g. "service_price_service_price_..." or the same
line item block written again and again.
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT  # noqa: E402

COLUMNS = ["run", "what_changed", "overall_pct", "exact_pct", "line_item_f1_pct", "valid_json_pct",
           "mean_seconds_per_receipt", "peak_memory_gb", "hit_max_tokens", "looped", "receipts"]


def is_loop(text, window=800, max_period=400):
    s = text[-window:]
    for p in range(1, max_period + 1):
        n = len(s) - p
        if n >= p and sum(s[i] == s[i + p] for i in range(n)) >= 0.95 * n:
            return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--change", required=True, help="what changed in this run, in a few words")
    args = ap.parse_args()

    summary = dict(csv.reader(open(ROOT / "results" / args.run / "summary.csv")))
    timing = list(csv.DictReader(open(ROOT / "outputs" / args.run / "timing.csv")))
    hits = [r for r in timing if r["hit_max_tokens"] == "True"]
    loops = [r for r in hits if is_loop((ROOT / "outputs" / args.run / "raw" / f"{r['name']}.txt").read_text())]
    row = {
        "run": args.run, "what_changed": args.change,
        "overall_pct": summary["overall_accuracy_pct (7 scalar fields, spaces and punctuation ignored)"],
        "exact_pct": summary["macro_exact_accuracy_pct (7 scalar fields)"],
        "line_item_f1_pct": summary["line_items_f1_pct"],
        "valid_json_pct": summary["valid_json_pct"],
        "mean_seconds_per_receipt": f"{sum(float(r['seconds']) for r in timing) / len(timing):.2f}",
        "peak_memory_gb": f"{max(float(r['peak_memory_gb']) for r in timing):.2f}",
        "hit_max_tokens": len(hits), "looped": len(loops), "receipts": summary["receipts"],
    }
    path = ROOT / "results" / "experiments.csv"
    rows = list(csv.DictReader(open(path))) if path.exists() else []
    rows = [r for r in rows if r["run"] != args.run] + [row]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    print(", ".join(f"{k}={v}" for k, v in row.items()))


if __name__ == "__main__":
    main()
