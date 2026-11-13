"""95% ranges for overall and exact accuracy by bootstrap resampling of receipts.

Usage (from the project folder, after src/evaluate.py has scored the run):
    .venv/bin/python src/bootstrap.py --run test_final

Reads results/<run>/per_receipt.csv. For each receipt, its score is the mean over the 7 single-value fields
(overall_match for overall accuracy, exact for exact accuracy); the run's accuracy is the mean over receipts,
which equals the headline numbers in summary.csv. 20,000 resamples of receipts with replacement (seed 0);
the 95% range is the 2.5th to 97.5th percentile. Writes results/<run>/bootstrap.csv.
"""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT  # noqa: E402

SCALAR = ["company", "date", "address", "tax_number", "total", "tax_amount", "service_charge"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--resamples", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    res = ROOT / "results" / args.run
    scores = defaultdict(lambda: {"overall": [], "exact": []})
    for r in csv.DictReader(open(res / "per_receipt.csv", encoding="utf-8")):
        if r["field"] in SCALAR:
            scores[r["receipt"]]["overall"].append(int(r["overall_match"]))
            scores[r["receipt"]]["exact"].append(int(r["exact"]))
    assert all(len(s["overall"]) == len(SCALAR) for s in scores.values())

    rng = np.random.default_rng(args.seed)
    n = len(scores)
    idx = rng.integers(0, n, size=(args.resamples, n))
    rows = []
    for metric in ("overall", "exact"):
        per_receipt = np.array([np.mean(s[metric]) for s in scores.values()])
        boot = per_receipt[idx].mean(axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        rows.append([f"{metric}_accuracy_pct", f"{100 * per_receipt.mean():.2f}", f"{100 * lo:.2f}", f"{100 * hi:.2f}"])
        print(f"{metric} accuracy {100 * per_receipt.mean():.2f}% (95% range {100 * lo:.2f}-{100 * hi:.2f}%), {n} receipts")
    with open(res / "bootstrap.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["metric", "value", "low_2.5pct", "high_97.5pct"])
        w.writerows(rows)
        w.writerow(["resamples", args.resamples, "", ""])
        w.writerow(["seed", args.seed, "", ""])


if __name__ == "__main__":
    main()
