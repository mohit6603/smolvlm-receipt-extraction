"""Paired comparison of two scored runs on the same receipts: the difference in overall and exact accuracy
(run B minus run A), with a 95% range by bootstrap resampling of receipts.

Usage (from the project folder, after src/evaluate.py has scored both runs):
    .venv/bin/python src/compare_runs.py --a test_smol_full_2560 --b test_smol_round2_vision \
        --out results/test_smol_round2_vision/compare_with_round1.csv

Each receipt's score is computed as in src/bootstrap.py: the mean over the 7 single-value fields (overall_match for
overall accuracy, exact for exact accuracy). Both runs are resampled with the same receipts (paired), 20,000 resamples
with replacement (seed 0); the 95% range is the 2.5th to 97.5th percentile of the difference. It also counts the
receipts where run B scores higher, lower or the same as run A. Only these totals are printed.
"""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bootstrap import SCALAR  # noqa: E402
from common import ROOT  # noqa: E402


def receipt_scores(run):
    scores = defaultdict(lambda: {"overall": [], "exact": []})
    for r in csv.DictReader(open(ROOT / "results" / run / "per_receipt.csv", encoding="utf-8")):
        if r["field"] in SCALAR:
            scores[r["receipt"]]["overall"].append(int(r["overall_match"]))
            scores[r["receipt"]]["exact"].append(int(r["exact"]))
    assert all(len(s["overall"]) == len(SCALAR) for s in scores.values())
    return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="the run to compare against")
    ap.add_argument("--b", required=True, help="the new run")
    ap.add_argument("--resamples", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", help="optional CSV file for the results")
    args = ap.parse_args()

    a, b = receipt_scores(args.a), receipt_scores(args.b)
    assert a.keys() == b.keys(), "the two runs must cover the same receipts"
    names = sorted(a)
    rng = np.random.default_rng(args.seed)
    idx = rng.integers(0, len(names), size=(args.resamples, len(names)))
    rows = []
    for metric in ("overall", "exact"):
        sa = np.array([np.mean(a[n][metric]) for n in names])
        sb = np.array([np.mean(b[n][metric]) for n in names])
        diff = sb - sa
        boot = diff[idx].mean(axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        higher, lower = int((diff > 0).sum()), int((diff < 0).sum())
        same = len(names) - higher - lower
        rows.append([f"{metric}_accuracy_pct", f"{100 * sa.mean():.2f}", f"{100 * sb.mean():.2f}",
                     f"{100 * diff.mean():+.2f}", f"{100 * lo:+.2f}", f"{100 * hi:+.2f}", higher, lower, same])
        print(f"{metric} accuracy: {args.a} {100 * sa.mean():.2f}%, {args.b} {100 * sb.mean():.2f}%, "
              f"difference {100 * diff.mean():+.2f} points (95% range {100 * lo:+.2f} to {100 * hi:+.2f}); "
              f"B higher on {higher} receipts, lower on {lower}, same on {same} ({len(names)} receipts)")
    if args.out:
        with open(args.out, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["metric", f"a_{args.a}", f"b_{args.b}", "difference_points", "low_2.5pct", "high_97.5pct",
                        "receipts_b_higher", "receipts_b_lower", "receipts_same"])
            w.writerows(rows)
            w.writerow(["resamples", args.resamples, "", "", "", "", "", "", ""])
            w.writerow(["seed", args.seed, "", "", "", "", "", "", ""])


if __name__ == "__main__":
    main()
