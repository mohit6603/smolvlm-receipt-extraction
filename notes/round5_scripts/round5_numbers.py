"""Totals for the README's round-5 sections, printed from the scored files only: summary, per-field, bootstrap and
paired-comparison files, counts made from the per-receipt match flags (no label or prediction text is printed),
and timing, for round 5 and round 4 on their 360 test receipts and rounds 1-3 scored again on the same 360
(results/test_smol_round4_ocr/same360_*). For round 5's invalid answers it prints the model's own text around the
JSON error and, for answers that hit the token limit, how many items they list and how many are different.

Usage: .venv/bin/python notes/round5_scripts/round5_numbers.py
"""
import csv
import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
R4 = "test_smol_round4_ocr"
RUN = "test_smol_round5_rapidocr"
SCALAR = ["company", "date", "address", "tax_number", "total", "tax_amount", "service_charge"]
RUNS = [("round 1 (360)", f"{R4}/same360_test_smol_full_2560", "test_smol_full_2560"),
        ("round 2 (360)", f"{R4}/same360_test_smol_round2_vision", "test_smol_round2_vision"),
        ("round 3 (360)", f"{R4}/same360_test_smol_round3_500m", "test_smol_round3_500m"),
        ("round 4 (360)", R4, R4),
        ("round 5 (360)", RUN, RUN)]


def rows(path):
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def main():
    names360 = set((ROOT / "splits/test360.txt").read_text().split())
    for label, res, out in RUNS:
        d = ROOT / "results" / res
        print(f"\n=== {label}: results/{res}")
        for r in rows(d / "summary.csv"):
            print(f"  {r['metric']}: {r['value']}")
        for r in rows(d / "bootstrap.csv"):
            print(f"  bootstrap {r['metric']}: {r['value']} ({r['low_2.5pct']}-{r['high_97.5pct']})")
        for r in rows(d / "per_field.csv"):
            vals = list(r.values())
            print(f"  field {vals[0]}: exact {vals[1]}, overall {vals[2]}, fuzzy {vals[3]}, label_null {r['label_null']}, "
                  f"hallucinated {vals[8]}, missed {vals[9]}")
        timing = {r["name"]: r for r in rows(ROOT / "outputs" / out / "timing.csv") if r["name"] in names360}
        wrong, seen = defaultdict(int), set()
        for r in rows(d / "per_receipt.csv"):
            if r["field"] in SCALAR:
                seen.add(r["receipt"])
                wrong[r["receipt"]] += int(r["overall_match"]) == 0
        assert seen == names360, (label, len(seen))
        invalid = {n for n, t in timing.items() if t["valid"] not in ("1", "True", "true")}
        c = Counter(min(wrong[n], 3) for n in seen - invalid)
        print(f"  receipts {len(seen)}; invalid answers {len(invalid)}; valid answers with 0/1/2/3+ wrong fields: "
              f"{c[0]}/{c[1]}/{c[2]}/{c[3]}; invalid answers wrong on all 7: {sum(wrong[n] == 7 for n in invalid)}")
        secs = [float(t["seconds"]) for t in timing.values()]
        toks = [int(t["output_tokens"]) for t in timing.values()]
        prompt = [int(t["prompt_tokens"]) for t in timing.values()]
        print(f"  timing over {len(secs)}: mean {statistics.mean(secs):.2f} s, median {statistics.median(secs):.2f} s, "
              f"max {max(secs):.2f} s, peak memory {max(float(t['peak_memory_gb']) for t in timing.values()):.2f} GB, "
              f"mean output tokens {statistics.mean(toks):.0f}, ms per output token {1000 * sum(secs) / sum(toks):.2f}, "
              f"mean prompt tokens {statistics.mean(prompt):.0f}, hit max tokens "
              f"{sum(t['hit_max_tokens'] in ('1', 'True', 'true') for t in timing.values())}")
        if out == RUN:
            for n in sorted(invalid):
                t = timing[n]
                raw = (ROOT / "outputs" / RUN / "raw" / f"{n}.txt").read_text()
                print(f"  invalid {n}: error {t['error']!r}; output tokens {t['output_tokens']}")
                try:
                    json.loads(raw)
                except json.JSONDecodeError as e:
                    print(f"    model text around the error: {raw[max(0, e.pos - 90):e.pos + 40]!r}")
                if t["hit_max_tokens"] in ("1", "True", "true"):
                    descs = re.findall(r'"description":"(.*?)"(?=,"quantity")', raw)
                    print(f"    hit the token limit: {len(descs)} item descriptions, {len(set(descs))} different")
    for tag in ("round4", "round2", "round3", "round1"):
        for r in rows(ROOT / "results" / RUN / f"compare_with_{tag}.csv"):
            print(f"compare_with_{tag}: " + ", ".join(f"{k}={v}" for k, v in r.items() if v != ""))


if __name__ == "__main__":
    main()
