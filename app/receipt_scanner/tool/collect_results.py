"""Turn the RESULT lines printed by integration_test/extract_test.dart into a run folder that the project's
scorer can read: outputs/<run>/receiptN.json (the 8 fields), raw/receiptN.txt (the OCR text) and timing.csv.

Usage (from the project root):
    python3 app/receipt_scanner/tool/collect_results.py LOGFILE RUN
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def main():
    log, run = Path(sys.argv[1]), sys.argv[2]
    out = ROOT / "outputs" / run
    (out / "raw").mkdir(parents=True, exist_ok=True)
    rows, errors = [], 0
    for line in log.read_text(errors="replace").splitlines():
        start = line.find("RESULT\t")
        if start < 0:
            continue
        _, name, payload = line[start:].split("\t", 2)
        data = json.loads(payload)
        if "error" in data:
            errors += 1
            rows.append([name, "", "", False, data["error"]])
            continue
        (out / f"{name}.json").write_text(json.dumps(data["fields"], indent=4, ensure_ascii=False) + "\n")
        (out / "raw" / f"{name}.txt").write_text(data["raw"] + "\n")
        rows.append([name, f"{data['ms'] / 1000:.3f}", ";".join(sorted(data["checks"])), True, ""])
    with open(out / "timing.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["name", "seconds", "checks", "valid", "error"])
        w.writerows(rows)
    (out / "run_config.json").write_text(json.dumps({
        "pipeline": "Flutter app extractor: Google ML Kit text recognition (Latin, on device) + rule parser "
                    "(app/receipt_scanner/lib/services/receipt_parser.dart)",
        "device": "iOS simulator on the Mac (timings are the simulator's, not a phone's)",
        "log": str(log),
    }, indent=2) + "\n")
    print(f"{len(rows)} receipts, {errors} errors -> {out}")


if __name__ == "__main__":
    main()
