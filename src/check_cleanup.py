"""Check the cleanup rules in src/run_model.py against the train labels (test labels are never read).

Usage (from the project folder):
    .venv/bin/python src/check_cleanup.py

A cleanup rule may only remove text that no label ever contains. For each rule this script counts the train
labels that contain the text the rule removes (must be 0), and checks that clean_values() leaves every
train label unchanged when the label is treated as a prediction.
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT  # noqa: E402
from run_model import clean_values  # noqa: E402

labels = {p.stem: json.loads(p.read_text()) for p in (ROOT / "train" / "receipt_labeled_text").glob("*.json")}
amounts = [(n, v) for n, l in labels.items() for v in [l["total"], l["tax_amount"], l["service_charge"]] +
           [x for it in (l["line_items"] or []) for x in (it["unit_price"], it["amount"])] if v is not None]
texts = [(n, k, l[k]) for n, l in labels.items() for k in ("company", "date", "address", "tax_number") if l[k] is not None]
descs = [(n, it["description"]) for n, l in labels.items() for it in (l["line_items"] or [])]

checks = {
    "rule 1: a value is the string 'null'": [(n, k) for n, k, v in texts if v.strip().lower() == "null"]
    + [(n, d) for n, d in descs if d.strip().lower() == "null"],
    "rule 2: an amount has a currency symbol, letter or comma": [(n, v) for n, v in amounts if re.search(r"[^\d.\-]", v)],
    "rule 3: a tax_number starts with a non-digit or ends with ')'": [
        (n, l["tax_number"]) for n, l in labels.items() if l["tax_number"] and re.search(r"^\D|\)$", l["tax_number"].strip())],
    "rule 4: a company has a bracketed registration number": [
        (n, l["company"]) for n, l in labels.items() if l["company"] and re.search(r"\(\s*\d{3,}[-\s]?[A-Z]?\s*\)", l["company"])],
    "rule 5: an item description has '@' or '##'": [(n, d) for n, d in descs if "@" in d or "##" in d],
}
ok = True
for rule, hits in checks.items():
    print(f"{rule}: {len(hits)} train labels" + (f"  e.g. {hits[:3]}" if hits else ""))
    ok &= not hits
changed = [n for n, l in labels.items() if clean_values(l) != l]
print(f"clean_values changes {len(changed)} of {len(labels)} train labels" + (f": {changed[:5]}" if changed else ""))
print("ALL RULES SAFE" if ok and not changed else "SOME RULE WOULD CHANGE A LABEL - do not adopt it")
