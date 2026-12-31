# Integrity check for the validation set JSON/CSV.
"""Quick integrity check for the validation set files like for csv and json."""
import csv
import json
from pathlib import Path

BASE = Path(__file__).parent

with open(BASE / "validation_set.json", encoding="utf-8") as f:
    data = json.load(f)

print(f"JSON: {len(data)} records loaded OK")
in_scope = sum(1 for r in data if r["in_scope"])
out_scope = sum(1 for r in data if not r["in_scope"])
print(f"  In-scope: {in_scope}, Out-of-scope: {out_scope}")

cats: dict[str, int] = {}
for r in data:
    cats[r["category"]] = cats.get(r["category"], 0) + 1
for cat, n in sorted(cats.items()):
    print(f"  {cat}: {n}")

with open(BASE / "validation_set.csv", newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

print(f"\nCSV: {len(rows)} records loaded OK")
ids_json = {r["id"] for r in data}
ids_csv = {r["id"] for r in rows}
mismatch = ids_json.symmetric_difference(ids_csv)
print(
    "ID mismatch between JSON and CSV:",
    mismatch if mismatch else "None — files are in sync",
)

# Check all JSON records have required fields
required = {"id", "category", "in_scope", "question",
            "expected_source", "key_facts", "expected_answer_summary"}
for r in data:
    missing = required - r.keys()
    if missing:
        print(f"  WARNING {r['id']} missing fields: {missing}")
    if r["in_scope"] and not r["key_facts"]:
        print(f"  WARNING {r['id']} is in-scope but has no key_facts")
print("Field check complete.")
