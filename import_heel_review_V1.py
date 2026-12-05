#!/usr/bin/env python3
"""
import_heel_review_V1.py
Copy the PI's answers from the review workbook into inputs/heel_eschar_review_V2.csv.
Only rows listed in the workbook are updated. No API calls; the build is NOT run.

    python import_heel_review_V1.py
    python import_heel_review_V1.py --xlsx FILE --csv FILE   # e.g. to test on copies

Nothing is written unless every row is valid: heel and stable_dry_eschar from the dropdown
lists, reviewer filled in, 30 known and unique image_uid. The old CSV is backed up first.
"""
import argparse
import datetime as dt
import shutil
import sys
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook

BASE = Path(__file__).resolve().parent
HEEL = {"yes", "no", "unknown"}
ESCHAR = {"yes", "no", "not_assessable"}
N_EXPECTED = 30

ap = argparse.ArgumentParser()
ap.add_argument("--xlsx", default=str(BASE / "inputs" / "heel_eschar_review_20261203_V1.xlsx"))
ap.add_argument("--csv", default=str(BASE / "inputs" / "heel_eschar_review_V2.csv"))
a = ap.parse_args()
csv_path = Path(a.csv)

ws = load_workbook(a.xlsx, data_only=True)["review"]
head = [c.value for c in ws[1]]
col = {k: head.index(k) for k in ("image_uid", "heel", "stable_dry_eschar", "reviewer", "note")}
text = lambda v: "" if v is None else str(v).strip()  # noqa: E731
rows = []
for n, r in enumerate(ws.iter_rows(min_row=2, values_only=True), 2):
    if text(r[col["image_uid"]]):
        rows.append({"row": n, **{k: text(r[i]) for k, i in col.items()}})

df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
known, problems, seen = set(df["image_uid"]), [], set()
if len(rows) != N_EXPECTED:
    problems.append(f"workbook has {len(rows)} image rows, expected {N_EXPECTED}")
for r in rows:
    r["heel"], r["stable_dry_eschar"] = r["heel"].lower(), r["stable_dry_eschar"].lower()
    tag = f"row {r['row']} ({r['image_uid']})"
    if r["image_uid"] not in known:
        problems.append(f"{tag}: image_uid not in {csv_path.name}")
    if r["image_uid"] in seen:
        problems.append(f"{tag}: duplicate image_uid")
    seen.add(r["image_uid"])
    if r["heel"] not in HEEL:
        problems.append(f"{tag}: heel = {r['heel'] or 'blank'!r}, allowed {sorted(HEEL)}")
    if r["stable_dry_eschar"] not in ESCHAR:
        problems.append(f"{tag}: stable_dry_eschar = {r['stable_dry_eschar'] or 'blank'!r}, allowed {sorted(ESCHAR)}")
    if not r["reviewer"]:
        problems.append(f"{tag}: reviewer is blank")
if problems:
    sys.exit(f"NOT imported, {len(problems)} problem(s):\n- " + "\n- ".join(problems))

backup = csv_path.with_name(f"{csv_path.stem}_before_import_{dt.datetime.now():%Y%m%d_%H%M%S}.csv")
shutil.copy2(csv_path, backup)
df = df.set_index("image_uid")
for r in rows:
    for k in ("heel", "stable_dry_eschar", "reviewer", "note"):
        df.loc[r["image_uid"], k] = r[k]
df.reset_index().to_csv(csv_path, index=False, encoding="utf-8")
exc = sum(r["heel"] == "yes" and r["stable_dry_eschar"] == "yes" for r in rows)
print(f"Backup  -> {backup}\nUpdated {len(rows)} rows -> {csv_path}")
print(f"heel=yes and stable_dry_eschar=yes (debridement -> none): {exc}")
print("\nNow rebuild the reference:\n    python build_reference_V2.py --config config_V8.yaml")
