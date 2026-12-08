#!/usr/bin/env python3
"""Compare the two result snapshots (v5_locked vs v8_rerun) cell by cell and write a Markdown + CSV report."""
import sys, pandas as pd, numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
a, b = ROOT / "data" / "snapshot_v5_locked", ROOT / "data" / "snapshot_v8_rerun"
rows = []
for fa in sorted(a.glob("Table[1-7]_*.csv")):
    fb = b / fa.name
    if not fb.exists():
        continue
    da, db = pd.read_csv(fa, encoding="utf-8-sig"), pd.read_csv(fb, encoding="utf-8-sig")
    if da.shape != db.shape:
        rows.append((fa.stem, "-", "-", f"shape {da.shape}", f"shape {db.shape}", ""))
    for i in range(min(len(da), len(db))):
        for c in da.columns:
            if c not in db.columns:
                continue
            x, y = da.at[i, c], db.at[i, c]
            if (pd.isna(x) and pd.isna(y)) or str(x) == str(y):
                continue
            try:
                d = f"{float(y) - float(x):+.4g}"
            except Exception:
                d = ""
            rows.append((fa.stem, str(da.iloc[i, 0])[:40] + (" | " + str(da.iloc[i, 1])[:30] if da.shape[1] > 1 else ""), c, x, y, d))
df = pd.DataFrame(rows, columns=["table", "row", "column", "v5_locked", "v8_rerun", "delta"])
df.to_csv(ROOT / "docs" / "SNAPSHOT_DIFF.csv", index=False, encoding="utf-8")
print(df.groupby("table").size().to_string())
print(len(df), "differing cells")
