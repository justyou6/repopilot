#!/usr/bin/env python3
"""Download the public NLBSE'24 issue-report-classification dataset.

Source:
  https://github.com/nlbse2024/issue-report-classification
  "The NLBSE'24 Tool Competition" (Kallis et al., 2024)
  Training: 1500 issues; Test: 1500 issues; 5 repositories x 3 balanced classes
  (bug / feature / question), labels provided by the dataset authors.

Run:
  .\\.venv\\Scripts\\python.exe scripts\\prepare_data.py
"""
from __future__ import annotations

import csv
import io
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
BASE = "https://raw.githubusercontent.com/nlbse2024/issue-report-classification/main/data/"
FILES = {"train": "issues_train.csv", "test": "issues_test.csv"}


def main() -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for split, filename in FILES.items():
        dest = RAW_DIR / filename
        if dest.exists() and dest.stat().st_size > 100_000:
            print(f"[skip] {dest} already exists ({dest.stat().st_size} bytes)")
            continue
        print(f"[download] {BASE + filename}")
        r = requests.get(BASE + filename, timeout=90, headers={"User-Agent": "repopilot-mvp"})
        r.raise_for_status()
        dest.write_bytes(r.content)
        print(f"[ok] {dest} ({len(r.content)} bytes)")
    # lightweight sanity check
    for split, filename in FILES.items():
        with (RAW_DIR / filename).open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        from collections import Counter
        print(split, len(rows), Counter(r["label"] for r in rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
