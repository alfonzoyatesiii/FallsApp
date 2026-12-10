"""Scores the red-flag word rules on short, hurried phrases. No API key needed: python benchmark/check_redflags.py
Each row of redflag_phrases.csv lists the flags a person would expect. A phrase passes only when the flags match exactly."""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
from agent import detect_red_flags  # noqa: E402

rows = list(csv.DictReader(open(HERE / "redflag_phrases.csv", encoding="utf-8")))
passed = 0
for r in rows:
    want = set(filter(None, r["expected_flags"].split("|")))
    got = set(detect_red_flags(r["phrase"]))
    ok = want == got
    passed += ok
    print(("PASS " if ok else "FAIL ") + r["phrase"] + ("" if ok else f"   expected {sorted(want)} got {sorted(got)}"))
print(f"\n{passed} of {len(rows)} phrases matched exactly")
