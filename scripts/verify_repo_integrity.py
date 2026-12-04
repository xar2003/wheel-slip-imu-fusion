#!/usr/bin/env python3
"""Automated pre-release integrity, privacy, hygiene, and unit-test verifier."""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

REPO_ROOT = Path(__file__).resolve().parents[1]

FORBIDDEN_PATTERNS = [
    (re.compile(r"C:[\\/]+Users[\\/]+19785", re.I), "local_windows_username_path"),
    (re.compile(r"E:[\\/]+Desktop[\\/]+longhui", re.I), "local_windows_project_path"),
    (re.compile(r"/home/sxr/", re.I), "local_pi_home_path"),
    (re.compile(r"sxr@192\.168\.", re.I), "local_ssh_target"),
    (re.compile(r"192\.168\.80\.(188|144|154)"), "private_wlan_ip"),
    (re.compile(r"BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY"), "private_key"),
    (re.compile(r"prospective_o55|grid54_independent_review[\\/]+prospective", re.I), "sealed_prospective_path"),
]
TEXT_EXTS = {".py", ".md", ".json", ".csv", ".txt", ".toml", ".cff", ".yml", ".yaml", ".jsonl"}


def main() -> int:
    failures: list[str] = []
    scanned = 0
    max_file_mb = 0.0
    total_mb = 0.0

    for f in sorted(REPO_ROOT.rglob("*")):
        if ".git" in f.parts:
            continue
        if f.is_dir() and f.name == "__pycache__":
            failures.append(f"PYCACHE_DIR: {f.relative_to(REPO_ROOT)}")
            continue
        if not f.is_file():
            continue
        rel = f.relative_to(REPO_ROOT).as_posix()
        if f.suffix in (".pyc", ".pyo", ".tmp"):
            failures.append(f"RESIDUAL_FILE: {rel}")
        # Ensure zero O55-O90 or prospective files
        for part in f.relative_to(REPO_ROOT).parts:
            if part == "prospective" or re.match(r"^O(5[5-9]|[6-8][0-9]|90)\b", part):
                failures.append(f"SEALED_HOLDOUT_FILE: {rel}")
        sz_mb = f.stat().st_size / 1e6
        total_mb += sz_mb
        if sz_mb > max_file_mb:
            max_file_mb = sz_mb
        if sz_mb >= 50.0:
            failures.append(f"OVERSIZED_FILE (>50MB): {rel} ({sz_mb:.2f} MB)")

        if f.suffix.lower() in TEXT_EXTS and rel != "scripts/verify_repo_integrity.py":
            scanned += 1
            txt = f.read_text(encoding="utf-8", errors="ignore")
            for pat, label in FORBIDDEN_PATTERNS:
                m = pat.search(txt)
                if m:
                    failures.append(f"PRIVACY_LEAK [{label}] in {rel}: {m.group(0)!r}")

    print(f"Scanned {scanned} text files | repo size = {total_mb:.2f} MB | max file = {max_file_mb:.2f} MB")
    if failures:
        print(f"FAILURES ({len(failures)}):")
        for x in failures[:30]:
            print("  -", x)
        return 1

    # Run unit tests cleanly
    print("Running tests/test_causal_invariants.py ...")
    res = subprocess.run([sys.executable, "-B", "-m", "unittest", "discover", "-s", str(REPO_ROOT / "tests"), "-v"], check=False)
    if res.returncode != 0:
        print("UNIT TESTS FAILED")
        return res.returncode

    print("REPO INTEGRITY & PRIVACY CHECK: 100% PASS!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
