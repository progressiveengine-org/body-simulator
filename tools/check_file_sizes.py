#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Report C++/header file line counts against the ~1000-line modularity budget."""

import argparse
import os
import sys
from collections import defaultdict


def scan_files(roots: list[str]) -> list[tuple[int, str]]:
    rows: list[tuple[int, str]] = []
    exts = (".cpp", ".h", ".hpp", ".inl")
    for root in roots:
        if not os.path.isdir(root):
            continue
        for dirpath, _, filenames in os.walk(root):
            for fn in filenames:
                if not fn.endswith(exts):
                    continue
                path = os.path.join(dirpath, fn)
                with open(path, "rb") as f:
                    n_lines = sum(1 for _ in f)
                rows.append((n_lines, os.path.relpath(path)))
    rows.sort(reverse=True)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description="Audit C++ source file sizes against modularity targets.")
    ap.add_argument("--soft", type=int, default=1000, help="Soft line-count target per file (default: 1000)")
    ap.add_argument("--hard", type=int, default=1500, help="Large monolith threshold (default: 1500)")
    ap.add_argument("--roots", nargs="+", default=["src", "tools"], help="Directories to scan")
    args = ap.parse_args()

    rows = scan_files(args.roots)
    total_lines = sum(n for n, _ in rows)
    over_soft = [(n, p) for n, p in rows if n > args.soft]
    over_hard = [(n, p) for n, p in rows if n > args.hard]

    by_dir: dict[str, int] = defaultdict(int)
    for n, p in rows:
        parts = p.split(os.sep)
        key = os.path.join(parts[0], parts[1]) if len(parts) >= 3 else parts[0]
        by_dir[key] += n

    print(f"=== Body Simulator C++ Modularity Report (soft={args.soft}, hard={args.hard}) ===")
    print(f"Total files: {len(rows)} | Total lines: {total_lines:,} | >{args.soft}: {len(over_soft)} | >{args.hard}: {len(over_hard)}")
    print("\nLines by subsystem:")
    for k, v in sorted(by_dir.items(), key=lambda kv: -kv[1]):
        print(f"  {k:28s} {v:7,d} lines")

    print(f"\nFiles exceeding {args.soft} lines ({len(over_soft)}):")
    for n, p in over_soft:
        tag = "MONOLITH" if n > args.hard else "soft    "
        print(f"  [{tag}] {n:5d}  {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
