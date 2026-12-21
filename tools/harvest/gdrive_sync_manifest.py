#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Generate deterministic content-addressed manifests for syncing vault_staging/
to the 30 TB Google Drive research vault (via Google Drive plugin or rclone)."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Google Drive vault sync manifest.")
    parser.add_argument("--repo-root", default=".", help="Path to body-simulator repository")
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve()
    staging = repo_root / "vault_staging" / "papers"
    out_path = repo_root / "research" / "manifests" / "vault_sync_manifest.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    entries = []
    if staging.exists():
        for p in sorted(staging.rglob("*")):
            if p.is_file():
                rel = p.relative_to(repo_root / "vault_staging").as_posix()
                entries.append({
                    "vault_relpath": rel,
                    "gdrive_target": f"body-simulator-vault/{rel}",
                    "bytes": p.stat().st_size,
                    "sha256": sha256_file(p),
                })

    with out_path.open("w", encoding="utf-8") as fh:
        for e in entries:
            fh.write(json.dumps(e) + "\n")

    print(f"Wrote {len(entries)} file entries to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
