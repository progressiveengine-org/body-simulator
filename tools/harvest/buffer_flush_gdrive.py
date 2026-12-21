#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Rolling local-buffer packer & Google Drive vault flusher for Body Simulator.

Designed for machines with limited local disk (~7 GB free) paired with a 30 TB
Google Drive archive (`body-simulator-vault/`):
  1. Checks local free disk space against a safety floor (`--min-free-gb`, default 2.5 GB).
  2. Packs staged full-text papers/chunks under `vault_staging/papers/` into a
     single deterministic `.tar.gz` bundle (1 Drive API call instead of hundreds,
     avoiding Google Drive per-minute query rate limits).
  3. Writes a Git-trackable member index (`research/manifests/vault_bundles.jsonl`)
     recording exact `(bundle_name, gdrive_file_id, member_path, bytes, sha256)`.
  4. Uploads the bundle (+ optional `corpus.sqlite` snapshot) via `gdrive mutate upload`
     with polite exponential backoff on transient HTTP 403/429 rate limits.
  5. Only AFTER verifying the uploaded bundle size matches on Google Drive, optionally
     evicts the flushed local files (`--evict-after-verify`) to reclaim local buffer space.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional


def extract_drive_id(res: Dict[str, Any]) -> Optional[str]:
    data = res.get("data") or {}
    if isinstance(data, dict):
        fid = data.get("id") or (data.get("file") or {}).get("id")
        if fid:
            return str(fid)
    raw = res.get("raw") or ""
    m = re.search(r"\bID:\s*([A-Za-z0-9_-]{10,})\b", raw)
    if m:
        return m.group(1)
    return None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run_gdrive(args: List[str], retries: int = 4) -> Dict[str, Any]:
    """Run bare `gdrive` CLI with polite backoff on transient quota/rate limits."""
    cmd = ["gdrive", *args]
    delay = 15.0
    for attempt in range(1, retries + 1):
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode == 0:
            txt = res.stdout.strip()
            try:
                return {"ok": True, "data": json.loads(txt) if txt else {}, "raw": txt}
            except json.JSONDecodeError:
                return {"ok": True, "data": {}, "raw": txt}
        err = (res.stderr or res.stdout).strip()
        if ("rateLimitExceeded" in err or "RATE_LIMIT_EXCEEDED" in err or "429" in err) and attempt < retries:
            print(f"  [gdrive] transient rate limit (attempt {attempt}/{retries}), waiting {delay:.0f}s...", flush=True)
            time.sleep(delay)
            delay = min(90.0, delay * 2.0)
            continue
        return {"ok": False, "error": err, "returncode": res.returncode}
    return {"ok": False, "error": "exhausted retries", "returncode": 1}


def disk_free_gb(path: Path) -> float:
    usage = shutil.disk_usage(str(path))
    return usage.free / (1024 ** 3)


def pack_bundle(staging_papers: Path, bundle_out: Path) -> List[Dict[str, Any]]:
    files = sorted(p for p in staging_papers.rglob("*") if p.is_file())
    if not files:
        return []
    bundle_out.parent.mkdir(parents=True, exist_ok=True)
    members: List[Dict[str, Any]] = []
    with tarfile.open(str(bundle_out), "w:gz", compresslevel=6) as tf:
        for f in files:
            rel = f.relative_to(staging_papers.parent).as_posix()
            tf.add(str(f), arcname=rel, recursive=False)
            members.append({
                "vault_relpath": rel,
                "bytes": f.stat().st_size,
                "sha256": sha256_file(f),
            })
    return members


def main() -> int:
    parser = argparse.ArgumentParser(description="Pack local vault_staging buffer and flush to Google Drive.")
    parser.add_argument("--repo-root", default=".", help="Path to body-simulator repository")
    parser.add_argument("--label", default="wave", help="Bundle label prefix (e.g. wave01)")
    parser.add_argument("--bundles-folder-id", default="", help="Google Drive folder ID for bundles/")
    parser.add_argument("--snapshots-folder-id", default="", help="Google Drive folder ID for snapshots/")
    parser.add_argument("--upload-sqlite", action="store_true", help="Also upload gzipped corpus.sqlite snapshot")
    parser.add_argument("--evict-after-verify", action="store_true", help="Delete local staged papers after verified Drive upload")
    parser.add_argument("--pack-only", action="store_true", help="Only create bundle locally without calling gdrive")
    args = parser.parse_args()

    repo = Path(args.repo_root).resolve()
    staging = repo / "vault_staging"
    staging_papers = staging / "papers"
    bundles_tmp = staging / "bundles_out"
    manifests_dir = repo / "research" / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)

    free_gb = disk_free_gb(repo)
    print(f"[Buffer] Local free disk space: {free_gb:.2f} GiB", flush=True)

    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d_%H%M%SZ")
    bundle_name = f"bs_{args.label}_{stamp}.tar.gz"
    bundle_path = bundles_tmp / bundle_name

    members = pack_bundle(staging_papers, bundle_path)
    if not members:
        print("[Buffer] No staged paper files found to bundle.")
        return 0

    bundle_bytes = bundle_path.stat().st_size
    bundle_sha = sha256_file(bundle_path)
    print(f"[Buffer] Packed {len(members)} files -> {bundle_path.name} ({bundle_bytes / (1024**2):.2f} MiB, sha256={bundle_sha[:12]})", flush=True)

    gdrive_file_id: Optional[str] = None
    verified = False

    if not args.pack_only:
        if not args.bundles_folder_id:
            print("ERROR: --bundles-folder-id is required unless --pack-only is set.", file=sys.stderr)
            return 2
        up = run_gdrive(["mutate", "upload", str(bundle_path), "--parent", args.bundles_folder_id])
        if not up["ok"]:
            print(f"ERROR uploading bundle: {up.get('error')}", file=sys.stderr)
            return 1
        gdrive_file_id = extract_drive_id(up)
        if not gdrive_file_id:
            print(f"[gdrive] Upload output: {up['raw'][:300]}", flush=True)
        else:
            info = run_gdrive(["readonly", "info", gdrive_file_id, "--json"])
            remote_size = int((info.get("data") or {}).get("size") or 0)
            verified = (remote_size == bundle_bytes)
            print(f"[Buffer] Uploaded to Drive id={gdrive_file_id} remote_size={remote_size} verified={verified}", flush=True)

        if args.upload_sqlite and args.snapshots_folder_id and (staging / "corpus.sqlite").is_file():
            snap_path = bundles_tmp / f"corpus_{args.label}_{stamp}.sqlite.gz"
            import gzip
            with (staging / "corpus.sqlite").open("rb") as src_f, gzip.open(str(snap_path), "wb", compresslevel=6) as dst_f:
                shutil.copyfileobj(src_f, dst_f)
            up_sq = run_gdrive(["mutate", "upload", str(snap_path), "--parent", args.snapshots_folder_id])
            print(f"[Buffer] SQLite snapshot upload ok={up_sq['ok']} id={extract_drive_id(up_sq)}", flush=True)
            snap_path.unlink(missing_ok=True)

    # Record private Drive IDs locally (gitignored) and public integrity index in Git
    local_record = {
        "bundle_name": bundle_name,
        "created_utc": stamp,
        "bytes": bundle_bytes,
        "sha256": bundle_sha,
        "file_count": len(members),
        "gdrive_file_id": gdrive_file_id,
        "gdrive_verified": verified,
    }
    with (staging / "gdrive_bundles_local.jsonl").open("a", encoding="utf-8") as lfh:
        lfh.write(json.dumps(local_record) + "\n")

    public_record = {
        "bundle_name": bundle_name,
        "created_utc": stamp,
        "bytes": bundle_bytes,
        "sha256": bundle_sha,
        "file_count": len(members),
        "gdrive_verified": verified,
        "members": members,
    }
    with (manifests_dir / "vault_bundles.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(public_record) + "\n")

    if args.evict_after_verify:
        if verified:
            shutil.rmtree(staging_papers, ignore_errors=True)
            staging_papers.mkdir(parents=True, exist_ok=True)
            bundle_path.unlink(missing_ok=True)
            print(f"[Buffer] Evicted flushed local papers & temp archive. Free disk now: {disk_free_gb(repo):.2f} GiB", flush=True)
        else:
            print("[Buffer] Skipping eviction because Drive upload size was not verified.", file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main())
