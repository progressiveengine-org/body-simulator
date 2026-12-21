#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""SQLite-backed literature corpus, paywall wishlist, and Google Drive vault index.

Raw PDFs, JATS XML files, and datasets are stored outside Git (in local staging
and synced to the 30 TB Google Drive vault). Only lightweight manifests
(`corpus_index.jsonl`, `paywall_wishlist.jsonl`, `paywall_wishlist.csv`,
`paywall_summary.md`) are exported into `research/manifests/` inside Git.
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS papers (
    paper_key TEXT PRIMARY KEY,
    doi TEXT,
    pmid TEXT,
    pmcid TEXT,
    arxiv_id TEXT,
    openalex_id TEXT,
    isbn TEXT,
    title TEXT NOT NULL,
    authors_json TEXT NOT NULL,
    year INTEGER,
    venue TEXT,
    publisher TEXT,
    cited_by_count INTEGER DEFAULT 0,
    abstract TEXT,
    is_oa INTEGER DEFAULT 0,
    oa_status TEXT,
    license TEXT,
    source_api TEXT NOT NULL,
    source_url TEXT,
    pdf_url TEXT,
    xml_available INTEGER DEFAULT 0,
    domain_ids_json TEXT NOT NULL,
    tier INTEGER DEFAULT 2,
    priority TEXT DEFAULT 'P2',
    vault_relpath TEXT,
    vault_sha256 TEXT,
    download_status TEXT DEFAULT 'pending',
    paywall_status TEXT DEFAULT 'not_applicable',
    notes TEXT DEFAULT '',
    first_seen_utc TEXT NOT NULL,
    updated_utc TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_papers_doi ON papers(doi);
CREATE INDEX IF NOT EXISTS idx_papers_pmid ON papers(pmid);
CREATE INDEX IF NOT EXISTS idx_papers_pmcid ON papers(pmcid);
CREATE INDEX IF NOT EXISTS idx_papers_arxiv ON papers(arxiv_id);
CREATE INDEX IF NOT EXISTS idx_papers_oa ON papers(is_oa, paywall_status);

CREATE TABLE IF NOT EXISTS harvest_runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_utc TEXT NOT NULL,
    finished_utc TEXT,
    source_api TEXT NOT NULL,
    domain_id TEXT NOT NULL,
    query TEXT NOT NULL,
    hits_found INTEGER DEFAULT 0,
    records_upserted INTEGER DEFAULT 0,
    status TEXT DEFAULT 'running',
    error_message TEXT DEFAULT ''
);
"""


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def normalize_doi(doi: Optional[str]) -> Optional[str]:
    if not doi:
        return None
    d = doi.strip()
    for prefix in ("https://doi.org/", "http://doi.org/", "https://dx.doi.org/", "doi:", "DOI:"):
        if d.lower().startswith(prefix.lower()):
            d = d[len(prefix):].strip()
    return d.lower() or None


def normalize_pmcid(pmcid: Optional[str]) -> Optional[str]:
    if not pmcid:
        return None
    p = str(pmcid).strip().rstrip("/").split("/")[-1].upper()
    if not p:
        return None
    if p.isdigit():
        return f"PMC{p}"
    if p.startswith("PMC") and p[3:].isdigit():
        return p
    return p


def make_paper_key(record: Dict[str, Any]) -> str:
    doi = normalize_doi(record.get("doi"))
    if doi:
        return f"doi:{doi}"
    pmcid = normalize_pmcid(record.get("pmcid"))
    if pmcid:
        return f"pmcid:{pmcid}"
    if record.get("pmid"):
        return f"pmid:{str(record['pmid']).strip()}"
    if record.get("arxiv_id"):
        aid = str(record["arxiv_id"]).strip().split("v")[0]
        return f"arxiv:{aid}"
    if record.get("openalex_id"):
        oid = str(record["openalex_id"]).strip().rstrip("/").split("/")[-1]
        return f"openalex:{oid}"
    title_norm = " ".join((record.get("title") or "").lower().split())
    h = hashlib.sha256(title_norm.encode("utf-8")).hexdigest()[:16]
    return f"title:{h}"


class VaultDB:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(db_path))
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA_SQL)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def upsert_paper(self, record: Dict[str, Any]) -> str:
        now = utc_now()
        doi = normalize_doi(record.get("doi"))
        pmcid = normalize_pmcid(record.get("pmcid"))
        record = {**record, "doi": doi, "pmcid": pmcid}
        key = make_paper_key(record)

        existing = self.conn.execute(
            "SELECT * FROM papers WHERE paper_key = ?", (key,)
        ).fetchone()

        new_domains = set(record.get("domain_ids") or [])
        if existing:
            old_domains = set(json.loads(existing["domain_ids_json"] or "[]"))
            merged_domains = sorted(old_domains | new_domains)
            is_oa = 1 if (existing["is_oa"] or record.get("is_oa")) else 0
            paywall_status = (
                "not_applicable"
                if is_oa
                else (existing["paywall_status"] if existing["paywall_status"] != "not_applicable" else "open_wishlist")
            )
            self.conn.execute(
                """
                UPDATE papers SET
                    doi = COALESCE(doi, ?),
                    pmid = COALESCE(pmid, ?),
                    pmcid = COALESCE(pmcid, ?),
                    arxiv_id = COALESCE(arxiv_id, ?),
                    openalex_id = COALESCE(openalex_id, ?),
                    isbn = COALESCE(isbn, ?),
                    venue = COALESCE(NULLIF(venue, ''), ?),
                    publisher = COALESCE(NULLIF(publisher, ''), ?),
                    cited_by_count = MAX(cited_by_count, ?),
                    abstract = CASE
                        WHEN LENGTH(COALESCE(?, '')) > LENGTH(COALESCE(abstract, ''))
                        THEN ? ELSE abstract END,
                    is_oa = ?,
                    oa_status = COALESCE(NULLIF(?, ''), oa_status),
                    license = COALESCE(NULLIF(?, ''), license),
                    source_url = COALESCE(NULLIF(source_url, ''), ?),
                    pdf_url = COALESCE(NULLIF(pdf_url, ''), ?),
                    xml_available = MAX(xml_available, ?),
                    domain_ids_json = ?,
                    tier = MIN(tier, ?),
                    paywall_status = ?,
                    updated_utc = ?
                WHERE paper_key = ?
                """,
                (
                    doi,
                    record.get("pmid"),
                    record.get("pmcid"),
                    record.get("arxiv_id"),
                    record.get("openalex_id"),
                    record.get("isbn"),
                    record.get("venue"),
                    record.get("publisher"),
                    int(record.get("cited_by_count") or 0),
                    record.get("abstract"),
                    record.get("abstract"),
                    is_oa,
                    record.get("oa_status"),
                    record.get("license"),
                    record.get("source_url"),
                    record.get("pdf_url"),
                    1 if record.get("xml_available") else 0,
                    json.dumps(merged_domains, ensure_ascii=False),
                    int(record.get("tier") or 2),
                    paywall_status,
                    now,
                    key,
                ),
            )
        else:
            is_oa = 1 if record.get("is_oa") else 0
            paywall_status = "not_applicable" if is_oa else "open_wishlist"
            cited = int(record.get("cited_by_count") or 0)
            tier = int(record.get("tier") or 2)
            priority = record.get("priority") or (
                "P0" if (tier == 1 and cited >= 100) else
                "P1" if (tier == 1 or cited >= 50) else
                "P2"
            )
            self.conn.execute(
                """
                INSERT INTO papers (
                    paper_key, doi, pmid, pmcid, arxiv_id, openalex_id, isbn,
                    title, authors_json, year, venue, publisher, cited_by_count,
                    abstract, is_oa, oa_status, license, source_api, source_url,
                    pdf_url, xml_available, domain_ids_json, tier, priority,
                    download_status, paywall_status, notes, first_seen_utc, updated_utc
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    key,
                    doi,
                    record.get("pmid"),
                    record.get("pmcid"),
                    record.get("arxiv_id"),
                    record.get("openalex_id"),
                    record.get("isbn"),
                    (record.get("title") or "Untitled").strip(),
                    json.dumps(record.get("authors") or [], ensure_ascii=False),
                    record.get("year"),
                    record.get("venue") or "",
                    record.get("publisher") or "",
                    cited,
                    (record.get("abstract") or "").strip(),
                    is_oa,
                    record.get("oa_status") or ("oa" if is_oa else "closed"),
                    record.get("license") or "",
                    record.get("source_api") or "unknown",
                    record.get("source_url") or "",
                    record.get("pdf_url") or "",
                    1 if record.get("xml_available") else 0,
                    json.dumps(sorted(new_domains), ensure_ascii=False),
                    tier,
                    priority,
                    "downloaded" if record.get("vault_relpath") else ("pending" if is_oa else "paywalled"),
                    paywall_status,
                    record.get("notes") or "",
                    now,
                    now,
                ),
            )
        return key

    def mark_downloaded(self, paper_key: str, vault_relpath: str, sha256_hex: str) -> None:
        self.conn.execute(
            """
            UPDATE papers
            SET vault_relpath = ?, vault_sha256 = ?, download_status = 'downloaded',
                is_oa = 1, paywall_status = 'not_applicable', updated_utc = ?
            WHERE paper_key = ?
            """,
            (vault_relpath, sha256_hex, utc_now(), paper_key),
        )

    def log_run(
        self,
        source_api: str,
        domain_id: str,
        query: str,
        hits_found: int,
        records_upserted: int,
        status: str = "done",
        error_message: str = "",
    ) -> None:
        now = utc_now()
        self.conn.execute(
            """
            INSERT INTO harvest_runs (
                started_utc, finished_utc, source_api, domain_id, query,
                hits_found, records_upserted, status, error_message
            ) VALUES (?,?,?,?,?,?,?,?,?)
            """,
            (now, now, source_api, domain_id, query, hits_found, records_upserted, status, error_message),
        )

    def export_manifests(self, manifests_dir: Path) -> Dict[str, int]:
        manifests_dir.mkdir(parents=True, exist_ok=True)
        rows = self.conn.execute(
            "SELECT * FROM papers ORDER BY tier ASC, cited_by_count DESC, year DESC, paper_key ASC"
        ).fetchall()

        corpus_path = manifests_dir / "corpus_index.jsonl"
        paywall_jsonl = manifests_dir / "paywall_wishlist.jsonl"
        paywall_csv = manifests_dir / "paywall_wishlist.csv"

        total = 0
        oa_count = 0
        paywall_rows: List[Dict[str, Any]] = []

        with corpus_path.open("w", encoding="utf-8") as cf, paywall_jsonl.open("w", encoding="utf-8") as pf:
            for r in rows:
                total += 1
                obj = dict(r)
                obj["authors"] = json.loads(obj.pop("authors_json") or "[]")
                obj["domain_ids"] = json.loads(obj.pop("domain_ids_json") or "[]")
                obj["is_oa"] = bool(obj["is_oa"])
                obj["xml_available"] = bool(obj["xml_available"])
                cf.write(json.dumps(obj, ensure_ascii=False) + "\n")
                if obj["is_oa"]:
                    oa_count += 1
                else:
                    paywall_rows.append(obj)
                    pf.write(json.dumps(obj, ensure_ascii=False) + "\n")

        fieldnames = [
            "priority", "tier", "domain_ids", "year", "cited_by_count",
            "title", "authors", "venue", "publisher", "doi", "pmid",
            "openalex_id", "source_url", "paywall_status", "abstract",
        ]
        with paywall_csv.open("w", encoding="utf-8", newline="") as fcsv:
            w = csv.DictWriter(fcsv, fieldnames=fieldnames)
            w.writeheader()
            for p in paywall_rows:
                w.writerow({
                    "priority": p["priority"],
                    "tier": p["tier"],
                    "domain_ids": ",".join(p["domain_ids"]),
                    "year": p["year"] or "",
                    "cited_by_count": p["cited_by_count"],
                    "title": p["title"],
                    "authors": "; ".join(p["authors"][:8]),
                    "venue": p["venue"],
                    "publisher": p["publisher"],
                    "doi": p["doi"] or "",
                    "pmid": p["pmid"] or "",
                    "openalex_id": p["openalex_id"] or "",
                    "source_url": p["source_url"],
                    "paywall_status": p["paywall_status"],
                    "abstract": (p["abstract"] or "").replace("\n", " "),
                })

        return {
            "total": total,
            "open_access": oa_count,
            "paywalled": len(paywall_rows),
        }
