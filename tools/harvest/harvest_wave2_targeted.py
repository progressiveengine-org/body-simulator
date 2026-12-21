#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Wave 2 high-precision relevance-ranked harvester for Body Simulator.

Uses the expanded adult-only queries generated in `research/tier1_strategy_expansion.json`
(with explicit pediatric/animal exclusions) and ranks by RELEVANCE rather than
raw citation count so specialized osteology, pelvic/cranial/vertebral morphometry,
hyperelastic tissue constitutive tables, and FOSS hair/SSS papers rise to the top.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

from vault_db import VaultDB
from harvest_tier1 import (
    EUROPEPMC_CLI,
    PUBMED_CLI,
    ARXIV_SEARCH_CLI,
    ARXIV_DL_CLI,
    sanitize_english_only_text,
    run_uv,
)


def clean_europepmc_query(raw_q: str) -> str:
    """Strip LLM source prefixes and PubMed-specific field brackets for clean Europe PMC syntax."""
    q = re.sub(r"^\s*\[[^\]]+\]\s*", "", raw_q)
    q = re.sub(r"\[(Title/Abstract|MeSH Terms|Mesh|tiab|tw|pt|mh)\]", "", q, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", q).strip()


def harvest_targeted_europepmc(db: VaultDB, domain_id: str, queries: List[str], max_results: int, tmpdir: Path) -> int:
    total = 0
    for idx, raw_q in enumerate(queries):
        cleaned = clean_europepmc_query(raw_q)
        if not cleaned:
            continue
        # Ensure full-text OA availability and strictly exclude pediatric/animal/fossil/COVID noise
        q = (
            f"({cleaned}) AND HAS_FT:y "
            "NOT (COVID-19 OR SARS-CoV-2 OR pediatric OR paediatric OR infant OR neonate OR fetus "
            "OR rat OR rats OR mouse OR mice OR murine OR porcine OR pig OR bovine OR ovine OR canine "
            "OR rabbit OR elephant OR dinosaur OR sauropod OR fossil OR zebrafish OR macaque)"
        )
        out_file = tmpdir / f"w2_epmc_{domain_id}_{idx}.json"
        # Relevance ranking (omit --sort CITED desc so specialized morphometry papers rank #1!)
        res = run_uv(
            EUROPEPMC_CLI,
            ["search", q, "--max_results", str(max_results), "--output", str(out_file)],
            timeout=45,
        )
        if res.returncode != 0 or not out_file.exists():
            db.log_run("europepmc_w2", domain_id, q[:300], 0, 0, "error", (res.stderr or res.stdout)[:300])
            continue
        data = json.loads(out_file.read_text(encoding="utf-8"))
        results = data.get("results") or []
        upserted = 0
        for item in results:
            authors = []
            for a in (item.get("authorList", {}).get("author") or []):
                name = a.get("fullName") or a.get("lastName") or ""
                if name:
                    authors.append(sanitize_english_only_text(name))
            pmcid = item.get("pmcid")
            pmid = item.get("pmid")
            doi = item.get("doi")
            is_oa = str(item.get("isOpenAccess", "")).upper() == "Y" or bool(pmcid)
            url = (
                f"https://europepmc.org/article/PMC/{pmcid}" if pmcid else
                (f"https://doi.org/{doi}" if doi else (f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else ""))
            )
            db.upsert_paper({
                "doi": doi,
                "pmid": pmid,
                "pmcid": pmcid,
                "title": sanitize_english_only_text(item.get("title") or ""),
                "authors": authors,
                "year": int(item["pubYear"]) if str(item.get("pubYear", "")).isdigit() else None,
                "venue": sanitize_english_only_text(item.get("journalTitle") or ""),
                "cited_by_count": int(item.get("citedByCount") or 0),
                "abstract": sanitize_english_only_text(item.get("abstractText") or ""),
                "is_oa": is_oa,
                "oa_status": "europepmc_oa" if is_oa else "closed",
                "source_api": "europepmc_w2",
                "source_url": url,
                "xml_available": bool(pmcid and is_oa),
                "domain_ids": [domain_id],
                "tier": 1,
            })
            upserted += 1
        db.log_run("europepmc_w2", domain_id, q[:300], int(data.get("hitCount") or len(results)), upserted, "done")
        total += upserted
    db.conn.commit()
    return total


def download_targeted_fulltexts(db: VaultDB, vault_dir: Path, domains: List[str], per_domain: int) -> int:
    """Download open-access full texts rapidly via NCBI PMC BioC JSON (1-3s/paper)."""
    ok_count = 0
    for dom in domains:
        rows = db.conn.execute(
            """
            SELECT paper_key, pmid, pmcid, doi, year, title
            FROM papers
            WHERE source_api = 'europepmc_w2' AND is_oa = 1
              AND pmid IS NOT NULL AND pmid != '' AND download_status != 'downloaded'
              AND domain_ids_json LIKE ?
            ORDER BY year DESC, cited_by_count DESC
            LIMIT ?
            """,
            (f'%"{dom}"%', per_domain * 4),
        ).fetchall()
        dom_ok = 0
        for r in rows:
            if dom_ok >= per_domain:
                break
            pmid = str(r["pmid"]).strip()
            pmcid = str(r["pmcid"] or f"PMID{pmid}").strip().upper()
            if pmcid.isdigit():
                pmcid = f"PMC{pmcid}"
            year = str(r["year"] or "unknown")
            rel = Path("papers") / dom / year / f"pmc_{pmcid}" / "main.bioc.json"
            out_path = vault_dir / rel
            out_path.parent.mkdir(parents=True, exist_ok=True)
            if out_path.exists():
                out_path.unlink()
            res = run_uv(PUBMED_CLI, [str(out_path), "get_full_text_pmc", pmid], timeout=20)
            if res.returncode == 0 and out_path.exists() and out_path.stat().st_size > 2000:
                # Attach canonical metadata envelope if needed
                try:
                    payload = json.loads(out_path.read_text(encoding="utf-8"))
                    ft = payload.get("full_text") or ""
                    if len(ft) > 1500:
                        payload.setdefault("title", r["title"])
                        payload.setdefault("pmcid", pmcid)
                        payload.setdefault("doi", r["doi"] or "")
                        out_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
                        sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
                        db.mark_downloaded(r["paper_key"], str(rel), sha)
                        dom_ok += 1
                        ok_count += 1
                        print(f"  [BioC OK] {dom} {pmcid} pmid={pmid} ({len(ft)} chars) | {r['title'][:72]}", flush=True)
                        continue
                except Exception:
                    pass
            out_path.unlink(missing_ok=True)
            print(f"  [BioC SKIP] {dom} {pmcid} pmid={pmid} rc={res.returncode}", flush=True)
    db.conn.commit()
    return ok_count


def main() -> int:
    parser = argparse.ArgumentParser(description="Wave 2 relevance-ranked targeted osteology & biomechanics harvest.")
    parser.add_argument("--repo-root", default=".", help="Path to body-simulator repository")
    parser.add_argument("--domains", nargs="*", default=["D01", "D03"], help="Domain IDs to harvest")
    parser.add_argument("--per-query", type=int, default=12, help="Max Europe PMC results per query")
    parser.add_argument("--download-per-domain", type=int, default=8, help="Target fulltexts per domain")
    parser.add_argument("--download-only", action="store_true", help="Skip search queries; download from existing DB")
    args = parser.parse_args()

    repo = Path(args.repo_root).resolve()
    exp_path = repo / "research/all_domains_strategy_expansion.json"
    if not exp_path.exists():
        exp_path = repo / "research/tier1_strategy_expansion.json"
    expansions = json.loads(exp_path.read_text(encoding="utf-8"))
    by_id = {e["domain_id"].split(":")[0].strip(): e for e in expansions}
    vault_dir = repo / "vault_staging"
    db = VaultDB(vault_dir / "corpus.sqlite")

    if not args.download_only:
        with tempfile.TemporaryDirectory(prefix="bs_w2_") as td:
            tmpdir = Path(td)
            for dom in args.domains:
                entry = by_id.get(dom)
                if not entry:
                    continue
                queries = entry.get("high_yield_queries") or []
                print(f"[Wave 2] {dom}: {len(queries)} precision queries (relevance-ranked)...", flush=True)
                n = harvest_targeted_europepmc(db, dom, queries, args.per_query, tmpdir)
                print(f"  -> upserted {n} precision records for {dom}", flush=True)

    ft_ok = download_targeted_fulltexts(db, vault_dir, args.domains, args.download_per_domain)
    stats = db.export_manifests(repo / "research/manifests")
    db.close()
    print("WAVE 2 SUMMARY:", json.dumps({**stats, "w2_fulltext_downloaded": ft_ok}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
