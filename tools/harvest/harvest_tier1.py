#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Tier-based multi-source scientific literature harvester for Body Simulator.

Wraps the official Scientific Literature plugin CLI scripts (`europepmc_api.py`,
`openalex_cli.py`, `pubmed_api.py`, `search_arxiv.py`, `download_paper.py`) so
all external requests strictly obey built-in rate limits and Terms of Use.

Outputs:
  - Resumable SQLite catalog in `vault_staging/corpus.sqlite` (outside Git)
  - Downloaded open-access JATS XML / PDFs in `vault_staging/papers/<domain>/`
  - Lightweight Git-tracked catalogs in `research/manifests/`:
      * corpus_index.jsonl
      * paywall_wishlist.jsonl
      * paywall_wishlist.csv
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional

from vault_db import VaultDB

SKILLS_ROOT = Path("/home/user/.gemini/config/plugins/scientific-literature/skills")
EUROPEPMC_CLI = SKILLS_ROOT / "literature_search_europepmc/scripts/europepmc_api.py"
OPENALEX_CLI = SKILLS_ROOT / "literature_search_openalex/scripts/openalex_cli.py"
PUBMED_CLI = SKILLS_ROOT / "pubmed_database/scripts/pubmed_api.py"
ARXIV_SEARCH_CLI = SKILLS_ROOT / "literature_search_arxiv/scripts/search_arxiv.py"
ARXIV_DL_CLI = SKILLS_ROOT / "literature_search_arxiv/scripts/download_paper.py"


def sanitize_english_only_text(text: str) -> str:
    """Preserve English/Latin letters (including proper-name diacritics) and strip non-Latin scripts
    from noisy external metadata fields so Git-tracked catalogs stay strictly English-only."""
    if not text:
        return ""
    extra_latin = frozenset("ÆæŒœØøŁłĐđÞþÐðßẞ")
    greek_map = {
        "\u03b1": "alpha", "\u03b2": "beta", "\u03b3": "gamma", "\u03b4": "delta", "\u03b5": "epsilon",
        "\u03b6": "zeta", "\u03b7": "eta", "\u03b8": "theta", "\u03b9": "iota", "\u03ba": "kappa",
        "\u03bb": "lambda", "\u03bc": "mu", "\u03bd": "nu", "\u03be": "xi", "\u03bf": "omicron",
        "\u03c0": "pi", "\u03c1": "rho", "\u03c3": "sigma", "\u03c2": "sigma", "\u03c4": "tau",
        "\u03c5": "upsilon", "\u03c6": "phi", "\u03c7": "chi", "\u03c8": "psi", "\u03c9": "omega",
        "\u0391": "Alpha", "\u0392": "Beta", "\u0393": "Gamma", "\u0394": "Delta", "\u0398": "Theta",
        "\u039b": "Lambda", "\u039c": "Mu", "\u03a0": "Pi", "\u03a3": "Sigma", "\u03a6": "Phi",
        "\u03a8": "Psi", "\u03a9": "Omega", "\u00b5": "mu",
    }
    out: List[str] = []
    for ch in text:
        if ch in greek_map:
            out.append(greek_map[ch])
            continue
        cat = unicodedata.category(ch)
        if not cat.startswith("L"):
            out.append(ch)
            continue
        code = ord(ch)
        if (65 <= code <= 90) or (97 <= code <= 122) or ch in extra_latin:
            out.append(ch)
            continue
        decomp = unicodedata.normalize("NFKD", ch)
        if len(decomp) >= 2 and ((65 <= ord(decomp[0]) <= 90) or (97 <= ord(decomp[0]) <= 122)):
            if all(unicodedata.category(c) == "Mn" for c in decomp[1:]) and unicodedata.name(ch, "").startswith("LATIN "):
                out.append(ch)
                continue
        # Replace disallowed non-Latin letter with space (metadata cleanup)
        out.append(" ")
    return " ".join("".join(out).split())


def reconstruct_openalex_abstract(inv_index: Optional[Dict[str, List[int]]]) -> str:
    if not inv_index or not isinstance(inv_index, dict):
        return ""
    pos_map: Dict[int, str] = {}
    for word, positions in inv_index.items():
        for pos in positions:
            pos_map[pos] = word
    if not pos_map:
        return ""
    return " ".join(pos_map[i] for i in sorted(pos_map.keys()))


def run_uv(script: Path, args: List[str], timeout: int = 60) -> subprocess.CompletedProcess:
    cmd = ["uv", "run", str(script), *args]
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired as exc:
        return subprocess.CompletedProcess(cmd, returncode=124, stdout="", stderr=f"Timeout after {timeout}s: {exc}")


def harvest_europepmc(db: VaultDB, domain: Dict[str, Any], max_results: int, tmpdir: Path) -> int:
    total = 0
    for idx, q in enumerate(domain["queries"].get("europepmc") or []):
        out_file = tmpdir / f"epmc_{domain['id']}_{idx}.json"
        res = run_uv(
            EUROPEPMC_CLI,
            ["search", q, "--max_results", str(max_results), "--sort", "CITED desc", "--output", str(out_file)],
        )
        if res.returncode != 0 or not out_file.exists():
            db.log_run("europepmc", domain["id"], q, 0, 0, "error", (res.stderr or res.stdout)[:400])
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
                "source_api": "europepmc",
                "source_url": url,
                "xml_available": bool(pmcid and is_oa),
                "domain_ids": [domain["id"]],
                "tier": domain["tier"],
            })
            upserted += 1
        db.log_run("europepmc", domain["id"], q, int(data.get("hitCount") or len(results)), upserted, "done")
        total += upserted
    db.conn.commit()
    return total


def harvest_openalex(db: VaultDB, domain: Dict[str, Any], per_page: int, tmpdir: Path) -> int:
    total = 0
    select_fields = (
        "id,doi,display_name,publication_year,cited_by_count,open_access,"
        "primary_location,best_oa_location,authorships,abstract_inverted_index,ids"
    )
    for idx, q in enumerate(domain["queries"].get("openalex") or []):
        res = run_uv(
            OPENALEX_CLI,
            [
                "filter", "works",
                "--search", q,
                "--sort", "cited_by_count:desc",
                "--per-page", str(per_page),
                "--select", select_fields,
            ],
        )
        if res.returncode != 0 or not res.stdout.strip():
            db.log_run("openalex", domain["id"], q, 0, 0, "error", (res.stderr or res.stdout)[:400])
            continue
        try:
            data = json.loads(res.stdout)
        except json.JSONDecodeError as exc:
            db.log_run("openalex", domain["id"], q, 0, 0, "error", str(exc))
            continue
        results = data.get("results") or []
        upserted = 0
        for item in results:
            oa_info = item.get("open_access") or {}
            best_oa = item.get("best_oa_location") or {}
            prim_loc = item.get("primary_location") or {}
            src_info = (prim_loc.get("source") or {})
            ids_info = item.get("ids") or {}
            authors = []
            for au in (item.get("authorships") or []):
                nm = (au.get("author") or {}).get("display_name") or ""
                if nm:
                    authors.append(sanitize_english_only_text(nm))
            is_oa = bool(oa_info.get("is_oa"))
            pmid_raw = ids_info.get("pmid") or ""
            pmid = pmid_raw.rstrip("/").split("/")[-1] if pmid_raw else None
            pmcid_raw = ids_info.get("pmcid") or ""
            pmcid = pmcid_raw.rstrip("/").split("/")[-1].upper() if pmcid_raw else None
            doi = item.get("doi")
            pdf_url = best_oa.get("pdf_url") or oa_info.get("oa_url") or ""
            src_url = doi or item.get("id") or ""
            abstract_txt = reconstruct_openalex_abstract(item.get("abstract_inverted_index"))
            db.upsert_paper({
                "doi": doi,
                "pmid": pmid,
                "pmcid": pmcid,
                "openalex_id": item.get("id"),
                "title": sanitize_english_only_text(item.get("display_name") or ""),
                "authors": authors,
                "year": item.get("publication_year"),
                "venue": sanitize_english_only_text(src_info.get("display_name") or ""),
                "publisher": sanitize_english_only_text(src_info.get("host_organization_name") or ""),
                "cited_by_count": int(item.get("cited_by_count") or 0),
                "abstract": sanitize_english_only_text(abstract_txt),
                "is_oa": is_oa,
                "oa_status": oa_info.get("oa_status") or ("oa" if is_oa else "closed"),
                "license": best_oa.get("license") or "",
                "source_api": "openalex",
                "source_url": src_url,
                "pdf_url": pdf_url,
                "xml_available": bool(pmcid and is_oa),
                "domain_ids": [domain["id"]],
                "tier": domain["tier"],
            })
            upserted += 1
        meta_count = int((data.get("meta") or {}).get("count") or len(results))
        db.log_run("openalex", domain["id"], q, meta_count, upserted, "done")
        total += upserted
    db.conn.commit()
    return total


def harvest_arxiv(db: VaultDB, domain: Dict[str, Any], max_results: int) -> int:
    total = 0
    for q in (domain["queries"].get("arxiv") or []):
        res = run_uv(
            ARXIV_SEARCH_CLI,
            ["--query", q, "--max_results", str(max_results), "--sort_by", "relevance"],
        )
        if res.returncode != 0 or not res.stdout.strip():
            db.log_run("arxiv", domain["id"], q, 0, 0, "error", (res.stderr or res.stdout)[:400])
            continue
        try:
            data = json.loads(res.stdout)
        except json.JSONDecodeError as exc:
            db.log_run("arxiv", domain["id"], q, 0, 0, "error", str(exc))
            continue
        papers = data.get("papers") or []
        upserted = 0
        for p in papers:
            aid = str(p.get("id") or "").strip()
            pub = str(p.get("published") or "")
            year = int(pub[:4]) if len(pub) >= 4 and pub[:4].isdigit() else None
            authors = [sanitize_english_only_text(a) for a in (p.get("authors") or [])]
            db.upsert_paper({
                "doi": p.get("doi"),
                "arxiv_id": aid,
                "title": sanitize_english_only_text(p.get("title") or ""),
                "authors": authors,
                "year": year,
                "venue": sanitize_english_only_text(p.get("journal_ref") or f"arXiv:{p.get('primary_category', '')}"),
                "cited_by_count": 0,
                "abstract": sanitize_english_only_text(p.get("summary") or ""),
                "is_oa": True,
                "oa_status": "arxiv_preprint",
                "license": "arXiv",
                "source_api": "arxiv",
                "source_url": f"https://arxiv.org/abs/{aid}" if aid else "",
                "pdf_url": p.get("pdf_url") or (f"https://arxiv.org/pdf/{aid}.pdf" if aid else ""),
                "xml_available": False,
                "domain_ids": [domain["id"]],
                "tier": domain["tier"],
            })
            upserted += 1
        db.log_run("arxiv", domain["id"], q, int(data.get("results_count") or len(papers)), upserted, "done")
        total += upserted
    db.conn.commit()
    return total


def download_top_oa_fulltexts(
    db: VaultDB,
    vault_dir: Path,
    max_xml: int,
    max_arxiv_pdf: int,
) -> Dict[str, int]:
    """Download open-access JATS XML (Europe PMC) and arXiv PDFs into local vault staging."""
    xml_ok = 0
    pdf_ok = 0

    # Select balanced per-domain guaranteed Europe PMC OA full-text JATS XMLs
    all_xml_candidates = db.conn.execute(
        """
        SELECT paper_key, pmcid, domain_ids_json, year, cited_by_count
        FROM papers
        WHERE source_api = 'europepmc' AND is_oa = 1 AND xml_available = 1
          AND pmcid IS NOT NULL AND download_status != 'downloaded'
        ORDER BY tier ASC, cited_by_count DESC
        LIMIT 200
        """
    ).fetchall()

    # Round-robin across domains so D01 (skeleton), D03 (biomechanics), D11, D12, D13 all get coverage
    by_dom: Dict[str, List[Any]] = {}
    for r in all_xml_candidates:
        doms = json.loads(r["domain_ids_json"] or '["D01"]')
        d = doms[0] if doms else "D01"
        by_dom.setdefault(d, []).append(r)

    xml_rows: List[Any] = []
    seen_keys = set()
    round_idx = 0
    while len(xml_rows) < max_xml and by_dom:
        progressed = False
        for d in sorted(by_dom.keys()):
            if round_idx < len(by_dom[d]):
                cand = by_dom[d][round_idx]
                if cand["paper_key"] not in seen_keys:
                    seen_keys.add(cand["paper_key"])
                    xml_rows.append(cand)
                    progressed = True
                    if len(xml_rows) >= max_xml:
                        break
        if not progressed:
            break
        round_idx += 1

    for r in xml_rows:
        domains = json.loads(r["domain_ids_json"] or '["D01"]')
        dom = domains[0] if domains else "D01"
        year = str(r["year"] or "unknown")
        pmcid = str(r["pmcid"]).strip().upper()
        if pmcid.isdigit():
            pmcid = f"PMC{pmcid}"
        rel = Path("papers") / dom / year / f"pmc_{pmcid}" / "main.xml"
        out_path = vault_dir / rel
        out_path.parent.mkdir(parents=True, exist_ok=True)
        res = run_uv(EUROPEPMC_CLI, ["get_fulltext", pmcid, "--format", "xml", "--output", str(out_path)], timeout=20)
        if res.returncode == 0 and out_path.exists() and out_path.stat().st_size > 500:
            sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
            db.mark_downloaded(r["paper_key"], str(rel), sha)
            xml_ok += 1
            print(f"  [XML OK] {dom} {pmcid} ({out_path.stat().st_size} B)", flush=True)
        else:
            if out_path.exists() and out_path.stat().st_size <= 500:
                out_path.unlink(missing_ok=True)
            print(f"  [XML SKIP] {dom} {pmcid} rc={res.returncode}", flush=True)

    arxiv_rows = db.conn.execute(
        """
        SELECT paper_key, arxiv_id, domain_ids_json, year
        FROM papers
        WHERE is_oa = 1 AND arxiv_id IS NOT NULL AND arxiv_id != ''
          AND download_status != 'downloaded'
        ORDER BY tier ASC, year DESC
        LIMIT ?
        """,
        (max_arxiv_pdf,),
    ).fetchall()

    for r in arxiv_rows:
        domains = json.loads(r["domain_ids_json"] or '["D07"]')
        dom = domains[0] if domains else "D07"
        year = str(r["year"] or "unknown")
        aid = r["arxiv_id"]
        safe_aid = aid.replace("/", "_")
        rel = Path("papers") / dom / year / f"arxiv_{safe_aid}" / "main.pdf"
        out_path = vault_dir / rel
        out_path.parent.mkdir(parents=True, exist_ok=True)
        res = run_uv(ARXIV_DL_CLI, ["--id", aid, "--format", "pdf", "--output", str(out_path)], timeout=25)
        if res.returncode == 0 and out_path.exists() and out_path.stat().st_size > 1000:
            header = out_path.read_bytes()[:5]
            if header == b"%PDF-":
                sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
                db.mark_downloaded(r["paper_key"], str(rel), sha)
                pdf_ok += 1
                print(f"  [PDF OK] {dom} arxiv:{aid} ({out_path.stat().st_size} B)", flush=True)
            else:
                out_path.unlink(missing_ok=True)
        elif out_path.exists() and out_path.stat().st_size <= 1000:
            out_path.unlink(missing_ok=True)

    db.conn.commit()
    return {"xml_downloaded": xml_ok, "arxiv_pdf_downloaded": pdf_ok}


def main() -> int:
    parser = argparse.ArgumentParser(description="Harvest open-access literature and build paywall wishlist.")
    parser.add_argument("--repo-root", default=".", help="Path to body-simulator repository")
    parser.add_argument("--tier", type=int, default=1, help="Max tier to harvest (1 or 2)")
    parser.add_argument("--domains", nargs="*", help="Specific domain IDs (e.g. D01 D03)")
    parser.add_argument("--per-query", type=int, default=15, help="Max results per API query")
    parser.add_argument("--download-xml", type=int, default=10, help="Max Europe PMC JATS XML fulltexts to download")
    parser.add_argument("--download-arxiv", type=int, default=6, help="Max arXiv PDFs to download")
    parser.add_argument("--skip-openalex", action="store_true", help="Skip OpenAlex queries")
    parser.add_argument("--download-only", action="store_true", help="Skip search queries; only download & export")
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve()
    taxonomy = json.loads((repo_root / "research/taxonomy.json").read_text(encoding="utf-8"))
    vault_dir = repo_root / "vault_staging"
    db = VaultDB(vault_dir / "corpus.sqlite")

    if not args.download_only:
        selected_domains = [
            d for d in taxonomy["domains"]
            if d["tier"] <= args.tier and (not args.domains or d["id"] in args.domains)
        ]

        with tempfile.TemporaryDirectory(prefix="bs_harvest_") as td:
            tmpdir = Path(td)
            for dom in selected_domains:
                print(f"[Harvest] {dom['id']} ({dom['key']}) ...", flush=True)
                n_epmc = harvest_europepmc(db, dom, args.per_query, tmpdir)
                n_oa = 0 if args.skip_openalex else harvest_openalex(db, dom, min(args.per_query, 25), tmpdir)
                n_arx = harvest_arxiv(db, dom, min(args.per_query, 10))
                print(f"  -> europepmc={n_epmc}, openalex={n_oa}, arxiv={n_arx}", flush=True)

    dl_stats = download_top_oa_fulltexts(db, vault_dir, args.download_xml, args.download_arxiv)
    stats = db.export_manifests(repo_root / "research/manifests")
    db.close()

    print("HARVEST SUMMARY:", json.dumps({**stats, **dl_stats}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
