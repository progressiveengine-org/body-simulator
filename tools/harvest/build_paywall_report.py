#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Build a clean, prioritized Markdown & JSONL paywall acquisition report
combining harvested closed-access articles with canonical reference textbooks/datasets,
while automatically excluding pediatric or off-topic noise."""

from __future__ import annotations

import json
import sys
from pathlib import Path

EXCLUDE_KEYWORDS = (
    "kawasaki", "pediatric", "paediatric", "neonat", "infant", "childhood",
    "newborn", "policy work", "street-level", "managerialism", "schistosomiasis",
)

CANONICAL_PAYWALL_BOOKS = [
    {
        "priority": "P0",
        "domain_ids": ["D01", "D04"],
        "kind": "textbook",
        "year": 2020,
        "title": "Gray's Anatomy: The Anatomical Basis of Clinical Practice (42nd Edition)",
        "authors": ["Susan Standring (Ed.)"],
        "publisher": "Elsevier",
        "isbn": "978-0-7020-7705-0",
        "why_needed": "Canonical reference for all 206 adult bones, cranial/pelvic foramina, ligaments, viscera, vasculature, and anatomical variants.",
        "status": "open_wishlist",
    },
    {
        "priority": "P0",
        "domain_ids": ["D01"],
        "kind": "textbook",
        "year": 2012,
        "title": "Human Osteology (3rd Edition)",
        "authors": ["Tim D. White", "Michael T. Black", "Pieter A. Folkens"],
        "publisher": "Academic Press",
        "isbn": "978-0-12-374134-9",
        "why_needed": "High-precision adult bone landmarks, osteometrics, sexual dimorphism, dentition, and age-related skeletal remodeling for Phase 2 procedural skeleton.",
        "status": "open_wishlist",
    },
    {
        "priority": "P0",
        "domain_ids": ["D03", "D07"],
        "kind": "textbook",
        "year": 2017,
        "title": "Biomechanics of Living Organs: Hyperelastic Constitutive Laws for Finite Element Modeling",
        "authors": ["Yohan Payan", "Jacques Ohayon (Eds.)"],
        "publisher": "Academic Press",
        "isbn": "978-0-12-804009-6",
        "why_needed": "Comprehensive constitutive parameter tables (Ogden, Mooney-Rivlin, HGO) for human skin, adipose, muscle, pelvic floor, liver, kidney, uterus, and brain.",
        "status": "open_wishlist",
    },
    {
        "priority": "P0",
        "domain_ids": ["D03", "D07", "D12"],
        "kind": "textbook",
        "year": 2000,
        "title": "Nonlinear Solid Mechanics: A Continuum Approach for Engineering",
        "authors": ["Gerhard A. Holzapfel"],
        "publisher": "Wiley",
        "isbn": "978-0-471-82319-3",
        "why_needed": "Canonical mathematical formulation of anisotropic HGO soft-tissue elasticity, continuum damage, and large-strain hyperelasticity.",
        "status": "open_wishlist",
    },
    {
        "priority": "P0",
        "domain_ids": ["D03", "D12", "D13"],
        "kind": "textbook",
        "year": 1993,
        "title": "Biomechanics: Mechanical Properties of Living Tissues (2nd Edition)",
        "authors": ["Yuan-Cheng Fung"],
        "publisher": "Springer",
        "isbn": "978-0-387-97947-2",
        "why_needed": "Foundational quasi-linear viscoelasticity (QLV), soft-tissue preconditioning, residual stress, and hemorheology constants.",
        "status": "open_wishlist",
    },
    {
        "priority": "P0",
        "domain_ids": ["D04"],
        "kind": "textbook",
        "year": 2016,
        "title": "Bergman's Comprehensive Encyclopedia of Human Anatomic Variation",
        "authors": ["R. Shane Tubbs", "Mohammadali M. Shoja", "Marios Loukas (Eds.)"],
        "publisher": "Wiley-Blackwell",
        "isbn": "978-1-118-43035-4",
        "why_needed": "Encyclopedic prevalence and morphology of vascular, skeletal, muscular, neural, and visceral adult anatomical variations.",
        "status": "open_wishlist",
    },
    {
        "priority": "P1",
        "domain_ids": ["D08"],
        "kind": "textbook",
        "year": 2015,
        "title": "Tissue Optics: Light Scattering Methods and Instruments for Medical Diagnosis (3rd Edition)",
        "authors": ["Valery V. Tuchin"],
        "publisher": "SPIE Press",
        "isbn": "978-1-62841-516-2",
        "why_needed": "Spectral absorption, scattering, anisotropy, and refractive indices for adult epidermis, dermis, subcutis, mucosa, and blood.",
        "status": "open_wishlist",
    },
    {
        "priority": "P1",
        "domain_ids": ["D09"],
        "kind": "textbook",
        "year": 2012,
        "title": "Chemical and Physical Behavior of Human Hair (5th Edition)",
        "authors": ["Clarence R. Robbins"],
        "publisher": "Springer",
        "isbn": "978-3-642-25610-3",
        "why_needed": "Empirical fiber diameter, ellipticity across curl types 1A-4C, cuticle tilt, humidity-dependent Young's modulus, and melanin composition for FOSS hair.",
        "status": "open_wishlist",
    },
    {
        "priority": "P1",
        "domain_ids": ["D02"],
        "kind": "dataset",
        "year": 2002,
        "title": "CAESAR (Civilian American and European Surface Anthropometry Resource) 3D Scan Dataset",
        "authors": ["Kathleen M. Robinette et al."],
        "publisher": "SAE International",
        "isbn": "",
        "why_needed": "Licensed 3D adult surface scan & landmark benchmark complementing open ANSUR II and NHANES datasets.",
        "status": "open_wishlist",
    },
    {
        "priority": "P1",
        "domain_ids": ["D02"],
        "kind": "textbook",
        "year": 2005,
        "title": "Human Body Composition (2nd Edition)",
        "authors": ["Steven B. Heymsfield", "Timothy G. Lohman", "Zimian Wang", "Scott B. Going"],
        "publisher": "Human Kinetics",
        "isbn": "978-0-7360-4655-8",
        "why_needed": "Multi-compartment adult adipose, skeletal muscle, organ mass, and bone density relationships across ages 18-95.",
        "status": "open_wishlist",
    },
]


def is_noise(item: dict) -> bool:
    blob = f"{item.get('title', '')} {item.get('abstract', '')}".lower()
    return any(k in blob for k in EXCLUDE_KEYWORDS)


def main() -> int:
    repo = Path("/home/user/.gemini/antigravity/scratch/body-simulator")
    manifests = repo / "research" / "manifests"
    raw_pw = [
        json.loads(ln)
        for ln in (manifests / "paywall_wishlist.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]

    kept_papers = [p for p in raw_pw if not is_noise(p)]
    filtered_out = len(raw_pw) - len(kept_papers)

    # Save canonical paywalled books catalog
    books_path = manifests / "paywall_textbooks_catalog.jsonl"
    with books_path.open("w", encoding="utf-8") as fh:
        for b in CANONICAL_PAYWALL_BOOKS:
            fh.write(json.dumps(b, ensure_ascii=False) + "\n")

    # Render clean Markdown report
    lines = [
        "# Paywall Acquisition Wishlist (Wave 1)",
        "",
        "Items listed here were not found in open-access repositories during Wave 1 harvesting.",
        "Check whether authorized preprints/institutional copies exist before considering individual purchase.",
        f"Filtered out {filtered_out} pediatric/off-topic closed-access search hits automatically.",
        "",
        "## 1. Canonical Reference Textbooks & Licensed Datasets",
        "",
        "| Priority | Domains | Year | Title | Authors | Publisher / ISBN | Why Needed |",
        "|---|---|---|---|---|---|---|",
    ]
    for b in CANONICAL_PAYWALL_BOOKS:
        doms = ", ".join(b["domain_ids"])
        auth = "; ".join(b["authors"])
        pub = f"{b['publisher']} ({b['isbn']})" if b["isbn"] else b["publisher"]
        lines.append(f"| `{b['priority']}` | {doms} | {b['year']} | {b['title']} | {auth} | {pub} | {b['why_needed']} |")

    lines.extend([
        "",
        "## 2. Harvested Closed-Access Journal Articles (Adult-Relevant, Sorted by Citations)",
        "",
        "| Priority | Domains | Year | Citations | Title | Authors | Venue | DOI / Link |",
        "|---|---|---:|---:|---|---|---|---|",
    ])
    for p in sorted(kept_papers, key=lambda x: x.get("cited_by_count", 0), reverse=True):
        doms = ", ".join(p.get("domain_ids") or [])
        auth = "; ".join((p.get("authors") or [])[:4])
        if len(p.get("authors") or []) > 4:
            auth += " et al."
        doi = p.get("doi") or ""
        link = f"https://doi.org/{doi}" if doi else (p.get("source_url") or "")
        title = (p.get("title") or "").replace("|", "/")
        venue = (p.get("venue") or "").replace("|", "/")
        lines.append(
            f"| `{p.get('priority', 'P2')}` | {doms} | {p.get('year') or ''} | {p.get('cited_by_count', 0)} | "
            f"{title} | {auth} | {venue} | {link} |"
        )
        abs_txt = (p.get("abstract") or "").strip()
        if abs_txt:
            lines.append(f"> **Abstract ({doi or p.get('paper_key')})**: {abs_txt[:500]}")
            lines.append("")

    report_path = manifests / "paywall_wishlist_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {report_path} ({len(CANONICAL_PAYWALL_BOOKS)} canonical books/datasets + {len(kept_papers)} relevant closed-access papers; {filtered_out} noise filtered)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
