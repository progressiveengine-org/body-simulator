#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Convert Europe PMC JATS XML full-text articles into clean Markdown chunks
with preserved tables and paragraph IDs for KoiCompute subagent curation.

Outputs per article under `<article_dir>/chunks/`:
  - `manifest.json`: title, DOI/PMCID, section list, chunk paths, byte sizes
  - `chunk_001.md`, `chunk_002.md`, ... (each <= 24 KB so `read_file` reads a
    full chunk in one call and subagents stay well inside KoiCompute limits)
"""

from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List, Tuple


def clean_ws(text: str) -> str:
    return " ".join((text or "").split())


def iter_text(elem: ET.Element) -> str:
    return clean_ws("".join(elem.itertext()))


def render_table_wrap(tw: ET.Element) -> str:
    label = iter_text(tw.find("label")) if tw.find("label") is not None else "Table"
    caption = iter_text(tw.find("caption")) if tw.find("caption") is not None else ""
    lines = [f"### {label}: {caption}".strip(": ")]
    for tbl in tw.findall(".//table"):
        rows: List[List[str]] = []
        for tr in tbl.findall(".//tr"):
            cells = [iter_text(c).replace("|", "/") for c in tr if c.tag.endswith(("th", "td"))]
            if cells:
                rows.append(cells)
        if not rows:
            continue
        ncol = max(len(r) for r in rows)
        norm_rows = [r + [""] * (ncol - len(r)) for r in rows]
        lines.append("| " + " | ".join(norm_rows[0]) + " |")
        lines.append("| " + " | ".join(["---"] * ncol) + " |")
        for r in norm_rows[1:]:
            lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def parse_jats_blocks(xml_path: Path) -> Tuple[dict, List[str]]:
    tree = ET.parse(str(xml_path))
    root = tree.getroot()

    title_el = root.find(".//article-title")
    title = iter_text(title_el) if title_el is not None else xml_path.parent.name

    ids = {}
    for aid in root.findall(".//article-meta/article-id"):
        t = aid.attrib.get("pub-id-type", "")
        if t and aid.text:
            ids[t] = aid.text.strip()

    meta = {
        "title": title,
        "ids": ids,
        "source_xml": str(xml_path),
    }

    blocks: List[str] = []
    header = f"# {title}\nIDs: {json.dumps(ids)}\n"
    blocks.append(header)

    for abs_el in root.findall(".//article-meta/abstract"):
        txt = iter_text(abs_el)
        if txt:
            blocks.append(f"## Abstract\n{txt}\n")

    body = root.find(".//body")
    if body is not None:
        sec_idx = 0
        for sec in body.findall(".//sec"):
            sec_idx += 1
            stitle_el = sec.find("title")
            stitle = iter_text(stitle_el) if stitle_el is not None else f"Section {sec_idx}"
            parts = [f"## {stitle}"]
            for child in sec:
                tag = child.tag.split("}")[-1]
                if tag == "p":
                    ptxt = iter_text(child)
                    if ptxt:
                        parts.append(ptxt)
                elif tag == "table-wrap":
                    parts.append(render_table_wrap(child))
            if len(parts) > 1:
                blocks.append("\n\n".join(parts) + "\n")

        # Also capture standalone floats/tables at article level
        for tw in root.findall(".//floats-group/table-wrap"):
            blocks.append(render_table_wrap(tw) + "\n")

    return meta, blocks


def write_chunks(xml_path: Path, max_chunk_bytes: int = 24_000) -> dict:
    meta, blocks = parse_jats_blocks(xml_path)
    out_dir = xml_path.parent / "chunks"
    out_dir.mkdir(parents=True, exist_ok=True)

    chunks: List[str] = []
    buf: List[str] = []
    buf_bytes = 0

    for blk in blocks:
        bsize = len(blk.encode("utf-8"))
        if buf and buf_bytes + bsize > max_chunk_bytes:
            chunks.append("\n\n".join(buf))
            buf = [blk]
            buf_bytes = bsize
        else:
            buf.append(blk)
            buf_bytes += bsize
    if buf:
        chunks.append("\n\n".join(buf))

    chunk_files = []
    for idx, content in enumerate(chunks, start=1):
        cpath = out_dir / f"chunk_{idx:03d}.md"
        cpath.write_text(content, encoding="utf-8")
        chunk_files.append({
            "chunk_index": idx,
            "path": str(cpath),
            "bytes": len(content.encode("utf-8")),
        })

    manifest = {**meta, "chunk_count": len(chunk_files), "chunks": chunk_files}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def write_bioc_chunks(bioc_path: Path, max_chunk_bytes: int = 24_000) -> dict:
    payload = json.loads(bioc_path.read_text(encoding="utf-8"))
    title = clean_ws(payload.get("title") or bioc_path.parent.name)
    ids = {
        "pmid": str(payload.get("pmid") or ""),
        "pmc": str(payload.get("pmcid") or ""),
        "doi": str(payload.get("doi") or ""),
    }
    full_text = str(payload.get("full_text") or "").strip()
    paras = [p.strip() for p in full_text.split("\n") if p.strip()]
    header = f"# {title}\nIDs: {json.dumps(ids)}\n"
    blocks = [header, *paras]

    out_dir = bioc_path.parent / "chunks"
    out_dir.mkdir(parents=True, exist_ok=True)
    chunks: List[str] = []
    buf: List[str] = []
    buf_bytes = 0
    for blk in blocks:
        bsize = len(blk.encode("utf-8"))
        if buf and buf_bytes + bsize > max_chunk_bytes:
            chunks.append("\n\n".join(buf))
            buf = [blk]
            buf_bytes = bsize
        else:
            buf.append(blk)
            buf_bytes += bsize
    if buf:
        chunks.append("\n\n".join(buf))

    chunk_files = []
    for idx, content in enumerate(chunks, start=1):
        cpath = out_dir / f"chunk_{idx:03d}.md"
        cpath.write_text(content, encoding="utf-8")
        chunk_files.append({
            "chunk_index": idx,
            "path": str(cpath),
            "bytes": len(content.encode("utf-8")),
        })

    manifest = {"title": title, "ids": ids, "source_bioc": str(bioc_path), "chunk_count": len(chunk_files), "chunks": chunk_files}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Chunk downloaded JATS XML and BioC JSON papers into <=24KB Markdown.")
    parser.add_argument("--vault-dir", required=True, help="Path to vault_staging/papers directory")
    parser.add_argument("--max-bytes", type=int, default=24_000, help="Max UTF-8 bytes per chunk")
    args = parser.parse_args()

    root = Path(args.vault_dir).resolve()
    xmls = sorted(root.rglob("main.xml"))
    biocs = sorted(root.rglob("main.bioc.json"))
    total_chunks = 0
    ok = 0
    for xp in xmls:
        try:
            m = write_chunks(xp, max_chunk_bytes=args.max_bytes)
            ok += 1
            total_chunks += m["chunk_count"]
        except Exception as exc:
            print(f"WARN failed to parse {xp}: {exc}", file=sys.stderr)
    for bp in biocs:
        try:
            m = write_bioc_chunks(bp, max_chunk_bytes=args.max_bytes)
            ok += 1
            total_chunks += m["chunk_count"]
        except Exception as exc:
            print(f"WARN failed to parse {bp}: {exc}", file=sys.stderr)

    print(json.dumps({"articles_chunked": ok, "xml_files": len(xmls), "bioc_files": len(biocs), "total_chunks": total_chunks}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
