# SPDX-License-Identifier: AGPL-3.0-only
"""Run-workflow script: 6x parallel KoiCompute DeepSeek V4.1 Flash quantitative
curation over chunked JATS XML papers in vault_staging/papers/.

Follows verified KoiCompute rules:
  - Pass FILE PATHS only (never inline >150 KB into USER_REQUEST)
  - Wave concurrency = 6 (sweet spot below proxy HEAVY_CONCURRENCY=6 / UPSTREAM=15)
  - Identical static prefix across all workers for ~90-97% prompt cache hits
  - Strict JSON schema + mandatory verbatim quote verified deterministically in Python
  - Strict English-only (Latin script) validation on all outputs
"""
import json
import pathlib
import unicodedata

REPO = pathlib.Path("/home/user/.gemini/antigravity/scratch/body-simulator")
VAULT_PAPERS = REPO / "vault_staging" / "papers"
OUT_NAME = (args.get("output_filename") if isinstance(args, dict) else None) or "tier1_curated_parameters.json"
OUT_PATH = REPO / "research" / "extracted" / OUT_NAME

STATIC_PREFIX = (
    "You are a precision biomedical & biomechanics data curator for Body Simulator "
    "(AGPL-3.0-only adult human body simulator, strictly ages 18-95, NO pediatric data). "
    "STRICT RULES:\n"
    "1. Read the assigned Markdown chunk files using read_file. NEVER invent or estimate numbers from memory.\n"
    "2. Extract ONLY explicit adult human (ages 18-95) quantitative anatomical, morphometric, biomechanical, "
    "optical, hair, or epidemiological parameters stated in the files (ignore pediatric/animal data).\n"
    "3. For EVERY record, copy an EXACT verbatim substring (verbatim_quote, 25-180 chars) from the chunk file "
    "containing the number so our Python verifier can confirm zero hallucinations.\n"
    "4. Write 100% in English using Latin letters only (A-Z, a-z, standard Latin diacritics in author names). "
    "Spell Greek symbols as alpha/beta/mu/sigma/nu/rho.\n"
    "5. If the article contains no extractable adult human quantitative parameters, return an empty records array.\n"
    "6. Call the finish tool with strictly valid JSON matching the schema.\n\n"
)

CURATION_SCHEMA = {
    "type": "object",
    "properties": {
        "pmcid": {"type": "string"},
        "doi": {"type": "string"},
        "domain_id": {"type": "string"},
        "article_title": {"type": "string"},
        "adult_human_relevant": {"type": "boolean"},
        "records": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "anatomical_structure": {"type": "string"},
                    "parameter_name": {"type": "string"},
                    "value_summary": {"type": "string"},
                    "numeric_mean_or_point": {"type": ["number", "null"]},
                    "numeric_sd_or_range": {"type": "string"},
                    "unit": {"type": "string"},
                    "population_context": {"type": "string"},
                    "chunk_file": {"type": "string"},
                    "verbatim_quote": {"type": "string"}
                },
                "required": [
                    "anatomical_structure", "parameter_name", "value_summary",
                    "unit", "population_context", "chunk_file", "verbatim_quote"
                ]
            }
        }
    },
    "required": ["pmcid", "doi", "domain_id", "article_title", "adult_human_relevant", "records"]
}

manifests = sorted(VAULT_PAPERS.rglob("chunks/manifest.json"))
log(f"Found {len(manifests)} chunked JATS XML articles ready for curation.")

# Process in waves of 6 (verified KoiCompute concurrency sweet spot)
WAVE_SIZE = 6
all_results = []

for wave_idx in range(0, len(manifests), WAVE_SIZE):
    batch = manifests[wave_idx:wave_idx + WAVE_SIZE]
    phase(f"Curate Wave {wave_idx // WAVE_SIZE + 1} ({len(batch)} articles)")
    wave_tasks = []
    for mp in batch:
        m = json.loads(mp.read_text(encoding="utf-8"))
        # Infer domain from vault path papers/<DXX>/<year>/...
        rel_parts = mp.relative_to(VAULT_PAPERS).parts
        dom_id = rel_parts[0] if rel_parts else "D01"
        # Limit to first 5 chunks per paper (~120 KB max) for fast first-pass extraction
        chunk_paths = [c["path"] for c in m.get("chunks", [])[:5]]
        wave_tasks.append((dom_id, m, chunk_paths))

    wave_out = await parallel(
        wave_tasks,
        lambda item: agent(
            STATIC_PREFIX
            + f"Domain: {item[0]}\n"
            + f"Article title: {item[1].get('title', '')}\n"
            + f"IDs: {json.dumps(item[1].get('ids', {}))}\n"
            + "Chunk files to read via read_file:\n"
            + "\n".join(f"- {cp}" for cp in item[2])
            + "\n\nExtract up to 12 highest-value adult human quantitative parameters with exact verbatim quotes.",
            schema=CURATION_SCHEMA,
            role=f"Curate {item[0]} {item[1].get('ids', {}).get('pmc', 'doc')}",
            model="flash",
        ),
    )
    all_results.extend(wave_out)

# Deterministic Python verification: verify every verbatim_quote exists in its chunk_file
verified_records = []
rejected_count = 0
english_sanitized = 0

def is_latin_clean(s: str) -> bool:
    for ch in s:
        if unicodedata.category(ch).startswith("L"):
            c = ord(ch)
            if (65 <= c <= 90) or (97 <= c <= 122) or ch in "ÆæŒœØøŁłĐđÞþÐðßẞ":
                continue
            d = unicodedata.normalize("NFKD", ch)
            if len(d) >= 2 and ((65 <= ord(d[0]) <= 90) or (97 <= ord(d[0]) <= 122)) and unicodedata.name(ch, "").startswith("LATIN "):
                continue
            return False
    return True

for idx_art, art in enumerate(all_results):
    art_chunks_dir = manifests[idx_art].parent if idx_art < len(manifests) else None
    for rec in art.get("records") or []:
        raw_cf = (rec.get("chunk_file") or "").strip()
        cpath = pathlib.Path(raw_cf)
        if not cpath.is_file() and art_chunks_dir is not None:
            cand = art_chunks_dir / pathlib.Path(raw_cf).name
            if cand.is_file():
                cpath = cand
        quote = (rec.get("verbatim_quote") or "").strip()
        if not cpath.is_file() or len(quote) < 12:
            rejected_count += 1
            continue
        raw_chunk = cpath.read_text(encoding="utf-8", errors="ignore")
        # Normalize whitespace for robust substring matching
        norm_chunk = " ".join(raw_chunk.split())
        norm_quote = " ".join(quote.split())
        if norm_quote not in norm_chunk:
            rejected_count += 1
            continue
        entry = {
            "domain_id": art.get("domain_id", ""),
            "pmcid": art.get("pmcid", ""),
            "doi": art.get("doi", ""),
            "article_title": art.get("article_title", ""),
            **rec,
            "chunk_file": str(cpath.relative_to(REPO)) if str(cpath).startswith(str(REPO)) else cpath.name,
            "verified_verbatim": True,
        }
        if not is_latin_clean(json.dumps(entry, ensure_ascii=False)):
            rejected_count += 1
            english_sanitized += 1
            continue
        verified_records.append(entry)

OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
OUT_PATH.write_text(json.dumps({
    "articles_processed": len(all_results),
    "verified_records_count": len(verified_records),
    "rejected_or_unverified_count": rejected_count,
    "records": verified_records,
}, indent=2) + "\n", encoding="utf-8")

log(f"Curation complete: {len(all_results)} articles -> {len(verified_records)} verified records ({rejected_count} rejected).")
print(json.dumps({
    "articles_processed": len(all_results),
    "verified_records_count": len(verified_records),
    "rejected_or_unverified_count": rejected_count,
    "output_path": str(OUT_PATH),
}, indent=2))
