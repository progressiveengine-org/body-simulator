# Google Drive 30 TB Research Vault & Multi-Machine Sync

Raw research assets (open-access PDFs, Europe PMC JATS XML full texts, open textbooks, volumetric CT/MRI datasets such as TotalSegmentator / NMDID / BodyParts3D, and any user-purchased paywalled materials) quickly grow to tens or hundreds of gigabytes. They are **never committed to Git**. Instead, they live in the owner's **30 TB Google Drive** vault and sync deterministically across development machines.

## 1. Canonical Vault Folder Layout

Create a single top-level folder in Google Drive named `body-simulator-vault/`:

```text
Google Drive:/body-simulator-vault/
├── vault_sync_manifest.jsonl          # SHA-256 content-addressed mirror of repo/research/manifests/
├── corpus.sqlite                      # Periodically snapshotted resumable harvest database
├── papers/
│   ├── D01/<year>/<source>_<id>/
│   │   ├── main.xml                   # Preferred: Europe PMC JATS XML
│   │   ├── main.pdf                   # Open-access PDF
│   │   ├── chunks/                    # Deterministic Markdown/table chunks for KoiCompute subagents
│   │   └── processed/                 # paper-processing manifests & cropped figures
│   ├── D02/...
│   └── ... (D03 through D10)
├── datasets/
│   ├── ansur2/                        # ANSUR II adult anthropometry
│   ├── nhanes/                        # CDC NHANES adult DXA/body measures
│   ├── bodyparts3d/                   # CC-BY-SA FMA-mapped adult meshes
│   ├── totalsegmentator/              # CC-BY-4.0 CT anatomical segmentations
│   └── ontologies/                    # FMA, TA2, Uberon, ICD-11, HPO snapshots
└── paywall_acquired/                  # Strictly private user-purchased papers/textbooks (never public Git)
```

## 2. Rolling Local-Buffer & Bundle-Flush Strategy (Low Local Disk + Zero Rate Limits)

On workstations with limited free disk (e.g., ~7 GiB free) and shared Drive API per-minute query limits:
1. Harvest and chunk papers locally inside `vault_staging/papers/` while keeping local usage safely below **3.5 GiB** (preserving `>= 2.5-3.5 GiB` free headroom).
2. Run `tools/harvest/buffer_flush_gdrive.py` to pack the staged batch into **one deterministic `.tar.gz` bundle** (`bs_<wave>_<timestamp>.tar.gz`) and upload it with a **single** `gdrive mutate upload` call (avoiding thousands of small Drive API calls).
3. Record `(bundle_name, gdrive_file_id, sha256, members)` inside `research/manifests/vault_bundles.jsonl` (Git-tracked).
4. Once `gdrive readonly info` confirms exact byte-size match on Google Drive, pass `--evict-after-verify` to reclaim the local 7 GiB buffer immediately while retaining full provenance, SQLite metadata, and extracted parameter tables locally.

```bash
# Pack, upload to Drive bundles/ folder, verify size, and reclaim local disk buffer:
python3 tools/harvest/buffer_flush_gdrive.py \
  --repo-root . \
  --label wave01 \
  --bundles-folder-id "<BUNDLES_FOLDER_ID>" \
  --snapshots-folder-id "<SNAPSHOTS_FOLDER_ID>" \
  --upload-sqlite \
  --evict-after-verify
```

## 3. Two Complementary Sync Paths

### A. Interactive Sync inside Antigravity (`Google Drive` Official Plugin)
- Install the official **Google Drive** plugin (`antigravity-plugins-official/plugin/gdrive`) from the Marketplace card.
- Ideal for searching Drive, checking whether a paywalled PDF/textbook already exists in `paywall_acquired/`, and uploading curated reports or small/medium batches directly from agent turns.

### B. High-Throughput Bulk Sync across Linux/Windows/macOS (`rclone`)
For multi-gigabyte batches (hundreds of papers, CT datasets, and multi-machine mirror syncing), use `rclone` with Google Drive OAuth + chunked uploads:

```bash
# One-time setup per workstation:
# sudo apt-get install -y rclone
# rclone config   # create remote named "gdrive" (type: drive, scope: drive)

# Generate/refresh SHA-256 manifest locally:
python3 tools/harvest/gdrive_sync_manifest.py --repo-root .

# Push new local vault_staging/ files to Google Drive (non-destructive copy):
rclone copy ./vault_staging/papers gdrive:body-simulator-vault/papers \
  --transfers 8 --checkers 16 --fast-list --drive-chunk-size 64M --progress

# Sync SQLite checkpoint (only when no harvester is actively writing):
rclone copyto ./vault_staging/corpus.sqlite gdrive:body-simulator-vault/corpus.sqlite --progress

# Pull vault subset onto another workstation (e.g. only D01 Osteology for Phase 2):
rclone copy gdrive:body-simulator-vault/papers/D01 ./vault_staging/papers/D01 \
  --transfers 8 --fast-list --progress
```

## 3. Integrity & Licensing Rules
1. Every uploaded file is hashed (`SHA-256`) and recorded in `research/manifests/vault_sync_manifest.jsonl` inside Git.
2. Only **metadata, DOI/PMID/arXiv IDs, sanitized English manifests, paywall wishlists, and verified numeric parameter tables** enter Git.
3. User-purchased paywalled books/articles stay strictly in `paywall_acquired/` on private Google Drive and are never redistributed in the public AGPL-3.0-only repository.
