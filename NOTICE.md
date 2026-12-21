# Third-Party Open Scientific Data & Software Attributions

Body Simulator is licensed under **AGPL-3.0-only** (`LICENSE`).
The following open-access scientific datasets and anatomical reference resources are used for
statistical shape modeling, biomechanical calibration, and 1-to-1 anatomical validation under
their respective permissive licenses:

## 1. OpenSkeleton: Open, Sex-Specific Full-Body Skeletal Dataset (CC-BY-4.0)
- **DOI**: `10.5281/zenodo.22833546`
- **Source**: Zenodo (`https://zenodo.org/records/22833546`), segmented from adult CT scans in the
  New Mexico Decedent Image Database (NMDID; 102 adult subjects: 51 females, 51 males, ages 20-85).
- **License**: Creative Commons Attribution 4.0 International (`CC-BY-4.0`).
- **Usage in Body Simulator**: Used strictly for training sex-specific, adult-only (`>= 18 years`)
  per-bone Statistical Shape Models (SSM), anthropometric regressions, and anatomical validation.
  Raw `.mat` archives are stored externally in the research vault and are never committed to Git.

## 2. BoneHub Visible Human 3D Bone Models (CC-BY-4.0)
- **DOI / arXiv**: `10.57967/hf/10464` / `arXiv:2503.08373`
- **Source**: Hugging Face (`https://huggingface.co/datasets/BoneHub/visible-human-3d-models`),
  derived from the U.S. National Library of Medicine (NLM) Visible Human Male & Female CT scans.
- **License**: Creative Commons Attribution 4.0 International (`CC-BY-4.0`).
- **Usage in Body Simulator**: Cross-validation of individual bone morphology, cortical thickness,
  and NURBS osteological reference geometry.

## 3. Open Anatomical Reference Atlases & Ontologies (External Links Only)
- **Foundational Model of Anatomy (FMA)** (`http://si.washington.edu/projects/fma`): Canonical
  anatomical identifiers (`FMA:*`) referenced throughout code, schemas, and JSON catalogs.
- **BodyParts3D / Anatomography** (Database Center for Life Science, DBCLS; `CC-BY-SA-2.1-JP` /
  Wikimedia Commons `CC-BY-SA-4.0`): Linked externally from `tools/osteology_viewer/index.html` and
  `research/osteology_206_reference_atlas.json` solely for side-by-side educational validation; no
  BodyParts3D polygon meshes are bundled or redistributed in this repository.
