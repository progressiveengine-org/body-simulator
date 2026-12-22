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

## 2. OpenEar: 3D Models of the Human Temporal Bone & Auditory Ossicles (CC-BY-4.0)
- **DOI**: `10.1038/sdata.2018.297` / Zenodo `10.5281/zenodo.1473724`
- **Source**: Sieber, D., Erfurt, P., John, S., Santos, G. R. D., Schurzig, D., Sorensen, M. S., & Lenarz, T. (2019), *Scientific Data* 6, 180297 (`https://zenodo.org/records/1473724`), CBCT and micro-slicing at 125 um isotropic resolution.
- **License**: Creative Commons Attribution 4.0 International (`CC-BY-4.0`).
- **Usage in Body Simulator**: Provides the 125 um micro-CT surface geometry of the six human middle-ear auditory ossicles (Malleus, Incus, Stapes, L & R) and tympanic reference landmarks registered inside the CT temporal bones.

## 3. BoneHub Visible Human 3D Bone Models (CC-BY-4.0)
- **DOI / arXiv**: `10.57967/hf/10464` / `arXiv:2503.08373`
- **Source**: Hugging Face (`https://huggingface.co/datasets/BoneHub/visible-human-3d-models`),
  derived from the U.S. National Library of Medicine (NLM) Visible Human Male & Female CT scans
  (0.33 mm isotropic Female CT segmentation and Male CT cross-validation).
- **License**: Creative Commons Attribution 4.0 International (`CC-BY-4.0`).
- **Usage in Body Simulator**: Provides the 16 bilateral sub-millimeter clinical CT carpal bone
  meshes (Scaphoid, Lunate, Triquetrum, Pisiform, Trapezium, Trapezoid, Capitate, and Hamate
  including `Hamulus ossis hamati`, Left & Right) registered into the hybrid Statistical Shape Model
  via 3D Conditionally Positive Definite Thin-Plate Spline (TPS/RBF) deformation transfer, plus
  morphological and dimorphism cross-validation. Raw STL archives remain outside Git.

## 4. BodyParts3D / Anatomography & Open Ontologies (CC-BY-4.0)
- **Foundational Model of Anatomy (FMA)** (`http://si.washington.edu/projects/fma`): Canonical
  anatomical identifiers (`FMA:*`) referenced throughout code, schemas, and JSON catalogs.
- **BodyParts3D / Anatomography** (Database Center for Life Science, DBCLS; Mitsuhashi et al.,
  *Nucleic Acids Research* 37, D782–D785, 2009; official license updated to `CC-BY-4.0` on
  2025-02-27; source repository `Kevin-Mattheus-Moerman/BodyParts3D`): Provides the 20 individual
  FMA-coded distal phalanx meshes (10 fingernails + 10 toenails, refined via exact manifold Loop
  subdivision) registered into the hybrid Statistical Shape Model via 3D TPS/RBF deformation
  transfer, alongside external reference links in `tools/osteology_viewer/index.html` and
  `research/osteology_206_reference_atlas.json`. Raw STL archives remain outside Git.
