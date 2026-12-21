# Body Simulator — System Architecture

## 1. Vision and Scope

Body Simulator is an open-source (`AGPL-3.0-only`) physics-based 3D simulator of the **adult human body** (ages **18-95**, sexes: **male** and **female**, all human populations with a default healthy white European phenotype: Finnish, Estonian, Irish, Norwegian). It builds on **[Progressive Engine](https://github.com/progressiveengine-org/progressive-engine)** (C++26, native + WebAssembly/WebGL2).

### Primary Applications
1. **Anatomical education** for medical students (arbitrary poses, cross-sections, tissue layers, physiological conditions).
2. **Full-scope surgical simulation** on adult humans (arbitrary cuts, organ/vascular/anatomical variants, pathology).
3. **Space-medicine biomechanics** (zero-gravity fluid/tissue/ligament dynamics).
4. **Research platform** for anatomical morphometry and biomechanics.

### Hard Product Invariants
- **Adults Only (`18-95`)**: No pediatric bodies or generation tools exist in any edition.
- **Two Compile-Time Editions (`BS_EDITION`)**:
  - `CENSORED`: public build. Genital/pelvic uncensored modules are absent from compilation; non-removable underwear is integrated into surface topology and enforced in core API.
  - `FULL`: uncensored medical build. Official hosted deployment requires verified 18+ student/researcher accounts; source code remains AGPL-3.0-only.
- **English-Only Repository**: Positive Latin-alphabet allowlist (`tools/check_english_only.py`) enforced in CI, git hooks, and subagent post-filters. User-facing UI/tutorial translations live strictly under `l10n/`.
- **No Static GLB Body**: Body geometry is generated procedurally from an anatomical ontology + morphometric parameters + implicit/parametric surfaces.

---

## 2. Progressive Engine Stewardship (Universal Extensions)

Body Simulator must **never break or strip** Progressive Engine features used by DriveSim or other projects. All advanced capabilities are layered as opt-in modules/submodules:

| Layer | Role | Engine Impact |
|---|---|---|
| `pe_core` | ThreadPool (`parallelFor`), math, SHA-256, coroutines | Reused as-is |
| `pe_platform` | SDL3/EGL/GLES3, Web/WASM, pthreads, Canvas 2D, gzip, WebSocket | Reused as-is |
| `pe_engine` | Scene graph, PBR, MRT, renderFullscreen, raycasting, float/half-float textures | Extended non-breaking |
| `pe_rhi_webgpu` *(new, optional)* | Modern compute + storage buffer RHI (WebGPU in browser, Dawn/wgpu native) while keeping WebGL2/GLES3 fallback | Additive, default falls back to GLES3/WebGL2 |
| `pe_physics` *(new)* | Stiff-body + joints, XPBD soft solids, hyperelastic FEM, Cosserat rod strands, cloth, parametric gravity `g` (native `0-G`) | Additive, reusable for vehicles/fluid/hair |
| `pe_hair` *(new, FOSS)* | Strand-based hair simulation (Cosserat rods + guide/child LOD + Marschner/Chiang dual-scattering shading + deep-opacity/OIT), targeting superior fidelity to HairWorks | Additive |
| `pe_subsurface` *(new)* | Multi-layer biological SSS (epidermis/dermis/subcutaneous), translucency, micro-normal skin | Additive PBR extensions |
| `bs_anatomy` | FMA/TA2/ICD-11 ontology, morphometry parameter graph | Body Simulator module |

### Rendering Backends
- **WebGL 2 / OpenGL ES 3**: Full compatibility for existing Progressive Engine games (DriveSim) and universal browser/desktop support.
- **WebGPU / Compute RHI**: Fast path for 100k+ hair strands, tetrahedral FEM/MPM soft-tissue deformation, dynamic incision meshing, and high-res volumetric skin/subsurface scattering.

---

## 3. Multi-Scale Anatomical Representation

### 3.1 Data Model & Ontology
Canonical identifiers link every structure to standard biomedical ontologies:
- **FMA (Foundational Model of Anatomy)**: canonical structural IDs.
- **Terminologia Anatomica 2 (TA2)**: Latin anatomical naming (ASCII-safe aliases in code).
- **Uberon**: cross-species anatomical ontology mapping.
- **ICD-11 / HPO / Orphanet**: adult diseases, rare conditions, anatomical variants, and epidemiological priors.
- **ISO 80000 / biomechanical parameter schema**: SI units, uncertainty bounds, source citation IDs.

### 3.2 Procedural Skeleton (Phase 2 Anchor)
The skeleton is the kinematic backbone and primary morphometric driver:
- **Parametric Bone Synthesis**: Each bone (206 adult bones) is synthesized from canonical landmarks, curvature profiles, cross-section splines, cortical/trabecular thickness fields, and anatomical variants.
- **Topological Guarantees**: Pelvic apertures (pelvic inlet/outlet, obturator foramen, sciatic notches), cranial foramina, and vertebral canal remain exact and topologically valid across sex, age (`18-95`), stature, and skeletal frame parameters.
- **Sex & Aging Morphometry**: Sexual dimorphism (e.g., pelvic width/shape, subpubic angle, brow ridge, shoulder-to-hip ratio) and age-related bone remodelling (osteopenia/osteoporosis, osteophytes, disc space narrowing, costal cartilage calcification).
- **Microgravity & Pose Solver**: Full articulated musculoskeletal kinematics with constraint solver supporting standing, lying, sitting, lithotomy, and arbitrary custom poses in `1g` and `0g`.

### 3.3 Soft Tissues, Vessels, and Hair
- **Tetrahedral Volumetric Meshes + SDF Hybrid**: Generated from signed distance fields / implicit skin domains around bones/organs; supports arbitrary planar/curved cross-sections and surgical incision cutting.
- **Tissue Mechanics**: Nonlinear viscoelastic/hyperelastic constitutive models (Neo-Hookean, Ogden, Mooney-Rivlin) for skin, fat, muscle, vascular walls, ligaments, and fascia; gravity-driven prolapse/aging presets (e.g., pelvic organ prolapse in older multiparous females).
- **Cosserat Rod Networks**: Ligaments, tendons, major blood vessels/capillaries, nerves, and hair strands.
- **FOSS Hair System**: Guide curves + procedural child strands (density, length, curl, thickness, pigmentation, medullation, eyelash thresholds) with collision-aware Cosserat dynamics and Marschner/Chiang scattering.
- **Multiscale Extension**: Cortex/dermis boundary first; future LOD hooks for histological/cellular detail without architectural refactoring.

### 3.4 Pathology & Physiological States
- Extensible disease graph derived from ICD-11 + adult epidemiology (age/sex/race-conditioned Bayesian priors, e.g., uterine prolapse in elderly women, osteoarthritis, varicose veins, atherosclerosis).
- Dynamic physiological states: common cold/fever, menstrual cycle phases, pregnancy and labor/delivery mechanics for teaching obstetrics/gynecology, wound healing/surgical states.

---

## 4. Configuration, Accounts, and Persistence

- **Parameter Customization**: Fine-grained control from macro somatotype (height, skeletal frame, race/population, age, sex, muscle/fat percentages globally and per anatomical region) down to organ/facial/skeletal details (phalangeal types, palm dimensions, eyelash length/curl/density, vertebral morphology, tooth/gum variations, hair composition, skin pigmentation/nevi, internal anatomical variants).
- **Default State**: Standing pose, unclothed (or censored underwear in `CENSORED` edition), normal healthy adult body.
- **Supported Clothing**: Base garments (t-shirt, pants, skirt, underwear) simulated over the body mesh.
- **Persistence**: Account-scoped profile parameters + browser cookie/IndexedDB storage for local settings; exported presets and literature vault indexes sync via Google Drive.
- **Web Access Control**: Source is open AGPL-3.0-only; hosted uncensored service enforces verified 18+ institutional/student/researcher accounts.

---

## 5. External Research Vault Architecture (Google Drive 30 TB)

Raw literature (PDFs, JATS XML, textbooks, datasets, CT/MRI volumes) is **never committed to Git**. It lives in the user's 30 TB Google Drive vault with deterministic structure:

```text
body-simulator-vault/
├── README.md
├── vault_manifest.jsonl          # content-addressed registry synced back to repo/research
├── paywall/                      # requested/prepared paywalled acquisitions (if purchased)
└── papers/
    └── <domain>/
        └── <year>/
            └── <source>_<id>/
                ├── metadata.json
                ├── main.pdf
                ├── main.xml          # JATS XML when available (preferred for LLM parsing)
                ├── abstract.txt
                └── chunks/           # deterministic text chunks for KoiCompute subagents
```

- Git stores: Python harvest scripts, taxonomy, query definitions, lightweight metadata catalogs (`research/catalog/`), and the full paywall wishlist (`research/paywall_wishlist.*`).
- Multi-machine sync uses Google Drive Desktop mount or `rclone` (`tools/gdrive_sync.sh`) grounded by SHA-256 checksums in `research/vault_manifest.jsonl`.
