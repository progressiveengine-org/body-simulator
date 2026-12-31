# Photo-to-Model Auto-Modeling Architecture (`bs_core` + `tools/photo_to_model`)

- **Status**: Phase 1 Architecture & Working Python Foundation Implemented
- **License**: AGPL-3.0-only
- **Scope**: Strictly Adult Human Subjects (`age_years in [18.0, 95.0]`) across both FULL and CENSORED builds
- **Key Artifacts**:
  - C++26 Engine Schema Contract: `src/core/character_fit_profile.h`
  - Offline Multi-Backend Python Pipeline: `tools/photo_to_model/`

---

## 1. Motivation: Why Unite All Three Paradigms?

Reconstructing a biophysically accurate, internally populated Body Simulator adult character
(`BodyGenome` + `HumanGenotype` + 20-axis `FacialIdentityParams` + `HairBuildOptions` +
subcutaneous/muscular/visceral anatomy) from one or more photographs cannot be solved cleanly
by any single technology alone:

| Capability | 1. Algorithmic CV | 2. VLM Semantic | 3. 3D Mesh Fitter |
| --- | --- | --- | --- |
| Offline / zero external AI calls | Yes (PIL + NumPy) | Optional (local/mock/cache) | Yes (on exported meshes) |
| Calibrated skin ITA deg & chromophores | **Best** (D65 CIELAB) | Moderate (quantized) | Poor (uncalibrated albedo) |
| Iris ring color & hair root-to-tip gradient | **Best** (annular pixel stats) | Good (categorical) | Poor |
| Apparent age, ancestry, hairstyle, curl, scars | Weak | **Best** (holistic context) | Weak |
| 3D craniofacial bone contour & nose/jaw depth | 2D ratios only | Coarse qualitative | **Best** (mm 3D geometry) |
| Full-body circumferences & 3D somatotype | 2D coronal width only | Qualitative | **Best** (3D axial slices) |
| Sub-mm C2 surface conformance w/ internal organs | No | No | **Best** (4D Wendland-C2 RBF) |

By treating each paradigm as a standardized statistical observer (`BackendObservation`) emitting
per-field estimates with calibrated uncertainties, and fusing them via **confidence-weighted
inverse-variance Bayesian inference**, the pipeline works seamlessly whether the user provides:
- Only a single portrait photo (CV-only offline mode),
- Photos + VLM (local Ollama/vLLM or cloud Gemini/OpenAI, with JSON replay caching),
- Pre-generated 3D meshes from Hunyuan3D / Tripo / Trellis / DECA / SMPL-X / photogrammetry, or
- All three modalities simultaneously for maximum anatomical and optical fidelity.

---

## 2. System Architecture & Data Flow

```text
  Inputs (Any Subset Permitted)
  +------------------+   +------------------+   +----------------------------+
  | Face / Body      |   | Face / Body      |   | 3D Head / Body Mesh        |
  | Photos (.png/jpg)|   | Photos (.png/jpg)|   | (.obj / .ply / .glb)       |
  +--------+---------+   +--------+---------+   | or External3DGeneratorHook |
           |                      |             +-------------+--------------+
           v                      v                           v
  +------------------+   +------------------+   +----------------------------+
  | Backend 1:       |   | Backend 2:       |   | Backend 3:                 |
  | Algorithmic CV   |   | VLM Adapter      |   | 3D Mesh Canonical Fitter   |
  | - Color Constancy|   | - Strict Schema  |   | - Streaming OBJ/PLY/GLB    |
  | - YCbCr/Lab Skin |   | - Hard 18+ Gate  |   | - Umeyama Similarity Align |
  | - Del Bino ITA   |   | - Gemini/OpenAI/ |   | - Arm-Gap Axial Slicing    |
  | - Iris Ring/Hair |   |   Ollama/Cache   |   | - 3D Circumferences & WHR  |
  | - Freckle HPF    |   | - Enum Aliases   |   | - 4D Wendland-C2 RBF Solve |
  | - 2D Ratios      |   +--------+---------+   +-------------+--------------+
  +--------+---------+            |                           |
           |                      |                           |
           +----------------------+---------------------------+
                                  |
                                  v
                  +-------------------------------+
                  | Confidence-Weighted Inverse-  |
                  | Variance Bayesian Fusion      |
                  | (`tools/photo_to_model/       |
                  |   fusion.py`)                 |
                  | - Domain Authority Matrix     |
                  | - Conflict Detection          |
                  | - Inverse HIrisPlex-S SNPs    |
                  | - Strict Adult 18-95y Check   |
                  +---------------+---------------+
                                  |
                                  v
                  +-------------------------------+
                  | CharacterFitProfile (JSON +   |
                  | C++26 `character_fit_profile.h|
                  | + `bs_studio_render` CLI +    |
                  | C++ Preset Stub)              |
                  +---------------+---------------+
                                  |
       +--------------------------+--------------------------+
       v                          v                          v
  bs::BodyGenome          bs::HumanGenotype         SurfaceResidualField
  bs::BodyPhenotypeParams bs::HumanSnpPanel         (4D Wendland-C2 RBF)
  FacialIdentityParams    CutaneousHistorySpec               |
  AppearanceControlsSpec                                     v
                                                 Outer Skin Shell ->
                                                 adapt_internal_anatomy_to_skin_shell()
                                                 (0.000 mm skin drift; SAT/muscles/
                                                  viscera/vessels adapt cleanly!)
```

---

## 3. Canonical Coordinate Conventions

All 3D metrics and sparse C2 RBF control-point tables conform strictly to Body Simulator's
existing atlas and solver conventions so zero ad-hoc axis flips are needed in C++:

1. **Cranial / Facial Frame (`BFAC0001`)**:
   - Right-handed meters: `+X` anatomical Left, `+Y` superior (up), `+Z` anterior (nose forward).
   - Origin `(0, 0, 0)` at cranial reference center `(0, eye_y, head_cz)`.
   - Signed vertical offset convention in facial sculpt tables: `dy = eye_y - y` (`+down` from
     inter-pupillary line), matching `tools/fit_head_from_3d_ref.py` and `face_hero_sculpts.cpp`.
   - Default adult crown-to-menton normalization reference: `0.222 m` (`h_scale = height_m / 1.74`).
   - Anterior cranial landmarks aligned via closed-form Umeyama (1991) similarity transform
     (`det(R) = +1`, zero reflections) over `(forehead_top, nasion, nose_tip, left_zygion,
     right_zygion, chin)` so long posterior hair / ponytails do not bias head height or center.

2. **Standing Full-Body Frame (`BENV0002` & `OpenSkeleton`)**:
   - Right-handed meters: `+X` anatomical Left, `+Y` up from flat soles (`y = 0.0 m`) to cranial
     vertex (`y = height_m`), `+Z` anterior (toes / sternum forward).
   - Normalized canonical stature coordinate: `yn = y / st_scale` where `st_scale = height_m / 1.74`.
   - **4D Bilateral Air-Gap Separation (`ca`)**: mirrors `bs::anatomy::CleanSlateRbfAnchor4D`
     (`src/anatomy/clean_slate_3d_body.h`). Trunk and leg anchors sit at `ca = 0.0 m`, while
     hanging upper-limb anchors sit at `ca = 0.160 m`, eliminating axilla and lateral-hip cross-talk
     while preserving strict C2 continuity and `0.0000 mm` bilateral symmetry (`|x|` mirroring).

3. **2D Portrait Canonical Grid**:
   - Inter-pupillary distance (`IPD`) normalized coordinates matching `tools/dense_face_benchmark.py`,
     allowing seamless future closed-loop perceptual `dE00` / relief-shading refinement.

---

## 4. Detailed Backend Specifications

### 4.1 Backend 1: Pure Algorithmic / Classical CV (`backends/algorithmic_cv.py`)
- **Zero-dependency runtime**: Python stdlib + `Pillow` + `NumPy` only (with optional auto-detected
  hooks for `mediapipe` FaceMesh and `cv2` Haar eye cascades when installed).
- **Color constancy**: Hybrid specular-rejecting neutral-surface + damped gray-world balancer.
  Excludes clipped highlights (`max > 248`), deep shadows (`luma < 20`), and corneal speculars,
  preferring neutral low-saturation border/background pixels so skin-filled portraits never suffer
  chroma bleaching.
- **Skin ROI & Del Bino Chromophores**:
  - Dual-locus YCbCr + D65 CIELAB mask covering Fitzpatrick I through VI (including extended low-L*
    bounds for dark skin phototypes V-VI).
  - Exact Individual Typology Angle: `ITA_deg = atan2(L* - 50.0, b*) * (180 / pi)` (Del Bino &
    Bernerd 2013), classified into Fitzpatrick I-VI using the exact cutoffs of
    `src/core/human_genotype.cpp` (`>55, >41, >28, >10, >-30, <=-30`).
  - Exact analytic inverse of `human_genotype.cpp` ITA equation recovers `skin_eumelanin_01`
    in `[0.018, 0.435]` and estimates `skin_pheomelanin_01` from warm `a*/b*` chroma excess.
- **Eye, Iris, Hair & Freckle Extractors**:
  - Pure-NumPy bilateral symmetric dark-pupil detector locates left/right pupil centers (or accepts
    explicit `--face-eyes x1,y1,x2,y2`).
  - Annular stromal ring sampling (`[1.35 * r_pupil, 2.75 * r_pupil]`) filters out specular
    catchlights and sclera, classifying HSV/Lab into `bs::IrisColorPreset` and `iris_stromal_melanin_01`.
  - Scalp root (above forehead) vs lateral tip/mid-shaft sampling computes `hair_root_rgb_srgb`,
    `hair_tip_rgb_srgb`, `hair_root_to_tip_lightness_delta`, `hair_eumelanin_01`,
    `hair_pheomelanin_01`, and low-chroma high-L* `hair_graying_01`.
  - Separable box-blur high-pass CIELAB residual (`dL* < -2.6` with warm `da*/db*`) on malar cheeks
    and nasal bridge produces a quantitative `freckle_expression_01` index.
- **2D Anthropometry**: Extracts facial height/width, IPD/bizygomatic, jaw taper, and vermilion
  lip ratios from `--face`; extracts shoulder, chest, central-run waist (excluding separated A-pose
  arms), hip, crotch/inseam leg-to-height ratio, and body-fat index from `--body`.

### 4.2 Backend 2: Pluggable VLM Semantic Extractor (`backends/vlm_adapter.py`)
- Uses a clinical-anthropometric prompt with explicit enum allowlists matching `src/core/body_params.h`
  and `src/anatomy/hair/hair_presets_and_audit.cpp` (all 29 hairstyle slugs, 12 curl classes,
  13 ancestry clusters, 8 iris presets, 4 adult body-hair styles).
- Every field carries `{"value": ..., "confidence": 0.0..1.0}`.
- Four transports built on Python stdlib (`urllib.request`, zero extra pip dependencies):
  1. `OfflineMockVLMProvider` (deterministic offline testing)
  2. `CachedReplayVLMProvider` (SHA-256 keyed JSON cache & replay via `--vlm-json`)
  3. `GeminiVLMProvider` (reads `GEMINI_API_KEY` from env; JSON response MIME type)
  4. `OpenAICompatVLMProvider` (reads optional `OPENAI_API_KEY` from env; works with OpenAI,
     local Ollama `http://localhost:11434/v1`, vLLM, or llama.cpp)
- Strict parser strips markdown fences, normalizes enum aliases, clamps continuous physiological
  bounds, and enforces the hard adult-only gate (`is_adult=false` or `age_years < 18.0` raises
  `AdultAgeInvariantError` immediately).

### 4.3 Backend 3: 3D Mesh Reconstruction Fitter (`backends/mesh3d_fitter.py`)
- Dependency-free loaders for `.obj`, `.ply` (ASCII & binary little-endian), and `.glb` (glTF 2.0),
  plus pluggable `External3DGeneratorHook` interfaces (`PrecomputedMeshHook`,
  `Subprocess3DGeneratorHook`, `Http3DGeneratorHook`) for Hunyuan3D / Tripo / Trellis / DECA / SMPL-X.
- **Head fitter**: auto-orients nose `+Z`, centers on anterior face hemisphere (immune to long
  ponytails), runs 6-landmark Umeyama alignment to `BFAC0001`, measures cranial AP, bizygomatic,
  forehead, bigonial jaw width, jaw taper, nasal projection, and chin projection, and solves a
  compact bilateral C2 Wendland RBF residual field over the facial hemisphere.
- **Body fitter**: auto-detects up-axis and anterior `+Z` via foot projection, recognizes
  unit-cube `[-1, 1]` AI exports vs real metric scans, isolates hanging arms via horizontal
  air-gap detection, extracts true 3D polar-binned axial circumferences (neck, shoulders, chest,
  underbust, natural waist minimum, max hip/glute, mid-thigh), computes US Navy 3D body-fat
  fraction and SMMI, maps somatotype controls (`waist_taper_bias`, `gynoid_android_bias`,
  `gluteal_projection_scale`, `thigh_fullness_scale`, `breast_volume_scale`), and solves a compact
  4D bilateral C2 Wendland RBF residual table (`ca = 0.0` trunk, `ca = 0.160 m` arms).

---

## 5. Confidence-Weighted Inverse-Variance Bayesian Fusion (`fusion.py`)

Each continuous parameter $x$ belongs to a physical domain $d$ with a calibrated backend authority
matrix $A(d, b) \in [0, 1]$:

| Domain $d$ | `algorithmic_cv` | `vlm` | `mesh3d` |
| --- | :---: | :---: | :---: |
| `3d_head_geometry` | 0.52 | 0.42 | **0.96** |
| `3d_body_geometry` | 0.58 | 0.48 | **0.96** |
| `skin_chromophores` | **0.94** | 0.60 | 0.10 |
| `iris_appearance` | **0.92** | 0.72 | 0.05 |
| `hair_chromophores` | **0.90** | 0.68 | 0.05 |
| `semantic_demographics` | 0.35 | **0.92** | 0.55 |
| `semantic_appearance` | 0.62 | **0.92** | 0.10 |
| `freckle_chromophores` | 0.80 | **0.84** | 0.05 |

Given a weak neutral adult prior $(\mu_0, \sigma_0)$ with precision $\tau_0 = \sigma_0^{-2}$ and
observations $\{(x_b, c_b, \sigma_b)\}$ from active backends $b \in \mathcal{B}$, each backend's
effective precision is:

$$\tau_b = \frac{A(d, b)\, c_b^2}{\sigma_b^2}$$

The Gaussian posterior precision, mean, and standard deviation are:

$$\tau_{\text{post}} = \tau_0 + \sum_{b \in \mathcal{B}} \tau_b, \qquad \mu_{\text{post}} = \frac{\tau_0 \mu_0 + \sum_{b \in \mathcal{B}} \tau_b x_b}{\tau_{\text{post}}}, \qquad \sigma_{\text{post}} = \tau_{\text{post}}^{-1/2}$$

- **Conflict Detection**: Whenever two active backends disagree by more than $2.2 \max(\sigma_i, \sigma_j)$
  on a scalar or disagree on a categorical label, the conflict is logged in
  `fusion_diagnostics.conflicts`, `provenance.fusion_conflict_count` is incremented, and posterior
  confidence is conservatively damped.
- **Discrete Categoricals**: Pooled via authority- and confidence-weighted voting (`w = A(d, b) * c_b`).
- **Inverse HIrisPlex-S SNP Synthesis**: After fusion, `infer_snps_from_phenotype()` solves a
  biologically plausible diploid SNP panel (`rs12913832`, `rs1426654`, `rs16891982`, `MC1R`,
  `IRF4`, `KITLG`, `TYR`, `OCA2`, `SLC24A4`, `EDAR`, `TCHH`, `PRSS53`, `PAX3`, `ACTN3`, `FTO`)
  calibrated to `src/core/human_genotype.cpp` so downstream GWAS/optical evaluation stays coherent.

---

## 6. C++26 Engine Integration Contract (`src/core/character_fit_profile.h`)

`src/core/character_fit_profile.h` defines a zero-overhead, header-only C++26 contract inside
`namespace bs` depending strictly on `core/` headers (`invariants.h`, `body_params.h`,
`human_genotype.h`, `appearance_controls.h`):

1. **Validation**: `validate_character_fit_profile(profile)` verifies schema version, adult age
   `[18.0, 95.0]`, adult stature `[1.30, 2.35] m`, finite bounds across `BodyPhenotypeParams`,
   `FacialIdentityEstimate`, `FitAppearanceEstimate`, diploid SNP dosages `0..2`, and RBF safety
   caps (`kMaxHeadRbfAnchors = 256`, `kMaxBodyRbfAnchors = 512`, `max_displacement_mm <= 120`).
2. **Parametric Application**:
   - `apply_fit_profile_to_body_genome(genome, profile)` updates `BodyGenome`, clamps frame/melanin,
     zeros male-incompatible obstetric fields, and enforces `enforce_edition_clothing()`.
   - `apply_fit_profile_to_human_genotype(gt, profile)` populates `HumanGenotype`, `HumanSnpPanel`,
     `CutaneousHistorySpec`, `beard_grooming_01`, and standardized polygenic z-scores.
   - `apply_fit_profile_to_appearance_controls(out, profile)` populates `bs::AppearanceControlsSpec`
     (`scalp_hair`, `skin_micro`, `body_hair`, `face_micro`, `pubic_hair.shape_preset`) while
     honoring compile-time `BS_EDITION_CENSORED` neutralization rules.
3. **Volumetric Internal-Organ Compatibility (0.000 mm Outer-Skin Drift)**:
   - `SurfaceResidualField::evaluate_c2_delta(pos_m, air_gap_a, depth_attenuation)` evaluates the
     exact compact Wendland C2 kernel `phi(q) = (1 - q)^4 * (4q + 1)` with bilateral `|x|`
     mirroring and `max_displacement_mm` clamping.
   - Outer skin (`Skin_HeadFace`, `Skin_IntegumentTorso`, `Skin_IntegumentLimbs`) evaluates with
     `depth_attenuation = 1.0f` (with cuff fade to `0.0000 mm` at neck/wrist/ankle seams).
   - Downstream `bs::anatomy::adapt_internal_anatomy_to_skin_shell()` (`volumetric_shell_adapter.h`)
     then conforms subcutaneous adipose (SAT), fascia, skeletal muscles, thoracic/abdominal/pelvic
     viscera, vessels, and nerves inside the finalized outer skin shell with **0.000 mm** distortion
     to the fitted external contour and guaranteed volume retention (`min_organ_scale >= 0.78`).

---

## 7. Privacy, Biometric Hygiene & Adult-Only Guardrails

1. **Strict Adult-Only Enforcement (`18.0 - 95.0 years`)**:
   - Enforced at **four independent barriers**: VLM prompt instruction, VLM parser hard gate
     (`is_adult=false` or `age_years < 18.0` -> `AdultAgeInvariantError`), Bayesian fusion
     pre/post validation, and C++ `validate_character_fit_profile()` (`is_valid_adult_age()`).
   - Minors are **never** silently clamped to 18.0; the pipeline aborts with an explicit error.
2. **Edition Compliance (`FULL` vs `CENSORED`)**:
   - `apply_fit_profile_to_body_genome()` always passes clothing through `enforce_edition_clothing()`.
   - Photo-to-model never fits or overrides genital parameters (`mons_pubis_fullness`, etc. stay at
     neutral defaults and remain unbuilt in `BS_EDITION_CENSORED`).
3. **Biometric & Credential Privacy**:
   - Default workflow is 100% local/offline; external VLM or 3D APIs are strictly opt-in.
   - Zero hardcoded API keys or tokens anywhere in code or tests (environment variables only).
   - Output `CharacterFitProfile` JSON stores only SHA-256 hashes of input images/meshes in
     `provenance`, never raw input image pixels or absolute user filesystem paths.
   - Compatible with `bs::synthetic_likeness_disclaimer()` (`src/core/invariants.h`).

---

## 8. Phased Implementation Roadmap

- **Phase 1 (Complete -- Current Deliverable)**:
  - Architectural spec (`docs/design/PHOTO_TO_MODEL_ARCHITECTURE.md`)
  - Header-only C++26 schema & Wendland-C2 RBF evaluator (`src/core/character_fit_profile.h`)
  - Complete runnable Python package (`tools/photo_to_model/`): offline PIL+NumPy CV backend,
    pluggable VLM adapter (Mock/Cache/Gemini/OpenAI-compat), 3D OBJ/PLY/GLB canonical fitter &
    4D Wendland-C2 RBF solver, inverse-variance Bayesian fusion, CLI pipeline, and automated
    offline unit/integration test suite.
- **Phase 2 (C++ Runtime Ingestion & Live Studio Integration)**:
  - Add lightweight C++26 JSON loader `load_character_fit_profile_json()` in `bs_core`.
  - Wire `--fit-profile <profile.json>` into `bs_studio_render` (`studio_render_cli.cpp` and
    `studio_render_scene.cpp`) to drive `FacialIdentityParams`, `HairBuildOptions`,
    `BodyGenome`, `HumanGenotype`, and `SurfaceResidualField` automatically prior to
    `adapt_internal_anatomy_to_skin_shell()`.
- **Phase 3 (Closed-Loop Photometric & Multi-View Refinement)**:
  - Couple `tools/dense_face_benchmark.py` (12x16 CIEDE2000 & relief-shading error map) and
    `tools/extract_hero_pigment_auto.py` (48x48 UV chromophore + ephelide map) as an optional
    second-pass render-and-compare refinement loop optimizing residual `dE00 < 3.0`.
- **Phase 4 (Interactive WebGL2 / Studio UI & Local Privacy Workflow)**:
  - Expose drag-and-drop adult photo/mesh fitting in the local studio UI with explicit adult
    consent confirmation, per-domain confidence sliders, and instant 3D anatomical inspection.
