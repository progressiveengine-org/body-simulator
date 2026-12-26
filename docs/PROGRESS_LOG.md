# Body Simulator — Autonomous SOTA Progress Log

## v111 — Stage 2: Parametric Head/Face SSM + FACS Action Units, Clean-Room Gullstrand Eyes & v110 Audit Fixes
- **High-Resolution Adult Craniofacial & FACS Surface Atlas (`BFAC0001`)** (`tools/face/build_face_atlas.py`, `src/anatomy/face_atlas.{h,cpp}`, `origin/ci-atlases:bodyparts3d/bs_face_atlas.bin.gz`):
  - Extracted the exact MakeHuman CC0 1.0 adult head/face/ears/eyelids/lips/neck topological complement of `BENV0002`, registered onto OpenSkeleton clinical CT `Head` cranium (De Greef 2006 non-penetration clearances), and subdivided 1-level Catmull-Clark -> `V=16,537`, `T=32,976`, `non_manifold=0`, `vermilion=1,292`, neck collar boundary match `mean=0.289 mm, max=0.765 mm` against `BENV0002`, plus 8 artist-painted FACS rig weight channels and 4 Stage-3 hair follicle masks (`scalp=4,087`, `brow`, `lash`, `beard`).
- **Stage 2 Craniofacial Identity, FACS Expression & Clean-Room Gullstrand Eyeball System** (`src/anatomy/face_head_system.{h,cpp}`):
  - Implemented 20 orthogonal `FacialIdentityParams` axes + 14 `FacialExpressionFacs` Action Units (`AU1/2/4/6/7/12L/12R/14/15/25/26`, independent L/R blink, gaze yaw/pitch) + curated facial identities & resting expressions for all **12 adult Baunatal key characters (ages 20-64)**.
  - Implemented 100% clean-room Gullstrand (1911) physical eyeballs (`Eyes_GullstrandGlobes`: convex corneal dome `R=7.8 mm`, recessed iris radial mapping, sclera with upper-lid AO, medial `Caruncula lacrimalis`, and wet lower-lid lacrimal tear meniscus) + runtime 0.00 mm neck-collar weld onto live `Skin_IntegumentTorso` across arbitrary Body Fat % and SMMI.
- **Clean-Room Physical Optical Eye & Craniofacial PBR Shaders** (`src/render/osteology_studio_pbr.cpp`, `tools/osteology_viewer/index.html` `?v=111`):
  - Added `uIrisColor`, `uIrisParams`, `uFaceMarks` uniforms across both native GLES 3.2 and WebGL2 shaders: Snell corneal refraction (`IOR=1.376`), corneal refractive caustics, Fuchs crypts, collarette, limbal ring, live pupil dilation, clinical scleral icterus (jaundice), melanin-calibrated vermilion lips with cyanosis tint, facial T-zone sebum, malar blush, nose freckles, signature character scars (Maxim brow scar, Nico cheek burn), and dynamic age + FACS forehead/glabellar/crow's-feet/nasolabial micro-wrinkles.
- **6 Visual Fixes from 1:1 `v110` Audit** (`src/anatomy/adipose_fascia_system.cpp`, `src/anatomy/skin_system.cpp`, `src/core/body_params.h`, shaders):
  - Replaced negative-Taubin star puckering with pure-positive organic smoothing on `pts_sat` & `s_fas` + smoothed skin extrusion normals (eliminating male nipple star puckers, axilla/clavicle/scapula ridges, and sternal SAT specks).
  - Height-invariant areolar alignment (`y / uHeadCenter.y`, locking male & female areolae dead-center onto geometric nipple stars across all adult statures), matte-velvet dry torso specular, richer multi-scale MC1R freckles, cleanly tucked neutral baseline female labia minora (`-1.5 mm` default; `--labia-minora` biodiversity preserved), and clean suppression of yellow `Adipose_FacialPads` & legacy eyeballs underneath `Skin_HeadFace`.
- **Verification & Tooling**: Added `tests/face_head_test.cpp` (31st CTest suite across `FULL` + `CENSORED`), `--face`/`--expression`/`--gaze-yaw`/`--gaze-pitch`/`--blink`/`--pupil` CLI flags in `bs_studio_render`, `Skin_HeadFace` + `Eyes_GullstrandGlobes` export in `bs_osteology_exporter` (`morph=1, rig=1`), and 4-sheet (16-shot) `v111` Mesa EGL portrait & fix-verification audit suite.

## v110 — Stage 1: HumanGenotype (HIrisPlex-S + 12 Adult Baunatal Presets) + Phase 6B Biological Skin SSS + Mons Pubis Elevation
- **Mechanistic Adult HumanGenotype Engine** (`src/core/human_genotype.{h,cpp}`):
  - Implemented 17 diploid SNP loci (`0/1/2` effect alleles) covering the HIrisPlex-S pigmentation panel (`HERC2/OCA2 rs12913832`, `SLC24A5 rs1426654`, `SLC45A2 rs16891982`, `MC1R rs1805007/rs1805008`, `IRF4 rs12203592`, `KITLG rs12821256`, `TYR rs1042602`, `OCA2 rs1800407`, `SLC24A4 rs12896399`), follicular/structural loci (`EDAR V370A rs3827760`, `TCHH rs11803731`, `PRSS53 rs17646946`, `PAX3 rs4864809`), and musculoskeletal/metabolic loci (`ACTN3 R577X rs1815739`, `FTO rs9939609`, `ADH1B rs1229984`), plus Y-DNA / mtDNA haplogroups and polygenic z-scores.
  - Mechanistically derives clinical Del Bino & Bernerd (2013) ITA deg & Fitzpatrick I-VI phototypes, Beer-Lambert epidermal/dermal chromophores, wavelength-dependent RGB SSS scattering radii (R > G > B), iris stromal melanin/color, hair curl/diameter/IRF4-accelerated aging graying, and androgenic beard density.
  - Added 18 curated strictly-adult presets: canonical 23y female baseline, all **12 adult Baunatal Union key characters (ages 20-64)**, and Fitzpatrick Type I-VI diversity benchmarks.
- **Phase 6B Biological Skin Physiology & Substrate-Conformal Integument** (`src/physiology/skin_physiology.{h,cpp}`, `src/anatomy/skin_system.{h,cpp}`, `src/anatomy/adipose_fascia_system.cpp`):
  - Implemented 18-site Lee & Hwang (2002) regional epidermis + dermis thickness model with Shuster (1975) adult aging dermal collagen/elastin thinning, Du Bois BSA, sebum/TEWL kinetics, and live clinical chromophore coupling to `SystemicDiseaseOutput` (anemia pallor, cirrhosis hyperbilirubinemia jaundice, COPD/PE hypoxemic cyanosis, sepsis/exertion flushing).
  - Synthesized seamless, pickable, `morph=1, rig=1` biological skin layers (`Skin_IntegumentTorso`, `Skin_IntegumentLimbs`, plus `FULL`-only `Skin_IntegumentPerineal`) directly over live SAT with unified boundary normals and strict non-penetration dermal clearance (`>= 0.5 mm`, `0` NaN/Inf).
  - Corrected adult female suprapubic **mons pubis** peak elevation in `adipose_fascia_system.cpp` (`y_rel` raised from `0.068 m` to `0.098 m`, ~6 cm cleanly superior to the anterior labial commissure over the anterior-superior pubic symphysis).
- **Multi-Layer Biological Skin SSS Shaders, Studio CLI & WebGL2 Genotype Panel** (`src/render/osteology_studio_pbr.cpp`, `tools/native_studio_render/bs_studio_render.cpp`, `tools/osteology_viewer/bs_osteology_exporter.cpp`, `tools/osteology_viewer/index.html` `?v=110`):
  - Upgraded `HumanSkin` (`41u`) in both native GLES 3.2 and WebGL2 shaders with Beer-Lambert Fitzpatrick I-VI optics, MC1R/IRF4 ephelides freckles, subtle sex/melanin-calibrated areolar shift, anti-aliased Langer rhombic micro-lines, pilosebaceous micro-pores, age-elastosis crepe, dual-lobe keratin + sebum/sweat specular, vellus peach-fuzz sheen, and wavelength-dependent RGB pre-integrated skin SSS.
  - Added `--skin`, `--character`, `--melanin`, `--freckles`, `--jaundice`, `--cyanosis`, `--hb` flags to `bs_studio_render`, exported Phase 6B skin layers in `bs_osteology_exporter`, and added the interactive **Genotype** tab + `Skin` toolbar toggle (`showSkin: false`, `showFascia: false`, `showAdipose: false` defaults preserved) in WebGL2 viewer with live coupling to the 30-disease `Conditions` tab.
  - Added `tests/genotype_skin_test.cpp` (30th CTest suite across FULL + CENSORED) and 3-sheet `v110` CI Mesa EGL visual audit suite.

## v109 — Disease Engine v2 (30 Adult ICD-11 Conditions) + Viewer Conditions Panel + Parallel WebGL2 Shader Compile
- **Systemic Disease Engine v2** (`src/physiology/systemic_disease_engine.{h,cpp}`, `tests/systemic_disease_test.cpp`):
  - Expanded adult disease catalog from 18 to **30 ICD-11 coded conditions** (stack capacity raised to 16 simultaneous conditions, strict adult age range 18-95 years, exact neutral-at-zero invariance).
  - Added 12 high-impact conditions with cross-organ physiological couplings and clinical guideline staging:
    - Ischemic Stroke / TIA (`8B11`, NIHSS, cerebral perfusion, +2 CHA2DS2-VASc)
    - Pulmonary Embolism / DVT (`BB00`, D-dimer, acute mPAP/RV strain, hypoxemia)
    - Inflammatory Bowel Disease (`DD70`, fecal calprotectin, CRP, hypoalbuminemia, reactive thrombocytosis)
    - Chronic Pancreatitis (`DC32`, fecal elastase-1 exocrine insufficiency, type 3c hyperglycemia)
    - Systemic Sepsis (`1G40`, Sepsis-3 6-organ SOFA 0-24, qSOFA 0-3, lactate, procalcitonin, septic AKI & coagulopathy)
    - Vitamin B12 / Folate Deficiency Anemia (`3A01`, macrocytic MCV >100 fL vs microcytic IDA <80 fL)
    - CKD-Mineral & Bone Disorder (`GB61.Z`, hyperphosphatemia, hypocalcemia, secondary hyperparathyroidism, BMD coupling)
    - Systemic Osteoporosis (`FB83.1`, WHO DEXA T-score, 10-year FRAX major fracture risk)
    - Parkinson's Disease (`8A00`, Hoehn & Yahr 1-5, MDS-UPDRS motor, striatal dopamine reserve)
    - Alzheimer's Disease & Dementia (`8A20`, MMSE, CDR 0-3, 3D hippocampal volume morph driver)
    - Rheumatoid Arthritis (`FA20`, DAS28-CRP, ESR/CRP, chronic-disease anemia & bone loss)
    - Obstructive Sleep Apnea (`7A41`, AASM AHI grade 1-3, nocturnal SpO2 nadir, secondary hypertension & erythrocytosis)
- **WebGL2 Viewer Startup Fix & Conditions UI** (`tools/osteology_viewer/index.html`, `?v=109`):
  - Diagnosed 22-second "0% / Elapsed 00:00 / Pending" freeze via live Chrome inspection: top-level synchronous `gl.compileShader`/`gl.linkProgram` of the 91 KB PBR fragment shader blocked the main thread before `init()` or any `fetch()` could execute.
  - Migrated all 11 WebGL2 programs to non-blocking `KHR_parallel_shader_compile`: metadata + 27 MiB BSZ download now start at `t=0 ms` with live 60 FPS ticker while shaders compile concurrently on GPU background worker threads.
  - Added interactive **Conditions** tab exposing all 30 adult ICD-11 diseases with category filters, severity sliders, deterministic adult multimorbidity sampler, and live guideline staging readout. Preserved `showFascia: false` and `showAdipose: false` defaults.

## v108 -> v108f — Adult Phenotype Biodiversity & Phase 6A Visual/Topological Polish
- Implemented `BodyPhenotypeParams` (18 clinical fields) across somatotype, mammary morphometry, and FULL-edition external perineal anatomy (`Adipose_PerinealGenital`, `FMA20462`), strictly gated behind `BS_EDITION_FULL` with exact `morph=1, rig=1` invariance.
- Eliminated float32 `pow(sin/cos)` NaN edges (0 outliers in live BSZ), 190 cross-leg joint webbing triangles (`cross_leg_tris == 0`), posterior lumbar swallowtail caustics (`posterior_lumbar_caustics == 0`), and 8.3 cm female crotch probe drift.
