# Body Simulator — Autonomous SOTA Progress Log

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
