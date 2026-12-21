# Body Simulator — Milestone Roadmap (Date-Free)

Milestones are gated by deliverables and verification criteria rather than calendar dates.

## Week 1 — Literature Engine & Architecture Foundation
- [x] Create `progressiveengine-org/body-simulator` repository (`AGPL-3.0-only`).
- [x] Enforce English-only policy (CI workflow + local git hooks + positive Latin allowlist validator allowing proper-name diacritics).
- [x] Establish `l10n/` isolation for future UI/tutorial translations.
- [x] Freeze Progressive Engine as git submodule; verify local C++26 native build.
- [x] Publish core architecture, adult-only invariant specification, edition separation (`CENSORED` vs `FULL`), and 10-domain literature taxonomy.
- [ ] Configure 30 TB Google Drive vault layout and multi-machine sync manifest.
- [ ] Run Tier 1 harvest across free APIs (Europe PMC, PubMed/PMC, NCBI Bookshelf, OpenAlex, arXiv, bioRxiv/medRxiv, Crossref/Unpaywall).
- [ ] Compile and maintain exhaustive `paywall_wishlist` (metadata, abstracts, authors, DOI/ISBN, priority) for user review/purchase.
- [ ] Empirically calibrate KoiCompute `deepseek-v4.1-flash-1214` limits (2 MiB body cap, stream concurrency, image caps, reasoning effort) and document workflow rules.
- [ ] Upgrade `antigravity-custom-models` with chunking/rate-limit/English-only post-filter safeguards for literature subagents.

## Week 2 — Configurable Parametric Skeleton
- [ ] Build osteology morphometric knowledge base from Phase 1 outputs (ANSUR II, TA2, anatomical literature).
- [ ] Define canonical `AnatomicalBodyParams` schema (age `18-95`, sex, population/race with white European default, stature, skeletal frame, regional fat/muscle, bone/variants).
- [ ] Implement procedural mesh/implicit generators for axial and appendicular skeleton with topological invariance tests (pelvic apertures, foramina, vertebral canal).
- [ ] Implement sex-specific dimorphism and aging presets (`18` to `95`).
- [ ] Render parameterized skeleton natively and via WebAssembly inside Progressive Engine with cross-section slicing.

## Week 3 — Articulation, Ligaments, Motion & First Soft-Tissue Layers
- [ ] Implement data-oriented multi-body scene registry (`BodyInstanceId` SoA, zero hard limit on body count, adaptive `LOD0/LOD1/LOD2+` crowd scaling).
- [ ] Implement anatomical joint hierarchy, pose presets (standing, supine, prone, sitting, lithotomy, custom), and live dynamic motion/actions (walking, dancing, athletics) with non-pausing runtime body reconfiguration.
- [ ] Implement Hill-type muscle activation, joint torque overlays, and coupled thermoregulation/sweating/flushing prototype.
- [ ] Prototype `pe_physics` foundations: XPBD constraints + hyperelastic tetrahedral FEM + Cosserat ligament/tendon rods, parametric gravity (`0g` microgravity test).
- [ ] Attach first soft-tissue envelopes around skeleton (subcutaneous fat, skin, muscle groups) driven by regional anthropometry.
- [ ] Implement skin indentation/pulling soft-tissue interaction and basic jiggle dynamics.

## Milestone 4 — Internal Organs, Vasculature, and Ontology Scaling
- [ ] Scale volumetric organ + vascular tree generation (heart, lungs, GI, liver, kidneys, pelvic reproductive organs gated by `BS_EDITION`).
- [ ] Integrate full ICD-11 adult pathology ontology + Bayesian age/sex/population prevalence generator.
- [ ] Implement anatomical variants and tag-based cross-section / cutaway viewer.
- [ ] Implement cranial, dental, gingival, vertebral, and dermatological parameter systems.

## Milestone 5 — FOSS Hair, Subsurface Scattering, and Microgravity SOTA Graphics
- [ ] Finalize `pe_hair` (Cosserat strand dynamics, guide/child LOD, Marschner/Chiang shading, deep-opacity/OIT).
- [ ] Implement multi-layer biological skin SSS and `pe_rhi_webgpu` compute backend.
- [ ] Verify hair/soft-tissue jiggle fidelity and 0-G behavior in browser WASM and native desktop.
- [ ] Implement physiological states (fever/cold, menstrual cycle, pregnancy/labor) and garment simulation (t-shirts, pants, skirts, underwear).

## Milestone 6 — Full Surgical Simulator, Ergonomic/Damage Prognosis & Hosted Access Control
- [ ] Dynamic incision, tearing, bleeding/fluid simulation, and layer-by-layer dissection tools.
- [ ] Universal tissue strength, mucus/barrier rheology, cyclic multi-year fatigue wear integrator (e.g. intervertebral disc wear from repetitive twisting/lifting), and least-harming ergonomic motion optimizer.
- [ ] Chemical/oxidative (`KMnO4`, caustic) and Henriques-Moritz thermal burn damage plus severe trauma / forensic biomechanics headroom.
- [ ] Hosted web service with verified 18+ student/researcher authentication for `FULL` edition; public `CENSORED` bundle demo.
- [ ] Account + browser cookie/IndexedDB preset persistence.
- [ ] Medical educator validation suite and performance budgets across desktop/mobile/web.
