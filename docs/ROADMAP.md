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

## Week 2 — Configurable Parametric Skeleton (Current Active Phase — Polish Before Phase 3)
- [x] Build osteology morphometric knowledge base from Phase 1 outputs (ANSUR II, OpenSkeleton 102-adult CT, OpenEar 125 um ossicles, TA2, PubMed morphometry).
- [x] Define canonical `BodyGenome` schema (age `18-95`, sex, population/ancestry with 23y 1.74m blue-eyed Northern European female baseline, footwear rules, skeletal pathologies).
- [x] Implement C++26 CT SSM + procedural mesh/implicit generators for all 206 bones + 32 teeth + 6 middle-ear ossicles + 22 separable skull bones + endosteal medullary canals with topological invariance tests.
- [x] Implement sex-specific dimorphism, age-dependent pubic symphysis/costal ossification (`18-95`), interactive RNEA load solver + ergonomic posture optimizer, 2027-2100 demographic projections, and adult skeletal pathologies (Osteosarcoma, Multiple Myeloma, Osteoporosis, Scoliosis, Ankylosing Spondylitis, OA, Paget's, and Dental Caries ICDAS 1-6).
- [x] Implement multi-scale Phase 2 micro-osteology: `125 um` OpenEar Petrous Temporal Pyramid + Endocranial Skull Base (`25+` canals/foramina/sinuses), high-res multi-layer Molar Caries (`FDI 46`), Proximal Femur Wolff's Law trabeculae & Ward's Triangle (Singh Index + nutrient foramen), and Cervical/Lumbar/Sacral/Mandibular neurovascular canals.
- [ ] Complete remaining Phase 2 polish: full C++26 clinical morphometry audit and native/WebGPU Progressive Engine integration.

## Week 3 — Articulation, Ligaments, Nervous System Foundations & First Soft-Tissue Layers
- [ ] Implement data-oriented multi-body scene registry (`BodyInstanceId` SoA, zero hard limit on body count, adaptive `LOD0/LOD1/LOD2+` crowd scaling).
- [ ] Implement full multi-segment anatomical articulation, soft-tissue-coupled kinematics, and live dynamic actions with non-pausing runtime body reconfiguration.
- [ ] Implement `NeuroElectrophysiologyEngine` foundations: peripheral nerve trunks, dermatomes/myotomes, myelinated axon conduction velocities (`A-alpha/beta/delta/B/C`), Nodes of Ranvier, Hodgkin-Huxley ion channels, and demyelination/neurotoxin conduction-block solver.
- [ ] Implement `SomatosensoryHedonicEngine` foundations: multi-modal nociception (distinct sharp `A-delta`, burning/aching `C`, visceral, ischemic, inflammatory, neuropathic, and referred pain channels), spatially resolved **local pleasure / hedonic valence scale** (`C-tactile` + erogenous/tactile/thermal comfort), and fingertip mechanoreceptor/proprioceptive arrays.
- [ ] Implement Hill-type muscle activation, joint torque overlays, and coupled thermoregulation/sweating/flushing prototype.
- [ ] Prototype `pe_physics` foundations: XPBD constraints + hyperelastic tetrahedral FEM + Cosserat ligament/tendon rods, parametric gravity (`0g` microgravity test).
- [ ] Attach first soft-tissue envelopes around skeleton (subcutaneous fat, skin, muscle groups) driven by regional anthropometry.
- [ ] Implement skin indentation/pulling soft-tissue interaction and basic jiggle dynamics.

## Milestone 4 — Internal Organs, Visceral Microstructure & Ontology Scaling (8-Wave SOTA Plan)
Every major organ system receives its own dedicated geometry, internal microstructure, physiological solver, and multi-angle PBR + cutaway visual audit in strict anatomical dependency order:
- [ ] **Wave 4.1 — Cranial Cavity, CNS & Sense Organs**: `Brain` (lobes, gyri/sulci, ventricles, corpus callosum), `Cerebellum`, `Brainstem`, `SpinalCord` (inside vertebral canal) + meninges (`Dura/Arachnoid/Pia`) + `Eyeball` (6 extraocular muscles + optic nerve) + middle/inner ear linked to our `125 um` ossicles.
- [ ] **Wave 4.2 — Cardiothoracic Complex**: `Larynx` / `Trachea` / `Bronchial Tree`, 4-chamber `Heart` + valves + pericardium (cardiac cycle beat), `Lungs` (3 right / 2 left lobes + pleura sculpted to heart cardiac notch & diaphragm dome), and age-involuting `Thymus`.
- [ ] **Wave 4.3 — Oral & Cervical Viscera**: `LinguaHydrostatModel` (constant-volume 3D muscular hydrostat tongue: 4 intrinsic + 4 extrinsic muscle fiber fields anchored to `Mandible`/`Hyoid`/`Temporal`, `CN V3/VII/IX/X/XII`, papillae/saliva, speech & dental-contact bite safety), soft palate/tonsils, 3 pairs of salivary glands, `Thyroid`/`Parathyroids`, `Pharynx`/`Esophagus`.
- [ ] **Wave 4.4 — Retroperitoneum (Fixed Posterior Anchors)**: `Kidneys` (cortex/medulla/pyramids/calyces/pelvis) + `Adrenal glands` + `Ureters` anchored flush on `Psoas`/`Quadratus lumborum`, `Pancreas` (head/body/tail + duct) nested inside the C-loop of `Duodenum`.
- [ ] **Wave 4.5 — Upper Abdominal Viscera**: `Liver` (8 Couinaud segments, falciform ligament, portal triad) + `Gallbladder`/biliary tree, `Spleen` (tucked beneath ribs 9-11), and dynamic-fill `Stomach` (fundus/body/antrum/pylorus/rugae).
- [ ] **Wave 4.6 — Intestinal Tract & Mesentery**: `Colon` frame (cecum + `Appendix`, ascending/transverse/descending/sigmoid/rectum with haustra & taeniae coli), coiled `Small Intestine` (`Jejunum`/`Ileum`), `Mesentery`, and `Greater Omentum`.
- [ ] **Wave 4.7 — Pelvic Viscera (Seated on Clinical `Levator Ani` Pelvic Floor)**: `Urinary Bladder` (dynamic fill volume) + `Urethra`, and sex-dimorphic internal/external reproductive organs strictly gated by `BS_EDITION` (`FULL` vs `CENSORED`).
- [ ] **Wave 4.8 — Hilum Vascular/Neural/Lymphatic Ports & Automotive Crash Trauma**: Standardized `Hilum` connection ports on every organ for Phase 5 arterial/venous/nervous/lymphatic tree routing + `TraumaSurvivalEngine` organ-level `AIS/NISS` & survival scoring for `DriveSim`.
- [x] **Systemic Disease Engine v2** (`systemic_disease_engine`): composable stack of 30 adult ICD-11 conditions (adding Stroke/TIA, PE/DVT, IBD, Chronic Pancreatitis, Sepsis-3 SOFA/qSOFA, B12/Folate macrocytic anemia, CKD-MBD, Systemic Osteoporosis, Parkinson's, Alzheimer's, Rheumatoid Arthritis, OSA) with guideline staging, cross-organ interactions, deterministic multimorbidity sampler, and live WebGL2 viewer `Conditions` panel + non-blocking `KHR_parallel_shader_compile`.
- [ ] Integrate full ICD-11 adult pathology ontology + Bayesian age/sex/population prevalence generator, including **Gouty Arthritis** (`ICD-11 FA25`, MSU crystal synovial tophi & overhanging-edge erosions) and **Intervertebral Disc Herniation** (`ICD-11 FA80.4`, FEM annulus tearing, nucleus pulposus extrusion & nerve-root radiculopathy).
- [ ] Implement anatomical variants and tag-based cross-section / cutaway viewer.
- [ ] Implement cranial, dental, gingival, vertebral, and dermatological parameter systems.

## Milestone 5 — HumanGenotype, Photorealistic Characters (12 Adult Baunatal Presets), FOSS Hair & SOTA Rendering
- [x] **Stage 1 (`v110`) — `HumanGenotype` + Phase 6B Biological Skin & Multi-Layer SSS**: 17 diploid HIrisPlex-S/morphology SNPs + haplogroups + 12 adult Baunatal presets (ages 20-64) + Fitzpatrick I-VI benchmarks, 18-site Lee & Hwang skin physiology coupled to `SystemicDiseaseEngine` (jaundice/pallor/cyanosis/flushing), seamless `morph=1, rig=1` biological skin integument (`Skin_IntegumentTorso/Limbs`), elevated suprapubic `mons pubis` peak, Beer-Lambert RGB pre-integrated skin SSS shader, and live WebGL2 `Genotype` tab.
- [ ] **Stage 2 (`v111`) — Parametric Photorealistic Head, Face (SSM + FACS) & Eyes**: high-res seamless craniofacial soft-tissue manifold anchored to the 22-bone cranium & De Greef CT thickness tables, age 20-64 facial identity & expression FACS Action Units, freckles/scars, and physically refracting corneal/iris eyes with wet tear meniscus & eyelids.
- [ ] **Stage 3 (`v112`) — FOSS Strand Hair, Eyebrows, Eyelashes, Stubble & Beards (`pe_hair`)**: Cosserat guide/child strands, Marschner/Chiang shading, IRF4-coupled age graying, and 12 adult cast hairstyles.
- [ ] **Stage 4 (`v113`) — Fleshy Articulated Hands/Feet, Layered Garment Cloth (`XPBD`) & Props**: natural soft-tissue hand contact, fingernails, woven garment materials & accessories.
- [ ] **Stage 5 (`v114`) — Studio/Cinematic IBL + Area Lights + Offline Path-Tracer & 1:1 Cast Verification**: HDRI/area-light lighting, GTAO/traced contact shadows, ACES filmic camera, `pe_rhi_webgpu`, and side-by-side 1:1 visual audits against all 12 adult character references.
- [ ] Verify hair/soft-tissue jiggle fidelity and 0-G behavior in browser WASM and native desktop.
- [ ] Implement physiological states (fever/cold, menstrual cycle, pregnancy/labor) and garment simulation (t-shirts, pants, skirts, underwear).

## Milestone 6 — Full Surgical Simulator, Ergonomic/Damage Prognosis & Hosted Access Control
- [ ] Dynamic incision, tearing, bleeding/fluid simulation, and layer-by-layer dissection tools.
- [ ] Universal tissue strength, mucus/barrier rheology, cyclic multi-year fatigue wear integrator (e.g. intervertebral disc wear from repetitive twisting/lifting), and least-harming ergonomic motion optimizer.
- [ ] Chemical/oxidative (`KMnO4`, caustic) and Henriques-Moritz thermal burn damage plus severe trauma / forensic biomechanics headroom.
- [ ] Implement `TraumaSurvivalEngine`: real-time AIS/ISS/NISS, automotive crash-test criteria (`HIC`, `BrIC`, `Nij`, thoracic `V*C`), and physiological time-dependent rescue/survival probability curves (`No Aid`, `First Aid`, `EMS Golden Hour`, `Level I Trauma`, `0-G Spaceflight`) for virtual crash tests (`DriveSim` integration).
- [ ] Hosted web service with verified 18+ student/researcher authentication for `FULL` edition; public `CENSORED` bundle demo.
- [ ] Account + browser cookie/IndexedDB preset persistence.
- [ ] Medical educator validation suite and performance budgets across desktop/mobile/web.
