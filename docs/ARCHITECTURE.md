# Body Simulator — System Architecture

## 1. Vision and Scope

Body Simulator is an open-source (`AGPL-3.0-only`) physics-based 3D simulator of the **adult human body** (ages **18-95**, sexes: **male** and **female**, all human populations with a default healthy white European phenotype: Finnish, Estonian, Irish, Norwegian). It builds on **[Progressive Engine](https://github.com/progressiveengine-org/progressive-engine)** (C++26, native + WebAssembly/WebGL2).

### Primary Applications
1. **Anatomical education** for medical students (arbitrary poses, live motion, cross-sections, tissue layers, physiological conditions).
2. **Full-scope surgical simulation** on adult humans (arbitrary cuts, organ/vascular/anatomical variants, pathology).
3. **Space-medicine biomechanics** (zero-gravity fluid/tissue/ligament dynamics).
4. **Dynamic musculoskeletal, ergonomic, and multi-body performance analysis** (unbounded number of simultaneous bodies — from a single surgical subject to a full crowd dancing in a club, exercising, or interacting — with live parameter reconfiguration without pausing motion, plus real-time muscle activation, joint torque, metabolic heat, hyperemia/flushing, and sweating overlays).
5. **Occupational ergonomics, long-horizon fatigue wear & optimal movement synthesis** (predicting multi-year intervertebral disc, cartilage, tendon, and joint wear from repetitive tasks — e.g. twisting while transferring boxes between conveyors — plus trajectory optimizers that compute the least-harming human motion).
6. **Traumatology, toxicology/chemical-thermal injury & forensic biomechanics** (universal strength/failure properties for every tissue down to mucosa and mucus barrier films, acute severe trauma/fracture/laceration, thermal Arrhenius burns, and chemical/oxidative injury such as potassium permanganate `KMnO4` exposure).

### Hard Product Invariants
- **Adults Only (`18-95`)**: No pediatric bodies or generation tools exist in any edition.
- **Unbounded Multi-Body Scene Architecture**: Zero singleton body state. Every simulated human is an independent `BodyInstanceId` in a data-oriented / SoA registry, scaling seamlessly from 1 hero body to crowds of dozens or hundreds of simultaneously animated, live-reconfigurable bodies via adaptive simulation/rendering LOD.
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
| `pe_gi` *(new, QuasiRay-derived MIT->AGPL)* | Hybrid raster-visibility + WGSL compute BVH ray tracing, mesh-bound Gaussian Surfel GI cache, photon-splatted caustics, SVGF temporal/spatial denoiser & TSR upscaling — upgraded in C++26 with TLAS/BLAS GPU refit & barycentric surfels for deforming bodies/crowds | Additive on `pe_rhi_webgpu`; benefits DriveSim & Body Simulator alike |
| `pe_physics` *(new)* | Stiff-body + joints, XPBD soft solids, hyperelastic FEM, Cosserat rod strands, cloth, parametric gravity `g` (native `0-G`) | Additive, reusable for vehicles/fluid/hair |
| `pe_hair` *(new, FOSS)* | Strand-based hair simulation (Cosserat rods + guide/child LOD + Marschner/Chiang dual-scattering shading + deep-opacity/OIT), targeting superior fidelity to HairWorks | Additive |
| `pe_subsurface` *(new)* | Multi-layer biological SSS (epidermis/dermis/subcutaneous), true 3D volumetric transillumination (bone/vessel internal shadowing), micro-normal skin | Additive PBR & `pe_gi` extensions |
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

### 3.4 Pathology, Dynamic Motion & Physiological States
- **Dynamic Actions, Performances & Live Reconfiguration**:
  - Arbitrary animation/physics-driven motion (walking, running, dancing, athletics, obstetric labor, zero-G tumbling, custom IK/FK or mocap/procedural controllers).
  - Decoupled **Morphometric Synthesis** (async `ThreadPool` rebuild of rest-pose landmarks, bone proportions, tissue volumes) and **Dynamic Kinematic/Physics State** so any body in a moving crowd can be reconfigured live without stopping motion.
  - **Multi-Tier Adaptive LOD**:
    - `LOD0` (Hero/Close-up/Surgical): full 206-bone procedural skeleton, tetrahedral hyperelastic soft tissues, Cosserat ligaments/vessels, strand hair, micro-sweat droplets, multi-layer SSS.
    - `LOD1` (Mid-field Active): articulated skeleton, muscle-activation & jiggle soft-tissue proxies, live sweating/flushing shader response, guide-strand hair.
    - `LOD2+` (Dense Crowd): GPU-instanced / compute-batched parametric bodies with real-time muscle-load heatmaps, sweating/flushing uniforms, and instant zero-pop promotion to `LOD0` when inspected.
- **Musculoskeletal Activation, Thermoregulation & Exertion Coupling**:
  - Hill-type musculotendinous force/activation & joint torque solver (inspect which muscles and joints bear load in real time during any movement).
  - Coupled metabolic heat generation, multi-node thermoregulation (Fiala/Stolwijk), dermal vasodilation/flushing (dynamic `f_blood` in skin SSS), respiratory/cardiac rate elevation, and regional eccrine/apocrine **sweating** (skin wetness roughness/specular modulation + dynamic sweat droplets/streaks).
- **Adult Pathology & Biological States**:
  - Extensible disease graph derived from ICD-11 + adult epidemiology (age/sex/race-conditioned Bayesian priors, e.g., uterine prolapse in elderly women, osteoarthritis, varicose veins, atherosclerosis).
  - Dynamic physiological states: common cold/fever, menstrual cycle phases, pregnancy and labor/delivery mechanics for teaching obstetrics/gynecology, wound healing/surgical states.

### 3.5 Universal Tissue Strength, Fatigue Wear, Chemical/Thermal Injury & Forensic Headroom
Every biological material in Body Simulator — cortical/trabecular bone, intervertebral discs (annulus fibrosus + nucleus pulposus), articular cartilage, ligaments, tendons, muscle, skin layers, mucosa, vessels, organs, and even surface **mucus/sebum/tear barrier films** — carries an explicit **Strength, Rheology & Damage State Vector**:

1. **Mechanical Failure & Severe Trauma (Traumatology / Forensics)**:
   - Fracture toughness (`G_c`), ultimate tensile/compressive/shear stress, yield strain, anisotropic tearing/delamination, and blunt/crush/penetrating/ballistic injury tolerance hooks (mapped to AIS / forensic biomechanics standards).
   - Biological fluids and mucus films use non-Newtonian shear-thinning / yield-stress rheology and thickness depletion before exposing underlying epithelium.
2. **Cyclic Fatigue, Wear & Multi-Year Ergonomic Prognosis**:
   - Biphasic/poroelastic disc and cartilage stress-strain tensors extracted over representative motion cycles feed a **cycle-jump continuum damage integrator** (Miner's rule / S-N fatigue + biological healing/remodeling rate vs age `18-95`).
   - Enables direct quantitative answers such as: *"How many years until L4-L5 / L5-S1 disc degeneration or annular herniation occurs for a worker twisting boxes between two conveyors at rate N/hour?"*
3. **Least-Harming Ergonomic Motion Optimizer**:
   - Trajectory optimization / inverse-dynamics controller minimizing cumulative multi-tissue damage (lumbar compression + torsional shear, shoulder rotator-cuff tension, knee/hip cartilage contact stress, carpal load) to synthesize and visualize the least harmful movement strategy for any physical task.
4. **Chemical, Oxidative & Thermal Tissue Damage**:
   - **Chemical/Contact Injury**: Surface diffusion + barrier depletion + reactive necrosis model parameterized by reagent properties (concentration, pH, redox oxidation potential — e.g. potassium permanganate `KMnO4` depleting protective mucus, oxidizing epidermis/mucosa, depositing dark `MnO2` staining, and driving coagulative necrosis depth over exposure time).
   - **Thermal Injury**: Henriques-Moritz Arrhenius burn integral for heat/cold exposure across 1st-4th degree burn depths, edema, blistering, and scarring.

### 3.6 External & Internal Biological Fluids and Trans-Orifice Ingress/Egress FSI
Progressive Engine already provides ping-pong fullscreen PDE passes, `copyColorDepth`, refraction, and meniscus post-pass foundations. Body Simulator extends these into a universal `pe_fluids` + `bs_fluids` layer covering **internal compartments, bidirectional fluid ingress/egress through natural orifices or surgical/traumatic breaches, collapsible ducts, soft-tissue wetting, and external free-surface jets/splashing**:

1. **Non-Newtonian Biological Rheology & Optical/Chemical Properties**:
   - **Blood**: Shear-thinning Carreau-Yasuda / Casson viscosity (hematocrit- and temperature-dependent), Fahraeus-Lindqvist effect in microvessels, arterial/venous pulsatile pressure, surgical hemorrhage jet/pooling, and coagulation/clotting transition.
   - **Mucus, Saliva, Tears, Sebum, Synovial, Urine, Amniotic & Serous Fluids**: Parameterized by density, dynamic/viscoelastic shear-thinning viscosity, surface tension (`gamma`), tissue wetting contact angle (`theta_c`), Beer-Lambert spectral absorption, temperature, pH, and solute/chemical reactivity (coupled directly to Section 3.5 barrier/damage dynamics).
   - **Sweat & Exudates**: Thin-film skin wetness + gravity/0-G droplet & rivulet transport over deforming skin meshes coupled to thermoregulation and evaporative cooling.

2. **Four-Regime Bidirectional Trans-Orifice / Trans-Barrier FSI Architecture**:
   Applies uniformly to all fluid entry and exit phenomena (physiological filling and voiding, obstetrics/parturition, surgical bleeding/irrigation/suction, catheterization/infusion, trauma, airway/GI transport):
   - **Regime A — Deformable Fluid-Filled Reservoirs (0D/3D Compliant Cavities)**:
     - Hollow organs and cavities combine passive hyperelastic wall stiffness (Ogden/Holzapfel) with active smooth/striated muscular contractility and pathological remodeling (inflammation, edema, fibrosis).
     - Internal pressure `P_res(V, t)` is derived from fluid volume conservation plus gravitational head (`rho * g * h`), making reservoir mechanics inherently sensitive to posture (standing, seated, supine, lithotomy) and microgravity (`0-G`).
   - **Regime B — Collapsible Compliant Ducts, Lumens & Sphincters (1D/3D Reduced-Order FSI)**:
     - Internal passages, ducts, vessels, and wound tracks are modeled as collapsible elastic tubes governed by a transmural-pressure tube law (`P_tm = P_fluid - P_ext`), active sphincter tone, external organ/pelvic-floor compression, and spatially varying mucosal edema or stricture.
     - Unsteady 1D mass/momentum conservation with Poiseuille/Darcy-Weisbach wall friction and Reynolds turbulence transition (`Re`) — upgradable to local 3D SPH/MLS-MPM when inspecting internal vortices — captures how subtle lumen narrowing or mucosal inflammation alters pressure drops, peak flow rate, turbulence, and residual volume.
     - Bidirectional pressure gradients (`Delta P`) and external boundary sources/sinks natively support both **egress** and **ingress** (e.g., irrigation, infusion, suction, aspiration) using the exact same solver.
   - **Regime C — Flux-Conserving Orifice & Incision Boundary Portals**:
     - Every anatomical orifice, ostium, meatus, or dynamically generated surgical/traumatic breach carries a portal anchored to the deforming local tissue mesh/SDF.
     - At each substep, the portal computes the instantaneous deformed 3D aperture contour (including edema, asymmetry, or tissue stretch) and transfers exact mass flux (`dot_m`), cross-sectional velocity profile, turbulence intensity, and fluid state across the internal-to-external boundary (emitting free-surface particles/jets on egress or absorbing incoming external fluid on ingress).
     - Exit contour geometry naturally drives Weber/Rayleigh-Plateau jet instability, stream deflection, splitting, or dripping without scripted animations.
   - **Regime D — External Free-Surface Jets, Two-Way Soft-Tissue Contact, Coanda Wetting & Splash**:
     - **Free-Surface Solver**: GPU compute PBF / IISPH / MLS-MPM (`pe_rhi_webgpu`, with GLES3/WebGL2 fallback) resolving coherent jets, surface-tension cohesion, air drag, droplet breakup, splashing, and two-way momentum exchange with adjacent deformable soft tissues and hair strands.
     - **Wetting, Coanda Attachment & Thin-Film Coupling**: Particles contacting skin, mucosa, or anatomical folds below a Weber/adhesion threshold transition smoothly into a surface thin-film lubrication PDE (modeling Coanda attachment along curved surfaces, capillary wicking into creases/hair, wet-surface roughness modulation, and re-detachment into falling droplets when gravity/inertia overcomes surface tension).
     - **Rendering**: Screen-space narrow-range bilateral depth smoothing, Beer-Lambert thickness absorption, `copyColorDepth` refraction, Fresnel reflections, meniscus post-pass, and dynamic wet-tissue PBR modulation.

3. **Internal Compartments & Microgravity Coupling**:
   - Coupled 0D/1D Windkessel vascular network + poroelastic Darcy interstitial/lymphatic flow (Starling filtration, edema, cephalad fluid shift in `0-G`), plus cerebrospinal (CSF), pleural, pericardial, peritoneal, urinary, and obstetric (amniotic) compartments.

### 3.7 Systemic Molecular/ECM & Metabolic Coupling (Connective Tissue Dysplasias & Extreme Dystrophy)
To simulate systemic conditions mechanistically rather than with ad-hoc visual morphs, every body carries two systemic tissue-property fields coupled across all anatomical layers:

1. **Extracellular Matrix (`ECMMaterialProfile`) for Connective Tissue Dysplasias**:
   - Continuous modifiers for Collagen I / III / V, Fibrillin-1, Elastin, and enzymatic cross-linking propagate automatically into continuum material laws across the entire body (supporting Marfan syndrome, Ehlers-Danlos syndromes, Osteogenesis Imperfecta, Loeys-Dietz, and age-related elastosis):
     - **Ligaments & Joint Capsules**: Reduced stiffness and extended slack thresholds -> joint hypermobility (Beighton spectrum), subluxation/dislocation risk, and pelvic organ prolapse.
     - **Skin & Fascia**: Lower HGO fiber stiffening (`k_2`) and fracture toughness (`G_c`) -> dermal hyperextensibility, fragility, easy bruising, and atrophic scarring.
     - **Vasculature & Valves**: Weakened arterial media elastin/collagen III -> aortic/vascular dilatation, aneurysm formation, and dissection/rupture under Windkessel systolic pressure (Section 3.6).
     - **Skeleton**: Morphometric proportions (e.g., arachnodactyly, pectus deformity, scoliosis) and reduced cortical bone fracture toughness (Section 3.5).
2. **Systemic Metabolic/Catabolic Profile & Non-Collapse Skin-Over-Bone Contact (Extreme Dystrophy / Cachexia / Sarcopenia)**:
   - **Minimum-Thickness Dermal/Fascial Barrier + Unilateral Bone-SDF Contact**: When subcutaneous adipose and muscle volumes drop toward extreme cachexia (`< 1-3 mm` soft-tissue cover), unilateral IPC/XPBD contact barriers between the dermal shell and procedural bone SDF guarantee realistic skin draping, hollowing (buccal/orbital/temporal fat pads, supraclavicular/intercostal/iliac prominences), and skin folding with **zero bone poke-through or tetrahedral inversion**.
   - **Multi-Organ Catabolic Coupling**: Links severe caloric/protein depletion across skeletal muscle fiber atrophy, visceral organ mass reduction, cortical osteopenia, skin thinning/xerosis/lanugo, impaired thermoregulation, and hypoalbuminemic drops in plasma oncotic pressure (`pi_c`, triggering Starling interstitial edema/ascites in Section 3.6).

### 3.8 Quantitative Ground-Truth Validation & Reference Hygiene
- **Primary Geometric Ground Truth**: Anonymized volumetric medical imaging and open anthropometric surveys (Visible Human cryosections, TotalSegmentator CT, NMDID adult CT ages 18-95, BodyParts3D, ANSUR II, NHANES) — avoiding 2D lens distortion and validating 3D bone-to-skin distances, internal cross-sections, and population statistics directly.
- **Clinical Surface & Pathology Reference**: Strictly verified adult (18+), explicitly licensed/open-access peer-reviewed clinical literature and medical dermatology/anatomy atlases (stored privately in the Google Drive vault, never committed to public Git).
- **Synthetic Likeness Disclaimer**: All generated human models are purely procedural, statistical, and anatomical simulations. Any resemblance to real individuals, living or deceased, is purely coincidental.

### 3.9 Unified Two-Way Scene Physics: Garments, Articulated Chains, Props & Environment
Nothing in the scene is "plastic" or decoupled from physics. Every body, garment, accessory, surgical instrument, and environmental prop executes inside the **same unified two-way constraint solver (`pe_physics`)**:

1. **Anisotropic Woven & Knitted Garments (Skirts, Shirts, Pants, Underwear, Surgical Drapes)**:
   - Simulated via anisotropic XPBD / thin-shell finite elements with distinct warp, weft, shear, and isometric bending stiffness plus aerodynamic drag/lift (distinguishing silk, cotton, denim, knitwear, and elastic bands).
   - **Two-Way Soft-Tissue & Fluid Coupling**: Elastic waistbands, straps, and tight garments exert true contact pressure that indents skin and subcutaneous fat (feeding Section 3.5 friction/chafing/pressure metrics). Sweat and external fluids (Section 3.6) soak into fabric, dynamically increasing cloth mass, darkening albedo, and creating wet-fabric adhesion to skin.
   - In `CENSORED` builds, structurally non-removable undergarments still simulate realistic fabric stretch, micro-wrinkling, and soft-tissue compression while remaining topologically locked.
2. **Articulated Rigid Accessories, Chains & Props (Skirt Chains, Buckles, Tools, Conveyors)**:
   - Decorative chains (e.g., metallic chains attached to garments), clasps, zippers, furniture, factory boxes, and surgical instruments are simulated as **articulated rigid bodies** (`LOD0`: link-by-link rigid bodies with XPBD joint/contact constraints and continuous collision detection / IPC barriers so links never tunnel through thin cloth or skin; `LOD1/LOD2`: Cosserat-rod dynamics with instanced link geometry for dense crowds).
   - **True Mass-Momentum Exchange**: Real metallic density causes chains to swing with body motion, sag and pull on garment eyelets, collide against pleated fabric and limbs, and float naturally under `0-G` microgravity.
3. **Universal Progressive Engine Benefit**:
   - Because soft bodies, garments, Cosserat hair/cables, articulated chains/props, and fluids share one unified contact graph in `pe_physics`, the entire solver stays 100% reusable across DriveSim and any future Progressive Engine application.

### 3.10 Obstetric & Postpartum Biomechanics (Adult Maternal Model)
To train medical and obstetrics students while **strictly preserving the adult-only (`18-95`) repository invariant** (zero infant/pediatric human models or rendering assets anywhere in the codebase), parturition and postpartum recovery are modeled exclusively around the **adult maternal anatomy** interacting with a schematic **Obstetric Biomechanical Phantom**:

1. **Schematic Obstetric Biomechanical Phantom & Cranial Molding Mechanics**:
   - Following peer-reviewed obstetric finite-element literature (e.g., Parente, Hoyte, Li), the passing obstetric load is represented solely as a **non-anatomical, clinical-silicone schematic biomechanical phantom/indenter** parameterized by clinical dimensions (biparietal diameter `BPD`, occipitofrontal/suboccipitobregmatic diameters, circumference, and biacromial shoulder breadth for shoulder dystocia training).
   - **Cranial Plate Molding (`fetal head molding`)**: Modeled mechanically as compliant rigid-elastic cranial plates joined by viscoelastic Kelvin-Voigt suture hinges and fontanelle membranes. Under cervical and bony pelvic-ring contact loads (pelvic inlet, midpelvis ischial spines, pelvic outlet), plates slide and overlap dynamically (`5-15 mm` diameter reduction) via unilateral IPC contact without scripted deformation.
2. **Emergent Cervical Remodeling, Effacement & Dilation**:
   - Dilation (`0 -> 10 cm`) and effacement are **never animated via morph sliders**. Pre-labor hormonal remodeling (Bishop score spectrum) reduces cervical collagen cross-linking in `ECMMaterialProfile` (`~50-100 kPa -> ~1-5 kPa`) while increasing hydration.
   - Active myometrial contraction waves (Hill-type smooth-muscle tension propagating fundus-to-cervix with customizable frequency, amplitude, and coordination) plus hydrostatic pressure from the amniotic sac and phantom engagement stretch the viscoelastic HGO cervical tissue.
   - Inter-individual variation arises mechanistically from parity (nulliparous sequential effacement-then-dilation vs multiparous concurrent progression), initial cervical length, collagen maturity, and localized scar stiffness (prior conization or hysterotomy scar).
3. **Amniotic Membrane Rupture & Variable Fluid Egress (Section 3.6 FSI)**:
   - The chorioamniotic membrane is modeled as a thin bilayer shell with spatially varying ultimate tensile strength (`sigma_ult`) and contraction-induced cyclic fatigue.
   - Distinct clinical presentations emerge directly from coupled `pe_fluids` + membrane fracture physics: sudden lower-pole rupture (`PROM` / active-labor gush of `200-500 mL` forewaters), high lateral micro-tear (intermittent low-volume trickling governed by Coanda wetting and thin-film mechanics), and **presenting-part ball-valve sealing** (retaining hindwaters behind an engaged phantom until descent/delivery), including optical/rheological variants (clear vs meconium- or blood-stained fluid).
4. **Pelvic Floor Stretch & Perineal Integrity**:
   - Coupled with relaxin-softened symphysis pubis / sacroiliac ligaments in `skeleton_spec` and pelvic shape variants (gynecoid, android, anthropoid, platypelloid), `levator ani` (`m. puborectalis`) and perineal tissues experience physiological stretch ratios up to `2.5-3.3x`. Section 3.5 tissue fracture thresholds evaluate real-time risk of 1st-4th degree perineal laceration, `levator ani` avulsion, and future surgical episiotomy/repair training.
5. **Postpartum Maternal Body Mechanics (Especially Thin / Low-Adiposity Phenotypes)**:
   - **Plastic Rest-Length Growth & Creep**: Gestational expansion permanently/semi-permanently increases the unloaded rest surface area of abdominal dermis, subcutis, and `linea alba` (with localized dermal micro-tears / striae). Immediately after intra-abdominal volume drops, preserved rest-length produces authentic soft skin folding, reduced turgor, gravity- and posture-sensitive abdominal draping (standing, supine, lateral decubitus, `0-G`), and measurable `diastasis recti`.
   - **Uterine Involution & Visceral Redistribution**: Immediate postpartum uterus (`~1000 g` firm globular fundus near the umbilicus, involuting `~1 cm/day` over 6 weeks) and settling bowel loops remain palpable and subtly contoured through thin abdominal walls, protected against mesh poke-through over iliac crests and costal arches by the Section 3.7 unilateral bone-SDF dermal contact barrier.
   - **Postpartum Fluid & Endocrine Evolution**: Progressive lochia rheology/color transitions (`lochia rubra -> serosa -> alba`), lactogenesis / mammary glandular engorgement and ductal pressure (Section 3.6 4-regime FSI), and gradual ligamentous restiffening as relaxin clears.

### 3.11 Long-Horizon Autonomous Living Simulation, Multi-Scale Time & Configurable Hygiene Loops
Body Simulator is designed not only for static anatomical inspection or short clinical procedures, but also as a **living, longitudinal organism-in-environment simulation** spanning seconds, days, months, and multi-year lifespans (from domestic indoor routines and remote/office work to outdoor activity, industrial labor, and athletic training):

1. **Four-Tier Coupled Multi-Rate Time Engine (`TimeScaleScheduler`)**:
   - Enables seamless time acceleration (`1x` real-time up to `100,000x` multi-year fast-forward) and instant return to full 3D real-time physics at any timestamp without simulating billions of redundant 120 Hz frames:
     - **Tier 1 (`1-16 ms`, Biomechanics & FSI)**: Real-time `pe_physics` soft-tissue/garment/chain simulation, `pe_fluids` free-surface jets/wetting, and muscle-actuated motion.
     - **Tier 2 (`1 s - 10 min`, Acute Homeostasis & Excretory Clocks)**: Hydration/electrolytes, gastric emptying, glycemic/insulin response, renal filtration (`GFR -> bladder volume`), gastrointestinal transit, circadian rhythm (core temperature, cortisol/melatonin), and acute exertion fatigue.
     - **Tier 3 (`1 hr - 30 days`, Growth, Endocrine Cycles & Body-Composition Remodeling)**:
       - *Keratin Extrusion*: Continuous scalp/body hair growth (anagen/catagen/telogen cycling dynamically extending Cosserat strands) and nail-plate extrusion, plus grooming/trimming interactions.
       - *Endocrine & Menstrual Axis*: Coupled HPG-axis ODEs governing endometrial proliferation/shedding (volume, rheology, coagulation profile), basal temperature shift, and fluid retention.
       - *Energy-Balance & Wolff Remodeling*: Caloric/macronutrient/micronutrient intake vs total expenditure (BMR + daily activities/labor/sports) driving regional adipose shifts, skeletal muscle hypertrophy/atrophy, and bone density adaptation.
     - **Tier 4 (`1 month - decades`, Biological Aging & Cumulative Fatigue)**: Progressive `ECMMaterialProfile` collagen/elastin degradation, dermal wrinkling, melanocyte graying, osteopenia/sarcopenia, and multi-year cumulative micro-damage (Section 3.5) fed by periodic Tier 1 stress-tensor sampling of recurring work/sport movements.
2. **Modular Subsystem Toggles & Configurable Excretion/Hygiene Policies**:
   - Every physiological loop can be independently enabled, paused, or configured per scenario (always constrained by `BS_EDITION`):
     - **Excretion & Accumulation Modes** (independent for urinary, fecal, menstrual, and sweat/sebum subsystems): `FullPhysical` (Section 3.6 4-regime FSI + environmental accumulation), `AutonomousOrPermissionGated` (internal reservoirs fill and signal urgency, executing either autonomously at sanitary fixtures or only upon explicit user authorization), `SilentInternalClear` (internal fluid/metabolic balances remain accurate while waste clears silently with zero external emission or accumulation), or `StaticHomeostasis` (frozen for inspection).
     - **Porous Absorbent Wearables (`PorousAbsorbentMedium`)**: Hygiene products (absorbent garments, liners/pads, internal tampons, wound dressings/gauze) integrate into the unified garment/fluid solver via Darcy/Richards capillary wicking (`saturation S in [0, 1]`), tracking fluid uptake, capillary spread, mass gain, optical darkening, and overflow leakage once saturated, with configurable auto-replacement or manual control.
3. **Autonomous Behavior, Smart Environments & Perturbation Sandbox**:
   - **Hierarchical Utility AI + Whole-Body Motion**: Balances homeostatic drives (nutrition, hydration, rest, elimination, hygiene, thermoregulation) with user-configurable lifestyles, schedules, attire policies, logistics (supply/food replenishment), household tasks, industrial/outdoor jobs, and sports via physics-driven IK/muscle controllers interacting with affordance-tagged scene props.
   - **Causal Perturbation Testing**: Changing diet, hydration, climate/HVAC, gravity (`0-G`), workload, clothing, or medical interventions dynamically propagates across Tiers 1-4 so users can observe both immediate and multi-year anatomical and physiological adaptations.

### 3.12 Autonomic Neurovascular, Endocrine & Reproductive Arousal Physiology
Human autonomic arousal physiology is modeled mechanistically by coupling the endocrine axis (Tier 2-3), Windkessel/poroelastic vascular perfusion (Section 3.6), smooth-muscle biomechanics, and mucosal fluid dynamics (Section 3.6), with strict compile-time edition separation (`BS_EDITION`):

1. **Hormonal & Autonomic Modulation (Both Editions — Systemic Responses)**:
   - Driven by parasympathetic/sympathetic balance (`PNS/SNS`), local nitric oxide / `cGMP` vasodilation, and circulating endocrine levels (`estradiol E2`, `testosterone`, `progesterone`, `oxytocin`, `prolactin`, `cortisol`).
   - **Systemic Outputs**: Heart rate, blood pressure, respiratory rate, cutaneous vasodilation (`sex flush` via regional `dermal_blood_volume_fraction` in multi-layer skin SSS), skeletal myotonia, and smooth-muscle contraction (e.g., `m. areolaris` pilomotor/areolar contraction driven jointly by autonomic arousal, cold thermoregulation, and tactile stimuli).
2. **Poroelastic Vasocongestion & Anatomical Deformation (`BS_EDITION=FULL` Only)**:
   - Erectile and cavernous compartments (clitoral glans/body/crura, vestibular bulbs, labial venous plexuses; male corpora cavernosa and corpus spongiosum) are modeled as **poroelastic blood-perfused soft tissues** (Darcy perfusion + hyperelastic HGO walls).
   - Elevated arteriolar inflow with transient venous outflow resistance raises intracavernosal pore pressure (`P_cav`), physically producing engorgement, tissue stiffening, hemoglobin-driven chromatic shifts in skin/mucosal SSS, and emergent anatomical displacement (such as natural labial parting/everting from soft-tissue volume expansion without scripted morphs).
3. **Anatomically Grounded Lubrication, Transudation & Overflow (`BS_EDITION=FULL` Only)**:
   - Combines **Starling capillary plasma transudation** across the vaginal epithelium (strongly modulated by estrogen-dependent mucosal thickness and vascular density) with **mucin-rich glandular secretion** from anatomically positioned vestibular (Bartholin) and paraurethral (Skene) duct portals (Section 3.6 Regime C).
   - Modeled in `pe_fluids` as a shear-thinning Carreau-Yasuda biofluid: forms a low-friction wetting film reducing mucosal shear stress (Section 3.5), and when fluid volume exceeds mucosal thin-film capillary retention, naturally drains and egresses under posture/gravity (or forms cohesive droplets in `0-G`), coupling to external skin and absorbent garments (Section 3.11).
4. **Prolonged Vasocongestion, Hypoxia & Clinical Pathology Training**:
   - Tracks regional venous outflow stasis, interstitial Starling edema, local `pO2` decline, and `CO2`/lactate pH shift during prolonged unresolving vasocongestion — demonstrating reversible pelvic congestion discomfort versus pathological venous occlusion (e.g., ischemic priapism `> 4 h` where severe hypoxia and oxidative/reperfusion injury thresholds in Section 3.5 trigger tissue damage), as well as hypoestrogenic mucosal thinning/dryness (postpartum lactation, menopause) and resultant friction trauma.

### 3.13 Endoscopic Coaxial Illumination, Diagnostic Optical Modes & Physical Camera-Tissue Interaction
Inspecting deep internal cavities and normally collapsed anatomical lumens (oral/nasal/auditory canals, esophagus, GI tract, airways, urinary tract, reproductive tract, vascular/surgical corridors) requires dedicated optical lighting and configurable camera-tissue physics:

1. **Camera-Mounted Coaxial Illumination & Diagnostic Spectral Modes (`pe_gi`)**:
   - **Coaxial Fiber-Optic / Ring LED Light**: Attached to the active camera/scope tip (`2-6 mm` radial lens offset) with physical inverse-square (`1/r^2`) attenuation, configurable beam cone, luminance, and color temperature (`3200 K` halogen to `5500 K` LED).
   - **Coupled Wet-Mucosa GI & SSS**: Feeds directly into `pe_gi` barycentric surfel multi-bounce GI (warm hemoglobin-tinted cavity bounce), wet thin-film specular glints (`pe_fluids`), and 3D RGB dipole SSS across mucosal folds.
   - **Clinical Spectral Modes & Study Fill**: Supports **Narrow-Band Imaging (`NBI`, 415 nm / 540 nm)** accentuating superficial capillary networks, **fluorescence / ICG perfusion view**, cross-polarized glare reduction, plus an **Ambient Cavity-Medium Glow (`CavityMediumEmission`)** mode where open lumen air/fluid acts as a uniform sourceless ambient emitter modulated by local micro-AO so folds and relief stay legible with zero harsh flashlight shadows.
2. **Configurable Physical Camera & Probe Modes (`CameraPhysicsMode` in `pe_physics`)**:
   - **`GhostNoClip`**: Zero physical hitbox or tissue force; optional near-clip cutaway sphere for unobstructed cross-sectional viewing.
   - **`LumenConstrainedFlight` (Zero Tissue Displacement, Fluid-Permeable)**: Disables tissue pushing (`tissue_displacement = false`) and restricts movement strictly to genuinely open lumen space (air or `pe_fluids` volumes, passing freely through liquids while colliding against solid/mucosal walls). Supports **Medial-Axis Centerline Auto-Guidance** (following local tissue-SDF ridges through narrow/winding ducts), **Wall-Sliding Offset Mode** (gliding along mucosal boundaries), and a configurable **Collision Relief Low-Pass Filter (`R_filter = 0-5 mm`)** controlling whether the collider tracks fine mucosal rugae/papillae or glides smoothly across macro-geometry.
   - **`VirtualSpacerEnvelope` (Fictitious Soft Hitbox)**: Camera carries a parameterized soft SDF sphere/capsule (`radius 2-35 mm`, tunable compliance) that gently parts collapsed lumen walls and sphincters to maintain a viewing corridor without causing mechanical tissue injury (`damage_enabled = false` by default).
   - **`ClinicalInstrumentProbe` (Arbitrary Rigid or Deformable Probe Collider)**: Camera mounts to an arbitrary parametric rigid or compliant soft-body probe/instrument geometry (sphere, capsule, elongated/tapered cylinder, flexible Cosserat shaft, or custom FEM/mesh collider with configurable dimensions, stiffness, friction, and `pe_fluids` lubrication coupling), supporting active **air/CO2/saline insufflation**, realistic lens mucus-smearing/irrigation wash, and live Section 3.5 force/perforation safety feedback.
   - **`PassiveBolusPeristalsis` (Capsule Endoscope / Bolus Ride)**: Camera behaves as a physical rigid/compliant bolus (e.g., `11x26 mm` capsule) coupled bidirectionally to collapsible duct walls (Section 3.6 Regime B), so **active smooth-muscle peristaltic waves physically grip, propel, and trigger sphincter relaxation** (e.g., upper/lower esophageal sphincters, pylorus) to carry the camera through the lumen automatically.
   - **`AnatomicalSurfaceAnchor`**: Locks camera position/frame to a deforming tissue barycentric coordinate `(mesh_id, tri_id, u, v)`.
3. **Multi-Body Two-Way Soft-Tissue Interaction & Real-Time Cutaway Inspection**:
   - Leveraging `SceneBodyRegistry` (Section 3.1) and the unified two-way `pe_physics` / `pe_fluids` contact graph, two or more adult (`18-95`) bodies interact with full physical fidelity across clinical palpation, orthopedic/ergonomic/athletic contact, and adult reproductive biomechanics (`BS_EDITION=FULL` for pelvic anatomy).
   - **Non-Destructive Live Cross-Sectional Cutaway (`DynamicCrossSectionRenderer` in `pe_gi`)**: Arbitrary sagittal, coronal, axial, or oblique clipping planes slice rendered geometry (with procedural anatomical cross-section caps showing bone, fascia, ligaments, hollow organs, mucosa, and fluid films) while keeping full 3D physics intact — enabling students to compare external and internal cross-section mechanics under normal anatomy and pathologies (such as pelvic organ/uterine prolapse, ligament laxity, retroversion, adhesions, or mucosal dryness).

### 3.14 Hair Tensile Mechanics, Follicular Pathology, Photothermolysis (IPL/Laser) & Tattoo Physics
Hair, follicles, dermal optics, and skin-penetration procedures integrate directly with Cosserat hair physics (`pe_physics`), spectral skin optics (`pe_gi`), bioheat/burn mechanics (Section 3.5), and multi-scale remodeling (Section 3.11):

1. **Hair Shaft Strength & Follicular Anchorage (`HairFailureMechanics`)**:
   - **Shaft Tensile Fracture**: Each Cosserat strand carries diameter, cross-sectional ellipticity (`Type 1A-4C`), hydration, cortical damage, and viscoelastic-plastic `alpha->beta` keratin yield up to ultimate tensile failure (`~0.6-1.2 N` for healthy scalp terminal hair).
   - **Root Extraction vs Shaft Breakage**: Follicular anchorage force depends on growth cycle phase (`anagen` deep bulb grip `~0.4-0.9 N` vs loose `telogen` club hair `~0.1-0.3 N`), pull angle, and dermal shear strength. Under multi-strand loads (e.g., testing how many hairs support a body weight), realistic non-uniform load sharing across the scalp skin resolves cascading shaft fracture, root epilation / traction alopecia, or dermal avulsion.
2. **Ingrown Hairs (`Pseudofolliculitis`) & Follicular Abscess Mechanics**:
   - Models both **transfollicular** (sharply shaved/retracted curved tip piercing the follicular wall or hyperkeratotic ostium into a subcutaneous loop) and **extrafollicular** re-entry.
   - Dermal keratin penetration triggers a foreign-body inflammatory cascade (Tier 2-3): regional erythema (SSS), Starling interstitial papule swelling, bacterial colonization, and pressurized purulent exudate (`pe_fluids`) that can progress to deeper furunculosis/cellulitis if left unextracted or drain cleanly upon surgical/mechanical release.
3. **Selective Photothermolysis (`IPL` / Medical Laser) & Thermal Nociception**:
   - Couples multi-layer Monte Carlo / diffusion photon transport (`pe_gi` spectral wavelengths: broadband IPL `500-1200 nm`, Alexandrite `755 nm`, Diode `810 nm`, Nd:YAG `1064 nm`) against Fitzpatrick epidermal melanin (`skin_melanin_fraction`), dermal hemoglobin, hair shaft melanin, fluence (`J/cm^2`), pulse duration (`ms`), surface cooling, and remaining shaved stubble length.
   - Solves the **Pennes bioheat equation** across epidermis, dermis, and follicular bulge (`2-5 mm` depth), feeding Section 3.5 Henriques-Moritz Arrhenius burn thresholds (capturing epidermal burns on high-melanin skin or unshaved surface hair scorching) and a **regional nociceptor pain model** (`TRPV1` `~43 C` threshold weighted by anatomical nerve-ending density across high-sensitivity vs low-sensitivity skin zones).
4. **Dermal Tattoo Mechanics, Aging & Biological Complications**:
   - **Needle Deposition & Depth Physics**: Models reciprocating needle geometry (`0.5-3.0 mm` depth) injecting pigment suspension (`pe_fluids`) into the upper reticular dermis (`~1.0-2.0 mm`); too-shallow epidermal pigment sheds during turnover, whereas overly deep hypodermal penetration causes **tattoo blowout** via Darcy interstitial spread (Section 3.6).
   - **Long-Horizon Pathology & Laser Interaction**: Simulates acute post-procedure wound healing/infection risk, macrophage phagocytosis and multi-year ink migration/blurring plus lymphatic transport (Tier 3-4), UV photodegradation, allergic granulomas/keloid scarring, and **high-energy laser/IPL-pigment interaction** (selective nanosecond/picosecond photoacoustic fragmentation for tattoo removal versus severe millisecond thermal burn when IPL/hair-removal lasers strike tattooed dermis).

### 3.15 Volumetric Tissue Translucency & Deep 3D Transillumination
Screen-space SSS alone only scatters front-lit illumination. Real biological tissues transmit high-intensity light deeply across centimeters of volume (e.g., an intense `IPL` pulse illuminating a broad multi-centimeter subcutaneous glow, a phone LED pressed against a finger glowing deep ruby-red with internal bone/vessel shadows, back-lit ears/nostrils, or clinical diagnostic transillumination of fluid-filled cavities vs solid masses):

1. **Spectral Biological Optical Window (`600-950 nm`) in `pe_gi`**:
   - Combines short-range front-surface separable dipole SSS (`sss_tonemap.wgsl`) with **true 3D BVH-traced volumetric optical transmission** using the existing Two-Level TLAS/BLAS hierarchy containing skin, subcutis, muscle, vessels, fluid compartments, and cortical bone.
   - Each tissue layer specifies spectral absorption (`mu_a(lambda)` driven by melanin, oxy/deoxy-hemoglobin, fat, and water) and reduced scattering (`mu_s'(lambda)`), producing physically accurate depth-dependent color shifts (warm orange-red at `2-5 mm` -> saturated ruby-crimson across `10-25 mm` as blue/green wavelengths extinguish completely).
2. **Internal Bone, Vessel & Pathology Shadowing Inside the Glow**:
   - Transmission rays and **transmissive barycentric surfel injection** (`pe_gi` lit-side surfels coupling across 3D tissue thickness to opposing back-side surfels weighted by `exp(-sigma_eff * d_3D)`) explicitly test internal anatomical occluders in the BVH — casting realistic soft dark silhouettes of phalangeal bones, major veins, tendons, or solid masses inside the glowing translucent tissue, while clear fluid cavities (`pe_fluids`) transmit light brightly (reproducing real clinical transillumination diagnostics).
3. **High-Dynamic-Range Pulse & Exposure Coupling**:
   - Extreme transient irradiance sources (such as `10-30 J/cm^2` millisecond IPL flashes or contact LED flashlights) drive deep volumetric subsurface bloom (`3-6 cm` lateral scatter radius) in linear HDR space prior to ACES Filmic tone mapping and optional camera auto-exposure adaptation.

### 3.16 Longitudinal IPL/Laser Epilation, Multi-Scale Event Timeline, Direct Embodiment Control & Nociceptive Motor Inhibition
To support interactive medical training, longitudinal procedures, and realistic kinematic ergonomics, four cross-cutting simulation subsystems connect `pe_physics`, `pe_gi`, `bs_anatomy`, and the UI layer:

1. **Full-Lifecycle Regional IPL / Laser Epilation (`FollicularPhotothermolysisLifecycle`)**:
   - Every follicle maintains spatial coordinates, cycle phase (`anagen / catagen / telogen`), shaft diameter/melanin, and cumulative Arrhenius thermal coagulation state (`Omega_bulge`, `Omega_papilla`) from interactive handpiece flashes (spot geometry, wavelength, fluence, pulse width, surface cooling, overlap tracking).
   - **Multi-Week Biological Progression**: Day 0 exhibits realistic perifollicular erythema/edema (or epidermal burn on over-fluence/overlap); Days 5-21 show gradual epidermal extrusion and shedding of coagulated anagen shafts across treated zones (leaving skipped strips intact); Weeks 4-12 show emergence of previously telogen/dormant follicles and miniaturization of sub-lethally heated roots across multi-session protocols.
2. **Bidirectional Multi-Scale Timeline (`MultiScaleTimelineEngine`, Milliseconds to Decades)**:
   - Combines **Hierarchical Compressed Macro-Keyframes** (Tier 2-4 state snapshots across hours/days/months/years with logarithmic UI zoom from `10 years` down to `0.1 ms`) with an automatic **High-Frequency Micro-Trace Ring/Event Buffer** (`120-1000 Hz` Tier 1 stress/strain/fracture deltas recorded around acute events such as muscle/ligament tears, IPL pulses, impacts, or incisions).
   - Supports **non-destructive scrubbing backward and forward** and **what-if timeline branching (`TimelineBranchId`)**, allowing users to rewind seconds before an injury or years into the past, alter posture/load/diet/treatment, and compare divergent physiological trajectories frame-by-frame.
3. **Graded First-/Third-Person Direct Embodiment Control (`DirectEmbodimentController`)**:
   - Physics-driven neuromuscular avatar control over real center-of-mass balance, joint limits, and Hill muscle torques (switchable seamlessly between 1st-person POV with true anatomical occlusion, 3rd-person orbit, and free/endoscopic cameras):
     - **Tier A (Simple)**: `WASD`, mouse look/aim, `Space`, `Ctrl/C`, `Shift`, `Alt` free-look, `F/E` interact/grasp, scroll force/speed scaling.
     - **Tier B (Tactical Pose & Limb)**: Modifier-chorded independent hand, pelvis, spinal flexion, stance width, and bimanual object manipulation.
     - **Tier C (Full-Keyboard / Micro-Anatomical Precision)**: Full keymap + chorded modifiers (plus optional gamepad/XR trackers) for segmental cervical/thoracic/lumbar articulation, scapular/forearm pronation-supination, individual digits, diaphragmatic/Valsalva breathing, pelvic-floor/core bracing, facial muscle groups, and graded `%MVC` exertion.
4. **Anatomical Pain Map HUD & Nociceptive Motor Inhibition Modes (`NociceptionEngine`)**:
   - **Real-Time Body Pain Schematic**: Interactive multi-layer 2D/3D anatomical overlay (skin, muscles, ligaments/joints, viscera) visualizing `VAS 0-10` pain intensity and modality (mechanical stretch/compression, thermal, chemical, ischemic/visceral) — e.g., immediately revealing why a 9-month pregnant body cannot simply bend straight forward to pick up a floor object (uterine/diaphragmatic compression, lumbar L4-S1 overload, round-ligament/symphysis strain, anterior center-of-mass shift).
   - **Four Switchable Compliance Modes (`PainComplianceMode`)**:
     - `ProtectiveGuarding` (default): Physiological spinal/supraspinal pain inhibition physically resists and redirects harmful postures (e.g., forcing a wide-stance squat or refusing unsafe flexion).
     - `OverrideThroughPain`: Preserves full nociceptive warnings and tremor/resistance while allowing voluntary override up to actual muscle/ligament tearing or disc injury, automatically captured in the micro-timeline for slow-motion inspection.
     - `AnalgesiaOrInsensitivity` (`CIPA`, diabetic neuropathy, regional/spinal anesthesia): Disables nociceptive feedback and protective guarding, demonstrating real clinical injury mechanisms (Charcot joint destruction, unnoticed thermal/IPL burns, silent soft-tissue tears).
     - `SandboxNoDamage`: Displays full stress and pain maps while clamping structural tissue failure.

### 3.17 Physically Based Synthetic Medical Imaging (X-Ray, CT, MRI, Ultrasound & Thermography)
Because every simulated adult body carries volumetric tissue properties, internal bones/organs, and live 3D velocity-resolved `pe_fluids` inside the same `pe_gi` Two-Level TLAS/BLAS hierarchy, virtual clinical imaging modalities are synthesized **from physical forward models** rather than post-process filters:

1. **Digital X-Ray Radiography, Fluoroscopy & Angiography (`pe_gi` Attenuation Integrator)**:
   - Every anatomical material and fluid carries energy-dependent linear X-ray attenuation (`Hounsfield Units`, `HU`: air `-1000`, fat `-100`, water/soft fluid `0`, muscle/organs `+40..+60`, trabecular/cortical bone `+300..+2000` modulated by osteopenia, enamel `+3000`, metallic implants/accessories `> +10000`, plus injectable iodinated/barium **radiocontrast agents** transported by `pe_fluids`).
   - Rays traced from a configurable virtual X-ray tube (`kVp`, `mAs`, focal spot) integrate exact Beer-Lambert attenuation $\exp(-\int \mu(E)\,ds)$ with optional scatter haze and quantum mottle, producing clinical PA/AP/lateral radiographs, dental films, and real-time **fluoroscopy / contrast angiography**.
2. **Computed Tomography (`CT`)**:
   - Samples volumetric `HU` density across arbitrary axial, sagittal, coronal, oblique, or 3D MIP/volume planes with standard clinical **Window Width / Window Level (`WW/WL`)** presets (Bone, Soft Tissue, Lung, Brain, CTA) and optional simulated metal-streak / beam-hardening artifacts.
3. **Magnetic Resonance Imaging (`MRI` — T1, T2, FLAIR, DWI)**:
   - Tissue materials carry physical **proton density (`PD`)**, relaxation times **`T1` / `T2`**, and diffusion **`ADC`** (capturing bright T1 fat, bright T2 edema/CSF/inflammation/abscess/fluid, dark cortical bone, disc degeneration, ligament tears, and hemoglobin oxygenation states), evaluated analytically via Bloch/spin-echo signal equations for user-selectable `TR / TE / TI` pulse sequences.
4. **Real-Time B-Mode Ultrasound & Color/Spectral Doppler**:
   - Assigns **acoustic impedance ($Z = \rho c$)** and frequency-dependent attenuation (`dB/cm/MHz`) for virtual convex/linear/endocavitary probes (`3-15 MHz`), tracing acoustic reflections, Rayleigh tissue speckle, **posterior acoustic shadowing** behind bone/gas, **posterior acoustic enhancement** behind fluid cavities, and **Color/Spectral Doppler** directly from `pe_fluids` 3D velocity fields.
5. **Medical LWIR Thermography (`8-14 um`)**:
   - Renders surface temperature fields from the coupled thermoregulation and Pennes bioheat solvers (highlighting inflammation, perfusion asymmetry, exercise hyperemia, IPL heating, and ischemia).
6. **Paired Ground-Truth Clinical Education**:
   - Students can view live synchronized **3D cutaway anatomy side-by-side with X-ray, CT, MRI, or Ultrasound** of the exact same customizable patient and pathology (fractures, disc herniation, prolapse, abscesses, vascular stenosis).

### 3.18 Multi-Modal Biological Sensory Architecture (Somatosensory, Wetness, Light, Proprioception & Interoception)
Every simulated adult body carries a physiologically grounded afferent sensory layer coupled directly to `pe_physics`, `pe_fluids`, `pe_gi`, and `pe_audio`, allowing the organism (and diagnostic overlays) to sense fine fingertip texture, fluid contact, radiant light, balance, and internal organ state accurately:

1. **High-Resolution Cutaneous Mechanoreception & Regional Acuity (`CutaneousSensoryField`)**:
   - Receptor density varies anatomically along real human cortical magnification maps (e.g., `~2 mm` two-point discrimination on fingertips/lips vs `~40 mm` on dorsal trunk), driven directly by local dermal stress/strain tensors and micro-contact slip in `pe_physics`:
     - **Merkel (`SA1`)**: sustained local indentation, sharp edge curvature, and fine surface relief (fingertip palpation, pulse sensing, suture/tool edges).
     - **Meissner (`FA1`)**: low-frequency shear/micro-slip (`10-50 Hz`) enabling grip-force modulation on slippery/wet objects.
     - **Pacinian (`FA2`)**: deep high-frequency vibration (`60-400 Hz`) transmitted through tools, endoscopes, and bone.
     - **Ruffini (`SA2`)**: lateral dermal stretch and directional skin tension.
     - **Follicular Lanceolate & C-Tactile Endings**: anchored to individual hair follicles (Section 3.14), firing on micro-deflection from airflow, light brushing, or droplet travel.
2. **Emergent Fluid & Wetness Sensing (`MultisensoryWetnessIntegrator`)**:
   - Following human neurophysiology (no dedicated skin hygroreceptors), perceived wetness is synthesized mechanistically from `pe_fluids` thin-film contact via **conductive/evaporative cooling (`TRPM8` cold thermoreceptors)** combined with **altered micro-friction / viscous shear (`FA1/SA1`)** — naturally capturing temperature-dependent illusions (body-temperature fluid feeling subtly different from cold or moving fluid).
   - Coupled with warm/heat/chemical channels (`TRPV1-4`, `TRPA1`, `A-delta`/`C` nociceptors) across skin and mucosa.
3. **Photoreception, Retinal Irradiance & Pupillary Light Reflex (`OcularSensoryModel` in `pe_gi`)**:
   - Evaluates physical linear HDR spectral irradiance from `pe_gi` at the cornea/retina across rods, L/M/S cones, and `480 nm` melanopsin `ipRGCs`:
     - Drives real-time **direct & consensual Pupillary Light Reflex (`PLR`, `2.0-8.0 mm`)**, blink/squint glare reflex, photopigment dark/light adaptation, and circadian melatonin suppression (Tier 2-3).
     - Extra-ocular skin senses intense light (sunlight, heat lamps, IPL pulses) through radiant heating in the Pennes bioheat solver (Section 3.14).
4. **Proprioception, Vestibular Balance, Interoception & Clinical Neuropathy**:
   - **Proprioception & Vestibular**: Muscle spindles (`Ia/II`), Golgi tendon organs (`Ib`), joint-capsule receptors, plus 3D semicircular canals and otoliths responding to angular/linear acceleration (`1-G` posture vs `0-G` microgravity space-adaptation disorientation).
   - **Visceral Interoception & Special Senses**: Hollow-organ stretch receptors (bladder/bowel/uterus/stomach, Section 3.6 Regime A), arterial baro-/chemoreceptors (`pO2/pCO2/pH`), tympanic/cochlear acoustics (`pe_audio`), and olfactory/gustatory chemical sampling.
   - **Dermatomal Mapping & Pathology**: Routes peripheral afferents through anatomical peripheral nerves and spinal dermatomes (`C2-S5`), allowing clinical simulation of carpal tunnel median-nerve numbness, radicular disc-herniation sensory loss, diabetic stocking-glove neuropathy, and pupillary reflex defects (e.g., RAPD), with live sensory activation overlays.

### 3.19 True Mass-Inertia Continuum Mechanics, Pathology Affinity Maps, Surface Deposits/Washing & Consumer-Hardware Adaptive Compute LOD
To keep physical trauma, running dynamics, dermatological hygiene, and long-horizon simulation both scientifically faithful and runnable on mainstream consumer hardware:

1. **Physical Tissue Mass, Density & Inertial Coupling (`pe_physics`)**:
   - Every finite element, organ compartment, fluid volume, and skeletal segment carries true physical density (`rho`, kg/m^3: cortical bone ~1900, muscle ~1060, viscera ~1050, adipose ~920, inflated lung ~250-600, fluids ~1000-1060), yielding exact body weight, center of mass, and `F = m*a` soft-tissue inertia during running, jumping, impacts, or external crushing loads.
   - Heavy localized external loads (e.g., full adult body weight pressing onto a supine abdomen) physically compress the abdominal wall, displace bowel loops, spike intra-abdominal pressure (`IAP` in Section 3.6 Regime A — compressing the bladder, vena cava, and upward against the diaphragm), and trigger Section 3.5 contusion/rupture metrics on solid/hollow organs.
2. **Anatomical Pathology Affinity & Smart Placement (`PathologyAffinityValidator`)**:
   - Every disease/infection entity in the ontology carries an anatomical tissue/region affinity map (`[0.0 = biologically impossible, 0.01-0.2 = rare/atypical, 0.5-1.0 = classic niche]`) coupled to local skin microclimate (moisture, sebum, occlusion, pH, hair-follicle density, dermatome boundaries).
   - When placing a condition (e.g., dermatophyte fungal infection, candidiasis, herpes zoster, acne, pressure ulcer), the UI highlights feasibility/probability directly over the 3D body and prevents or flags anatomically impossible placements while allowing microbial spread along realistic microclimates.
3. **Surface Deposits, Desquamation, Biofilms & Surfactant Washing (`SurfaceDepositAtlas`)**:
   - Lightweight UV-space 2D surface-density fields (`g/m^2` + adhesion energy) track external dirt/dust/oil, sweat salts, sebum, epidermal desquamation/dandruff, and physiological fold secretions (`BS_EDITION=FULL` for pelvic folds), modulating PBR roughness/albedo (`pe_gi`), friction, sensory cues, and local irritation/infection risk over time.
   - During washing/showering, fluid wall shear stress (`pe_fluids`) strips water-soluble deposits while soap/surfactants reduce lipophilic adhesion energy so sebum, oils, dirt, and flakes dissolve and rinse away dynamically.
4. **Three-Tier Consumer-Hardware Adaptive Compute LOD (`ConsumerComputeLOD`)**:
   - Ensures baseline real-time usability on mainstream laptops/desktops (integrated Vulkan/WebGPU GPUs and mid-range discrete GPUs) without sacrificing scientific depth:
     - **Background / Real-Time Mode (60 FPS target)**: UV-space surface deposit PDEs, 0D/1D organ models, coarse-to-medium XPBD soft-tissue cages with normal/displacement detail, sparse guide-strand hair, and `1-2 spp` `pe_gi` with temporal denoising.
     - **Active Contact Hero Focus (`LOD0`)**: Spatially refines FEM/XPBD and `pe_fluids` domains strictly around active interaction zones (contact footprint, incision, wet region) while keeping distant body regions lightweight.
     - **Millisecond Forensic Slow-Motion Mode**: When scrubbing or replaying acute millisecond events on the timeline (Section 3.16), reallocates full GPU compute budget to sub-millimeter tissue rupture, fluid jets, and spectral optics in the inspected region.

### 3.20 Combinatorial Behavioral Action Ontology, Parametric Motor Grammar & Stochastic Habit Scheduler
To drive autonomous multi-year living simulations (Section 3.11) without brittle hardcoded animation libraries, everyday human actions are structured as a **combinatorial biomechanical action tree** coupled to a dynamically reconfigurable stochastic habit scheduler:

1. **Hierarchical Action Ontology (`research/behavioral_action_ontology.json`)**:
   - Organizes hundreds of discrete daily tasks across 12 adult life domains: household cleaning & maintenance (multi-style dusting, vacuuming, sweeping, mopping, laundry), cooking & nutrition, personal hygiene & grooming (washing, hair styling/backcombing, shaving/IPL, skincare), elimination & menstrual care, sleep/rest, desk/cognitive work, industrial/manual labor, outdoor errands, sports/dance, social/clinical motor tasks, medical self-care, and private autonomic/intimate self-regulation (strictly gated by `BS_EDITION=FULL`, privacy context, and user policy flags, defined via biomechanical/physiological parameters).
   - **Combinatorial Motor Grammar**: Each action template specifies compatible postures, limb laterality, kinematic motion primitives (linear, circular, reciprocating, sweeping, sustained grip), cadence (`Hz`), force (`N`), metabolic intensity (`MET`), primary muscle groups, ergonomic fatigue-risk joints (feeding Section 3.5), and required scene object affordances — multiplying a compact ontology into thousands of physically distinct motion realizations.
2. **Dynamic Stochastic Circadian & Weekly Habit Scheduler (`HabitUtilityScheduler`)**:
   - Fully user-editable, procedurally randomized per individual, and hot-regenerable without restarting simulation.
   - Evaluates composite action utilities from **circadian/weekly time priors** (e.g., higher domestic cleaning weight on weekend middays), **individual personality & habit traits** (chronotype, neatness, activity level, frequency/duration distributions), **endocrine/homeostatic drives** (hunger, thirst, fatigue, skin deposit level, hormonal phase), and **environmental/privacy context** (home/work/outdoors/alone/partner), sampling transitions via tunable Boltzmann exploration so multi-year daily life stays organic and causally responsive to user perturbations.
3. **Affective Motivation, Pro-Social Life Narratives & Adult Household Scenarios (`NarrativePurposeEngine`)**:
   - Gives long-horizon simulations authentic human purpose and emotional depth while strictly upholding the **adult-only (`18-95`) 3D invariant** (zero pediatric 3D entities anywhere in the simulator).
   - Supports data-driven JSON life scenarios for solo adults or cohabiting adult couples — such as community philanthropy/supporting families financially through dedicated work, independent home inventing/scientific research, artistic/athletic mastery, or navigating chronic health conditions (e.g., infertility) with resilience and pro-social purpose.
   - **Psychoneuroendocrine Coupling**: Purposeful engagement, partner warmth, gratitude/altruism, or chronic stress feed directly into Tier 2-4 autonomic & endocrine variables (`cortisol`, `oxytocin`, `HRV`, sleep architecture, and inflammatory tone), making lifestyle and emotional context physiologically measurable over multi-year runs.

### 3.21 Textile Multi-Species Soil/Stain/Wetting/Laundry Physics, Programmable Offline 8K60 Rendering, Selective Output Privacy Filters & Native Multi-Tier Hardware Scalability
To make garment realism match continuum tissue realism across multi-year living simulations while serving both modest consumer laptops and multi-GPU flagship workstations:

1. **Multi-Species Textile Soil, Biofluid, Gel, Pigment & Capillary Wetting Atlas (`TextileStainWettingAtlas`)**:
   - Every simulated garment and household textile (underwear, trousers, skirts, shirts, towels, linens) owns a tiled UV-space porous-fiber field (`512x512` to `2048x2048` texels per garment piece) coupled directly to `pe_fluids` (Section 3.6) and skin `SurfaceDepositAtlas` (Section 3.19):
     - **Anisotropic Capillary Wicking & Drying**: Solves 2D in-plane plus through-thickness Darcy/Richards saturation `S(u,v,t)` along weave warp/weft permeability tensors (`k_warp`, `k_weft`), ambient humidity/airflow evaporation, optical index-matching albedo darkening + wet translucency (`pe_gi`), and wet mass/skin-adhesion coupling back into cloth XPBD physics.
     - **Multi-Species Chemical & Particulate Stains**: Independently tracks water-soluble solutes (sweat salts, urine urochrome with drying tide-lines), coagulating protein/heme biofluids (blood/menstrual oxidation kinetics from bright crimson to dark brown over hours), high-viscosity gels/emulsions (lubricants, clinical ultrasound gels, ointments with glossy low-roughness specular film and slow fiber absorption), lipophilic sebum/oils, fecal/bilirubin particulates, and external environmental/culinary chromophores (e.g., carotenoid/lycopene splashes, mud, tannins).
     - **Two-Way Transfer**: Fluid droplets, splashes, and skin-to-fabric contact shear deposit mass and stain species onto exact hit UV texels, while wet textiles transfer moisture and soluble residues back onto underlying skin microclimate.
   - **Laundry & Garment Decontamination (`LaundryCycleSolver`)**:
     - Integrates with `A01`/`A03` autonomous household routines so individuals or couples sort, soak, hand-wash, machine-wash, and line-/tumble-dry soiled undergarments and outerwear.
     - Computes species-specific washout kinetics `WashoutRate(species, water_temp_C, surfactant, protease_lipase_enzyme, agitation, stain_age_set)` — e.g., cold water lifts fresh heme proteins whereas hot water thermally denatures/sets them; surfactants emulsify lipids and carotenoids; aged chromophores leave faint realistic residual discoloration unless bleached/pre-treated.

2. **Programmable Deterministic Offline Cinematic & Scientific Render Pipeline (`OfflineRenderOrchestrator`)**:
   - Users on modest hardware can compose, animate, and preview scenes interactively at real-time quality tiers, then queue **deterministic non-real-time offline renders** at arbitrary custom resolution and frame rate (including **`8K60` (`7680x4320 @ 60 fps`)**, high-speed forensic `240-1000 fps`, multi-viewpoint stereo/VR, or multi-layer EXR AOV stacks).
   - **Decoupled Deterministic Physics**: Offline mode advances `pe_physics`/`pe_fluids` with fixed sub-step quanta (`1/240 s` to `1/1000 s`) independent of per-frame path-tracing duration, ensuring bit-reproducible trajectories across single laptops and render farms.
   - **Full Configurability & Scriptability**: Exposes a declarative JSON/YAML render job schema plus Python/Lua/C++ CLI automation API for camera choreography, timeline scrubbing, live genome/pathology parameter keyframes, automatic crash-safe frame checkpoint/resume, and native AV1/HEVC/ProRes video muxing.

3. **FMA-Driven Runtime Selective Output Privacy & Broadcast Redaction Filter (`RenderPrivacyFilter`)**:
   - Orthogonal to compile-time `BS_EDITION=CENSORED`: even when the core engine runs in **`BS_EDITION=FULL`** with complete internal anatomical and physiological fidelity, users can attach configurable per-camera or per-export-track privacy filters for medical lectures, public demonstrations, or cinematic outputs.
   - Driven directly by exact per-pixel **FMA semantic segmentation AOVs** emitted by `pe_gi`/`pe_webgpu` (zero fragile heuristic detectors):
     - **Redaction Modes**: `None`, `GaussianBlur`, `MosaicPixelate`, `AnatomicalSilhouetteOverlay`, `VirtualClinicalDrape`, or `RegionMask` selectable independently per FMA anatomical zone (e.g., pelvic/genital, mammary, surgical cavity).
     - **State-Triggered & Temporal Rules**: Rules may be permanent or automatically triggered by active physiological states/actions (e.g., smoothly engaging Gaussian blur over exposed anatomy strictly during excretory or clinical events, then fading cleanly back out), and can export dual synchronized streams (archival unredacted + redacted presentation video) from a single simulation pass.

4. **Native-Desktop-First 5-Tier Hardware Scalability Matrix (`HardwareQualityProfile`)**:
   - **Native Desktop Priority**: Peak real-time and offline performance targets the native C++26 Vulkan/DX12/Metal desktop executable (unrestricted host RAM/VRAM, async compute queues, subgroup operations, hardware video encoders, and multi-GPU/NUMA orchestration). WebGPU WASM serves as a portable accessible tier.
   - **Granular Quality Tiers & Auto-Governor** (auto-benchmarked at launch with per-subsystem overrides so physics fidelity and visual shading can be scaled independently):
     - **Tier 0 (`Web / Entry iGPU`, `24-30 FPS` @ `720p-1080p` dynamic + temporal upscaling)**: Rasterized PBR + screen-space GI/SSS approximation, `LOD1/2` skin/cloth, `2.5D` shallow fluids, compact stain atlas, analytical background physiology.
     - **Tier 1 (`Modern Laptop iGPU`, e.g., Intel Iris Xe / Radeon 780M / Apple M-series @ ~4 GHz CPU, `>= 24-30+ FPS` @ `1080p`)**: Hybrid raster + quarter/half-res `QuasiRay++` barycentric surfel GI with spatiotemporal denoising, `LOD0` hero skeleton + XPBD skin, localized active-ROI `pe_fluids`, real-time cloth + `512x512` textile stain/wetting physics — delivering maximum practical real-time realism on integrated laptops.
     - **Tier 2 (`Mainstream Discrete GPU`, e.g., RTX 3060/4060 / RX 7700 XT, `60 FPS` @ `1080p-1440p`)**: Full-res `QuasiRay++` multi-bounce GI + 3D RGB dipole SSS, real-time 3D GPU PBF fluids (`100K+` particles), ribbon/strand FOSS hair, full garment/chain dynamics.
     - **Tier 3 (`Flagship Single GPU`, e.g., RTX 4090 / RTX 5090 `32 GB VRAM`, `60-120 FPS` @ `4K`)**: Real-time path-traced `QuasiRay++` + ReSTIR DI/GI, volumetric 3D spectral transillumination (Section 3.15), `100K+` per-strand FOSS hair simulation, full-continuum XPBD/MPM soft tissue, `500K-1M+` fluid particles, and `2048x2048` textile stain/wicking across multiple hero bodies.
     - **Tier 4 (`Multi-GPU & High-Core Multi-CPU Workstation / Render Node`, `2-8x GPUs` + high-core-count CPUs)**: Supports **Pipeline-Parallel Real-Time Mode** (GPU 0 dedicated to `QuasiRay++` GI/denoising; GPU 1 dedicated to MPM/XPBD tissue, hair, cloth, and `pe_fluids`; GPU 2+ for crowd bodies and live synthetic X-Ray/CT/MRI/Ultrasound rendering), **Tile/Frame-Parallel Offline Mode** for near-linear `N*` speedup on `8K60` renders, and **NUMA-aware CPU worker pools** for multi-year endocrine ODEs, procedural SDF/BVH builds, and crowd habit AI.

### 3.22 Form-Fitting Hyperelastic Garment Conforming, Dynamic Textile Tearing & Unified Multi-Mode Camera Director
To ensure tight elastic apparel behaves identically to real cloth over living deformable anatomy and that every external or internal phenomenon can be inspected effortlessly:

1. **Form-Fitting Hyperelastic Garments & Two-Way Soft-Tissue Compression (`GarmentElastomechanics`)**:
   - Form-fitting stretch garments (high-elastane leggings, compression wear, bodysuits, stockings, fitted undergarments) use **anisotropic hyperelastic membrane + bending models** (calibrated warp/weft/bias stiffness, up to `200-400%` recoverable stretch, reinforced stitched seam lines, and stretch-dependent **optical sheer/thinning** where stretched knit increases light transmission over convex surfaces).
   - **True Two-Way Laplace Compression (`P = T / R`)**: Rather than static shrinkwrapping, tensioned fabric physically compresses and shapes underlying adipose, muscle, breast, gluteal, and pelvic soft tissues, conforms naturally into anatomical contours or bridges concavities strictly according to real local tension (`T`), friction (`mu`), and curvature (`R`), and imprints transient viscoelastic waistband/seam indentations onto skin after doffing.
2. **Physical Textile Yield, Seam Failure & Dynamic Tearing (`TextileTearSolver`)**:
   - Every fabric weave, knit, elastic band, and stitched seam carries physical **ultimate tensile strength (`N/m`), Elmendorf tear propagation energy (`G_c`, J/m^2), yield strain, and notch-sensitivity** (distinguishing woven ripstop/denim, jersey/elastane knit, lace, and stitched seams).
   - Under forceful pulling, snagging, extreme morphological expansion, or high-force user/agent manipulation:
     - Sub-threshold force stretches fabric elastically (showing realistic sheer thinning and stitch-seam gapping) without rupturing if applied force cannot overcome `sigma_ult`.
     - Exceeding yield causes irreversible plastic bagging or snapped individual seam threads.
     - Exceeding fracture/tear energy (`sigma_1 > sigma_ult` or `G > G_c`) triggers **live topological cloth mesh splitting** along principal stress normals, grain lines, or seam tracks — producing physically driven tears, knit laddering/runs, frayed edge strands, and realistic elastic recoil of torn panels.
3. **Unified Multi-Mode Camera & Observation Director (`CameraDirectorSystem`)**:
   - Unifies free exploration, clinical inspection, internal organ tracking, embodiment, and cinematography into composable camera modes:
     - **Free-Flight 6-DoF Observer (`FreeFlyCamera`)**: Smooth inertial or instant 6-DoF navigation spanning `mm/s` micro-inspection to `m/s` room-scale motion with cursor-anchored speed scaling and roll lock/unlock.
     - **External & Internal FMA Organ/Structure Tracker (`OrganTargetTrackCamera`)**: Locks onto and orbits any named external or internal anatomical landmark/organ (e.g., individual vertebra, heart valve, ovary, muscle belly, peripheral nerve, nail matrix, active fluid bolus) in its live moving local coordinate frame during motion, with optional **Auto-Line-of-Sight Cutaway / Translucent Occluder Peel** to view deep organs unobstructed.
     - **Endoscopic & Intraluminal Modes** (Section 3.13): Zero-displacement lumen-constrained flight, virtual spacer, rigid/deformable instrument probes, passive bolus peristalsis, and anatomical surface anchors.
     - **Direct Embodiment Modes** (Section 3.16): True binocular **First-Person Retinal POV** (blink, HDR pupillary adaptation, gaze) and **Third-Person Interactive Follow**.
     - **Orthographic Clinical Planes (`ClinicalOrthoCamera`)**: Parallel-projection AP, PA, Lateral, Axial, Coronal, and Sagittal views synchronized with millimeter/goniometer calibration overlays and live cutaway slicing.
     - **Multi-Viewport Split-Screen & Picture-in-Picture (`MultiCamRig`)**: Arbitrary simultaneous viewports (external 3D + internal organ cutaway + live synthetic X-Ray/CT/MRI/Ultrasound + macro contact zoom), each with independent `RenderPrivacyFilter` rules (`3.21.3`) and simultaneous recording in `OfflineRenderOrchestrator` (`3.21.2`).
     - **Cinematic Spline & Optical Rig (`SplineDollyTrackCamera`)**: Keyframed spline paths, physical lens focal length and depth-of-field (`f/1.4-f/22`), automatic FMA target rack-focus, turntable, and macro-microscope inspection presets.
4. **Three-State Garment Presentation & Physics-Active Invisible Clothing Inspection (`GarmentPresentationMode`)**:
   - Every adult body supports **three top-level garment presentation states** plus per-layer visual overrides:
     - **`Unclothed` (Default in `BS_EDITION=FULL`)**: Zero garment meshes in physics or rendering; bare skin interacts directly with air, gravity, light, and fluids. Structurally disallowed at compile time in `BS_EDITION=CENSORED`.
     - **`ClothedVisible` (Partial / Full / Custom Apparel)**: All worn garments participate in full coupled physics (XPBD/FEM hyperelastic stretch, Laplace skin compression `P = T/R`, friction/chafing, fluid wicking/staining, chain/hardware coupling, dynamic tearing) and render visibly.
     - **`ClothedPhysicsHidden` (Clothed in Physics, Visually Hidden / Ghosted in Renderer)**: All worn garments remain **100% active in the biomechanics, soft-tissue compression, microclimate thermal/sweat trapping, capillary fluid absorption, shear-friction/chafing, and optical-occlusion solvers**, while the renderer hides the fabric (`opacity = 0.0`) or displays diagnostic overlays (`TranslucentGhost` `0.0-0.35`, `Wireframe`, or `ContactPressureHeatmap`). This lets students, clinicians, and ergonomists inspect exact subcutaneous tissue displacement, waistband/strap indentations, cutaneous blanching/ischemia under compression garments, breast/pelvic support mechanics, and sweat/chafing directly beneath clothing without removing the clothing's physical forces.
   - **Compile-Time Edition Invariant (`BS_EDITION=CENSORED`)**: In `CENSORED` builds, outer garments (shirts, trousers, skirts, compression sleeves, footwear, jackets) may freely use `ClothedPhysicsHidden` to study under-garment mechanics, while the structurally locked base underwear layer enforces `resolve_garment_layer_opacity(...) == 1.0` (never visually hidden). In `FULL` builds, every garment layer can independently switch between `Visible`, `TranslucentGhost`, `PressureHeatmap`, and `HiddenPhysicsActive`.
5. **Initial Prototype White Apparel Baseline, Knee-Length Skirt & Biomechanical Footwear (`FootwearBiomechanics`)**:
   - **Neutral White Prototype Apparel & Knife-Pleated Knee-Length Skirt**: Initial garment sets default to **matte clinical white** (`linear RGB ~ [0.92, 0.92, 0.91]`) to simplify initial physics/rendering calibration, highlight fold shading and Laplace compression geometry, and maximize visual legibility of multi-species capillary wetting and soil/stain dynamics (`3.21.1`). The default skirt is a **knee-length knife-pleated skirt** (`SkirtStylePreset::KnifePleated`, hem at mid-patella, configurable `pleat_count`, default `28`) modeled with **anisotropic non-zero dihedral hinge rest angles** (`+/-160 deg` alternating mountain/valley crease edges in the XPBD cloth solver) rather than baked normals — so pleats physically fan open under leg stride, sitting, spinning, or wind, experience realistic moisture/compression crease relaxation, and interact cleanly with the optional metallic side chain hardware.
   - **Biomechanical Footwear & Foot-in-Shoe Coupling (`FootwearPreset` / `FootwearSpec`)**: Supports `Barefoot` (default indoors/home/hospital exam), `SocksOnly`, `EverydaySneakers`, `LaceUpBoots` (structured ankle collar, lug outsole, reinforced toe box), `ClinicalSlipOn`, and `CustomFootwear`. Footwear participates in full biomechanics: heel-to-toe drop (`mm`) alters ankle plantarflexion, Achilles strain, and lumbar lordosis; sole stack & cushioning compliance modulate ground-reaction impact forces (GRF) during walking/running/factory work; toe-box width couples directly to Wave 2 `PedalRaySpec` first-ray hallux mechanics; enclosed shoe microclimate feeds sweat/moisture and dermatophyte susceptibility (`3.19`). Footwear honors `ClothedPhysicsHidden`, allowing full inspection of 28-bone CT foot biomechanics and arch loading inside an invisible boot or shoe.

### 3.23 Live Action Interruption/Reassignment, Action Plan Composer, Photorealistic Osteology Micro-Surface & Interactive Single-Bone Reference Atlas
To make autonomous living control effortless and elevate skeletal modeling from accurate macro-geometry to true photorealistic, reference-verifiable osteology:

1. **Live Action Interruption, Immediate Reassignment & Action Plan Composer (`ActionInterruptAndPlanEngine`)**:
   - Extends `HabitUtilityScheduler` (Section 3.20) with full interactive and programmatic runtime control over any active body in the scene:
     - **Interrupt Modes**: `GracefulInterrupt` (safely sets down held objects, restores bipedal/seated balance, and cleanly terminates current motor primitive) vs `ImmediateHardAbort` (instantaneous motor release with physically authentic consequences such as object drop, fluid spill, or momentum carry-through).
     - **Immediate Action Reassignment**: User or script can inject any action template from `research/behavioral_action_ontology.json` (with custom posture, laterality, style, force, target object, duration, and pain compliance mode) to preempt the current task on the very next physics step.
     - **Multi-Step Action Plan Composer (`ActionPlanQueue`)**: Supports authoring, reordering, saving, and hot-editing sequential or conditional daily/clinical action plans (linear queues, recurring loops, wall-clock triggers, and state-conditioned branches such as soil-triggered garment washing or pain-triggered posture switching).

2. **Photorealistic Procedural Osteology Surface & Material Pipeline (`OsteologyPhotorealism`)**:
   - Eliminates smooth plastic appearance on bare bones via procedural multi-scale micro-relief and physically grounded bone optics in `pe_gi`:
     - **Anatomical Micro-Relief & Landmarks**: Jagged interlocking cranial sutures (coronal, sagittal, lambdoid, squamous), longitudinal Haversian/osteon periosteal striations along diaphyses, localized vascular nutrient foramina, roughened fibrocartilaginous muscle/ligament enthesis ridges (linea aspera, deltoid tuberosity, iliac crest, gluteal lines, tibial tuberosity, mastoid), and exposed porous trabecular honeycombing on sectioned/metaphyseal surfaces.
     - **Optical & Anatomical Material Variation**: Spatially varying cortical ivory-cream albedo, subtle warm amber-ochre marrow subsurface scattering through thinner bone zones (iliac fossa, scapular blade, epiphyses, rib shafts), darkened micro-cavity occlusion inside foramina and sutures, smooth bluish-white hyaline articular cartilage caps over joint surfaces (humeral/femoral heads, condyles, glenoid, acetabular lunate), and high-specularity slightly translucent dental enamel.

3. **Interactive Single-Bone Osteology Inspector & Reference Cross-Link Atlas (`InteractiveBoneAtlasViewer`)**:
   - Provides a dedicated interactive 3D inspection mode (both standalone and integrated into the main simulator UI) allowing users and developers to search, filter, and **isolate any single bone or anatomical sub-region** out of all 206 adult bones and 32 teeth (e.g., *Os pubis / Pubic bone*, *Ilium*, *Ischium*, *C1 Atlas*, *Scapula*, *Scaphoid*, *Talus*, *Maxilla*).
   - Each isolated bone displays live 3D inspection controls (orbit, zoom, orthographic measurement grid, cortical-trabecular cross-section slider, live synthetic X-Ray toggle), parametric sliders (`age`, `sex`, `stature`, `collagen_I`, `parity/pregnancy`), FMA / Terminologia Anatomica identifiers, and **curated external reference links** — binding directly to verified PubMed/PMC/DOI studies in our corpus and open-license reference osteology atlases (e.g., Wikipedia osteology articles and CC-BY-SA **BodyParts3D / Anatomography** reference models) for direct 1-to-1 anatomical validation.

### 3.24 Physical Articulatory Phonation, Aeroelastic Vocal Fold FSI, 3D Vocal Tract Acoustics & Neural Prosody Motor Controller (Zero Black-Box TTS)
Instead of playing pre-recorded clips or black-box neural waveform TTS, the simulator synthesizes adult speech and non-verbal vocalizations **from first-principles biomechanics and aeroacoustics** inside `pe_physics` + `pe_audio`, driven by a compact neural prosody/motor planner:

1. **Parametric Larynx & Aeroelastic Vocal Fold Oscillator (`GlottalFsiSolver`)**:
   - Anatomically models the thyroid cartilage (sexually dimorphic laryngeal prominence angle ~90 deg M vs ~120 deg F), cricoid ring, paired arytenoids, epiglottis, vestibular folds, and multi-layer **vocal folds (*plicae vocales*)** anchored directly to the hyoid bone (`FMA:52749`) and cervical spine (`C3-C6`).
   - **Configurable Phonatory Parameters**: Membranous vocal fold length (`~11-16 mm` adult female -> higher `F0`; `~17-24 mm` adult male -> lower `F0`), thickness, lamina propria/Reinke's space viscoelasticity and collagen/elastin ratios (coupled to `ECMMaterialProfile`, Section 3.7), cricothyroid/thyroarytenoid muscle tension, mucosal hydration viscosity (`pe_fluids` thin film), and clinical pathologies (laryngitis/edema, vocal nodules/polyps, unilateral fold paresis, presbyphonia atrophy).
   - **Self-Sustained FSI Oscillation**: Respiratory subglottal pressure `P_sub(t)` drives airflow `U_g(t)` through a body-cover multi-mass/continuum aeroelastic oscillator capturing Bernoulli intraglottal suction, vertical mucosal-wave phase lag, collision impact stress (feeding vocal fatigue/nodule damage metrics in Section 3.5), and turbulent aspiration/whisper sources. Supports live clinical **laryngeal videostroboscopy** via Section 3.13 endoscopic cameras.

2. **Live 3D Vocal, Oral & Nasal Tract Acoustic Resonator (`VocalTractAcousticSolver`)**:
   - Extracts the live cross-sectional area function `A(x, t)` and branching side-cavities directly from the moving 3D pharynx, tongue musculature, articulated mandible, **32 individual teeth** (dental/sibilant constrictions), lips, velopharyngeal port (soft palate), and nasal/sinus cavities (including nasal congestion swelling during upper-respiratory illness).
   - Synthesizes real-time `48 kHz` audio in `pe_audio` via coupled **1D/2D/3D acoustic waveguides (Kelly-Lochbaum / FDTD)** with localized aeroacoustic fricative/plosive turbulence sources, lip/nostril radiation impedance, and chest/cranial bone-conduction resonance — so any anatomical edit (jaw geometry, missing tooth, mucosal swelling, vocal fold tension, age) audibly alters timbre, formants, and pitch organically.

3. **Lightweight Neural Linguistic-Prosody & Articulatory Motor Controller (`NeuralProsodyMotorPlanner`)**:
   - Explicitly **never generates audio waveforms**; instead, a compact open-weight neural model (`< 30M` parameters, real-time on CPU) translates text, language-specific phonology (`l10n` grapheme-to-phoneme frontends), communicative intent, and affective state (Section 3.20) into **physiological motor trajectories**: lexical stress, intonation `F0` targets (laryngeal muscle activation), respiratory phrasing (`P_sub` and breath intakes), speech rate/rhythm, and overlapping articulatory gestures (tongue, jaw, lips, velum, glottis).
   - Also unifies non-speech vocalizations directly from physiology: breathing, sighs, coughs, sneezes, laughter, singing vibrato, and nociceptive vocal responses (Section 3.16).

### 3.25 Interactive Population Morphometry, Live Biomechanical Facts & Evidence Explorer (`PopulationEvidenceExplorer`)
Because accurate parametric modeling already requires curated peer-reviewed distributions across adult populations, sexes, and ages, the simulator exposes these quantitative datasets directly to users through a readable, citation-backed **Stats & Facts** interface:
1. **Population Anthropometry & Demographic Reference Tables**: Searchable, interactive distributions (mean, SD, 5th-95th percentiles, live current-body percentile marker) covering stature, cranial & pelvic population morphometry (Howells, ANSUR II, clinical CT pelvimetry), adult reproductive/anatomical anthropometry (e.g., peer-reviewed meta-analyses such as Veale et al. 2015), obstetric parity & multiparity rates, and disease prevalence priors stratified by age, sex, ancestry, and lifestyle — every card citing exact DOI / PubMed URLs.
2. **Live Global, Regional, National & City-Level Demographic Prevalence and Projections (`DemographicPrevalenceEngine`)**:
   - Whenever the user selects or edits any single parameter or joint combination of parameters (sex, age, stature, iris/hair traits, ancestry, BMI/body composition, anatomical variants, pathologies), the UI dynamically computes and displays:
     - **Estimated Living Adult Count & Population Share** matching both each individual parameter and the joint multi-parameter combination (accounting for trait correlations rather than naive independence!).
     - **Multi-Scale Geographic Breakdown**: `Global -> Continent / Macro-Region -> Country -> City / Municipality` wherever census, registry, or municipal epidemiological microdata exist (UN World Population Prospects, Eurostat NUTS-3 / Urban Audit, national bureaus such as Statistics Finland/Estonia/Norway/CSO Ireland, US Census / CDC PLACES, WHO / IHME GBD).
     - **Long-Horizon Demographic Projections (2027 -> 2050 -> 2100)**: Forecasts future headcount and share from the 2027 baseline (`8.35B` humanity) through `2050` (`9.66B`) and `2100` (`10.18B`) for BOTH the selected phenotype/trait cohort (fertility, cohort aging, migration, polygenic allele dynamics) AND humanity as a whole (UN WPP Low / Medium / High fertility variants, global median age trajectory, and regional population share shifts).
3. **Live Parametric Biomechanical Facts**: Dynamically computed from the *currently configured body's* real-time bone geometry, cortical thickness, bone mineral density, muscle physiological cross-sectional area (PCSA), and ligament collagen state:
   - Maximum molar & incisal **bite force** (`N` and `kgf`, derived from masseter/temporalis PCSA and live mandibular lever arm).
   - **Vertebral axial compressive load tolerance** (`L4-L5` / `L5-S1` endplate fracture threshold in `kgf` / `kN`, decreasing realistically with age-related osteopenia/osteoporosis and cortical thinning).
   - Long-bone bending/torsional fracture thresholds (femoral neck, tibial shaft), joint reaction forces in the active pose, and hair tensile holding capacity (Section 3.14).

### 3.26 Coupled Bicycle & Vehicle Suspension Dynamics, Whole-Body Vibration (WBV) & Spinal Micro-Trauma
Extends Section 3.5 (fatigue wear) and Section 3.9 (scene physics) with coupled human-vehicle contact and impact mechanics:
1. **Parametric Bicycle & Seating Classes (`BicycleSuspensionSpec`)**: Models distinct bicycle geometries and compliance chains — `RigidRoad`, `Gravel`, `HardtailMTB`, `FullSuspensionMTB`, `UprightCity`, `AeroTT` — parameterized by frame stiffness, front fork / rear shock spring-damper curves `(k, c, travel_mm)`, tire carcass compliance & inflation pressure (`bar`), crank/cadence kinematics, handlebar reach/drop (governing lumbar flexion angle), and saddle geometry/cutout pressure distribution.
2. **Road Roughness, Bump Impulses & ISO 2631-5 Spinal Dose (`WbvSpinalDamageSolver`)**:
   - Drives wheel-ground contact over procedural or real elevation profiles (ISO 8608 asphalt classes A-E, cobblestones, potholes, curb drops, off-road roots).
   - Propagates vertical & fore-aft shock impulses through tire -> suspension -> saddle -> ischial tuberosities / perineal tissues -> pelvis -> L5-S1 / L4-L5 intervertebral discs.
   - Evaluates **ISO 2631-5 daily equivalent static compressive stress dose ($S_{ed}$)** and cumulative Miner-Palmgren disc annulus/endplate micro-fatigue (Section 3.5) alongside **pudendal neurovascular saddle compression** (detecting perineal ischemia/numbness risk across saddle designs and riding postures), enabling ergonomic optimization of suspension setup, posture, and standing-on-pedals shock absorption.

### 3.27 Closed-Loop Hemodynamics (Blood Pressure & Vascular Tree) and Full Multi-Axis Endocrine System
Provides continuous, closed-loop cardiovascular and hormonal state variables driving perfusion, tissue remodeling, mood/arousal, thermogenesis, and bone density:
1. **0D/1D Closed-Loop Hemodynamics & Arterial Blood Pressure (`HemodynamicVascularSolver`)**:
   - Coupled left/right heart chambers + 55-segment 1D arterial/venous pulse-wave tree + Windkessel microvascular beds.
   - Computes live heart rate (`HR`), stroke volume (`SV`), cardiac output (`CO`), total peripheral resistance (`TPR`), systolic/diastolic/mean arterial pressure (`SBP / DBP / MAP`), venous return, arterial baroreceptor reflex, and **hydrostatic gravity columns ($\rho g h$)** — accurately modeling orthostatic standing shifts, supine/lithotomy venous return, and **0-G microgravity cephalad fluid shift**.
   - Directly drives regional skin blood volume fraction (`SSS` flushing/pallor), erectile/arousal engorgement (Section 3.12), glomerular filtration / urine production rate, and hemorrhagic shock under trauma.
2. **Multi-Axis Endocrine Synthesis, Binding & Clearance Network (`EndocrineOdeNetwork`)**:
   - Explicitly tracks gland synthesis rates, pulsatile/circadian secretion, plasma carrier-protein binding (`SHBG`, `CBG`, `TBG`, albumin -> free bioavailable fraction), tissue receptor activation, negative-feedback loops, and hepatic/renal clearance half-lives across all major axes:
     - **HPA**: CRH -> ACTH -> Cortisol (circadian rhythm, stress, catabolism, immunosuppression).
     - **HPG**: GnRH -> LH / FSH -> Estradiol (`E2`), Progesterone (`P4`), Testosterone (`T`), Inhibin, AMH, hCG, Prolactin, Oxytocin, Relaxin (menstrual cycle, pregnancy, lactation, pelvic ligament laxity, bone density).
     - **HPT**: TRH -> TSH -> T4 / T3 (basal metabolic rate and thermogenesis).
     - **Metabolic, Volume & Calcium/Bone**: Insulin, Glucagon, Leptin, Ghrelin, GH / IGF-1, Epinephrine / Norepinephrine, **RAAS** (Renin-Angiotensin II-Aldosterone) + ADH (Vasopressin) + ANP (long-term blood pressure & fluid balance), **PTH / Calcitriol / Calcitonin** (osteoblast/osteoclast remodeling and cortical bone density), and Melatonin.

### 3.28 Spatially Resolved 3D Bioheat Thermoregulation & Regional Microclimate (`RegionalBioheatSolver`)
Models how each individual adult body heats itself, conserves heat, dissipates heat, and responds locally to cold or heat across specific anatomical regions:
1. **Multi-Node 3D Pennes Bioheat Transfer**: Couples metabolic heat generation ($q_m$, scaled by T3, muscle activity, and regional organ perfusion), arterial-venous countercurrent blood heat exchange ($\rho_b c_b \omega_b (T_a - T)$), tissue conduction through bone/muscle/subcutaneous fat layers (regional adipose insulation varies dramatically by body composition), and surface heat transfer (convection, radiation, evaporation, and solid contact conduction).
2. **Regional Effector Responses & Garment Microclimate Coupling**:
   - **Cold Defense**: Regional arteriovenous anastomoses (AVA) vasoconstriction (fingers, toes, ears, nose cool first, with cold-induced vasodilation hunting oscillations), piloerection, **shivering thermogenesis** (skeletal muscle heat wattage), **brown adipose tissue (BAT) non-shivering thermogenesis** (supraclavicular/paravertebral pads driven by norepinephrine + T3), and local frostbite / core hypothermia injury thresholds.
   - **Heat Defense**: Regional cutaneous vasodilation (visible hyperemic skin flushing), spatially mapped eccrine/apocrine **sweat gland secretion** (forehead, axillae, palms, soles, trunk, groin — feeding liquid sweat directly into garment wetting & evaporative resistance $R_{e,cl}$ in Section 3.21), and heat-exhaustion / hyperthermia risk under high humidity or heavy clothing.

### 3.29 Inverse-Dynamics External Load Mechanics, Joint Pressure Heatmap & Ergonomic Posture/Trajectory Optimizer (`ErgonomicLoadSolver`)
Provides real-time structural load analysis and automated injury-minimizing posture & motion synthesis across static standing, dynamic locomotion, industrial material handling, and microgravity:
1. **Recursive Newton-Euler Inverse Dynamics (RNEA)**: Computes 3D joint reaction forces (`N` / `kgf`), transverse shear, joint torques (`N*m`), muscle-amplified articular & intervertebral disc compression (`L5/S1` intradiscal pressure in `MPa` vs NIOSH `3.4 kN` / `6.4 kN` and age/BMD-scaled endplate fracture limits), plantar `Left/Right %` weight share, and `CoM` projection onto the Base of Support (`BoS`) for arbitrary attached loads (handbag, two-hand box, backpack, shoulder strap, barbell, custom mass, plus dynamic inertial accelerations active in 0-G).
2. **Real-Time Stress Heatmap & Ergonomic Posture/Motion Optimizer**: Maps normalized per-joint load ratios directly onto GPU vertex stress shading (ivory -> amber -> crimson) with 3D force-vector overlays, and solves multi-objective constrained optimization (minimizing `L5/S1` compression/shear, joint effort, and `CoM` balance offset within physiological ROM) for both static load-holding poses and dynamic movement trajectories (coupled to Miner-Palmgren years-to-disc-wear in Section 3.5).

### 3.30 Next-Generation FOSS Strand Hair Architecture (`pe_hair` — Surpassing Legacy NVIDIA HairWorks)
Implemented as a universal, cross-platform (`Vulkan` / `Metal` / `WebGPU`) FOSS module in `progressive-engine` without proprietary tessellation or legacy DX11 bottlenecks:
1. **Discrete Cosserat Elastic Rods (XPBD) + Root Tensile Failure**: Simulates `4,000-16,000` master Cosserat rods on GPU Compute with true bending, **Darboux twist** (preserving `Type 1A` through `Type 4C` coil geometry), and per-follicle root extraction / shaft tensile breaking loads (`N`).
2. **Hybrid Eulerian-Lagrangian MPM/FLIP Hair-Hair Continuum**: Transfers strand velocity, density, anisotropic Coulomb friction, and **`pe_fluids` capillary liquid cohesion** onto a 3D grid in `O(N)` — enabling realistic self-volume preservation, braids/tangles/combing, wet hair clumping/dripping, and authentic **0-G microgravity halo dispersion**.
3. **150,000+ GPU Compute Strands, Visibility Buffer & Melanin Dual-Scattering (`Chiang et al. 2016`)**: Generates full cylindrical ribbons (scalp, brows, lashes, body hair, vellus fuzz) in GPU Compute with screen-space coverage clamping, Visibility-Buffer + Stochastic Alpha-to-Coverage + TSR rendering, and biological **eumelanin/pheomelanin + medulla + sebum/wetness** dual-scattering (with unbiased multi-bounce path tracing in `QuasiRay++` and offline 8K60 mode).

### 3.31 Structural, Neoplastic, Metabolic & Inflammatory Adult Skeletal Pathologies (`SkeletonPathologyEngine`)
Models adult osteologic diseases directly in C++26 3D geometry (`src/anatomy/skeleton_pathology.{h,cpp}`), Beer-Lambert X-Ray Hounsfield attenuation, axial/sagittal/coronal cutaway inspection, and live RNEA fracture-mechanics (`ErgonomicLoadSolver` & `BiomechanicalFacts`):
1. **Primary Malignant Bone Cancer — Osteosarcoma (`ICD-11 2B51.0`)**: Synthesizes destructive metaphyseal remodeling on distal femur (~40% site) or proximal tibia (~18% site), including an asymmetric extra-osseous lobulated `NeoplasticOsteoid` mass, 44–72 radiating 3D **sunburst periosteal spicules**, reactive **Codman's triangle** periosteal elevation cuffs, and an internal necrotic `OsteolyticLesion` medullary cavity revealed on cutaway slicing (grounded in `PMID:36481668`, `PMID:17244349`, `PMID:20213383`, `PMID:1069603`). Slashes affected femoral/tibial fracture tolerance (`-55%` to `-76%`), computes live **Mirels pathologic fracture risk scores (`7-11/12`)**, and triggers crimson pathologic-fracture danger warnings in `Loads`.
2. **Multiple Myeloma (`ICD-11 2A83.1`)**: Multi-focal punched-out osteolytic cavities (`OsteolyticLesion`) across calvarium (**"raindrop skull"**), spine, pelvis, and proximal femora without reactive sclerosis (`PMID:38468661`, `PMID:29429912`, `PMID:40956405`), sharply degrading vertebral and femoral fracture limits.
3. **Metabolic, Deformity, Inflammatory & Degenerative Osteology**:
   - **Severe Osteoporosis (`ICD-11 FB83.1`)**: WHO `T-score <= -2.5`, cortical thinning, radiolucent "picture-frame" attenuation, and Genant anterior thoracic (`T6-T11`) wedge compression fractures (`PMID:38107796`, `PMID:33454384`).
   - **Adult Scoliosis (`ICD-11 FA70.0`)**: Configurable 3D coronal S-curve (`Cobb 10-65 deg`) with coupled Nash-Moe axial vertebral rotation, rib hump asymmetry, and asymmetric `L5/S1` disc shear (`PMID:27630444`, `PMID:31828343`).
   - **Ankylosing Spondylitis (`ICD-11 FA92.0`)**: Continuous marginal `SyndesmophyteOssification` bridges forming **"Bamboo Spine"**, sacroiliac ankylosis, rigid spinal ROM restriction inside posture optimization, and chalk-stick spinal fracture fragility (`PMID:19299108`, `PMID:10875317`).
   - **Hip/Knee Osteoarthritis (`ICD-11 FA00.0`)** & **Paget's Disease of Bone (`ICD-11 FB85.0`)**: Marginal periarticular osteophyte spurs with dense subchondral sclerosis (`PMID:35672094`, `PMID:8978176`), and anterior-lateral **"saber shin"** tibial bowing with hypertrophic mosaic cortex (`PMID:27252741`).

### 3.32 Multi-Scale Nervous System, Myelinated Electrophysiology & Neurotoxicology (`NeuroElectrophysiologyEngine` — Phase 3+ Architecture)
Scheduled for Phase 3/4+ implementation (after Phase 2 osteology completion), modeling central, peripheral, and autonomic neural signaling down to myelin integrity, conduction velocity, and molecular channel block:
1. **Anatomical Neural Graph (CNS + PNS + ANS)**:
   - Explicit 3D routing of spinal cord segments (`C1-Co1`, dorsal horn laminae I-X gating, ascending spinothalamic / dorsal-column medial-lemniscal tracts, descending corticospinal & PAG/RVM pain-modulation pathways), brainstem nuclei, all 12 pairs of **cranial nerves (`CN I-XII`)**, cervical/brachial/lumbar/sacral/**pudendal** plexuses, major peripheral nerve trunks, exact **dermatome and myotome maps**, and sympathetic / parasympathetic / enteric autonomic innervation.
2. **Myelin Sheaths, Axon Fiber Spectra & Saltatory Conduction (`CableMyelinSolver`)**:
   - Classifies every nerve trunk by physiological fiber-class spectrum, myelin thickness (`g-ratio ~ 0.60`), internodal spacing, Nodes of Ranvier, and real **action potential conduction velocity**:
     - `A-alpha` (`80-120 m/s`, heavily myelinated): skeletal motor efferents & muscle-spindle / Golgi tendon proprioceptors.
     - `A-beta` (`35-75 m/s`, myelinated): discriminative touch, vibration, pressure (Merkel, Meissner, Pacinian, Ruffini).
     - `A-delta` (`5-30 m/s`, thinly myelinated): fast sharp/pricking pain, acute cooling (`TRPM8`), rapid withdrawal reflexes.
     - `B` (`3-15 m/s`, thinly myelinated): preganglionic autonomic fibers.
     - `C` (`0.5-2.0 m/s`, unmyelinated): slow burning/aching/visceral pain, warmth, itch, postganglionic autonomic, and **affective C-tactile (`CT`) pleasure fibers**.
   - Models membrane electrophysiology (**Hodgkin-Huxley / multi-channel ion conductance**: `Na_v1.7/1.8/1.9`, `K_v`, `Ca_v`, depolarization threshold, absolute/relative refractory periods) and **demyelinating / compressive conduction failure** (Multiple Sclerosis CNS plaques, Guillain-Barre PNS Schwann-cell loss, diabetic length-dependent neuropathy, ischemic tourniquet / nerve-entrapment block -> measurable conduction slowing, temporal dispersion, and phase block).
3. **Neurotoxins & Neuropharmacology (`NeurotoxinChannelModel`)**:
   - Mechanistic binding kinetics onto ion channels, presynaptic SNARE proteins, and synaptic receptors:
     - **Voltage-Gated `Na+` Channel Blockers**: Tetrodotoxin (`TTX`), saxitoxin, and local anesthetics (lidocaine, bupivacaine -> selective small-fiber sensory block before motor block).
     - **Presynaptic Vesicle / SNARE Neurotoxins**: Botulinum neurotoxin (cleaves `SNAP-25`/synaptobrevin -> neuromuscular ACh block & flaccid paralysis); Tetanospasmin (retrograde transport blocking spinal `GABA`/`glycine` inhibitory interneurons -> spastic rigidity).
     - **Cholinergic & Postsynaptic Toxins**: Organophosphates / acetylcholinesterase (`AChE`) inhibitors (cholinergic crisis, fasciculations, miosis, bronchorrhea); alpha-bungarotoxin / curare (`nAChR` blockade).
     - **TRP / Nociceptor Agonists & Systemic Neurotoxicants**: Capsaicin (`TRPV1` burning & desensitization), menthol (`TRPM8`), allyl isothiocyanate (`TRPA1`), ethanol, heavy metals, and hypoxic/metabolic encephalopathy.

### 3.33 Multi-Modal Nociception, Local Pleasure / Hedonic Valence Scale & Complete Sensory Suite (`SomatosensoryHedonicEngine` — Phase 3+ Architecture)
Extends Section 3.16 and 3.19 from a single pain indicator into a spatially resolved, multi-dimensional sensory, nociceptive, and hedonic field evaluated across every millimeter of skin, mucosa, muscle, viscera, and joint capsule:
1. **Multi-Dimensional Pain Qualities (Distinct Orthogonal Channels)**:
   - Separately tracks intensity, onset latency, and spatial body-map distribution for:
     - **Sharp / Pricking / Cutting (`A-delta`)** acute somatic pain (pinpoint localization, immediate withdrawal reflex).
     - **Dull / Throbbing / Burning / Aching (`C`-fiber)** slow somatic pain (poorly localized, persistent).
     - **Deep Visceral / Colicky / Distension** pain (hollow organ stretch, uterine/bowel/ureteral spasm, ischemia).
     - **Ischemic / Acidotic (`ASIC3` / lactate)** cramping pain during hypoxia, vascular compression, or muscle fatigue.
     - **Inflammatory Hyperalgesia & Allodynia** (prostaglandin E2, bradykinin, histamine, NGF lowering receptor thresholds so light touch or normal temperature triggers pain).
     - **Neuropathic Pain** (paroxysmal electric-shock, shooting radiculopathy, burning paresthesia, numbness from myelin/axon injury).
     - **Spinal-Segmental Referred Pain** (viscerosomatic dorsal-horn convergence mapping, e.g., myocardial ischemia -> `T1-T4` left arm/jaw; diaphragmatic irritation -> `C3-C5` shoulder; renal colic -> `T10-L1` flank/groin).
     - **Congenital Insensitivity to Pain** (`SCN9A / Na_v1.7` loss-of-function: mechanical tissue tearing still occurs physically without protective pain gating).
2. **Spatially Resolved Local Pleasure / Hedonic Valence Scale (`LocalHedonicField`)**:
   - Maintains both a bidirectional **Local Hedonic Valence Scale** (`[-100 severe pain .. 0 neutral .. +100 peak pleasure]`) and orthogonal local sub-channels on every surface and internal sensory node:
     - **Affective C-Tactile (`CT`) System**: Unmyelinated low-threshold afferents in hairy skin maximally activated by gentle skin-temperature stroking (`1-10 cm/s`, `~32 C`), driving insular warmth, parasympathetic calm, and oxytocin release.
     - **Erogenous & Genital Corpuscular Afferents** (genital tissues gated strictly by `BS_EDITION=FULL`): Krause / genital end-bulbs, Pacinian/Meissner endings, and pudendal/pelvic/hypogastric afferents integrating stroke pressure, frequency, lubrication friction, and vascular engorgement into continuous local pleasure, arousal plateau, neuromuscular reflex orgasm, and post-orgasmic refractory sensitivity shifts.
     - **Thermal Comfort, Proprioceptive Relief & Sensory Overload / Tickle**: Distinguishes pleasant warmth/cooling, massage/stretching myofascial relief, and pruritus/tickle/overstimulation thresholds, with central descending modulation from beta-endorphins, dopamine, serotonin, oxytocin, cortisol, and local inflammation.
3. **Complete Special & Somatic Sensory Integration**:
   - **High-Resolution Cutaneous Tactile Array**: Merkel discs (static edge/form acuity down to fingertip two-point discrimination `~2 mm`), Meissner corpuscles (light flutter & grip micro-slip), Pacinian corpuscles (`60-400 Hz` deep vibration), Ruffini endings (tangential skin stretch), and hair-follicle plexus mechanoreceptors.
   - **Thermoreception, Proprioception, Vestibular & Interoception**: Spatial `TRPM8`/`TRPV1-4` temperature sensation; muscle-spindle length/velocity + Golgi tendon force + joint-capsule angle proprioception; semicircular-canal angular acceleration & otolith linear/gravity sensing (driving **0-G microgravity spatial disorientation & space motion sickness**); visceral interoception (bladder/rectal fullness, gastric satiety, thirst osmoreception, air hunger/CO2 chemoreception, cardiac awareness); plus vision, middle-ear/cochlear audition (coupled to our 6 OpenEar `125 um` auditory ossicles), olfaction, and gustation.

### 3.34 Trauma Severity Scoring, Survival Prognosis & Virtual Automotive Crash-Test Coupling (`TraumaSurvivalEngine` — Phase 3+/6 Architecture)
Enables Body Simulator to serve directly as a high-fidelity human biomechanical surrogate inside virtual automotive crash tests (e.g., `DriveSim` on `progressive-engine`), occupational falls, blast/impact forensics, and emergency-medicine triage training:
1. **Standardized Biomechanical & Clinical Injury Metrics**:
   - **Region-Specific Clinical Scoring**: Computes live **AIS (Abbreviated Injury Scale, 1-6)** across Head/Brain, Face, Neck/Spinal Cord, Thorax, Abdomen/Pelvis, Extremities, and External/Skin, aggregating into **ISS (Injury Severity Score, 0-75)** and **NISS (New Injury Severity Score)**.
   - **Automotive Crash-Test Biomechanics**: Evaluates **HIC-15 / HIC-36 (Head Injury Criterion)** and **BrIC (Brain Injury Criterion)** from 6-DoF skull linear + angular accelerations (predicting concussion, diffuse axonal injury, and subdural hematoma), **Nij (Neck Injury Criterion)** across `C1-C7`, **Thoracic Viscous Criterion (`V*C`)** & sternal deflection (rib fracture cascade, flail chest, pneumothorax, pulmonary/myocardial contusion, traumatic aortic transection), and **pelvic/femoral/tibial fracture impulse limits** coupled to age/BMD/pathology (Section 3.31).
2. **Mechanistic Time-Dependent Survival & Rescue Probability ($P_{\text{survival}}(t, \text{env})$)**:
   - Driven directly by coupled physiological state rather than static lookup tables: **ATLS Class I-IV hemorrhagic shock** (`HemodynamicVascularSolver` MAP/blood volume decline), airway patency / aspiration / tension pneumothorax (`SpO2` & `PaCO2` collapse), intracranial pressure (`ICP`) herniation, cardiac tamponade, hypothermia/coagulopathy triad, and **RTS / TRISS** baseline calibration.
   - Evaluates live survival curves across configurable rescue/environmental scenarios: **No Aid (Wilderness/Solo)**, **Bystander First Aid** (tourniquet, airway positioning, CPR), **EMS Golden Hour** (`5 / 15 / 30 / 60 min` arrival), **Level I Trauma Center** (massive transfusion, emergent thoracotomy/craniotomy/laparotomy), and **Spaceflight / Microgravity** (constrained onboard surgical capability and delayed evacuation).

### 3.35 Incompressible Muscular Hydrostat Tongue Biomechanics (`LinguaHydrostatModel` — Phase 4+ Architecture)
Models the adult human tongue (`Lingua`) as a true **constant-volume 3D muscular hydrostat ($\det(\mathbf{F}) = 1$)** — an organ with zero internal skeleton whose elongation, curling, flattening, speech articulation, and swallowing emerge purely from orthogonal antagonistic muscle fiber contraction against incompressible intracellular fluid:
1. **Anisotropic Hyperelastic Tetrahedral FEM + 8 Paired Muscle Fiber Fields**:
   - **4 Intrinsic Muscles** (shape control via local fiber-direction active Cauchy stress $\sigma_a \mathbf{a}\otimes\mathbf{a}$): *Superior longitudinal* (dorsiflexes tip & shortens), *Inferior longitudinal* (ventroflexes tip), *Transversus linguae* (narrows & protrudes/elongates by constant-volume hydrostatic coupling), and *Verticalis linguae* (flattens & widens).
   - **4 Extrinsic Muscles** anchored directly to our C++26 CT skeleton (`Mandible` mental spines, `Hyoid` body/greater cornua, `Temporal` styloid process, soft palate): *Genioglossus* (fan-shaped primary protruder & upper-airway dilator — loss of tone models obstructive sleep apnea / supine airway obstruction), *Hyoglossus* (depresses & retracts), *Styloglossus* (elevates & retracts for bolus propulsion), and *Palatoglossus* (elevates posterior root & narrows oropharyngeal isthmus).
   - **Structural Restraints**: Median fibrous *septum linguae*, submucosal lingual aponeurosis, and *frenulum linguae* (configurable length/elasticity including ankyloglossia / tongue-tie limits).
2. **Mucosal Papillae, Saliva Film, 5-Cranial-Nerve Innervation & Dental/Speech Coupling**:
   - **Surface & Fluid Film**: Filiform (mechanical friction/bolus grip), fungiform, foliate, and circumvallate papillae with taste-bud chemo-transduction (sweet, salty, sour, bitter, umami), coated by thin-film viscoelastic saliva from `pe_fluids`.
   - **Five-Nerve Neuromuscular Control**: `CN XII` (hypoglossal motor — unilateral lesion causes ipsilateral deviation on protrusion), `CN V3` (lingual nerve: high-resolution mechanoreception, thermoreception, nociception & local hedonic pleasure over anterior 2/3), `CN VII` (chorda tympani taste, anterior 2/3), `CN IX` (posterior 1/3 taste, general sensation & gag reflex), and `CN X` (epiglottic root & palatoglossus).
   - **Vascularity, Speech & Crash-Test Contact**: Paired deep lingual arteries (`A. lingualis` — high-flow hemorrhage under laceration/bite trauma), direct contact with `UpperDentition16` / `LowerDentition16` & palate (real tongue-bite injury under mandibular crash impact, chewing bolus positioning, pharyngeal swallowing phases, and coupled articulatory acoustics with the vocal-fold synthesizer!).

### 3.36 Multi-Scale Micro-Osteology: `125 um` Petrous Temporal Pyramid & Endocranial Skull-Base Canals (`SkeletonTemporalMicro`)
Bridges macroscopic whole-body clinical CT (`1-1.5 mm` OpenSkeleton SSM) with sub-millimeter surgical osteology (`0.125 mm` OpenEar micro-sliced temporal bones + parametric C++26 endocranial canals in `src/anatomy/skeleton_temporal_micro.{h,cpp}`):
1. **Petrous Temporal Pyramid (`TemporalPetrousMicroRight`, `Pars petrosa ossis temporalis`)**:
   - Registers all 12 real `125 um` micro-sliced `OpenEar` (`CC-BY-4.0`, Zenodo `1473724`) temporal structures inside CT `Temporal_R`: `Malleus`, `Incus`, `Stapes`, `Scala Tympani`, `Scala Vestibuli` + 3 semicircular canals (driving the **`eminentia arcuata`** elevation and optional SCDS roof defect per `PMID:33522990`), `Tympanic Membrane`, `External Auditory Canal`, **`Facial Nerve (CN VII)`** + **`Chorda Tympani`**, **`Cochleovestibular Nerve (CN VIII)`** inside `Meatus acusticus internus`, **`Internal Carotid Artery`** inside `Canalis caroticus` (`PMID:31347511`), and **`Sinus Sigmoideus / Dura`**.
   - Adds parametric petrous apex & surgical landmarks: **`Tegmen tympani`** (configurable thickness `0.15-2.8 mm`), **`Hiatus canalis facialis`** + `Ganglion geniculi` + GSPN groove, **`Canalis musculotubarius`**, **`Impressio trigemini` (`Meckel's cave`)**, ossifying **`Ligamentum petrosphenoidale` (Gruber's ligament)** roofing **`Dorello's canal`** (`CN VI` abducens + inferior petrosal sinus, `PMID:35095019`, `PMID:24294562`, `PMID:30975772`), **`Fossa subarcuata`**, **`Apertura externa aquaeductus vestibuli`** + `Saccus endolymphaticus`, and configurable **`Antrum mastoideum` + `Cellulae mastoideae`** (`Pneumatic` / `Diploic` / `Sclerotic`) coupled to anterior **`Sulcus sinus sigmoidei`** encroachment depth (`4.5-16.0 mm`, `PMID:8891487`, `PMID:25991486`).
2. **Complete Endocranial Skull Base (`CranialBaseCanals`, `Basis cranii interna`)**:
   - Exposes Anterior, Middle, and Posterior Cranial Fossae via calvariotomy cut plane with color-coded neurovascular & bony canal classes (`NeuralCanal`, `ArterialCanal`, `VenousSinusGroove`, `LabyrinthMembrane`, `AirCellCavity`): `Lamina cribrosa` (`CN I`), `Canalis opticus` (`CN II`), `Fissura orbitalis superior` (`CN III, IV, V1`), `Foramen rotundum` (`CN V2`, `PMID:35241388`), `Foramen ovale` (`CN V3`, `PMID:31903352`), `Foramen spinosum` (`A. meningea media`, `PMID:36556942`), `Foramen lacerum` & `Canalis caroticus`, bilateral `Gruber/Dorello` & `125 um` inner-ear labyrinths, `Foramen jugulare` (`CN IX-XI`), `Canalis hypoglossi` (`CN XII`, `PMID:26288545`), and the full **`Confluens sinuum (Torcular Herophili) -> Transverse -> Sigmoid -> Superior/Inferior Petrosal`** venous sinus tree.

### 3.37 Multi-Layer Dental Caries (`ICD-11 DA08.0`) & Multi-Bone Micro-Osteology (`SkeletonMicroBones`)
Extends Phase 2 osteology across adult permanent dentition histology and internal/neurovascular bone micro-architecture (`src/anatomy/skeleton_micro_bones.{h,cpp}`):
1. **Adult Dental Caries (`SkeletalPathologyKind::DentalCaries`, ICDAS II Stages 1-6)**:
   - **Multi-Layer Mandibular First Molar Specimen (`MolarCariesSpecimen`, `FDI 46`)**: Synthesizes an adult permanent 5-cusp mandibular first molar seated inside a cross-sectioned mandibular alveolar bone segment (`PMID:29422476`, `PMID:32893917`): outer `DentalEnamel` (`2650 HU`), tubular `DentalDentin` core (`1750 HU`) with bifurcated mesial and distal roots, vascular coronal `DentalPulp` chamber (`35 HU`) with pulp horns and 3 root canals (mesiobuccal, mesiolingual, distal) narrowing with age via secondary dentin apposition (`PMID:29800639`), `Canalis mandibulae` inferior alveolar nerve below the root apices, progressive occlusal & proximal `CariesLesion` (`65 HU`) flaring laterally along the Dentino-Enamel Junction (DEJ — classic undermined bitewing radiograph profile, `PMID:38450159`, `PMID:31774207`), and periapical alveolar `OsteolyticLesion` (`40 HU`) at ICDAS 5-6 (`PMID:31485423`).
   - **Whole-Arch & Biomechanical Coupling**: Active `DentalCaries` remodels posterior molar crowns on `FullSkeleton206`, `CraniumMandible`, and `Mandible`, and degrades maximal functional molar bite force (`bite_force_factor`, `1.0 -> 0.38`) in `demographics_facts` due to hydrodynamic dentinal/pulpal nociceptive guarding (`PMID:11680189`).
2. **Proximal Femur Wolff's Law Trabeculae, Ward's Triangle & Nutrient Canal (`FemurProximalTrabecular`)**:
   - Exposes internal 3D anisotropic load-bearing trabecular bundles (`BoneMaterialKind::TrabecularArch`) inside clinical CT `Femur_R`: primary compressive columns rising from the medial `calcar femorale` to the superior femoral head dome, primary tensile arches sweeping from lateral subtrochanteric cortex across the superior neck, and secondary compressive/trochanteric bundles framing the low-density central **Ward's Triangle** (`Trigonum Wardi`, `PMID:9807585`, `PMID:9854685`, `PMID:8250992`). Age (`28y -> 82y`) and osteoporosis thin trabecular arches per the **Singh Index** (`Grade 6 -> 2`) and visibly expand Ward's Triangle. Includes the posterior diaphyseal **`Foramen nutricium`** ascending obliquely proximally along `Linea aspera` into the medullary cavity.
3. **Vertebral, Sacral & Mandibular Neurovascular Canals**:
   - `CervicalSpineC1C7`: Bilateral vertebral arteries (`A. vertebralis`) ascending through `C6-C1` `Foramina transversaria`, looping over the `C1` posterior arch (`Sulcus arteriae vertebralis`), plus exiting cervical spinal nerve roots (`Foramina intervertebralia`).
   - `LumbarVertebraL4`: Cauda equina, exiting L4 spinal nerve roots, and posterior vertebral body `Foramen basivertebrale` venous plexus.
   - `SacrumCoccyx`: Internal `Canalis sacralis`, 4 pairs of `S1-S4` sacral nerve roots exiting pelvic/dorsal sacral foramina, and caudal `Hiatus sacralis`.
   - `Mandible`: Bilateral `Canalis mandibulae` inferior alveolar neurovascular bundles from `Foramen mandibulae` (lingula) to `Foramen mentale`.

### 3.38 Deferred Soft-Tissue Joint & Spine Pathologies (Phase 3+ / Milestone 4 Architecture)
Pathologies whose primary pathogenesis depends on synovial capsules, crystal immunology, or hyperelastic intervertebral disc mechanics are intentionally scheduled for Phase 3+/Milestone 4 rather than Phase 2 dry osteology:
1. **Gouty Arthritis (`ICD-11 FA25`)**: Monosodium urate (MSU) crystal nucleation in cooled peripheral synovial fluid (classic 1st MTP podagra, ankle, knee, olecranon), chronic periarticular tophi, Martel's "overhanging edge" juxta-articular bone erosions with preserved joint space, and `NLRP3/IL-1beta` acute inflammatory hyperemia & allodynia.
2. **Intervertebral Disc Herniation (`ICD-11 FA80.4`)**: Coupled to Phase 3 hyperelastic tetrahedral FEM annulus fibrosus & pressurized nucleus pulposus (`Pfirrmann` dehydration + cyclic fatigue accumulation from `ErgonomicLoadSolver`), modeling radial annular fissuring, posterolateral disc bulge/protrusion/extrusion/sequestration, and direct mechanical/inflammatory nerve-root compression (`L4-L5`/`L5-S1` sciatica, `C5-C6` cervical radiculopathy) driving `NeuroElectrophysiologyEngine` conduction block and dermatomal neuropathic pain.

### 3.39 Photorealistic Studio PBR Pipeline (`bs_render`) & `DriveSim.org` Articulated Driver Integration
1. **Unified Native C++26 + WebGL2 Photorealistic Studio Renderer (`src/render/osteology_studio_pbr.{h,cpp}`, `tools/native_studio_render/bs_studio_render.cpp`)**:
   - Single source of truth for all 19 biological tissue optical profiles (`CorticalBone` through `ArticularCartilage = 18`, including hydroxyapatite `DentalEnamel` at `IOR 1.62`, `DentalDentin` roots, pearlescent hyaline `ArticularCartilage` with age yellowing & OA eburnation, and Meindl & Lovejoy 1985 `PMID:4073235` age-dependent cranial suture synostosis).
   - Multi-pass GPU pipeline shared across WebGL2 and native C++26 EGL/GLES 3.2 (with Progressive Engine `fs::encodePng` offline 1080p/4K/8K output): `2048x2048` 16-tap rotated Vogel-disk PCF soft shadows with optical thickness for back-lit thin-bone SSS translucency, MRT HDR + view-normal pass, half-res dual-scale depth-normal SSAO with edge-preserving bilateral blur and multi-bounce colored AO, quarter-res optical bloom, single-gamma Blender 4 AgX filmic tone mapping, and luma-edge FXAA.
   - Supports 4 lighting presets (`Photo Studio`, `Museum Warm`, `Surgical OR`, `Lab Bright`) and 3 GPU quality tiers (`Ultra`, `Balanced`, `Fast`) with automatic `RGBA16F -> RGBA8` fallback so both consumer laptops and high-end multi-GPU workstations render cleanly.
2. **`DriveSim.org` Vehicle Cockpit & Full 27-Bone Hand / 26-Bone Foot Articulation Contract**:
   - Because Body Simulator avatars will be directly embedded into `DriveSim.org` (and other `progressive-engine` games) as live parametric adult drivers and passengers, the Phase 2/3 skeletal rig explicitly extends the 20-joint whole-body hierarchy with a **32-DoF bilateral hand/forearm sub-rig** and **6-DoF pedal foot sub-rig** (total `>= 52` articulated cockpit DoFs):
     - **Forearm Pronation/Supination (`Radius` rotating around `Ulna`)**: True anatomical radioulnar twist (`-85 deg` pronation to `+85 deg` supination) decoupled from humeral axial rotation, mandatory for realistic steering-wheel hand-over-hand shuffle and H-pattern gear shifting.
     - **27-Bone Articulated Hand (`16 DoF` per hand)**: `Wrist` (`flexion/extension + radial/ulnar deviation`), opposable **Thumb** (`CMC1` 2-DoF saddle opposition + `MCP1` + `IP1` — wrapping securely around steering wheel rim or shift knob), and **Index/Middle/Ring/Pinky** (`MCP` 2-DoF flexion & splay + `PIP` + `DIP` — allowing independent index/middle finger extension to flick turn-signal stalks, headlight levers, and steering-column paddle shifters while the remaining fingers maintain rim grip).
     - **26-Bone Pedal Foot Complex (`3 DoF` per foot)**: Talocrural dorsiflexion/plantarflexion, subtalar inversion/eversion, and metatarsophalangeal (`MTP`) toe flexion for progressive throttle/brake/clutch modulation and heel-and-toe downshifts.
     - **Two-Hand Steering IK & Grip Contact Solver**: Procedural hand-over-hand steering wheel re-grasp planner (`9-and-3` / `10-and-2` grip), H-pattern / sequential shifter reach IK, turn-signal / wiper stalk finger reach IK, and cockpit seat/seatbelt/airbag/crash-test biomechanical coupling via `ErgonomicLoadSolver` + future trauma/AIS scoring.

---

- **Parameter Customization**: Fine-grained control from macro somatotype (height, skeletal frame, race/population, age, sex, muscle/fat percentages globally and per anatomical region) down to organ/facial/skeletal details (phalangeal types, palm dimensions, eyelash length/curl/density, vertebral morphology, tooth/gum variations, hair composition, skin pigmentation/nevi, internal anatomical variants).
- **Default Adult Human Baseline (`BodyGenome`)**: Healthy **23-year-old adult Female** (selected strictly `<= 25` prior to age-related pubic symphysis stiffening/narrowing/ossification), **`1.74 m`** stature, **blue eyes** (`IrisColorPreset::Blue`), `NorthernNortheasternEuropean` baseline (Finnish/Estonian/Irish/Norwegian), standing pose, unclothed in `FULL` (or base white underwear in `CENSORED`).
- **Supported Clothing & Independent Per-Foot Footwear**: Prototype white garments (t-shirt, knee-length 28-pleat knife-pleated skirt, pants, base underwear) and `EverydaySneakers` default footwear when clothed. Removing outerwear automatically removes footwear by default (`auto_remove_footwear_with_outerwear = true`), while users can explicitly toggle independent left/right footwear (`footwear_left`, `footwear_right` — e.g., removing a single shoe or wearing mismatched left/right footwear).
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
