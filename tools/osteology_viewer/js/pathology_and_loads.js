// SPDX-License-Identifier: AGPL-3.0-only
// Adult Skeletal & Dental Pathology Engine, Biomechanical Load Solver & Posture Optimizer
"use strict";

// ============================================================================
// Adult Skeletal Pathology, Dental Biofilm & Congenital Anomalies Engine v2
// (Mirrors C++26 bs::anatomy::skeleton_pathology: 24 conditions, 8-layer stack,
//  14-site anatomical plausibility validator & skinned 3D WebGL2 overlay builders)
// ============================================================================
const PATHO_CATALOG = [
  { id: 0,  cat: "all",    name: "Healthy Skeleton", short: "Healthy", sub: "Clear all layers", danger: false, icd11: "None",
    hallmark: "Intact cortical walls, preserved trabecular architecture, clean dental enamel & joint spaces.", pmids: ["36177864"] },
  { id: 1,  cat: "tumor",  name: "Osteosarcoma (Distal Femur)", short: "Osteosarcoma (Femur)", sub: "Sunburst + Codman", danger: true, icd11: "2B51.0",
    hallmark: "Malignant osteoid mass, radiating 'sunburst' periosteal spicules, Codman's triangle & cortical breach (40% primary site).", pmids: ["36481668","17244349","20213383"] },
  { id: 2,  cat: "tumor",  name: "Osteosarcoma (Proximal Tibia)", short: "Osteosarcoma (Tibia)", sub: "Metaphyseal tumor", danger: true, icd11: "2B51.0",
    hallmark: "Aggressive proximal tibial osteoid tumor with sunburst spicules, Codman cuff & cortical destruction (~18% site).", pmids: ["36481668","17244349"] },
  { id: 3,  cat: "tumor",  name: "Multiple Myeloma (Lytic)", short: "Multiple Myeloma", sub: "Raindrop skull / lytic", danger: true, icd11: "2A83.1",
    hallmark: "Sharp punched-out osteolytic lesions ('raindrop skull', vertebrae, pelvis, femora) without reactive sclerosis.", pmids: ["38468661","29429912","40956405"] },
  { id: 4,  cat: "spine",  name: "Severe Osteoporosis", short: "Osteoporosis", sub: "WHO T <= -2.5", danger: false, icd11: "FB83.1",
    hallmark: "Cortical thinning, trabecular rarefaction ('picture-frame' X-Ray) & Genant thoracic wedge kyphosis.", pmids: ["38107796","33454384","27446290"] },
  { id: 5,  cat: "spine",  name: "Adult Scoliosis", short: "Scoliosis (3D)", sub: "Cobb S-curve + twist", danger: false, icd11: "FA70.0",
    hallmark: "3D coronal S-curve (Cobb >= 10 deg) with coupled axial vertebral rotation, rib hump & asymmetric disc shear.", pmids: ["27630444","31828343"] },
  { id: 6,  cat: "spine",  name: "Ankylosing Spondylitis", short: "Bamboo Spine (AS)", sub: "Syndesmophyte fusion", danger: false, icd11: "FA92.0",
    hallmark: "Marginal syndesmophyte ossification fusing discs into a rigid 'bamboo spine' with chalk-stick fracture risk.", pmids: ["19299108","10875317","33826929"] },
  { id: 7,  cat: "spine",  name: "Hip & Knee Osteoarthritis", short: "Osteoarthritis", sub: "Osteophytes + sclerosis", danger: false, icd11: "FA00.0",
    hallmark: "Marginal periarticular osteophytes, joint space narrowing, cartilage fibrillation & subchondral sclerosis.", pmids: ["35672094","8978176","24971870"] },
  { id: 8,  cat: "spine",  name: "Paget's Disease ('Saber Shin')", short: "Paget's Disease", sub: "Tibial bowing", danger: false, icd11: "FB85.0",
    hallmark: "Anterior-lateral 'saber shin' tibial bowing, hypertrophic mosaic woven cortex & ~1% sarcoma risk.", pmids: ["27252741"] },
  { id: 9,  cat: "dental", name: "Dental Caries (Adult Permanent)", short: "Dental Caries", sub: "ICDAS 1-6 (DA08.0)", danger: false, icd11: "DA08.0",
    hallmark: "Radiolucent enamel-dentin demineralization cone flaring laterally at DEJ, occlusal/proximal cavitation (ICDAS 1-6), pulpitis & periapical osteolysis.", pmids: ["38450159","29800639","31774207"] },
  { id: 10, cat: "tumor",  name: "Ewing Sarcoma (Femoral Diaphysis)", short: "Ewing Sarcoma", sub: "Onion-skin lamellae", danger: true, icd11: "2B52",
    hallmark: "Moth-eaten diaphyseal permeative osteolysis with concentric laminated 'onion-skin' periosteal reaction.", pmids: ["35421004","31227719"] },
  { id: 11, cat: "tumor",  name: "Osteochondroma (Exostosis)", short: "Osteochondroma", sub: "Cartilage-capped stalk", danger: false, icd11: "2E83.0",
    hallmark: "Benign pedunculated bony stalk angling away from knee joint with contiguous medullary canal & hyaline cartilage cap.", pmids: ["28783344","30098463"] },
  { id: 12, cat: "tumor",  name: "Cranial Ivory Osteoma", short: "Cranial Osteoma", sub: "Dense frontal dome", danger: false, icd11: "2E83.1",
    hallmark: "Well-circumscribed ultra-dense (~1780 HU) benign cortical ivory dome on the frontal/paranasal outer table.", pmids: ["25847644"] },
  { id: 13, cat: "tumor",  name: "Pelvic Chondrosarcoma", short: "Chondrosarcoma", sub: "Rings-and-arcs mass", danger: true, icd11: "2B50",
    hallmark: "Expansile lobulated iliac wing chondroid mass with pathognomonic 'rings-and-arcs' calcifications.", pmids: ["32248102","29517792"] },
  { id: 14, cat: "dental", name: "Dental Plaque & Calculus (Tartar)", short: "Plaque & Tartar", sub: "Wharton/Stensen + Perio", danger: false, icd11: "DA08.1",
    hallmark: "Conformal cervical bacterial plaque biofilm (~18 HU) + mineralized salivary-duct calculus (~960 HU) & alveolar bone loss.", pmids: ["32609692","29926949"] },
  { id: 15, cat: "dental", name: "Enamel Hypoplasia & Fluorosis", short: "Enamel Hypoplasia", sub: "Linear grooves / mottle", danger: false, icd11: "DA07.1",
    hallmark: "Developmental horizontal hypoplastic enamel grooves & chalky-amber fluorotic mottling bands.", pmids: ["31542989","28973836"] },
  { id: 16, cat: "cong",   name: "Cervical Rib (C7 Supernumerary)", short: "Cervical Rib (C7)", sub: "Thoracic outlet variant", danger: false, icd11: "LB73.20",
    hallmark: "Congenital supernumerary rib articulating with C7 (~0.7% adults); narrows interscalene triangle (TOS risk).", pmids: ["23572357","29262205"] },
  { id: 17, cat: "cong",   name: "Pectus Excavatum (Funnel Chest)", short: "Pectus Excavatum", sub: "Sternal depression", danger: false, icd11: "LB73.0",
    hallmark: "Posterior inward depression of sternum & lower costal cartilages; elevates Haller Index (> 3.25 surgical threshold).", pmids: ["27742388","33199502"] },
  { id: 18, cat: "cong",   name: "Pectus Carinatum (Pigeon Chest)", short: "Pectus Carinatum", sub: "Sternal keel protrusion", danger: false, icd11: "LB73.1",
    hallmark: "Anterior keel-like protrusion of sternum & costal cartilages due to asymmetric costal overgrowth.", pmids: ["30037590"] },
  { id: 19, cat: "cong",   name: "L5 Sacralization (Bertolotti LSTV)", short: "L5 Sacralization", sub: "Castellvi Type IIIb", danger: false, icd11: "LB73.2Y",
    hallmark: "Hypertrophic L5 transverse process fusing to sacral ala (~10% adults), stiffening L5/S1 & overloading L4/L5.", pmids: ["20479764","31746421"] },
  { id: 20, cat: "cong",   name: "Postaxial Polydactyly (6-Finger Hand)", short: "Polydactyly (6th)", sub: "Supernumerary ulnar digit", danger: false, icd11: "LB78.1",
    hallmark: "Congenital articulated 6th postaxial ulnar finger branching from the 5th metacarpal head (~0.15% adults).", pmids: ["26711509","30872793"] },
  { id: 21, cat: "cong",   name: "Radial Longitudinal Hypoplasia", short: "Radial Hypoplasia", sub: "Shortened forearm/drift", danger: false, icd11: "LB99.0",
    hallmark: "Congenital radius underdevelopment with ulnar bowing & radial hand deviation ('radial clubhand' spectrum).", pmids: ["24797265"] },
  { id: 22, cat: "cong",   name: "Developmental Hip Dysplasia (DDH)", short: "Hip Dysplasia (DDH)", sub: "Shallow acetabulum", danger: false, icd11: "LB74.0",
    hallmark: "Shallow steep acetabular roof (LCEA < 20 deg) with superior-lateral femoral head subluxation & early hip OA.", pmids: ["29528971","31082972"] },
  { id: 23, cat: "cong",   name: "Hallux Valgus (Bunion Deformity)", short: "Hallux Valgus", sub: "1st MTP lateral drift", danger: false, icd11: "FA34.0",
    hallmark: "Medial 1st metatarsal deviation + lateral hallux drift (HVA > 15-45 deg) with medial 1st MTP bunion exostosis.", pmids: ["20956108","32920624"] },
  { id: 24, cat: "dental", name: "Deep Cavity & Purulent Abscess (Pus)", short: "Deep Hole + Pus", sub: "Pulp pus + sinus tract", danger: true, icd11: "DA09.6",
    hallmark: "Deep open carious hole breaching the pulp chamber with viscous intradental pus accumulation, periapical abscess (~22 HU) & buccal drainage fistula.", pmids: ["34157305","29422476"] },
  { id: 25, cat: "dental", name: "Dental Filling (Amalgam / Composite)", short: "Dental Filling", sub: "Silver or resin plug", danger: false, icd11: "QA01.2",
    hallmark: "Conformal Class I/II Silver Amalgam (~8500 HU blazing white on X-Ray) or tooth-colored Nanoceramic Composite (~1450 HU) restoration.", pmids: ["33851506"] },
  { id: 26, cat: "dental", name: "Prosthetic Crown & 3-Unit Bridge", short: "Crown / 3-Unit Bridge", sub: "Zirconia, 22k Gold + Endo", danger: false, icd11: "QA01.3",
    hallmark: "Full-coverage Monolithic Zirconia (~3200 HU) or 22k Gold (~14000 HU) crown, optional 3-unit fixed bridge & radiopaque gutta-percha root canals.", pmids: ["34218886"] },
  { id: 27, cat: "dental", name: "Titanium Dental Implant + Crown", short: "Titanium Implant", sub: "Threaded screw in jaw", danger: false, icd11: "QA01.4",
    hallmark: "Osseointegrated 9-thread Grade-5 Titanium screw (~4800 HU) inside alveolar bone with machined abutment & monolithic ceramic crown.", pmids: ["32629164"] },
  { id: 28, cat: "dental", name: "Bruxism / Occlusal Tooth Wear", short: "Worn Teeth (Bruxism)", sub: "Flat facets + dentin", danger: false, icd11: "DA08.2",
    hallmark: "Flattened incisal/occlusal edges shortening crown height (0.8-3.2 mm) with bull's-eye exposed amber secondary dentin plateaus.", pmids: ["31541664"] },
  { id: 29, cat: "dental", name: "Smoker's Tar & Coffee Staining", short: "Smoker's Stain", sub: "Nicotine/tar pellicle", danger: false, icd11: "DA07.0",
    hallmark: "Heavy yellow nicotine tinting + smooth dark brown-black tar & coffee stains along lingual necks, crevices & occlusal fissures.", pmids: ["29577234"] },
  { id: 30, cat: "dental", name: "Missing Tooth / Partial Edentulism", short: "Missing Tooth", sub: "Extracted socket gap", danger: false, icd11: "DA0A.0",
    hallmark: "Extracted adult permanent tooth crown & root leaving an edentulous alveolar gap with ridge resorption.", pmids: ["32167891"] },
];

const ANATOMICAL_SITES = [
  "Distal Femur Metaphysis", "Proximal Tibia Metaphysis", "Mid-Femur Diaphysis",
  "Cranium / Skull Vault", "Pelvis / Sacrum", "Thoracic / Lumbar Spine",
  "Cervical Spine (C7)", "Sternum / Anterior Chest", "Permanent Dentition (Teeth)",
  "Hand / Fingers", "Forearm (Radius / Ulna)", "Hip Joint / Acetabulum",
  "Foot / 1st MTP (Hallux)", "Knee Joint",
];

// Mirrors C++26 evaluate_pathology_site_plausibility(kind, site) — clinical anatomical site validator!
function evaluateSitePlausibility(kind, site) {
  const P = (tier, pct, reason) => ({ tier, pct, reason });
  if (kind === 0) return P("primary", 100, "Intact baseline adult anatomy at every skeletal site.");
  if (kind === 1) {
    if (site === 0) return P("primary", 40, "Classic primary site: distal femoral metaphysis accounts for ~40% of adult osteosarcomas.");
    if (site === 1 || site === 13) return P("secondary", 18, "Proximal tibia around the knee is the #2 metaphyseal site (~18%).");
    if (site === 2 || site === 4 || site === 3) return P("rare", 4, "Less common secondary locations (diaphysis, pelvis, jaw/craniofacial).");
    if (site === 8) return P("impossible", 0, "Osteosarcoma originates from bone-forming osteoblasts, NEVER acellular dental enamel.");
    return P("rare", 1, "Rare non-metaphyseal presentation (<2% of cases).");
  }
  if (kind === 2) {
    if (site === 1 || site === 13) return P("primary", 18, "Classic proximal tibial metaphyseal osteosarcoma (~18% of all osteosarcomas).");
    if (site === 0) return P("secondary", 40, "Distal femur is the paired primary knee-region osteosarcoma locus.");
    if (site === 8) return P("impossible", 0, "Cannot arise inside non-osseous tooth enamel crowns.");
    return P("rare", 2, "Atypical extratibial site for this specific lesion profile.");
  }
  if (kind === 3) {
    if (site === 5 || site === 4 || site === 3) return P("primary", 78, "Classic hematopoietic red-marrow distribution: spine, pelvis & 'raindrop' calvarium.");
    if (site === 0 || site === 2 || site === 7 || site === 6) return P("secondary", 32, "Frequent proximal appendicular & axial marrow involvement.");
    if (site === 8) return P("impossible", 0, "Tooth enamel has no bone marrow plasma cells; myeloma cannot punch lesions in enamel.");
    if (site === 9 || site === 12) return P("impossible", 0, "Distal acral digits/toes lack red marrow in adults; myeloma lytic lesions virtually never occur there.");
    return P("rare", 5, "Uncommon distal bone marrow focus.");
  }
  if (kind === 4) {
    if (site === 5 || site === 11 || site === 4 || site === 10) return P("primary", 85, "Classic fragility zones: trabecular vertebral bodies, femoral neck/hip & distal radius.");
    if (site === 8) return P("impossible", 0, "Dental enamel does not undergo osteoclastic systemic osteoporosis remodeling.");
    return P("secondary", 35, "Generalized systemic cortical thinning across adult skeleton.");
  }
  if (kind === 5) {
    if (site === 5) return P("primary", 95, "By definition a 3D coronal + axial rotational curvature of the thoracolumbar spine.");
    if (site === 6 || site === 7) return P("secondary", 28, "Secondary compensatory cervical curve or rib-cage thoracic hump asymmetry.");
    return P("impossible", 0, "Scoliosis is exclusively a spinal deformity and cannot occur on limbs, skull, or teeth.");
  }
  if (kind === 6) {
    if (site === 5 || site === 4 || site === 6) return P("primary", 92, "Classic sacroiliitis + ascending thoracolumbar/cervical syndesmophyte 'bamboo spine'.");
    if (site === 11 || site === 7) return P("secondary", 24, "Enthesitis at hip/costosternal joints occurs in ~25% of AS adults.");
    if (site === 8) return P("impossible", 0, "Teeth lack synovial/fibrocartilaginous axial entheses.");
    return P("impossible", 0, "Axial spondyloarthritis does not fuse distal phalanges or skull sutures.");
  }
  if (kind === 7) {
    if (site === 13 || site === 11) return P("primary", 82, "Primary weight-bearing synovial joints: knee & hip osteoarthritis.");
    if (site === 9 || site === 5 || site === 12) return P("secondary", 42, "Common hand DIP/PIP, facet spine & 1st MTP osteoarthritis.");
    if (site === 2 || site === 3 || site === 8) return P("impossible", 0, "Osteoarthritis requires a synovial articular cartilage joint — impossible on mid-shaft diaphysis, cranial vault, or enamel.");
    return P("rare", 8, "Secondary post-traumatic synovial joint degeneration.");
  }
  if (kind === 8) {
    if (site === 1 || site === 4 || site === 5 || site === 3 || site === 0 || site === 2) return P("primary", 68, "Classic Paget's distribution: tibia ('saber shin'), pelvis, spine, skull & femur.");
    if (site === 8) return P("impossible", 0, "Paget's disease is disordered osteoclastic/osteoblastic bone remodeling — cannot affect enamel.");
    return P("rare", 4, "Uncommon appendicular Paget's focus.");
  }
  if (kind === 9 || kind === 14 || kind === 15 || (kind >= 24 && kind <= 30)) {
    if (site === 8) return P("primary", 99, "Exclusively applies to erupted permanent teeth & alveolar sockets (enamel, dentin, pulp, restorations, implants & oral biofilm).");
    return P("impossible", 0, "ANATOMICALLY IMPOSSIBLE: Dental caries, pus abscesses, fillings, crowns, implants, bruxism wear & smoker's stains apply strictly to teeth & jaw sockets — never long bones or hands!");
  }
  if (kind === 10) {
    if (site === 2 || site === 4) return P("primary", 52, "Classic Ewing sarcoma sites: mid-femoral diaphysis (~26%) & pelvic flat bones (~25%).");
    if (site === 0 || site === 1 || site === 5 || site === 7) return P("secondary", 16, "Known secondary diaphyseal, rib & vertebral locations.");
    if (site === 8) return P("impossible", 0, "Small round-cell bone sarcoma cannot arise in dental enamel.");
    return P("rare", 3, "Rare acral or cranial Ewing sarcoma (<3%).");
  }
  if (kind === 11) {
    if (site === 0 || site === 1 || site === 13) return P("primary", 62, "Classic solitary osteochondroma around the knee metaphyses (~50-65% of all exostoses).");
    if (site === 4 || site === 10 || site === 9) return P("secondary", 14, "Secondary endochondral bone sites (pelvis, scapula, forearm, phalanges).");
    if (site === 3 || site === 8) return P("impossible", 0, "Osteochondromas arise from endochondral growth plates — impossible on intramembranous skull vault or teeth.");
    return P("rare", 5, "Less common endochondral exostosis site.");
  }
  if (kind === 12) {
    if (site === 3) return P("primary", 94, "Classic intramembranous ivory osteoma: frontal bone, paranasal sinuses & mandible.");
    if (site === 8) return P("impossible", 0, "Bone osteoma arises from craniofacial periosteum, never tooth enamel.");
    return P("impossible", 0, "True ivory osteomas are almost exclusively restricted to intramembranous craniofacial bones.");
  }
  if (kind === 13) {
    if (site === 4 || site === 0 || site === 11) return P("primary", 58, "Classic adult chondrosarcoma: pelvic iliac wing/acetabulum & proximal femur.");
    if (site === 7 || site === 5 || site === 2) return P("secondary", 18, "Ribs, sternum, spine & diaphyseal long bones.");
    if (site === 8) return P("impossible", 0, "Cartilaginous sarcoma cannot develop on dental enamel.");
    return P("rare", 4, "Rare distal extremity chondrosarcoma.");
  }
  if (kind === 16) {
    if (site === 6) return P("primary", 100, "By anatomical definition, a supernumerary costal element articulating strictly with vertebra C7.");
    return P("impossible", 0, "ANATOMICALLY IMPOSSIBLE: A C7 cervical rib can ONLY arise from the 7th cervical vertebra.");
  }
  if (kind === 17 || kind === 18) {
    if (site === 7) return P("primary", 100, "Congenital anterior chest wall deformity of sternum & costal cartilages 3-7.");
    return P("impossible", 0, "ANATOMICALLY IMPOSSIBLE: Pectus excavatum/carinatum exclusively involves the anterior sternocostal chest wall.");
  }
  if (kind === 19) {
    if (site === 5 || site === 4) return P("primary", 100, "Congenital lumbosacral transitional vertebra (L5 transverse process fused to sacral ala).");
    return P("impossible", 0, "ANATOMICALLY IMPOSSIBLE: L5 sacralization occurs strictly at the L5/S1 lumbosacral junction.");
  }
  if (kind === 20) {
    if (site === 9) return P("primary", 82, "Postaxial supernumerary 6th finger on ulnar hand margin.");
    if (site === 12) return P("secondary", 38, "Pedal polydactyly (6th toe) also occurs in feet.");
    return P("impossible", 0, "ANATOMICALLY IMPOSSIBLE: Polydactyly is a limb-bud autopod digit anomaly (hands/feet only).");
  }
  if (kind === 21) {
    if (site === 10 || site === 9) return P("primary", 100, "Congenital preaxial forearm & thumb/radial wrist longitudinal deficiency.");
    return P("impossible", 0, "ANATOMICALLY IMPOSSIBLE: Radial longitudinal hypoplasia is strictly a forearm/wrist preaxial ray defect.");
  }
  if (kind === 22) {
    if (site === 11 || site === 4) return P("primary", 100, "Developmental dysplasia of the acetabulum & proximal femoral head.");
    return P("impossible", 0, "ANATOMICALLY IMPOSSIBLE: DDH specifically affects the hip acetabulofemoral joint.");
  }
  if (kind === 23) {
    if (site === 12) return P("primary", 100, "Lateral deviation of great toe (hallux) & medial prominence of 1st metatarsal head.");
    return P("impossible", 0, "ANATOMICALLY IMPOSSIBLE: Hallux valgus exclusively affects the 1st MTP joint of the foot.");
  }
  return P("rare", 1, "Unusual anatomical site.");
}

function togglePathologyLayer(id) {
  if (id === 0) {
    state.activePathos.clear();
    state.pathoKind = 0;
    return;
  }
  if (state.activePathos.has(id)) {
    state.activePathos.delete(id);
    const keys = Array.from(state.activePathos.keys());
    state.pathoKind = keys.length > 0 ? keys[keys.length - 1] : 0;
  } else {
    if (state.activePathos.size >= 8) {
      const oldest = state.activePathos.keys().next().value;
      state.activePathos.delete(oldest);
    }
    // Pectus Excavatum (17) and Carinatum (18) are mutually exclusive chest deformities
    if (id === 17) state.activePathos.delete(18);
    if (id === 18) state.activePathos.delete(17);
    state.activePathos.set(id, {
      sev: state.pathoSeverity,
      cobb: state.pathoCobbDeg,
      fdi: state.pathoFdiTooth,
      bilateral: state.pathoBilateral,
      rmat: state.pathoRestMat,
      bridge: state.pathoBridge,
      endo: state.pathoEndo,
    });
    state.pathoKind = id;
    state.pathoCheckKind = id;
  }
}

function getPathologyImpact() {
  const isFemale = state.sexMorph < 0.5;
  const age = Number.isFinite(state.ageYears) ? state.ageYears : 23.0;
  const ageClamped = Math.max(18.0, Math.min(95.0, age));
  const preMenoDrop = Math.max(0.0, Math.min(1.0, (ageClamped - 30.0) / 60.0)) * (isFemale ? 1.55 : 1.75);
  const postMenoDrop = isFemale ? Math.max(0.0, Math.min(1.0, (ageClamped - 48.0) / 42.0)) * 1.55 : 0.0;
  const sysOsteo = (state.conditionsSev && state.conditionsSev.osteo) ? state.conditionsSev.osteo : 0.0;
  const sysMbd = (state.conditionsSev && state.conditionsSev.ckdmbd) ? state.conditionsSev.ckdmbd : 0.0;
  const col1a1 = (state.gwasSnps && state.gwasSnps.col1a1) ? state.gwasSnps.col1a1 : 0;
  let bmdT = (isFemale ? 0.35 : 0.45) - preMenoDrop - postMenoDrop - (sysOsteo > 0 ? (0.8 + 1.4 * sysOsteo) : 0.0) - 0.85 * sysMbd - 0.22 * col1a1;
  let l5Str = 1.0, femStr = 1.0, tibStr = 1.0, spinalRom = 1.0, hipKneeRom = 1.0, biteFac = 1.0;
  let mirels = 0, icdasStage = 0, incPerM = 0.0, prevPct = 0.0;
  let plaqueIdx = 0.0, calcGrade = 0, perioMm = 0.0, hallerIdx = 2.52, hvDeg = 9.0, hasCong = false;
  let dentalWearMm = 0.0, dentalStain = 0.0, restorationCnt = 0, hasPus = false;

  state.pathoMaskArr.fill(0.0);
  for (const [k, cfg] of state.activePathos.entries()) {
    const sev = Math.max(0.0, Math.min(1.0, cfg.sev));
    if (k >= 1 && k < 32) state.pathoMaskArr[k] = sev;
    if (sev < 1e-3) continue;
    if (k === 1) {
      const yp = Math.exp(-Math.pow((age - 20)/8.5, 2)) * 3.1, ep = Math.exp(-Math.pow((age - 68)/14.0, 2)) * 2.4;
      incPerM = Math.max(incPerM, (1.1 + yp + ep) * (isFemale ? 0.86 : 1.16));
      femStr *= Math.max(0.24, 1.0 - 0.72 * sev); tibStr *= (1.0 - 0.08 * sev);
      hipKneeRom *= Math.max(0.48, 1.0 - 0.42 * sev); mirels = Math.max(mirels, Math.round(7 + 4 * sev));
    } else if (k === 2) {
      const yp = Math.exp(-Math.pow((age - 20)/8.5, 2)) * 1.4, ep = Math.exp(-Math.pow((age - 68)/14.0, 2)) * 1.0;
      incPerM = Math.max(incPerM, (0.55 + yp + ep) * (isFemale ? 0.86 : 1.16));
      tibStr *= Math.max(0.26, 1.0 - 0.70 * sev); femStr *= (1.0 - 0.08 * sev);
      hipKneeRom *= Math.max(0.52, 1.0 - 0.38 * sev); mirels = Math.max(mirels, Math.round(7 + 4 * sev));
    } else if (k === 3) {
      const af = age < 40 ? 0.06 : Math.max(0.08, Math.min(1.85, (age - 38)/34));
      incPerM = Math.max(incPerM, 66 * af * (isFemale ? 0.85 : 1.15));
      l5Str *= Math.max(0.34, 1.0 - 0.62 * sev); femStr *= Math.max(0.44, 1.0 - 0.50 * sev);
      tibStr *= Math.max(0.60, 1.0 - 0.34 * sev); bmdT -= 1.6 * sev; mirels = Math.max(mirels, Math.round(7 + 4 * sev));
    } else if (k === 4) {
      prevPct = Math.max(prevPct, Math.max(0.2, Math.min(46, age < 45 ? 0.4 : (isFemale ? 2.5 + 0.68*(age-45) : 1.2 + 0.30*(age-45)))));
      l5Str *= Math.max(0.36, 1.0 - 0.60 * sev); femStr *= Math.max(0.42, 1.0 - 0.54 * sev);
      tibStr *= Math.max(0.55, 1.0 - 0.40 * sev); spinalRom *= Math.max(0.68, 1.0 - 0.28 * sev);
      bmdT = Math.min(bmdT, -2.5) - 1.3 * sev;
    } else if (k === 5) {
      const cn = (cfg.cobb || state.pathoCobbDeg) / 60.0;
      prevPct = Math.max(prevPct, age > 55 ? 14.5 : 4.2);
      l5Str *= Math.max(0.72, 1.0 - 0.24 * cn); spinalRom *= Math.max(0.58, 1.0 - 0.35 * cn);
    } else if (k === 6) {
      const nEu = state.ancestry === "north_eu";
      prevPct = Math.max(prevPct, (nEu ? 0.92 : 0.38) * (isFemale ? 0.65 : 1.35));
      l5Str *= Math.max(0.52, 1.0 - 0.44 * sev); spinalRom *= Math.max(0.14, 1.0 - 0.82 * sev); bmdT -= 0.95 * sev;
    } else if (k === 7) {
      prevPct = Math.max(prevPct, Math.max(1, Math.min(34, age < 40 ? 1.2 : 3.0 + 0.52*(age-40))));
      hipKneeRom *= Math.max(0.42, 1.0 - 0.52 * sev);
    } else if (k === 8) {
      prevPct = Math.max(prevPct, age < 45 ? 0.08 : Math.max(0.1, Math.min(4.5, 0.4 + 0.09*(age-45))));
      tibStr *= Math.max(0.58, 1.0 - 0.36 * sev); femStr *= Math.max(0.78, 1.0 - 0.18 * sev);
    } else if (k === 9) {
      icdasStage = Math.max(icdasStage, Math.max(1, Math.min(6, Math.round(1 + 5 * sev))));
      prevPct = Math.max(prevPct, Math.max(33.0, Math.min(45.0, 33.5 + 0.16 * Math.max(0, age - 18))));
      const sn = (icdasStage - 1) / 5.0;
      biteFac *= Math.max(0.38, 1.0 - 0.56 * sn * sn - 0.06 * sn);
    } else if (k === 10) {
      incPerM = Math.max(incPerM, 1.5);
      femStr *= Math.max(0.28, 1.0 - 0.66 * sev); mirels = Math.max(mirels, Math.round(7 + 4 * sev));
    } else if (k === 11) {
      prevPct = Math.max(prevPct, 1.5); hipKneeRom *= Math.max(0.78, 1.0 - 0.18 * sev);
    } else if (k === 12) {
      prevPct = Math.max(prevPct, 0.42);
    } else if (k === 13) {
      incPerM = Math.max(incPerM, 2.2); femStr *= Math.max(0.52, 1.0 - 0.42 * sev);
      hipKneeRom *= Math.max(0.55, 1.0 - 0.38 * sev); mirels = Math.max(mirels, Math.round(6 + 4 * sev));
    } else if (k === 14) {
      prevPct = Math.max(prevPct, 62.0);
      plaqueIdx = Math.max(plaqueIdx, sev);
      calcGrade = Math.max(calcGrade, Math.max(1, Math.min(3, Math.round(sev * 3))));
      perioMm = Math.max(perioMm, 4.8 * Math.max(0, sev - 0.2));
      biteFac *= Math.max(0.65, 1.0 - 0.28 * sev);
    } else if (k === 15) {
      prevPct = Math.max(prevPct, 14.0); biteFac *= Math.max(0.86, 1.0 - 0.12 * sev);
    } else if (k === 16) {
      hasCong = true; prevPct = Math.max(prevPct, 0.7); spinalRom *= (1.0 - 0.06 * sev);
    } else if (k === 17) {
      hasCong = true; prevPct = Math.max(prevPct, 0.25); hallerIdx = 2.52 + 2.85 * sev;
    } else if (k === 18) {
      hasCong = true; prevPct = Math.max(prevPct, 0.07); hallerIdx = Math.max(1.55, 2.52 - 0.72 * sev);
    } else if (k === 19) {
      hasCong = true; prevPct = Math.max(prevPct, 10.0); l5Str *= (1.0 - 0.14 * sev); spinalRom *= (1.0 - 0.18 * sev);
    } else if (k === 20) {
      hasCong = true; prevPct = Math.max(prevPct, 0.15);
    } else if (k === 21) {
      hasCong = true; prevPct = Math.max(prevPct, 0.01);
    } else if (k === 22) {
      hasCong = true; prevPct = Math.max(prevPct, 0.30); hipKneeRom *= Math.max(0.56, 1.0 - 0.38 * sev); femStr *= (1.0 - 0.14 * sev);
    } else if (k === 23) {
      hasCong = true; prevPct = Math.max(prevPct, isFemale ? 28.0 : 12.0); hvDeg = 12.0 + 34.0 * sev;
    } else if (k === 24) {
      hasPus = true; icdasStage = 6; prevPct = Math.max(prevPct, 8.4); biteFac *= Math.max(0.32, 1.0 - 0.62 * sev);
    } else if (k === 25) {
      restorationCnt += 1; prevPct = Math.max(prevPct, 65.0); biteFac *= 0.96;
    } else if (k === 26) {
      restorationCnt += (cfg.bridge ? 3 : 1); prevPct = Math.max(prevPct, 28.0); biteFac *= (cfg.bridge ? 0.92 : 0.97);
    } else if (k === 27) {
      restorationCnt += 1; prevPct = Math.max(prevPct, 8.5); biteFac *= 0.95;
    } else if (k === 28) {
      dentalWearMm = Math.max(dentalWearMm, 0.8 + 2.4 * sev); prevPct = Math.max(prevPct, 24.0);
    } else if (k === 29) {
      dentalStain = Math.max(dentalStain, sev); prevPct = Math.max(prevPct, 26.5);
    } else if (k === 30) {
      prevPct = Math.max(prevPct, 22.0); biteFac *= Math.max(0.72, 1.0 - 0.18 * sev);
    }
  }

  bmdT = Math.max(-5.2, Math.min(2.0, bmdT));
  const clampedL5Str = Math.max(0.22, l5Str);
  const clampedFemStr = Math.max(0.20, femStr);
  const clampedTibStr = Math.max(0.22, tibStr);
  const bmdGcm2 = Math.max(0.38, Math.min(1.35, (isFemale ? 0.99 : 1.05) + bmdT * 0.12));
  const bmdClass = bmdT <= -2.5 ? "Osteoporosis" : (bmdT <= -1.0 ? "Osteopenia" : "Normal");
  const corticalThicknessMm = Math.max(1.35, ((isFemale ? 5.0 : 5.6) + bmdT * 0.72) * Math.sqrt(Math.max(0.25, clampedFemStr)));
  const ageRiskExp = Math.exp(0.042 * Math.max(0.0, ageClamped - 38.0));
  const bmdRiskMult = Math.exp(Math.max(0.0, -bmdT) * 0.42);
  const pathoRiskBoost = (mirels >= 9 ? 42.0 : (mirels >= 7 ? 22.0 : 0.0)) + Math.max(0.0, (1.0 - Math.min(clampedFemStr, clampedL5Str)) * 28.0);
  const fractureRisk10yPct = Math.max(0.8, Math.min(88.0, (isFemale ? 1.25 : 0.88) * ageRiskExp * bmdRiskMult + pathoRiskBoost));
  const kyphosisDeg = Math.min(82.0, 26.0 + Math.max(0.0, ageClamped - 35.0) * (isFemale ? 0.48 : 0.34) + (state.activePathos.has(4) ? 14.0 * state.activePathos.get(4).sev : 0.0));

  const focusKind = state.pathoKind;
  const focusCfg = state.activePathos.get(focusKind);
  const sev = focusCfg ? focusCfg.sev : (state.activePathos.size > 0 ? 0.85 : 0.0);
  const meta = PATHO_CATALOG[focusKind] || PATHO_CATALOG[0];
  return {
    kind: focusKind, sev, activeCount: state.activePathos.size,
    bmdT, bmdGcm2, bmdClass, corticalThicknessMm, fractureRisk10yPct, kyphosisDeg,
    l5Str: clampedL5Str, femStr: clampedFemStr, tibStr: clampedTibStr,
    spinalRom: Math.max(0.14, spinalRom), hipKneeRom: Math.max(0.36, hipKneeRom), biteFac: Math.max(0.32, biteFac),
    mirels, icdasStage, incPerM, prevPct, worldCases: 5.96e9 * (prevPct * 0.01),
    plaqueIdx, calcGrade, perioMm, hallerIdx, hvDeg, hasCong,
    dentalWearMm, dentalStain, restorationCnt, hasPus, meta,
  };
}

// Resolves any adult FDI permanent tooth (11..48) onto the exact 3D enamel crown location of `m` (F/M/Age)!
function resolveWebFdiTooth(m, fdi) {
  if (!m || !m.posF || !m.mat) return null;
  if (!m._enamelCache) {
    let uMn=[1e9,1e9,1e9], uMx=[-1e9,-1e9,-1e9], lMn=[1e9,1e9,1e9], lMx=[-1e9,-1e9,-1e9];
    const uPts=[], lPts=[];
    const nv = m.mat.length;
    // Split upper vs lower enamel by joint id (Mandible=5 vs Cranium=4) or vertical median if isolated
    let ySum = 0, yCnt = 0;
    for (let i = 0; i < nv; ++i) {
      if (Math.abs(m.mat[i] - 3.0) < 0.5) { ySum += m.posF[i*3+1]; yCnt++; }
    }
    const yMid = yCnt > 0 ? (ySum / yCnt) : 0;
    for (let i = 0; i < nv; ++i) {
      if (Math.abs(m.mat[i] - 3.0) > 0.5) continue;
      const j = m.jid ? Math.round(m.jid[i]) : 0;
      const isL = m.rigged ? (j === 5) : (m.posF[i*3+1] < yMid);
      const x=m.posF[i*3], y=m.posF[i*3+1], z=m.posF[i*3+2];
      const mn = isL ? lMn : uMn, mx = isL ? lMx : uMx;
      if (x<mn[0]) mn[0]=x; if (y<mn[1]) mn[1]=y; if (z<mn[2]) mn[2]=z;
      if (x>mx[0]) mx[0]=x; if (y>mx[1]) mx[1]=y; if (z>mx[2]) mx[2]=z;
      (isL ? lPts : uPts).push(i);
    }
    m._enamelCache = { uMn, uMx, lMn, lMx, uPts, lPts };
  }
  const isLower = (fdi >= 31);
  const ec = m._enamelCache;
  const pts = isLower ? ec.lPts : ec.uPts;
  if (!pts || pts.length === 0) return null;
  const mn = isLower ? ec.lMn : ec.uMn, mx = isLower ? ec.lMx : ec.uMx;
  const sx = Math.max(0.025, mx[0]-mn[0]), sy = Math.max(0.008, mx[1]-mn[1]), sz = Math.max(0.020, mx[2]-mn[2]);
  const quad = Math.floor(fdi / 10), pos = Math.max(1, Math.min(8, fdi % 10));
  const sideSgn = (quad === 2 || quad === 3) ? 1.0 : -1.0;
  const t = (pos - 1) / 7.0, ang = 0.08 + t * 1.38;
  const tx = 0.5*(mn[0]+mx[0]) + sideSgn * Math.sin(ang) * (0.48 * sx);
  const tz = mx[2] - (1.0 - Math.cos(ang)) * (0.84 * sz);
  const ty = isLower ? (mx[1] - 0.35 * sy) : (mn[1] + 0.35 * sy);

  let bestI = pts[0], bestD = 1e9;
  for (let k = 0; k < pts.length; ++k) {
    const i = pts[k];
    const dx = m.posF[i*3]-tx, dy = m.posF[i*3+1]-ty, dz = m.posF[i*3+2]-tz;
    const d = dx*dx + dy*dy*0.4 + dz*dz;
    if (d < bestD) { bestD = d; bestI = i; }
  }
  const avg = (arr) => {
    let sx=0, sy=0, sz=0, c=0;
    const bx = m.posF[bestI*3], by = m.posF[bestI*3+1], bz = m.posF[bestI*3+2];
    for (let k = 0; k < pts.length; ++k) {
      const i = pts[k];
      const dx = m.posF[i*3]-bx, dy = m.posF[i*3+1]-by, dz = m.posF[i*3+2]-bz;
      if (dx*dx + dz*dz < 0.0042*0.0042 && Math.abs(dy) < 0.009) {
        sx += arr[i*3]; sy += arr[i*3+1]; sz += arr[i*3+2]; c++;
      }
    }
    return c > 0 ? [sx/c, sy/c, sz/c] : [arr[bestI*3], arr[bestI*3+1], arr[bestI*3+2]];
  };
  const cF = avg(m.posF), cM = avg(m.posM), cA = avg(m.posAge);
  const archCz = mn[2] + 0.14 * sz, archCx = 0.5*(mn[0]+mx[0]);
  let ox = cF[0] - archCx, oz = cF[2] - archCz;
  const ol = Math.hypot(ox, oz) || 1; ox /= ol; oz /= ol;
  return { cF, cM, cA, isLower, pos, outDir: [ox, 0, oz], jidVal: isLower ? 5.0 : 4.0 };
}

// Composable 3D WebGL2 Skinned Pathology & Restorative Dentistry Mesh Builder
// Builds rigidly skinned, F/M/Age-morphing 3D overlays for Tumors (1,2,10,11,12,13), Anomalies (16,19,20,23) & Dentistry (24,25,26,27)!
function getSinglePathologyOverlay(m, kind, sev, cfg) {
  if (!m || sev < 0.05) return null;
  const isDentalOv = (kind === 24 || kind === 25 || kind === 26 || kind === 27);
  const supported = [1, 2, 10, 11, 12, 13, 16, 19, 20, 23, 24, 25, 26, 27];
  if (!supported.includes(kind)) return null;
  const dentalHostOk = (m.key === "FullSkeleton206" || m.key === "CraniumMandible" || m.key === "Mandible");
  if (isDentalOv && !dentalHostOk) return null;
  if (!isDentalOv && (!m.rig || (m.key !== "FullSkeleton206" && !(m.key === "CraniumMandible" && kind === 12)))) return null;

  const fdi = (cfg && cfg.fdi) ? cfg.fdi : state.pathoFdiTooth;
  const rmat = (cfg && cfg.rmat) ? cfg.rmat : state.pathoRestMat;
  const br = !!(cfg && cfg.bridge);
  const en = !!(cfg && cfg.endo);
  const sevKey = Math.round(sev * 20);
  const cacheKey = `${m.key}_${kind}_${sevKey}_${isDentalOv ? `${fdi}_${rmat}_${br?1:0}_${en?1:0}` : "0"}`;
  if (state.tumorOverlayCache.has(cacheKey)) return state.tumorOverlayCache.get(cacheKey);

  const rigPt = (jIdx, k) => m.rig[jIdx] ? m.rig[jIdx][k] : [0, 0, 0];
  const interpJ = (jA, jB, frac, ox=0, oy=0, oz=0) => {
    const f = (k) => {
      const a = rigPt(jA, k), b = rigPt(jB, k);
      return [a[0]+(b[0]-a[0])*frac+ox, a[1]+(b[1]-a[1])*frac+oy, a[2]+(b[2]-a[2])*frac+oz];
    };
    return { cF: f("pf"), cM: f("pm"), cA: f("pa") };
  };

  let cF = [0,0,0], cM = [0,0,0], cA = [0,0,0], jidVal = 0.0;
  const posF = [], posM = [], posA = [], nrm = [], mat = [], ao = [], jid = [], idx = [];
  const hash1 = (n) => { const x = Math.sin(n * 127.1 + 311.7) * 43758.5453; return x - Math.floor(x); };
  const pushV = (ox, oy, oz, nx, ny, nz, mt, aov) => {
    posF.push(cF[0]+ox, cF[1]+oy, cF[2]+oz);
    posM.push(cM[0]+ox, cM[1]+oy, cM[2]+oz);
    posA.push(cA[0]+ox, cA[1]+oy, cA[2]+oz);
    const l = Math.hypot(nx, ny, nz) || 1;
    nrm.push(nx/l, ny/l, nz/l);
    mat.push(mt); ao.push(aov); jid.push(jidVal);
  };
  const addLobed = (cx, cy, cz, rx, ry, rz, lat, lon, amp, mt, aov, seed) => {
    const base = posF.length / 3;
    for (let iy = 0; iy <= lat; ++iy) {
      const phi = (iy / lat) * Math.PI, sp = Math.sin(phi), cp = Math.cos(phi);
      for (let ix = 0; ix <= lon; ++ix) {
        const th = (ix / lon) * Math.PI * 2;
        const dx = sp * Math.cos(th), dy = cp, dz = sp * Math.sin(th);
        const l1 = Math.sin(dx*5.2 + 1.1)*Math.cos(dy*4.7 - 0.8)*Math.sin(dz*5.5);
        const l2 = Math.cos(dx*11 - dz*9.5 + seed)*0.45;
        const rm = 1.0 + amp * (0.65*l1 + 0.35*l2);
        pushV(cx + dx*rx*rm, cy + dy*ry*rm, cz + dz*rz*rm, dx, dy, dz, mt, aov);
      }
    }
    const st = lon + 1;
    for (let iy = 0; iy < lat; ++iy) for (let ix = 0; ix < lon; ++ix) {
      const a = base + iy*st + ix, b = a+1, c = a+st, d = c+1;
      idx.push(a, b, c, b, d, c);
    }
  };
  const addTube = (pts, rads, segs, mt, aov) => {
    const nSt = pts.length;
    if (nSt < 2) return;
    const base = posF.length / 3;
    const st = segs + 1;
    for (let k = 0; k < nSt; ++k) {
      const p = pts[k], pPrev = pts[Math.max(0, k-1)], pNext = pts[Math.min(nSt-1, k+1)];
      let tx = pNext[0]-pPrev[0], ty = pNext[1]-pPrev[1], tz = pNext[2]-pPrev[2];
      const tl = Math.hypot(tx, ty, tz) || 1; tx/=tl; ty/=tl; tz/=tl;
      const rx = Math.abs(ty) < 0.85 ? 0 : 1, ry = Math.abs(ty) < 0.85 ? 1 : 0, rz = 0;
      let b1x = ty*rz-tz*ry, b1y = tz*rx-tx*rz, b1z = tx*ry-ty*rx;
      const b1l = Math.hypot(b1x, b1y, b1z) || 1; b1x/=b1l; b1y/=b1l; b1z/=b1l;
      const b2x = ty*b1z-tz*b1y, b2y = tz*b1x-tx*b1z, b2z = tx*b1y-ty*b1x;
      const r = rads[k];
      for (let i = 0; i <= segs; ++i) {
        const a = (i / segs) * Math.PI * 2, ca = Math.cos(a), sa = Math.sin(a);
        const nx = b1x*ca + b2x*sa, ny = b1y*ca + b2y*sa, nz = b1z*ca + b2z*sa;
        pushV(p[0]+nx*r, p[1]+ny*r, p[2]+nz*r, nx, ny, nz, mt, aov);
      }
    }
    for (let k = 0; k < nSt - 1; ++k) for (let i = 0; i < segs; ++i) {
      const a = base + k*st + i, b = a+1, c = a+st, d = c+1;
      idx.push(a, c, b, b, c, d);
    }
    // Hemispherical endcaps
    const p0 = pts[0], pN = pts[nSt-1];
    addLobed(p0[0], p0[1], p0[2], rads[0], rads[0], rads[0], 6, 10, 0.0, mt, aov, 1.0);
    addLobed(pN[0], pN[1], pN[2], rads[nSt-1], rads[nSt-1], rads[nSt-1], 6, 10, 0.0, mt, aov, 2.0);
  };
  const addSpicule = (ox, oy, oz, dx, dy, dz, len, rad) => {
    const dl = Math.hypot(dx, dy, dz) || 1;
    dx /= dl; dy /= dl; dz /= dl;
    const rx = Math.abs(dy) < 0.85 ? 0 : 1, ry = Math.abs(dy) < 0.85 ? 1 : 0, rz = 0;
    let t1x = dy*rz - dz*ry, t1y = dz*rx - dx*rz, t1z = dx*ry - dy*rx;
    const t1l = Math.hypot(t1x, t1y, t1z) || 1; t1x/=t1l; t1y/=t1l; t1z/=t1l;
    const t2x = dy*t1z - dz*t1y, t2y = dz*t1x - dx*t1z, t2z = dx*t1y - dy*t1x;
    const base = posF.length / 3, sides = 5;
    pushV(ox, oy, oz, -dx, -dy, -dz, 6.0, 0.55);
    for (let i = 0; i < sides; ++i) {
      const a = (i / sides) * Math.PI * 2, ca = Math.cos(a), sa = Math.sin(a);
      const nx = t1x*ca + t2x*sa, ny = t1y*ca + t2y*sa, nz = t1z*ca + t2z*sa;
      pushV(ox + nx*rad, oy + ny*rad, oz + nz*rad, nx + dx*0.25, ny + dy*0.25, nz + dz*0.25, 6.0, 0.70);
    }
    pushV(ox + dx*len, oy + dy*len, oz + dz*len, dx, dy, dz, 6.0, 0.96);
    const tip = base + sides + 1;
    for (let i = 0; i < sides; ++i) {
      const cur = base + 1 + i, nxt = base + 1 + ((i + 1) % sides);
      idx.push(cur, nxt, tip, base, nxt, cur);
    }
  };
  const addCodman = (rNarrow, rFlared, yNarrow, yFlared) => {
    const base = posF.length / 3, rings = 4, segs = 20;
    for (let r = 0; r <= rings; ++r) {
      const t = r / rings, y = yNarrow + (yFlared - yNarrow)*t;
      const rad = rNarrow + (rFlared - rNarrow)*(t*t);
      for (let i = 0; i <= segs; ++i) {
        const a = (i / segs) * Math.PI * 2;
        const asym = 1.0 + 0.16 * t * Math.cos(a - 0.7);
        const ca = Math.cos(a), sa = Math.sin(a);
        pushV(ca*rad*asym, y, sa*rad*asym, ca, (yFlared > yNarrow ? -0.35 : 0.35), sa, 6.0, 0.72 + 0.20*t);
      }
    }
    const st = segs + 1, flip = yFlared < yNarrow;
    for (let r = 0; r < rings; ++r) for (let i = 0; i < segs; ++i) {
      const a = base + r*st + i, b = a+1, c = a+st, d = c+1;
      if (!flip) idx.push(a, b, c, b, d, c); else idx.push(a, c, b, b, c, d);
    }
  };

  if (kind === 1 || kind === 2) {
    const isFem = (kind === 1);
    const ctr = interpJ(isFem ? 15 : 17, isFem ? 17 : 19, isFem ? 0.74 : 0.22, isFem ? 0.004 : -0.002, 0, 0.004);
    cF = ctr.cF; cM = ctr.cM; cA = ctr.cA; jidVal = isFem ? 15.0 : 17.0;
    const shaftR = isFem ? 0.019 : 0.017, halfH = 0.044 + 0.032 * sev;
    const mRx = shaftR * (1.28 + 0.85 * sev), mRy = halfH * (0.82 + 0.28 * sev), mRz = shaftR * (1.32 + 0.88 * sev);
    addLobed(0.005*sev, 0, 0.006*sev, mRx, mRy, mRz, 16, 22, 0.24, 6.0, 0.78, 1.7);
    for (let lb = 0; lb < 5; ++lb) {
      const a = lb * 1.25 + 0.35, yo = (hash1(lb + 10) - 0.5) * halfH;
      const lr = shaftR * (0.42 + 0.34 * sev * hash1(lb + 40));
      addLobed(0.005*sev + Math.cos(a)*mRx*0.52, yo, 0.006*sev + Math.sin(a)*mRz*0.52, lr, lr*1.2, lr, 8, 12, 0.22, 6.0, 0.82, lb*3.1);
    }
    const nSpic = 44 + Math.round(28 * sev);
    for (let s = 0; s < nSpic; ++s) {
      const yn = (((s + 0.5) / nSpic) * 2.0 - 1.0) * 0.88;
      const th = s * 2.39996323, rxy = Math.sqrt(Math.max(0.08, 1.0 - yn*yn*0.82));
      const dx = rxy * Math.cos(th), dy = yn*0.42 + (hash1(s+70)-0.5)*0.16, dz = rxy * Math.sin(th);
      const len = (0.016 + 0.025 * sev) * (0.65 + 0.60 * hash1(s+170));
      const rad = (0.0014 + 0.0011 * hash1(s+270)) * (0.85 + 0.35 * sev);
      addSpicule(0.005*sev + dx*shaftR*0.82, yn*halfH*0.76, 0.006*sev + dz*shaftR*0.82, dx, dy, dz, len, rad);
    }
    const cuffH = 0.026 + 0.018 * sev;
    addCodman(shaftR * 1.02, mRx * 0.90,  halfH + cuffH,  halfH * 0.62);
    addCodman(shaftR * 1.02, mRx * 0.86, -halfH - cuffH, -halfH * 0.62);
    addLobed(0, 0, 0, shaftR*(0.66+0.22*sev), halfH*0.76, shaftR*(0.66+0.22*sev), 10, 14, 0.14, 7.0, 0.38, 9.4);
  } else if (kind === 10) {
    // Ewing Sarcoma: 4 concentric fusiform "onion-skin" periosteal shells aligned along tilted femoral diaphysis
    const ctr = interpJ(15, 17, 0.48, 0.0, 0.0, 0.0);
    cF = ctr.cF; cM = ctr.cM; cA = ctr.cA; jidVal = 15.0;
    const pTop = rigPt(15, "pf"), pBot = rigPt(17, "pf");
    const tiltX = (pTop[0] - pBot[0]) * 0.24, tiltZ = (pTop[2] - pBot[2]) * 0.24;
    const halfH = 0.068 + 0.036 * sev, sr = 0.0155;
    const nLay = 2 + Math.round(2 * sev);
    for (let lay = 0; lay < nLay; ++lay) {
      const lf = lay + 1, lh = halfH * (1.02 - 0.12 * lay);
      const base = posF.length / 3, kR = 18, kS = 24, st = kS + 1;
      for (let r = 0; r <= kR; ++r) {
        const u = r / kR, tAx = (u - 0.5) * 2.0;
        const sw = Math.sin(u * Math.PI);
        const rad = sr * (0.94 + 0.08 * sw) + sr * (0.12 * lf * (0.65 + 0.48 * sev)) * Math.pow(sw, 1.15);
        const cx = tiltX * tAx, cy = lh * tAx, cz = tiltZ * tAx;
        for (let s = 0; s <= kS; ++s) {
          const a = (s / kS) * Math.PI * 2, ca = Math.cos(a), sa = Math.sin(a);
          const j = 1.0 + 0.05 * sw * Math.sin(a * 5 + u * 9 + lf);
          pushV(cx + ca*rad*j, cy, cz + sa*rad*j, ca, -0.15*tAx, sa, 6.0, 0.72 + 0.14*sw);
        }
      }
      for (let r = 0; r < kR; ++r) for (let s = 0; s < kS; ++s) {
        const a = base + r*st + s, b = a+1, c = a+st, d = c+1;
        idx.push(a, b, c, b, d, c);
      }
    }
  } else if (kind === 11) {
    // Osteochondroma: pedunculated bony stalk angling away from right knee + hyaline cartilage cap!
    const ctr = interpJ(15, 17, 0.78, 0.014, 0.0, 0.006);
    cF = ctr.cF; cM = ctr.cM; cA = ctr.cA; jidVal = 15.0;
    const len = 0.024 + 0.022 * sev, rb = 0.0065 + 0.004 * sev;
    const d = [0.74, 0.54, 0.40];
    const pts = [[0,0,0], [d[0]*len*0.45, d[1]*len*0.45, d[2]*len*0.45], [d[0]*len, d[1]*len, d[2]*len]];
    addTube(pts, [rb*1.05, rb*0.76, rb*0.92], 14, 0.0, 0.88);
    const rc = rb * (1.20 + 0.18 * sev);
    addLobed(d[0]*(len+rc*0.28), d[1]*(len+rc*0.28), d[2]*(len+rc*0.28), rc, rc*0.84, rc, 12, 16, 0.16, 18.0, 0.94, 3.3);
  } else if (kind === 12) {
    // Cranial Ivory Osteoma: smooth dense frontal button dome (~1780 HU)
    if (m.hasHeadPart) {
      cF = [m.headCtrF[0] - 0.028, m.headCtrF[1] + 0.044, m.headCtrF[2] + 0.072];
      cM = [m.headCtrM[0] - 0.030, m.headCtrM[1] + 0.046, m.headCtrM[2] + 0.076];
      cA = [...cF];
    } else {
      const ctr = interpJ(4, 4, 0.0, -0.028, 0.125, 0.074);
      cF = ctr.cF; cM = ctr.cM; cA = ctr.cA;
    }
    jidVal = 4.0;
    const rl = 0.009 + 0.009 * sev, rh = 0.006 + 0.006 * sev;
    addLobed(0, 0, 0, rl, rl*0.92, rh, 14, 20, 0.05, 0.0, 0.92, 4.1);
  } else if (kind === 13) {
    // Pelvic Chondrosarcoma: lobulated right iliac chondroid mass + rings-and-arcs calcifications
    const ctr = interpJ(0, 0, 0.0, -0.092, 0.048, -0.014);
    cF = ctr.cF; cM = ctr.cM; cA = ctr.cA; jidVal = 0.0;
    const rx = 0.024 + 0.022 * sev, ry = 0.030 + 0.024 * sev, rz = 0.022 + 0.018 * sev;
    addLobed(0, 0, 0, rx, ry, rz, 16, 20, 0.28, 6.0, 0.78, 5.1);
    for (let k = 0; k < 14; ++k) {
      const th = k * 2.39996323, u = (hash1(k+51) - 0.5) * 1.4, rf = 0.45 + 0.55 * hash1(k+81);
      const nr = 0.0034 + 0.0034 * sev * hash1(k+111);
      addLobed(Math.cos(th)*rx*rf*0.82, u*ry*0.72, Math.sin(th)*rz*rf*0.82, nr, nr*0.9, nr, 8, 10, 0.20, 8.0, 0.88, k*2.3);
    }
  } else if (kind === 16) {
    // C7 Cervical Rib: curved supernumerary bony arch sweeping anterolaterally from C7 toward 1st rib
    const ctr = interpJ(3, 2, 0.22, -0.018, 0.012, -0.010);
    cF = ctr.cF; cM = ctr.cM; cA = ctr.cA; jidVal = 3.0;
    const reach = 0.042 + 0.030 * sev;
    const pts = [], rads = [];
    for (let k = 0; k <= 12; ++k) {
      const t = k / 12, ang = t * 1.85;
      pts.push([-Math.sin(ang)*reach*0.72, -t*0.024, (1.0-Math.cos(ang))*reach*0.64]);
      rads.push(0.0036 * (1.0 - 0.40 * t));
    }
    addTube(pts, rads, 10, 0.0, 0.90);
  } else if (kind === 19) {
    // L5 Sacralization (Bertolotti LSTV Castellvi Type IIIb): hypertrophic bony fusion wing L5 -> sacral ala
    const ctr = interpJ(1, 0, 0.55, -0.026, -0.010, -0.014);
    cF = ctr.cF; cM = ctr.cM; cA = ctr.cA; jidVal = 1.0;
    addTube([[0, 0.012, 0], [-0.016, 0.002, -0.004], [-0.028, -0.016, -0.008]], [0.0085, 0.0105*(0.7+0.35*sev), 0.0095], 12, 0.0, 0.86);
    addTube([[0.052, 0.012, 0], [0.068, 0.002, -0.004], [0.080, -0.016, -0.008]], [0.0085, 0.0105*(0.7+0.35*sev), 0.0095], 12, 0.0, 0.86);
  } else if (kind === 20) {
    // Postaxial Polydactyly: articulated supernumerary 6th ulnar finger branching off right 5th metacarpal!
    const ctr = interpJ(13, 13, 0.0, -0.028, -0.072, -0.016);
    cF = ctr.cF; cM = ctr.cM; cA = ctr.cA; jidVal = 13.0;
    const sc = 0.72 + 0.32 * sev;
    const pts = [
      [0, 0, 0],
      [-0.010*sc, -0.016*sc, -0.004*sc],
      [-0.018*sc, -0.036*sc, -0.006*sc],
      [-0.022*sc, -0.054*sc, -0.004*sc],
      [-0.024*sc, -0.068*sc, -0.001*sc],
    ];
    addTube(pts, [0.0052*sc, 0.0044*sc, 0.0038*sc, 0.0032*sc, 0.0026*sc], 12, 0.0, 0.90);
  } else if (kind === 23) {
    // Hallux Valgus medial 1st MTP bunion exostosis prominence on right foot
    const ctr = interpJ(19, 19, 0.0, 0.028, -0.042, 0.098);
    cF = ctr.cF; cM = ctr.cM; cA = ctr.cA; jidVal = 19.0;
    const rb = 0.0055 + 0.0065 * sev;
    addLobed(0, 0, 0, rb*1.15, rb*0.86, rb*1.32, 12, 16, 0.14, 0.0, 0.88, 7.1);
  } else if (kind === 24 || kind === 25 || kind === 26 || kind === 27) {
    // Real 3D Restorative Dentistry & Purulent Abscess Overlays snapped directly onto FDI 11..48!
    const tc = resolveWebFdiTooth(m, fdi);
    if (!tc) return null;
    cF = tc.cF; cM = tc.cM; cA = tc.cA; jidVal = tc.jidVal;
    const rootDirY = tc.isLower ? -1.0 : 1.0;
    const occDirY = -rootDirY;
    const isAnt = (tc.pos <= 3);
    const isMol = (tc.pos >= 6);
    const rx = isMol ? 0.0046 : (isAnt ? 0.0036 : 0.0038);
    const ry = isAnt ? 0.0052 : 0.0042;
    const rz = isMol ? 0.0050 : (isAnt ? 0.0028 : 0.0038);

    const addCrownSculpt = (ox, oy, oz, mt) => {
      // Sculpted anatomic crown shell hugging the tooth coordinates
      addLobed(ox, oy, oz, rx*1.04, ry*1.02, rz*1.04, 14, 20, 0.06, mt, 0.94, 12.3);
    };
    const addEndoCones = (ox, oy, oz) => {
      const nc = isMol ? 2 : 1;
      for (let ci = 0; ci < nc; ++ci) {
        const dz = isMol ? (ci === 0 ? -0.0020 : 0.0020) : 0.0;
        addTube([[ox, oy, oz+dz], [ox, oy+rootDirY*0.0055, oz+dz*1.1], [ox, oy+rootDirY*0.0115, oz+dz*1.2]], [0.0009, 0.0006, 0.0003], 10, 27.0, 0.88);
      }
    };

    if (kind === 24) {
      // Deep Carious Cavity Hole + Glistening Yellow-Green Coronal Pus + Periapical Abscess & Buccal Fistula!
      const cx = isAnt ? tc.outDir[0]*rz*0.82 : 0;
      const cy = isAnt ? 0 : occDirY * ry * 0.78;
      const cz = isAnt ? tc.outDir[2]*rz*0.82 : 0;
      const cr = (isAnt ? 0.0020 : 0.0026) * (0.75 + 0.30*sev);
      addLobed(cx, cy, cz, cr, cr*0.65, cr, 12, 16, 0.14, 16.0, 0.25, 24.1);
      addLobed(cx + (isAnt?tc.outDir[0]*0.0004:0), cy + (isAnt?0:occDirY*0.0004), cz + (isAnt?tc.outDir[2]*0.0004:0), cr*0.58, cr*0.48, cr*0.58, 12, 16, 0.12, 26.0, 0.92, 24.2);
      const ax = 0, ay = rootDirY * 0.0128, az = 0;
      const ar = 0.0028 + 0.0020 * sev;
      addLobed(ax, ay, az, ar*1.20, ar*1.10, ar*1.20, 12, 16, 0.14, 7.0, 0.32, 24.3);
      addLobed(ax, ay, az, ar, ar*0.92, ar, 12, 16, 0.16, 26.0, 0.85, 24.4);
      const fx = tc.outDir[0]*0.0058, fz = tc.outDir[2]*0.0058;
      addTube([[ax, ay, az], [ax+fx*0.55, ay, az+fz*0.55], [ax+fx, ay, az+fz]], [0.0012, 0.0009, 0.0015], 10, 26.0, 0.94);
    } else if (kind === 25) {
      // Restorative Filling: Silver Amalgam (21) or Composite Resin (22)
      const useComp = (rmat === "composite") || (rmat === "auto" && isAnt);
      const fmt = useComp ? 22.0 : 21.0;
      const cx = isAnt ? tc.outDir[0]*rz*0.86 : 0;
      const cy = isAnt ? 0 : occDirY * ry * 0.72;
      const cz = isAnt ? tc.outDir[2]*rz*0.86 : 0;
      const fx = (isAnt ? 0.0020 : 0.0026) * (0.75 + 0.30*sev);
      const fz = (isAnt ? 0.0018 : 0.0034) * (0.75 + 0.30*sev);
      addLobed(cx, cy, cz, fx, 0.0015, fz, 12, 18, 0.10, fmt, 0.92, 25.1);
      addLobed(cx, cy - occDirY*0.0012, cz, fx*0.72, 0.0014, fz*0.72, 10, 14, 0.05, fmt, 0.88, 25.2);
    } else if (kind === 26) {
      // Full-Coverage Crown (22k Gold = 23 or Monolithic Zirconia = 24) + Optional 3-Unit Bridge + Gutta-Percha Endo (27)!
      const cmt = (rmat === "gold") ? 23.0 : 24.0;
      addCrownSculpt(0, 0, 0, cmt);
      if (en && !br) addEndoCones(0, 0, 0);
      if (br) {
        const quad = Math.floor(fdi / 10);
        const pA = Math.max(1, Math.min(6, tc.pos - 1));
        const pB = Math.max(3, Math.min(8, tc.pos + 1));
        const tA = resolveWebFdiTooth(m, quad * 10 + pA);
        const tB = resolveWebFdiTooth(m, quad * 10 + pB);
        if (tA) {
          const dA = [tA.cF[0]-cF[0], tA.cF[1]-cF[1], tA.cF[2]-cF[2]];
          addCrownSculpt(dA[0], dA[1], dA[2], cmt);
          addTube([[0,0,0], [dA[0]*0.5, dA[1]*0.5, dA[2]*0.5], dA], [0.0021, 0.0018, 0.0021], 12, cmt, 0.90);
          if (en) addEndoCones(dA[0], dA[1], dA[2]);
        }
        if (tB) {
          const dB = [tB.cF[0]-cF[0], tB.cF[1]-cF[1], tB.cF[2]-cF[2]];
          addCrownSculpt(dB[0], dB[1], dB[2], cmt);
          addTube([[0,0,0], [dB[0]*0.5, dB[1]*0.5, dB[2]*0.5], dB], [0.0021, 0.0018, 0.0021], 12, cmt, 0.90);
          if (en) addEndoCones(dB[0], dB[1], dB[2]);
        }
      }
    } else if (kind === 27) {
      // Real 3D 9-Thread Helical Grade-5 Titanium Dental Implant Screw (25) + Abutment + Zirconia/Gold Crown!
      const cmt = (rmat === "gold") ? 23.0 : 24.0;
      addCrownSculpt(0, 0, 0, cmt);
      const crestY = rootDirY * (ry * 0.78);
      const lenM = 0.0102 + 0.0016 * sev;
      const radM = isMol ? 0.00225 : 0.00180;
      const abutH = 0.0028, kR = 48, kS = 24, st = kS + 1, nThr = 9;
      const base = posF.length / 3;
      for (let r = 0; r <= kR; ++r) {
        const u = r / kR, s = -abutH + u * (lenM + abutH);
        const y = crestY + rootDirY * s;
        let bR = radM, tAmp = 0;
        if (s < 0) {
          bR = radM * (0.86 - 0.16 * (-s / abutH));
        } else {
          const tb = Math.max(0, Math.min(1, s / lenM));
          bR = radM * (1.0 - 0.24 * tb * tb);
          if (tb > 0.88) bR *= Math.sqrt(Math.max(0.02, 1.0 - Math.pow((tb - 0.88) / 0.12, 2)));
          const env = Math.max(0, Math.min(1, (tb - 0.08)/0.08)) * Math.max(0, Math.min(1, (0.88 - tb)/0.08));
          tAmp = 0.00044 * env;
        }
        for (let i = 0; i <= kS; ++i) {
          const a = (i / kS) * Math.PI * 2;
          const hlx = Math.sin(a + (s / lenM) * nThr * Math.PI * 2);
          const rdg = Math.pow(0.5 + 0.5 * hlx, 1.75);
          const rr = bR + tAmp * rdg;
          pushV(Math.cos(a)*rr, y, Math.sin(a)*rr, Math.cos(a), 0, Math.sin(a), 25.0, 0.76 + 0.18*rdg);
        }
      }
      const flp = (rootDirY > 0);
      for (let r = 0; r < kR; ++r) for (let i = 0; i < kS; ++i) {
        const a = base + r*st + i, b = a+1, c = a+st, d = c+1;
        if (!flp) idx.push(a, b, c, b, d, c); else idx.push(a, c, b, b, c, d);
      }
    }
  }

  const vao = gl.createVertexArray();
  gl.bindVertexArray(vao);
  const up = (locI, arr, sz) => {
    const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(arr), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(locI); gl.vertexAttribPointer(locI, sz, gl.FLOAT, false, 0, 0);
  };
  up(0, posF, 3); up(1, nrm, 3); up(2, posM, 3); up(3, nrm, 3); up(4, posA, 3);
  up(5, mat, 1); up(6, ao, 1); up(7, jid, 1);
  const ibo = gl.createBuffer(); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint32Array(idx), gl.STATIC_DRAW);
  gl.bindVertexArray(null);
  const entry = { kind, vao, numIndices: idx.length, cF, cM, cA, jidVal: Math.round(jidVal) };
  state.tumorOverlayCache.set(cacheKey, entry);
  return entry;
}

function getPathologyOverlays(m) {
  const ovs = [];
  for (const [k, cfg] of state.activePathos.entries()) {
    const ov = getSinglePathologyOverlay(m, k, cfg.sev, cfg);
    if (ov) ovs.push(ov);
  }
  return ovs;
}

function buildPathologyTelemetryHtml(imp) {
  const isMale = state.sexMorph >= 0.5;
  const ageBmd = 1.0 - (isMale ? 0.42 : 0.56) * Math.max(0, Math.min(1.1, (state.ageYears - 32)/58));
  const femLim = Math.max(55, (isMale ? 7200 : 5900) * (state.heightM/1.70) * ageBmd * imp.femStr / 9.80665);
  const tibLim = Math.max(55, (isMale ? 6600 : 5400) * (state.heightM/1.70) * ageBmd * imp.tibStr / 9.80665);
  const l5Lim = Math.max(85, (isMale ? 7400 : 6100) * (state.heightM/1.70) * ageBmd * imp.l5Str / 9.80665);
  const mirelsCol = imp.mirels >= 9 ? "var(--red)" : (imp.mirels >= 7 ? "var(--amber)" : "var(--green)");
  const tScoreCol = imp.bmdT <= -2.5 ? "var(--red)" : (imp.bmdT <= -1.0 ? "var(--amber)" : "var(--green)");
  const riskCol = imp.fractureRisk10yPct >= 20 ? "var(--red)" : (imp.fractureRisk10yPct >= 10 ? "var(--amber)" : "var(--green)");
  const alertHtml = imp.mirels >= 9
    ? `<div class="alert-box"><b>PATHOLOGIC FRACTURE DANGER (Mirels ${imp.mirels}/12):</b> Cortical destruction slashes bone load tolerance to <b>${Math.min(femLim, tibLim).toFixed(0)} kgf</b>. Prophylactic surgical fixation clinically indicated.</div>`
    : (imp.bmdT <= -2.5
      ? `<div class="alert-box" style="border-color:var(--amber);color:#ffe0a8"><b>WHO OSTEOPOROSIS (${imp.bmdT.toFixed(1)} T-Score, ${Math.round(state.ageYears)}y):</b> 10-yr fracture risk <b>${imp.fractureRisk10yPct.toFixed(1)}%</b> &middot; Femoral cortex <b>${imp.corticalThicknessMm.toFixed(1)} mm</b>.</div>`
      : "");
  const kvHtml = `
    <div class="kv"><span>ICD-11 / WHO BMD</span><strong style="color:${tScoreCol}">${imp.meta.icd11} &middot; ${(imp.bmdT >= 0 ? "+" : "") + imp.bmdT.toFixed(1)} (${imp.bmdClass})</strong></div>
    <div class="kv"><span>10y Fracture Risk</span><strong style="color:${riskCol}">${imp.fractureRisk10yPct.toFixed(1)}% &middot; ${imp.bmdGcm2.toFixed(2)} g/cm&sup2;</strong></div>
    <div class="kv"><span>Cortex / Kyphosis</span><strong>${imp.corticalThicknessMm.toFixed(1)} mm &middot; ${imp.kyphosisDeg.toFixed(0)}&deg;</strong></div>
    <div class="kv"><span>Mirels Fracture</span><strong style="color:${mirelsCol}">${imp.mirels > 0 ? imp.mirels + " / 12" : "Baseline"}</strong></div>
    <div class="kv"><span>Femur Limit</span><strong style="color:${imp.femStr < 0.55 ? "var(--red)" : "var(--text)"}">${femLim.toFixed(0)} kgf (${Math.round(imp.femStr*100)}%)</strong></div>
    <div class="kv"><span>L5/S1 Limit</span><strong style="color:${imp.l5Str < 0.65 ? "var(--amber)" : "var(--text)"}">${l5Lim.toFixed(0)} kgf (${Math.round(imp.l5Str*100)}%)</strong></div>
    <div class="kv"><span>${imp.calcGrade > 0 ? "Plaque / Tartar" : (imp.icdasStage > 0 ? "ICDAS Caries" : (state.activePathos.has(17) || state.activePathos.has(18) ? "Haller Index" : (state.activePathos.has(23) ? "Hallux Angle" : "World Cases")))}</span><strong>${imp.calcGrade > 0 ? `PI ${(imp.plaqueIdx*3).toFixed(1)} | Gr ${imp.calcGrade}` : (imp.icdasStage > 0 ? `Stage ${imp.icdasStage}/6` : (state.activePathos.has(17) || state.activePathos.has(18) ? imp.hallerIdx.toFixed(2) : (state.activePathos.has(23) ? `${imp.hvDeg.toFixed(0)}&deg;` : (imp.prevPct > 0 ? fmtPop(imp.worldCases) : "Baseline"))))}</strong></div>
    <div class="kv"><span>Bite / Spinal ROM</span><strong>${Math.round(imp.biteFac*100)}% &middot; ${Math.round(imp.spinalRom*100)}%</strong></div>
  `;
  return { alertHtml, kvHtml };
}

function updatePathologyTelemetryDom() {
  if (typeof document === "undefined") return;
  const kv = document.getElementById("patho-telemetry-kv");
  const al = document.getElementById("patho-fracture-alert");
  if (!kv && !al) return;
  const imp = getPathologyImpact();
  const built = buildPathologyTelemetryHtml(imp);
  if (kv) kv.innerHTML = built.kvHtml;
  if (al) al.innerHTML = built.alertHtml;
}

function renderPathologyTab() {
  const el = (typeof document !== "undefined") ? document.getElementById("tab-patho") : null;
  if (!el) return;
  const imp = getPathologyImpact();
  const builtTel = buildPathologyTelemetryHtml(imp);
  const activeIds = Array.from(state.activePathos.keys());
  const visibleCatalog = PATHO_CATALOG.filter(p => p.id !== 0 && (state.pathoCat === "all" || p.cat === state.pathoCat));
  const focusCfg = state.activePathos.get(state.pathoKind);
  const checkRes = evaluateSitePlausibility(state.pathoCheckKind, state.pathoCheckSite);
  const tierBadge = {
    primary:    { txt: "CLASSIC PRIMARY SITE",    bg: "#103224", fg: "#45d483", bd: "#2a7c52" },
    secondary:  { txt: "KNOWN SECONDARY SITE",    bg: "#10283d", fg: "#52b7ff", bd: "#2b6b9e" },
    rare:       { txt: "RARE / POSSIBLE",         bg: "#382910", fg: "#f5b942", bd: "#8e631e" },
    impossible: { txt: "ANATOMICALLY IMPOSSIBLE", bg: "#3a1218", fg: "#ff6b6b", bd: "#9c2d3b" },
  }[checkRes.tier];
  const fdiChoices = [18,17,16,15,14,13,12,11,21,22,23,24,25,26,27,28,48,47,46,45,44,43,42,41,31,32,33,34,35,36,37,38];

  el.innerHTML = `
    <div class="card">
      <h3>Pathology &amp; Anomalies Stack (${activeIds.length}/8) <button class="mini-btn" id="btn-patho-clear">Clear All</button></h3>
      ${activeIds.length > 0 ? `
        <div style="display:flex;flex-wrap:wrap;gap:4px;margin-bottom:7px">
          ${activeIds.map(id => {
            const pm = PATHO_CATALOG[id];
            const isFoc = (id === state.pathoKind);
            return `<span class="tag" data-chip="${id}" style="cursor:pointer;border:1px solid ${isFoc ? "var(--accent)" : (pm.danger ? "var(--red)" : "var(--border)")};color:${pm.danger ? "#ffb8b8" : "var(--text)"};display:inline-flex;align-items:center;gap:4px">
              ${pm.short} <b data-rm="${id}" style="color:var(--red);padding-left:2px">&times;</b>
            </span>`;
          }).join("")}
        </div>
      ` : `<p class="note" style="margin-bottom:6px">Click any condition below to stack up to <b>8 simultaneous</b> dental, tumor, spinal &amp; congenital layers!</p>`}
      <div style="display:flex;gap:3px;margin-bottom:6px;flex-wrap:wrap">
        ${[["all","All (30)"],["tumor","Tumors"],["dental","Dental (10)"],["spine","Spine/Sys"],["cong","Congenital"]].map(([k, lb]) =>
          `<button class="mini-btn ${state.pathoCat === k ? "active" : ""}" data-pcat="${k}" style="flex:1;font-size:10px;padding:3px 4px">${lb}</button>`
        ).join("")}
      </div>
      <div class="pose-grid" style="max-height:220px;overflow-y:auto;padding-right:2px">
        ${visibleCatalog.map(p => `
          <button class="pose-btn ${p.danger ? "danger" : ""} ${state.activePathos.has(p.id) ? "active" : ""}" data-pk="${p.id}">
            ${p.short}<small>${p.sub}</small>
          </button>
        `).join("")}
      </div>
      ${focusCfg ? `
        <div class="j-row" style="margin-top:8px">
          <label style="color:var(--accent)">${imp.meta.short.slice(0,14)}</label>
          <input type="range" id="patho-sev-sl" min="0.10" max="1.00" step="0.05" value="${focusCfg.sev.toFixed(2)}"/>
          <span id="patho-sev-v">${Math.round(focusCfg.sev * 100)}%</span>
        </div>
      ` : ""}
      ${state.activePathos.has(5) ? `
        <div class="j-row">
          <label>Cobb Angle</label>
          <input type="range" id="patho-cobb-sl" min="10" max="65" step="1" value="${Math.round(state.activePathos.get(5).cobb || state.pathoCobbDeg)}"/>
          <span id="patho-cobb-v">${Math.round(state.activePathos.get(5).cobb || state.pathoCobbDeg)}&deg;</span>
        </div>
      ` : ""}
      ${(state.activePathos.has(9) || state.activePathos.has(24) || state.activePathos.has(25) || state.activePathos.has(26) || state.activePathos.has(27) || state.activePathos.has(30)) ? `
        <div class="ctrl-row" style="margin-top:5px;margin-bottom:3px">
          <label>Target Tooth:</label>
          <select id="patho-fdi-sel" style="flex:1">
            ${fdiChoices.map(n => `<option value="${n}" ${state.pathoFdiTooth === n ? "selected" : ""}>FDI ${n} (${n < 30 ? "Upper" : "Lower"})</option>`).join("")}
          </select>
        </div>
      ` : ""}
      ${(state.activePathos.has(25) || state.activePathos.has(26) || state.activePathos.has(27)) ? `
        <div class="ctrl-row" style="margin-bottom:3px">
          <label>Material:</label>
          <select id="patho-rmat-sel" style="flex:1">
            <option value="auto" ${state.pathoRestMat==="auto"?"selected":""}>Auto (Clinical Default)</option>
            <option value="amalgam" ${state.pathoRestMat==="amalgam"?"selected":""}>Silver Amalgam (~8500 HU)</option>
            <option value="composite" ${state.pathoRestMat==="composite"?"selected":""}>Composite Resin (~1450 HU)</option>
            <option value="ceramic" ${state.pathoRestMat==="ceramic"?"selected":""}>Zirconia Ceramic (~3200 HU)</option>
            <option value="gold" ${state.pathoRestMat==="gold"?"selected":""}>22k Dental Gold (~14000 HU)</option>
          </select>
        </div>
      ` : ""}
      ${state.activePathos.has(26) ? `
        <div class="ctrl-row" style="margin-bottom:0">
          <label><input type="checkbox" id="chk-p-bridge" ${state.pathoBridge ? "checked" : ""}/> 3-Unit Bridge</label>
          <label><input type="checkbox" id="chk-p-endo" ${state.pathoEndo ? "checked" : ""}/> Root Canal (Endo)</label>
        </div>
      ` : ""}
    </div>
    <div id="patho-fracture-alert">${builtTel.alertHtml}</div>
    <div class="card">
      <h3>Smart Anatomical Site Validator</h3>
      <div class="ctrl-row" style="margin-bottom:4px">
        <select id="val-kind" style="flex:1">
          ${PATHO_CATALOG.filter(p => p.id !== 0).map(p => `<option value="${p.id}" ${state.pathoCheckKind === p.id ? "selected" : ""}>${p.short}</option>`).join("")}
        </select>
      </div>
      <div class="ctrl-row" style="margin-bottom:6px">
        <select id="val-site" style="flex:1">
          ${ANATOMICAL_SITES.map((s, idx) => `<option value="${idx}" ${state.pathoCheckSite === idx ? "selected" : ""}>Site: ${s}</option>`).join("")}
        </select>
      </div>
      <div style="padding:7px 8px;border-radius:6px;background:${tierBadge.bg};border:1px solid ${tierBadge.bd}">
        <div style="display:flex;justify-content:space-between;align-items:center;font-size:10.5px;font-weight:700;color:${tierBadge.fg}">
          <span>${tierBadge.txt}</span>
          <span>${checkRes.pct}%</span>
        </div>
        <div style="font-size:10.5px;color:var(--text);margin-top:3px;line-height:1.35">${checkRes.reason}</div>
      </div>
    </div>
    <div class="card">
      <h3>Clinical &amp; Biomechanical Telemetry (${Math.round(state.ageYears)}y)</h3>
      <div class="kv-grid" id="patho-telemetry-kv">
        ${builtTel.kvHtml}
      </div>
      <p class="note" style="margin-top:6px"><b>${imp.meta.name}:</b> ${imp.meta.hallmark}</p>
      <div class="tags" style="margin-top:5px">
        ${imp.meta.pmids.map(id => `<a class="tag" style="text-decoration:none;color:var(--accent)" href="https://pubmed.ncbi.nlm.nih.gov/${id}/" target="_blank" rel="noopener">PMID:${id} &nearr;</a>`).join("")}
      </div>
    </div>
    <div class="card">
      <h3>Diagnostic Inspection Tools</h3>
      <div class="pose-grid">
        <button class="mini-btn" id="btn-p-focus">Focus Lesion</button>
        <button class="mini-btn" id="btn-p-teeth">Zoom to Teeth</button>
        <button class="mini-btn" id="btn-p-xray">X-Ray Radiograph</button>
        <button class="mini-btn" id="btn-p-slice">Axial Slice</button>
      </div>
      <button class="mini-btn active" id="btn-p-femur-spec" style="width:100%;margin-top:6px;padding:6px">
        Open High-Res C++26 Osteosarcoma Femur Specimen
      </button>
      <button class="mini-btn active" id="btn-p-molar-spec" style="width:100%;margin-top:5px;padding:6px">
        Open High-Res Multi-Layer Molar Caries Cutaway (FDI 46)
      </button>
    </div>
  `;

  const onPth = (sel, ev, fn) => { const n = el.querySelector(sel); if (n) n.addEventListener(ev, fn); };
  onPth("#btn-patho-clear", "click", () => {
    togglePathologyLayer(0);
    if (state.currentMeshKey === "FemurRightOsteosarcoma" || state.currentMeshKey === "MolarCariesSpecimen") {
      selectMeshKey("FullSkeleton206", { name: "Complete 206-Bone Rigged CT Skeleton" });
    }
    renderPathologyTab();
    if (state.activeTab === "stats") renderStatsTab();
  });
  el.querySelectorAll("[data-pcat]").forEach(b => b.addEventListener("click", () => {
    state.pathoCat = b.dataset.pcat;
    renderPathologyTab();
  }));
  el.querySelectorAll("[data-chip]").forEach(ch => ch.addEventListener("click", e => {
    const rmId = e.target && e.target.dataset && e.target.dataset.rm;
    if (rmId) {
      togglePathologyLayer(parseInt(rmId, 10));
    } else {
      const cid = parseInt(ch.dataset.chip, 10);
      state.pathoKind = cid;
      state.pathoCheckKind = cid;
    }
    renderPathologyTab();
  }));
  el.querySelectorAll("[data-pk]").forEach(b => b.addEventListener("click", () => {
    const id = parseInt(b.dataset.pk, 10);
    togglePathologyLayer(id);
    const isDentalOnly = (id === 9 || id === 14 || id === 15 || (id >= 24 && id <= 30));
    if (state.currentMeshKey !== "FullSkeleton206" && !(isDentalOnly && (state.currentMeshKey === "CraniumMandible" || state.currentMeshKey === "Mandible"))) {
      selectMeshKey("FullSkeleton206", { name: "Complete 206-Bone Rigged CT Skeleton" });
    }
    renderPathologyTab();
    updateHudBanner({ name: state.currentMeshKey === "CraniumMandible" ? "Cranium & Mandible (32 Teeth)" : "Complete 206-Bone Rigged CT Skeleton" });
  }));
  const sevSl = el.querySelector("#patho-sev-sl");
  if (sevSl) sevSl.addEventListener("input", e => {
    const v = parseFloat(e.target.value);
    state.pathoSeverity = v;
    if (state.activePathos.has(state.pathoKind)) state.activePathos.get(state.pathoKind).sev = v;
    const sv = el.querySelector("#patho-sev-v");
    if (sv) sv.textContent = `${Math.round(v * 100)}%`;
    updatePathologyTelemetryDom();
  });
  const cobbSl = el.querySelector("#patho-cobb-sl");
  if (cobbSl) cobbSl.addEventListener("input", e => {
    const v = parseFloat(e.target.value);
    state.pathoCobbDeg = v;
    if (state.activePathos.has(5)) state.activePathos.get(5).cobb = v;
    const cv = el.querySelector("#patho-cobb-v");
    if (cv) cv.innerHTML = `${Math.round(v)}&deg;`;
    updatePathologyTelemetryDom();
  });
  const fdiSel = el.querySelector("#patho-fdi-sel");
  if (fdiSel) fdiSel.addEventListener("change", e => {
    state.pathoFdiTooth = parseInt(e.target.value, 10);
    if (state.activePathos.has(state.pathoKind)) state.activePathos.get(state.pathoKind).fdi = state.pathoFdiTooth;
  });
  const rmatSel = el.querySelector("#patho-rmat-sel");
  if (rmatSel) rmatSel.addEventListener("change", e => {
    state.pathoRestMat = e.target.value;
    for (const dk of [25, 26, 27]) if (state.activePathos.has(dk)) state.activePathos.get(dk).rmat = state.pathoRestMat;
  });
  const brChk = el.querySelector("#chk-p-bridge");
  if (brChk) brChk.addEventListener("change", e => {
    state.pathoBridge = e.target.checked;
    if (state.activePathos.has(26)) state.activePathos.get(26).bridge = state.pathoBridge;
    renderPathologyTab();
  });
  const enChk = el.querySelector("#chk-p-endo");
  if (enChk) enChk.addEventListener("change", e => {
    state.pathoEndo = e.target.checked;
    if (state.activePathos.has(26)) state.activePathos.get(26).endo = state.pathoEndo;
  });
  const vKind = el.querySelector("#val-kind");
  if (vKind) vKind.addEventListener("change", e => { state.pathoCheckKind = parseInt(e.target.value, 10); renderPathologyTab(); });
  const vSite = el.querySelector("#val-site");
  if (vSite) vSite.addEventListener("change", e => { state.pathoCheckSite = parseInt(e.target.value, 10); renderPathologyTab(); });

  onPth("#btn-p-teeth", "click", () => {
    if (state.camMode === "fly") setCamMode("orbit");
    selectMeshKey("CraniumMandible", { name: "Cranium & Mandible (32 Permanent Teeth)" });
    state.targetYaw = 0.22; state.targetPitch = -0.04; state.targetDist = 1.05;
    state.targetPanX = 0.0; state.targetPanY = -0.32; state.targetPanZ = 0.25;
    renderPathologyTab();
  });
  onPth("#btn-p-focus", "click", () => {
    if (state.camMode === "fly") setCamMode("orbit");
    const k = state.pathoKind;
    if (state.currentMeshKey === "FemurRightOsteosarcoma") {
      state.targetYaw = 0.45; state.targetPitch = 0.08; state.targetDist = 1.55; state.targetPanX = 0; state.targetPanY = -0.35; state.targetPanZ = 0;
    } else if (k === 1 || k === 10 || k === 11) {
      state.targetYaw = -0.45; state.targetPitch = 0.05; state.targetDist = 0.92; state.targetPanX = -0.09; state.targetPanY = -0.22; state.targetPanZ = 0.02;
    } else if (k === 2 || k === 8) {
      state.targetYaw = -0.45; state.targetPitch = 0.04; state.targetDist = 0.96; state.targetPanX = -0.09; state.targetPanY = -0.48; state.targetPanZ = 0.02;
    } else if (k === 3 || k === 12) {
      state.targetYaw = -0.32; state.targetPitch = 0.16; state.targetDist = 0.88; state.targetPanX = 0.0; state.targetPanY = 0.68; state.targetPanZ = 0.02;
    } else if (k === 9 || k === 14 || k === 15 || (k >= 24 && k <= 30)) {
      if (state.currentMeshKey === "CraniumMandible") {
        state.targetYaw = 0.22; state.targetPitch = -0.04; state.targetDist = 1.05; state.targetPanX = 0; state.targetPanY = -0.32; state.targetPanZ = 0.25;
      } else if (state.currentMeshKey === "Mandible") {
        state.targetYaw = -0.25; state.targetPitch = 0.65; state.targetDist = 1.35; state.targetPanX = 0; state.targetPanY = 0.04; state.targetPanZ = 0.0;
      } else {
        state.targetYaw = 0.26; state.targetPitch = -0.02; state.targetDist = 0.62; state.targetPanX = 0.0; state.targetPanY = 0.63; state.targetPanZ = 0.08;
      }
    } else if (k === 13 || k === 19 || k === 22) {
      state.targetYaw = -0.38; state.targetPitch = 0.10; state.targetDist = 0.96; state.targetPanX = -0.06; state.targetPanY = 0.02; state.targetPanZ = 0.0;
    } else if (k === 16 || k === 17 || k === 18) {
      state.targetYaw = 0.58; state.targetPitch = 0.08; state.targetDist = 1.05; state.targetPanX = 0.0; state.targetPanY = 0.34; state.targetPanZ = 0.04;
    } else if (k === 20 || k === 21) {
      state.targetYaw = -0.45; state.targetPitch = 0.05; state.targetDist = 0.85; state.targetPanX = -0.24; state.targetPanY = -0.02; state.targetPanZ = 0.02;
    } else if (k === 23) {
      state.targetYaw = -0.25; state.targetPitch = 0.35; state.targetDist = 0.78; state.targetPanX = -0.08; state.targetPanY = -0.78; state.targetPanZ = 0.06;
    } else {
      state.targetYaw = 0.18; state.targetPitch = 0.06; state.targetDist = 1.55; state.targetPanX = 0.0; state.targetPanY = 0.18; state.targetPanZ = 0.0;
    }
  });
  onPth("#btn-p-xray", "click", () => {
    state.renderMode = (state.renderMode === 1) ? 0 : 1;
    document.querySelectorAll("#mode-toggle button").forEach(b => b.classList.toggle("active", parseInt(b.dataset.mode, 10) === state.renderMode));
  });
  onPth("#btn-p-slice", "click", () => {
    state.renderMode = 2;
    document.querySelectorAll("#mode-toggle button").forEach(b => b.classList.toggle("active", parseInt(b.dataset.mode, 10) === 2));
    state.sliceAxis = 1;
    const sa = document.getElementById("slice-axis");
    const ss = document.getElementById("slice-slider");
    const sv = document.getElementById("slice-val");
    if (sa) sa.value = "1";
    const targetNorm = (state.currentMeshKey === "FemurRightOsteosarcoma") ? -0.46 : (state.pathoKind === 2 ? -0.52 : -0.30);
    state.sliceNorm = targetNorm;
    if (ss) ss.value = String(targetNorm);
    if (sv) sv.textContent = `${Math.round((targetNorm * 0.5 + 0.5) * 100)}%`;
  });
  onPth("#btn-p-femur-spec", "click", () => {
    if (!state.activePathos.has(1)) togglePathologyLayer(1);
    selectMeshKey("FemurRightOsteosarcoma", { name: "Right Femur - Osteosarcoma (C++26 Sunburst + Codman)" });
    state.targetYaw = 0.52; state.targetPitch = 0.08; state.targetDist = 1.95;
    state.targetPanX = 0; state.targetPanY = -0.18; state.targetPanZ = 0;
    renderPathologyTab();
  });
  onPth("#btn-p-molar-spec", "click", () => {
    if (!state.activePathos.has(9)) togglePathologyLayer(9);
    state.selectedBoneId = "molar_caries_fdi46";
    const b = findBone("molar_caries_fdi46");
    selectMeshKey("MolarCariesSpecimen", b || { name: "Molar Caries Cutaway (FDI 46, ICDAS 1-6)" });
    state.targetYaw = 0.35; state.targetPitch = 0.24; state.targetDist = 1.90;
    state.targetPanX = 0; state.targetPanY = 0; state.targetPanZ = 0;
    renderPathologyTab();
  });
}

// ============================================================================
// RNEA External Load Biomechanics, Stress Heatmap & Ergonomic Posture Optimizer
// (Mirrors C++26 bs::physics::ergonomic_load_solver & bs::demographics_facts)
// ============================================================================
const SEG_MASS_FRAC = [0.132,0.118,0.186,0.018,0.054,0.010,0.015,0.015,0.027,0.027,0.016,0.016,0.006,0.006,0.118,0.118,0.045,0.045,0.014,0.014];
const JOINT_AREA_M2 = [0.0018,0.00155,0.00125,0.00055,0.00045,0.00025,0.0006,0.0006,0.00085,0.00085,0.00065,0.00065,0.00045,0.00045,0.0016,0.0016,0.00145,0.00145,0.0011,0.0011];
const MUSCLE_LEVER_M = [0.065,0.058,0.055,0.042,0.038,0.035,0.045,0.045,0.036,0.036,0.042,0.042,0.028,0.028,0.062,0.062,0.048,0.048,0.052,0.052];
const SAFE_FORCE_N = [4200,3400,2800,950,650,500,1400,1400,1600,1600,1200,1200,750,750,3600,3600,3200,3200,2800,2800];
const PRIM_CHILD = [1,2,3,4,-1,-1,8,9,10,11,12,13,-1,-1,16,17,18,19,-1,-1];
const TERM_OFF = [[0,0,0],[0,0,0],[0,0,0],[0,0,0],[0,0.08,0.01],[0,-0.04,0.04],[0,0,0],[0,0,0],[0,0,0],[0,0,0],[0,0,0],[0,0,0],[0,-0.07,0],[0,-0.07,0],[0,0,0],[0,0,0],[0,0,0],[0,0,0],[0,-0.04,0.06],[0,-0.04,0.06]];

function getActivePayloads(tSec) {
  const m = Math.max(0, state.loadMassKg);
  if (state.loadPreset === "none" || m <= 0.01) return [];
  // Add dynamic vertical/fore-aft inertial acceleration when Walking Gait is active!
  const isWalk = (state.poseName === "walking" && state.playing);
  const ay = isWalk ? Math.sin(tSec * 0.92 * Math.PI * 4.0) * 1.9 : 0.0;
  const az = isWalk ? Math.cos(tSec * 0.92 * Math.PI * 2.0) * 1.2 : 0.0;
  if (state.loadPreset === "r_bag") return [{ j: 13, mass: m, off: [0, -0.09, 0.02], acc: [0, ay, az], lbl: `${m.toFixed(0)} kg Bag` }];
  if (state.loadPreset === "l_bag") return [{ j: 12, mass: m, off: [0, -0.09, 0.02], acc: [0, ay, -az], lbl: `${m.toFixed(0)} kg Bag` }];
  if (state.loadPreset === "box2h") return [
    { j: 12, mass: m*0.5, off: [0, -0.04, 0.14], acc: [0, ay, az], lbl: `${(m*0.5).toFixed(0)} kg` },
    { j: 13, mass: m*0.5, off: [0, -0.04, 0.14], acc: [0, ay, az], lbl: `${m.toFixed(0)} kg Box` },
  ];
  if (state.loadPreset === "backpack") return [{ j: 2, mass: m, off: [0, 0.08, -0.17], acc: [0, ay, 0], lbl: `${m.toFixed(0)} kg Pack` }];
  if (state.loadPreset === "r_strap") return [{ j: 7, mass: m, off: [-0.10, -0.02, -0.02], acc: [0, ay, 0], lbl: `${m.toFixed(0)} kg Strap` }];
  return [];
}

function v3Cross(a, b) { return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]; }
function v3Add(a, b) { return [a[0]+b[0], a[1]+b[1], a[2]+b[2]]; }
function v3Sub(a, b) { return [a[0]-b[0], a[1]-b[1], a[2]-b[2]]; }
function v3Scale(a, s) { return [a[0]*s, a[1]*s, a[2]*s]; }
function v3Len(a) { return Math.hypot(a[0], a[1], a[2]); }
function v3Norm(a) { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0]/l, a[1]/l, a[2]/l]; }
function matRotVec(m, v) { return [m[0]*v[0]+m[4]*v[1]+m[8]*v[2], m[1]*v[0]+m[5]*v[1]+m[9]*v[2], m[2]*v[0]+m[6]*v[1]+m[10]*v[2]]; }

function computeLoadMetrics(m, rigData, tSec) {
  if (!m || !m.rigged || !m.rig || m.key !== "FullSkeleton206") return null;
  const isMale = state.sexMorph >= 0.5;
  const bodyMass = (isMale ? 23.2 : 21.6) * state.heightM * state.heightM;
  const gAcc = (state.poseName === "microgravity") ? 0.0 : 9.80665;
  const gVec = [0, -gAcc, 0];
  const ageLoss = Math.max(0, Math.min(1.1, (state.ageYears - 32.0) / 58.0));
  const pathoImp = getPathologyImpact();
  const vertLimKgf = Math.max(85, ((isMale ? 7400 : 6100) * (state.heightM / 1.70) * (1.0 - (isMale ? 0.42 : 0.56) * ageLoss) * pathoImp.l5Str) / 9.80665);
  const femLimKgf = Math.max(55, ((isMale ? 7200 : 5900) * (state.heightM / 1.70) * (1.0 - (isMale ? 0.42 : 0.56) * ageLoss) * pathoImp.femStr) / 9.80665);
  const tibLimKgf = Math.max(55, ((isMale ? 6600 : 5400) * (state.heightM / 1.70) * (1.0 - (isMale ? 0.42 : 0.56) * ageLoss) * pathoImp.tibStr) / 9.80665);

  const pW = rigData.worldPivots;
  const mats = rigData.mats;
  const segM = [], segCom = [], segF = [], segMom = [];
  let totMP = [0,0,0], totM = 0;

  for (let i = 0; i < NUM_JOINTS; ++i) {
    const mi = bodyMass * SEG_MASS_FRAC[i];
    segM.push(mi);
    const ch = PRIM_CHILD[i];
    const com = (ch >= 0) ? v3Scale(v3Add(pW[i], pW[ch]), 0.5) : v3Add(pW[i], matRotVec(mats[i], TERM_OFF[i]));
    segCom.push(com);
    const f = v3Scale(gVec, mi);
    segF.push(f);
    segMom.push(v3Cross(v3Sub(com, pW[i]), f));
    totMP = v3Add(totMP, v3Scale(com, mi));
    totM += mi;
  }

  const payloads = getActivePayloads(tSec);
  const payloadWorld = [];
  let extMass = 0;
  for (const pl of payloads) {
    extMass += pl.mass;
    const pApp = v3Add(pW[pl.j], matRotVec(mats[pl.j], pl.off));
    const fExt = v3Scale(v3Sub(gVec, pl.acc), pl.mass);
    segF[pl.j] = v3Add(segF[pl.j], fExt);
    segMom[pl.j] = v3Add(segMom[pl.j], v3Cross(v3Sub(pApp, pW[pl.j]), fExt));
    totMP = v3Add(totMP, v3Scale(pApp, pl.mass));
    totM += pl.mass;
    payloadWorld.push({ p: pApp, f: fExt, lbl: pl.lbl, mass: pl.mass });
  }
  const comW = v3Scale(totMP, 1.0 / Math.max(totM, 1e-5));

  // Upper body RNEA (13 -> 1)
  const netF = segF.map(f => [...f]), netM = segMom.map(x => [...x]);
  for (let i = 13; i >= 1; --i) {
    const par = m.rig[i].parent;
    if (par < 0) continue;
    const arm = v3Sub(pW[i], pW[par]);
    netF[par] = v3Add(netF[par], netF[i]);
    netM[par] = v3Add(netM[par], v3Add(netM[i], v3Cross(arm, netF[i])));
  }

  const bosMid = v3Scale(v3Add(pW[18], pW[19]), 0.5);
  const stanceW = Math.max(0.10, Math.abs(pW[18][0] - pW[19][0]));
  const fracL = Math.max(0.05, Math.min(0.95, 0.5 + (comW[0] - bosMid[0]) / stanceW));
  const fracR = 1.0 - fracL;
  const comErrMm = Math.hypot(comW[0] - bosMid[0], comW[2] - bosMid[2]) * 1000.0;

  let totDown = [0,0,0];
  for (let i = 0; i < NUM_JOINTS; ++i) totDown = v3Add(totDown, segF[i]);
  const grf = v3Scale(totDown, -1.0);
  const chains = [[18,16,14],[19,17,15]];
  const fracs = [fracL, fracR];
  for (let s = 0; s < 2; ++s) {
    let fUp = v3Scale(grf, fracs[s]), mUp = [0,0,0];
    let pPrev = v3Add(pW[chains[s][0]], [0, -0.04, 0.03]);
    for (const j of chains[s]) {
      fUp = v3Add(fUp, segF[j]);
      mUp = v3Add(mUp, v3Cross(v3Sub(pPrev, pW[j]), fUp));
      netF[j] = fUp; netM[j] = mUp; pPrev = pW[j];
    }
  }

  const joints = [];
  const stressArr = new Float32Array(NUM_JOINTS);
  for (let i = 0; i < NUM_JOINTS; ++i) {
    const f = netF[i], t = netM[i];
    const fMag = v3Len(f), tMag = v3Len(t);
    const axY = matRotVec(mats[i], [0, 1, 0]);
    const fAx = Math.abs(f[0]*axY[0] + f[1]*axY[1] + f[2]*axY[2]);
    const fSh = Math.sqrt(Math.max(0, fMag*fMag - fAx*fAx));
    const fComp = fAx + tMag / MUSCLE_LEVER_M[i];
    const mpa = (fComp / JOINT_AREA_M2[i]) * 1e-6;
    let lim = SAFE_FORCE_N[i];
    if (i === 1) lim = Math.min(3400, vertLimKgf * 9.80665 * 0.62);
    else if (i === 2) lim *= pathoImp.l5Str;
    else if (i === 15) lim = Math.min(lim, femLimKgf * 9.80665 * 0.55);
    else if (i === 17) lim = Math.min(lim, tibLimKgf * 9.80665 * 0.55);
    const sr = Math.min(2.0, fComp / Math.max(lim, 160));
    // Highlight focal malignant bone cancer / severe lytic bone on the 3D stress map immediately!
    stressArr[i] = ((state.activePathos.has(1) && i === 15) || (state.activePathos.has(10) && i === 15) || (state.activePathos.has(2) && i === 17))
      ? Math.max(sr, 0.55 + 0.55 * pathoImp.sev)
      : sr;
    joints.push({ fComp, fSh, tMag, kgf: fComp / 9.80665, shearKgf: fSh / 9.80665, mpa, sr });
  }

  const lum = joints[1];
  const stressFrac = lum.kgf / Math.max(vertLimKgf, 85);
  const wearYrs = (stressFrac > 0.12) ? Math.max(0.05, Math.min(80, (Math.pow(0.85 / stressFrac, 6) * 5000) / 250000)) : 80.0;
  const ageMusc = 1.0 - 0.34 * Math.max(0, Math.min(1, (state.ageYears - 35) / 55));
  const maxShNm = (isMale ? 78.0 : 54.0) * ageMusc;
  const maxElNm = (isMale ? 72.0 : 48.0) * ageMusc;
  let cEff = 0;
  for (let i = 1; i < NUM_JOINTS; ++i) cEff += joints[i].sr * joints[i].sr * 0.22;
  for (const jSh of [8, 9]) {
    const rSh = joints[jSh].tMag / Math.max(18, maxShNm);
    cEff += 1.65 * rSh * rSh + (rSh > 1 ? 5.0 * (rSh - 1) * (rSh - 1) : 0);
  }
  for (const jEl of [10, 11]) {
    const rEl = joints[jEl].tMag / Math.max(15, maxElNm);
    cEff += 1.45 * rEl * rEl + (rEl > 1 ? 5.0 * (rEl - 1) * (rEl - 1) : 0);
  }
  const cost = 2.4*Math.pow(lum.fComp/2000,2) + 1.8*Math.pow(lum.fSh/500,2) + 2.2*Math.pow(comErrMm/35,2) + cEff;
  const pathoImminent = (pathoImp.mirels >= 9) || (state.activePathos.has(4) && stressFrac > 0.55);

  const l5Mpa = lum.mpa * 1.35;
  const l5Kpa = l5Mpa * 1000.0;
  const l5ShearKpa = (lum.fSh / JOINT_AREA_M2[1]) * 1e-3;
  const vertLimKn = (vertLimKgf * 9.80665) * 1e-3;
  const femLimKn = (femLimKgf * 9.80665) * 1e-3;
  const safetyFactor = vertLimKgf / Math.max(1.0, lum.kgf);
  const lumbarFlexDeg = Math.abs((state.jointEuler && state.jointEuler[1] ? state.jointEuler[1][0] : 0.0));

  return {
    bodyMass, extMass, gAcc, vertLimKgf, femLimKgf, tibLimKgf, vertLimKn, femLimKn,
    pathoImp, pathoImminent, comW, bosMid, comErrMm,
    leftPct: fracL*100, rightPct: fracR*100,
    l5Kgf: lum.kgf, l5ShearKgf: lum.shearKgf, l5Mpa, l5Kpa, l5ShearKpa,
    safetyFactor, lumbarFlexDeg,
    bmdT: pathoImp.bmdT, bmdClass: pathoImp.bmdClass,
    corticalThicknessMm: pathoImp.corticalThicknessMm, fractureRisk10yPct: pathoImp.fractureRisk10yPct,
    niosh: lum.fComp / 3400.0, wearYrs, cost, joints, stressArr, payloadWorld, pW, maxShNm, maxElNm,
  };
}

function runOptimizePosture() {
  const m = state.activeMesh;
  if (!m || m.key !== "FullSkeleton206") {
    selectMeshKey("FullSkeleton206", { name: "Complete 206-Bone Rigged CT Skeleton" });
  }
  const mm = state.activeMesh;
  if (!mm || !mm.rigged) return;
  const ageMorph = (state.ageYears - 28.0) / (82.0 - 28.0);
  const evalNow = () => {
    const r = computeJointMatrices(mm, state.sexMorph, ageMorph, state.simTime);
    return computeLoadMetrics(mm, r, state.simTime);
  };
  const before = evalNow();
  if (!before) return;

  const pathoImp = getPathologyImpact();
  const spR = pathoImp.spinalRom, hpR = pathoImp.hipKneeRom;
  // Full carrying DoF space: trunk counterbalance, BOTH shoulders (flex + Y-rot + midline adduction/counterbalance),
  // elbows (straight-arm hang for heavy loads or tuck), and wide straddle hip/knee stance so 50 kg hangs between legs!
  const dofs = [
    [1,0,-14*spR,32*spR,-1,1], [1,2,-18*spR,18*spR,-1,1], [1,1,-14*spR,14*spR,-1,1],
    [2,0,-12*spR,22*spR,-1,1], [2,2,-18*spR,18*spR,-1,1],
    [8,0,-55,25,-1,1],  [8,1,-35,35,-1,1],  [8,2,-22,48,-1,1],
    [9,0,-55,25,-1,1],  [9,1,-35,35,-1,1],  [9,2,-48,22,-1,1],
    [10,0,-98,0,-1,1],  [11,0,-98,0,-1,1],
    [14,2,-2,28*hpR,15,-1], [14,0,-28*hpR,0,15,1], [16,0,0,38*hpR,17,1],
  ];
  const clonePose = () => state.jointEuler.map(e => [e[0], e[1], e[2]]);
  const setPose = (p) => { for (let i = 0; i < NUM_JOINTS; ++i) state.jointEuler[i] = [p[i][0], p[i][1], p[i][2]]; };

  const searchFrom = (seedPose) => {
    setPose(seedPose);
    let bestRep = evalNow(), bestCost = bestRep.cost, step = 8.0;
    for (let it = 0; it < 65 && step >= 0.35; ++it) {
      let imp = false;
      for (const [j, ax, lo, hi, sj, ss] of dofs) {
        const orig = state.jointEuler[j][ax];
        const origS = sj >= 0 ? state.jointEuler[sj][ax] : 0;
        for (const sgn of [-1, 1]) {
          const cand = Math.max(lo, Math.min(hi, orig + sgn * step));
          if (Math.abs(cand - orig) < 1e-3) continue;
          state.jointEuler[j][ax] = cand;
          if (sj >= 0) state.jointEuler[sj][ax] = cand * ss;
          const ev = evalNow();
          if (ev.cost + 1e-5 < bestCost) {
            bestCost = ev.cost; bestRep = ev; imp = true; break;
          } else {
            state.jointEuler[j][ax] = orig;
            if (sj >= 0) state.jointEuler[sj][ax] = origS;
          }
        }
      }
      if (!imp) step *= 0.5;
    }
    return { pose: clonePose(), rep: bestRep };
  };

  let best = searchFrom(clonePose());

  // Multi-start heavy-load seed (>= 18 kg): tests wide-straddle midline-drop straight-arm carry
  // so 35-50 kg drops straight down between/in front of widened legs directly under CoM!
  if ((state.loadPreset === "r_bag" || state.loadPreset === "l_bag" || state.loadPreset === "box2h") && state.loadMassKg >= 18) {
    const seed = Array.from({ length: NUM_JOINTS }, () => [0, 0, 0]);
    seed[14] = [-12*hpR, 14*hpR, 24*hpR];
    seed[15] = [-12*hpR, -14*hpR, -24*hpR];
    seed[16] = [20*hpR, 0, 0]; seed[17] = [20*hpR, 0, 0];
    if (state.loadPreset === "r_bag") {
      seed[1] = [4*spR, 0, 12*spR]; seed[2] = [3*spR, 0, 8*spR];
      seed[9] = [-14, 22, 18]; seed[11] = [-4, 0, 0]; // Right arm straight down & pulled between/in front of legs!
      seed[8] = [4, -10, 36];                         // Free left arm swings outward to counterbalance!
    } else if (state.loadPreset === "l_bag") {
      seed[1] = [4*spR, 0, -12*spR]; seed[2] = [3*spR, 0, -8*spR];
      seed[8] = [-14, -22, -18]; seed[10] = [-4, 0, 0];
      seed[9] = [4, 10, -36];
    } else {
      seed[1] = [6*spR, 0, 0];
      seed[8] = [-14, -18, -14]; seed[9] = [-14, 18, 14];
      seed[10] = [-8, 0, 0]; seed[11] = [-8, 0, 0];
    }
    const candB = searchFrom(seed);
    if (candB.rep.cost + 1e-5 < best.rep.cost) best = candB;
  }

  setPose(best.pose);
  const bestRep = best.rep;
  const dropPct = before.l5Kgf > 1 ? ((before.l5Kgf - bestRep.l5Kgf) / before.l5Kgf * 100) : 0;
  const shBefore = Math.max(before.joints[8].tMag, before.joints[9].tMag);
  const shAfter = Math.max(bestRep.joints[8].tMag, bestRep.joints[9].tMag);
  state.lastOptSummary = `L5/S1: ${before.l5Kgf.toFixed(0)} &rarr; <b>${bestRep.l5Kgf.toFixed(0)} kgf</b> (${dropPct >= 0 ? "-" : "+"}${Math.abs(dropPct).toFixed(0)}%) &middot; Sh.Torque: ${shBefore.toFixed(0)} &rarr; <b>${shAfter.toFixed(0)} N&middot;m</b> &middot; CoM: ${before.comErrMm.toFixed(0)} &rarr; <b>${bestRep.comErrMm.toFixed(0)} mm</b>`;
  state.lastLoadReport = bestRep;
  renderLoadsTab();
}

// Applies an anatomically natural holding/carrying posture for each external load preset
// (automatically adapts to straight-arm wide-straddle center hang for heavy >= 28 kg loads!)
function applyLoadHoldPose(presetKey) {
  state.poseName = "standing";
  state.rootRot = [0, 0, 0];
  state.rootY = 0.0;
  for (let i = 0; i < NUM_JOINTS; ++i) state.jointEuler[i] = [0, 0, 0];
  const heavy = state.loadMassKg >= 28;
  if (presetKey === "box2h") {
    if (heavy) {
      // Heavy 2-handed straddle carry: straight arms hanging between/in front of widened legs!
      state.jointEuler[1] = [8, 0, 0];
      state.jointEuler[8] = [-16, -16, -10]; state.jointEuler[9] = [-16, 16, 10];
      state.jointEuler[10] = [-10, 0, 0];    state.jointEuler[11] = [-10, 0, 0];
      state.jointEuler[14] = [-12, 12, 20];  state.jointEuler[15] = [-12, -12, -20];
      state.jointEuler[16] = [18, 0, 0];     state.jointEuler[17] = [18, 0, 0];
    } else {
      state.jointEuler[1] = [4, 0, 0]; state.jointEuler[2] = [3, 0, 0];
      state.jointEuler[8] = [-24, -14, 10]; state.jointEuler[9] = [-24, 14, -10];
      state.jointEuler[10] = [-92, 0, 0];   state.jointEuler[11] = [-92, 0, 0];
    }
  } else if (presetKey === "r_bag") {
    if (heavy) {
      // Heavy single-hand carry (30-50 kg): straight arm pulled close to midline/between widened thighs + contralateral counterbalance!
      state.jointEuler[1] = [4, 0, 10]; state.jointEuler[2] = [2, 0, 6];
      state.jointEuler[8] = [4, -8, 28];
      state.jointEuler[9] = [-12, 18, 12]; state.jointEuler[11] = [-5, 0, 0];
      state.jointEuler[14] = [-8, 10, 20]; state.jointEuler[15] = [-8, -10, -20];
      state.jointEuler[16] = [14, 0, 0];   state.jointEuler[17] = [14, 0, 0];
    } else {
      state.jointEuler[1] = [2, 0, 3];
      state.jointEuler[8] = [4, -4, 14];
      state.jointEuler[9] = [-6, 4, -8];
      state.jointEuler[10] = [-10, 0, 0]; state.jointEuler[11] = [-16, 0, 0];
    }
  } else if (presetKey === "l_bag") {
    if (heavy) {
      state.jointEuler[1] = [4, 0, -10]; state.jointEuler[2] = [2, 0, -6];
      state.jointEuler[9] = [4, 8, -28];
      state.jointEuler[8] = [-12, -18, -12]; state.jointEuler[10] = [-5, 0, 0];
      state.jointEuler[14] = [-8, 10, 20]; state.jointEuler[15] = [-8, -10, -20];
      state.jointEuler[16] = [14, 0, 0];   state.jointEuler[17] = [14, 0, 0];
    } else {
      state.jointEuler[1] = [2, 0, -3];
      state.jointEuler[8] = [-6, -4, 8];
      state.jointEuler[9] = [4, 4, -14];
      state.jointEuler[10] = [-16, 0, 0]; state.jointEuler[11] = [-10, 0, 0];
    }
  } else if (presetKey === "backpack") {
    state.jointEuler[1] = [6, 0, 0]; state.jointEuler[2] = [4, 0, 0];
    state.jointEuler[8] = [-36, -18, 12]; state.jointEuler[9] = [-36, 18, -12];
    state.jointEuler[10] = [-104, 0, 0];  state.jointEuler[11] = [-104, 0, 0];
  } else if (presetKey === "r_strap") {
    state.jointEuler[7] = [0, 0, -5];
    state.jointEuler[8] = [0, 0, 7];
    state.jointEuler[9] = [-34, 12, -12];
    state.jointEuler[10] = [-12, 0, 0]; state.jointEuler[11] = [-108, 0, 0];
  }
  updateHudBanner({ name: "Complete 206-Bone Rigged CT Skeleton" });
}

function renderLoadsTab() {
  const el = (typeof document !== "undefined") ? document.getElementById("tab-loads") : null;
  if (!el) return;
  const rep = state.lastLoadReport;
  const imp = getPathologyImpact();
  const presets = [
    ["none", "Unloaded", "Body weight only"],
    ["r_bag", "R-Hand Bag", "Asymmetric carry"],
    ["l_bag", "L-Hand Bag", "Asymmetric carry"],
    ["box2h", "2-Hand Box", "Anterior load"],
    ["backpack", "Backpack", "Posterior thorax"],
    ["r_strap", "R-Shoulder", "Strap / satchel"],
  ];
  const fmt = (n, d=1) => (typeof n === "number" && Number.isFinite(n) ? n.toFixed(d) : "-");
  const nioshCol = !rep ? "var(--green)" : (rep.niosh > 1.0 ? "var(--red)" : (rep.niosh > 0.65 ? "var(--amber)" : "var(--green)"));
  const bmdCol = imp.bmdT <= -2.5 ? "var(--red)" : (imp.bmdT <= -1.0 ? "var(--amber)" : "var(--green)");
  el.innerHTML = `
    <div class="card">
      <h3>External Load Presets</h3>
      <div class="pose-grid">
        ${presets.map(([k, nm, sub]) => `
          <button class="pose-btn ${state.loadPreset === k ? "active" : ""}" data-lpre="${k}">
            ${nm}<small>${sub}</small>
          </button>
        `).join("")}
      </div>
      <div class="j-row" style="margin-top:7px">
        <label>Payload Mass</label>
        <input type="range" id="load-mass-sl" min="0" max="50" step="1" value="${state.loadMassKg}"/>
        <span id="load-mass-v">${state.loadMassKg} kg</span>
      </div>
      <div class="ctrl-row" style="margin-top:4px;margin-bottom:0">
        <label><input type="checkbox" id="chk-autohold" ${state.autoHoldPose ? "checked" : ""}/> Auto-Pose Hold</label>
        <label><input type="checkbox" id="chk-heat" ${state.showHeatmap ? "checked" : ""}/> 3D Stress Map</label>
        <label><input type="checkbox" id="chk-fvec" ${state.showForceVectors ? "checked" : ""}/> Force Vectors</label>
      </div>
    </div>
    <div class="card">
      <h3>Ergonomic Posture Optimizer</h3>
      <div class="ctrl-row">
        <button class="mini-btn active" id="btn-opt-pose" style="flex:1;padding:6px">Optimize Posture</button>
        <button class="mini-btn" id="btn-stoop-test">Stoop Lift</button>
      </div>
      ${state.lastOptSummary ? `<p class="note" style="color:var(--green);margin-top:4px">${state.lastOptSummary}</p>` : `<p class="note">Computes injury-minimizing trunk counterbalance, arm tuck &amp; stance width within physiological ROM.</p>`}
    </div>
    <div class="card">
      <h3>Live RNEA Joint Pressures (${Math.round(state.ageYears)}y &middot; SI)</h3>
      ${state.loadStrengthWarn ? `<div class="alert-box" style="margin-bottom:6px;border-color:var(--amber);color:#ffd899"><b>Strength Cap:</b> ${state.loadStrengthWarn}</div>` : ""}
      ${rep && rep.pathoImminent ? `<div class="alert-box" style="margin-bottom:6px"><b>${rep.pathoImp.meta.short}:</b> Pathologic fracture risk (Femur limit ${rep.femLimKgf.toFixed(0)} kgf, Mirels ${rep.pathoImp.mirels}/12)</div>` : ""}
      <div class="kv-grid" id="loads-kv">
        <div class="kv"><span>L5/S1 Comp.</span><strong style="color:${nioshCol}">${rep ? fmt(rep.l5Kgf,0)+" kgf" : "-"}</strong></div>
        <div class="kv"><span>Disc Pressure</span><strong style="color:${nioshCol}">${rep ? fmt(rep.l5Kpa,0)+" kPa" : "-"}</strong></div>
        <div class="kv"><span>L5/S1 Shear</span><strong>${rep ? fmt(rep.l5ShearKpa,0)+" kPa ("+fmt(rep.l5ShearKgf,1)+" kgf)" : "-"}</strong></div>
        <div class="kv"><span>Fracture Limit</span><strong>${rep ? fmt(rep.vertLimKgf,0)+" kgf (SF "+fmt(rep.safetyFactor,1)+"x)" : "-"}</strong></div>
        <div class="kv"><span>WHO BMD / Risk</span><strong style="color:${bmdCol}">${(imp.bmdT>=0?"+":"")+imp.bmdT.toFixed(1)} &middot; ${imp.fractureRisk10yPct.toFixed(1)}%</strong></div>
        <div class="kv"><span>CoM / Flexion</span><strong>${rep ? fmt(rep.comErrMm,0)+" mm &middot; "+fmt(rep.lumbarFlexDeg,0)+"&deg;" : "-"}</strong></div>
        <div class="kv"><span>Foot Split L/R</span><strong>${rep ? Math.round(rep.leftPct)+"% / "+Math.round(rep.rightPct)+"%" : "-"}</strong></div>
        <div class="kv"><span>Disc Life (1k/d)</span><strong>${rep ? (rep.wearYrs >= 79 ? ">80 yrs" : fmt(rep.wearYrs,1)+" yrs") : "-"}</strong></div>
      </div>
      <p class="note" style="margin-top:5px">Switch to <b>Walking Gait</b> or <b>0-G Microgravity</b> with a load to inspect dynamic inertial forces!</p>
    </div>
  `;
  el.querySelectorAll("[data-lpre]").forEach(b => b.addEventListener("click", () => {
    state.loadPreset = b.dataset.lpre;
    state.lastOptSummary = "";
    if (state.loadPreset !== "none" && state.loadMassKg < 1) state.loadMassKg = 15;
    if (state.currentMeshKey !== "FullSkeleton206") selectMeshKey("FullSkeleton206", { name: "Complete 206-Bone Rigged CT Skeleton" });
    if (state.autoHoldPose) applyLoadHoldPose(state.loadPreset);
    renderLoadsTab();
  }));
  const onLd = (sel, ev, fn) => { const n = el.querySelector(sel); if (n) n.addEventListener(ev, fn); };
  onLd("#load-mass-sl", "input", e => {
    state.loadMassKg = parseFloat(e.target.value);
    const mv = el.querySelector("#load-mass-v"); if (mv) mv.textContent = `${state.loadMassKg} kg`;
    if (state.autoHoldPose && state.loadPreset !== "none") applyLoadHoldPose(state.loadPreset);
  });
  onLd("#chk-autohold", "change", e => {
    state.autoHoldPose = e.target.checked;
    if (state.autoHoldPose && state.loadPreset !== "none") applyLoadHoldPose(state.loadPreset);
  });
  onLd("#chk-heat", "change", e => { state.showHeatmap = e.target.checked; });
  onLd("#chk-fvec", "change", e => { state.showForceVectors = e.target.checked; });
  onLd("#btn-opt-pose", "click", runOptimizePosture);
  onLd("#btn-stoop-test", "click", () => {
    applyPosePreset("standing");
    state.loadPreset = "box2h"; state.loadMassKg = 20;
    state.jointEuler[1][0] = 38; state.jointEuler[2][0] = 22;
    state.jointEuler[8][0] = -42; state.jointEuler[9][0] = -42;
    state.lastOptSummary = "High-stress stooped 20 kg lift active - click <b>Optimize Posture</b>!";
    renderLoadsTab();
  });
}

