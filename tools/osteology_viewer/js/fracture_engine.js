// SPDX-License-Identifier: AGPL-3.0-only
// Real-Time 3D Watertight Fracture Cleavage, Voronoi Shatter & AO/OTA Fracture UI
"use strict";

// =========================================================================
// LIVE WATERTIGHT 3D BONE FRACTURE ENGINE (AO/OTA + Tile-C "Watermelon" Pelvis)
// =========================================================================
const FRACTURE_CATALOG = [
  { id: 0, name: "Intact Skeleton (No Fracture)", ao: "Healthy", region: "FullSkeleton206", ais: 0, loss: [0, 0], fix: "None", desc: "Intact adult skeleton baseline." },
  { id: 11, name: "Femoral Neck Fragility (Garden III-IV)", ao: "AO/OTA 31-B2 | Garden III-IV", region: "FemurRight", ais: 3, loss: [650, 380], fix: "Total Hip Arthroplasty (THA) or Cannulated Hip Screws", desc: "Subcapital/transcervical 45-deg femoral neck cleavage separating femoral head across osteoporotic Ward's triangle under lateral hip fall." },
  { id: 5, name: "Pelvis Closed Shatter (Tile C3 / 'Watermelon')", ao: "AO/OTA 61-C3 | Tile C / VS+LC3", region: "PelvisSacrum", ais: 5, loss: [1950, 1550], fix: "Anterior symphyseal & iliopectineal recon plates + bilateral percutaneous SI screws", desc: "High-energy fall from height: 15 interlocking shards across both pelvic rings, bilateral pubic rami, ruptured symphysis & Denis Zone II sacral shear inside closed soft-tissue envelope." },
  { id: 4, name: "Femur Comminuted 8-Shard Shatter", ao: "AO/OTA 32-C3", region: "FemurRight", ais: 4, loss: [1350, 700], fix: "Static Locked Antegrade Intramedullary (IM) Nail", desc: "High-energy 3D Voronoi diaphyseal shatter producing 8 interlocking jagged cortical-marrow fragments." },
  { id: 3, name: "Femur Butterfly Wedge Fracture", ao: "AO/OTA 32-B2", region: "FemurRight", ais: 3, loss: [1050, 550], fix: "Antegrade IM Nail or Broad 4.5 mm LCP Bridging Plate", desc: "3-point bending impact isolating a triangular medial compression butterfly wedge with exposed marrow." },
  { id: 2, name: "Femur Spiral Torsional Fracture", ao: "AO/OTA 32-A1", region: "FemurRight", ais: 3, loss: [900, 500], fix: "Closed reduction + Antegrade IM Nail (optional cerclage)", desc: "3D helicoidal torsional cleavage wrapping steeply around the femoral shaft with sharp spiral beaks." },
  { id: 1, name: "Femur Transverse Bending Fracture", ao: "AO/OTA 32-A3", region: "FemurRight", ais: 3, loss: [850, 450], fix: "Antegrade IM Nail + proximal/distal interlocking screws", desc: "Serrated transverse diaphyseal break with iliopsoas/gluteus flexion on proximal shaft & adductor shift distally." },
  { id: 6, name: "Tibia & Fibula Coupled Oblique", ao: "AO/OTA 42-A2", region: "LowerLegRight", ais: 3, loss: [420, 280], fix: "Suprapatellar Tibial IM Nail + distal locking bolts", desc: "Coupled 42-deg shear fractures of both right tibia and fibula shafts." },
  { id: 7, name: "Humerus Spiral (Holstein-Lewis)", ao: "AO/OTA 12-A1", region: "HumerusRight", ais: 2, loss: [320, 220], fix: "Posterior/Anterolateral 4.5 mm LCP Plate + radial nerve check", desc: "Distal-third spiral humeral fracture traversing the radial nerve spiral groove." },
  { id: 8, name: "Clavicle Midshaft Displaced", ao: "AO/OTA 15-2A", region: "ClavicleRight", ais: 2, loss: [140, 110], fix: "Pre-contoured Superior 3.5 mm Clavicle LCP Plate", desc: "Classic midshaft break: SCM tents medial fragment upward while arm weight droops lateral fragment." },
  { id: 9, name: "Lumbar Vertebral Burst (L1 / L4)", ao: "AO Spine A4", region: "LumbarVertebraL4", ais: 4, loss: [480, 340], fix: "Posterior Pedicle Screws + Dual Ti Rods + Anterior Cage", desc: "Axial compression burst shattering vertebral body into 5 fragments with posterior canal retropulsion." },
  { id: 10, name: "Parietal Skull Depressed Crater", ao: "ICD-11 NA02.0", region: "CraniumMandible", ais: 4, loss: [260, 240], fix: "Craniotomy Elevation + Titanium Mesh Cranioplasty", desc: "Localized parietal impact crater with exposed 6 mm diploe rim and 4 depressed inward pie-wedge fragments." },
];

// Age-coupled cortical & trabecular BMD fracture threshold model (SI kN & MPa).
// Grounded in Courtney et al. 1995 (femoral neck), Burstein 1976 & Currey 2002 (cortical yield/toughness),
// and Kopperdahl-Keaveny / Crawford 2003 (lumbar vertebral body axial compression failure).
const FRACTURE_BIOMECH_SITES = {
  0:  { label: "Femoral Neck (Ref)",   baseKnF: 7.6, baseKnM: 9.2, baseMpaF: 142.0, baseMpaM: 152.0, bmdExp: 1.85, areaMm2F: 0,    areaMm2M: 0,    strKey: "femStr", fallRefKn: 3.1 },
  1:  { label: "Femoral Diaphysis",    baseKnF: 7.1, baseKnM: 8.6, baseMpaF: 144.0, baseMpaM: 154.0, bmdExp: 1.38, areaMm2F: 0,    areaMm2M: 0,    strKey: "femStr", fallRefKn: 3.1 },
  2:  { label: "Femoral Shaft Torsion",baseKnF: 6.4, baseKnM: 7.8, baseMpaF: 132.0, baseMpaM: 142.0, bmdExp: 1.35, areaMm2F: 0,    areaMm2M: 0,    strKey: "femStr", fallRefKn: 3.1 },
  3:  { label: "Femoral 3-Pt Bending", baseKnF: 6.9, baseKnM: 8.4, baseMpaF: 140.0, baseMpaM: 150.0, bmdExp: 1.40, areaMm2F: 0,    areaMm2M: 0,    strKey: "femStr", fallRefKn: 3.1 },
  4:  { label: "Femoral High-Energy",  baseKnF: 8.4, baseKnM: 10.1,baseMpaF: 152.0, baseMpaM: 162.0, bmdExp: 1.42, areaMm2F: 0,    areaMm2M: 0,    strKey: "femStr", fallRefKn: 3.1 },
  5:  { label: "Pelvic Ring Lateral",  baseKnF: 8.8, baseKnM: 10.8,baseMpaF: 134.0, baseMpaM: 146.0, bmdExp: 1.72, areaMm2F: 0,    areaMm2M: 0,    strKey: "femStr", fallRefKn: 3.4 },
  6:  { label: "Tibia/Fibula Shaft",   baseKnF: 6.2, baseKnM: 7.6, baseMpaF: 140.0, baseMpaM: 150.0, bmdExp: 1.36, areaMm2F: 0,    areaMm2M: 0,    strKey: "tibStr", fallRefKn: 2.8 },
  7:  { label: "Humeral Distal Shaft", baseKnF: 4.5, baseKnM: 5.7, baseMpaF: 130.0, baseMpaM: 142.0, bmdExp: 1.45, areaMm2F: 0,    areaMm2M: 0,    strKey: "femStr", fallRefKn: 2.2 },
  8:  { label: "Clavicle Midshaft",    baseKnF: 2.2, baseKnM: 2.9, baseMpaF: 124.0, baseMpaM: 136.0, bmdExp: 1.48, areaMm2F: 0,    areaMm2M: 0,    strKey: "femStr", fallRefKn: 1.6 },
  9:  { label: "Lumbar Vertebra L1/L4",baseKnF: 6.4, baseKnM: 7.9, baseMpaF: 6.5,   baseMpaM: 7.1,   bmdExp: 2.05, areaMm2F: 980,  areaMm2M: 1120, strKey: "l5Str",  fallRefKn: 2.6 },
  10: { label: "Parietal Cranium",     baseKnF: 5.5, baseKnM: 6.6, baseMpaF: 88.0,  baseMpaM: 98.0,  bmdExp: 1.12, areaMm2F: 0,    areaMm2M: 0,    strKey: "femStr", fallRefKn: 3.0 },
  11: { label: "Femoral Neck (Garden)",baseKnF: 7.6, baseKnM: 9.2, baseMpaF: 142.0, baseMpaM: 152.0, bmdExp: 1.85, areaMm2F: 0,    areaMm2M: 0,    strKey: "femStr", fallRefKn: 3.1 },
};

function getValidFractureGl() {
  if (typeof gl === "undefined" || !gl) return null;
  if (typeof gl.isContextLost === "function" && gl.isContextLost()) return null;
  return gl;
}

function evalCorticalBmdProfile(ageYears, isFemale, useLivePathology) {
  const age = Math.max(18.0, Math.min(95.0, Number.isFinite(ageYears) ? ageYears : 23.0));
  if (useLivePathology && typeof getPathologyImpact === "function" && typeof state !== "undefined" && state) {
    const liveImp = getPathologyImpact();
    if (liveImp && Number.isFinite(liveImp.bmdT) && Number.isFinite(liveImp.bmdGcm2)) {
      return {
        age,
        isFemale,
        bmdT: liveImp.bmdT,
        bmdGcm2: liveImp.bmdGcm2,
        bmdClass: liveImp.bmdClass || (liveImp.bmdT <= -2.5 ? "Osteoporosis" : (liveImp.bmdT <= -1.0 ? "Osteopenia" : "Normal")),
        corticalThicknessMm: Number.isFinite(liveImp.corticalThicknessMm) ? liveImp.corticalThicknessMm : 4.8,
        femStr: Number.isFinite(liveImp.femStr) ? liveImp.femStr : 1.0,
        tibStr: Number.isFinite(liveImp.tibStr) ? liveImp.tibStr : 1.0,
        l5Str: Number.isFinite(liveImp.l5Str) ? liveImp.l5Str : 1.0,
        fractureRisk10yPct: Number.isFinite(liveImp.fractureRisk10yPct) ? liveImp.fractureRisk10yPct : 1.5,
      };
    }
  }
  const preMenoDrop = Math.max(0.0, Math.min(1.0, (age - 30.0) / 60.0)) * (isFemale ? 1.55 : 1.75);
  const postMenoDrop = isFemale ? Math.max(0.0, Math.min(1.0, (age - 48.0) / 42.0)) * 1.55 : 0.0;
  const bmdT = Math.max(-5.2, Math.min(2.0, (isFemale ? 0.35 : 0.45) - preMenoDrop - postMenoDrop));
  const bmdGcm2 = Math.max(0.38, Math.min(1.35, (isFemale ? 0.99 : 1.05) + bmdT * 0.12));
  const bmdClass = bmdT <= -2.5 ? "Osteoporosis" : (bmdT <= -1.0 ? "Osteopenia" : "Normal");
  const corticalThicknessMm = Math.max(1.35, (isFemale ? 5.0 : 5.6) + bmdT * 0.72);
  const ageRiskExp = Math.exp(0.042 * Math.max(0.0, age - 38.0));
  const bmdRiskMult = Math.exp(Math.max(0.0, -bmdT) * 0.42);
  const fractureRisk10yPct = Math.max(0.8, Math.min(88.0, (isFemale ? 1.25 : 0.88) * ageRiskExp * bmdRiskMult));
  return {
    age, isFemale, bmdT, bmdGcm2, bmdClass, corticalThicknessMm,
    femStr: 1.0, tibStr: 1.0, l5Str: 1.0, fractureRisk10yPct,
  };
}

function computeAgeCoupledFractureThresholds(patternId, overrideAgeYears) {
  const hasState = (typeof state !== "undefined" && state);
  const isFemale = hasState ? (state.sexMorph < 0.5) : true;
  const useLive = (overrideAgeYears === undefined || overrideAgeYears === null);
  const ageYears = useLive ? (hasState && Number.isFinite(state.ageYears) ? state.ageYears : 23.0) : overrideAgeYears;
  const prof = evalCorticalBmdProfile(ageYears, isFemale, useLive);
  const refPeakBmd = isFemale ? 1.032 : 1.104;
  const bmdRatio = Math.max(0.32, Math.min(1.25, prof.bmdGcm2 / refPeakBmd));
  // Cortical microcrack / AGE-crosslink toughness decline with age (Zioupos & Currey 1998)
  const ageNorm = Math.max(0.0, Math.min(1.0, (prof.age - 28.0) / 62.0));
  const toughnessAge = Math.max(0.62, Math.min(1.04, 1.02 - 0.34 * ageNorm));
  const evalSite = (spec) => {
    const baseKn = isFemale ? spec.baseKnF : spec.baseKnM;
    const baseMpa = isFemale ? spec.baseMpaF : spec.baseMpaM;
    const strFac = prof[spec.strKey] || 1.0;
    const failKn = Math.max(0.45, baseKn * Math.pow(bmdRatio, spec.bmdExp) * toughnessAge * strFac);
    const failMpa = (spec.areaMm2F > 0)
      ? Math.max(0.8, (failKn * 1000.0) / (isFemale ? spec.areaMm2F : spec.areaMm2M))
      : Math.max(24.0, baseMpa * Math.pow(bmdRatio, 1.12) * toughnessAge * Math.sqrt(Math.max(0.25, strFac)));
    return { failKn, failMpa };
  };
  const patKey = (patternId in FRACTURE_BIOMECH_SITES) ? patternId : 0;
  const spec = FRACTURE_BIOMECH_SITES[patKey];
  const active = evalSite(spec);
  const femNeck = evalSite(FRACTURE_BIOMECH_SITES[11]);
  const vertL1 = evalSite(FRACTURE_BIOMECH_SITES[9]);
  const safetyFactor = active.failKn / Math.max(0.5, spec.fallRefKn);
  let regime = "High-Energy Trauma";
  let regimeCol = "#45d483";
  let lineCol = "#38e8ff";
  if (prof.bmdT <= -2.5 || safetyFactor < 1.15) {
    regime = "Osteoporotic Fragility";
    regimeCol = "#ff5c77";
    lineCol = "#ff5c77";
  } else if (prof.bmdT <= -1.0 || safetyFactor < 1.75) {
    regime = "Osteopenic Moderate-Impact";
    regimeCol = "#f5b942";
    lineCol = "#ffb84d";
  }
  return {
    ageYears: prof.age,
    isFemale,
    bmdT: prof.bmdT,
    bmdGcm2: prof.bmdGcm2,
    bmdClass: prof.bmdClass,
    corticalThicknessMm: prof.corticalThicknessMm,
    fractureRisk10yPct: prof.fractureRisk10yPct,
    toughnessPct: Math.round(toughnessAge * 100),
    siteLabel: spec.label,
    siteFailKn: active.failKn,
    siteFailMpa: active.failMpa,
    femoralNeckKn: femNeck.failKn,
    femoralNeckMpa: femNeck.failMpa,
    vertebralKn: vertL1.failKn,
    vertebralMpa: vertL1.failMpa,
    fallRefKn: spec.fallRefKn,
    safetyFactor,
    regime,
    regimeCol,
    lineCol,
  };
}

function fracHashU32(x) {
  x = (x ^ (x >>> 16)) >>> 0;
  x = Math.imul(x, 0x7feb352d) >>> 0;
  x = (x ^ (x >>> 15)) >>> 0;
  x = Math.imul(x, 0x846ca68b) >>> 0;
  return (x ^ (x >>> 16)) >>> 0;
}
function fracCleavage(x, y, z, ph, amp) {
  if (amp <= 1e-6) return 0;
  const p1 = (fracHashU32(ph ^ 0x13579bdf) & 0xffff) * (6.283185 / 65536.0);
  const p2 = (fracHashU32(ph ^ 0x2468ace1) & 0xffff) * (6.283185 / 65536.0);
  const p3 = (fracHashU32(ph ^ 0x9e3779b9) & 0xffff) * (6.283185 / 65536.0);
  const w1 = Math.sin(x*165 + y*130 - z*145 + p1) * Math.cos(z*155 - x*115 + y*95 + p2);
  const w2 = Math.sin(x*380 - y*340 + z*310 + p2);
  const w3 = Math.cos(x*740 + y*680 - z*620 + p3);
  return amp * (0.58*w1 + 0.28*w2 + 0.14*w3);
}
function earClip2DJs(poly) {
  const n = poly.length;
  if (n < 3) return [];
  const rem = [];
  for (let i = 0; i < n; ++i) rem.push(i);
  let a2 = 0;
  for (let i = 0; i < n; ++i) {
    const p = poly[i], q = poly[(i+1)%n];
    a2 += p[0]*q[1] - q[0]*p[1];
  }
  const flipped = a2 < 0;
  if (flipped) rem.reverse();
  const tris = [];
  const cr2 = (a, b, c) => (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0]);
  let guard = 0, maxG = n*n + 16;
  while (rem.length > 3 && guard++ < maxG) {
    const m = rem.length;
    let cut = false;
    for (let i = 0; i < m; ++i) {
      const ia = rem[(i+m-1)%m], ib = rem[i], ic = rem[(i+1)%m];
      const a = poly[ia], b = poly[ib], c = poly[ic];
      if (cr2(a, b, c) <= 1e-11) continue;
      let inside = false;
      for (let j = 0; j < m; ++j) {
        const ip = rem[j];
        if (ip === ia || ip === ib || ip === ic) continue;
        const p = poly[ip];
        if (cr2(a,b,p) >= -1e-9 && cr2(b,c,p) >= -1e-9 && cr2(c,a,p) >= -1e-9) { inside = true; break; }
      }
      if (!inside) {
        tris.push(flipped ? [ic, ib, ia] : [ia, ib, ic]);
        rem.splice(i, 1); cut = true; break;
      }
    }
    if (!cut) {
      let bi = 0, bc = -1e30;
      for (let i = 0; i < m; ++i) {
        const c = cr2(poly[rem[(i+m-1)%m]], poly[rem[i]], poly[rem[(i+1)%m]]);
        if (c > bc) { bc = c; bi = i; }
      }
      const ia = rem[(bi+m-1)%m], ib = rem[bi], ic = rem[(bi+1)%m];
      tris.push(flipped ? [ic, ib, ia] : [ia, ib, ic]);
      rem.splice(bi, 1);
    }
  }
  if (rem.length === 3) tris.push(flipped ? [rem[2], rem[1], rem[0]] : [rem[0], rem[1], rem[2]]);
  return tris;
}

function extractPartSolid(m, pt) {
  const posF = [], posM = [], posA = [], ao = [], jid = [], idx = [], tag = [];
  const map = new Map();
  const getV = (vi) => {
    let id = map.get(vi);
    if (id !== undefined) return id;
    id = posF.length / 3;
    map.set(vi, id);
    posF.push(m.posF[vi*3], m.posF[vi*3+1], m.posF[vi*3+2]);
    posM.push(m.posM[vi*3], m.posM[vi*3+1], m.posM[vi*3+2]);
    posA.push(m.posAge[vi*3], m.posAge[vi*3+1], m.posAge[vi*3+2]);
    ao.push(0.88);
    jid.push(m.jid ? m.jid[vi] : 0);
    return id;
  };
  const iEnd = pt.iStart + pt.iCount;
  for (let t = pt.iStart; t + 2 < iEnd; t += 3) {
    idx.push(getV(m.idxs[t]), getV(m.idxs[t+1]), getV(m.idxs[t+2]));
    tag.push(0);
  }
  return { posF, posM, posA, ao, jid, idx, tag, cutLoops: [] };
}

function clipSolidJs(inp, field, approxN, keepNeg, coreMat, bridgeThinShell = false) {
  const nv = inp.posF.length / 3;
  if (nv === 0 || inp.idx.length === 0) return { posF:[], posM:[], posA:[], ao:[], jid:[], idx:[], tag:[], cutLoops:[] };
  const sgn = keepNeg ? 1.0 : -1.0;
  const fv = new Float32Array(nv);
  let anyIn = false, anyOut = false;
  for (let i = 0; i < nv; ++i) {
    let v = sgn * field(inp.posF[i*3], inp.posF[i*3+1], inp.posF[i*3+2]);
    if (Math.abs(v) < 1e-6) v = -1e-6;
    fv[i] = v;
    if (v < 0) anyIn = true; else anyOut = true;
  }
  if (!anyIn) return { posF:[], posM:[], posA:[], ao:[], jid:[], idx:[], tag:[], cutLoops:[] };
  if (!anyOut) return inp;

  const out = { posF:[], posM:[], posA:[], ao:[], jid:[], idx:[], tag:[], cutLoops:[] };
  const vmap = new Int32Array(nv).fill(-1);
  const copyV = (vi) => {
    if (vmap[vi] >= 0) return vmap[vi];
    const nid = out.posF.length / 3;
    vmap[vi] = nid;
    out.posF.push(inp.posF[vi*3], inp.posF[vi*3+1], inp.posF[vi*3+2]);
    out.posM.push(inp.posM[vi*3], inp.posM[vi*3+1], inp.posM[vi*3+2]);
    out.posA.push(inp.posA[vi*3], inp.posA[vi*3+1], inp.posA[vi*3+2]);
    out.ao.push(inp.ao[vi]);
    out.jid.push(inp.jid[vi]);
    return nid;
  };
  const eMap = new Map();
  const getCross = (a, b) => {
    const lo = a < b ? a : b, hi = a < b ? b : a;
    const key = lo * 1048576 + hi;
    let id = eMap.get(key);
    if (id !== undefined) return id;
    const denom = fv[a] - fv[b];
    const rawT = Math.abs(denom) > 1e-12 ? (fv[a] / denom) : 0.5;
    const t = Math.max(0.001, Math.min(0.999, rawT));
    id = out.posF.length / 3;
    const lerp3 = (arr) => [
      arr[a*3] + t*(arr[b*3]-arr[a*3]),
      arr[a*3+1] + t*(arr[b*3+1]-arr[a*3+1]),
      arr[a*3+2] + t*(arr[b*3+2]-arr[a*3+2]),
    ];
    const pf = lerp3(inp.posF), pm = lerp3(inp.posM), pa = lerp3(inp.posA);
    out.posF.push(pf[0], pf[1], pf[2]);
    out.posM.push(pm[0], pm[1], pm[2]);
    out.posA.push(pa[0], pa[1], pa[2]);
    // Crisp cortical cleavage-rim AO shadow so hairline fracture lines read sharply at 0% displacement
    out.ao.push(Math.max(0.26, inp.ao[a] - 0.54));
    out.jid.push(inp.jid[a]);
    eMap.set(key, id);
    return id;
  };

  const cutEdges = [];
  const nt = inp.idx.length / 3;
  for (let t = 0; t < nt; ++t) {
    const i0 = inp.idx[t*3], i1 = inp.idx[t*3+1], i2 = inp.idx[t*3+2];
    const tg = inp.tag[t];
    const in0 = fv[i0] < 0, in1 = fv[i1] < 0, in2 = fv[i2] < 0;
    const cnt = (in0?1:0) + (in1?1:0) + (in2?1:0);
    if (cnt === 0) continue;
    if (cnt === 3) {
      out.idx.push(copyV(i0), copyV(i1), copyV(i2)); out.tag.push(tg); continue;
    }
    let a = i0, b = i1, c = i2;
    if (cnt === 1) {
      if (in1) { a = i1; b = i2; c = i0; } else if (in2) { a = i2; b = i0; c = i1; }
      const na = copyV(a), pab = getCross(a, b), pac = getCross(a, c);
      out.idx.push(na, pab, pac); out.tag.push(tg);
      if (pac !== pab) cutEdges.push([pac, pab]);
    } else {
      if (!in1) { a = i1; b = i2; c = i0; } else if (!in2) { a = i2; b = i0; c = i1; }
      const nb = copyV(b), nc = copyV(c), pab = getCross(a, b), pac = getCross(a, c);
      out.idx.push(nb, nc, pac); out.tag.push(tg);
      out.idx.push(nb, pac, pab); out.tag.push(tg);
      if (pab !== pac) cutEdges.push([pab, pac]);
    }
  }

  if (cutEdges.length >= 3) {
    const adj = new Map();
    for (let i = 0; i < cutEdges.length; ++i) {
      const u = cutEdges[i][0];
      if (!adj.has(u)) adj.set(u, []);
      adj.get(u).push(i);
    }
    const used = new Uint8Array(cutEdges.length);
    const cn = v3Norm([approxN[0]*sgn, approxN[1]*sgn, approxN[2]*sgn]);
    const ref = Math.abs(cn[1]) < 0.90 ? [0,1,0] : [1,0,0];
    const uAx = v3Norm(v3Cross(ref, cn));
    const vAx = v3Norm(v3Cross(cn, uAx));
    const loops = [];
    for (let se = 0; se < cutEdges.length; ++se) {
      if (used[se]) continue;
      const lp = [];
      let ce = se; const sv = cutEdges[se][0];
      while (!used[ce]) {
        used[ce] = 1; lp.push(cutEdges[ce][0]);
        const nv2 = cutEdges[ce][1];
        if (nv2 === sv) break;
        const list = adj.get(nv2);
        if (!list) break;
        let pick = -1;
        for (const cand of list) if (!used[cand]) { pick = cand; break; }
        if (pick < 0) break;
        ce = pick;
      }
      if (lp.length < 3) continue;
      const cl = [];
      for (const vi of lp) {
        if (cl.length > 0) {
          const pv = cl[cl.length-1];
          const dx = out.posF[vi*3]-out.posF[pv*3], dy = out.posF[vi*3+1]-out.posF[pv*3+1], dz = out.posF[vi*3+2]-out.posF[pv*3+2];
          if (dx*dx+dy*dy+dz*dz < 2.5e-9) continue;
        }
        cl.push(vi);
      }
      if (cl.length < 3) continue;
      let cx=0, cy=0, cz=0;
      for (const vi of cl) { cx += out.posF[vi*3]; cy += out.posF[vi*3+1]; cz += out.posF[vi*3+2]; }
      cx /= cl.length; cy /= cl.length; cz /= cl.length;
      const p2 = cl.map(vi => {
        const rx = out.posF[vi*3]-cx, ry = out.posF[vi*3+1]-cy, rz = out.posF[vi*3+2]-cz;
        return [rx*uAx[0]+ry*uAx[1]+rz*uAx[2], rx*vAx[0]+ry*vAx[1]+rz*vAx[2]];
      });
      let a2 = 0;
      for (let i = 0; i < p2.length; ++i) {
        const p = p2[i], q = p2[(i+1)%p2.length];
        a2 += p[0]*q[1] - q[0]*p[1];
      }
      if (Math.abs(a2) < 1e-9) continue;
      loops.push({ cl, p2, ctr: [cx, cy, cz], a2 });
      out.cutLoops.push(cl.slice());
    }
    // Preserve surviving prior cleavage-rim loops across multi-plane / Voronoi clips
    if (inp.cutLoops && inp.cutLoops.length > 0) {
      for (const prevLp of inp.cutLoops) {
        const mapped = [];
        for (const oldVi of prevLp) {
          if (oldVi >= 0 && oldVi < nv && vmap[oldVi] >= 0) mapped.push(vmap[oldVi]);
        }
        if (mapped.length >= 3) out.cutLoops.push(mapped);
      }
    }
    const dupV = (src) => {
      const nid = out.posF.length / 3;
      out.posF.push(out.posF[src*3], out.posF[src*3+1], out.posF[src*3+2]);
      out.posM.push(out.posM[src*3], out.posM[src*3+1], out.posM[src*3+2]);
      out.posA.push(out.posA[src*3], out.posA[src*3+1], out.posA[src*3+2]);
      out.ao.push(0.64);
      out.jid.push(out.jid[src]);
      return nid;
    };
    if (bridgeThinShell && loops.length >= 2) {
      loops.sort((a, b) => Math.abs(b.a2) - Math.abs(a.a2));
      const lA = loops[0], lB = loops[1];
      const sc = [(lA.ctr[0]+lB.ctr[0])*0.5, (lA.ctr[1]+lB.ctr[1])*0.5, (lA.ctr[2]+lB.ctr[2])*0.5];
      const angOf = (vi) => {
        const rx = out.posF[vi*3]-sc[0], ry = out.posF[vi*3+1]-sc[1], rz = out.posF[vi*3+2]-sc[2];
        return Math.atan2(rx*vAx[0]+ry*vAx[1]+rz*vAx[2], rx*uAx[0]+ry*uAx[1]+rz*uAx[2]);
      };
      const cA = lA.cl.map(dupV), cB = lB.cl.map(dupV), angB = lB.cl.map(angOf);
      const nearB = (a) => {
        let bi = 0, bd = 1e9;
        for (let j = 0; j < angB.length; ++j) {
          let da = Math.abs(angB[j] - a); if (da > Math.PI) da = 2*Math.PI - da;
          if (da < bd) { bd = da; bi = j; }
        }
        return bi;
      };
      for (let i = 0; i < cA.length; ++i) {
        const a0 = cA[i], a1 = cA[(i+1)%cA.length];
        const b0 = cB[nearB(angOf(lA.cl[i]))], b1 = cB[nearB(angOf(lA.cl[(i+1)%cA.length]))];
        if (b0 === b1) { out.idx.push(a0, a1, b0); out.tag.push(coreMat); }
        else { out.idx.push(a0, a1, b1); out.tag.push(coreMat); out.idx.push(a0, b1, b0); out.tag.push(coreMat); }
      }
      return out;
    }
    for (const lp of loops) {
      if (lp.a2 < 0) { lp.cl.reverse(); lp.p2.reverse(); }
      const capV = lp.cl.map(dupV);
      const tris = earClip2DJs(lp.p2);
      for (const tr of tris) {
        out.idx.push(capV[tr[0]], capV[tr[1]], capV[tr[2]]);
        out.tag.push(coreMat);
      }
    }
  }
  return out;
}

function voronoiShatterJs(base, seeds, salt, amp, coreMat) {
  const k = seeds.length, cells = [];
  for (let i = 0; i < k; ++i) {
    let cur = base;
    for (let j = 0; j < k; ++j) {
      if (i === j || cur.idx.length === 0) continue;
      const mid = [(seeds[i][0]+seeds[j][0])*0.5, (seeds[i][1]+seeds[j][1])*0.5, (seeds[i][2]+seeds[j][2])*0.5];
      const sep = v3Norm([seeds[j][0]-seeds[i][0], seeds[j][1]-seeds[i][1], seeds[j][2]-seeds[i][2]]);
      const lo = i < j ? i : j, hi = i < j ? j : i;
      const ph = fracHashU32(((lo * 73856093) ^ (hi * 19349663) ^ salt) >>> 0);
      const asy = i < j ? 1.0 : -1.0;
      const field = (x, y, z) => ((x-mid[0])*sep[0] + (y-mid[1])*sep[1] + (z-mid[2])*sep[2]) + asy * fracCleavage(x, y, z, ph, amp);
      cur = clipSolidJs(cur, field, sep, true, coreMat, false);
    }
    cells.push(cur);
  }
  return cells;
}

function computeSolidCentroidJs(s, arr) {
  const nv = arr.length / 3;
  if (nv === 0) return [0, 0, 0];
  let sx = 0, sy = 0, sz = 0;
  for (let i = 0; i < nv; ++i) { sx += arr[i*3]; sy += arr[i*3+1]; sz += arr[i*3+2]; }
  return [sx / nv, sy / nv, sz / nv];
}

function disposeFractureCache() {
  if (typeof state === "undefined" || !state) return;
  const fc = state.fractureCache;
  if (!fc) return;
  const glCtx = getValidFractureGl();
  if (glCtx) {
    try {
      if (fc.vao) glCtx.deleteVertexArray(fc.vao);
      for (const b of (fc.vbos || [])) {
        if (b) glCtx.deleteBuffer(b);
      }
      if (fc.ibo) glCtx.deleteBuffer(fc.ibo);
    } catch (_) {}
  }
  state.fractureCache = null;
}

function resetFractureEngine() {
  if (typeof state === "undefined" || !state) return;
  state.fracPattern = 0;
  state.fracDisp = 0.72;
  state.fracComm = 0.70;
  state.fracLevel = 0.50;
  state.fracSeed = 42;
  state.fracClosed = true;
  state.fracShowOverlay = true;
  disposeFractureCache();
  if (typeof document !== "undefined" && document.getElementById("tab-fracture")) {
    renderFractureTab();
  }
}

function updateFractureDisplacement(fc, disp, closed) {
  if (!fc || !fc.frags || fc.frags.length === 0) return;
  const env = closed ? 1.0 : 1.55;
  const applyBuf = (rest, live, pivKey) => {
    for (const fr of fc.frags) {
      const pv = fr[pivKey];
      const tx = fr.trans[0]*disp*env, ty = fr.trans[1]*disp*env, tz = fr.trans[2]*disp*env;
      const rx = fr.rot[0]*disp, ry = fr.rot[1]*disp, rz = fr.rot[2]*disp;
      const cx = Math.cos(rx), sx = Math.sin(rx), cy = Math.cos(ry), sy = Math.sin(ry), cz = Math.cos(rz), sz = Math.sin(rz);
      for (let i = fr.vStart; i < fr.vStart + fr.vCount; ++i) {
        const x = rest[i*3]-pv[0], y = rest[i*3+1]-pv[1], z = rest[i*3+2]-pv[2];
        const y1 = y*cx - z*sx, z1 = y*sx + z*cx;
        const x2 = x*cy + z1*sy, z2 = -x*sy + z1*cy;
        live[i*3]   = x2*cz - y1*sz + pv[0] + tx;
        live[i*3+1] = x2*sz + y1*cz + pv[1] + ty;
        live[i*3+2] = z2 + pv[2] + tz;
      }
    }
  };
  const applyNorm = (rest, live) => {
    for (const fr of fc.frags) {
      const rx = fr.rot[0]*disp, ry = fr.rot[1]*disp, rz = fr.rot[2]*disp;
      const cx = Math.cos(rx), sx = Math.sin(rx), cy = Math.cos(ry), sy = Math.sin(ry), cz = Math.cos(rz), sz = Math.sin(rz);
      for (let i = fr.vStart; i < fr.vStart + fr.vCount; ++i) {
        const x = rest[i*3], y = rest[i*3+1], z = rest[i*3+2];
        const y1 = y*cx - z*sx, z1 = y*sx + z*cx;
        const x2 = x*cy + z1*sy, z2 = -x*sy + z1*cy;
        live[i*3] = x2*cz - y1*sz; live[i*3+1] = x2*sz + y1*cz; live[i*3+2] = z2;
      }
    }
  };
  applyBuf(fc.restPosF, fc.livePosF, "pivF");
  applyBuf(fc.restPosM, fc.livePosM, "pivM");
  applyBuf(fc.restPosA, fc.livePosA, "pivA");
  applyNorm(fc.restNormF, fc.liveNormF);
  applyNorm(fc.restNormM, fc.liveNormM);
  const glCtx = getValidFractureGl();
  if (glCtx && fc.vbos && fc.vbos.length >= 5) {
    glCtx.bindBuffer(glCtx.ARRAY_BUFFER, fc.vbos[0]); glCtx.bufferSubData(glCtx.ARRAY_BUFFER, 0, fc.livePosF);
    glCtx.bindBuffer(glCtx.ARRAY_BUFFER, fc.vbos[1]); glCtx.bufferSubData(glCtx.ARRAY_BUFFER, 0, fc.liveNormF);
    glCtx.bindBuffer(glCtx.ARRAY_BUFFER, fc.vbos[2]); glCtx.bufferSubData(glCtx.ARRAY_BUFFER, 0, fc.livePosM);
    glCtx.bindBuffer(glCtx.ARRAY_BUFFER, fc.vbos[3]); glCtx.bufferSubData(glCtx.ARRAY_BUFFER, 0, fc.liveNormM);
    glCtx.bindBuffer(glCtx.ARRAY_BUFFER, fc.vbos[4]); glCtx.bufferSubData(glCtx.ARRAY_BUFFER, 0, fc.livePosA);
    glCtx.bindBuffer(glCtx.ARRAY_BUFFER, null);
  }
  fc.lastDisp = disp; fc.lastClosed = closed;
}

function getActiveFractureCache(m) {
  ensureFractureViewerHooks();
  const pat = state.fracPattern;
  if (!m || pat === 0) {
    if (state.fractureCache) disposeFractureCache();
    return null;
  }
  const cacheKey = `${m.key}|${pat}|${state.fracComm.toFixed(2)}|${state.fracLevel.toFixed(2)}|${state.fracSeed}`;
  if (state.fractureCache && state.fractureCache.key === cacheKey) {
    if (Math.abs(state.fractureCache.lastDisp - state.fracDisp) > 1e-4 || state.fractureCache.lastClosed !== state.fracClosed) {
      updateFractureDisplacement(state.fractureCache, state.fracDisp, state.fracClosed);
    }
    return state.fractureCache;
  }
  disposeFractureCache();
  const parts = m.parts || [];
  const replacedParts = new Set();
  const allFrags = [];
  const comm = state.fracComm, lvl = state.fracLevel, seed = state.fracSeed;

  const partBBox = (s) => {
    let mnx=1e9,mny=1e9,mnz=1e9, mxx=-1e9,mxy=-1e9,mxz=-1e9;
    for (let i = 0; i < s.posF.length; i += 3) {
      if (s.posF[i]<mnx) mnx=s.posF[i]; if (s.posF[i]>mxx) mxx=s.posF[i];
      if (s.posF[i+1]<mny) mny=s.posF[i+1]; if (s.posF[i+1]>mxy) mxy=s.posF[i+1];
      if (s.posF[i+2]<mnz) mnz=s.posF[i+2]; if (s.posF[i+2]>mxz) mxz=s.posF[i+2];
    }
    return { mn:[mnx,mny,mnz], mx:[mxx,mxy,mxz], ctr:[0.5*(mnx+mxx),0.5*(mny+mxy),0.5*(mnz+mxz)], sp:[Math.max(1e-4,mxx-mnx),Math.max(1e-4,mxy-mny),Math.max(1e-4,mxz-mnz)] };
  };

  const sgn = -1.0; // Right side (-X lateral)
  for (const pt of parts) {
    if (((pat >= 1 && pat <= 4) && pt.name.includes("Medullary") && pt.name.includes("Femur")) ||
        (pat === 7 && pt.name.includes("Medullary") && pt.name.includes("Humerus"))) { replacedParts.add(pt.name); continue; }
    const pushFrag = (solid, bone, role, trans, rot, baseMat = 0) => {
      if (!solid || solid.idx.length < 9) return;
      allFrags.push({ solid, bone, role, trans, rot, baseMat });
    };
    if (pat === 1 && pt.name === "Femur_R") {
      replacedParts.add(pt.name);
      const base = extractPartSolid(m, pt), bb = partBBox(base);
      const y0 = bb.mn[1] + lvl * bb.sp[1], ph = fracHashU32(seed ^ 0x32A3), amp = 0.0014 + 0.0018*comm;
      const fld = (x,y,z) => (y - y0) + fracCleavage(x,y,z,ph,amp);
      pushFrag(clipSolidJs(base, fld, [0,1,0], false, 5), pt.name, "Proximal Femoral Shaft", [sgn*0.0035, 0.002, 0.0055], [0.11, 0, -sgn*0.08]);
      pushFrag(clipSolidJs(base, fld, [0,1,0], true,  5), pt.name, "Distal Femoral Shaft", [-sgn*0.0085, 0.0085, -0.004], [-0.07, 0, sgn*0.06]);
    } else if (pat === 2 && pt.name === "Femur_R") {
      replacedParts.add(pt.name);
      const base = extractPartSolid(m, pt), bb = partBBox(base);
      const y0 = bb.mn[1] + lvl * bb.sp[1], ph = fracHashU32(seed ^ 0x32A1), amp = 0.0012 + 0.0014*comm;
      const fld = (x,y,z) => {
        const ang = Math.atan2(z - bb.ctr[2], sgn*(x - bb.ctr[0]));
        return (y - (y0 + 0.044*Math.sin(ang) + 0.014*Math.sin(2*ang + 0.7))) + fracCleavage(x,y,z,ph,amp);
      };
      const an = v3Norm([sgn*0.65, 0.58, 0.48]);
      pushFrag(clipSolidJs(base, fld, an, false, 5), pt.name, "Proximal Spiral Beak", [sgn*0.0052, 0.0045, 0.0042], [0.06, sgn*0.14, -sgn*0.06]);
      pushFrag(clipSolidJs(base, fld, an, true,  5), pt.name, "Distal Spiral Fragment", [-sgn*0.0065, -0.0038, -0.0035], [-0.05, -sgn*0.12, sgn*0.05]);
    } else if (pat === 3 && pt.name === "Femur_R") {
      replacedParts.add(pt.name);
      const base = extractPartSolid(m, pt), bb = partBBox(base);
      const y0 = bb.mn[1] + lvl * bb.sp[1], amp = 0.0012 + 0.0015*comm;
      const apex = [bb.ctr[0] + sgn*0.013, y0, bb.ctr[2]];
      const nUp = v3Norm([sgn*0.56, 0.82, 0.08]), nDn = v3Norm([sgn*0.56, -0.82, -0.08]);
      const ph1 = fracHashU32(seed ^ 0x32B21), ph2 = fracHashU32(seed ^ 0x32B22);
      const fUp = (x,y,z) => ((x-apex[0])*nUp[0]+(y-apex[1])*nUp[1]+(z-apex[2])*nUp[2]) + fracCleavage(x,y,z,ph1,amp);
      const fDn = (x,y,z) => ((x-apex[0])*nDn[0]+(y-apex[1])*nDn[1]+(z-apex[2])*nDn[2]) + fracCleavage(x,y,z,ph2,amp);
      const prox = clipSolidJs(base, fUp, nUp, false, 5);
      const bel = clipSolidJs(base, fUp, nUp, true, 5);
      const wedge = clipSolidJs(bel, fDn, nDn, true, 5);
      const dist = clipSolidJs(bel, fDn, nDn, false, 5);
      pushFrag(prox, pt.name, "Proximal Femoral Shaft", [sgn*0.0042, 0.0042, 0.0035], [0.07, 0, -sgn*0.06]);
      pushFrag(dist, pt.name, "Distal Femoral Shaft", [sgn*0.0020, -0.0038, -0.0028], [-0.05, 0, sgn*0.05]);
      pushFrag(wedge, pt.name, "Medial Butterfly Wedge", [-sgn*0.0125, -0.001, 0.0055], [0.10, sgn*0.14, -sgn*0.18]);
    } else if (pat === 4 && pt.name === "Femur_R") {
      replacedParts.add(pt.name);
      const base = extractPartSolid(m, pt), bb = partBBox(base);
      const y0 = bb.mn[1] + lvl * bb.sp[1], c0 = [bb.ctr[0], y0, bb.ctr[2]];
      const seeds = [[c0[0], c0[1]+0.062, c0[2]], [c0[0], c0[1]-0.062, c0[2]]];
      for (let si = 0; si < 6; ++si) {
        const ang = si * (6.283185 / 6) + 0.35;
        const dy = ((si % 2 === 0) ? 0.017 : -0.017) + (((fracHashU32(seed + si*19) & 255) / 255) - 0.5) * 0.014;
        seeds.push([c0[0] + Math.cos(ang)*0.013, c0[1] + dy, c0[2] + Math.sin(ang)*0.013]);
      }
      const cells = voronoiShatterJs(base, seeds, seed ^ 0x32C3, 0.0014 + 0.0012*comm, 5);
      cells.forEach((c, i) => {
        if (i === 0) pushFrag(c, pt.name, "Proximal Shaft", [sgn*0.0035, 0.003, 0.004], [0.07, 0, -sgn*0.06]);
        else if (i === 1) pushFrag(c, pt.name, "Distal Shaft", [-sgn*0.0045, 0.0085, -0.003], [-0.05, 0, sgn*0.05]);
        else {
          const od = v3Norm([seeds[i][0]-c0[0], (seeds[i][1]-c0[1])*0.25, seeds[i][2]-c0[2]]);
          const j = 0.72 + 0.56*((fracHashU32(seed + i*97) & 255) / 255);
          pushFrag(c, pt.name, `Diaphyseal Shard #${i-1}`, [od[0]*0.0085*j, od[1]*0.0085*j, od[2]*0.0085*j], [(i%2===0?1:-1)*0.14*j, (i%3===0?1:-1)*0.12, (i%2===1?1:-1)*0.16*j]);
        }
      });
    } else if (pat === 5 && (pt.name === "Pelvis_R" || pt.name === "Pelvis_L")) {
      replacedParts.add(pt.name);
      const primary = (pt.name === "Pelvis_R");
      const psgn = primary ? -1.0 : 1.0, dSc = primary ? 1.0 : 0.68;
      const base = extractPartSolid(m, pt), bb = partBBox(base);
      const ptU = (ux, uy, uz) => [psgn > 0 ? (bb.mn[0]+ux*bb.sp[0]) : (bb.mx[0]-ux*bb.sp[0]), bb.mn[1]+uy*bb.sp[1], bb.mn[2]+uz*bb.sp[2]];
      const seeds = primary ? [
        ptU(0.76,0.86,0.56), ptU(0.40,0.72,0.16), ptU(0.86,0.68,0.82), ptU(0.66,0.44,0.58),
        ptU(0.46,0.14,0.34), ptU(0.28,0.32,0.84), ptU(0.14,0.14,0.86)
      ] : [
        ptU(0.84,0.80,0.74), ptU(0.46,0.74,0.20), ptU(0.64,0.40,0.54), ptU(0.44,0.14,0.36), ptU(0.20,0.22,0.84)
      ];
      const roles = primary
        ? ["R Iliac Crest Burst", "R Posterior SI Crescent", "R ASIS / Ant. Column", "R Acetabular Dome", "R Ischial Tuberosity", "R Sup. Pubic Ramus", "R Pubic Body / Inf. Ramus"]
        : ["L Ant. Iliac Oblique", "L Post. Iliac SI", "L Acetabular Column", "L Ischial Pillar", "L Pubic Straddle"];
      const cells = voronoiShatterJs(base, seeds, seed ^ (primary ? 0x61C31 : 0x61C32), 0.0022 + 0.0018*comm, 17);
      cells.forEach((c, i) => {
        const rad = v3Norm([seeds[i][0]-bb.ctr[0], seeds[i][1]-bb.ctr[1], seeds[i][2]-bb.ctr[2]]);
        const vsUp = (primary && i <= 3) ? 0.0095 : 0.0030*dSc;
        const br = (0.0048 + 0.0022*((i%3)*0.5))*dSc;
        const tr = [rad[0]*br + psgn*0.0032*dSc, rad[1]*br + vsUp, rad[2]*br];
        if ((primary && i >= 5) || (!primary && i === 4)) { tr[0] += psgn*0.0055; tr[2] += 0.0045; tr[1] -= 0.0035*dSc; }
        const rj = (i%2===0 ? 1 : -1)*dSc;
        pushFrag(c, pt.name, roles[i], tr, [0.09*rj, psgn*0.11*dSc, -psgn*0.08*rj]);
      });
    } else if (pat === 5 && pt.name === "Sacrum") {
      replacedParts.add(pt.name);
      const base = extractPartSolid(m, pt), bb = partBBox(base);
      const xSp = bb.ctr[0] - 0.24*bb.sp[0], yTr = bb.mn[1] + 0.44*bb.sp[1], amp = 0.0014 + 0.0012*comm;
      const p1 = fracHashU32(seed ^ 0x5AC1), p2 = fracHashU32(seed ^ 0x5AC2);
      const fv1 = (x,y,z) => (x - xSp) + fracCleavage(x,y,z,p1,amp);
      const fh1 = (x,y,z) => (y - yTr) + fracCleavage(x,y,z,p2,amp);
      const rAla = clipSolidJs(base, fv1, [1,0,0], true, 17);
      const bL = clipSolidJs(base, fv1, [1,0,0], false, 17);
      pushFrag(rAla, pt.name, "R Sacral Ala (Denis Zone II)", [-0.0055, 0.0085, -0.0032], [0.05, -0.08, 0.07]);
      pushFrag(clipSolidJs(bL, fh1, [0,1,0], false, 17), pt.name, "Central Sacrum S1-S2", [0.0012, -0.0020, 0.0018], [0.04, 0, 0]);
      pushFrag(clipSolidJs(bL, fh1, [0,1,0], true,  17), pt.name, "Distal Sacrum S3-S5 (U-Frac)", [0.0005, -0.0045, 0.0055], [-0.14, 0, 0]);
    } else if (pat === 5 && pt.name === "PubicSymphysisFibrocartilage") {
      replacedParts.add(pt.name);
      const base = extractPartSolid(m, pt), bb = partBBox(base);
      const ph = fracHashU32(seed ^ 0x57AF);
      const fs = (x,y,z) => (x - bb.ctr[0]) + fracCleavage(x,y,z,ph,0.0008);
      pushFrag(clipSolidJs(base, fs, [1,0,0], true,  4), pt.name, "Torn Symphysis (R)", [-0.0065, 0.0030, 0.0040], [0,0,0], 4);
      pushFrag(clipSolidJs(base, fs, [1,0,0], false, 4), pt.name, "Torn Symphysis (L)", [+0.0055, -0.0018, 0.0032], [0,0,0], 4);
    } else if (pat === 6 && (pt.name === "Tibia_R" || pt.name === "Fibula_R")) {
      replacedParts.add(pt.name);
      const isT = pt.name === "Tibia_R";
      const base = extractPartSolid(m, pt), bb = partBBox(base);
      const y0 = bb.mn[1] + (isT ? lvl : Math.min(0.84, lvl+0.14))*bb.sp[1];
      const nc = v3Norm([sgn*0.56, 0.72, 0.40]), ph = fracHashU32(seed ^ (isT ? 0x42A21 : 0x42A22));
      const fld = (x,y,z) => ((x-bb.ctr[0])*nc[0]+(y-y0)*nc[1]+(z-bb.ctr[2])*nc[2]) + fracCleavage(x,y,z,ph,isT?0.0014:0.0008);
      pushFrag(clipSolidJs(base, fld, nc, false, 5), pt.name, isT ? "Proximal Tibia" : "Proximal Fibula", [-sgn*0.003, 0.0012, 0.0042], [0.06, 0, sgn*0.05]);
      pushFrag(clipSolidJs(base, fld, nc, true,  5), pt.name, isT ? "Distal Tibia" : "Distal Fibula", [sgn*0.0055, 0.0068, -0.004], [-0.07, 0, -sgn*0.06]);
    } else if (pat === 7 && pt.name === "Humerus_R") {
      replacedParts.add(pt.name);
      const base = extractPartSolid(m, pt), bb = partBBox(base);
      const y0 = bb.mn[1] + Math.max(0.24, Math.min(0.68, lvl-0.12))*bb.sp[1], ph = fracHashU32(seed ^ 0x12A1);
      const fld = (x,y,z) => {
        const ang = Math.atan2(z - bb.ctr[2], sgn*(x - bb.ctr[0]));
        return (y - (y0 + 0.028*Math.sin(ang) + 0.009*Math.sin(2*ang + 0.5))) + fracCleavage(x,y,z,ph,0.0012);
      };
      const an = v3Norm([sgn*0.60, 0.65, 0.46]);
      pushFrag(clipSolidJs(base, fld, an, false, 5), pt.name, "Proximal Humerus (Deltoid Pull)", [sgn*0.0045, 0.0032, 0.0032], [0.06, sgn*0.12, -sgn*0.09]);
      pushFrag(clipSolidJs(base, fld, an, true,  5), pt.name, "Distal Humerus (Radial Nerve Zone)", [-sgn*0.0052, -0.0030, -0.0028], [-0.05, -sgn*0.10, sgn*0.07]);
    } else if (pat === 8 && pt.name === "Clavicula_R") {
      replacedParts.add(pt.name);
      const base = extractPartSolid(m, pt), bb = partBBox(base);
      const x0 = bb.mx[0] - 0.52*bb.sp[0], nc = v3Norm([sgn*0.80, 0.48, 0.35]), ph = fracHashU32(seed ^ 0x152A);
      const fld = (x,y,z) => ((x-x0)*nc[0]+(y-bb.ctr[1])*nc[1]+(z-bb.ctr[2])*nc[2]) + fracCleavage(x,y,z,ph,0.001);
      pushFrag(clipSolidJs(base, fld, nc, true,  17), pt.name, "Medial Clavicle (SCM Tenting)", [0, 0.0095, -0.0032], [-0.08, 0, -sgn*0.14]);
      pushFrag(clipSolidJs(base, fld, nc, false, 17), pt.name, "Lateral Clavicle (Arm Droop)", [-sgn*0.0075, -0.0082, 0.0038], [0.06, 0, sgn*0.10]);
    } else if (pat === 9 && (pt.name === "L1" || (pt.name === "L4" && !parts.some(q => q.name === "L1")))) {
      replacedParts.add(pt.name);
      const base = extractPartSolid(m, pt), bb = partBBox(base);
      const ptU = (ux,uy,uz) => [bb.mn[0]+ux*bb.sp[0], bb.mn[1]+uy*bb.sp[1], bb.mn[2]+uz*bb.sp[2]];
      const seeds = [ptU(0.50,0.72,0.84), ptU(0.50,0.30,0.80), ptU(0.72,0.52,0.72), ptU(0.28,0.52,0.72), ptU(0.50,0.54,0.24)];
      const roles = ["Ant-Sup Wedge", "Ant-Inf Body", "Left Burst Cheek", "Right Burst Cheek", "Retropulsed Post. Wall"];
      const trs = [[0,-0.0068,0.0045],[0,-0.0015,0.0022],[0.0048,-0.0032,0.0018],[-0.0048,-0.0032,0.0018],[0,0.0008,-0.0042]];
      const rts = [[0.18,0,0],[0,0,0],[0.05,0,-0.10],[0.05,0,0.10],[0,0,0]];
      const cells = voronoiShatterJs(base, seeds, seed ^ 0x52A4, 0.0010 + 0.0008*comm, 17);
      cells.forEach((c, i) => pushFrag(c, pt.name, `${pt.name} ${roles[i]}`, trs[i], rts[i]));
    } else if (pat === 10 && (pt.name === "Head" || pt.name === "Parietal_R")) {
      replacedParts.add(pt.name);
      const base = extractPartSolid(m, pt), bb = partBBox(base);
      const ic = [pt.name === "Head" ? (bb.ctr[0]+sgn*0.38*bb.sp[0]) : bb.ctr[0], bb.mn[1]+0.72*bb.sp[1], bb.mn[2]+0.44*bb.sp[2]];
      const inw = v3Norm([-sgn*0.78, -0.58, 0.22]), crR = 0.025 + 0.007*comm, phr = fracHashU32(seed ^ 0x91C0);
      const fR = (x,y,z) => Math.hypot(x-ic[0], y-ic[1], z-ic[2]) - crR + fracCleavage(x,y,z,phr,0.0016);
      const intact = clipSolidJs(base, fR, [-inw[0],-inw[1],-inw[2]], false, 17, true);
      const plug = clipSolidJs(base, fR, [-inw[0],-inw[1],-inw[2]], true, 17, true);
      const t1 = v3Norm(v3Cross(inw, [0,0,1])), t2 = v3Norm(v3Cross(inw, t1));
      const ws = [];
      for (let k = 0; k < 4; ++k) {
        const a = k * 1.570796 + 0.45;
        ws.push([ic[0]+(t1[0]*Math.cos(a)+t2[0]*Math.sin(a))*0.011, ic[1]+(t1[1]*Math.cos(a)+t2[1]*Math.sin(a))*0.011, ic[2]+(t1[2]*Math.cos(a)+t2[2]*Math.sin(a))*0.011]);
      }
      pushFrag(intact, pt.name, "Intact Cranial Vault (6mm Diploe Rim)", [0,0,0], [0,0,0]);
      const wedges = voronoiShatterJs(plug, ws, seed ^ 0x91C1, 0.0010, 17);
      wedges.forEach((w, k) => {
        const d = 0.0065 + 0.0022*(k%2 ? 1.0 : 0.4), a = k*1.570796 + 0.45;
        pushFrag(w, pt.name, `Depressed Parietal Wedge #${k+1}`, [inw[0]*d, inw[1]*d, inw[2]*d], [Math.sin(a)*0.16, 0, Math.cos(a)*0.16]);
      });
    } else if (pat === 11 && pt.name === "Femur_R") {
      replacedParts.add(pt.name);
      const base = extractPartSolid(m, pt), bb = partBBox(base);
      // Local proximal head-neck bounds (uy > 0.84, immune to femoral valgus Q-angle)
      let pxMin = 1e9, pxMax = -1e9, pzSum = 0, pzCnt = 0;
      for (let i = 0; i < base.posF.length; i += 3) {
        const uy = (base.posF[i+1] - bb.mn[1]) / bb.sp[1];
        if (uy > 0.84) {
          if (base.posF[i] < pxMin) pxMin = base.posF[i];
          if (base.posF[i] > pxMax) pxMax = base.posF[i];
          pzSum += base.posF[i+2]; pzCnt++;
        }
      }
      const spx = Math.max(1e-4, pxMax - pxMin);
      const neckCtr = [pxMin + 0.62 * spx, bb.mn[1] + 0.915 * bb.sp[1], pzCnt > 0 ? (pzSum / pzCnt) : bb.ctr[2]];
      const nNeck = v3Norm([-sgn * 0.72, 0.68, 0.12]);
      const ph = fracHashU32(seed ^ 0x31B2), amp = 0.0010 + 0.0012 * comm;
      const fld = (x, y, z) => ((x - neckCtr[0])*nNeck[0] + (y - neckCtr[1])*nNeck[1] + (z - neckCtr[2])*nNeck[2]) + fracCleavage(x, y, z, ph, amp);
      pushFrag(clipSolidJs(base, fld, nNeck, false, 17), pt.name, "Femoral Head & Subcapital Neck", [0, -0.0028, 0.0012], [0.05, 0, -sgn * 0.18]);
      pushFrag(clipSolidJs(base, fld, nNeck, true,  17), pt.name, "Trochanteric Shaft (External Rot.)", [sgn * 0.0042, 0.0095, -0.0038], [-0.04, -sgn * 0.22, sgn * 0.06]);
    }
  }

  if (allFrags.length === 0) {
    state.fractureCache = { key: cacheKey, vao: null, numIndices: 0, replacedParts, frags: [], totalCapMm2: 0, lastDisp: state.fracDisp, lastClosed: state.fracClosed };
    return state.fractureCache;
  }

  // Pack all fragments into a single dynamic WebGL2 VAO (with per-fragment ranges for 60 FPS displacement updates!)
  let totV = 0, totI = 0;
  for (const f of allFrags) { totV += f.solid.posF.length / 3; totI += f.solid.idx.length; }
  const restPosF = new Float32Array(totV*3), restPosM = new Float32Array(totV*3), restPosA = new Float32Array(totV*3);
  const restNormF = new Float32Array(totV*3), restNormM = new Float32Array(totV*3);
  const matArr = new Float32Array(totV), aoArr = new Float32Array(totV), jidArr = new Float32Array(totV);
  const idxs = new Uint32Array(totI);
  const fragMeta = [];
  let vOff = 0, iOff = 0, totalCapMm2 = 0;

  const compNorms = (pos, idxArr, vStart, nv, iStart, ni, outN) => {
    for (let t = iStart; t + 2 < iStart + ni; t += 3) {
      const a = idxArr[t], b = idxArr[t+1], c = idxArr[t+2];
      const e1x = pos[b*3]-pos[a*3], e1y = pos[b*3+1]-pos[a*3+1], e1z = pos[b*3+2]-pos[a*3+2];
      const e2x = pos[c*3]-pos[a*3], e2y = pos[c*3+1]-pos[a*3+1], e2z = pos[c*3+2]-pos[a*3+2];
      const nx = e1y*e2z - e1z*e2y, ny = e1z*e2x - e1x*e2z, nz = e1x*e2y - e1y*e2x;
      for (const k of [a, b, c]) { outN[k*3]+=nx; outN[k*3+1]+=ny; outN[k*3+2]+=nz; }
    }
    for (let i = vStart; i < vStart + nv; ++i) {
      const l = Math.hypot(outN[i*3], outN[i*3+1], outN[i*3+2]) || 1;
      outN[i*3]/=l; outN[i*3+1]/=l; outN[i*3+2]/=l;
    }
  };

  for (const f of allFrags) {
    const s = f.solid, nv = s.posF.length / 3, ni = s.idx.length;
    restPosF.set(s.posF, vOff*3); restPosM.set(s.posM, vOff*3); restPosA.set(s.posA, vOff*3);
    aoArr.set(s.ao, vOff); jidArr.set(s.jid, vOff);
    matArr.fill(f.baseMat, vOff, vOff + nv);
    let capMm2 = 0;
    for (let t = 0; t < ni; t += 3) {
      const a = vOff + s.idx[t], b = vOff + s.idx[t+1], c = vOff + s.idx[t+2];
      idxs[iOff + t] = a; idxs[iOff + t + 1] = b; idxs[iOff + t + 2] = c;
      const tg = s.tag[t / 3];
      if (tg !== 0) {
        matArr[a] = tg; matArr[b] = tg; matArr[c] = tg;
        const e1x = restPosF[b*3]-restPosF[a*3], e1y = restPosF[b*3+1]-restPosF[a*3+1], e1z = restPosF[b*3+2]-restPosF[a*3+2];
        const e2x = restPosF[c*3]-restPosF[a*3], e2y = restPosF[c*3+1]-restPosF[a*3+1], e2z = restPosF[c*3+2]-restPosF[a*3+2];
        capMm2 += 0.5 * Math.hypot(e1y*e2z-e1z*e2y, e1z*e2x-e1x*e2z, e1x*e2y-e1y*e2x) * 1e6;
      }
    }
    compNorms(restPosF, idxs, vOff, nv, iOff, ni, restNormF);
    compNorms(restPosM, idxs, vOff, nv, iOff, ni, restNormM);
    totalCapMm2 += capMm2;
    const mappedLoops = (s.cutLoops || []).map(lp => lp.map(vi => vOff + vi));
    fragMeta.push({
      bone: f.bone, role: f.role, trans: f.trans, rot: f.rot,
      vStart: vOff, vCount: nv, capMm2,
      cutLoops: mappedLoops,
      pivF: computeSolidCentroidJs(s, s.posF),
      pivM: computeSolidCentroidJs(s, s.posM),
      pivA: computeSolidCentroidJs(s, s.posA),
      entheses: [],
    });
    vOff += nv; iOff += ni;
  }

  // Bind Stage-1 TA2 entheses to exact fragments so every broken shard knows its attached muscles/ligaments!
  if (state.enthesisAtlas && state.enthesisAtlas.sites) {
    const partCtrs = (m.key !== "FullSkeleton206") ? getMeshPartCenters(m) : null;
    for (const s of state.enthesisAtlas.sites) {
      if (!replacedParts.has(s.bone)) continue;
      let px = s.pf[0], py = s.pf[1], pz = s.pf[2];
      if (partCtrs) {
        const pc = partCtrs.get(s.bone), bc = state.enthesisAtlas.bone_centers && state.enthesisAtlas.bone_centers[s.bone];
        if (pc && bc) { px += pc.cf[0]-bc[0][0]; py += pc.cf[1]-bc[0][1]; pz += pc.cf[2]-bc[0][2]; }
      }
      let bestF = null, bestD = 1e9;
      for (const fr of fragMeta) {
        if (fr.bone !== s.bone) continue;
        const d = Math.hypot(fr.pivF[0]-px, fr.pivF[1]-py, fr.pivF[2]-pz);
        if (d < bestD) { bestD = d; bestF = fr; }
      }
      if (bestF) bestF.entheses.push(s.name);
    }
  }

  const livePosF = new Float32Array(restPosF), livePosM = new Float32Array(restPosM), livePosA = new Float32Array(restPosA);
  const liveNormF = new Float32Array(restNormF), liveNormM = new Float32Array(restNormM);
  const glCtx = getValidFractureGl();
  let vao = null, ibo = null;
  const vbos = [];
  if (glCtx) {
    vao = glCtx.createVertexArray();
    glCtx.bindVertexArray(vao);
    const mkBuf = (locIdx, arr, sz, dyn) => {
      const b = glCtx.createBuffer(); glCtx.bindBuffer(glCtx.ARRAY_BUFFER, b);
      glCtx.bufferData(glCtx.ARRAY_BUFFER, arr, dyn ? glCtx.DYNAMIC_DRAW : glCtx.STATIC_DRAW);
      glCtx.enableVertexAttribArray(locIdx); glCtx.vertexAttribPointer(locIdx, sz, glCtx.FLOAT, false, 0, 0);
      vbos.push(b);
    };
    mkBuf(0, livePosF, 3, true); mkBuf(1, liveNormF, 3, true);
    mkBuf(2, livePosM, 3, true); mkBuf(3, liveNormM, 3, true);
    mkBuf(4, livePosA, 3, true); mkBuf(5, matArr, 1, false);
    mkBuf(6, aoArr, 1, false);   mkBuf(7, jidArr, 1, false);
    ibo = glCtx.createBuffer(); glCtx.bindBuffer(glCtx.ELEMENT_ARRAY_BUFFER, ibo);
    glCtx.bufferData(glCtx.ELEMENT_ARRAY_BUFFER, idxs, glCtx.STATIC_DRAW);
    glCtx.bindVertexArray(null);
  }

  const fc = {
    key: cacheKey, vao, vbos, ibo, numIndices: totI, replacedParts, frags: fragMeta, totalCapMm2,
    restPosF, restPosM, restPosA, restNormF, restNormM,
    livePosF, livePosM, livePosA, liveNormF, liveNormM, jidArr,
    lastDisp: -1, lastClosed: state.fracClosed,
  };
  updateFractureDisplacement(fc, state.fracDisp, state.fracClosed);
  state.fractureCache = fc;
  return fc;
}

// Crisp 2D cleavage-line polyline overlay + SI cortical BMD threshold callout badge on the viewer overlay canvas
function drawFractureOverlay2D(mvp, m) {
  if (typeof state === "undefined" || !state || state.fracPattern === 0 || state.fracShowOverlay === false) return;
  if (typeof overlay === "undefined" || !overlay || typeof ctx2d === "undefined" || !ctx2d) return;
  if (!mvp || !state.lastModel || !m || typeof projectPt !== "function" || typeof mat4Mul !== "function") return;
  const fc = state.fractureCache;
  if (!fc || !fc.frags || fc.frags.length === 0 || !fc.livePosF) return;

  const w = overlay.width, h = overlay.height;
  const mvpModel = mat4Mul(mvp, state.lastModel);
  const sxm = Number.isFinite(state.sexMorph) ? state.sexMorph : 0.0;
  const ageM = ((Number.isFinite(state.ageYears) ? state.ageYears : 23.0) - 28.0) / 54.0;
  const rigData = (m.rigged && state.lastRigData && state.lastRigData.mats) ? state.lastRigData : null;
  const thr = computeAgeCoupledFractureThresholds(state.fracPattern);
  const cat = FRACTURE_CATALOG.find(c => c.id === state.fracPattern) || FRACTURE_CATALOG[0];

  const evalVertWorld = (vi) => {
    const i3 = vi * 3;
    let x = fc.livePosF[i3] * (1.0 - sxm) + fc.livePosM[i3] * sxm + (fc.livePosA[i3] - fc.livePosF[i3]) * ageM;
    let y = fc.livePosF[i3 + 1] * (1.0 - sxm) + fc.livePosM[i3 + 1] * sxm + (fc.livePosA[i3 + 1] - fc.livePosF[i3 + 1]) * ageM;
    let z = fc.livePosF[i3 + 2] * (1.0 - sxm) + fc.livePosM[i3 + 2] * sxm + (fc.livePosA[i3 + 2] - fc.livePosF[i3 + 2]) * ageM;
    if (rigData && typeof transformPt === "function" && fc.jidArr) {
      const jid = Math.max(0, Math.min(19, Math.round(fc.jidArr[vi] || 0)));
      const jm = rigData.mats[jid];
      if (jm) return transformPt(jm, [x, y, z]);
    }
    return [x, y, z];
  };

  let sumX = 0, sumY = 0, ptCnt = 0;
  ctx2d.save();
  ctx2d.lineCap = "round";
  ctx2d.lineJoin = "round";
  for (const fr of fc.frags) {
    if (!fr.cutLoops || fr.cutLoops.length === 0) continue;
    for (const lp of fr.cutLoops) {
      if (lp.length < 3) continue;
      const pts2 = [];
      const stride = lp.length > 96 ? Math.ceil(lp.length / 96) : 1;
      for (let k = 0; k < lp.length; k += stride) {
        const sp = projectPt(mvpModel, evalVertWorld(lp[k]), w, h);
        if (sp && Number.isFinite(sp[0]) && Number.isFinite(sp[1])) pts2.push(sp);
      }
      if (pts2.length < 3) continue;
      // Dark high-contrast halo + crisp BMD-coded cleavage line
      ctx2d.beginPath();
      ctx2d.moveTo(pts2[0][0], pts2[0][1]);
      for (let k = 1; k < pts2.length; ++k) ctx2d.lineTo(pts2[k][0], pts2[k][1]);
      ctx2d.closePath();
      ctx2d.strokeStyle = "rgba(8, 12, 20, 0.85)";
      ctx2d.lineWidth = 3.2;
      ctx2d.stroke();
      ctx2d.strokeStyle = thr.lineCol;
      ctx2d.lineWidth = 1.65;
      ctx2d.stroke();
      for (let k = 0; k < pts2.length; ++k) {
        sumX += pts2[k][0]; sumY += pts2[k][1]; ++ptCnt;
      }
    }
  }
  if (ptCnt > 0) {
    const cx = sumX / ptCnt, cy = sumY / ptCnt;
    const tStr = `${thr.bmdT >= 0 ? "+" : ""}${thr.bmdT.toFixed(1)}`;
    const lbl = `${cat.ao.split("|")[0].trim()} | Yield ${thr.siteFailKn.toFixed(1)} kN (${thr.siteFailMpa.toFixed(0)} MPa) | T=${tStr}`;
    ctx2d.font = "bold 11px system-ui, sans-serif";
    const tw = ctx2d.measureText(lbl).width + 14;
    const bx = Math.max(8, Math.min(w - tw - 8, cx + 16));
    const by = Math.max(8, Math.min(h - 26, cy - 22));
    ctx2d.strokeStyle = thr.lineCol;
    ctx2d.lineWidth = 1.5;
    ctx2d.beginPath(); ctx2d.moveTo(cx, cy); ctx2d.lineTo(bx, by + 10); ctx2d.stroke();
    ctx2d.fillStyle = "rgba(10, 15, 25, 0.92)";
    ctx2d.fillRect(bx, by, tw, 20);
    ctx2d.strokeRect(bx, by, tw, 20);
    ctx2d.fillStyle = "#eef6ff";
    ctx2d.textAlign = "left";
    ctx2d.fillText(lbl, bx + 7, by + 14);
  }
  ctx2d.restore();
}

let _bsFracHooksInstalled = false;
function ensureFractureViewerHooks() {
  if (_bsFracHooksInstalled || typeof globalThis === "undefined") return;
  let hookedAny = false;
  if (typeof globalThis.drawOverlay2D === "function" && !globalThis.drawOverlay2D._bsFracWrapped) {
    const origDraw = globalThis.drawOverlay2D;
    const wrappedDraw = function (mvp, m, scaleS) {
      origDraw(mvp, m, scaleS);
      try { drawFractureOverlay2D(mvp, m); } catch (_) {}
    };
    wrappedDraw._bsFracWrapped = true;
    globalThis.drawOverlay2D = wrappedDraw;
    hookedAny = true;
  }
  if (typeof globalThis.notifySubjectParamsChanged === "function" && !globalThis.notifySubjectParamsChanged._bsFracWrapped) {
    const origNotify = globalThis.notifySubjectParamsChanged;
    const wrappedNotify = function () {
      origNotify();
      try {
        if (typeof state !== "undefined" && state && state.activeTab === "fracture") renderFractureTab();
      } catch (_) {}
    };
    wrappedNotify._bsFracWrapped = true;
    globalThis.notifySubjectParamsChanged = wrappedNotify;
    hookedAny = true;
  }
  if (hookedAny) _bsFracHooksInstalled = true;
}

if (typeof window !== "undefined" && typeof window.addEventListener === "function") {
  window.addEventListener("load", ensureFractureViewerHooks);
}

function renderFractureTab() {
  ensureFractureViewerHooks();
  const el = (typeof document !== "undefined") ? document.getElementById("tab-fracture") : null;
  if (!el) return;
  if (typeof state.fracShowOverlay !== "boolean") state.fracShowOverlay = true;
  const m = state.activeMesh || (state.meshCache ? state.meshCache.get(state.currentMeshKey) : null);
  const fc = getActiveFractureCache(m);
  const cat = FRACTURE_CATALOG.find(c => c.id === state.fracPattern) || FRACTURE_CATALOG[0];
  const opts = FRACTURE_CATALOG.map(c =>
    `<option value="${c.id}" ${c.id === state.fracPattern ? "selected" : ""}>${c.name}</option>`
  ).join("");
  const estLoss = Math.round(cat.loss[0] + cat.loss[1] * state.fracDisp);
  const aisCol = cat.ais >= 5 ? "#ff4d6d" : (cat.ais >= 4 ? "#ff8c42" : (cat.ais >= 3 ? "#f5b942" : "#45d483"));
  const needsSwitch = state.fracPattern !== 0 && (!fc || fc.frags.length === 0);

  const thr = computeAgeCoupledFractureThresholds(state.fracPattern);
  const ref22 = computeAgeCoupledFractureThresholds(state.fracPattern, 22.0);
  const ref90 = computeAgeCoupledFractureThresholds(state.fracPattern, 90.0);
  const tStr = `${thr.bmdT >= 0 ? "+" : ""}${thr.bmdT.toFixed(1)}`;
  const neckRetentionPct = Math.round((thr.femoralNeckKn / Math.max(0.1, ref22.femoralNeckKn)) * 100);
  const vertRetentionPct = Math.round((thr.vertebralKn / Math.max(0.1, ref22.vertebralKn)) * 100);

  let fragListHtml = "";
  if (fc && fc.frags.length > 0) {
    fragListHtml = fc.frags.map((fr, idx) => `
      <div style="padding:5px 7px;border-radius:6px;border:1px solid rgba(255,255,255,0.07);background:rgba(255,255,255,0.025);margin-bottom:4px">
        <div style="display:flex;justify-content:space-between;font-size:11px;font-weight:600;color:#eef5ff">
          <span>#${idx+1} ${fr.role}</span>
          <span style="font-size:9.5px;color:var(--muted)">${fr.bone}</span>
        </div>
        <div style="font-size:10px;color:var(--muted);margin-top:2px">
          Exposed fracture cap: <b style="color:#ffb84d">${Math.round(fr.capMm2)} mm&sup2;</b> &middot; Entheses riding on shard: <b style="color:#7dd3fc">${fr.entheses.length}</b>
        </div>
        ${fr.entheses.length > 0 ? `<div style="font-size:9.5px;color:#9bb3cc;margin-top:2px;line-height:1.3">${fr.entheses.slice(0, 4).join(" &middot; ")}${fr.entheses.length > 4 ? ` (+${fr.entheses.length - 4} more)` : ""}</div>` : ""}
      </div>`).join("");
  }

  el.innerHTML = `
    <div class="sec">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;gap:6px">
        <h3 style="margin:0">Bone Fracture Engine</h3>
        <div style="display:flex;gap:4px">
          <button id="btn-frac-reset" style="padding:3px 7px;font-size:10.5px;border-radius:5px;border:1px solid var(--border);background:var(--card);color:var(--text);cursor:pointer">Reset</button>
          <button id="btn-frac-xray" style="padding:3px 8px;font-size:10.5px;border-radius:5px;border:1px solid var(--border);background:${state.renderMode===1?"rgba(82,183,255,0.22)":"var(--card)"};color:var(--text);cursor:pointer">${state.renderMode===1?"Studio PBR":"68 kVp X-Ray"}</button>
        </div>
      </div>
      <select id="sel-frac-pat" style="width:100%;padding:6px 8px;border-radius:6px;border:1px solid var(--border);background:var(--bg);color:var(--text);font-size:11.5px;margin-bottom:8px">${opts}</select>
      <div style="display:flex;gap:6px;margin-bottom:8px">
        <button id="btn-frac-iso" style="flex:1;padding:5px;font-size:10.5px;border-radius:6px;border:1px solid var(--accent);background:rgba(82,183,255,0.14);color:#dff2ff;cursor:pointer" ${state.fracPattern===0?"disabled":""}>Isolate Fractured Bone</button>
        <button id="btn-frac-full" style="flex:1;padding:5px;font-size:10.5px;border-radius:6px;border:1px solid var(--border);background:var(--card);color:var(--text);cursor:pointer">Full Skeleton</button>
      </div>
      ${needsSwitch ? `<div style="padding:6px 8px;border-radius:6px;background:rgba(255,184,77,0.12);border:1px solid #ffb84d66;font-size:10.5px;color:#ffdca0;margin-bottom:8px">Current view (<b>${m ? m.key : ""}</b>) does not contain this bone. Click <b>Isolate Fractured Bone</b> or <b>Full Skeleton</b> above.</div>` : ""}
      <label style="display:flex;justify-content:space-between;font-size:11px;margin-bottom:2px"><span>Displacement (Hairline &rarr; Shatter)</span><b>${Math.round(state.fracDisp*100)}%</b></label>
      <input id="rng-frac-disp" type="range" min="0" max="1" step="0.01" value="${state.fracDisp}" style="width:100%;margin-bottom:6px"/>
      <label style="display:flex;justify-content:space-between;font-size:11px;margin-bottom:2px"><span>Cleavage Roughness / Comminution</span><b>${Math.round(state.fracComm*100)}%</b></label>
      <input id="rng-frac-comm" type="range" min="0" max="1" step="0.05" value="${state.fracComm}" style="width:100%;margin-bottom:6px"/>
      <label style="font-size:11px;display:flex;align-items:center;gap:6px;cursor:pointer;margin-bottom:4px">
        <input type="checkbox" id="chk-frac-closed" ${state.fracClosed ? "checked" : ""}/> Closed Soft-Tissue Envelope (bounded burst)
      </label>
      <label style="font-size:11px;display:flex;align-items:center;gap:6px;cursor:pointer">
        <input type="checkbox" id="chk-frac-overlay" ${state.fracShowOverlay ? "checked" : ""}/> Crisp Fracture-Line Overlay &amp; SI Threshold HUD
      </label>
    </div>
    <div class="sec" style="border-color:${thr.regimeCol}55;background:rgba(14,20,32,0.85)">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:5px">
        <span style="font-size:10.5px;font-weight:700;color:${thr.regimeCol}">Age-Coupled Cortical BMD (${Math.round(thr.ageYears)}y)</span>
        <span style="font-size:9.5px;font-weight:700;padding:1px 6px;border-radius:4px;background:${thr.regimeCol}26;color:${thr.regimeCol}">${thr.regime}</span>
      </div>
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:4px;font-size:10.5px;color:var(--muted);margin-bottom:6px">
        <div>WHO BMD: <b style="color:${thr.regimeCol}">${thr.bmdGcm2.toFixed(2)} g/cm&sup2; (T=${tStr})</b></div>
        <div>Cortex: <b style="color:#e2f0ff">${thr.corticalThicknessMm.toFixed(1)} mm</b></div>
        <div>Femoral Neck: <b style="color:#7dd3fc">${thr.femoralNeckKn.toFixed(2)} kN &middot; ${thr.femoralNeckMpa.toFixed(0)} MPa</b></div>
        <div>Vertebral L1/L4: <b style="color:#ffb84d">${thr.vertebralKn.toFixed(2)} kN &middot; ${thr.vertebralMpa.toFixed(1)} MPa</b></div>
        <div>Active Yield: <b style="color:#fff">${thr.siteFailKn.toFixed(2)} kN (${thr.siteFailMpa.toFixed(0)} MPa)</b></div>
        <div>Retained vs 22y: <b style="color:${thr.regimeCol}">Neck ${neckRetentionPct}% &middot; L1 ${vertRetentionPct}%</b></div>
      </div>
      <div style="font-size:9.5px;color:#9bb3cc;line-height:1.35;margin-bottom:6px">
        22y Athletic Ref: Neck <b>${ref22.femoralNeckKn.toFixed(1)} kN</b> (${ref22.femoralNeckMpa.toFixed(0)} MPa), L1 <b>${ref22.vertebralKn.toFixed(1)} kN</b> (${ref22.vertebralMpa.toFixed(1)} MPa)
        <br/>90y Osteoporotic: Neck <b>${ref90.femoralNeckKn.toFixed(1)} kN</b> (${ref90.femoralNeckMpa.toFixed(0)} MPa), L1 <b>${ref90.vertebralKn.toFixed(1)} kN</b> (${ref90.vertebralMpa.toFixed(1)} MPa)
      </div>
      <div style="display:flex;gap:6px">
        <button id="btn-frac-age22" style="flex:1;padding:4px;font-size:10px;border-radius:5px;border:1px solid var(--border);background:var(--card);color:#b8f5cf;cursor:pointer">Set 22y Athletic</button>
        <button id="btn-frac-age90" style="flex:1;padding:4px;font-size:10px;border-radius:5px;border:1px solid var(--border);background:var(--card);color:#ffb3c0;cursor:pointer">Set 90y Osteoporotic</button>
      </div>
    </div>
    ${state.fracPattern !== 0 ? `
    <div class="sec" style="border-color:${aisCol}66;background:rgba(16,22,34,0.85)">
      <div style="display:flex;justify-content:space-between;align-items:center">
        <span style="font-size:10.5px;font-weight:700;color:${aisCol}">${cat.ao}</span>
        <span style="font-size:10.5px;font-weight:700;padding:1px 6px;border-radius:4px;background:${aisCol}28;color:${aisCol}">AIS ${cat.ais}/6</span>
      </div>
      <p style="font-size:10.5px;color:#d8e6f6;margin:5px 0 6px;line-height:1.35">${cat.desc}</p>
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:4px;font-size:10.5px;color:var(--muted)">
        <div>Shards: <b style="color:#fff">${fc ? fc.frags.length : 0}</b></div>
        <div>Est. Blood Loss: <b style="color:#ff7b8a">~${estLoss} mL</b></div>
        <div>Fracture Area: <b style="color:#ffb84d">${fc ? Math.round(fc.totalCapMm2) : 0} mm&sup2;</b></div>
        <div>Envelope: <b style="color:#7dd3fc">${state.fracClosed ? "Closed" : "Open"}</b></div>
      </div>
      <div style="font-size:10px;color:var(--muted);margin-top:6px;border-top:1px solid rgba(255,255,255,0.08);padding-top:5px">
        <b style="color:#7dd3fc">Stage 3 Surgical Fixation (ORIF):</b> ${cat.fix}
        <button id="btn-frac-orif" style="display:block;width:100%;margin-top:5px;padding:4px 8px;font-size:10.5px;border-radius:5px;border:1px solid #38bdf8;background:rgba(56,189,248,0.16);color:#e0f2fe;cursor:pointer">Open Stage 3 ORIF Surgery Repair &rarr;</button>
      </div>
    </div>
    <div class="sec" style="flex:1;min-height:150px;overflow-y:auto">
      <div style="font-size:10.5px;color:var(--muted);margin-bottom:6px">Watertight Fragment Graph &amp; Enthesis Coupling (${fc ? fc.frags.length : 0} shards)</div>
      ${fragListHtml || `<div style="font-size:11px;color:var(--muted)">Select matching bone view to inspect fragments.</div>`}
    </div>` : ""}`;

  const selPat = el.querySelector("#sel-frac-pat");
  if (selPat) selPat.addEventListener("change", e => {
    state.fracPattern = parseInt(e.target.value, 10) || 0;
    const selC = FRACTURE_CATALOG.find(c => c.id === state.fracPattern);
    if (selC && state.fracPattern !== 0) {
      if (typeof selectMeshKey === "function") selectMeshKey(selC.region, { name: selC.name });
      if (selC.id === 5) { state.targetYaw = -0.35; state.targetPitch = 0.28; state.targetDist = 2.55; }
      else if (selC.id === 10) { state.targetYaw = -1.05; state.targetPitch = 0.42; state.targetDist = 2.45; }
      else { state.targetYaw = 0.40; state.targetPitch = 0.16; state.targetDist = 2.20; }
    } else {
      disposeFractureCache();
    }
    renderFractureTab();
  });
  const resetBtn = el.querySelector("#btn-frac-reset");
  if (resetBtn) resetBtn.addEventListener("click", () => resetFractureEngine());
  const xBtn = el.querySelector("#btn-frac-xray");
  if (xBtn) xBtn.addEventListener("click", () => {
    state.renderMode = (state.renderMode === 1) ? 0 : 1;
    if (typeof document !== "undefined") {
      document.querySelectorAll("#mode-toggle button").forEach(b => b.classList.toggle("active", parseInt(b.dataset.mode, 10) === state.renderMode));
    }
    renderFractureTab();
  });
  const isoBtn = el.querySelector("#btn-frac-iso");
  if (isoBtn && cat.id !== 0) isoBtn.addEventListener("click", () => {
    if (typeof selectMeshKey === "function") selectMeshKey(cat.region, { name: cat.name });
    renderFractureTab();
  });
  const fullBtn = el.querySelector("#btn-frac-full");
  if (fullBtn) fullBtn.addEventListener("click", () => {
    if (typeof selectMeshKey === "function") selectMeshKey("FullSkeleton206", { name: "Complete 206-Bone Rigged CT Skeleton" });
    renderFractureTab();
  });
  const dRng = el.querySelector("#rng-frac-disp");
  if (dRng) dRng.addEventListener("input", e => {
    state.fracDisp = parseFloat(e.target.value);
    const fc2 = getActiveFractureCache(state.activeMesh || (state.meshCache ? state.meshCache.get(state.currentMeshKey) : null));
    if (fc2) updateFractureDisplacement(fc2, state.fracDisp, state.fracClosed);
    const bLbl = dRng.previousElementSibling && dRng.previousElementSibling.querySelector("b");
    if (bLbl) bLbl.textContent = `${Math.round(state.fracDisp * 100)}%`;
  });
  const cRng = el.querySelector("#rng-frac-comm");
  if (cRng) cRng.addEventListener("change", e => { state.fracComm = parseFloat(e.target.value); renderFractureTab(); });
  const clChk = el.querySelector("#chk-frac-closed");
  if (clChk) clChk.addEventListener("change", e => { state.fracClosed = e.target.checked; renderFractureTab(); });
  const ovChk = el.querySelector("#chk-frac-overlay");
  if (ovChk) ovChk.addEventListener("change", e => { state.fracShowOverlay = e.target.checked; });
  const setViewerAge = (yrs) => {
    state.ageYears = yrs;
    if (typeof document !== "undefined") {
      const agSl = document.getElementById("age-slider");
      const agVal = document.getElementById("age-val");
      if (agSl) agSl.value = String(yrs);
      if (agVal) agVal.textContent = `${Math.round(yrs)} y`;
    }
    if (typeof notifySubjectParamsChanged === "function") notifySubjectParamsChanged();
    renderFractureTab();
  };
  const age22Btn = el.querySelector("#btn-frac-age22");
  if (age22Btn) age22Btn.addEventListener("click", () => setViewerAge(22.0));
  const age90Btn = el.querySelector("#btn-frac-age90");
  if (age90Btn) age90Btn.addEventListener("click", () => setViewerAge(90.0));
  const orifBtn = el.querySelector("#btn-frac-orif");
  if (orifBtn) orifBtn.addEventListener("click", () => {
    const f2s = { 1: 5, 2: 5, 3: 6, 4: 5, 5: 1, 6: 7, 7: 6, 8: 8, 9: 2, 10: 4, 11: 9 };
    const targetS = f2s[state.fracPattern] || 1;
    state.surgProc = targetS;
    state.surgHardware = true;
    state.surgPairFrac = true;
    if (typeof applySurgerySelection === "function") applySurgerySelection(targetS);
    if (typeof switchTab === "function") switchTab("surgery");
  });
}

