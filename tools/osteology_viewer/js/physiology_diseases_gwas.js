// SPDX-License-Identifier: AGPL-3.0-only
// Live Clinical Physiology Monitor (ECG/Spirometry/Audiogram/PLR/Hormones), 55 ICD-11 Diseases & GWAS/PRS
"use strict";

// Live Biomechanical Facts + Global/Regional/Country/City Demographic Prevalence & 2025->2050->2100 Forecast
function erfApprox(x) {
  const s = x < 0 ? -1 : 1, a = Math.abs(x);
  const t = 1.0 / (1.0 + 0.3275911 * a);
  const y = 1.0 - (((((1.061405429*t - 1.453152027)*t) + 1.421413741)*t - 0.284496736)*t + 0.254829592)*t * Math.exp(-a*a);
  return s * y;
}
function normCdf(z) { return 0.5 * (1.0 + erfApprox(z * 0.70710678)); }
function fmtPop(n) {
  if (n >= 1e9) return (n/1e9).toFixed(2) + "B";
  if (n >= 1e6) return (n/1e6).toFixed(2) + "M";
  if (n >= 1e3) return (n/1e3).toFixed(1) + "k";
  return Math.max(1, Math.round(n)).toString();
}

function getActiveContainmentProfile() {
  const ca = state.meshIndex && state.meshIndex.containment_audit;
  if (!ca) return null;
  if (state.ageYears >= 65 && ca.aged82) return { key: "Aged 82y", data: ca.aged82 };
  if (state.sexMorph >= 0.5 && ca.male28) return { key: "Male 28y", data: ca.male28 };
  return ca.female28 ? { key: "Female 28y", data: ca.female28 } : null;
}

function updateContainmentPill() {
  const pill = document.getElementById("containment-pill");
  const txt = document.getElementById("containment-pill-txt");
  if (!pill || !txt) return;
  const prof = getActiveContainmentProfile();
  if (!state.showSkin || !prof || !prof.data) {
    pill.classList.remove("show", "warn", "ok");
    return;
  }
  const d = prof.data;
  const resErr = (d.resolved && d.resolved.errors) || 0;
  const resWarn = (d.resolved && d.resolved.warnings) || 0;
  const rawErr = (d.raw && d.raw.errors) || 0;
  const rawMax = (d.raw && d.raw.max_poke_mm) || 0;
  const resMax = (d.resolved && d.resolved.max_poke_mm) || 0;
  pill.classList.remove("warn", "ok");
  if (resErr > 0) {
    txt.textContent = `Skin Breach (${prof.key}): ${resErr} active (+${resMax.toFixed(1)}mm) | ${rawErr} raw`;
  } else if (resWarn > 0 || rawErr > 0) {
    pill.classList.add("warn");
    txt.textContent = `Skin Audit (${prof.key}): 0 active | ${rawErr} raw (+${rawMax.toFixed(1)}mm repaired)`;
  } else {
    pill.classList.add("ok");
    txt.textContent = `Skin Containment (${prof.key}): Clean (0 breaches)`;
  }
  pill.classList.add("show");
}

function focusContainmentPoint(pos3, partName) {
  const m = state.gpuMeshes ? state.gpuMeshes.get(state.currentMeshKey) : state.activeMesh;
  if (!m || !pos3 || pos3.length < 3) return;
  if (!state.showSkin) {
    state.showSkin = true;
    const bs = document.getElementById("btn-skin");
    if (bs) bs.classList.add("active");
    updateContainmentPill();
  }
  const scaleS = 1.65 / Math.max(0.001, m.span);
  state.targetPanX = (pos3[0] - m.center[0]) * scaleS;
  state.targetPanY = (pos3[1] - m.center[1]) * scaleS;
  state.targetPanZ = (pos3[2] - m.center[2]) * scaleS;
  state.targetDist = 0.65;
  const hud = document.getElementById("hud-info");
  if (hud && partName) {
    hud.innerHTML = `<b>Containment Inspector:</b> Focused on <code>${partName}</code> @ (${pos3[0].toFixed(3)}, ${pos3[1].toFixed(3)}, ${pos3[2].toFixed(3)}) m`;
  }
}

if (typeof state !== "undefined") {
  if (!Number.isFinite(state.physCycleDay)) state.physCycleDay = 12;
  if (!Number.isFinite(state.physHydration01)) state.physHydration01 = 0.74;
  if (!Number.isFinite(state.physStomachWaterMl)) state.physStomachWaterMl = 60.0;
  if (!Number.isFinite(state.physBladderMl)) state.physBladderMl = 240.0;
  if (typeof state.physRoutineLabel !== "string") state.physRoutineLabel = "Baseline Resting";
}

// Unified Age-Coupled & Living-Routine Physiology Telemetry Evaluator (SI: mm, kPa, mL, deg)
function evalAgePhysiologyTelemetry(opts = {}) {
  const clamp = (v, lo, hi) => (v < lo ? lo : (v > hi ? hi : v));
  const age = clamp(Number.isFinite(opts.ageYears) ? opts.ageYears : (Number.isFinite(state.ageYears) ? state.ageYears : 23.0), 18.0, 95.0);
  const sexMorphVal = Number.isFinite(opts.sexMorph) ? opts.sexMorph : (Number.isFinite(state.sexMorph) ? state.sexMorph : 0.0);
  const isMale = sexMorphVal >= 0.5;
  const heightM = clamp(Number.isFinite(state.heightM) ? state.heightM : (isMale ? 1.78 : 1.69), 1.40, 2.15);
  const massKg = (isMale ? 23.2 : 21.6) * heightM * heightM;
  const ageT = clamp((age - 22.0) / 68.0, 0.0, 1.0);
  const ex01 = clamp(((Number.isFinite(state.physMets) ? state.physMets : 1.2) - 1.0) / 9.0, 0.0, 1.0);
  const stress01 = clamp(Number.isFinite(state.physStress) ? state.physStress : 0.15, 0.0, 1.0);
  const hour = Number.isFinite(state.physHour) ? state.physHour : 9.0;

  // 1. Bone Mineral Density & Fracture Risk (synchronized with getPathologyImpact when loaded)
  const prevAge = state.ageYears;
  const prevSex = state.sexMorph;
  let pathoImp = null;
  if (typeof getPathologyImpact === "function") {
    state.ageYears = age;
    state.sexMorph = sexMorphVal;
    try { pathoImp = getPathologyImpact(); } finally {
      state.ageYears = prevAge;
      state.sexMorph = prevSex;
    }
  }
  const bmdT = pathoImp && Number.isFinite(pathoImp.bmdT)
    ? pathoImp.bmdT
    : ((isMale ? 0.45 : 0.35) - clamp((age - 30.0) / 60.0, 0.0, 1.0) * (isMale ? 1.75 : 1.55) - (!isMale ? clamp((age - 48.0) / 42.0, 0.0, 1.0) * 1.55 : 0.0));
  const bmdGcm2 = pathoImp && Number.isFinite(pathoImp.bmdGcm2)
    ? pathoImp.bmdGcm2
    : clamp((isMale ? 1.05 : 0.99) + bmdT * 0.12, 0.38, 1.35);
  const bmdClass = bmdT <= -2.5 ? "Osteoporosis" : (bmdT <= -1.0 ? "Osteopenia" : "Normal");
  const corticalThicknessMm = pathoImp && Number.isFinite(pathoImp.corticalThicknessMm)
    ? pathoImp.corticalThicknessMm
    : Math.max(1.35, (isMale ? 5.6 : 5.0) + bmdT * 0.72);
  const fractureRisk10yPct = pathoImp && Number.isFinite(pathoImp.fractureRisk10yPct)
    ? pathoImp.fractureRisk10yPct
    : clamp((isMale ? 0.88 : 1.25) * Math.exp(0.042 * Math.max(0.0, age - 38.0)) * Math.exp(Math.max(0.0, -bmdT) * 0.42), 0.8, 88.0);
  const thoracicKyphosisDeg = pathoImp && Number.isFinite(pathoImp.kyphosisDeg)
    ? pathoImp.kyphosisDeg
    : Math.min(82.0, 26.0 + Math.max(0.0, age - 35.0) * (isMale ? 0.34 : 0.48));
  const ageBmdScale = 1.0 - (isMale ? 0.42 : 0.56) * clamp((age - 32.0) / 58.0, 0.0, 1.1);
  const femurYieldKgf = Math.max(55.0, (isMale ? 7200.0 : 5900.0) * (heightM / 1.70) * ageBmdScale * (pathoImp ? pathoImp.femStr : 1.0) / 9.80665);
  const spineYieldKgf = Math.max(85.0, (isMale ? 7400.0 : 6100.0) * (heightM / 1.70) * ageBmdScale * (pathoImp ? pathoImp.l5Str : 1.0) / 9.80665);

  // 2. Cardiac & Vascular Compliance (SI: kPa, mL/kPa, mL, m/s)
  let dp = null;
  if (typeof evalViewerDiseasePanel === "function") {
    state.ageYears = age;
    state.sexMorph = sexMorphVal;
    try { dp = evalViewerDiseasePanel(); } finally {
      state.ageYears = prevAge;
      state.sexMorph = prevSex;
    }
  }
  const sHtn = (state.conditionsSev && state.conditionsSev.htn) ? clamp(state.conditionsSev.htn, 0.0, 1.0) : 0.0;
  const sPco = (!isMale && state.conditionsSev && state.conditionsSev.pcos) ? clamp(state.conditionsSev.pcos, 0.0, 1.0) : 0.0;
  const baseSbp = dp ? dp.sbp : ((isMale ? 118 : 112) + 0.30 * Math.max(0, age - 25));
  const baseDbp = dp ? dp.dbp : ((isMale ? 74 : 70) + 0.10 * Math.max(0, age - 25));
  const baseHr = dp ? dp.hr : (isMale ? 65 : 68);
  const efPct = dp ? dp.ef : 64.5;
  const egfrMlMin = dp ? dp.egfr : Math.max(15.0, 142.0 * Math.pow(0.9938, age) * (isMale ? 1.0 : 1.012));

  // Arterial elastin fragmentation elevates systolic & pulse pressure while reducing compliance
  const stiffFactor = 1.0 + 0.65 * ageT * ageT;
  const sbpMmHg = clamp(baseSbp + 16.0 * (stiffFactor - 1.0) + 46.0 * ex01 + 18.0 * stress01, 55.0, 250.0);
  const dbpMmHg = clamp(baseDbp - 3.5 * ageT * ageT + 5.0 * ex01 + 10.0 * stress01, 30.0, sbpMmHg - 14.0);
  const mapMmHg = dbpMmHg + (sbpMmHg - dbpMmHg) / 3.0;
  const MMHG_TO_KPA = 0.133322;
  const sbpKpa = sbpMmHg * MMHG_TO_KPA;
  const dbpKpa = dbpMmHg * MMHG_TO_KPA;
  const mapKpa = mapMmHg * MMHG_TO_KPA;
  const pulsePressureKpa = (sbpMmHg - dbpMmHg) * MMHG_TO_KPA;
  const hrMaxBpm = Math.max(115.0, 208.0 - 0.7 * age);
  const hrBpm = clamp(baseHr + (hrMaxBpm - baseHr) * (0.72 * ex01 + 0.22 * stress01), 38.0, hrMaxBpm);
  const arterialComplianceMlPerKpa = clamp((isMale ? 16.8 : 15.6) * Math.exp(-1.04 * ageT) * (1.0 - 0.22 * sHtn), 2.8, 22.0);
  const aorticPwvMs = clamp(5.5 + 8.4 * Math.pow(ageT, 1.35) + 1.8 * sHtn, 4.5, 22.0);
  const strokeVolumeMl = clamp((isMale ? 78.0 : 66.0) * (1.0 - 0.16 * ageT) * (efPct / 64.5) * (1.0 + 0.24 * ex01), 22.0, 130.0);
  const cardiacOutputLMin = (strokeVolumeMl * hrBpm) / 1000.0;

  // 3. Metabolic, Hormonal & Menstrual Cycle State
  const bmrKcalDay = Math.max(920.0, 10.0 * massKg + 625.0 * heightM - 5.0 * age + (isMale ? 5.0 : -161.0));
  const bmrW = bmrKcalDay * 0.04843;
  const menopause01 = isMale ? 0.0 : clamp((age - 48.0) / 8.0, 0.0, 1.0);
  const cycleDay = clamp(Math.round(Number.isFinite(opts.cycleDay) ? opts.cycleDay : (state.physCycleDay || 12)), 1, 28);
  const gfn = (x, s) => Math.exp(-0.5 * (x / s) * (x / s));
  const cdist = (a, b) => { const d = Math.abs(a - b); return Math.min(d, 24.0 - d); };
  const cortisolNmolL = (95.0 + 375.0 * Math.min(1.15, gfn(cdist(hour, 8.2), 2.7) + 0.35 * gfn(cdist(hour, 13.5), 4.2))) * (1.0 + 1.15 * stress01 + 0.30 * ex01);
  const melatoninPgMl = (4.0 + 78.0 * gfn(cdist(hour, 2.5), 2.6)) * (1.0 - 0.45 * ageT);

  let cyclePhaseLabel = "Male HPG Axis";
  let estradiolPmolL = 105.0 * (1.0 - 0.12 * ageT);
  let progesteroneNmolL = 1.2;
  let lhIuL = 4.6 + 3.2 * ageT;
  let fshIuL = 4.2 + 4.8 * ageT;
  let testosteroneNmolL = isMale
    ? (21.5 * (1.0 - 0.38 * clamp((age - 30.0) / 60.0, 0.0, 1.0)))
    : (1.45 * (1.0 - 0.34 * ageT));

  if (!isMale) {
    if (menopause01 >= 0.85) {
      cyclePhaseLabel = "Postmenopausal (Low E2/P4)";
      estradiolPmolL = 42.0;
      progesteroneNmolL = 0.8;
      lhIuL = 34.0;
      fshIuL = 68.0;
    } else {
      const basePhase = cycleDay <= 5 ? "Menstrual" : (cycleDay <= 12 ? "Follicular" : (cycleDay <= 15 ? "Ovulatory Surge" : "Luteal"));
      cyclePhaseLabel = menopause01 > 0.15
        ? `Perimenopause (${basePhase} D${cycleDay})`
        : `${basePhase} (Day ${cycleDay}/28)`;
      const ovGain = (1.0 - 0.55 * sPco) * (1.0 - 0.72 * menopause01);
      estradiolPmolL = 42.0 + (1.0 - 0.78 * menopause01) * (120.0 + 820.0 * gfn(cycleDay - 13.0, 2.3) * ovGain + 410.0 * gfn(cycleDay - 21.5, 3.6) * (1.0 - 0.65 * sPco));
      progesteroneNmolL = 0.8 + (1.0 - 0.85 * menopause01) * (1.0 - 0.80 * sPco) * (0.9 + 44.0 * gfn(cycleDay - 21.5, 3.3));
      lhIuL = (5.8 + 9.0 * sPco + 26.0 * menopause01) + 52.0 * gfn(cycleDay - 14.0, 1.05) * (1.0 - 0.72 * sPco) * (1.0 - 0.70 * menopause01);
      fshIuL = (5.6 + 54.0 * menopause01) + 8.5 * gfn(cycleDay - 14.0, 1.4) * (1.0 - 0.60 * menopause01);
    }
  }

  // 4. Skin Elastosis, Dermal Mechanics & Hydration / Bladder Urge (Living-Routine Coupled)
  const tan = clamp(Number.isFinite(state.genotypeTan) ? state.genotypeTan : 0.14, 0.0, 1.0);
  const skinElastosis01 = clamp(0.0102 * Math.max(0.0, age - 20.0) + 0.075 * tan, 0.0, 1.0);
  const skinElastosisPct = skinElastosis01 * 100.0;
  const sebumPct = clamp((isMale ? 58.0 : 44.0) * (1.0 - 0.56 * ageT), 8.0, 90.0);
  const dermalThicknessMm = clamp((isMale ? 2.25 : 2.10) * (1.0 - 0.39 * ageT), 0.95, 2.50);
  const skinModulusKpa = clamp(42.0 + 106.0 * Math.pow(ageT, 1.35) + 12.0 * tan, 35.0, 185.0);
  const wrinkleDepthMm = clamp(0.03 + 0.78 * Math.pow(ageT, 1.45) + 0.08 * tan, 0.02, 1.15);

  const aptWorld = (typeof window !== "undefined" && window.bsApartmentWorld) ? window.bsApartmentWorld : null;
  const aptLive = Boolean(aptWorld && typeof aptWorld.isEnabled === "function" && aptWorld.isEnabled() && typeof aptWorld.getPhysiologyState === "function");
  const aptState = aptLive ? aptWorld.getPhysiologyState() : null;
  const hydration01 = clamp(aptState ? aptState.hydration : (Number.isFinite(state.physHydration01) ? state.physHydration01 : 0.74), 0.10, 1.0);
  const stomachWaterMl = Math.max(0.0, aptState ? aptState.stomachWaterMl : (Number.isFinite(state.physStomachWaterMl) ? state.physStomachWaterMl : 60.0));
  const bladderMl = Math.max(0.0, aptState ? aptState.bladderMl : (Number.isFinite(state.physBladderMl) ? state.physBladderMl : 240.0));
  const baseCapMl = (aptState && Number.isFinite(aptState.bladderCapacityMl)) ? aptState.bladderCapacityMl : 500.0;
  // Functional bladder capacity declines ~32% across 22y -> 90y due to detrusor collagen stiffening
  const bladderCapacityMl = Math.round(clamp(baseCapMl * (1.0 - 0.32 * ageT), 240.0, 600.0));
  const bladderFill01 = clamp(bladderMl / Math.max(150.0, bladderCapacityMl), 0.0, 1.25);
  const bladderUrge01 = clamp(
    bladderFill01 < 0.24 ? bladderFill01 * 0.45 : (0.108 + Math.pow((Math.min(1.0, bladderFill01) - 0.24) / 0.76, 1.25) * 0.892),
    0.0, 1.0
  );
  const detrusorPressureKpa = 0.75 + 3.45 * Math.pow(Math.min(1.15, bladderFill01), 1.8) * (1.0 + 0.38 * ageT);
  const urineOsmMosm = aptState && Number.isFinite(aptState.urineOsmolarityMosm)
    ? Math.round(aptState.urineOsmolarityMosm * (1.0 - 0.18 * ageT))
    : Math.round((980.0 - 240.0 * ageT) * (1.0 - hydration01) + 220.0 * hydration01);
  const livingRoutineLabel = aptState
    ? (aptState.activeAction ? `${aptState.activeAction} (${aptState.roomLabel || "Home"})` : `Apartment: ${aptState.roomLabel || "Living"}`)
    : (state.physRoutineLabel || "Baseline Resting");

  return {
    ageYears: age, isMale, heightM, massKg,
    // Bone & Fracture
    bmdT, bmdGcm2, bmdClass, corticalThicknessMm, fractureRisk10yPct, thoracicKyphosisDeg, femurYieldKgf, spineYieldKgf,
    // Cardio & Vascular Compliance
    sbpMmHg, dbpMmHg, mapMmHg, sbpKpa, dbpKpa, mapKpa, pulsePressureKpa,
    hrBpm, hrMaxBpm, efPct, strokeVolumeMl, cardiacOutputLMin, arterialComplianceMlPerKpa, aorticPwvMs,
    // Metabolic, Endocrine & Menstrual Cycle
    bmrW, bmrKcalDay, egfrMlMin, menopause01, cycleDay, cyclePhaseLabel,
    estradiolPmolL, progesteroneNmolL, lhIuL, fshIuL, testosteroneNmolL, cortisolNmolL, melatoninPgMl,
    // Skin Elastosis & Hydration / Bladder
    skinElastosis01, skinElastosisPct, sebumPct, dermalThicknessMm, skinModulusKpa, wrinkleDepthMm,
    hydration01, hydrationPct: hydration01 * 100.0, stomachWaterMl, bladderMl, bladderCapacityMl,
    bladderUrge01, bladderUrgePct: bladderUrge01 * 100.0, detrusorPressureKpa, urineOsmMosm,
    livingRoutineLabel, aptLive,
  };
}

function triggerPhysiologyRoutine(action) {
  const aptWorld = (typeof window !== "undefined" && window.bsApartmentWorld) ? window.bsApartmentWorld : null;
  const aptLive = Boolean(aptWorld && typeof aptWorld.isEnabled === "function" && aptWorld.isEnabled());
  if (action === "drink_250") {
    if (aptLive) {
      if (typeof aptWorld.refillWaterGlass === "function") aptWorld.refillWaterGlass();
      if (typeof aptWorld.triggerContextAction === "function") aptWorld.triggerContextAction("water_glass");
    }
    state.physStomachWaterMl = Math.min(800.0, (state.physStomachWaterMl || 0) + 250.0);
    state.physHydration01 = Math.min(1.0, (state.physHydration01 || 0.74) + 0.06);
    state.physRoutineLabel = "Drank 250 mL Water";
  } else if (action === "filter_30m") {
    if (aptLive && typeof aptWorld.fastForwardMinutes === "function") {
      aptWorld.fastForwardMinutes(30);
    }
    const telPre = evalAgePhysiologyTelemetry();
    const absMl = Math.min(state.physStomachWaterMl || 0, 165.0);
    state.physStomachWaterMl = Math.max(0.0, (state.physStomachWaterMl || 0) - absMl);
    state.physHydration01 = Math.max(0.12, Math.min(1.0, (state.physHydration01 || 0.74) + absMl / 1450.0 - 0.022));
    const gfrScale = Math.max(0.45, Math.min(1.15, telPre.egfrMlMin / 100.0));
    const prodMl = (28.0 + Math.max(0.0, state.physHydration01 - 0.5) * 95.0) * gfrScale + absMl * 0.58;
    state.physBladderMl = Math.min(580.0, (state.physBladderMl || 0) + prodMl);
    state.physRoutineLabel = "+30m Renal Filtration";
  } else if (action === "void_bladder") {
    if (aptLive && typeof aptWorld.setStrain === "function") {
      aptWorld.setStrain("urinate", true);
    }
    state.physBladderMl = 0.0;
    state.physRoutineLabel = "Bladder Emptied (0 mL)";
  }
  updateLiveAgePhysiologyDom();
  return evalAgePhysiologyTelemetry();
}

function buildAgePhysiologyGridHtml(tel) {
  const bmdCol = tel.bmdT <= -2.5 ? "var(--red)" : (tel.bmdT <= -1.0 ? "var(--amber)" : "var(--green)");
  const urgeCol = tel.bladderUrgePct >= 70 ? "var(--red)" : (tel.bladderUrgePct >= 45 ? "var(--amber)" : "var(--green)");
  const compCol = tel.arterialComplianceMlPerKpa < 7.5 ? "var(--amber)" : "var(--green)";
  const elCol = tel.skinElastosisPct >= 45 ? "var(--amber)" : "var(--text)";
  return `
    <div class="kv"><span>WHO BMD / Risk</span><strong style="color:${bmdCol}">${(tel.bmdT>=0?"+":"")+tel.bmdT.toFixed(1)} (${tel.bmdClass}) &middot; ${tel.fractureRisk10yPct.toFixed(1)}%</strong></div>
    <div class="kv"><span>Cortex / Kyphosis</span><strong>${tel.corticalThicknessMm.toFixed(1)} mm &middot; ${tel.thoracicKyphosisDeg.toFixed(0)}&deg;</strong></div>
    <div class="kv"><span>BP / Pulse Press.</span><strong>${tel.sbpKpa.toFixed(1)}/${tel.dbpKpa.toFixed(1)} kPa (PP ${tel.pulsePressureKpa.toFixed(1)} kPa)</strong></div>
    <div class="kv"><span>Vasc. Compliance</span><strong style="color:${compCol}">${tel.arterialComplianceMlPerKpa.toFixed(1)} mL/kPa &middot; PWV ${tel.aorticPwvMs.toFixed(1)} m/s</strong></div>
    <div class="kv"><span>Cardiac / Stroke</span><strong>${Math.round(tel.hrBpm)} bpm &middot; SV ${tel.strokeVolumeMl.toFixed(0)} mL &middot; CO ${tel.cardiacOutputLMin.toFixed(1)} L/m</strong></div>
    <div class="kv"><span>BMR / Renal eGFR</span><strong>${tel.bmrW.toFixed(0)} W (${Math.round(tel.bmrKcalDay)} kcal) &middot; eGFR ${tel.egfrMlMin.toFixed(0)}</strong></div>
    <div class="kv"><span>Cycle / Endocrine</span><strong>${tel.cyclePhaseLabel}</strong></div>
    <div class="kv"><span>E2 / P4 / FSH</span><strong>${tel.estradiolPmolL.toFixed(0)} pmol &middot; ${tel.progesteroneNmolL.toFixed(1)} nmol &middot; ${tel.fshIuL.toFixed(0)} IU</strong></div>
    <div class="kv"><span>Skin Elastosis</span><strong style="color:${elCol}">${tel.skinElastosisPct.toFixed(0)}% &middot; Dermis ${tel.dermalThicknessMm.toFixed(2)} mm</strong></div>
    <div class="kv"><span>Dermal Stiffness</span><strong>${tel.skinModulusKpa.toFixed(0)} kPa &middot; Wrinkle ${tel.wrinkleDepthMm.toFixed(2)} mm</strong></div>
    <div class="kv"><span>Hydration / Gut</span><strong>${tel.hydrationPct.toFixed(0)}% &middot; Stomach ${tel.stomachWaterMl.toFixed(0)} mL</strong></div>
    <div class="kv"><span>Bladder / Urge</span><strong style="color:${urgeCol}">${tel.bladderMl.toFixed(0)}/${tel.bladderCapacityMl} mL (${tel.bladderUrgePct.toFixed(0)}%) &middot; ${tel.detrusorPressureKpa.toFixed(1)} kPa</strong></div>
  `;
}

function updateLiveAgePhysiologyDom() {
  if (typeof document === "undefined") return;
  const grid = document.getElementById("age-phys-live-grid");
  const hdr = document.getElementById("age-phys-live-hdr");
  if (!grid && !hdr) return;
  const tel = evalAgePhysiologyTelemetry();
  if (grid) grid.innerHTML = buildAgePhysiologyGridHtml(tel);
  if (hdr) hdr.textContent = `${Math.round(tel.ageYears)}y ${tel.isMale ? "M" : "F"} | ${tel.livingRoutineLabel}`;
}

if (typeof window !== "undefined") {
  window.bsEvalAgePhysiologyTelemetry = evalAgePhysiologyTelemetry;
  window.bsTriggerPhysiologyRoutine = triggerPhysiologyRoutine;
  window.bsUpdateLiveAgePhysiologyDom = updateLiveAgePhysiologyDom;
}

function renderStatsTab() {
  const el = (typeof document !== "undefined") ? document.getElementById("tab-stats") : null;
  if (!el) return;
  const isMale = state.sexMorph >= 0.5;
  const ageTel = evalAgePhysiologyTelemetry();
  const clusters = {
    north_eu: { nm: "Northern/NE European", hf: 1.675, hm: 1.805, sd: 0.065, pBlue: 0.58, pGr: 0.24 },
    west_eu:  { nm: "Central/West European", hf: 1.660, hm: 1.790, sd: 0.066, pBlue: 0.34, pGr: 0.28 },
    east_eu:  { nm: "Eastern European",      hf: 1.655, hm: 1.780, sd: 0.066, pBlue: 0.36, pGr: 0.26 },
    med:      { nm: "Mediterranean",         hf: 1.625, hm: 1.755, sd: 0.064, pBlue: 0.10, pGr: 0.20 },
    east_as:  { nm: "East Asian",            hf: 1.595, hm: 1.725, sd: 0.062, pBlue: 0.002, pGr: 0.01 },
    south_as: { nm: "South Asian",           hf: 1.555, hm: 1.675, sd: 0.064, pBlue: 0.01, pGr: 0.04 },
    africa:   { nm: "Sub-Saharan African",   hf: 1.615, hm: 1.735, sd: 0.070, pBlue: 0.002, pGr: 0.015 },
  };
  const cs = clusters[state.ancestry] || clusters.north_eu;
  const meanH = isMale ? cs.hm : cs.hf;
  const pctH = Math.max(0.1, Math.min(99.9, normCdf((state.heightM - meanH) / cs.sd) * 100));
  const massKg = (isMale ? 23.2 : 21.6) * state.heightM * state.heightM;
  const ageMusc = 1.0 - 0.34 * Math.max(0, Math.min(1, (state.ageYears - 35)/55));
  const ageBmd = 1.0 - (isMale ? 0.42 : 0.56) * Math.max(0, Math.min(1.1, (state.ageYears - 32)/58));
  const pathoImp = getPathologyImpact();
  const biteN = (isMale ? 735 : 545) * ageMusc * pathoImp.biteFac;
  const biteKgf = biteN / 9.80665;
  const spineKgf = Math.max(85, (isMale ? 7400 : 6100) * (state.heightM/1.70) * ageBmd * pathoImp.l5Str / 9.80665);
  const femKgf = Math.max(55, (isMale ? 7200 : 5900) * (state.heightM/1.70) * ageBmd * pathoImp.femStr / 9.80665);
  const hairsForBody = Math.ceil((massKg * 1000) / (94 * (1 - 0.16 * Math.max(0, Math.min(1, (state.ageYears-35)/55)))));

  // Correlated Demographic Prevalence (Age +/-3y, Height +/-4cm, Sex, Iris Color)
  const pSex = isMale ? 0.502 : 0.498;
  const ageTap = state.ageYears < 60 ? 1.0 : Math.exp(-(state.ageYears - 60)/18);
  const pAgeG = Math.max(0.002, Math.min(0.12, 0.0148 * 6 * ageTap));
  const pAgeE = Math.max(0.002, Math.min(0.10, 0.0112 * 6 * ageTap));
  const pHLoc = Math.max(1e-4, normCdf((state.heightM+0.04-meanH)/cs.sd) - normCdf((state.heightM-0.04-meanH)/cs.sd));
  const pHGlob = Math.max(1e-4, normCdf((state.heightM+0.04-(isMale?1.72:1.595))/0.074) - normCdf((state.heightM-0.04-(isMale?1.72:1.595))/0.074));
  const irisLocalMap = { blue: cs.pBlue*0.72, greyblue: cs.pBlue*0.28, green: cs.pGr*0.42, hazel: cs.pGr*0.58, lbrown: Math.max(0.05,(1-cs.pBlue-cs.pGr)*0.30), dbrown: Math.max(0.05,(1-cs.pBlue-cs.pGr)*0.70) };
  const irisGlobMap = { blue: 0.085, greyblue: 0.025, green: 0.02, hazel: 0.05, lbrown: 0.18, dbrown: 0.62 };
  const pILoc = irisLocalMap[state.eyeColor] || 0.085;
  const pIGlob = irisGlobMap[state.eyeColor] || 0.085;

  const areas = [
    ["Global", "World (Humanity)", 5.96e9, 0.94, 0.84, 1.0, false],
    ["Region", "Europe (Total)",   6.13e8, 0.86, 0.66, 0.78, true],
    ["Region", "Northern Europe",  8.71e7, 0.92, 0.78, 1.00, true],
    ["Country","Finland",          4.57e6, 0.90, 0.72, 1.12, true],
    ["Country","Estonia",          1.12e6, 0.88, 0.69, 1.14, true],
    ["Country","Norway",           4.50e6, 0.96, 0.82, 1.10, true],
    ["Country","Ireland",          4.14e6, 0.97, 0.81, 1.02, true],
    ["City",   "Helsinki Metro",   1.30e6, 0.98, 0.84, 1.15, true],
    ["City",   "Tallinn",          3.78e5, 0.93, 0.76, 1.16, true],
    ["City",   "Oslo Metro",       8.75e5, 1.01, 0.88, 1.11, true],
    ["City",   "Dublin Metro",     1.20e6, 1.00, 0.85, 1.04, true],
    ["City",   "Stockholm Metro",  1.98e6, 0.99, 0.85, 1.12, true],
    ["City",   "New York Metro",   1.57e7, 0.91, 0.79, 0.34, true],
    ["City",   "Tokyo Metro",      3.13e7, 0.82, 0.56, 0.04, true],
  ];

  const rows = areas.map(([sc, nm, ad, m50, m00, enrich, euAge]) => {
    const pj = (sc === "Global")
      ? (pSex * pAgeG * pHGlob * pIGlob)
      : (pSex * (euAge ? pAgeE : pAgeG) * pHLoc * Math.min(0.88, pILoc * enrich));
    const n27 = ad * pj;
    return { sc, nm, n27, pct: pj*100, n50: n27*m50, n00: n27*m00 };
  });

  el.innerHTML = `
    ${(() => {
      const prof = getActiveContainmentProfile();
      if (!prof || !prof.data) return "";
      const d = prof.data;
      const raw = d.raw || { errors: 0, warnings: 0, max_poke_mm: 0, issues: [] };
      const res = d.resolved || { errors: 0, warnings: 0, max_poke_mm: 0, issues: [] };
      const list = (res.issues && res.issues.length > 0) ? res.issues : (raw.issues || []);
      const modeLbl = (res.issues && res.issues.length > 0) ? "Active Post-Clearance Issues" : "Raw Model Breaches (Auto-Cleared on Skin)";
      const badgeCol = res.errors > 0 ? "#ff6b6b" : (raw.errors > 0 ? "var(--amber)" : "var(--green)");
      return `
        <div class="card">
          <h3>Skin Containment Engine (${prof.key})</h3>
          <div class="kv"><span>Active Poke-Throughs</span><strong style="color:${badgeCol}">${res.errors} parts (+${(res.max_poke_mm||0).toFixed(2)} mm)</strong></div>
          <div class="kv"><span>Raw Model Breaches</span><strong>${raw.errors} errors / ${raw.warnings} thin (+${(raw.max_poke_mm||0).toFixed(2)} mm)</strong></div>
          <div class="kv"><span>Conformal Clearance</span><strong>${d.adjusted_verts||0} skin verts (max +${(d.max_push_mm||0).toFixed(1)} mm)</strong></div>
          ${list.length > 0 ? `
            <p class="note" style="margin:6px 0 4px"><b>${modeLbl}:</b></p>
            <div style="max-height:170px;overflow-y:auto">
              ${list.slice(0, 12).map((iss, idx) => `
                <div class="cont-row ${iss.sev === "ERROR" ? "err" : "warn"}">
                  <div>
                    <b style="color:${iss.sev==="ERROR"?"#ff9999":"var(--amber)"}">${iss.part}</b>
                    <small style="display:block;color:var(--muted)">${iss.layer} vs ${iss.skin} (${iss.poke_v}v, ${iss.sev==="ERROR" ? ("+"+iss.max_mm.toFixed(1)) : iss.min_mm.toFixed(1)}mm)</small>
                  </div>
                  <button class="mini-btn" data-cidx="${idx}">Focus</button>
                </div>
              `).join("")}
            </div>
          ` : `<p class="note" style="margin-top:4px;color:var(--green)">Zero bone/muscle/organ intersections detected against skin.</p>`}
        </div>
      `;
    })()}
    <div class="card">
      <h3>Configured Adult Profile</h3>
      <div class="j-row">
        <label>Height</label>
        <input type="range" id="st-height" min="1.45" max="2.10" step="0.01" value="${state.heightM.toFixed(2)}"/>
        <span id="st-height-v">${state.heightM.toFixed(2)} m</span>
      </div>
      <div class="ctrl-row" style="margin-top:4px">
        <label>Eyes:</label>
        <select id="st-eyes">
          <option value="blue" ${state.eyeColor==="blue"?"selected":""}>Blue (Default)</option>
          <option value="greyblue" ${state.eyeColor==="greyblue"?"selected":""}>Grey-Blue</option>
          <option value="green" ${state.eyeColor==="green"?"selected":""}>Green</option>
          <option value="hazel" ${state.eyeColor==="hazel"?"selected":""}>Hazel</option>
          <option value="lbrown" ${state.eyeColor==="lbrown"?"selected":""}>Light Brown</option>
          <option value="dbrown" ${state.eyeColor==="dbrown"?"selected":""}>Dark Brown</option>
        </select>
      </div>
      <div class="ctrl-row" style="margin-bottom:0">
        <label>Population:</label>
        <select id="st-anc">
          ${Object.entries(clusters).map(([k, v]) => `<option value="${k}" ${state.ancestry===k?"selected":""}>${v.nm}</option>`).join("")}
        </select>
      </div>
    </div>
    <div class="card" id="age-phys-live-card">
      <h3>Age-Coupled &amp; Living Telemetry <span id="age-phys-live-hdr" style="font-size:9.5px;text-transform:none;color:var(--accent)">${Math.round(ageTel.ageYears)}y ${ageTel.isMale ? "M" : "F"} | ${ageTel.livingRoutineLabel}</span></h3>
      <div style="display:flex;gap:4px;margin-bottom:6px;flex-wrap:wrap">
        <button class="mini-btn ${Math.abs(state.ageYears - 22) <= 1 ? "active" : ""}" data-age-snap="22" style="flex:1;font-size:9.5px">22y Young</button>
        <button class="mini-btn ${Math.abs(state.ageYears - 55) <= 2 ? "active" : ""}" data-age-snap="55" style="flex:1;font-size:9.5px">55y Mid</button>
        <button class="mini-btn ${Math.abs(state.ageYears - 90) <= 2 ? "active" : ""}" data-age-snap="90" style="flex:1;font-size:9.5px">90y Elder</button>
      </div>
      ${!isMale && ageTel.menopause01 < 0.85 ? `
      <div class="j-row">
        <label>Cycle Day</label>
        <input type="range" id="ph-cyc-day" min="1" max="28" step="1" value="${ageTel.cycleDay}"/>
        <span id="ph-cyc-day-v">D${ageTel.cycleDay}</span>
      </div>` : ""}
      <div style="display:flex;gap:4px;margin-bottom:6px">
        <button class="mini-btn" data-phys-act="drink_250" style="flex:1;font-size:9.5px">Drink +250 mL</button>
        <button class="mini-btn" data-phys-act="filter_30m" style="flex:1;font-size:9.5px">+30m Filter</button>
        <button class="mini-btn" data-phys-act="void_bladder" style="flex:1;font-size:9.5px">Void Bladder</button>
      </div>
      <div class="kv-grid" id="age-phys-live-grid">
        ${buildAgePhysiologyGridHtml(ageTel)}
      </div>
    </div>
    <div class="card">
      <h3>Live Biomechanical Facts</h3>
      <div class="kv-grid">
        <div class="kv"><span>Max Bite Force</span><strong>${biteKgf.toFixed(1)} kgf (${biteN.toFixed(0)} N)</strong></div>
        <div class="kv"><span>L5/S1 Spine Limit</span><strong>${spineKgf.toFixed(0)} kgf</strong></div>
        <div class="kv"><span>Femur Fracture</span><strong>${femKgf.toFixed(0)} kgf</strong></div>
        <div class="kv"><span>Hairs = Body Wt</span><strong>${hairsForBody} hairs</strong></div>
        <div class="kv"><span>Est. Body Mass</span><strong>${massKg.toFixed(1)} kg</strong></div>
        <div class="kv"><span>Height Percentile</span><strong>${pctH.toFixed(0)}th pct</strong></div>
      </div>
    </div>
    <div class="card">
      <h3>Live Clinical Physiology Monitor (Stage 4.29)</h3>
      ${(() => {
        const dp = evalViewerDiseasePanel();
        const pMon = state.physMonTab || "ecg";
        const monTabs = [
          ["ecg", "12-Lead ECG"],
          ["spiro", "Spirometry"],
          ["audio", "Audiogram"],
          ["plr", "Pupil Reflex"],
          ["horm", "Hormones"],
        ].map(([k, lbl]) => `<button class="mini-btn${pMon===k?" active":""}" data-pmon="${k}" style="flex:1;padding:3px 2px;font-size:9.5px">${lbl}</button>`).join("");

        const S = id => Math.max(0, Math.min(1, state.conditionsSev[id] || 0));
        const sAmi = S("ami"), sAf = S("afib"), sHtn = S("htn"), sAs = S("as"), sHcm = S("hcm");
        const sCkd = S("ckd"), sCopd = S("copd"), sAst = S("asthma"), sIpf = S("ipf");
        const sPrb = S("presby"), sPco = isMale ? 0 : S("pcos"), sCsh = S("cush"), sAdd = S("addis");

        let svgHtml = "";
        let monCaption = "";

        if (pMon === "ecg") {
          const effHr = Math.max(38, Math.min(185, dp.hr + Math.max(0, state.physMets - 1) * 11));
          const rrSec = 60 / effHr;
          const stElev = sAmi * 0.95;
          const lvh = Math.min(1, sHtn * 0.65 + sAs * 0.85 + sHcm * 0.95);
          const hyperK = Math.max(0, (sCkd - 0.45) / 0.55);
          const gCurve = (x, mu, sig) => Math.exp(-0.5 * Math.pow((x - mu) / sig, 2));
          const makeLeadPath = (yBase, ampScale, leadType) => {
            const pts = [];
            const W = 290, T = 2.6;
            for (let i = 0; i <= 145; ++i) {
              const t = (i / 145) * T;
              // Irregularly irregular R-R modulation in Atrial Fibrillation
              const beatIdx = Math.floor(t / rrSec);
              const jit = sAf > 0.15 ? (((beatIdx * 37) % 11) - 5) * 0.032 * sAf : 0;
              const ph = ((t / Math.max(0.32, rrSec + jit)) % 1.0);
              let v = 0;
              if (sAf > 0.15) {
                v += (Math.sin(t * 42) * 0.045 + Math.sin(t * 67 + 1.3) * 0.035) * sAf;
              } else {
                v += 0.14 * gCurve(ph, 0.14, 0.026);
              }
              const qAmp = leadType === "V2" ? 0.05 : -0.10;
              const rAmp = leadType === "V2" ? (0.45 - 0.18 * lvh) : (1.0 + 0.52 * lvh);
              const sAmp = leadType === "V2" ? (-0.95 - 0.55 * lvh) : (-0.22 - 0.12 * lvh);
              v += qAmp * gCurve(ph, 0.23, 0.010);
              v += rAmp * gCurve(ph, 0.26, 0.012);
              v += sAmp * gCurve(ph, 0.295, 0.013);
              // ST segment (AMI elevation in II/V2, LVH strain depression in V5)
              const stShift = (leadType === "V2" ? stElev * 0.48 : (leadType === "II" ? stElev * 0.28 : -lvh * 0.18 + stElev * 0.14));
              v += stShift * gCurve(ph, 0.37, 0.052);
              // T-wave (peaked hyperkalemia in CKD, hyperacute in AMI, inverted strain in V5 LVH)
              const tAmp = (leadType === "V5" && lvh > 0.55 ? -0.24 * lvh : 0.30) + hyperK * 0.38 + stElev * 0.22;
              const tWid = Math.max(0.022, 0.048 - hyperK * 0.018);
              v += tAmp * gCurve(ph, 0.48, tWid);
              const x = (i / 145) * W;
              const y = yBase - v * ampScale;
              pts.push(`${i===0?"M":"L"}${x.toFixed(1)},${y.toFixed(1)}`);
            }
            return pts.join(" ");
          };
          const qtcMs = Math.round(410 + 28 * sHcm + 18 * sAmi + 14 * sCkd);
          const rhythmLbl = sAf > 0.15 ? "ATRIAL FIBRILLATION" : (sAmi > 0.2 ? "STEMI (ST-ELEVATION)" : (lvh > 0.5 ? "SINUS + LVH STRAIN" : (effHr > 100 ? "SINUS TACHYCARDIA" : (effHr < 58 ? "SINUS BRADYCARDIA" : "NORMAL SINUS"))));
          svgHtml = `<svg viewBox="0 0 290 118" style="width:100%;height:118px;background:#0a111a;border:1px solid #1f3348;border-radius:6px">
            <defs><pattern id="ecgG" width="14.5" height="14.5" patternUnits="userSpaceOnUse"><path d="M14.5 0H0V14.5" fill="none" stroke="#16293d" stroke-width="0.6"/></pattern></defs>
            <rect width="290" height="118" fill="url(#ecgG)"/>
            <text x="5" y="13" fill="#4ade80" font-size="8" font-family="monospace">II</text>
            <path d="${makeLeadPath(24, 15, "II")}" fill="none" stroke="#4ade80" stroke-width="1.35"/>
            <text x="5" y="51" fill="#38bdf8" font-size="8" font-family="monospace">V2</text>
            <path d="${makeLeadPath(62, 13, "V2")}" fill="none" stroke="#38bdf8" stroke-width="1.35"/>
            <text x="5" y="89" fill="#fbbf24" font-size="8" font-family="monospace">V5</text>
            <path d="${makeLeadPath(100, 14, "V5")}" fill="none" stroke="#fbbf24" stroke-width="1.35"/>
          </svg>`;
          monCaption = `<b style="color:${(sAmi>0.2||sAf>0.15)?"#f87171":"#4ade80"}">${rhythmLbl}</b> &middot; HR ${Math.round(effHr)} bpm &middot; QTc ${qtcMs}ms &middot; EF ${dp.ef.toFixed(0)}%`;
        } else if (pMon === "spiro") {
          const fvcR = Math.max(0.28, (dp.fev1Pred / Math.max(0.25, dp.fev1Fvc)) * 0.83 / 100);
          const pefR = Math.max(0.22, dp.fev1Pred / 100);
          const scoop = Math.min(0.85, sCopd * 0.85 + sAst * 0.50);
          const mkLoop = (fvcS, pefS, sc) => {
            const x0 = 28 + (1 - fvcS) * 105, x1 = 262 - (1 - fvcS) * 20;
            const yZero = 74;
            const pts = [];
            // Expiratory curve (top)
            for (let i = 0; i <= 40; ++i) {
              const u = i / 40;
              const x = x0 + u * (x1 - x0);
              const rise = u < 0.14 ? Math.sin((u / 0.14) * Math.PI * 0.5) : Math.pow(Math.max(0, 1 - (u - 0.14) / 0.86), 1.0 + sc * 2.4);
              const y = yZero - rise * 56 * pefS;
              pts.push(`${i===0?"M":"L"}${x.toFixed(1)},${y.toFixed(1)}`);
            }
            // Inspiratory curve (bottom semicircle)
            for (let i = 40; i >= 0; --i) {
              const u = i / 40;
              const x = x0 + u * (x1 - x0);
              const y = yZero + Math.sin(u * Math.PI) * 32 * Math.min(1, pefS * 0.75 + 0.25);
              pts.push(`L${x.toFixed(1)},${y.toFixed(1)}`);
            }
            return pts.join(" ") + " Z";
          };
          const patLbl = sIpf > 0.25 ? "RESTRICTIVE (IPF)" : (dp.gold > 0 ? `OBSTRUCTIVE GOLD ${dp.gold}` : (sAst > 0.2 ? "ASTHMA REVERSIBLE" : "NORMAL SPIROMETRY"));
          svgHtml = `<svg viewBox="0 0 290 118" style="width:100%;height:118px;background:#0a111a;border:1px solid #1f3348;border-radius:6px">
            <line x1="24" y1="74" x2="274" y2="74" stroke="#2d445c" stroke-width="1"/>
            <line x1="28" y1="10" x2="28" y2="112" stroke="#2d445c" stroke-width="1"/>
            <path d="${mkLoop(1.0, 1.0, 0.0)}" fill="none" stroke="#475569" stroke-width="1" stroke-dasharray="3,3"/>
            <path d="${mkLoop(Math.min(1.05, fvcR), Math.min(1.05, pefR), scoop)}" fill="rgba(56,189,248,0.16)" stroke="#38bdf8" stroke-width="1.8"/>
            <text x="34" y="18" fill="#94a3b8" font-size="8" font-family="monospace">Flow L/s (Exp + / Insp -)</text>
            <text x="210" y="70" fill="#94a3b8" font-size="8" font-family="monospace">Volume (L)</text>
          </svg>`;
          monCaption = `<b style="color:${(dp.gold>0||sIpf>0.25)?"#fb923c":"#38bdf8"}">${patLbl}</b> &middot; FEV1 ${dp.fev1Pred.toFixed(0)}% &middot; FEV1/FVC ${(dp.fev1Fvc*100).toFixed(0)}%`;
        } else if (pMon === "audio") {
          const freqs = [250, 500, 1000, 2000, 4000, 8000];
          const ageDrop = Math.max(0, state.ageYears - 38) * 0.42;
          const dbVals = freqs.map((f, idx) => {
            const hf = Math.pow(idx / 5, 2.1);
            return Math.min(95, 6 + hf * (ageDrop + sPrb * 58) + (idx >= 3 ? sPrb * 12 : 0));
          });
          const mkPts = off => dbVals.map((db, idx) => {
            const x = 36 + idx * 46;
            const y = 14 + (Math.min(100, db + off) / 100) * 88;
            return `${idx===0?"M":"L"}${x.toFixed(1)},${y.toFixed(1)}`;
          }).join(" ");
          svgHtml = `<svg viewBox="0 0 290 118" style="width:100%;height:118px;background:#0a111a;border:1px solid #1f3348;border-radius:6px">
            <rect x="28" y="14" width="248" height="22" fill="rgba(74,222,128,0.08)"/>
            <line x1="28" y1="36" x2="276" y2="36" stroke="#22c55e" stroke-width="0.7" stroke-dasharray="2,2"/>
            <line x1="28" y1="68" x2="276" y2="68" stroke="#f59e0b" stroke-width="0.6" stroke-dasharray="2,2"/>
            <path d="${mkPts(0)}" fill="none" stroke="#f87171" stroke-width="1.6"/>
            <path d="${mkPts(2.5)}" fill="none" stroke="#60a5fa" stroke-width="1.4" stroke-dasharray="4,2"/>
            ${freqs.map((f, i) => `<text x="${30 + i*46}" y="112" fill="#94a3b8" font-size="7.5" font-family="monospace">${f>=1000?(f/1000)+"k":f}</text>`).join("")}
            <text x="4" y="22" fill="#94a3b8" font-size="7.5" font-family="monospace">0dB</text>
            <text x="4" y="68" fill="#94a3b8" font-size="7.5" font-family="monospace">60</text>
            <text x="4" y="102" fill="#94a3b8" font-size="7.5" font-family="monospace">100</text>
          </svg>`;
          monCaption = `4-8kHz Threshold: <b style="color:${dp.hfHear>35?"#f87171":"#4ade80"}">${dp.hfHear.toFixed(0)} dB HL</b> &middot; <span style="color:#f87171">R(O)</span> / <span style="color:#60a5fa">L(X)</span>`;
        } else if (pMon === "plr") {
          const pr = evalViewerGenotypeSkin().pupilReadout;
          const mkPlr = (dBase, fixed) => {
            const pts = [];
            for (let i = 0; i <= 80; ++i) {
              const t = (i / 80) * 4.0; // 0..4s, flash at t=0.5s
              let d = dBase;
              if (!fixed && t > 0.72) {
                const dt = t - 0.72;
                const constr = Math.max(0, dBase - 2.1) * 0.62 * (1 - Math.exp(-dt / 0.16)) * Math.exp(-dt / 1.45);
                d = Math.max(1.5, dBase - constr);
              }
              const x = 28 + (i / 80) * 250;
              const y = 104 - ((d - 1.0) / 8.0) * 88;
              pts.push(`${i===0?"M":"L"}${x.toFixed(1)},${y.toFixed(1)}`);
            }
            return pts.join(" ");
          };
          const fixL = (state.pupilPreset === "atropine" || state.pupilPreset === "pinpoint");
          const fixR = fixL || (state.pupilPreset === "cn3_r");
          svgHtml = `<svg viewBox="0 0 290 118" style="width:100%;height:118px;background:#0a111a;border:1px solid #1f3348;border-radius:6px">
            <rect x="59" y="10" width="13" height="96" fill="rgba(250,204,21,0.18)"/>
            <text x="54" y="19" fill="#facc15" font-size="7.5" font-family="monospace">Flash</text>
            <path d="${mkPlr(pr.dL, fixL)}" fill="none" stroke="#60a5fa" stroke-width="1.7"/>
            <path d="${mkPlr(pr.dR, fixR)}" fill="none" stroke="#f472b6" stroke-width="1.5" stroke-dasharray="4,2"/>
            <text x="4" y="20" fill="#94a3b8" font-size="7.5" font-family="monospace">9mm</text>
            <text x="4" y="64" fill="#94a3b8" font-size="7.5" font-family="monospace">5mm</text>
            <text x="4" y="104" fill="#94a3b8" font-size="7.5" font-family="monospace">1mm</text>
            <text x="195" y="114" fill="#94a3b8" font-size="7.5" font-family="monospace">0 &rarr; 4.0 sec</text>
          </svg>`;
          monCaption = `PLR (<span style="color:#60a5fa">L ${pr.dL.toFixed(1)}mm</span> / <span style="color:#f472b6">R ${pr.dR.toFixed(1)}mm</span>) &middot; Preset: <b>${state.pupilPreset}</b>`;
        } else {
          // Hormones: Female 28-day menstrual cycle (E2, Prog, LH) OR Male 24h Circadian (Cortisol, Testo, Melatonin)
          const meno = isMale ? 0 : Math.max(0, Math.min(1, (state.ageYears - 48) / 8));
          const gC = (x, m, s) => Math.exp(-0.5 * Math.pow((x - m) / s, 2));
          if (!isMale && meno < 0.75) {
            const mkF = fn => Array.from({length: 57}, (_, i) => {
              const day = 1 + (i / 56) * 27;
              const x = 24 + (i / 56) * 254;
              const y = 104 - Math.max(0, Math.min(1, fn(day))) * 88;
              return `${i===0?"M":"L"}${x.toFixed(1)},${y.toFixed(1)}`;
            }).join(" ");
            const pE2 = mkF(d => (1 - meno * 0.75) * (0.15 + 0.72 * gC(d, 13.0, 2.3) * (1 - 0.55 * sPco) + 0.36 * gC(d, 21.5, 3.6) * (1 - 0.65 * sPco) + 0.20 * sPco));
            const pPrg = mkF(d => (1 - meno * 0.85) * (1 - 0.82 * sPco) * (0.04 + 0.82 * gC(d, 21.5, 3.3)));
            const pLh = mkF(d => (0.14 + 0.32 * sPco) + 0.84 * gC(d, 14.0, 1.05) * (1 - 0.75 * sPco));
            const curDayX = 24 + ((ageTel.cycleDay - 1) / 27) * 254;
            svgHtml = `<svg viewBox="0 0 290 118" style="width:100%;height:118px;background:#0a111a;border:1px solid #1f3348;border-radius:6px">
              <line x1="146" y1="10" x2="146" y2="104" stroke="#334155" stroke-dasharray="2,2"/>
              <line x1="${curDayX.toFixed(1)}" y1="10" x2="${curDayX.toFixed(1)}" y2="104" stroke="#45d483" stroke-width="1.2"/>
              <path d="${pE2}" fill="none" stroke="#f472b6" stroke-width="1.6"/>
              <path d="${pPrg}" fill="none" stroke="#38bdf8" stroke-width="1.6"/>
              <path d="${pLh}" fill="none" stroke="#facc15" stroke-width="1.5"/>
              <text x="26" y="114" fill="#94a3b8" font-size="7.5" font-family="monospace">Day 1</text>
              <text x="132" y="114" fill="#facc15" font-size="7.5" font-family="monospace">Ov D14</text>
              <text x="246" y="114" fill="#94a3b8" font-size="7.5" font-family="monospace">Day 28</text>
            </svg>`;
            monCaption = `<span style="color:#f472b6">E2 ${ageTel.estradiolPmolL.toFixed(0)}</span> &middot; <span style="color:#38bdf8">P4 ${ageTel.progesteroneNmolL.toFixed(1)}</span> &middot; <span style="color:#facc15">LH ${ageTel.lhIuL.toFixed(0)}</span> ${sPco>0.2?"(PCOS Anovulatory LH:FSH>2.5!)":`(${ageTel.cyclePhaseLabel})`}`;
          } else {
            const mkH = fn => Array.from({length: 49}, (_, i) => {
              const h = (i / 48) * 24;
              const x = 24 + (i / 48) * 254;
              const y = 104 - Math.max(0, Math.min(1, fn(h))) * 88;
              return `${i===0?"M":"L"}${x.toFixed(1)},${y.toFixed(1)}`;
            }).join(" ");
            const pCort = mkH(h => Math.min(1, (0.16 + 0.62 * gC(h, 8.0, 2.8) + 0.16 * gC(h, 14.0, 4.0)) * (1 - 0.78 * sAdd) + 0.55 * sCsh));
            const pTest = mkH(h => (isMale ? 0.55 : 0.12) * (0.78 + 0.26 * gC(h, 7.5, 4.5)));
            const pMel  = mkH(h => 0.05 + 0.75 * (gC(h, 2.5, 2.6) + gC(h, 26.5, 2.6)));
            svgHtml = `<svg viewBox="0 0 290 118" style="width:100%;height:118px;background:#0a111a;border:1px solid #1f3348;border-radius:6px">
              <path d="${pCort}" fill="none" stroke="#fb923c" stroke-width="1.6"/>
              <path d="${pTest}" fill="none" stroke="#4ade80" stroke-width="1.5"/>
              <path d="${pMel}" fill="none" stroke="#a78bfa" stroke-width="1.5"/>
              <text x="26" y="114" fill="#94a3b8" font-size="7.5" font-family="monospace">00:00</text>
              <text x="106" y="114" fill="#fb923c" font-size="7.5" font-family="monospace">08:00 CAR</text>
              <text x="248" y="114" fill="#94a3b8" font-size="7.5" font-family="monospace">24:00</text>
            </svg>`;
            monCaption = `<span style="color:#fb923c">Cortisol ${dp.cortisol.toFixed(0)}</span> &middot; <span style="color:#4ade80">Testo ${ageTel.testosteroneNmolL.toFixed(1)}</span> &middot; <span style="color:#a78bfa">Melatonin ${ageTel.melatoninPgMl.toFixed(0)}</span> ${sCsh>0.2?"(Cushing's High)":(sAdd>0.2?"(Addison's Low)":(!isMale?"(Postmenopausal FSH "+ageTel.fshIuL.toFixed(0)+")":"(24h Axis)"))}`;
          }
        }

        return `
          <div style="display:flex;gap:3px;margin-bottom:6px">${monTabs}</div>
          ${svgHtml}
          <div style="margin-top:4px;font-size:10px;color:#b8c7e0">${monCaption}</div>
          <div style="margin-top:8px;padding-top:6px;border-top:1px solid #1e2a3d">
            <div style="font-size:10px;color:#8bb4ff;font-weight:600;margin-bottom:4px">Interactive 3D Organ Cutaway Presets:</div>
            <div style="display:grid;grid-template-columns:1fr 1fr;gap:4px">
              <button class="mini-btn" data-cut="heart" style="padding:4px;font-size:10px">Heart 4-Chamber</button>
              <button class="mini-btn" data-cut="lungs" style="padding:4px;font-size:10px">Lung Alveoli &amp; Bronchi</button>
              <button class="mini-btn" data-cut="abdomen" style="padding:4px;font-size:10px">Liver, GI &amp; Kidneys</button>
              <button class="mini-btn" data-cut="brain" style="padding:4px;font-size:10px">Sagittal Brain &amp; CSF</button>
              <button class="mini-btn" data-cut="reset" style="grid-column:1 / -1;padding:4px;font-size:10px">Reset Cutaway (Intact View)</button>
            </div>
          </div>
        `;
      })()}
    </div>
    <div class="card">
      <h3>Phase 3.5 Physiology &amp; Neuro-Sensory Lab</h3>
      ${(() => {
        const fat = state.physBodyFat;
        const age = state.ageYears;
        const ageT = Math.max(0, Math.min(1, (age - 23) / 67));
        const bsa = Math.sqrt((state.heightM * 100) * massKg / 3600);
        const bmrW = Math.max(45, (10 * massKg + 625 * state.heightM - 5 * age + (isMale ? 5 : -161)) * 0.04843);
        const exW = bmrW * Math.max(0, state.physMets - 1) * 0.78;
        const hConv = 3.2 + 8.4 * Math.pow(0.4, 0.58);
        const rAir = 1 / (4.6 + hConv);
        const rFat = 0.02 + 0.145 * fat;
        const rClo = 0.155 * state.physClo;
        const dryLoss = (bsa / (rClo + rAir + rFat)) * (37 - state.physAmbC);
        const netLoad = (bmrW + exW) - dryLoss;
        const autoG = 1 - 0.25 * ageT;
        let perf = 1.0, shivW = 0, sweatMl = 25;
        if (netLoad < -15) {
          const cd = Math.min(1, (-netLoad - 15) / 240);
          perf = Math.max(0.08, 1 - 0.90 * cd * autoG);
          shivW = (isMale ? 340 : 265) * autoG * Math.min(1, Math.max(0, (-netLoad - 55) / 360));
          sweatMl = 0;
        } else if (netLoad > 18) {
          const hd = Math.min(1, (netLoad - 18) / 340);
          perf = 1 + 4.8 * hd * autoG;
          sweatMl = (isMale ? 1600 : 1250) * autoG * hd;
        }
        const satP = tc => 0.61078 * Math.exp((17.27 * tc) / Math.max(1, tc + 237.3));
        const eMax = (16.5 * hConv * bsa * Math.max(0.05, satP(35.8) - 0.50 * satP(state.physAmbC))) / (1 + 0.55 * state.physClo);
        const lossW = dryLoss * (0.62 + 0.38 * Math.min(2.2, perf)) + Math.min(sweatMl * 0.675, eMax);
        const coreC = Math.max(28, Math.min(42.5, 37.0 + ((bmrW + exW + shivW - lossW) * 1800 / (massKg * 3470)) * 0.72));
        const zoneT = (cs, fs, ps, off) => {
          const rl = rClo * cs + rAir + rFat * fs;
          const ri = 0.045 / Math.pow(Math.min(3, perf), ps);
          return state.physAmbC + (coreC - off - state.physAmbC) * (rl / Math.max(0.02, rl + ri));
        };
        const tHead = zoneT(0.18, 0.25, 0.15, 0.4), tHand = zoneT(0.28, 0.12, 0.85, 0.9), tFoot = zoneT(0.42, 0.15, 0.88, 1.1);
        const frost = Math.max(0, Math.min(100, (5 - Math.min(tHand, tFoot)) * 10));

        // Hemodynamics & ATLS Shock + Trauma Survival
        const bv = massKg * (isMale ? 73 : 65);
        const lossF = Math.min(0.75, state.physBloodLossMl / bv);
        const shockCls = lossF < 0.05 ? 0 : (lossF < 0.15 ? 1 : (lossF < 0.30 ? 2 : (lossF < 0.40 ? 3 : 4)));
        const stiff = 1 + 0.65 * ageT * ageT;
        const ex01 = Math.min(1, Math.max(0, (state.physMets - 1) / 9));
        const hrMax = Math.max(115, 208 - 0.7 * age);
        const hr = Math.min(hrMax, (isMale ? 66 : 70) + (hrMax - 68) * (0.78 * ex01 + 0.32 * state.physStress) + lossF * 155);
        const sbp = Math.max(42, Math.min(235, (isMale ? 118 : 112) + 28 * (stiff - 1) + 54 * ex01 + 22 * state.physStress - Math.max(0, lossF - 0.16) * 185));
        const dbp = Math.max(25, Math.min(sbp - 12, (isMale ? 75 : 72) + 7 * ageT + 6 * ex01 + 12 * state.physStress + (lossF < 0.28 ? 18 * lossF : -95 * (lossF - 0.24))));
        const careBon = { l1: 1.35, urban: 0.55, rural: -0.65, wild: -1.95 }[state.physCare] || 0.55;
        const survPct = 100 / (1 + Math.exp(-(5.4 + careBon - 7.8 * Math.max(0, lossF - 0.12) - Math.max(0, 35.5 - coreC) * 0.55 - Math.max(0, age - 55) * 0.045)));

        // Endocrine Axis (Cortisol CAR, Melatonin, Sex Steroids, Oxytocin)
        const gfn = (x, s) => Math.exp(-0.5 * (x / s) * (x / s));
        const cdist = (a, b) => { const d = Math.abs(a - b); return Math.min(d, 24 - d); };
        const cort = (95 + 375 * Math.min(1.15, gfn(cdist(state.physHour, 8.2), 2.7) + 0.35 * gfn(cdist(state.physHour, 13.5), 4.2))) * (1 + 1.35 * state.physStress + 0.35 * ex01);
        const mel = (4 + 78 * gfn(cdist(state.physHour, 2.5), 2.6)) * (1 - 0.45 * ageT);
        const testo = isMale ? (21.5 * (1 - 0.38 * Math.max(0, (age - 30) / 60))) : (1.45 * (1 - 0.30 * ageT));
        const meno = isMale ? 0 : Math.max(0, Math.min(1, (age - 48) / 8));
        const e2 = isMale ? 105 : (390 * (1 - meno) + 52 * meno);
        const oxy = 10 + 44 * state.physAffection * (isMale ? 0.88 : 1.08);

        // Neuro-Sensory Conduction + Neurotoxin + 7 Pain Channels / Local Pleasure (-10..+10)
        const d = state.physToxinDose;
        const evalFib = (baseV, baseSf, isSmall, isMotor) => {
          let sf = baseSf, v = baseV, nmj = 1.0;
          if (state.physToxin === "ttx") { const a = Math.exp(-4.8 * d); sf *= a; v *= (0.15 + 0.85 * Math.sqrt(a)); }
          else if (state.physToxin === "lido") { const a = Math.exp(-(isSmall ? 4.6 : 1.15) * d); sf *= a; v *= (0.25 + 0.75 * a); }
          else if (state.physToxin === "botox" && isMotor) { nmj = Math.exp(-5.5 * d); }
          else if (state.physToxin === "curare" && isMotor) { nmj = Math.exp(-4.5 * d); }
          return { v: sf < 1 ? 0 : v, blk: sf < 1, sf, nmj };
        };
        const fAA = evalFib(92.8, 5.4, false, true);
        const fCF = evalFib(1.38, 3.2, true, false);
        const cfGain = fCF.blk ? 0 : Math.min(1, fCF.sf / 3.0);
        const painSharp = Math.min(10, 10 * Math.max(Math.max(0, (state.physPressKpa - 90) / 240), Math.max(0, (12 - state.physContactC) / 14) * 0.85) * cfGain);
        const painBurn  = Math.min(10, 10 * Math.max(Math.max(0, (state.physContactC - 42.5) / 11.5), Math.max(0, (state.physPressKpa - 65) / 280) * 0.72) * cfGain);
        const totPain = Math.max(painSharp, painBurn);
        const ctVel = state.physStrokeCms > 0.05 ? gfn(Math.log10(Math.max(0.05, state.physStrokeCms)) - Math.log10(3.2), 0.48) : 0;
        const ctHz = 48 * ctVel * gfn(state.physContactC - 34.8, 4.2) * cfGain;
        const pleas = Math.min(10, ((ctHz / 48) * 8.2 * (0.72 + 0.32 * state.physAffection)) * Math.exp(-0.55 * totPain));
        const valence = Math.max(-10, Math.min(10, pleas - totPain));
        const valCol = valence >= 1.5 ? "var(--green)" : (valence <= -1.5 ? "var(--red)" : "var(--warm)");

        return `
          <div class="j-row"><label>Ambient °C</label><input type="range" id="ph-amb" min="-30" max="45" step="1" value="${state.physAmbC}"/><span>${state.physAmbC.toFixed(0)}°C</span></div>
          <div class="j-row"><label>Exertion</label><input type="range" id="ph-met" min="1" max="12" step="0.5" value="${state.physMets}"/><span>${state.physMets.toFixed(1)} MET</span></div>
          <div class="j-row"><label>Blood Loss</label><input type="range" id="ph-bl" min="0" max="2200" step="100" value="${state.physBloodLossMl}"/><span>${state.physBloodLossMl} mL</span></div>
          <div class="j-row"><label>Clock / Stress</label><input type="range" id="ph-hr" min="0" max="23.5" step="0.5" value="${state.physHour}"/><span>${Math.floor(state.physHour).toString().padStart(2,"0")}:${state.physHour%1?"30":"00"}</span></div>
          <div class="ctrl-row" style="margin:4px 0">
            <label>Neurotoxin:</label>
            <select id="ph-tox">
              <option value="none" ${state.physToxin==="none"?"selected":""}>None (Healthy)</option>
              <option value="lido" ${state.physToxin==="lido"?"selected":""}>Lidocaine (C/A-delta Block)</option>
              <option value="ttx" ${state.physToxin==="ttx"?"selected":""}>Tetrodotoxin (Nav Block)</option>
              <option value="botox" ${state.physToxin==="botox"?"selected":""}>Botulinum A (NMJ Block)</option>
              <option value="sarin" ${state.physToxin==="sarin"?"selected":""}>Sarin (AChE Crisis)</option>
              <option value="curare" ${state.physToxin==="curare"?"selected":""}>Curare (nAChR Block)</option>
            </select>
          </div>
          <div class="j-row"><label>Stroke Speed</label><input type="range" id="ph-strk" min="0" max="35" step="0.5" value="${state.physStrokeCms}"/><span>${state.physStrokeCms.toFixed(1)} cm/s</span></div>
          <div class="j-row"><label>Contact °C</label><input type="range" id="ph-ct" min="4" max="55" step="1" value="${state.physContactC}"/><span>${state.physContactC.toFixed(0)}°C</span></div>
          <div class="kv-grid">
            <div class="kv"><span>Core / Head</span><strong>${coreC.toFixed(1)}° / ${tHead.toFixed(1)}°C</strong></div>
            <div class="kv"><span>Hands / Feet</span><strong style="color:${frost>25?"var(--accent)":"var(--text)"}">${tHand.toFixed(1)}° / ${tFoot.toFixed(1)}°C</strong></div>
            <div class="kv"><span>Shiver / Sweat</span><strong>${shivW.toFixed(0)}W / ${sweatMl.toFixed(0)}mL</strong></div>
            <div class="kv"><span>BP / HR</span><strong>${sbp.toFixed(0)}/${dbp.toFixed(0)} &middot; ${hr.toFixed(0)} bpm</strong></div>
            <div class="kv"><span>Shock / Surv.</span><strong style="color:${shockCls>=3?"var(--red)":"var(--green)"}">Cls ${shockCls} (${survPct.toFixed(1)}%)</strong></div>
            <div class="kv"><span>Cortisol / Mel.</span><strong>${cort.toFixed(0)} / ${mel.toFixed(0)}</strong></div>
            <div class="kv"><span>Testo / E2 / Oxy</span><strong>${testo.toFixed(1)} / ${e2.toFixed(0)} / ${oxy.toFixed(0)}</strong></div>
            <div class="kv"><span>A-&alpha; / C Speed</span><strong>${fAA.blk?"BLK":fAA.v.toFixed(0)} / ${fCF.blk?"BLK":fCF.v.toFixed(1)} m/s</strong></div>
            <div class="kv"><span>Pain / Pleasure</span><strong>${totPain.toFixed(1)} / ${pleas.toFixed(1)}</strong></div>
            <div class="kv"><span>Hedonic Valence</span><strong style="color:${valCol}">${valence>=0?"+":""}${valence.toFixed(1)} / 10</strong></div>
          </div>
        `;
      })()}
    </div>
    <div class="card">
      <h3>Global / City Prevalence &amp; Forecast</h3>
      <p class="note" style="margin-bottom:6px">
        Humanity (UN WPP Med): <b>8.35B</b> (2027) &rarr; <b>9.66B</b> (2050) &rarr; <b>10.18B</b> (2100).<br/>
        Cohort match (${isMale?"Male":"Female"}, ${Math.round(state.ageYears)}&plusmn;3y, ${state.heightM.toFixed(2)}&plusmn;0.04m, ${state.eyeColor} eyes):
      </p>
      <div style="font-size:10.5px;display:flex;flex-direction:column;gap:3px">
        <div style="display:grid;grid-template-columns:1fr 52px 52px 52px;color:var(--muted);font-weight:700;border-bottom:1px solid var(--border);padding-bottom:2px">
          <span>Area</span><span style="text-align:right">2027</span><span style="text-align:right">2050</span><span style="text-align:right">2100</span>
        </div>
        ${rows.map(r => `
          <div style="display:grid;grid-template-columns:1fr 52px 52px 52px;padding:1.5px 0;border-bottom:1px solid #182030">
            <span title="${r.sc}: ${r.pct.toFixed(3)}%"><b style="color:${r.sc==="City"?"var(--accent)":(r.sc==="Global"?"var(--green)":"var(--text)")}">${r.nm}</b></span>
            <span style="text-align:right;font-family:monospace">${fmtPop(r.n27)}</span>
            <span style="text-align:right;font-family:monospace;color:var(--warm)">${fmtPop(r.n50)}</span>
            <span style="text-align:right;font-family:monospace;color:var(--muted)">${fmtPop(r.n00)}</span>
          </div>
        `).join("")}
      </div>
    </div>
  `;
  el.querySelectorAll("[data-cidx]").forEach(b => b.addEventListener("click", () => {
    const prof = getActiveContainmentProfile();
    if (!prof || !prof.data) return;
    const list = (prof.data.resolved && prof.data.resolved.issues && prof.data.resolved.issues.length > 0)
      ? prof.data.resolved.issues : ((prof.data.raw && prof.data.raw.issues) || []);
    const iss = list[parseInt(b.dataset.cidx, 10)];
    if (iss && iss.pos) focusContainmentPoint(iss.pos, iss.part);
  }));
  el.querySelectorAll("[data-age-snap]").forEach(b => b.addEventListener("click", () => {
    const yrs = parseFloat(b.getAttribute("data-age-snap"));
    if (!Number.isFinite(yrs)) return;
    state.ageYears = yrs;
    const ageSl = document.getElementById("age-slider");
    const ageVal = document.getElementById("age-val");
    if (ageSl) ageSl.value = String(Math.round(yrs));
    if (ageVal) ageVal.textContent = `${Math.round(yrs)} y`;
    if (typeof notifySubjectParamsChanged === "function") notifySubjectParamsChanged();
    else renderStatsTab();
  }));
  const cycSl = el.querySelector("#ph-cyc-day");
  if (cycSl) cycSl.addEventListener("input", e => {
    state.physCycleDay = Math.max(1, Math.min(28, Math.round(parseFloat(e.target.value) || 12)));
    const cv = el.querySelector("#ph-cyc-day-v");
    if (cv) cv.textContent = `D${state.physCycleDay}`;
    updateLiveAgePhysiologyDom();
  });
  el.querySelectorAll("[data-phys-act]").forEach(b => b.addEventListener("click", () => {
    triggerPhysiologyRoutine(b.getAttribute("data-phys-act"));
  }));
  const onSt = (sel, ev, fn) => { const n = el.querySelector(sel); if (n) n.addEventListener(ev, fn); };
  onSt("#st-height", "input", e => { state.heightM = parseFloat(e.target.value); renderStatsTab(); });
  onSt("#st-eyes", "change", e => { state.eyeColor = e.target.value; renderStatsTab(); });
  onSt("#st-anc", "change", e => { state.ancestry = e.target.value; renderStatsTab(); });
  onSt("#ph-amb", "input", e => { state.physAmbC = parseFloat(e.target.value); renderStatsTab(); });
  onSt("#ph-met", "input", e => { state.physMets = parseFloat(e.target.value); renderStatsTab(); });
  onSt("#ph-bl", "input", e => { state.physBloodLossMl = parseFloat(e.target.value); renderStatsTab(); });
  onSt("#ph-hr", "input", e => { state.physHour = parseFloat(e.target.value); renderStatsTab(); });
  onSt("#ph-tox", "change", e => { state.physToxin = e.target.value; renderStatsTab(); });
  onSt("#ph-strk", "input", e => { state.physStrokeCms = parseFloat(e.target.value); renderStatsTab(); });
  onSt("#ph-ct", "input", e => { state.physContactC = parseFloat(e.target.value); renderStatsTab(); });
  el.querySelectorAll("[data-pmon]").forEach(b => b.addEventListener("click", () => {
    state.physMonTab = b.dataset.pmon;
    renderStatsTab();
  }));
  el.querySelectorAll("[data-cut]").forEach(b => b.addEventListener("click", () => {
    const mode = b.dataset.cut;
    const setSlice = (axis, norm) => {
      state.sliceAxis = axis;
      state.sliceNorm = norm;
      const sa = document.getElementById("slice-axis");
      const ss = document.getElementById("slice-slider");
      const sv = document.getElementById("slice-val");
      if (sa) sa.value = String(axis);
      if (ss) ss.value = norm.toFixed(2);
      if (sv) sv.textContent = norm >= 1.02 ? "Off" : `${Math.round((norm * 0.5 + 0.5) * 100)}%`;
    };
    if (mode === "reset") {
      setSlice(1, 1.05);
      state.showMuscles = true;
      if (typeof syncAllLayerButtons === "function") syncAllLayerButtons();
      else { const bm = document.getElementById("btn-muscles"); if (bm) bm.classList.add("active"); }
      if (typeof resetCamera === "function") resetCamera();
      return;
    }
    if (state.currentMeshKey !== "FullSkeleton206" && typeof selectMeshKey === "function") selectMeshKey("FullSkeleton206", { name: "Complete 206-Bone Rigged CT Skeleton" });
    state.showMuscles = false; state.showSkin = false; state.showAdipose = false; state.showFascia = false;
    state.showHair = false; state.showClothing = false; state.showBones = true;
    state.showOrgans = true; state.showLungs = true; state.showHepatobiliary = true; state.showGI = true; state.showRenal = true; state.showCns = true;
    if (typeof syncAllLayerButtons === "function") syncAllLayerButtons();
    else {
      const bm = document.getElementById("btn-muscles"); if (bm) bm.classList.remove("active");
      const bs = document.getElementById("btn-skin"); if (bs) bs.classList.remove("active");
    }
    const wrapY = (t) => (typeof wrapAngleNear === "function" ? wrapAngleNear(state.yaw, t) : t);
    if (mode === "heart") {
      setSlice(2, 0.08);
      state.targetYaw = wrapY(0.22); state.targetPitch = 0.06; state.targetDist = 0.62;
      state.targetPanX = 0.02; state.targetPanY = 0.34; state.targetPanZ = 0.02;
    } else if (mode === "lungs") {
      setSlice(0, 0.04);
      state.targetYaw = wrapY(0.82); state.targetPitch = 0.10; state.targetDist = 0.72;
      state.targetPanX = 0.0; state.targetPanY = 0.36; state.targetPanZ = 0.0;
    } else if (mode === "abdomen") {
      setSlice(1, 0.24);
      state.targetYaw = wrapY(0.32); state.targetPitch = 0.52; state.targetDist = 0.74;
      state.targetPanX = 0.0; state.targetPanY = 0.14; state.targetPanZ = 0.0;
    } else if (mode === "brain") {
      setSlice(0, 0.00);
      state.targetYaw = wrapY(1.48); state.targetPitch = 0.08; state.targetDist = 0.48;
      state.targetPanX = 0.0; state.targetPanY = 0.68; state.targetPanZ = 0.0;
    }
  }));
}

// =========================================================================
// SYSTEMIC CONDITIONS ENGINE PANEL (55 Adult ICD-11 Conditions, Stage 4.23 synced to C++26)
// =========================================================================
const SYSTEMIC_CONDITIONS_CATALOG = [
  { id: "t2dm",   cat: "Endo/Blood",  icd: "5A11",   name: "Type 2 Diabetes Mellitus",     pMax: 0.28, a50: 60, aw: 13, mM: 1.15, fM: 0.90 },
  { id: "t1dm",   cat: "Endo/Blood",  icd: "5A10",   name: "Type 1 Diabetes Mellitus",     pMax: 0.008,a50: 18, aw: 30, mM: 1.05, fM: 0.95 },
  { id: "htn",    cat: "Cardio",      icd: "BA00",   name: "Arterial Hypertension",        pMax: 0.72, a50: 55, aw: 14, mM: 1.10, fM: 0.95 },
  { id: "hfref",  cat: "Cardio",      icd: "BD11",   name: "Heart Failure (HFrEF)",        pMax: 0.07, a50: 76, aw: 9,  mM: 1.40, fM: 0.70 },
  { id: "hfpef",  cat: "Cardio",      icd: "BD11",   name: "Heart Failure (HFpEF)",        pMax: 0.08, a50: 78, aw: 9,  mM: 0.80, fM: 1.20 },
  { id: "afib",   cat: "Cardio",      icd: "BC81",   name: "Atrial Fibrillation",          pMax: 0.17, a50: 78, aw: 8,  mM: 1.30, fM: 0.80 },
  { id: "cad",    cat: "Cardio",      icd: "BA80",   name: "Coronary Artery Disease",      pMax: 0.20, a50: 68, aw: 10, mM: 1.50, fM: 0.65 },
  { id: "ami",    cat: "Cardio",      icd: "BA41",   name: "Acute Myocardial Infarction",  pMax: 0.032,a50: 70, aw: 10, mM: 1.55, fM: 0.60 },
  { id: "pad",    cat: "Cardio",      icd: "BD40",   name: "Peripheral Artery Disease",    pMax: 0.15, a50: 74, aw: 9,  mM: 1.10, fM: 0.90 },
  { id: "as",     cat: "Cardio",      icd: "BB40",   name: "Aortic Stenosis",              pMax: 0.08, a50: 80, aw: 6,  mM: 1.10, fM: 0.90 },
  { id: "hcm",    cat: "Cardio",      icd: "BC43.0", name: "Hypertrophic Cardiomyopathy",  pMax: 0.004,a50: 40, aw: 18, mM: 1.25, fM: 0.80 },
  { id: "mr",     cat: "Cardio",      icd: "BB61",   name: "Mitral Regurgitation",         pMax: 0.095,a50: 75, aw: 9,  mM: 1.00, fM: 1.00 },
  { id: "pah",    cat: "Cardio",      icd: "BB01",   name: "Pulmonary Arterial Hypertension",pMax:0.005,a50: 58, aw: 14, mM: 0.55, fM: 1.45 },
  { id: "taa",    cat: "Cardio",      icd: "BD50.0", name: "Thoracic Aortic Aneurysm",     pMax: 0.016,a50: 72, aw: 9.5,mM: 1.50, fM: 0.60 },
  { id: "copd",   cat: "Pulm",        icd: "CA22",   name: "COPD (Airflow Obstruction)",   pMax: 0.22, a50: 70, aw: 10, mM: 1.15, fM: 0.90 },
  { id: "asthma", cat: "Pulm",        icd: "CA23",   name: "Asthma",                       pMax: 0.10, a50: -20, aw: 40, mM: 0.80, fM: 1.20 },
  { id: "ipf",    cat: "Pulm",        icd: "CB03.4", name: "Idiopathic Pulmonary Fibrosis",pMax: 0.012,a50: 75, aw: 8,  mM: 1.50, fM: 0.60 },
  { id: "pe",     cat: "Pulm",        icd: "BB00",   name: "Pulmonary Embolism / DVT",     pMax: 0.025,a50: 70, aw: 11, mM: 1.05, fM: 0.95 },
  { id: "osa",    cat: "Pulm",        icd: "7A41",   name: "Obstructive Sleep Apnea",      pMax: 0.22, a50: 54, aw: 12, mM: 1.50, fM: 0.65 },
  { id: "cap",    cat: "Pulm",        icd: "CA40",   name: "Community-Acquired Pneumonia", pMax: 0.030,a50: 72, aw: 12, mM: 1.15, fM: 0.90 },
  { id: "bronch", cat: "Pulm",        icd: "CA27",   name: "Bronchiectasis",               pMax: 0.012,a50: 68, aw: 11, mM: 0.80, fM: 1.20 },
  { id: "crs",    cat: "Sensory/ENT", icd: "CA0A",   name: "Chronic Rhinosinusitis",       pMax: 0.11, a50: 45, aw: 18, mM: 1.05, fM: 0.95 },
  { id: "vfnod",  cat: "Sensory/ENT", icd: "CA05",   name: "Vocal Fold Nodules / Laryngitis",pMax:0.035,a50: 42, aw: 18, mM: 0.70, fM: 1.30 },
  { id: "glauc",  cat: "Sensory/ENT", icd: "9C61.0", name: "Primary Open-Angle Glaucoma",  pMax: 0.090,a50: 74, aw: 9,  mM: 1.05, fM: 0.95 },
  { id: "dryeye", cat: "Sensory/ENT", icd: "9A78.6", name: "Dry Eye / Sjogren Keratitis",  pMax: 0.18, a50: 62, aw: 14, mM: 0.55, fM: 1.45 },
  { id: "presby", cat: "Sensory/ENT", icd: "AB51",   name: "Sensorineural Presbycusis",    pMax: 0.58, a50: 70, aw: 9.5,mM: 1.25, fM: 0.85 },
  { id: "cirr",   cat: "Liver/GI",    icd: "DB93",   name: "Liver Cirrhosis",              pMax: 0.020,a50: 62, aw: 9,  mM: 1.40, fM: 0.70 },
  { id: "masld",  cat: "Liver/GI",    icd: "DB92",   name: "MASLD (Steatotic Liver)",      pMax: 0.32, a50: 55, aw: 16, mM: 1.15, fM: 0.90 },
  { id: "gerd",   cat: "Liver/GI",    icd: "DA22",   name: "GERD (Reflux Disease)",        pMax: 0.20, a50: 50, aw: 25, mM: 1.00, fM: 1.00 },
  { id: "ibd",    cat: "Liver/GI",    icd: "DD70",   name: "Inflammatory Bowel Disease",   pMax: 0.012,a50: 26, aw: 16, mM: 0.95, fM: 1.05 },
  { id: "panc",   cat: "Liver/GI",    icd: "DC32",   name: "Chronic Pancreatitis",         pMax: 0.008,a50: 54, aw: 10, mM: 1.50, fM: 0.65 },
  { id: "chole",  cat: "Liver/GI",    icd: "DC11",   name: "Cholelithiasis / Cholecystitis",pMax:0.16, a50: 58, aw: 14, mM: 0.60, fM: 1.40 },
  { id: "celiac", cat: "Liver/GI",    icd: "DA95",   name: "Celiac Disease (Marsh 1-3)",   pMax: 0.012,a50: 32, aw: 22, mM: 0.70, fM: 1.30 },
  { id: "ckd",    cat: "Renal/Bone",  icd: "GB61",   name: "Chronic Kidney Disease",       pMax: 0.38, a50: 74, aw: 10, mM: 0.90, fM: 1.10 },
  { id: "ckdmbd", cat: "Renal/Bone",  icd: "GB61.Z", name: "CKD-Mineral & Bone Disorder",  pMax: 0.10, a50: 76, aw: 9,  mM: 0.95, fM: 1.05 },
  { id: "osteo",  cat: "Renal/Bone",  icd: "FB83.1", name: "Systemic Osteoporosis",        pMax: 0.24, a50: 72, aw: 8.5,mM: 0.35, fM: 1.65 },
  { id: "nephro", cat: "Renal/Bone",  icd: "GB70",   name: "Nephrolithiasis (Renal Stones)",pMax:0.11, a50: 52, aw: 15, mM: 1.40, fM: 0.70 },
  { id: "bph",    cat: "Renal/Bone",  icd: "GA90",   name: "Benign Prostatic Hyperplasia [M]",pMax:0.62,a50:64, aw: 10.5,mM:1.00, fM: 0.00 },
  { id: "gout",   cat: "Renal/Bone",  icd: "FA25",   name: "Gout & Hyperuricemia",         pMax: 0.095,a50: 64, aw: 11, mM: 1.65, fM: 0.45 },
  { id: "hypo",   cat: "Endo/Blood",  icd: "5A00",   name: "Hypothyroidism",               pMax: 0.08, a50: 60, aw: 18, mM: 0.40, fM: 1.60 },
  { id: "hyper",  cat: "Endo/Blood",  icd: "5A02",   name: "Hyperthyroidism",              pMax: 0.025,a50: 55, aw: 25, mM: 0.40, fM: 1.60 },
  { id: "cush",   cat: "Endo/Blood",  icd: "5A70",   name: "Cushing's Syndrome",           pMax: 0.003,a50: 45, aw: 16, mM: 0.40, fM: 1.60 },
  { id: "addis",  cat: "Endo/Blood",  icd: "5A74",   name: "Addison's Adrenal Insufficiency",pMax:0.002,a50:44, aw: 18, mM: 0.80, fM: 1.20 },
  { id: "pcos",   cat: "Endo/Blood",  icd: "5A80.1", name: "Polycystic Ovary Syndrome [F]",pMax: 0.10, a50: 22, aw: 14, mM: 0.00, fM: 1.00 },
  { id: "ida",    cat: "Endo/Blood",  icd: "3A00",   name: "Iron Deficiency Anemia",       pMax: 0.06, a50: 30, aw: 20, mM: 0.30, fM: 1.60 },
  { id: "b12",    cat: "Endo/Blood",  icd: "3A01",   name: "Vitamin B12 / Folate Anemia",  pMax: 0.055,a50: 72, aw: 11, mM: 0.95, fM: 1.05 },
  { id: "sepsis", cat: "Endo/Blood",  icd: "1G40",   name: "Systemic Sepsis (Sepsis-3)",   pMax: 0.014,a50: 76, aw: 9,  mM: 1.10, fM: 0.95 },
  { id: "stroke", cat: "Neuro/Rheum", icd: "8B11",   name: "Ischemic Stroke / TIA",        pMax: 0.09, a50: 75, aw: 8.5,mM: 1.15, fM: 0.90 },
  { id: "park",   cat: "Neuro/Rheum", icd: "8A00",   name: "Parkinson's Disease",          pMax: 0.032,a50: 78, aw: 7,  mM: 1.40, fM: 0.75 },
  { id: "alzh",   cat: "Neuro/Rheum", icd: "8A20",   name: "Alzheimer's & Dementia",       pMax: 0.26, a50: 84, aw: 6,  mM: 0.85, fM: 1.15 },
  { id: "ms",     cat: "Neuro/Rheum", icd: "8A40",   name: "Multiple Sclerosis (EDSS)",    pMax: 0.005,a50: 36, aw: 14, mM: 0.45, fM: 1.55 },
  { id: "migr",   cat: "Neuro/Rheum", icd: "8A80.1", name: "Migraine with Aura",           pMax: 0.14, a50: 28, aw: 16, mM: 0.50, fM: 1.50 },
  { id: "ra",     cat: "Neuro/Rheum", icd: "FA20",   name: "Rheumatoid Arthritis",         pMax: 0.018,a50: 56, aw: 14, mM: 0.50, fM: 1.50 },
  { id: "sle",    cat: "Neuro/Rheum", icd: "4A40",   name: "Systemic Lupus Erythematosus", pMax: 0.006,a50: 34, aw: 18, mM: 0.18, fM: 1.80 },
  { id: "psor",   cat: "Neuro/Rheum", icd: "EA90",   name: "Psoriasis Vulgaris (PASI)",    pMax: 0.032,a50: 42, aw: 20, mM: 1.05, fM: 0.95 },
];
state.conditionsCat = "All";
state.conditionsSev = {};
state.conditionsSeed = 101;
state.gwasSnps = {
  apoe4: 0, tcf7l2: 0, p921: 0, ldlr: 1, serpina1: 0, pnpla3: 0,
  col1a1: 0, f5leiden: 0, ptpn22: 0, hladq2: 0, lrrk2: 0, slc2a9: 1, hlac06: 0, muc5b: 0,
};
const GWAS_SNP_CATALOG = [
  { key: "apoe4",    gene: "APOE e4",    rs: "rs429358",   role: "Alzheimer's / CAD",   labels: ["e3/e3", "e3/e4", "e4/e4"] },
  { key: "tcf7l2",   gene: "TCF7L2",     rs: "rs7903146",  role: "Type 2 Diabetes",     labels: ["CC", "CT", "TT"] },
  { key: "p921",     gene: "9p21.3",     rs: "rs1333049",  role: "CAD / AMI / TAA",     labels: ["GG", "GC", "CC"] },
  { key: "ldlr",     gene: "LDLR",       rs: "rs6511720",  role: "LDL / CAD",           labels: ["TT", "GT", "GG"] },
  { key: "serpina1", gene: "SERPINA1",   rs: "rs28929474", role: "Alpha-1 COPD/Liver",  labels: ["MM", "MZ", "ZZ"] },
  { key: "pnpla3",   gene: "PNPLA3",     rs: "rs738409",   role: "MASLD / Cirrhosis",   labels: ["CC", "CG", "GG"] },
  { key: "col1a1",   gene: "COL1A1",     rs: "rs1800012",  role: "Osteoporosis BMD",    labels: ["GG", "GT", "TT"] },
  { key: "f5leiden", gene: "F5 Leiden",  rs: "rs6025",     role: "DVT / PE Clots",      labels: ["GG", "GA", "AA"] },
  { key: "ptpn22",   gene: "PTPN22",     rs: "rs2476601",  role: "T1DM/RA/SLE/Graves",  labels: ["GG", "GA", "AA"] },
  { key: "hladq2",   gene: "HLA-DQ2.5",  rs: "rs2187668",  role: "Celiac / Autoimmune", labels: ["CC", "CT", "TT"] },
  { key: "lrrk2",    gene: "LRRK2",      rs: "rs34637584", role: "Parkinson's G2019S",  labels: ["GG", "GA", "AA"] },
  { key: "slc2a9",   gene: "SLC2A9",     rs: "rs16890979", role: "Gout / Urate",        labels: ["TT", "CT", "CC"] },
  { key: "hlac06",   gene: "HLA-C*06",   rs: "rs10484554", role: "Psoriasis Plaques",   labels: ["CC", "CT", "TT"] },
  { key: "muc5b",    gene: "MUC5B",      rs: "rs35705950", role: "Pulm. Fibrosis IPF",  labels: ["GG", "GT", "TT"] },
];
function evalViewerGwasPrs() {
  const s = state.gwasSnps;
  const oddsProb = (p, rr) => { const o = (p / (1 - p)) * rr; return o / (1 + o); };
  const mk = (id, name, logOr, sd, baseP, condIds) => {
    const or = Math.exp(Math.max(-2.0, Math.min(3.6, logOr)));
    const z = Math.max(-3.0, Math.min(4.2, logOr / sd));
    const pct = Math.max(1, Math.min(99.9, normCdf(z) * 100));
    const life = oddsProb(baseP, or) * 100;
    return { id, name, or, z, pct, life, condIds };
  };
  const axes = [
    mk("cad",   "CAD & AMI",            0.27*s.p921 + 0.17*(s.ldlr-1) + 0.30*s.apoe4, 0.42, 0.16, ["cad", "ami"]),
    mk("t2d",   "Type 2 Diabetes",      0.34*s.tcf7l2, 0.46, 0.14, ["t2dm"]),
    mk("alz",   "Alzheimer's Dementia", s.apoe4>=2?Math.log(12):s.apoe4>=1?Math.log(3.2):0, 0.72, 0.09, ["alzh"]),
    mk("park",  "Parkinson's Disease",  s.lrrk2>=2?Math.log(14):s.lrrk2>=1?Math.log(6.5):0, 0.65, 0.018, ["park"]),
    mk("vte",   "PE / DVT Thrombosis",  s.f5leiden>=2?Math.log(32):s.f5leiden>=1?Math.log(5.5):0, 0.75, 0.045, ["pe"]),
    mk("liv",   "MASLD & Cirrhosis",    0.74*s.pnpla3 + 0.68*s.serpina1, 0.58, 0.12, ["masld", "cirr"]),
    mk("copd",  "Alpha-1 COPD",         s.serpina1>=2?Math.log(16):s.serpina1>=1?Math.log(2.2):0, 0.65, 0.08, ["copd"]),
    mk("ipf",   "Pulmonary Fibrosis",   s.muc5b>=2?Math.log(15):s.muc5b>=1?Math.log(5.0):0, 0.72, 0.008, ["ipf"]),
    mk("ost",   "Osteoporosis",         0.44*s.col1a1, 0.48, state.sexMorph>=0.5?0.10:0.24, ["osteo"]),
    mk("auto",  "Autoimmune (T1D/SLE)", 0.62*s.ptpn22 + 0.46*s.hladq2, 0.52, 0.045, ["t1dm", "sle", "hyper", "ra"]),
    mk("cel",   "Celiac (Marsh 1-3)",   s.hladq2>=2?Math.log(18):s.hladq2>=1?Math.log(6.0):-0.45, 0.78, 0.012, ["celiac"]),
    mk("pso",   "Psoriasis Vulgaris",   s.hlac06>=2?Math.log(9.0):s.hlac06>=1?Math.log(3.5):0, 0.65, 0.028, ["psor"]),
    mk("gout",  "Gout / Hyperuricemia", 0.56*(s.slc2a9-1), 0.50, state.sexMorph>=0.5?0.065:0.022, ["gout"]),
  ];
  const condOr = {};
  for (const a of axes) for (const cid of a.condIds) condOr[cid] = Math.max(condOr[cid] || 1, a.or);
  return { axes, condOr };
}

function evalViewerDiseasePanel() {
  const age = Math.max(18, Math.min(95, state.ageYears || 23));
  const male = (state.sexMorph >= 0.5);
  const S = id => Math.max(0, Math.min(1, state.conditionsSev[id] || 0));
  const sT2 = S("t2dm"), sT1 = S("t1dm"), sHtn = S("htn"), sHfr = S("hfref"), sHfp = S("hfpef");
  const sCkd = S("ckd"), sCopd = S("copd"), sAst = S("asthma"), sIpf = S("ipf");
  const sCir = S("cirr"), sMas = S("masld"), sHyp = S("hypo"), sHyr = S("hyper");
  const sIda = S("ida"), sAf = S("afib"), sCad = S("cad"), sPad = S("pad");
  const sAs = S("as"), sGerd = S("gerd"), sStr = S("stroke"), sPe = S("pe");
  const sIbd = S("ibd"), sPan = S("panc"), sSep = S("sepsis"), sB12 = S("b12");
  const sMbd = S("ckdmbd"), sOst = S("osteo"), sPk = S("park"), sAlz = S("alzh");
  const sRa = S("ra"), sOsa = S("osa");
  const sHcm = S("hcm"), sMr = S("mr"), sPah = S("pah"), sTaa = S("taa"), sAmi = S("ami");
  const sCap = S("cap"), sBrn = S("bronch"), sCrs = S("crs"), sVfn = S("vfnod");
  const sGlc = S("glauc"), sDry = S("dryeye"), sPrb = S("presby"), sCho = S("chole"), sCel = S("celiac");
  const sNep = S("nephro"), sBph = male ? S("bph") : 0, sCsh = S("cush"), sAdd = S("addis");
  const sPco = male ? 0 : S("pcos"), sSle = S("sle"), sGou = S("gout"), sMs = S("ms"), sPso = S("psor");

  let fasting = 88 + (sT2 > 0 ? (25 + 175 * sT2) : 0) + (sT1 > 0 ? (45 + 240 * sT1) : 0) + (sPan > 0 ? (12 + 78 * sPan) : 0) + 42 * sCsh - 22 * sAdd + 14 * sPco + 8 * sMas + 4 * sHyr + 38 * sSep;
  const hba1c = (1.30 * Math.max(55, fasting) - 9.0 + 46.7) / 28.7;
  let sbp = (male ? 118 : 112) + 0.30 * Math.max(0, age - 25) + (sHtn > 0 ? (16 + 60 * sHtn) : 0) + 26 * sCsh - 34 * sAdd - 22 * sAmi + 14 * sHyr + 16 * sOsa - 44 * Math.pow(sSep, 1.1) - 18 * sHfr;
  let dbp = (male ? 74 : 70) + 0.10 * Math.max(0, age - 25) + (sHtn > 0 ? (9 + 30 * sHtn) : 0) + 14 * sCsh - 18 * sAdd - 10 * sAmi - 6 * sHyr + 8 * sHyp + 10 * sOsa - 28 * Math.pow(sSep, 1.1) - 6 * sHfr;
  let hr = (male ? 65 : 68) + 40 * sHyr - 15 * sHyp + 22 * sIda + 16 * sB12 + 18 * sAf + 32 * sPe + 48 * sSep + 22 * sHfr + 24 * sAmi + 20 * sCap + 14 * sPah;
  sbp = Math.max(60, Math.min(260, sbp)); dbp = Math.max(30, Math.min(150, dbp)); hr = Math.max(35, Math.min(190, hr));

  let ef = 64.5 * (1 - 0.66 * sHfr) - 8 * sHfp - 4 * sAf - 26 * sAmi - 10 * sMr + 8 * sHcm - (sCad > 0.6 ? 14 * (sCad - 0.6) / 0.4 : 0) - (sSep > 0.6 ? 12 * (sSep - 0.6) / 0.4 : 0);
  ef = Math.max(8, Math.min(82, ef));
  const fev1Pred = 100 * (1 - 0.76 * sCopd) * (1 - 0.50 * sAst) * (1 - 0.60 * sIpf) * (1 - 0.36 * sBrn) * (1 - 0.24 * sCap);
  const fvcPred = 100 * (1 - 0.28 * sCopd) * (1 - 0.12 * sAst) * (1 - 0.68 * sIpf) * (1 - 0.20 * sBrn) * (1 - 0.22 * sCap);
  const fev1Fvc = Math.max(0.2, Math.min(1.0, 0.83 * (fev1Pred / Math.max(10, fvcPred))));
  const gold = (fev1Fvc < 0.70) ? (fev1Pred >= 80 ? 1 : fev1Pred >= 50 ? 2 : fev1Pred >= 30 ? 3 : 4) : 0;

  let surv = (1 - 0.93 * sCkd) * (1 - 0.20 * sT2) * (1 - 0.22 * sT1) * (1 - 0.14 * sHtn) * (1 - 0.10 * sT2 * sHtn) * (1 - 0.25 * sHfr - 0.10 * sHfp) * (1 - 0.58 * sSep) * (1 - 0.28 * sSle) * (1 - 0.16 * sNep) * (1 - 0.14 * sBph);
  if (sCir > 0.7) surv *= (1 - 0.55 * (sCir - 0.7) / 0.3);
  surv = Math.max(0.03, Math.min(1.0, surv));
  const scr0 = male ? 0.90 : 0.72;
  const scr = Math.min(15, scr0 / surv);
  const kap = male ? 0.9 : 0.7, alp = male ? -0.302 : -0.241, r = scr / kap;
  const egfr = Math.max(1, 142 * Math.pow(Math.min(r, 1), alp) * Math.pow(Math.max(r, 1), -1.2) * Math.pow(0.9938, age) * (male ? 1 : 1.012));
  const ckdStage = egfr >= 90 ? 1 : egfr >= 60 ? 2 : egfr >= 30 ? 3 : egfr >= 15 ? 4 : 5;

  const bili = 0.7 + (sCir > 0 ? 0.2 + 6.5 * Math.pow(sCir, 2.2) : 0) + 3.2 * sCho + 2.6 * Math.pow(sSep, 1.3);
  const alb = Math.max(10, 42 - 17 * Math.pow(sCir, 1.5) - 8 * sSep - 10 * sIbd - 8 * sCel - 5 * sPan);
  const inr = 1.0 + 1.1 * Math.pow(sCir, 1.8) + 0.9 * Math.pow(sSep, 1.3);
  const plt = Math.max(15, (male ? 230 : 260) * (1 - 0.62 * sCir) * (1 - 0.60 * sSep) * (1 - 0.28 * sB12) * (1 - 0.24 * sSle) * (1 + 0.35 * sIbd));
  const cpPts = (bili < 2 ? 1 : bili <= 3 ? 2 : 3) + (alb > 35 ? 1 : alb >= 28 ? 2 : 3) + (inr < 1.7 ? 1 : inr <= 2.3 ? 2 : 3) + (sCir < 0.55 ? 1 : sCir < 0.70 ? 2 : 3) + (sCir < 0.60 ? 1 : sCir < 0.85 ? 2 : 3);
  const cpCls = cpPts <= 6 ? "A" : cpPts <= 9 ? "B" : "C";
  const meld = Math.max(6, 3.78 * Math.log(Math.max(1, bili)) + 11.2 * Math.log(Math.max(1, inr)) + 9.57 * Math.log(Math.max(1, Math.min(4, scr))) + 6.43);

  const loss = 1 - surv;
  const hb = Math.max(4.5, Math.min(20, (male ? 15.0 : 13.5) - 6.0 * sIda - 5.6 * sB12 - 2.6 * sIbd - 2.4 * sCel - 2.0 * sRa - 2.2 * sSle - 4.5 * Math.max(0, loss - 0.6) / 0.4 + 1.5 * sOsa));
  const mcv = Math.max(58, Math.min(132, 89 - 25 * sIda - 10 * sCel + 34 * sB12 - 4 * sIbd));
  const pao2 = Math.max(30, 95 - 34 * Math.pow(sCopd, 1.4) - 38 * sIpf - 34 * Math.pow(sPe, 1.15) - 28 * Math.pow(sSep, 1.2) - 26 * sCap - 20 * sPah - 12 * sAst);
  const crp = 1.2 + 240 * Math.pow(sSep, 1.15) + 140 * sCap + 75 * sRa + 68 * sIbd + 65 * sCho + 55 * sGou + 38 * sSle + 22 * sPe;
  const lactate = 1.0 + 7.5 * Math.pow(sSep, 1.3) + 2.2 * sAmi;
  const ddimer = 220 + (sPe > 0 ? 650 + 4200 * Math.pow(sPe, 1.2) : 0) + 1800 * sSep;
  const tScore = Math.max(-5.2, -0.05 - 0.014 * Math.max(0, age - 35) - (!male && age > 50 ? 0.022 * (age - 50) : 0) - (sOst > 0 ? 1.5 + 2.6 * sOst : 0) - 1.35 * sMbd - 1.15 * sCsh - 0.70 * sCel - 0.65 * sRa - 0.55 * sHyr);
  const nihss = sStr > 0 ? Math.min(42, 2 + 34 * Math.pow(sStr, 1.15)) : 0;
  const hy = sPk <= 0 ? 0 : (sPk < 0.22 ? 1 : sPk < 0.44 ? 2 : sPk < 0.66 ? 3 : sPk < 0.86 ? 4 : 5);
  const mmse = sAlz > 0 ? Math.max(0, 28 - 24 * Math.pow(sAlz, 1.05)) : 30;
  const das28 = sRa > 0 ? 2.4 + 5.4 * sRa : 1.6;
  const ahi = sOsa > 0 ? 1.5 + 66.5 * Math.pow(sOsa, 1.15) : 1.5;

  // Stage 4.23 Multi-System Specialty Biomarkers
  const hsTnI = 4.0 + (sAmi > 0 ? 180 + 18500 * Math.pow(sAmi, 1.6) : 0) + 45 * sHcm + 32 * sPah + 28 * sPe;
  const iop = 15.0 + (sGlc > 0 ? 7.5 + 22.0 * sGlc : 0) + 2.2 * sCsh;
  const tearOsm = 296.0 + (sDry > 0 ? 14.0 + 48.0 * sDry : 0) + 0.18 * Math.max(0, age - 45);
  const hfHear = 8.0 + 0.35 * Math.max(0, age - 40) + (sPrb > 0 ? 18.0 + 54.0 * sPrb : 0);
  const uric = (male ? 5.4 : 4.4) + (sGou > 0 ? 2.6 + 5.4 * sGou : 0) + 1.8 * sCkd;
  const cortisol = Math.max(1.5, 14.0 + (sCsh > 0 ? 14.0 + 28.0 * sCsh : 0) - (sAdd > 0 ? 11.5 * sAdd : 0));
  const ipss = male ? (2.0 + 0.08 * Math.max(0, age - 45) + (sBph > 0 ? 7.0 + 24.0 * sBph : 0)) : 0;
  const edss = sMs > 0 ? Math.min(9.5, 1.0 + 7.5 * sMs) : 0;
  const pasi = sPso > 0 ? 4.0 + 44.0 * sPso : 0;
  const lundMackay = sCrs > 0 ? Math.round(4 + 20 * sCrs) : 0;
  const vocalJit = 0.45 + (sVfn > 0 ? 0.9 + 2.8 * sVfn : 0) + 0.35 * sGerd;

  const pf = pao2 / 0.21;
  const map = dbp + (sbp - dbp) / 3;
  const sofa = (pf < 100 ? 4 : pf < 200 ? 3 : pf < 300 ? 2 : pf < 400 ? 1 : 0) +
    (plt < 20 ? 4 : plt < 50 ? 3 : plt < 100 ? 2 : plt < 150 ? 1 : 0) +
    (bili >= 12 ? 4 : bili >= 6 ? 3 : bili >= 2 ? 2 : bili >= 1.2 ? 1 : 0) +
    (map < 55 || sSep > 0.8 ? 4 : map < 65 || sSep > 0.6 ? 3 : map < 70 ? 1 : 0) +
    (sSep > 0.75 || sStr > 0.75 ? 3 : sSep > 0.45 || sStr > 0.45 ? 2 : sSep > 0.2 || sStr > 0.2 ? 1 : 0) +
    (scr >= 5 ? 4 : scr >= 3.5 ? 3 : scr >= 2 ? 2 : scr >= 1.2 ? 1 : 0);

  const sHf = Math.max(sHfr, sHfp);
  const nyha = sHf < 0.2 ? 1 : sHf < 0.45 ? 2 : sHf < 0.75 ? 3 : 4;
  const hfPheno = sHf > 0 ? (ef <= 40 ? "HFrEF" : ef < 50 ? "HFmrEF" : "HFpEF") : "None";
  const bpStg = (sbp >= 180 || dbp >= 120) ? "Crisis" : (sbp >= 140 || dbp >= 90) ? "Stage 2" : (sbp >= 130 || dbp >= 80) ? "Stage 1" : sbp >= 120 ? "Elevated" : "Normal";
  const cha2 = (sHf >= 0.2 ? 1 : 0) + (sHtn >= 0.2 || sbp >= 140 ? 1 : 0) + (age >= 75 ? 2 : age >= 65 ? 1 : 0) + (hba1c >= 6.5 ? 1 : 0) + (sStr > 0 ? 2 : 0) + (sCad >= 0.2 || sPad >= 0.2 || sAmi >= 0.2 ? 1 : 0) + (!male ? 1 : 0);
  const activeCount = SYSTEMIC_CONDITIONS_CATALOG.filter(c => S(c.id) > 0.005).length;

  const edema01 = Math.min(1, Math.max(sHfr * 0.92, sHfp * 0.78, sCkd * 0.80, sCir * 0.72, sPe * 0.70));
  return {
    activeCount, age, male, fasting, hba1c, sbp, dbp, hr, ef, nyha, hfPheno, bpStg, cha2,
    fev1Pred, fev1Fvc, gold, scr, egfr, ckdStage, bili, alb, inr, plt, cpPts, cpCls, meld,
    hb, mcv, pao2, crp, lactate, ddimer, tScore, nihss, hy, mmse, das28, ahi, sofa,
    hsTnI, iop, tearOsm, hfHear, uric, cortisol, ipss, edss, pasi, lundMackay, vocalJit,
    sSle, sPso, sCsh, sAdd, edema01,
  };
}

function sampleViewerConditions() {
  state.conditionsSeed = (state.conditionsSeed * 1664525 + 1013904223) >>> 0;
  let s = state.conditionsSeed || 1;
  const rand = () => { s = (s ^ (s << 13)) >>> 0; s = (s ^ (s >>> 17)) >>> 0; s = (s ^ (s << 5)) >>> 0; return (s >>> 0) / 4294967296; };
  const age = Math.max(18, Math.min(95, state.ageYears || 23));
  const male = (state.sexMorph >= 0.5);
  state.conditionsSev = {};
  let picked = 0;
  const gwasPrs = evalViewerGwasPrs();
  for (const c of SYSTEMIC_CONDITIONS_CATALOG) {
    if (picked >= 12) break;
    let p = c.pMax / (1 + Math.exp(-(age - c.a50) / c.aw));
    p *= male ? c.mM : c.fM;
    const gOr = gwasPrs.condOr[c.id] || 1.0;
    if (gOr !== 1.0) { const od = (Math.min(0.99, Math.max(1e-5, p)) / (1 - Math.min(0.99, p))) * gOr; p = od / (1 + od); }
    if (c.id === "t2dm" && state.conditionsSev.htn) p *= 1.8;
    if (c.id === "ckd" && (state.conditionsSev.t2dm || state.conditionsSev.htn)) p *= 2.2;
    if (c.id === "ckdmbd" && !state.conditionsSev.ckd) p *= 0.05;
    if (rand() < Math.min(0.92, p)) {
      state.conditionsSev[c.id] = Math.round((0.15 + 0.85 * Math.pow(rand(), 1.4)) * 20) / 20;
      ++picked;
    }
  }
  renderConditionsTab();
}

function renderConditionsTab() {
  const el = document.getElementById("tab-conditions");
  if (!el) return;
  const p = evalViewerDiseasePanel();
  const cats = ["All", "Cardio", "Pulm", "Sensory/ENT", "Liver/GI", "Renal/Bone", "Endo/Blood", "Neuro/Rheum"];
  const catBtns = cats.map(c => `<button class="mini-btn${state.conditionsCat === c ? " active" : ""}" data-ccat="${c}" style="padding:3px 7px;font-size:10px">${c}</button>`).join("");
  const visible = SYSTEMIC_CONDITIONS_CATALOG.filter(c => state.conditionsCat === "All" || c.cat === state.conditionsCat);
  const rows = visible.map(c => {
    const v = state.conditionsSev[c.id] || 0;
    const pct = Math.round(v * 100);
    const hi = v > 0 ? "border-color:#4d8bff;background:rgba(77,139,255,0.10);" : "";
    const sexDis = (c.mM === 0 && p.male) || (c.fM === 0 && !p.male);
    return `<div style="border:1px solid #263144;border-radius:7px;padding:6px 8px;margin-bottom:5px;${hi}${sexDis ? "opacity:0.45;" : ""}">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:3px">
        <span style="font-size:11px;font-weight:600;color:#e6eefb">${c.name}</span>
        <span style="font-size:9.5px;padding:1px 5px;border-radius:4px;background:#1a2436;color:#8bb4ff;font-family:monospace">ICD-11 ${c.icd}</span>
      </div>
      <div style="display:flex;align-items:center;gap:8px">
        <input type="range" min="0" max="1" step="0.05" value="${v.toFixed(2)}" data-cid="${c.id}" ${sexDis ? "disabled" : ""} style="flex:1;accent-color:#5b9bff" />
        <strong style="min-width:34px;text-align:right;font-size:11px;color:${v > 0 ? "#ffd166" : "#7e8ea8"}">${pct}%</strong>
      </div>
    </div>`;
  }).join("");

  el.innerHTML = `
    <div class="sec-h" style="display:flex;justify-content:space-between;align-items:center">
      <span>SYSTEMIC CONDITIONS (55 ICD-11)</span>
      <span style="font-size:10.5px;color:#8bb4ff">${p.activeCount} active &middot; ${Math.round(p.age)}y ${p.male ? "M" : "F"}</span>
    </div>
    <div style="display:flex;gap:6px;margin-bottom:8px">
      <button id="cond-sample" class="mini-btn" style="flex:1;padding:5px 8px;font-weight:600">Sample Realistic Adult</button>
      <button id="cond-clear" class="mini-btn" style="padding:5px 10px">Clear All</button>
    </div>
    <div style="display:grid;grid-template-columns:1fr 1fr;gap:5px;margin-bottom:8px;font-size:10.5px">
      <div style="background:#121926;border:1px solid #232f42;border-radius:6px;padding:5px 7px">
        <div style="color:#7e8ea8;font-size:9.5px">CARDIO / TROPONIN</div>
        <div style="color:#eaf1ff;font-weight:600">${Math.round(p.sbp)}/${Math.round(p.dbp)} &middot; ${Math.round(p.hr)}bpm &middot; EF ${Math.round(p.ef)}%</div>
        <div style="color:#8bb4ff;font-size:9.5px">hs-TnI ${p.hsTnI.toFixed(0)}ng/L &middot; NYHA ${p.nyha} &middot; CHA2 ${p.cha2}</div>
      </div>
      <div style="background:#121926;border:1px solid #232f42;border-radius:6px;padding:5px 7px">
        <div style="color:#7e8ea8;font-size:9.5px">KIDNEY / LUNG / URIC</div>
        <div style="color:#eaf1ff;font-weight:600">eGFR ${p.egfr.toFixed(0)} (G${p.ckdStage}) &middot; UA ${p.uric.toFixed(1)}</div>
        <div style="color:#8bb4ff;font-size:9.5px">FEV1 ${p.fev1Pred.toFixed(0)}% &middot; GOLD ${p.gold} &middot; IPSS ${p.ipss.toFixed(0)}</div>
      </div>
      <div style="background:#121926;border:1px solid #232f42;border-radius:6px;padding:5px 7px">
        <div style="color:#7e8ea8;font-size:9.5px">SENSORY / ENT / VOICE</div>
        <div style="color:#eaf1ff;font-weight:600">IOP ${p.iop.toFixed(1)}mmHg &middot; Tear ${p.tearOsm.toFixed(0)}</div>
        <div style="color:#8bb4ff;font-size:9.5px">HF ${p.hfHear.toFixed(0)}dB &middot; LM ${p.lundMackay}/24 &middot; Jit ${p.vocalJit.toFixed(1)}%</div>
      </div>
      <div style="background:#121926;border:1px solid #232f42;border-radius:6px;padding:5px 7px">
        <div style="color:#7e8ea8;font-size:9.5px">LIVER / ENDO / NEURO / DERM</div>
        <div style="color:#eaf1ff;font-weight:600">HbA1c ${p.hba1c.toFixed(1)}% &middot; Cort ${p.cortisol.toFixed(0)} &middot; T ${p.tScore.toFixed(1)}</div>
        <div style="color:#8bb4ff;font-size:9.5px">SOFA ${p.sofa} &middot; EDSS ${p.edss.toFixed(1)} &middot; PASI ${p.pasi.toFixed(0)} &middot; MMSE ${p.mmse.toFixed(0)}</div>
      </div>
    </div>
    <div style="display:flex;flex-wrap:wrap;gap:4px;margin-bottom:8px">${catBtns}</div>
    <div style="overflow-y:auto;max-height:430px;padding-right:2px">${rows}</div>
  `;
  const cSamp = el.querySelector("#cond-sample");
  if (cSamp) cSamp.addEventListener("click", sampleViewerConditions);
  const cClr = el.querySelector("#cond-clear");
  if (cClr) cClr.addEventListener("click", () => { state.conditionsSev = {}; renderConditionsTab(); });
  el.querySelectorAll("[data-ccat]").forEach(b => b.addEventListener("click", () => {
    state.conditionsCat = b.dataset.ccat; renderConditionsTab();
  }));
  el.querySelectorAll("input[data-cid]").forEach(inp => inp.addEventListener("input", e => {
    const id = e.target.dataset.cid;
    const v = parseFloat(e.target.value);
    if (v <= 0) delete state.conditionsSev[id];
    else state.conditionsSev[id] = v;
    renderConditionsTab();
  }));
}

// Phase 6B HumanGenotype (HIrisPlex-S SNPs + Haplogroups + 12 Adult Baunatal Characters + Fitzpatrick I-VI)
const GENOTYPE_SNP_META = [
  { key: "herc2",   rs: "rs12913832", gene: "HERC2/OCA2", role: "Blue vs Brown iris", labels: ["AA (Brown)", "AG (Green/Hazel)", "GG (Blue)"] },
  { key: "slc24a5", rs: "rs1426654",  gene: "SLC24A5",    role: "Primary melanin reduction", labels: ["GG (Ancestral)", "GA (Interm.)", "AA (Light)"] },
  { key: "slc45a2", rs: "rs16891982", gene: "SLC45A2",    role: "Secondary skin/hair tone", labels: ["CC (Darker)", "CG (Med.)", "GG (Fair)"] },
  { key: "mc1r",    rs: "rs1805007",  gene: "MC1R",       role: "Pheomelanin & freckles", labels: ["CC (None)", "CT (Freckles)", "TT (Red/Fair)"] },
  { key: "irf4",    rs: "rs12203592", gene: "IRF4",       role: "Freckles & earlier graying", labels: ["CC (Later)", "CT (Mod.)", "TT (Early gray)"] },
  { key: "kitlg",   rs: "rs12821256", gene: "KITLG",      role: "Blonde hair enhancer", labels: ["TT (Darker)", "TC (Lighter)", "CC (Blonde)"] },
  { key: "edar",    rs: "rs3827760",  gene: "EDAR V370A", role: "Straight thick hair shaft", labels: ["AA (Std.)", "AG (Mixed)", "GG (Straight/Thick)"] },
  { key: "tchh",    rs: "rs11803731", gene: "TCHH",       role: "Hair wave / curl", labels: ["AA (Straight)", "AT (Wavy)", "TT (Curly)"] },
  { key: "actn3",   rs: "rs1815739",  gene: "ACTN3",      role: "Fast-twitch power fibers", labels: ["TT (Endurance)", "CT (Balanced)", "CC (Power)"] },
];

const GENOTYPE_PRESETS = [
  { id: "canonical_female_23", cat: "base", name: "Baseline Female (23y)", sex: 0, age: 23, yHap: "None (XX)", mtHap: "U5a1", anc: "N. European", ancAdj: 0.0, tan: 0.10, freckExpr: 0.14,
    snps: { herc2: 2, slc24a5: 2, slc45a2: 2, mc1r: 0, irf4: 1, kitlg: 1, edar: 0, tchh: 0, actn3: 1 } },
  { id: "lukas_weber", cat: "cast", name: "#01 Lukas Weber (22y M)", sex: 1, age: 22, yHap: "R1b-U106", mtHap: "H1a", anc: "C. European", ancAdj: 0.0, tan: 0.18, freckExpr: 0.18,
    snps: { herc2: 2, slc24a5: 2, slc45a2: 2, mc1r: 0, irf4: 1, kitlg: 2, edar: 0, tchh: 1, actn3: 1 } },
  { id: "artjom_reichert", cat: "cast", name: "#02 Artjom Reichert (22y M)", sex: 1, age: 22, yHap: "R1a-Z280", mtHap: "T2b", anc: "E. European", ancAdj: 0.0, tan: 0.22, freckExpr: 0.08,
    snps: { herc2: 2, slc24a5: 2, slc45a2: 2, mc1r: 0, irf4: 0, kitlg: 1, edar: 0, tchh: 0, actn3: 2 } },
  { id: "kemal_keller", cat: "cast", name: "#03 Kemal Keller (23y M)", sex: 1, age: 23, yHap: "J2a-M410", mtHap: "K1a", anc: "Mediterranean", ancAdj: 0.006, tan: 0.36, freckExpr: 0.02,
    snps: { herc2: 0, slc24a5: 2, slc45a2: 1, mc1r: 0, irf4: 0, kitlg: 0, edar: 0, tchh: 2, actn3: 2 } },
  { id: "marek_schaefer", cat: "cast", name: "#04 Marek Schaefer (21y M)", sex: 1, age: 21, yHap: "R1b-P312", mtHap: "J1c", anc: "C. European", ancAdj: 0.0, tan: 0.20, freckExpr: 0.14,
    snps: { herc2: 1, slc24a5: 2, slc45a2: 2, mc1r: 0, irf4: 0, kitlg: 1, edar: 0, tchh: 2, actn3: 1 } },
  { id: "anna_hartmann", cat: "cast", name: "#05 Anna Hartmann (58y F)", sex: 0, age: 58, yHap: "None (XX)", mtHap: "H3", anc: "C. European", ancAdj: 0.0, tan: 0.24, freckExpr: 0.18,
    snps: { herc2: 1, slc24a5: 2, slc45a2: 2, mc1r: 0, irf4: 1, kitlg: 1, edar: 0, tchh: 1, actn3: 1 } },
  { id: "timur_eckhardt", cat: "cast", name: "#06 Timur Eckhardt (20y M)", sex: 1, age: 20, yHap: "Q1a-M242", mtHap: "D4b", anc: "Eurasian Admix", ancAdj: -0.02, tan: 0.22, freckExpr: 0.04,
    snps: { herc2: 1, slc24a5: 1, slc45a2: 1, mc1r: 0, irf4: 0, kitlg: 0, edar: 1, tchh: 0, actn3: 1 } },
  { id: "hannah_moeller", cat: "cast", name: "#07 Hannah Moeller (22y F)", sex: 0, age: 22, yHap: "None (XX)", mtHap: "U5b2", anc: "N. European", ancAdj: 0.0, tan: 0.18, freckExpr: 0.82,
    snps: { herc2: 2, slc24a5: 2, slc45a2: 2, mc1r: 1, irf4: 1, kitlg: 2, edar: 0, tchh: 0, actn3: 1 } },
  { id: "heinrich_engelhardt", cat: "cast", name: "#08 Dr. Engelhardt (64y M)", sex: 1, age: 64, yHap: "I1-M253", mtHap: "H1c", anc: "C. European", ancAdj: 0.0, tan: 0.14, freckExpr: 0.12,
    snps: { herc2: 2, slc24a5: 2, slc45a2: 2, mc1r: 0, irf4: 2, kitlg: 1, edar: 0, tchh: 0, actn3: 1 } },
  { id: "jonas_schilling", cat: "cast", name: "#09 Jonas Schilling (23y M)", sex: 1, age: 23, yHap: "R1b-U106", mtHap: "V", anc: "N. European", ancAdj: 0.0, tan: 0.12, freckExpr: 0.16,
    snps: { herc2: 2, slc24a5: 2, slc45a2: 2, mc1r: 0, irf4: 1, kitlg: 2, edar: 0, tchh: 1, actn3: 0 } },
  { id: "maxim_walter", cat: "cast", name: "#10 Maxim Walter (21y M)", sex: 1, age: 21, yHap: "I1-Z58", mtHap: "U5a2", anc: "N. European", ancAdj: 0.0, tan: 0.36, freckExpr: 0.56,
    snps: { herc2: 2, slc24a5: 2, slc45a2: 2, mc1r: 1, irf4: 1, kitlg: 2, edar: 0, tchh: 0, actn3: 2 } },
  { id: "nico_becker", cat: "cast", name: "#11 Nico Becker (21y M)", sex: 1, age: 21, yHap: "R1b-L21", mtHap: "K2a", anc: "C. European", ancAdj: 0.0, tan: 0.26, freckExpr: 0.12,
    snps: { herc2: 2, slc24a5: 2, slc45a2: 2, mc1r: 0, irf4: 1, kitlg: 0, edar: 0, tchh: 1, actn3: 1 } },
  { id: "leon_dietrich", cat: "cast", name: "#12 Leon Dietrich (23y M)", sex: 1, age: 23, yHap: "I2a-L621", mtHap: "H5", anc: "C. European", ancAdj: 0.0, tan: 0.16, freckExpr: 0.06,
    snps: { herc2: 1, slc24a5: 2, slc45a2: 2, mc1r: 0, irf4: 0, kitlg: 0, edar: 0, tchh: 0, actn3: 1 } },
  { id: "katja_lindemann", cat: "cast", name: "S2 #01 Katja Lindemann (26y F)", sex: 0, age: 26, yHap: "None (XX)", mtHap: "H1a", anc: "C. European", ancAdj: 0.0, tan: 0.22, freckExpr: 0.10,
    snps: { herc2: 0, slc24a5: 2, slc45a2: 2, mc1r: 0, irf4: 0, kitlg: 0, edar: 0, tchh: 1, actn3: 1 } },
  { id: "hannes_vogt", cat: "cast", name: "S2 #02 Hannes Vogt (44y M)", sex: 1, age: 44, yHap: "R1b-U106", mtHap: "U5a1", anc: "C. European", ancAdj: 0.0, tan: 0.34, freckExpr: 0.18,
    snps: { herc2: 2, slc24a5: 2, slc45a2: 2, mc1r: 1, irf4: 1, kitlg: 1, edar: 0, tchh: 1, actn3: 1 } },
  { id: "malik_oeztuerk", cat: "cast", name: "S2 #03 Malik Oeztuerk (19y M)", sex: 1, age: 19, yHap: "J2a-M410", mtHap: "T2b", anc: "Mediterranean", ancAdj: 0.006, tan: 0.28, freckExpr: 0.02,
    snps: { herc2: 0, slc24a5: 2, slc45a2: 1, mc1r: 0, irf4: 0, kitlg: 0, edar: 0, tchh: 1, actn3: 1 } },
  { id: "olaf_kramer", cat: "cast", name: "S2 #04 Olaf Kramer (39y M)", sex: 1, age: 39, yHap: "I1-M253", mtHap: "H2a", anc: "N. European", ancAdj: 0.0, tan: 0.36, freckExpr: 0.08,
    snps: { herc2: 1, slc24a5: 2, slc45a2: 2, mc1r: 0, irf4: 0, kitlg: 0, edar: 0, tchh: 0, actn3: 2 } },
  { id: "sabine_sova2", cat: "cast", name: "S2 #05 Sabine Sova-2 (23y F)", sex: 0, age: 23, yHap: "None (XX)", mtHap: "K1a", anc: "N. European", ancAdj: -0.008, tan: 0.08, freckExpr: 0.88,
    snps: { herc2: 1, slc24a5: 2, slc45a2: 2, mc1r: 2, irf4: 2, kitlg: 1, edar: 0, tchh: 1, actn3: 1 } },
  { id: "jens_sova1", cat: "cast", name: "S2 #06 Jens Sova-1 (24y M)", sex: 1, age: 24, yHap: "R1b-P312", mtHap: "H1b", anc: "C. European", ancAdj: 0.0, tan: 0.18, freckExpr: 0.08,
    snps: { herc2: 1, slc24a5: 2, slc45a2: 2, mc1r: 0, irf4: 1, kitlg: 1, edar: 0, tchh: 1, actn3: 1 } },
  { id: "inga_richter", cat: "cast", name: "Z #01 Inga Richter (41y F)", sex: 0, age: 41, yHap: "None (XX)", mtHap: "H1a", anc: "N. European", ancAdj: -0.006, tan: 0.14, freckExpr: 0.08,
    snps: { herc2: 2, slc24a5: 2, slc45a2: 2, mc1r: 0, irf4: 1, kitlg: 2, edar: 0, tchh: 0, actn3: 1 } },
  { id: "viktor_kowalski", cat: "cast", name: "Z #02 Viktor Kowalski (50y M)", sex: 1, age: 50, yHap: "R1a-Z280", mtHap: "U4a", anc: "E. European", ancAdj: 0.002, tan: 0.28, freckExpr: 0.14,
    snps: { herc2: 1, slc24a5: 2, slc45a2: 2, mc1r: 0, irf4: 2, kitlg: 0, edar: 0, tchh: 1, actn3: 2 } },
  { id: "marta_vogel", cat: "cast", name: "Z #03 Marta Vogel (34y F)", sex: 0, age: 34, yHap: "None (XX)", mtHap: "J1c", anc: "C. European", ancAdj: 0.0, tan: 0.26, freckExpr: 0.22,
    snps: { herc2: 1, slc24a5: 2, slc45a2: 2, mc1r: 0, irf4: 1, kitlg: 0, edar: 0, tchh: 1, actn3: 1 } },
  { id: "damir_kovac", cat: "cast", name: "Z #04 Damir Kovac (35y M)", sex: 1, age: 35, yHap: "I2a-Din", mtHap: "H5a", anc: "Mediterranean", ancAdj: 0.012, tan: 0.34, freckExpr: 0.04,
    snps: { herc2: 0, slc24a5: 2, slc45a2: 1, mc1r: 0, irf4: 0, kitlg: 0, edar: 0, tchh: 1, actn3: 2 } },
  { id: "meilin_chen", cat: "cast", name: "Z #05 Dr. Mei-Lin Chen (36y F)", sex: 0, age: 36, yHap: "None (XX)", mtHap: "D4a", anc: "East Asian", ancAdj: 0.014, tan: 0.10, freckExpr: 0.02,
    snps: { herc2: 0, slc24a5: 1, slc45a2: 0, mc1r: 0, irf4: 0, kitlg: 0, edar: 2, tchh: 0, actn3: 1 } },
  { id: "karlheinz_brenner", cat: "cast", name: "Z #06 Karl-Heinz Brenner (67y M)", sex: 1, age: 67, yHap: "R1b-U106", mtHap: "K1a", anc: "C. European", ancAdj: 0.0, tan: 0.30, freckExpr: 0.16,
    snps: { herc2: 2, slc24a5: 2, slc45a2: 2, mc1r: 0, irf4: 2, kitlg: 0, edar: 0, tchh: 0, actn3: 1 } },
  { id: "klara_bergmann", cat: "cast", name: "Z #07 Klara Bergmann (27y F) [1910]", sex: 0, age: 27, yHap: "None (XX)", mtHap: "H3", anc: "C. European", ancAdj: -0.004, tan: 0.06, freckExpr: 0.10,
    snps: { herc2: 1, slc24a5: 2, slc45a2: 2, mc1r: 0, irf4: 0, kitlg: 0, edar: 0, tchh: 1, actn3: 0 } },
  { id: "friedrich_lichtenberg", cat: "cast", name: "Z #08 Friedrich v. Lichtenberg (46y M) [1810]", sex: 1, age: 46, yHap: "R1b-U106", mtHap: "T2b", anc: "C. European", ancAdj: -0.004, tan: 0.08, freckExpr: 0.04,
    snps: { herc2: 2, slc24a5: 2, slc45a2: 2, mc1r: 0, irf4: 2, kitlg: 0, edar: 0, tchh: 1, actn3: 0 } },
  { id: "lina_berger", cat: "cast", name: "#27 Lina Berger (24y F) - Climber", sex: 0, age: 24, yHap: "None (XX)", mtHap: "H1a", anc: "C. European", ancAdj: 0.002, tan: 0.28, freckExpr: 0.36,
    snps: { herc2: 1, slc24a5: 2, slc45a2: 2, mc1r: 1, irf4: 0, kitlg: 1, edar: 0, tchh: 1, actn3: 2 } },
  { id: "kira_neumann", cat: "cast", name: "#29 Kira Neumann (21y F) - Skater", sex: 0, age: 21, yHap: "None (XX)", mtHap: "U5a", anc: "N. European", ancAdj: 0.0, tan: 0.24, freckExpr: 0.14,
    snps: { herc2: 1, slc24a5: 2, slc45a2: 2, mc1r: 0, irf4: 0, kitlg: 1, edar: 0, tchh: 1, actn3: 2 } },
  { id: "fitz1", cat: "fitz", name: "Fitz I (Very Fair)", sex: 0, age: 24, yHap: "None (XX)", mtHap: "H1b", anc: "N. European", ancAdj: -0.01, tan: 0.05, freckExpr: 0.95,
    snps: { herc2: 2, slc24a5: 2, slc45a2: 2, mc1r: 2, irf4: 2, kitlg: 2, edar: 0, tchh: 1, actn3: 1 } },
  { id: "fitz3", cat: "fitz", name: "Fitz III (Light Olive)", sex: 0, age: 24, yHap: "None (XX)", mtHap: "J1b", anc: "Mediterranean", ancAdj: 0.006, tan: 0.26, freckExpr: 0.05,
    snps: { herc2: 1, slc24a5: 2, slc45a2: 1, mc1r: 0, irf4: 1, kitlg: 0, edar: 0, tchh: 1, actn3: 1 } },
  { id: "fitz4", cat: "fitz", name: "Fitz IV (Olive-Tan)", sex: 1, age: 24, yHap: "J2a-M410", mtHap: "M1", anc: "MENA", ancAdj: 0.006, tan: 0.32, freckExpr: 0.0,
    snps: { herc2: 0, slc24a5: 2, slc45a2: 0, mc1r: 0, irf4: 0, kitlg: 0, edar: 0, tchh: 1, actn3: 1 } },
  { id: "fitz5", cat: "fitz", name: "Fitz V (Rich Brown)", sex: 0, age: 24, yHap: "None (XX)", mtHap: "M2", anc: "South Asian", ancAdj: 0.012, tan: 0.38, freckExpr: 0.0,
    snps: { herc2: 0, slc24a5: 1, slc45a2: 0, mc1r: 0, irf4: 0, kitlg: 0, edar: 0, tchh: 1, actn3: 1 } },
  { id: "fitz6", cat: "fitz", name: "Fitz VI (Deep Ebony)", sex: 1, age: 24, yHap: "E1b1a-M2", mtHap: "L2a1", anc: "Sub-Saharan", ancAdj: 0.025, tan: 0.30, freckExpr: 0.0,
    snps: { herc2: 0, slc24a5: 0, slc45a2: 0, mc1r: 0, irf4: 0, kitlg: 0, edar: 0, tchh: 2, actn3: 2 } },
];

state.genotypePresetId = "canonical_female_23";
state.sotaSubTab = "pupil";
state.pupilPreset = "studio";
state.pupilLumLog = Math.log10(120);
state.pupilHippus = true;
state.pupilLiveLmm = 3.3;
state.pupilLiveRmm = 3.3;
state._pupilLastMs = performance.now();

// Stage 4.10/4.13/4.14/4.16 SOTA Head, Sensory & Airway Physiology Interactive Controls
state.tearPreset = "basal";
state.tearCry = 0.0;
state.earPreset = "auto";
state.nosePreset = "auto";
state.nasalCycleDeg = 45;
state.nasalAutoCycle = false;
state.nasalRhinitis = 0.0;
state.larynxState = "phonation";
state.larynxPatho = "healthy";
state._nasalCycleTimer = null;

function evalViewerLacrimalState(ageY) {
  const pr = state.tearPreset || "basal";
  const ageDrop = Math.max(0, Math.min(1, (ageY - 45) / 48));
  let schirmer = 16.5 - 5.2 * ageDrop;
  let tbut = 12.2 - 3.4 * ageDrop;
  let osm = 296 + 10 * ageDrop;
  let tmh = 265 - 55 * ageDrop;
  let cry = state.tearCry || 0;
  let streamL = false, streamR = false, label = "Basal TFOS Film";
  if (pr === "wind_reflex") { schirmer = 28; tbut = 13.5; osm = 294; tmh = 460; label = "CN V Reflex Lacrimation"; }
  else if (pr === "emotional_crying") { cry = Math.max(cry, 0.82); schirmer = 35; tbut = 14.0; osm = 292; tmh = 680; streamL = streamR = true; label = "Bilateral Emotional Overflow"; }
  else if (pr === "epiphora_l") { schirmer = 22; tbut = 11.5; osm = 298; tmh = 620; streamL = true; label = "Unilateral Left NLDO Epiphora"; }
  else if (pr === "mgd_dry") { schirmer = 12.0; tbut = 3.8; osm = 324; tmh = 165; label = "Evaporative Dry Eye (MGD)"; }
  else if (pr === "sjogren") { schirmer = 2.8; tbut = 2.6; osm = 338; tmh = 112; label = "Aqueous-Deficient (Sjogren)"; }
  if (cry > 0.05 && pr !== "mgd_dry" && pr !== "sjogren") {
    tmh = Math.min(720, tmh + cry * 420);
    schirmer = Math.min(35, schirmer + cry * 18);
    if (cry > 0.45) { streamL = streamR = true; label = "Active Cheek Tear Streams"; }
  }
  return { schirmer, tbut, osm, tmh, cry, streamL, streamR, label };
}

function evalViewerEarState(ageY, sexM) {
  const pr = state.earPreset || "auto";
  const edar = state.genotypeSnps?.edar ?? 0;
  const pid = state.genotypePresetId || "";
  const ageGer = Math.max(0, Math.min(1, (ageY - 52) / 38));
  let attach = edar >= 1 ? 0.84 : (pid === "timur_eckhardt" ? 0.88 : 0.16);
  let wetCerumen = edar >= 1 ? 0.08 : 0.92;
  let flareDeg = 17.5 + 3.0 * sexM;
  let darwin = (pid === "heinrich_engelhardt" ? 0.65 : 0.14);
  let franks = 0.08 + 0.52 * ageGer;
  let tragi = (sexM > 0.5 ? 0.12 + 0.72 * ageGer : 0.05 * ageGer);
  if (pr === "free_lobe") { attach = 0.10; wetCerumen = 0.94; flareDeg = 16.5; darwin = 0.15; }
  else if (pr === "attached_edar") { attach = 0.90; wetCerumen = 0.06; flareDeg = 18.0; darwin = 0.12; }
  else if (pr === "prominent_darwin") { attach = 0.18; flareDeg = 34.0; darwin = 0.92; }
  else if (pr === "elder_franks") { attach = 0.24; flareDeg = 20.5; darwin = 0.58; franks = 0.90; tragi = 0.85; }
  const pinnaMm = (59.5 + 4.8 * sexM + 0.22 * Math.max(0, ageY - 30));
  return { attach, wetCerumen, flareDeg, darwin, franks, tragi, pinnaMm };
}

function evalViewerNasalState(ageY, sexM) {
  const pr = state.nosePreset || "auto";
  const pid = state.genotypePresetId || "";
  const phRad = ((state.nasalCycleDeg ?? 45) * Math.PI) / 180.0;
  const rh = Math.max(0, Math.min(1, state.nasalRhinitis || 0));
  const cyc = Math.sin(phRad);
  const engL = Math.max(0.08, Math.min(0.96, 0.44 + 0.34 * cyc + 0.36 * rh));
  const engR = Math.max(0.08, Math.min(0.96, 0.44 - 0.34 * cyc + 0.36 * rh));
  const patL = Math.max(0.10, 1.0 - 0.78 * engL);
  const patR = Math.max(0.10, 1.0 - 0.78 * engR);
  const flowL = (patL / (patL + patR)) * 100.0;
  const flowR = 100.0 - flowL;
  const mcaL = 0.22 + 0.52 * patL;
  const mcaR = 0.22 + 0.52 * patR;
  const resPaS = 0.14 / Math.max(0.12, 0.5 * (patL + patR));
  let ni = 64.0 + 4.0 * sexM;
  let humpMm = 0.6;
  if (pr === "aquiline" || (pr === "auto" && (pid === "kemal_keller" || pid === "heinrich_engelhardt"))) { ni = 61.5; humpMm = 5.8; }
  else if (pr === "concave" || (pr === "auto" && pid === "hannah_moeller")) { ni = 60.8; humpMm = -1.1; }
  else if (pr === "platyrrhine" || (pr === "auto" && pid === "fitz6")) { ni = 86.5; humpMm = -1.6; }
  else if (pr === "leptorrhine") { ni = 58.2; humpMm = 1.4; }
  const tipPtosisDeg = (pr === "geriatric_ptosis") ? 14.5 : Math.max(0, (ageY - 48) * 0.28);
  const niClass = ni < 70 ? "Leptorrhine" : (ni < 85 ? "Mesorrhine" : "Platyrrhine");
  return { engL, engR, flowL, flowR, mcaL, mcaR, resPaS, ni, niClass, humpMm, tipPtosisDeg, rh };
}

function evalViewerLarynxState(ageY, sexM) {
  const st = state.larynxState || "phonation";
  const pa = state.larynxPatho || "healthy";
  const isM = sexM >= 0.5;
  const ger = Math.max(0, Math.min(1, (ageY - 62) / 30));
  const thyroidDeg = 120.0 - 30.0 * sexM;
  const baseLen = 13.4 + 5.8 * sexM;
  const ctStretch = (st === "falsetto") ? 1.19 : (st === "phonation" ? 1.04 : 1.0);
  const foldLenMm = baseLen * ctStretch;
  let abdL = 0.48, abdR = 0.48, epiTilt = 8.0;
  if (st === "inspiration") { abdL = abdR = 0.96; epiTilt = 4.0; }
  else if (st === "phonation") { abdL = abdR = 0.04; epiTilt = 14.0; }
  else if (st === "falsetto") { abdL = abdR = 0.03; epiTilt = 12.0; }
  else if (st === "whisper") { abdL = abdR = 0.24; epiTilt = 16.0; }
  else if (st === "swallow") { abdL = abdR = 0.0; epiTilt = 76.0; }
  if (pa === "rln_paralysis") abdL = Math.min(abdL, 0.14);
  const areaBase = (st === "swallow") ? 0.0 : (st === "whisper" ? 32.0 : (0.5 * (abdL + abdR) * (112.0 + 48.0 * sexM)));
  const reinke = (pa === "reinke_edema") ? 0.85 : 0.0;
  const nodules = (pa === "nodules") ? 0.88 : 0.0;
  const gerd = (pa === "gerd_laryngitis") ? 0.85 : 0.0;
  const osa = (pa === "osa_tonsils") ? 0.85 : 0.0;
  const brodsky = osa > 0.5 ? 4 : 1;
  let f0 = isM ? 116.0 : 214.0;
  if (st === "falsetto") f0 *= 1.88;
  else if (st === "whisper" || st === "breathing" || st === "inspiration" || st === "swallow") f0 = 0.0;
  if (f0 > 0) {
    f0 *= (1.0 - 0.24 * reinke) * (1.0 + (isM ? 0.10 : -0.08) * ger);
  }
  return { st, pa, thyroidDeg, foldLenMm, f0, areaMm2: areaBase, epiTilt, abdL, abdR, reinke, nodules, gerd, brodsky, ger };
}

function renderNasalCycleSvg(ns) {
  const rL = 12 + ns.engL * 24;
  const rR = 12 + ns.engR * 24;
  const colL = ns.rh > 0.35 ? "#d95b6a" : "#c96f7b";
  const colR = ns.rh > 0.35 ? "#d95b6a" : "#c96f7b";
  const airL = Math.max(1.5, (1.0 - ns.engL) * 7.0);
  const airR = Math.max(1.5, (1.0 - ns.engR) * 7.0);
  return `<svg viewBox="0 0 220 82" style="width:100%;height:76px;background:#0b111c;border:1px solid #1f2c42;border-radius:5px;display:block">
    <ellipse cx="110" cy="42" rx="92" ry="34" fill="#131c2e" stroke="#304364" stroke-width="1.2"/>
    <rect x="107" y="10" width="6" height="64" rx="2" fill="#89a8d8" opacity="0.85"/>
    <ellipse cx="${190 - rL * 0.65}" cy="52" rx="${rL}" ry="14" fill="${colL}" opacity="0.88"/>
    <ellipse cx="${188 - rL * 0.45}" cy="29" rx="${rL * 0.72}" ry="9" fill="${colL}" opacity="0.72"/>
    <ellipse cx="${30 + rR * 0.65}" cy="52" rx="${rR}" ry="14" fill="${colR}" opacity="0.88"/>
    <ellipse cx="${32 + rR * 0.45}" cy="29" rx="${rR * 0.72}" ry="9" fill="${colR}" opacity="0.72"/>
    <circle cx="${126}" cy="46" r="${airL}" fill="#4fc3ff" opacity="0.80"/>
    <circle cx="${94}" cy="46" r="${airR}" fill="#4fc3ff" opacity="0.80"/>
    <text x="16" y="15" fill="#8bb4ff" font-size="8.5" font-family="monospace">R ${Math.round(ns.flowR)}%</text>
    <text x="166" y="15" fill="#8bb4ff" font-size="8.5" font-family="monospace">L ${Math.round(ns.flowL)}%</text>
    <text x="90" y="79" fill="#7e8ea8" font-size="7.5" font-family="monospace">SEPTUM</text>
  </svg>`;
}

function renderLarynxSvg(lx) {
  const xL = 110 + 3 + lx.abdL * 32;
  const xR = 110 - 3 - lx.abdR * 32;
  const vfCol = lx.reinke > 0.5 ? "#e89aaa" : "#f4f2eb";
  const vfW = lx.reinke > 0.5 ? 7.5 : 4.2;
  const epiY = 12 + (lx.epiTilt / 76.0) * 34;
  const bowPx = lx.ger * 5.0;
  const postCol = lx.gerd > 0.5 ? "#e03846" : "#a85662";
  const nodSvg = lx.nodules > 0.5
    ? `<circle cx="${(110 + xL) * 0.36 + 110 * 0.64 - 2}" cy="38" r="3.4" fill="#fffaf0" stroke="#c88a8a" stroke-width="0.8"/>
       <circle cx="${(110 + xR) * 0.36 + 110 * 0.64 + 2}" cy="38" r="3.4" fill="#fffaf0" stroke="#c88a8a" stroke-width="0.8"/>` : "";
  return `<svg viewBox="0 0 220 92" style="width:100%;height:84px;background:#0b111c;border:1px solid #1f2c42;border-radius:5px;display:block">
    <ellipse cx="110" cy="48" rx="68" ry="38" fill="#5b2833" stroke="#8f4554" stroke-width="1.5"/>
    <polygon points="110,20 ${xL},74 ${xR},74" fill="#070a10"/>
    <path d="M 108 20 Q ${110 + (xL - 110) * 0.5 + bowPx} 46 ${xL} 72" stroke="${vfCol}" stroke-width="${vfW}" fill="none" stroke-linecap="round"/>
    <path d="M 112 20 Q ${110 + (xR - 110) * 0.5 - bowPx} 46 ${xR} 72" stroke="${vfCol}" stroke-width="${vfW}" fill="none" stroke-linecap="round"/>
    <path d="M 102 22 Q ${xL + 16} 46 ${xL + 12} 72" stroke="#b65967" stroke-width="5" fill="none" opacity="0.72"/>
    <path d="M 118 22 Q ${xR - 16} 46 ${xR - 12} 72" stroke="#b65967" stroke-width="5" fill="none" opacity="0.72"/>
    <circle cx="${xL}" cy="73" r="5" fill="#d6a0a8"/>
    <circle cx="${xR}" cy="73" r="5" fill="#d6a0a8"/>
    <ellipse cx="110" cy="76" rx="14" ry="4.5" fill="${postCol}" opacity="0.85"/>
    ${nodSvg}
    <path d="M 68 ${epiY} Q 110 ${epiY - 12 + (lx.epiTilt / 76.0) * 26} 152 ${epiY}" stroke="#e2b494" stroke-width="6" fill="none" stroke-linecap="round" opacity="0.92"/>
    <text x="10" y="14" fill="#8bb4ff" font-size="8" font-family="monospace">ANT (EPIGLOTTIS)</text>
    <text x="10" y="87" fill="#7e8ea8" font-size="7.5" font-family="monospace">POST (ARYTENOIDS)</text>
    <text x="150" y="87" fill="#d6e4ff" font-size="8" font-family="monospace">${lx.f0 > 0 ? Math.round(lx.f0) + " Hz" : "VOICELESS"}</text>
  </svg>`;
}

function evalWatsonYellottMm(lum, ageY) {
  const F = Math.max(1e-5, lum) * 3000.0;
  const x = Math.pow(F / 846.0, 0.41);
  const dSd = 7.75 - 5.75 * (x / (x + 2.0));
  const slope = Math.min(0.0, 0.021323 - 0.0095623 * dSd);
  return Math.max(1.85, Math.min(8.20, dSd + (ageY - 28.58) * slope));
}

function evalViewerPupilState(ageY, stepLive = false) {
  const pr = state.pupilPreset || "studio";
  const limbusMm = 11.40;
  let lum = Math.pow(10, state.pupilLumLog ?? 2.08);
  let symp = 0.0;
  if (pr === "studio") lum = 120;
  else if (pr === "sunlight") lum = 6000;
  else if (pr === "dim") lum = 4.5;
  else if (pr === "scotopic") lum = 0.004;
  else if (pr === "adrenaline") { lum = 65; symp = 0.92; }
  else if (pr === "horner_l") lum = 4.0;
  else if (pr === "cn3_r") lum = 140;

  const dBase = evalWatsonYellottMm(lum, ageY);
  const ageCap = Math.max(4.6, Math.min(8.25, 8.25 - 0.042 * Math.max(0, ageY - 22)));
  let tgtL = dBase + symp * Math.max(0, ageCap - dBase) * 0.74;
  let tgtR = tgtL;
  if (pr === "near") { tgtL = tgtR = Math.max(1.8, dBase - 0.75 * (1 - 0.72 * Math.max(0, Math.min(1, (ageY - 42) / 26)))); }
  else if (pr === "pinpoint") { tgtL = tgtR = Math.max(1.38, 1.58 - 0.004 * Math.max(0, ageY - 25)); }
  else if (pr === "atropine") { tgtL = tgtR = Math.max(6.2, 8.35 - 0.026 * Math.max(0, ageY - 22)); }
  else if (pr === "horner_l") { tgtL = Math.max(1.75, Math.min(2.45, dBase * 0.48)); tgtR = Math.max(4.1, Math.min(ageCap, dBase)); }
  else if (pr === "cn3_r") { tgtL = Math.max(2.2, Math.min(3.6, dBase)); tgtR = Math.max(6.0, Math.min(8.2, 7.65 - 0.02 * Math.max(0, ageY - 22))); }

  const nowMs = performance.now();
  const tSec = nowMs * 0.001;
  const hipp = (state.pupilHippus && pr !== "pinpoint" && pr !== "atropine")
    ? (0.085 * Math.sin(6.28318 * 0.45 * tSec) + 0.042 * Math.sin(6.28318 * 0.27 * tSec + 1.3)) : 0.0;
  if (stepLive) {
    const dt = Math.max(0.001, Math.min(0.15, (nowMs - (state._pupilLastMs || nowMs)) * 0.001));
    state._pupilLastMs = nowMs;
    const adv = (cur, tgt) => cur + (tgt - cur) * (1.0 - Math.exp(-dt / (tgt < cur ? 0.14 : 0.65)));
    state.pupilLiveLmm = adv(state.pupilLiveLmm ?? tgtL, tgtL + hipp);
    state.pupilLiveRmm = adv(state.pupilLiveRmm ?? tgtR, tgtR + hipp);
  }
  const dL = stepLive ? state.pupilLiveLmm : (tgtL + hipp);
  const dR = stepLive ? state.pupilLiveRmm : (tgtR + hipp);
  const rL = Math.max(0.118, Math.min(0.755, dL / limbusMm));
  const rR = Math.max(0.118, Math.min(0.755, dR / limbusMm));
  const maxR = Math.max(rL, rR);
  const compR = 0.72 / Math.max(0.18, 1.0 - maxR);
  const furrow = Math.max(0.30, Math.min(1.0, 0.30 + 0.70 * Math.max(0, Math.min(1, (compR - 0.90) / 1.45))));
  const fundus = Math.max(0, Math.min(1, (maxR - 0.46) / 0.26)) * 0.32;
  return { dL, dR, rL, rR, lum, shader: [rL, rR, furrow, fundus] };
}
state.genotypeSnps = { ...GENOTYPE_PRESETS[0].snps };
state.genotypeTan = GENOTYPE_PRESETS[0].tan;
state.genotypeFreckExpr = GENOTYPE_PRESETS[0].freckExpr;
state.genotypeAncAdj = 0.0;
state.genotypeAncLabel = "N. European";
state.genotypeYHap = "None (XX)";
state.genotypeMtHap = "U5a1";

function evalViewerGenotypeSkin(sexOverride = null) {
  const s = state.genotypeSnps;
  const age = Math.max(18, Math.min(95, state.ageYears || 23));
  const male = (sexOverride !== null) ? (sexOverride >= 0.5) : (state.sexMorph >= 0.5);
  const dis = evalViewerDiseasePanel();

  let eum = 0.400 - 0.100 * s.slc24a5 - 0.048 * s.slc45a2 - 0.013 * s.herc2 - 0.009 * s.irf4 - 0.015 * s.mc1r + (state.genotypeAncAdj || 0);
  const constEum = Math.max(0.018, Math.min(0.435, eum));
  const pheo = Math.max(0.015, Math.min(0.18, 0.028 + 0.042 * s.mc1r + 0.012 * s.irf4));
  const tanCap = Math.max(0.01, Math.min(0.135, 0.025 + 0.115 * Math.min(1, constEum / 0.18) - 0.018 * s.mc1r));
  const effEum = Math.max(0.014, Math.min(0.455, constEum + state.genotypeTan * tanCap));

  const melNorm = Math.max(0, Math.min(1, (constEum - 0.015) / 0.415));
  const ita = Math.max(-54, Math.min(67, 66.0 - 116.0 * Math.pow(melNorm, 0.86) - 4.0 * state.genotypeTan));
  const fitz = ita > 55 ? 1 : ita > 41 ? 2 : ita > 28 ? 3 : ita > 10 ? 4 : ita > -30 ? 5 : 6;
  const freckGen = Math.min(1, 0.08 + 0.28 * s.mc1r + 0.18 * s.irf4);
  const fairGate = Math.max(0, Math.min(1, 1.15 - constEum * 4.2));
  const freck = Math.max(0, Math.min(1, freckGen * fairGate * (0.28 + 0.72 * state.genotypeFreckExpr) * (0.55 + 0.45 * state.genotypeTan)));

  const ageFrac = Math.max(0, Math.min(1, (age - 22.0) / 68.0));
  const sebum = Math.max(0.10, Math.min(0.88, (male ? 0.58 : 0.44) * (1.0 - 0.55 * ageFrac)));
  const elastosis = Math.max(0, Math.min(1, 0.009 * Math.max(0, age - 25) + 0.08 * state.genotypeTan));

  // Live clinical coupling from 30-condition SystemicDiseaseEngine!
  const hbRef = male ? 14.8 : 13.2;
  const hbRatio = Math.max(0.25, Math.min(1.35, dis.hb / hbRef));
  const jaund = Math.max(0, Math.min(1, (dis.bili - 1.8) / 8.5));
  const spo2 = Math.max(65, Math.min(99, 100 / (1 + Math.pow(27 / Math.max(20, dis.pao2), 2.7))));
  const cyano = Math.max(0, Math.min(1, (91.5 - spo2) / 16.5));
  const flush = Math.max(0, Math.min(1, (dis.crp - 15) / 160));
  const hbVis = Math.max(0.10, Math.min(1.0, (male ? 0.44 : 0.39) * hbRatio * (1.0 + 0.55 * flush)));

  const irisM = Math.max(0.025, Math.min(0.96, 0.82 - 0.36 * s.herc2 - 0.03 * s.irf4 - 0.025 * s.slc45a2));
  const irisLabel = irisM < 0.14 ? (s.irf4 >= 1 ? "Blue" : "Grey-Blue") : irisM < 0.30 ? "Green" : irisM < 0.48 ? "Hazel" : irisM < 0.64 ? "Light Brown" : "Dark Brown";
  const irisHex = irisM < 0.14 ? (s.irf4 >= 1 ? "#3b82d6" : "#6c8ea8") : irisM < 0.30 ? "#4c8b62" : irisM < 0.48 ? "#887c3e" : irisM < 0.64 ? "#855228" : "#3f2414";
  const irisLin = irisM < 0.14 ? (s.irf4 >= 1 ? [0.14, 0.42, 0.72] : [0.24, 0.38, 0.48])
                : irisM < 0.30 ? [0.14, 0.36, 0.22]
                : irisM < 0.48 ? [0.34, 0.30, 0.12]
                : irisM < 0.64 ? [0.32, 0.15, 0.05]
                : [0.10, 0.045, 0.020];
  const browScar = state.genotypePresetId === "maxim_walter" ? 0.85 : 0.0;
  const burnScar = state.genotypePresetId === "nico_becker" ? 0.75 : 0.0;
  const pState = evalViewerPupilState(age, false);
  const pupilR = 0.5 * (pState.rL + pState.rR);
  const grayMid = 54.5 - 4.5 * s.irf4;
  const grayFrac = Math.max(0, Math.min(1, (1 / (1 + Math.exp(-(age - grayMid) / 7.2))) * (age < 26 ? 0.12 : 1.0)));
  const grayPct = Math.round(grayFrac * 100);
  const curlLbl = s.edar >= 1 ? (s.edar === 2 ? "1A Straight/Coarse" : "1B Straight") : (s.tchh === 0 ? "1B Straight" : s.tchh === 1 ? "2A-2B Wavy" : "2C-3A Curly");
  const shaftUm = Math.round(68 + 15.5 * s.edar - 3 * s.kitlg);

  const hEum = Math.max(0.05, Math.min(0.97, 0.88 - 0.21 * s.kitlg - 0.12 * s.slc45a2 - 0.09 * s.herc2 - 0.14 * s.mc1r));
  const hPhe = Math.max(0.02, Math.min(0.92, 0.06 + 0.22 * s.mc1r + 0.08 * s.kitlg));
  const hrLin = Math.max(0.010, Math.min(0.56, 0.46 * Math.exp(-3.40 * hEum - 0.35 * hPhe)));
  const hgLin = Math.max(0.008, Math.min(0.46, 0.36 * Math.exp(-4.35 * hEum - 1.40 * hPhe)));
  const hbLin = Math.max(0.005, Math.min(0.34, 0.24 * Math.exp(-5.60 * hEum - 3.10 * hPhe)));
  const hairRough = s.edar >= 2 ? 0.22 : (s.edar >= 1 || s.tchh === 0) ? 0.26 : (s.tchh === 1 ? 0.30 : 0.36);

  const rLin = 0.87 * Math.exp(-3.45 * effEum - 0.55 * pheo - 0.10 * hbVis);
  const gLin = 0.73 * Math.exp(-5.15 * effEum - 1.45 * pheo - 0.34 * hbVis);
  const bLin = 0.66 * Math.exp(-6.95 * effEum - 2.65 * pheo - 0.42 * hbVis);
  const toHex = c => Math.max(0, Math.min(255, Math.round(Math.pow(Math.max(0, Math.min(1, c)), 1 / 2.2) * 255))).toString(16).padStart(2, "0");
  const skinHex = `#${toHex(rLin)}${toHex(gLin)}${toHex(bLin)}`;

  return {
    age, male, fitz, ita, constEum, effEum, pheo, freck, sebum, elastosis, hbVis, jaund, cyano, flush,
    irisLabel, irisHex, grayPct, curlLbl, shaftUm, skinHex,
    pigment: [effEum, pheo, hbVis, jaund],
    surface: [freck, sebum, cyano, elastosis],
    flags: [male ? 1.0 : 0.0, 0.0, flush, 1.0],
    irisColor: [irisLin[0], irisLin[1], irisLin[2], irisM],
    irisParams: [pupilR, 0.78 - 0.18 * ageFrac, Math.max(0.10, Math.min(0.78, 0.18 + 0.55 * (1.0 - Math.abs(irisM - 0.35) * 2.0))), 0.88],
    pupilState: pState.shader,
    pupilReadout: pState,
    faceMarks: [browScar, burnScar, Math.max(0.0, Math.min(1.0, (age - 24) / 56)), 0.0],
    hairColor: [hrLin, hgLin, hbLin, hEum],
    hairParams: [hPhe, grayFrac, hairRough, 3.6],
    diseaseSkin: [dis.sPso || 0, dis.sCsh || 0, dis.sAdd || 0, dis.edema01 || 0],
    diseaseFace: [dis.sSle || 0, dis.sCsh || 0, dis.sAdd || 0, 0.0],
  };
}

function applyGenotypePreset(id) {
  const p = GENOTYPE_PRESETS.find(x => x.id === id);
  if (!p) return;
  state.genotypePresetId = p.id;
  state.genotypeSnps = { ...p.snps };
  state.genotypeTan = p.tan;
  state.genotypeFreckExpr = p.freckExpr;
  state.genotypeAncAdj = p.ancAdj;
  state.genotypeAncLabel = p.anc;
  state.genotypeYHap = p.yHap;
  state.genotypeMtHap = p.mtHap;

  state.ageYears = p.age;
  const ageSl = (typeof document !== "undefined") ? document.getElementById("age-slider") : null;
  const ageVal = (typeof document !== "undefined") ? document.getElementById("age-val") : null;
  if (ageSl) ageSl.value = String(p.age);
  if (ageVal) ageVal.textContent = `${p.age} y`;

  state.sexMode = p.sex ? "male" : "female";
  state.sexMorph = p.sex ? 1.0 : 0.0;
  const sexSl = (typeof document !== "undefined") ? document.getElementById("sex-slider") : null;
  const sexVal = (typeof document !== "undefined") ? document.getElementById("sex-val") : null;
  if (sexSl) sexSl.value = state.sexMorph.toFixed(1);
  if (sexVal) sexVal.textContent = p.sex ? "100% M" : "0% F";
  if (typeof document !== "undefined") {
    document.querySelectorAll("#sex-toggle button").forEach(b => b.classList.toggle("active", b.dataset.sex === state.sexMode));
  }
  state._lastCmpSig = "";
  renderGenotypeTab();
  if (typeof notifySubjectParamsChanged === "function") notifySubjectParamsChanged();
  else {
    if (state.activeTab === "conditions") renderConditionsTab();
    if (state.activeTab === "stats") renderStatsTab();
    if (state.activeTab === "patho" && typeof renderPathologyTab === "function") renderPathologyTab();
    if (state.activeTab === "loads" && typeof renderLoadsTab === "function") renderLoadsTab();
  }
}

function renderGenotypeTab() {
  const el = document.getElementById("tab-genotype");
  if (!el) return;
  const g = evalViewerGenotypeSkin();
  const castBtns = GENOTYPE_PRESETS.filter(p => p.cat === "cast").map(p =>
    `<button class="mini-btn${state.genotypePresetId === p.id ? " active" : ""}" data-gp="${p.id}" style="text-align:left;padding:4px 6px;font-size:10.5px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis">${p.name}</button>`
  ).join("");
  const fitzBtns = GENOTYPE_PRESETS.filter(p => p.cat !== "cast").map(p =>
    `<button class="mini-btn${state.genotypePresetId === p.id ? " active" : ""}" data-gp="${p.id}" style="padding:3px 6px;font-size:10px">${p.name}</button>`
  ).join("");
  const snpRows = GENOTYPE_SNP_META.map(m => {
    const val = state.genotypeSnps[m.key] ?? 0;
    const btns = [0, 1, 2].map(d =>
      `<button class="mini-btn${val === d ? " active" : ""}" data-snp="${m.key}" data-dos="${d}" style="flex:1;padding:2px 4px;font-size:10px">${m.labels[d]}</button>`
    ).join("");
    return `<div style="border:1px solid #263144;border-radius:6px;padding:5px 7px;margin-bottom:5px">
      <div style="display:flex;justify-content:space-between;font-size:10.5px;margin-bottom:3px">
        <strong style="color:#e6eefb">${m.gene} <span style="color:#7e8ea8;font-family:monospace">${m.rs}</span></strong>
        <span style="color:#8bb4ff">${m.role}</span>
      </div>
      <div style="display:flex;gap:4px">${btns}</div>
    </div>`;
  }).join("");

    const sTab = state.sotaSubTab || "pupil";
    const sotaTabsHtml = [
      ["pupil", "Pupil"],
      ["tears", "Tears"],
      ["ear", "Ear"],
      ["nose", "Nose"],
      ["larynx", "Larynx"],
      ["gwas", "GWAS PRS"],
    ].map(([k, lbl]) =>
      `<button class="mini-btn${sTab === k ? " active" : ""}" data-sota-sub="${k}" style="flex:1;padding:3px 2px;font-size:9.5px">${lbl}</button>`
    ).join("");

    let sotaBodyHtml = "";
    if (sTab === "pupil") {
      sotaBodyHtml = `
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px">
          <strong style="color:#8bb4ff;font-size:10px">PUPIL &amp; IRIS BIOMECHANICS (STAGE 4.11)</strong>
          <span style="color:#d6e4ff;font-family:monospace;font-size:10px">L:${g.pupilReadout.dL.toFixed(1)}mm R:${g.pupilReadout.dR.toFixed(1)}mm</span>
        </div>
        <div style="display:flex;gap:5px;align-items:center;margin-bottom:5px">
          <select id="gt-pupil-preset" style="flex:1;background:#182234;color:#e6eefb;border:1px solid #2d3c56;border-radius:4px;padding:3px 5px;font-size:10.5px">
            <option value="studio"${state.pupilPreset==="studio"?" selected":""}>Studio Photopic (120 cd/m2)</option>
            <option value="sunlight"${state.pupilPreset==="sunlight"?" selected":""}>Bright Sunlight (6000 cd/m2)</option>
            <option value="dim"${state.pupilPreset==="dim"?" selected":""}>Dim Evening (4.5 cd/m2)</option>
            <option value="scotopic"${state.pupilPreset==="scotopic"?" selected":""}>Dark Scotopic (0.004 cd/m2)</option>
            <option value="adrenaline"${state.pupilPreset==="adrenaline"?" selected":""}>Adrenaline Sympathetic Surge</option>
            <option value="near"${state.pupilPreset==="near"?" selected":""}>Near Accommodation (0.28 m)</option>
            <option value="pinpoint"${state.pupilPreset==="pinpoint"?" selected":""}>Opioid Pinpoint Miosis (1.6 mm)</option>
            <option value="atropine"${state.pupilPreset==="atropine"?" selected":""}>Atropine Mydriasis (8.3 mm)</option>
            <option value="horner_l"${state.pupilPreset==="horner_l"?" selected":""}>Horner Anisocoria (L Miotic)</option>
            <option value="cn3_r"${state.pupilPreset==="cn3_r"?" selected":""}>CN III Palsy (R Blown Pupil)</option>
            <option value="custom"${state.pupilPreset==="custom"?" selected":""}>Custom Luminance Slider</option>
          </select>
          <button id="gt-pupil-hippus" class="mini-btn${state.pupilHippus?" active":""}" style="padding:3px 6px;font-size:10px">Hippus</button>
        </div>
        <label style="display:flex;flex-direction:column;gap:2px;color:#b8c7e0;font-size:10.5px">Ambient Luminance (${g.pupilReadout.lum < 1 ? g.pupilReadout.lum.toFixed(3) : Math.round(g.pupilReadout.lum)} cd/m&sup2;)
          <input id="gt-pupil-lum" type="range" min="-2.4" max="3.8" step="0.05" value="${(state.pupilLumLog ?? 2.08).toFixed(2)}" />
        </label>`;
    } else if (sTab === "tears") {
      const ts = evalViewerLacrimalState(state.ageYears);
      sotaBodyHtml = `
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px">
          <strong style="color:#8bb4ff;font-size:10px">LACRIMAL &amp; TFOS DEWS II (STAGE 4.10)</strong>
          <span style="color:#8de4ff;font-family:monospace;font-size:10px">TMH ${Math.round(ts.tmh)} um</span>
        </div>
        <select id="gt-tear-preset" style="width:100%;background:#182234;color:#e6eefb;border:1px solid #2d3c56;border-radius:4px;padding:3px 5px;font-size:10.5px;margin-bottom:5px">
          <option value="basal"${state.tearPreset==="basal"?" selected":""}>Basal Healthy Tear Film</option>
          <option value="wind_reflex"${state.tearPreset==="wind_reflex"?" selected":""}>Wind / Cold CN V Reflex</option>
          <option value="emotional_crying"${state.tearPreset==="emotional_crying"?" selected":""}>Emotional Crying (Cheek Streams)</option>
          <option value="epiphora_l"${state.tearPreset==="epiphora_l"?" selected":""}>Unilateral Epiphora (Left NLDO)</option>
          <option value="mgd_dry"${state.tearPreset==="mgd_dry"?" selected":""}>Evaporative Dry Eye (MGD)</option>
          <option value="sjogren"${state.tearPreset==="sjogren"?" selected":""}>Aqueous-Deficient (Sjogren)</option>
        </select>
        <label style="display:flex;flex-direction:column;gap:2px;color:#b8c7e0;font-size:10px;margin-bottom:5px">Emotional Tear Drive (${Math.round((state.tearCry||0)*100)}%)
          <input id="gt-tear-cry" type="range" min="0" max="1" step="0.05" value="${(state.tearCry||0).toFixed(2)}" />
        </label>
        <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:4px;font-family:monospace;font-size:9.5px;color:#d6e4ff">
          <div style="background:#141e30;padding:3px 5px;border-radius:4px">Schirmer: ${ts.schirmer.toFixed(1)}mm</div>
          <div style="background:#141e30;padding:3px 5px;border-radius:4px">TBUT: ${ts.tbut.toFixed(1)}s</div>
          <div style="background:#141e30;padding:3px 5px;border-radius:4px">${Math.round(ts.osm)} mOsm</div>
        </div>
        <div style="margin-top:4px;font-size:10px;color:#93c5fd">${ts.label} &middot; Overflow: L=${ts.streamL?"Yes":"No"} / R=${ts.streamR?"Yes":"No"}</div>`;
    } else if (sTab === "ear") {
      const es = evalViewerEarState(state.ageYears, state.sexMorph);
      sotaBodyHtml = `
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px">
          <strong style="color:#8bb4ff;font-size:10px">EXTERNAL EAR GWAS (STAGE 4.13)</strong>
          <span style="color:#d6e4ff;font-family:monospace;font-size:10px">${es.pinnaMm.toFixed(1)}mm &middot; ${es.flareDeg.toFixed(0)}&deg;</span>
        </div>
        <select id="gt-ear-preset" style="width:100%;background:#182234;color:#e6eefb;border:1px solid #2d3c56;border-radius:4px;padding:3px 5px;font-size:10.5px;margin-bottom:5px">
          <option value="auto"${state.earPreset==="auto"?" selected":""}>Auto From Character Genotype</option>
          <option value="free_lobe"${state.earPreset==="free_lobe"?" selected":""}>Free Pendulous Lobe (European)</option>
          <option value="attached_edar"${state.earPreset==="attached_edar"?" selected":""}>Attached Lobe + Dry Cerumen (EDAR/ABCC11)</option>
          <option value="prominent_darwin"${state.earPreset==="prominent_darwin"?" selected":""}>Prominent Flare + Darwin's Tubercle</option>
          <option value="elder_franks"${state.earPreset==="elder_franks"?" selected":""}>Elder Silver Tragi + Frank's Sign</option>
        </select>
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:4px;font-family:monospace;font-size:9.5px;color:#d6e4ff">
          <div style="background:#141e30;padding:3px 5px;border-radius:4px">Lobe Attach: ${Math.round(es.attach*100)}%</div>
          <div style="background:#141e30;padding:3px 5px;border-radius:4px">Darwin Tub: ${Math.round(es.darwin*100)}%</div>
          <div style="background:#141e30;padding:3px 5px;border-radius:4px">Frank's CAD: ${Math.round(es.franks*100)}%</div>
          <div style="background:#141e30;padding:3px 5px;border-radius:4px">Tragi Hair: ${Math.round(es.tragi*100)}%</div>
        </div>
        <div style="margin-top:4px;font-size:10px;color:#93c5fd">ABCC11 Cerumen: ${es.wetCerumen > 0.5 ? "Wet Honey-Brown (G/A)" : "Dry Flaky Grey (A/A)"}</div>`;
    } else if (sTab === "nose") {
      const ns = evalViewerNasalState(state.ageYears, state.sexMorph);
      sotaBodyHtml = `
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px">
          <strong style="color:#8bb4ff;font-size:10px">NOSE &amp; ECCLES NASAL CYCLE (STAGE 4.14)</strong>
          <span style="color:#d6e4ff;font-family:monospace;font-size:10px">NI ${ns.ni.toFixed(0)}% (${ns.niClass})</span>
        </div>
        <div style="display:flex;gap:4px;margin-bottom:5px">
          <select id="gt-nose-preset" style="flex:1;background:#182234;color:#e6eefb;border:1px solid #2d3c56;border-radius:4px;padding:3px 5px;font-size:10px">
            <option value="auto"${state.nosePreset==="auto"?" selected":""}>Auto GWAS Nose</option>
            <option value="aquiline"${state.nosePreset==="aquiline"?" selected":""}>Aquiline Dorsal Hump</option>
            <option value="concave"${state.nosePreset==="concave"?" selected":""}>Concave Delicate Bridge</option>
            <option value="platyrrhine"${state.nosePreset==="platyrrhine"?" selected":""}>Platyrrhine Broad Alae</option>
            <option value="leptorrhine"${state.nosePreset==="leptorrhine"?" selected":""}>Leptorrhine Narrow</option>
            <option value="geriatric_ptosis"${state.nosePreset==="geriatric_ptosis"?" selected":""}>Geriatric Tip Ptosis</option>
          </select>
          <button id="gt-nose-auto" class="mini-btn${state.nasalAutoCycle?" active":""}" style="padding:3px 6px;font-size:10px">Auto 4h</button>
        </div>
        <div id="gt-nose-svg">${renderNasalCycleSvg(ns)}</div>
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;margin-top:5px;font-size:10px">
          <label style="display:flex;flex-direction:column;gap:1px;color:#b8c7e0">Cycle Phase (${Math.round(state.nasalCycleDeg)}&deg;)
            <input id="gt-nose-phase" type="range" min="0" max="360" step="5" value="${Math.round(state.nasalCycleDeg)}" />
          </label>
          <label style="display:flex;flex-direction:column;gap:1px;color:#b8c7e0">Rhinitis (${Math.round(ns.rh*100)}%)
            <input id="gt-nose-rhin" type="range" min="0" max="1" step="0.05" value="${ns.rh.toFixed(2)}" />
          </label>
        </div>
        <div id="gt-nose-tel" style="margin-top:4px;font-family:monospace;font-size:9.5px;color:#93c5fd">MCA L:${ns.mcaL.toFixed(2)} R:${ns.mcaR.toFixed(2)}cm2 &middot; R:${ns.resPaS.toFixed(2)} Pa&middot;s/cm3 &middot; Ptosis:${ns.tipPtosisDeg.toFixed(0)}&deg;</div>`;
    } else if (sTab === "gwas") {
      const prs = evalViewerGwasPrs();
      const bars = prs.axes.map(a => {
        const col = a.or >= 4.0 ? "#f87171" : (a.or >= 1.8 ? "#fbbf24" : "#38bdf8");
        const w = Math.max(6, Math.min(100, a.pct));
        return `<div style="margin-bottom:3px">
          <div style="display:flex;justify-content:space-between;font-size:9.5px;color:#d6e4ff">
            <span>${a.name}</span>
            <span style="font-family:monospace;color:${col}">OR ${a.or.toFixed(1)}x &middot; P${Math.round(a.pct)} &middot; ${a.life.toFixed(1)}%</span>
          </div>
          <div style="height:4px;background:#1a2538;border-radius:2px;overflow:hidden"><div style="width:${w.toFixed(0)}%;height:100%;background:${col}"></div></div>
        </div>`;
      }).join("");
      const gRows = GWAS_SNP_CATALOG.map(m => {
        const val = state.gwasSnps[m.key] ?? 0;
        const b3 = [0, 1, 2].map(d => `<button class="mini-btn${val===d?" active":""}" data-gsnp="${m.key}" data-gdos="${d}" style="flex:1;padding:1.5px 3px;font-size:9.5px">${m.labels[d]}</button>`).join("");
        return `<div style="display:grid;grid-template-columns:1fr 98px;align-items:center;gap:4px;margin-bottom:3px;font-size:9.5px">
          <span style="color:#d6e4ff;overflow:hidden;text-overflow:ellipsis;white-space:nowrap"><b>${m.gene}</b> <span style="color:#7e8ea8">${m.role}</span></span>
          <div style="display:flex;gap:2px">${b3}</div>
        </div>`;
      }).join("");
      sotaBodyHtml = `
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px">
          <strong style="color:#8bb4ff;font-size:10px">GWAS POLYGENIC RISK SCORES (STAGE 4.30)</strong>
          <span style="color:#93c5fd;font-family:monospace;font-size:9.5px">14 Clinical SNPs</span>
        </div>
        <div style="display:flex;gap:4px;margin-bottom:5px">
          <select id="gt-gwas-preset" style="flex:1;background:#182234;color:#e6eefb;border:1px solid #2d3c56;border-radius:4px;padding:3px 4px;font-size:10px">
            <option value="">-- Select GWAS Risk Archetype --</option>
            <option value="low_risk">Low-Risk Baseline (All Neutral)</option>
            <option value="apoe4_hom">APOE e4/e4 + 9p21 (Alzheimer's/CAD)</option>
            <option value="metabolic">TCF7L2 + PNPLA3 (T2DM / MASLD)</option>
            <option value="autoimmune">PTPN22 + HLA-DQ2 + HLA-C*06 (SLE/Psor/Celiac)</option>
            <option value="pulmonary">MUC5B + SERPINA1 Pi*ZZ (IPF / COPD)</option>
            <option value="thrombotic">Factor V Leiden Hom (DVT / PE 32x)</option>
            <option value="parkinsons">LRRK2 G2019S (Parkinson's 14x)</option>
          </select>
          <button id="gt-gwas-apply" class="mini-btn active" style="padding:3px 6px;font-size:9.5px">Apply to Body</button>
        </div>
        <div style="max-height:112px;overflow-y:auto;padding-right:2px;margin-bottom:6px">${bars}</div>
        <div style="max-height:125px;overflow-y:auto;padding-right:2px;border-top:1px solid #1e2d42;padding-top:4px">${gRows}</div>`;
    } else {
      const lx = evalViewerLarynxState(state.ageYears, state.sexMorph);
      sotaBodyHtml = `
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px">
          <strong style="color:#8bb4ff;font-size:10px">PHARYNX, LARYNX &amp; GLOTTIS (STAGE 4.16)</strong>
          <span style="color:#d6e4ff;font-family:monospace;font-size:10px">${lx.thyroidDeg.toFixed(0)}&deg; Arch &middot; ${lx.foldLenMm.toFixed(1)}mm</span>
        </div>
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:4px;margin-bottom:5px">
          <select id="gt-larynx-state" style="background:#182234;color:#e6eefb;border:1px solid #2d3c56;border-radius:4px;padding:3px 4px;font-size:10px">
            <option value="breathing"${state.larynxState==="breathing"?" selected":""}>Quiet Breathing</option>
            <option value="inspiration"${state.larynxState==="inspiration"?" selected":""}>Deep Inspiration</option>
            <option value="phonation"${state.larynxState==="phonation"?" selected":""}>Modal Phonation</option>
            <option value="falsetto"${state.larynxState==="falsetto"?" selected":""}>Falsetto High Pitch</option>
            <option value="whisper"${state.larynxState==="whisper"?" selected":""}>Whisper (Post. Chink)</option>
            <option value="swallow"${state.larynxState==="swallow"?" selected":""}>Swallowing Airway Seal</option>
          </select>
          <select id="gt-larynx-patho" style="background:#182234;color:#e6eefb;border:1px solid #2d3c56;border-radius:4px;padding:3px 4px;font-size:10px">
            <option value="healthy"${state.larynxPatho==="healthy"?" selected":""}>Healthy Larynx</option>
            <option value="nodules"${state.larynxPatho==="nodules"?" selected":""}>Singer's Vocal Nodules</option>
            <option value="reinke_edema"${state.larynxPatho==="reinke_edema"?" selected":""}>Reinke's Edema (COPD)</option>
            <option value="gerd_laryngitis"${state.larynxPatho==="gerd_laryngitis"?" selected":""}>GERD Laryngitis</option>
            <option value="rln_paralysis"${state.larynxPatho==="rln_paralysis"?" selected":""}>Left RLN Paralysis</option>
            <option value="osa_tonsils"${state.larynxPatho==="osa_tonsils"?" selected":""}>OSA Tonsils (Brodsky 4)</option>
          </select>
        </div>
        ${renderLarynxSvg(lx)}
        <div style="margin-top:4px;font-family:monospace;font-size:9.5px;color:#93c5fd">Area:${lx.areaMm2.toFixed(0)}mm2 &middot; Epiglottis:${lx.epiTilt.toFixed(0)}&deg; &middot; Brodsky G${lx.brodsky} &middot; F0:${lx.f0 > 0 ? Math.round(lx.f0) + "Hz" : "--"}</div>`;
    }

    el.innerHTML = `
    <div class="sec-h" style="display:flex;justify-content:space-between;align-items:center">
      <span>GENOTYPE &amp; BIOLOGICAL SKIN (PHASE 6B)</span>
      <span style="font-size:10px;color:#8bb4ff">HIrisPlex-S</span>
    </div>
    <button id="gt-toggle-skin" class="mini-btn${state.showSkin ? " active" : ""}" style="width:100%;padding:6px 8px;margin-bottom:8px;font-weight:600">
      ${state.showSkin ? "Hide Biological Skin Layer (Active)" : "Show Biological Skin Layer (Off by Default)"}
    </button>
    <div style="display:grid;grid-template-columns:1fr 1fr;gap:5px;margin-bottom:8px;font-size:11px">
      <div style="background:#121926;border:1px solid #232f42;border-radius:6px;padding:5px 7px">
        <div style="color:#7e8ea8;font-size:10px">SKIN OPTICS &amp; PHOTOTYPE</div>
        <div style="display:flex;align-items:center;gap:6px;margin-top:2px">
          <span style="display:inline-block;width:14px;height:14px;border-radius:3px;border:1px solid #445;background:${g.skinHex}"></span>
          <strong style="color:#eaf1ff">Fitzpatrick ${["","I","II","III","IV","V","VI"][g.fitz]} &middot; ITA ${g.ita.toFixed(0)}&deg;</strong>
        </div>
        <div style="color:#8bb4ff;font-size:10px">Mel ${(g.effEum*100).toFixed(1)}% &middot; Freck ${Math.round(g.freck*100)}% &middot; Seb ${Math.round(g.sebum*100)}%</div>
      </div>
      <div style="background:#121926;border:1px solid #232f42;border-radius:6px;padding:5px 7px">
        <div style="color:#7e8ea8;font-size:10px">IRIS / HAIR / HAPLOGROUPS</div>
        <div style="display:flex;align-items:center;gap:6px;margin-top:2px">
          <span style="display:inline-block;width:12px;height:12px;border-radius:50%;border:1px solid #445;background:${g.irisHex}"></span>
          <strong style="color:#eaf1ff">${g.irisLabel} &middot; Gray ${g.grayPct}%</strong>
        </div>
        <div style="color:#8bb4ff;font-size:10px">${g.curlLbl} (${g.shaftUm} um) &middot; Y:${state.genotypeYHap} / mt:${state.genotypeMtHap}</div>
      </div>
    </div>
    <div style="font-size:10.5px;color:#8bb4ff;margin-bottom:4px;font-weight:600">12 Adult Baunatal Key Characters (20-64y):</div>
    <div style="display:grid;grid-template-columns:1fr 1fr;gap:4px;margin-bottom:8px">${castBtns}</div>
    <div style="font-size:10.5px;color:#8bb4ff;margin-bottom:4px;font-weight:600">Fitzpatrick I-VI &amp; Baseline Benchmarks:</div>
    <div style="display:flex;flex-wrap:wrap;gap:4px;margin-bottom:8px">${fitzBtns}</div>
    <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-bottom:8px;font-size:11px">
      <label style="display:flex;flex-direction:column;gap:2px;color:#b8c7e0">UV Tan (${Math.round(state.genotypeTan*100)}%)
        <input id="gt-tan" type="range" min="0" max="1" step="0.02" value="${state.genotypeTan.toFixed(2)}" />
      </label>
      <label style="display:flex;flex-direction:column;gap:2px;color:#b8c7e0">Freckles (${Math.round(state.genotypeFreckExpr*100)}%)
        <input id="gt-freck" type="range" min="0" max="1" step="0.02" value="${state.genotypeFreckExpr.toFixed(2)}" />
      </label>
    </div>
    <div style="border:1px solid #23324a;background:#101724;border-radius:6px;padding:6px 8px;margin-bottom:8px;font-size:11px">
      <div style="display:flex;gap:3px;margin-bottom:6px">${sotaTabsHtml}</div>
      ${sotaBodyHtml}
    </div>
    <div style="font-size:10.5px;color:#8bb4ff;margin-bottom:4px;font-weight:600">Live Diploid SNP Loci (0 / 1 / 2 Effect Alleles):</div>
    <div style="overflow-y:auto;max-height:260px;padding-right:2px">${snpRows}</div>
  `;
  const gtSk = el.querySelector("#gt-toggle-skin");
  if (gtSk) gtSk.addEventListener("click", () => {
    state.showSkin = !state.showSkin;
    if (typeof syncAllLayerButtons === "function") syncAllLayerButtons();
    else {
      const topBtn = document.getElementById("btn-skin");
      if (topBtn) topBtn.classList.toggle("active", state.showSkin);
      if (typeof updateContainmentPill === "function") updateContainmentPill();
    }
    renderGenotypeTab();
  });
  el.querySelectorAll("[data-gp]").forEach(b => b.addEventListener("click", () => applyGenotypePreset(b.dataset.gp)));
  const gtTan = el.querySelector("#gt-tan");
  if (gtTan) gtTan.addEventListener("input", e => { state.genotypeTan = parseFloat(e.target.value); renderGenotypeTab(); });
  const gtFr = el.querySelector("#gt-freck");
  if (gtFr) gtFr.addEventListener("input", e => { state.genotypeFreckExpr = parseFloat(e.target.value); renderGenotypeTab(); });
  el.querySelectorAll("[data-sota-sub]").forEach(b => b.addEventListener("click", () => {
    state.sotaSubTab = b.dataset.sotaSub;
    renderGenotypeTab();
  }));
  const pSel = el.querySelector("#gt-pupil-preset");
  if (pSel) pSel.addEventListener("change", e => {
    state.pupilPreset = e.target.value;
    const lumMap = { studio: 2.08, sunlight: 3.78, dim: 0.65, scotopic: -2.40, adrenaline: 1.81, near: 2.15, pinpoint: 2.08, atropine: 2.08, horner_l: 0.60, cn3_r: 2.15 };
    if (lumMap[state.pupilPreset] !== undefined) state.pupilLumLog = lumMap[state.pupilPreset];
    renderGenotypeTab();
  });
  const pHip = el.querySelector("#gt-pupil-hippus");
  if (pHip) pHip.addEventListener("click", () => { state.pupilHippus = !state.pupilHippus; renderGenotypeTab(); });
  const pLum = el.querySelector("#gt-pupil-lum");
  if (pLum) pLum.addEventListener("input", e => {
    state.pupilLumLog = parseFloat(e.target.value);
    state.pupilPreset = "custom";
    renderGenotypeTab();
  });
  const tSel = el.querySelector("#gt-tear-preset");
  if (tSel) tSel.addEventListener("change", e => { state.tearPreset = e.target.value; renderGenotypeTab(); });
  const tCry = el.querySelector("#gt-tear-cry");
  if (tCry) tCry.addEventListener("input", e => { state.tearCry = parseFloat(e.target.value); renderGenotypeTab(); });
  const eSel = el.querySelector("#gt-ear-preset");
  if (eSel) eSel.addEventListener("change", e => { state.earPreset = e.target.value; renderGenotypeTab(); });
  const nSel = el.querySelector("#gt-nose-preset");
  if (nSel) nSel.addEventListener("change", e => { state.nosePreset = e.target.value; renderGenotypeTab(); });
  const nPh = el.querySelector("#gt-nose-phase");
  if (nPh) nPh.addEventListener("input", e => { state.nasalCycleDeg = parseFloat(e.target.value); state.nasalAutoCycle = false; renderGenotypeTab(); });
  const nRh = el.querySelector("#gt-nose-rhin");
  if (nRh) nRh.addEventListener("input", e => { state.nasalRhinitis = parseFloat(e.target.value); renderGenotypeTab(); });
  const nAu = el.querySelector("#gt-nose-auto");
  if (nAu) nAu.addEventListener("click", () => {
    state.nasalAutoCycle = !state.nasalAutoCycle;
    if (state._nasalCycleTimer) { clearInterval(state._nasalCycleTimer); state._nasalCycleTimer = null; }
    if (state.nasalAutoCycle) {
      state._nasalCycleTimer = setInterval(() => {
        if (!state.nasalAutoCycle || state.activeTab !== "genotype" || state.sotaSubTab !== "nose") return;
        state.nasalCycleDeg = (state.nasalCycleDeg + 6) % 360;
        const ns = evalViewerNasalState(state.ageYears, state.sexMorph);
        const svgBox = document.getElementById("gt-nose-svg");
        const telBox = document.getElementById("gt-nose-tel");
        const sl = document.getElementById("gt-nose-phase");
        if (svgBox) svgBox.innerHTML = renderNasalCycleSvg(ns);
        if (telBox) telBox.textContent = `MCA L:${ns.mcaL.toFixed(2)} R:${ns.mcaR.toFixed(2)}cm2 · R:${ns.resPaS.toFixed(2)} Pa·s/cm3 · Ptosis:${ns.tipPtosisDeg.toFixed(0)}°`;
        if (sl) sl.value = String(Math.round(state.nasalCycleDeg));
      }, 120);
    }
    renderGenotypeTab();
  });
  const lSt = el.querySelector("#gt-larynx-state");
  if (lSt) lSt.addEventListener("change", e => { state.larynxState = e.target.value; renderGenotypeTab(); });
  const lPa = el.querySelector("#gt-larynx-patho");
  if (lPa) lPa.addEventListener("change", e => { state.larynxPatho = e.target.value; renderGenotypeTab(); });
  el.querySelectorAll("[data-gsnp]").forEach(b => b.addEventListener("click", () => {
    state.gwasSnps[b.dataset.gsnp] = parseInt(b.dataset.gdos, 10);
    renderGenotypeTab();
  }));
  const gwSel = el.querySelector("#gt-gwas-preset");
  if (gwSel) gwSel.addEventListener("change", e => {
    const k = e.target.value;
    if (!k) return;
    state.gwasSnps = { apoe4:0, tcf7l2:0, p921:0, ldlr:1, serpina1:0, pnpla3:0, col1a1:0, f5leiden:0, ptpn22:0, hladq2:0, lrrk2:0, slc2a9:1, hlac06:0, muc5b:0 };
    if (k === "low_risk") { state.gwasSnps.ldlr = 0; state.gwasSnps.slc2a9 = 0; }
    else if (k === "apoe4_hom") { state.gwasSnps.apoe4 = 2; state.gwasSnps.p921 = 2; state.gwasSnps.ldlr = 2; }
    else if (k === "metabolic") { state.gwasSnps.tcf7l2 = 2; state.gwasSnps.pnpla3 = 2; state.gwasSnps.p921 = 2; }
    else if (k === "autoimmune") { state.gwasSnps.ptpn22 = 2; state.gwasSnps.hladq2 = 2; state.gwasSnps.hlac06 = 2; }
    else if (k === "pulmonary") { state.gwasSnps.muc5b = 2; state.gwasSnps.serpina1 = 2; }
    else if (k === "thrombotic") { state.gwasSnps.f5leiden = 2; }
    else if (k === "parkinsons") { state.gwasSnps.lrrk2 = 2; }
    renderGenotypeTab();
  });
  const gwApp = el.querySelector("#gt-gwas-apply");
  if (gwApp) gwApp.addEventListener("click", () => {
    const prs = evalViewerGwasPrs();
    state.conditionsSev = {};
    for (const ax of prs.axes) {
      if (ax.or >= 2.2) {
        const sev = Math.min(0.95, Math.round((0.45 + 0.14 * Math.log(ax.or)) * 20) / 20);
        for (const cid of ax.condIds) state.conditionsSev[cid] = sev;
      }
    }
    if (state.activeTab === "conditions") renderConditionsTab();
    updateLiveAgePhysiologyDom();
    if (typeof updatePathologyTelemetryDom === "function") updatePathologyTelemetryDom();
    renderGenotypeTab();
  });
  el.querySelectorAll("[data-snp]").forEach(b => b.addEventListener("click", () => {
    state.genotypeSnps[b.dataset.snp] = parseInt(b.dataset.dos, 10);
    state.genotypePresetId = "custom";
    renderGenotypeTab();
  }));
}

function switchTab(t) {
  state.activeTab = t;
  if (typeof document !== "undefined") {
    document.querySelectorAll("#right-tabs button").forEach(b => b.classList.toggle("active", b.dataset.tab === t));
    const tabIds = ["pose", "loads", "patho", "conditions", "genotype", "fracture", "surgery", "enthesis", "stats", "cam", "atlas"];
    for (let i = 0; i < tabIds.length; ++i) {
      const el = document.getElementById("tab-" + tabIds[i]);
      if (el) el.style.display = (t === tabIds[i]) ? "flex" : "none";
    }
  }
  if (t === "cam" && typeof renderCamTab === "function") renderCamTab();
  if (t === "loads") {
    if (state.autoHoldPose) {
      if (state.loadPreset === "none") { state.loadPreset = "box2h"; if (state.loadMassKg < 1) state.loadMassKg = 15; }
      if (state.currentMeshKey !== "FullSkeleton206" && typeof selectMeshKey === "function") selectMeshKey("FullSkeleton206", { name: "Complete 206-Bone Rigged CT Skeleton" });
      if (typeof applyLoadHoldPose === "function") applyLoadHoldPose(state.loadPreset);
    }
    if (typeof renderLoadsTab === "function") renderLoadsTab();
  }
  if (t === "patho" && typeof renderPathologyTab === "function") renderPathologyTab();
  if (t === "conditions") renderConditionsTab();
  if (t === "genotype") renderGenotypeTab();
  if (t === "fracture" && typeof renderFractureTab === "function") renderFractureTab();
  if (t === "surgery" && typeof renderSurgeryTab === "function") renderSurgeryTab();
  if (t === "enthesis") { state.showEnthesisPins = true; if (typeof renderEnthesisTab === "function") renderEnthesisTab(); }
  if (t === "stats") renderStatsTab();
}

