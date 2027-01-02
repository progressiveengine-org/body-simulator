// SPDX-License-Identifier: AGPL-3.0-only
// 3D Ray-Surface Part Picker, Mode Separation Presets, Camera Focus Director, Context Menu & Atlas UI
"use strict";

const UX_LAYER_BUTTON_MAP = [
  ["showLigaments", "btn-ligaments"],
  ["showMuscles", "btn-muscles"],
  ["showFascia", "btn-fascia"],
  ["showAdipose", "btn-adipose"],
  ["showSkin", "btn-skin"],
  ["showHair", "btn-hair"],
  ["showClothing", "btn-clothing"],
  ["showNerves", "btn-nerves"],
  ["showOrgans", "btn-organs"],
  ["showLungs", "btn-lungs"],
  ["showHepatobiliary", "btn-liver"],
  ["showGI", "btn-gi"],
  ["showRenal", "btn-renal"],
  ["showCns", "btn-cns"],
  ["showEndocrine", "btn-endocrine"],
  ["showLymph", "btn-lymph"],
  ["showVessels", "btn-vessels"],
];

const UX_MODE_PRESETS = {
  dissection: {
    id: "dissection",
    label: "Anatomy Dissection",
    short: "Dissection",
    sub: "Skin/Fat Off",
    badge: "Dissection Atlas (Skin/Fat Off)",
    workspace: "atlas",
    living: false,
    layers: {
      showSkin: false,
      showAdipose: false,
      showFascia: false,
      showHair: false,
      showClothing: false,
      showBones: true,
      showLigaments: true,
      showMuscles: true,
      showOrgans: true,
      showLungs: true,
      showHepatobiliary: true,
      showGI: true,
      showRenal: true,
      showCns: true,
      showEndocrine: true,
      showLymph: true,
      showVessels: true,
      showNerves: true,
    },
  },
  viscera: {
    id: "viscera",
    label: "Skeleton & Organs",
    short: "Organs",
    sub: "Skin/Fat/Muscles Off",
    badge: "Skeleton & Viscera Atlas",
    workspace: "atlas",
    living: false,
    layers: {
      showSkin: false,
      showAdipose: false,
      showFascia: false,
      showHair: false,
      showClothing: false,
      showBones: true,
      showLigaments: true,
      showMuscles: false,
      showOrgans: true,
      showLungs: true,
      showHepatobiliary: true,
      showGI: true,
      showRenal: true,
      showCns: true,
      showEndocrine: true,
      showLymph: true,
      showVessels: true,
      showNerves: true,
    },
  },
  living_hannah: {
    id: "living_hannah",
    label: "Living Hannah",
    short: "Living Hannah",
    sub: "Skin/Hair/Clothes + WASD/10-Finger",
    badge: "Living Hannah Interactive",
    workspace: "studio",
    living: true,
    layers: {
      showSkin: true,
      showAdipose: false,
      showFascia: false,
      showHair: true,
      showClothing: true,
      showMuscles: false,
      showLigaments: false,
      showOrgans: false,
      showLungs: false,
      showHepatobiliary: false,
      showGI: false,
      showRenal: false,
      showCns: false,
      showEndocrine: false,
      showLymph: false,
      showVessels: false,
      showNerves: false,
    },
  },
  living_apartment: {
    id: "living_apartment",
    label: "Living Apartment",
    short: "Apartment",
    sub: "Hannah + 3D Home + WASD",
    badge: "Living Hannah Apartment",
    workspace: "apartment",
    living: true,
    layers: {
      showSkin: true,
      showAdipose: false,
      showFascia: false,
      showHair: true,
      showClothing: true,
      showMuscles: false,
      showLigaments: false,
      showOrgans: false,
      showLungs: false,
      showHepatobiliary: false,
      showGI: false,
      showRenal: false,
      showCns: false,
      showEndocrine: false,
      showLymph: false,
      showVessels: false,
      showNerves: false,
    },
  },
};

const UX_CAMERA_REGIONS = {
  full: {
    id: "full",
    label: "Full Body",
    short: "Full",
    joints: [],
    fallback: [0.0, 0.0, 0.0],
    yaw: 0.24,
    pitch: 0.08,
    dist: 2.85,
  },
  head: {
    id: "head",
    label: "Head & Face",
    short: "Head/Face",
    joints: [4],
    fallback: [0.0, 0.68, 0.03],
    yaw: 0.14,
    pitch: 0.05,
    dist: 0.58,
  },
  torso: {
    id: "torso",
    label: "Torso & Thorax",
    short: "Torso",
    joints: [2],
    fallback: [0.0, 0.30, 0.0],
    yaw: 0.22,
    pitch: 0.06,
    dist: 1.12,
  },
  pelvis: {
    id: "pelvis",
    label: "Pelvis & Hips",
    short: "Pelvis",
    joints: [0],
    fallback: [0.0, 0.02, 0.0],
    yaw: 0.18,
    pitch: 0.08,
    dist: 0.92,
  },
  hands: {
    id: "hands",
    label: "Hands & 10-Finger",
    short: "Hands",
    joints: [12, 13],
    fallback: [0.0, -0.04, 0.06],
    yaw: 0.20,
    pitch: 0.12,
    dist: 0.90,
  },
  feet: {
    id: "feet",
    label: "Feet & Ankles",
    short: "Feet",
    joints: [18, 19],
    fallback: [0.0, -0.78, 0.04],
    yaw: 0.24,
    pitch: 0.26,
    dist: 0.86,
  },
};

function wrapAngleNear(currentRad, targetRad) {
  if (!Number.isFinite(currentRad) || !Number.isFinite(targetRad)) return targetRad || 0;
  let d = (targetRad - currentRad) % (Math.PI * 2);
  if (d > Math.PI) d -= Math.PI * 2;
  if (d < -Math.PI) d += Math.PI * 2;
  return currentRad + d;
}

function snapshotCameraOrientation() {
  return {
    camMode: state.camMode,
    yaw: state.yaw,
    pitch: state.pitch,
    dist: state.dist,
    targetYaw: state.targetYaw,
    targetPitch: state.targetPitch,
    targetDist: state.targetDist,
    panX: state.panX,
    panY: state.panY,
    panZ: state.panZ,
    targetPanX: state.targetPanX,
    targetPanY: state.targetPanY,
    targetPanZ: state.targetPanZ,
    flyPos: Array.isArray(state.flyPos) ? state.flyPos.slice() : [0.35, 0.25, 2.35],
    flyYaw: state.flyYaw,
    flyPitch: state.flyPitch,
  };
}

function restoreCameraOrientation(snap) {
  if (!snap) return;
  state.camMode = snap.camMode;
  state.yaw = snap.yaw;
  state.pitch = snap.pitch;
  state.dist = snap.dist;
  state.targetYaw = snap.targetYaw;
  state.targetPitch = snap.targetPitch;
  state.targetDist = snap.targetDist;
  state.panX = snap.panX;
  state.panY = snap.panY;
  state.panZ = snap.panZ;
  state.targetPanX = snap.targetPanX;
  state.targetPanY = snap.targetPanY;
  state.targetPanZ = snap.targetPanZ;
  if (Array.isArray(snap.flyPos)) state.flyPos = snap.flyPos.slice();
  state.flyYaw = snap.flyYaw;
  state.flyPitch = snap.flyPitch;
  if (typeof document !== "undefined") {
    document.querySelectorAll("#cam-mode-toggle button").forEach(b => {
      if (b && b.classList) b.classList.toggle("active", b.dataset.cmode === state.camMode);
    });
  }
}

function syncAllLayerButtons() {
  if (typeof document !== "undefined") {
    for (let i = 0; i < UX_LAYER_BUTTON_MAP.length; ++i) {
      const [flag, id] = UX_LAYER_BUTTON_MAP[i];
      const el = document.getElementById(id);
      if (el && el.classList) el.classList.toggle("active", Boolean(state[flag]));
    }
    const gv = document.getElementById("rt-garm-vis");
    if (gv) gv.textContent = state.showClothing ? "Suit: On" : "Suit: Off";
  }
  if (typeof window !== "undefined" && window.bsRealtimeActionController && window.bsRealtimeActionController.garment) {
    window.bsRealtimeActionController.garment.enabled = Boolean(state.showClothing);
  }
  if (typeof syncQuickLayerPill === "function") syncQuickLayerPill();
  else if (typeof window !== "undefined" && typeof window.bsSyncQuickLayerPill === "function") window.bsSyncQuickLayerPill();
  if (typeof updateContainmentPill === "function") updateContainmentPill();
  if (typeof window !== "undefined" && window.bsBodyAnatomyOverlay && typeof window.bsBodyAnatomyOverlay.sync === "function") {
    if (!state._syncingAnatomyOverlay) {
      state._syncingAnatomyOverlay = true;
      try { window.bsBodyAnatomyOverlay.sync(); } finally { state._syncingAnatomyOverlay = false; }
    }
  }
  syncUxPresetChips();
}

function detectUxModePreset() {
  const ws = (typeof window !== "undefined" && typeof window.bsGetWorkspaceMode === "function")
    ? window.bsGetWorkspaceMode()
    : (state._uxWorkspaceHint || "atlas");
  const aptOn = Boolean(
    typeof window !== "undefined" && window.bsApartmentWorld &&
    typeof window.bsApartmentWorld.isEnabled === "function" && window.bsApartmentWorld.isEnabled()
  );
  const livingOuter = Boolean(state.showSkin && !state.showAdipose && !state.showMuscles && !state.showOrgans && !state.showVessels);
  if (aptOn || ws === "apartment") {
    return livingOuter ? "living_apartment" : (state.showSkin ? "living_apartment" : "dissection");
  }
  if (ws === "studio") {
    return state.showSkin ? "living_hannah" : (state.showMuscles ? "dissection" : "viscera");
  }
  if (livingOuter && state.showHair && state.showClothing) return "living_hannah";
  if (!state.showSkin && !state.showAdipose && state.showOrgans && state.showVessels) {
    return state.showMuscles ? "dissection" : "viscera";
  }
  return "custom";
}

function syncUxPresetChips() {
  const activeId = detectUxModePreset();
  state.uxModePreset = activeId;
  if (typeof document === "undefined") return;
  document.querySelectorAll("[data-ux-preset]").forEach(btn => {
    if (btn && btn.classList) btn.classList.toggle("active", btn.getAttribute("data-ux-preset") === activeId);
  });
  const regId = state.activeFocusRegion || "";
  document.querySelectorAll("[data-ux-focus]").forEach(btn => {
    if (btn && btn.classList) btn.classList.toggle("active", Boolean(regId) && btn.getAttribute("data-ux-focus") === regId);
  });
}

function applyUxModePreset(presetId, opts = {}) {
  const preset = UX_MODE_PRESETS[presetId];
  if (!preset) return false;
  const preserveCamera = (opts.preserveCamera !== false);
  const syncWorkspace = (opts.syncWorkspace !== false);
  const camSnap = preserveCamera ? snapshotCameraOrientation() : null;
  const prevAge = Number.isFinite(state.ageYears) ? state.ageYears : 23.0;
  const keepCustomAge = Boolean(opts.preserveAge) || (Math.abs(prevAge - 23.0) > 0.5 && Math.abs(prevAge - 22.0) > 0.5);

  if (syncWorkspace && typeof window !== "undefined" && typeof window.bsSetWorkspaceMode === "function") {
    window.bsSetWorkspaceMode(preset.workspace);
  }
  state._uxWorkspaceHint = preset.workspace;

  for (const [k, v] of Object.entries(preset.layers)) {
    state[k] = Boolean(v);
  }
  state.showBones = preset.living ? (state.renderMode === 1) : true;
  if (preset.living) {
    state.sexMode = "female";
    state.sexMorph = 0.0;
    state._lastCmpSig = "";
    if (keepCustomAge) state.ageYears = prevAge;
    else if (!Number.isFinite(state.ageYears) || Math.abs(prevAge - 23.0) <= 0.5) state.ageYears = 22.0;
  } else if (keepCustomAge) {
    state.ageYears = prevAge;
  }

  if (typeof document !== "undefined") {
    const sexSl = document.getElementById("sex-slider");
    const sexVal = document.getElementById("sex-val");
    const ageSl = document.getElementById("age-slider");
    const ageVal = document.getElementById("age-val");
    if (sexSl) sexSl.value = state.sexMorph.toFixed(2);
    if (sexVal) {
      const pct = Math.round(state.sexMorph * 100);
      sexVal.textContent = pct <= 0 ? `${pct}% F` : `${pct}% M`;
    }
    if (ageSl) ageSl.value = String(Math.round(state.ageYears));
    if (ageVal) ageVal.textContent = `${Math.round(state.ageYears)} y`;
    document.querySelectorAll("#sex-toggle button").forEach(b => {
      if (b && b.classList) b.classList.toggle("active", b.dataset.sex === state.sexMode);
    });
  }

  if (preserveCamera && camSnap) {
    restoreCameraOrientation(camSnap);
  } else if (!preserveCamera && presetId === "dissection") {
    focusAnatomicalRegion("full");
  }

  state.uxModePreset = preset.id;
  syncAllLayerButtons();
  updateHudBanner(state.currentMeshKey === "FullSkeleton206" ? { name: "Complete 206-Bone Rigged CT Skeleton" } : findBone(state.selectedBoneId));
  if (state.activeTab === "stats" && typeof renderStatsTab === "function") renderStatsTab();
  if (state.activeTab === "genotype" && typeof renderGenotypeTab === "function") renderGenotypeTab();
  if (state.activeTab === "patho" && typeof renderPathologyTab === "function") renderPathologyTab();
  if (state.activeTab === "loads" && typeof renderLoadsTab === "function") renderLoadsTab();
  if (state.activeTab === "cam" && typeof renderCamTab === "function") renderCamTab();
  if (state.activeTab === "pose" && typeof renderPoseTab === "function") renderPoseTab();
  return true;
}

function focusAnatomicalRegion(regionId, opts = {}) {
  const reg = UX_CAMERA_REGIONS[regionId];
  if (!reg) return false;
  if (state.camMode === "fly" && typeof setCamMode === "function") setCamMode("orbit");
  else if (state.camMode === "fly") state.camMode = "orbit";
  if (state.camMode === "track" && typeof setCamMode === "function") setCamMode("orbit");

  let px = reg.fallback[0];
  let py = reg.fallback[1];
  let pz = reg.fallback[2];
  let yawTgt = reg.yaw;

  const m = state.activeMesh;
  const scaleS = Number.isFinite(state.lastScaleS) ? state.lastScaleS : (m && Number.isFinite(m.normScale) ? m.normScale : 1.0);
  const pivots = state.lastRigData && Array.isArray(state.lastRigData.worldPivots) ? state.lastRigData.worldPivots : null;
  if (m && m.key === "FullSkeleton206" && reg.joints.length > 0 && pivots) {
    let sx = 0, sy = 0, sz = 0, cnt = 0;
    for (let i = 0; i < reg.joints.length; ++i) {
      const jp = pivots[reg.joints[i]];
      if (jp && jp.length >= 3) {
        sx += jp[0]; sy += jp[1]; sz += jp[2]; cnt++;
      }
    }
    if (cnt > 0) {
      const lx = (sx / cnt) - m.center[0];
      const ly = (sy / cnt) - m.center[1];
      const lz = (sz / cnt) - m.center[2];
      px = lx * scaleS;
      py = ly * scaleS;
      pz = lz * scaleS;
    }
  }

  const rtXf = state.lastRtXform;
  const aptActive = Boolean(
    typeof window !== "undefined" && window.bsApartmentWorld &&
    typeof window.bsApartmentWorld.isEnabled === "function" && window.bsApartmentWorld.isEnabled()
  );
  if (rtXf && m && m.key === "FullSkeleton206" && state.sexMode !== "quartet" && state.sexMode !== "compare") {
    const posScale = aptActive ? 1.0 : scaleS;
    const yr = (rtXf.yawDeg || 0) * DEG2RAD;
    const cy = Math.cos(yr), sy = Math.sin(yr);
    const rx = cy * px + sy * pz;
    const rz = -sy * px + cy * pz;
    px = rx + (rtXf.x || 0) * posScale;
    pz = rz + (rtXf.z || 0) * posScale;
    yawTgt = yr + reg.yaw;
  }

  state.targetPanX = px;
  state.targetPanY = py;
  state.targetPanZ = pz;
  if (!opts.keepYaw) {
    state.targetYaw = wrapAngleNear(state.yaw, yawTgt);
  }
  state.targetPitch = reg.pitch;
  state.targetDist = reg.dist;
  state.activeFocusRegion = reg.id;
  syncUxPresetChips();
  return true;
}

function mountUxPresetStrip() {
  if (typeof document === "undefined") return null;
  if (!document.getElementById("bs-ux-preset-css")) {
    const st = document.createElement("style");
    st.id = "bs-ux-preset-css";
    st.textContent = [
      "#bs-ux-preset-row{display:flex;align-items:center;justify-content:space-between;gap:6px;flex-wrap:wrap;padding-bottom:5px;border-bottom:1px solid rgba(38,49,70,0.72)}",
      ".ux-chip-grp{display:flex;align-items:center;gap:4px;flex-wrap:wrap}",
      ".ux-chip-lbl{font-size:9.5px;font-weight:700;text-transform:uppercase;letter-spacing:0.06em;color:#7e93b3;margin-right:2px}",
      ".ux-chip{background:#121928;color:#c2d4ec;border:1px solid #2b3c58;border-radius:99px;padding:2.5px 8px;font-size:10px;font-weight:600;cursor:pointer;white-space:nowrap;transition:border-color 0.12s,background 0.12s,color 0.12s}",
      ".ux-chip:hover{border-color:#52b7ff;color:#ffffff}",
      ".ux-chip.active{background:#193a5c;border-color:#52b7ff;color:#d6f0ff}",
      ".ux-chip.living.active{background:#144033;border-color:#45d483;color:#c8fae0}",
      ".ux-chip.apt.active{background:#123f42;border-color:#38d9c0;color:#ccf9f0}",
    ].join("\n");
    if (document.head) document.head.appendChild(st);
  }
  const hudBottom = document.querySelector(".hud-bottom");
  if (!hudBottom) return null;
  let row = document.getElementById("bs-ux-preset-row");
  if (!row) {
    row = document.createElement("div");
    row.id = "bs-ux-preset-row";
    row.className = "hud-row";
    row.innerHTML = `
      <div class="ux-chip-grp" role="group" aria-label="Experience Mode Presets">
        <span class="ux-chip-lbl">Mode</span>
        <button class="ux-chip" data-ux-preset="dissection" title="Anatomy Dissection Atlas: Skin &amp; Adipose Off (Skeleton, Muscles, Organs, Vessels, Nerves On)">Dissection (Skin/Fat Off)</button>
        <button class="ux-chip" data-ux-preset="viscera" title="Deep Organ &amp; Vascular Dissection: Skin, Fat &amp; Muscles Off">Organs</button>
        <button class="ux-chip living" data-ux-preset="living_hannah" title="Living Hannah Interactive: Skin, Hair &amp; Clothes + WASD &amp; 10-Finger Studio (Preserves Camera)">Living Hannah</button>
        <button class="ux-chip apt" data-ux-preset="living_apartment" title="Living Hannah Apartment: 3D Home + Living Routines (Preserves Camera)">Apartment</button>
      </div>
      <div class="ux-chip-grp" role="group" aria-label="Anatomical Camera Focus">
        <span class="ux-chip-lbl">Focus</span>
        <button class="ux-chip" data-ux-focus="full" title="Smooth focus on Full Body">Full</button>
        <button class="ux-chip" data-ux-focus="head" title="Smooth focus on Head &amp; Face">Head/Face</button>
        <button class="ux-chip" data-ux-focus="torso" title="Smooth focus on Torso &amp; Thorax">Torso</button>
        <button class="ux-chip" data-ux-focus="pelvis" title="Smooth focus on Pelvis &amp; Hips">Pelvis</button>
        <button class="ux-chip" data-ux-focus="hands" title="Smooth focus on Hands &amp; 10-Finger">Hands</button>
        <button class="ux-chip" data-ux-focus="feet" title="Smooth focus on Feet &amp; Ankles">Feet</button>
      </div>
    `;
    hudBottom.insertBefore(row, hudBottom.firstChild);
    row.querySelectorAll("[data-ux-preset]").forEach(btn => {
      btn.addEventListener("click", () => {
        applyUxModePreset(btn.getAttribute("data-ux-preset"), { preserveCamera: true });
      });
    });
    row.querySelectorAll("[data-ux-focus]").forEach(btn => {
      btn.addEventListener("click", () => {
        focusAnatomicalRegion(btn.getAttribute("data-ux-focus"));
      });
    });
  }
  syncUxPresetChips();
  return row;
}

if (typeof window !== "undefined") {
  window.bsViewerUx = {
    presets: UX_MODE_PRESETS,
    regions: UX_CAMERA_REGIONS,
    applyModePreset: applyUxModePreset,
    detectModePreset: detectUxModePreset,
    focusRegion: focusAnatomicalRegion,
    syncAllLayers: syncAllLayerButtons,
    syncChips: syncUxPresetChips,
    mountStrip: mountUxPresetStrip,
  };
}

function findBone(boneId) {
  if (!state.atlas || !Array.isArray(state.atlas.bones) || state.atlas.bones.length === 0) {
    return {
      bone_id: boneId || "unknown",
      name: "Complete 206-Bone Rigged CT Skeleton",
      latin_name: "Systema skeletale",
      fma_id: "FMA23881",
      canonical_count: 206,
      landmarks: [],
      curated_papers: [],
      wikipedia_url: "https://en.wikipedia.org/wiki/Human_skeleton",
      bodyparts3d_reference_url: "https://lifesciencedb.jp/bp3d/",
    };
  }
  return state.atlas.bones.find(b => b.bone_id === boneId) || state.atlas.bones[0];
}

function updateHudBanner(boneObj) {
  const hud = (typeof document !== "undefined") ? document.getElementById("hud-info") : null;
  const m = state.activeMesh;
  if (!hud || !m) return;
  const t = Math.max(0, Math.min(1, state.sexMorph));
  const w = m.sizeMmF[0]*(1-t) + m.sizeMmM[0]*t;
  const h = m.sizeMmF[1]*(1-t) + m.sizeMmM[1]*t;
  const d = m.sizeMmF[2]*(1-t) + m.sizeMmM[2]*t;
  const presetId = detectUxModePreset();
  const modeTag = UX_MODE_PRESETS[presetId] ? UX_MODE_PRESETS[presetId].badge : "Custom Layer Mix";
  const sexTag = state.sexMode === "quartet" ? "4x F/M" : (state.sexMode === "compare" ? "F vs M" : (state.sexMorph >= 0.5 ? "M" : "F"));
  const ageTag = `${Math.round(state.ageYears || 23)}y ${sexTag}`;
  const poseLabel = m.rigged ? ` &middot; Pose: ${POSE_PRESETS[state.poseName]?.name || state.poseName}` : "";
  const camLabel = state.camMode === "fly" ? " &middot; Free-Fly (WASD)" : (state.camMode === "track" ? " &middot; Track Joint" : "");
  hud.innerHTML =
    `<strong>${boneObj ? boneObj.name : m.key}</strong> &middot; ` +
    `<span style="color:var(--accent)">${modeTag}</span> &middot; ` +
    `${ageTag} &middot; ` +
    `${(m.numIndices / 3).toLocaleString()} tris &middot; ` +
    `${w.toFixed(0)}&times;${h.toFixed(0)}&times;${d.toFixed(0)} mm${poseLabel}${camLabel}`;
}

function updateHiddenPill() {
  const pill = (typeof document !== "undefined") ? document.getElementById("hidden-pill") : null;
  const txt = (typeof document !== "undefined") ? document.getElementById("hidden-pill-txt") : null;
  if (!pill) return;
  const n = state.hiddenParts.size;
  if (n > 0) {
    pill.classList.add("show");
    if (txt) txt.textContent = `${n} hidden part${n > 1 ? "s" : ""}`;
  } else {
    pill.classList.remove("show");
  }
}

function closeContextMenu() {
  const cm = document.getElementById("ctx-menu");
  if (cm) cm.classList.remove("show");
}

function selectMeshKey(meshKey, boneObj) {
  if (!state.meshIndex) return;
  const rec = state.meshIndex.meshes.find(m => m.key === meshKey);
  if (!rec) return;
  const binName = rec.bin_file || state.meshIndex.binary_file || "osteology_full.bin";
  if (!state.meshBins.has(binName) && !state.meshBin) {
    loadBundleAndSelect(binName, meshKey, boneObj);
    return;
  }
  if (!state.meshBins.has(binName) && rec.bin_file) {
    loadBundleAndSelect(binName, meshKey, boneObj);
    return;
  }
  state.currentMeshKey = meshKey;
  state.activeMesh = decodeGpuMesh(rec);
  state.hiddenParts.clear();
  updateHiddenPill();
  closeContextMenu();
  state.rulerPts = [];
  updateHudBanner(boneObj);
  if (state.activeTab === "enthesis") renderEnthesisTab();
  if (state.activeTab === "fracture") renderFractureTab();
  if (state.activeTab === "surgery") renderSurgeryTab();
}

// Maps any clicked 3D part name to a clean human-readable anatomical label & matching isolated atlas view
function describePickedPart(partName) {
  const n = partName || "";
  if (n.startsWith("Tooth FDI ")) return { title: n, group: "Permanent Adult Tooth (FDI)", atlasKey: "MolarCariesSpecimen", atlasId: "molar_caries_fdi46", isTooth: true, isJaw: false };
  if (n === "Jaw") return { title: "Mandible (Lower Jaw)", group: "Craniofacial / TMJ", atlasKey: "Mandible", atlasId: "mandible", isTooth: false, isJaw: true };
  if (n === "Head") return { title: "Cranium (Neurocranium & Face)", group: "Skull Vault & Base", atlasKey: "CranialBaseCanals", atlasId: "cranial_base_canals", isTooth: false, isJaw: false };
  if (n === "Femur_R" || n === "Femur_L") return { title: n === "Femur_R" ? "Right Femur" : "Left Femur", group: "Lower Limb", atlasKey: "FemurProximalTrabecular", atlasId: "femur_proximal_trabecular", isTooth: false, isJaw: false };
  if (n === "Patella_R" || n === "Patella_L") return { title: n === "Patella_R" ? "Right Patella (Kneecap)" : "Left Patella (Kneecap)", group: "Knee Joint / Sesamoid", atlasKey: "KneeJointRight", atlasId: "knee_joint", isTooth: false, isJaw: false };
  if (n === "KneeMenisci_R" || n === "KneeMenisci_L") return { title: n === "KneeMenisci_R" ? "Right Medial & Lateral Menisci" : "Left Medial & Lateral Menisci", group: "Knee Joint Fibrocartilage", atlasKey: "KneeJointRight", atlasId: "knee_joint", isTooth: false, isJaw: false };
  if (n === "Tibia_R" || n === "Tibia_L") return { title: n === "Tibia_R" ? "Right Tibia (Shinbone)" : "Left Tibia (Shinbone)", group: "Lower Limb / Knee Joint", atlasKey: "KneeJointRight", atlasId: "knee_joint", isTooth: false, isJaw: false };
  if (n === "Fibula_R" || n === "Fibula_L") return { title: n === "Fibula_R" ? "Right Fibula (Head & Styloid)" : "Left Fibula (Head & Styloid)", group: "Lower Limb / PTFJ", atlasKey: "KneeJointRight", atlasId: "knee_joint", isTooth: false, isJaw: false };
  if (n === "Pelvis_R" || n === "Pelvis_L") return { title: n === "Pelvis_R" ? "Right Os Coxae (Hip Bone)" : "Left Os Coxae (Hip Bone)", group: "Pelvic Girdle", atlasKey: "PelvisSacrum", atlasId: "hip_bone", isTooth: false, isJaw: false };
  if (n === "Sacrum") return { title: "Sacrum (S1-S5)", group: "Pelvic / Axial", atlasKey: "SacrumCoccyx", atlasId: "sacrum", isTooth: false, isJaw: false };
  if (n === "CoccyxCo1ToCo4") return { title: "Coccyx (Co1-Co4)", group: "Tailbone", atlasKey: "Coccyx", atlasId: "coccyx", isTooth: false, isJaw: false };
  if (n === "IntervertebralDiscs23") return { title: "Intervertebral Discs (23)", group: "Spinal Fibrocartilage", atlasKey: "ThoracicSpineT1T12", atlasId: "thoracic_t1_t12", isTooth: false, isJaw: false };
  if (n === "Sternum") return { title: "Sternum", group: "Thoracic Cage", atlasKey: "Sternum", atlasId: "sternum", isTooth: false, isJaw: false };
  if (n === "XiphoidProcess") return { title: "Xiphoid Process (Processus xiphoideus)", group: "Sternum / Thoracic Cage", atlasKey: "Sternum", atlasId: "sternum", isTooth: false, isJaw: false };
  if (n === "HyalineCostalCartilages20") return { title: "Costal Cartilages (1-10) & Costal Arch", group: "Thoracic Hyaline Cartilage", atlasKey: "ThoracicCage", atlasId: "ribs_true_1_7", isTooth: false, isJaw: false };
  if (n === "PubicSymphysisFibrocartilage") return { title: "Pubic Symphysis (Discus interpubicus)", group: "Pelvic Fibrocartilage", atlasKey: "PelvisSacrum", atlasId: "hip_bone", isTooth: false, isJaw: false };
  if (n.startsWith("StyloidProcess")) return { title: "Temporal Styloid Process (Processus styloideus)", group: "Temporal Bone / Cranial Base", atlasKey: "CraniumMandible", atlasId: "temporal", isTooth: false, isJaw: false };
  if (n === "HandTriquetrum_R" || n === "HandTriquetrum_L") return { title: n === "HandTriquetrum_R" ? "Right Pyramidal Bone (Os triquetrum)" : "Left Pyramidal Bone (Os triquetrum)", group: "Carpal Bone (Pyramidal)", atlasKey: "TriquetrumRight", atlasId: "triquetrum", isTooth: false, isJaw: false };
  if (n === "L4" || n.startsWith("L4_")) return { title: "Lumbar Vertebra L4 (Internal Cutaway)", group: "Lumbar Spine / Cancellous Spongiosa", atlasKey: "VertebraL4Internal", atlasId: "vertebra_l4_internal", isTooth: false, isJaw: false };
  if (n.startsWith("HandThumbSesamoids")) return { title: n.endsWith("_L") ? "Left Thumb MCP1 Sesamoids (2)" : "Right Thumb MCP1 Sesamoids (2)", group: "Hand Sesamoid Bones", atlasKey: "HandRight27", atlasId: "hand_27", isTooth: false, isJaw: false };
  if (n.startsWith("Rib")) return { title: n.replace("_", " "), group: "Thoracic Rib", atlasKey: "ThoracicCage", atlasId: "ribs_true_1_7", isTooth: false, isJaw: false };
  if (n.startsWith("MolarFDI46_")) return { title: n.replace("MolarFDI46_", "FDI 46: "), group: "Dental Histology Layer", atlasKey: null, atlasId: null, isTooth: true, isJaw: false };
  if (n === "Ligaments_ShoulderGirdle") return { title: "Shoulder Ligaments & AC/GH Capsules", group: "Phase 3.1 Fibrous Connective Tissue", atlasKey: null, atlasId: null, isTooth: false, isJaw: false };
  if (n === "Ligaments_ElbowForearm") return { title: "Elbow Collaterals, Annular & Interosseous Membrane", group: "Phase 3.1 Fibrous Connective Tissue", atlasKey: "ForearmRight", atlasId: "radius", isTooth: false, isJaw: false };
  if (n === "Ligaments_SpineAxial") return { title: "Spinal ALL, Nuchal, Supraspinous & Flava Ligaments", group: "Phase 3.1 Fibrous Connective Tissue", atlasKey: "ThoracicSpineT1T12", atlasId: "thoracic_t1_t12", isTooth: false, isJaw: false };
  if (n === "Ligaments_PelvisHip") return { title: "Bigelow Y-Ligament, Sacrotuberous & Obturator Membrane", group: "Phase 3.1 Fibrous Connective Tissue", atlasKey: "PelvisSacrum", atlasId: "hip_bone", isTooth: false, isJaw: false };
  if (n === "Ligaments_KneeLowerLeg") return { title: "Knee ACL/PCL/MCL/LCL, Patellar & Crural Membrane", group: "Phase 3.1 Fibrous Connective Tissue", atlasKey: "KneeJointRight", atlasId: "knee_joint", isTooth: false, isJaw: false };
  if (n === "Ligaments_AnkleFoot") return { title: "Ankle ATFL/CFL/PTFL, Deltoid & Long Plantar Ligaments", group: "Phase 3.1 Fibrous Connective Tissue", atlasKey: "FootRight26", atlasId: "foot_26", isTooth: false, isJaw: false };
  if (n === "Organ_HeartMyocardium") return { title: "Heart Myocardium (4 Chambers, Septum & Papillary Muscles)", group: "Phase 4.1 Cardiovascular System", atlasKey: "ThoracicCage", atlasId: "sternum", isTooth: false, isJaw: false };
  if (n === "Organ_HeartValves") return { title: "Aortic, Pulmonary, Mitral & Tricuspid Valves + Chordae Tendineae", group: "Phase 4.1 Cardiovascular System", atlasKey: "ThoracicCage", atlasId: "sternum", isTooth: false, isJaw: false };
  if (n === "Organ_CoronaryVessels") return { title: "Left & Right Coronary Arteries, Coronary Sinus & Cardiac Veins", group: "Phase 4.1 Cardiovascular System", atlasKey: "ThoracicCage", atlasId: "sternum", isTooth: false, isJaw: false };
  if (n === "Organ_GreatVessels") return { title: "Aorta, Arch Branches, Pulmonary Trunk/Veins, SVC, IVC & Azygos", group: "Phase 4.1 Cardiovascular System", atlasKey: "ThoracicCage", atlasId: "sternum", isTooth: false, isJaw: false };
  if (n === "Organ_Pericardium") return { title: "Fibrous & Serous Pericardial Sac (Anterior Surgical Window)", group: "Phase 4.1 Cardiovascular System", atlasKey: "ThoracicCage", atlasId: "sternum", isTooth: false, isJaw: false };
  if (n === "Organ_CardiacConduction") return { title: "SA/AV Nodes, Internodal Tracts, Bundle of His & Purkinje Fibers", group: "Phase 4.1 Cardiovascular System", atlasKey: "ThoracicCage", atlasId: "sternum", isTooth: false, isJaw: false };
  if (n === "Organ_LungRightLobes") return { title: "Right Lung (Upper, Middle & Lower Lobes + Oblique/Horizontal Fissures)", group: "Phase 4.2 Respiratory System", atlasKey: "ThoracicCage", atlasId: "sternum", isTooth: false, isJaw: false };
  if (n === "Organ_LungLeftLobes") return { title: "Left Lung (Upper Lobe w/ Cardiac Notch & Lingula + Lower Lobe)", group: "Phase 4.2 Respiratory System", atlasKey: "ThoracicCage", atlasId: "sternum", isTooth: false, isJaw: false };
  if (n === "Organ_TracheaLarynx") return { title: "Larynx (Thyroid/Cricoid/Epiglottis/Arytenoids) & C-Ringed Trachea", group: "Phase 4.2 Respiratory System", atlasKey: "ThoracicCage", atlasId: "sternum", isTooth: false, isJaw: false };
  if (n === "Organ_BronchialTree") return { title: "Carina, Main Bronchi & 5-Lobe / 19-Segment Clinical Bronchial Tree", group: "Phase 4.2 Respiratory System", atlasKey: "ThoracicCage", atlasId: "sternum", isTooth: false, isJaw: false };
  if (n === "Organ_Diaphragm") return { title: "Thoracic Diaphragm (Asymmetric Domes, Radial Muscle & Trefoil Central Tendon)", group: "Phase 4.2 Respiratory System", atlasKey: "ThoracicCage", atlasId: "sternum", isTooth: false, isJaw: false };
  if (n === "Organ_ParietalPleura") return { title: "Parietal Serous Pleura & Costodiaphragmatic Recess", group: "Phase 4.2 Respiratory System", atlasKey: "ThoracicCage", atlasId: "sternum", isTooth: false, isJaw: false };
  if (n === "Organ_Liver") return { title: "Liver (8 Couinaud Segments I-VIII, Glisson's Capsule & Falciform Ligament)", group: "Phase 4.3 Hepatobiliary & Spleen", atlasKey: "FullSkeleton206", atlasId: "sternum", isTooth: false, isJaw: false };
  if (n === "Organ_GallbladderBiliary") return { title: "Gallbladder, Cystic, Common Bile & Intrahepatic Biliary Tree", group: "Phase 4.3 Hepatobiliary & Spleen", atlasKey: "FullSkeleton206", atlasId: "sternum", isTooth: false, isJaw: false };
  if (n === "Organ_PortalHepaticVessels") return { title: "Hepatic Portal Vein, 3 Hepatic Veins, Celiac/Splenic Arteries, Aorta & IVC", group: "Phase 4.3 Hepatobiliary & Spleen", atlasKey: "FullSkeleton206", atlasId: "sternum", isTooth: false, isJaw: false };
  if (n === "Organ_Pancreas") return { title: "Retroperitoneal Pancreas (Exocrine Acini) & Main Duct of Wirsung", group: "Phase 4.3 Hepatobiliary & Spleen", atlasKey: "FullSkeleton206", atlasId: "sternum", isTooth: false, isJaw: false };
  if (n === "Organ_Spleen") return { title: "Spleen (Left Hypochondrium Red/White Pulp & Splenic Hilum)", group: "Phase 4.3 Hepatobiliary & Spleen", atlasKey: "FullSkeleton206", atlasId: "sternum", isTooth: false, isJaw: false };
  if (n === "Organ_UpperGI") return { title: "Upper GI Tract (Esophagus, Stomach Fundus/Body/Pylorus & Duodenum C-Loop)", group: "Phase 4.4 Gastrointestinal Tract", atlasKey: "FullSkeleton206", atlasId: "sternum", isTooth: false, isJaw: false };
  if (n === "Organ_SmallIntestine") return { title: "Small Intestine (Jejunum & Ileum Convoluted Absorptive Coils)", group: "Phase 4.4 Gastrointestinal Tract", atlasKey: "FullSkeleton206", atlasId: "hip_bone", isTooth: false, isJaw: false };
  if (n === "Organ_LargeIntestine") return { title: "Large Intestine (Cecum, Vermiform Appendix, Haustrated Colon, 3 Taeniae Coli & Rectum)", group: "Phase 4.4 Gastrointestinal Tract", atlasKey: "FullSkeleton206", atlasId: "hip_bone", isTooth: false, isJaw: false };
  if (n === "Organ_GiMesentery") return { title: "Visceral Peritoneal Mesentery Fan, Mesoappendix & Transverse Mesocolon", group: "Phase 4.4 Gastrointestinal Tract", atlasKey: "FullSkeleton206", atlasId: "hip_bone", isTooth: false, isJaw: false };
  if (n === "Organ_GiVessels") return { title: "GI Mesenteric Vascular Arcade (SMA, IMA, Gastric, Colic & Rectal Vessels)", group: "Phase 4.4 Gastrointestinal Tract", atlasKey: "FullSkeleton206", atlasId: "hip_bone", isTooth: false, isJaw: false };
  if (n === "Organ_Kidneys") return { title: "Bilateral Retroperitoneal Kidneys (Renal Capsule, Cortex & Medullary Pyramids)", group: "Phase 4.5 Renal, Urinary & Adrenal", atlasKey: "FullSkeleton206", atlasId: "lumbar_l4", isTooth: false, isJaw: false };
  if (n === "Organ_AdrenalGlands") return { title: "Suprarenal Adrenal Glands (Left Semilunar & Right Pyramidal Cortex/Medulla)", group: "Phase 4.5 Renal, Urinary & Adrenal", atlasKey: "FullSkeleton206", atlasId: "lumbar_l4", isTooth: false, isJaw: false };
  if (n === "Organ_UretersBladder") return { title: "Urinary Collecting Tract (Renal Calyces, Pelvis, Ureters, Bladder & Dimorphic Urethra)", group: "Phase 4.5 Renal, Urinary & Adrenal", atlasKey: "FullSkeleton206", atlasId: "hip_bone", isTooth: false, isJaw: false };
  if (n === "Organ_RenalVessels") return { title: "Renal, Intrarenal Segmental, Suprarenal & Common Iliac Arteries and Veins", group: "Phase 4.5 Renal, Urinary & Adrenal", atlasKey: "FullSkeleton206", atlasId: "lumbar_l4", isTooth: false, isJaw: false };
  if (n === "Organ_Cerebrum") return { title: "Bilateral Cerebral Hemispheres (Frontal, Parietal, Temporal, Occipital Lobes, Insula & White Matter)", group: "Phase 4.6 Central Nervous System", atlasKey: "CraniumMandible", atlasId: "frontal_bone", isTooth: false, isJaw: false };
  if (n === "Organ_DeepBrainVentricles") return { title: "Ventricular System (Lateral/3rd/4th CSF), Corpus Callosum, Basal Ganglia, Thalamus, Hippocampus & Pituitary", group: "Phase 4.6 Central Nervous System", atlasKey: "CraniumMandible", atlasId: "frontal_bone", isTooth: false, isJaw: false };
  if (n === "Organ_CerebellumBrainstem") return { title: "Bilateral Cerebellum (Folia & Arbor Vitae) and Brainstem (Midbrain, Pons & Medulla Oblongata)", group: "Phase 4.6 Central Nervous System", atlasKey: "CraniumMandible", atlasId: "occipital_bone", isTooth: false, isJaw: false };
  if (n === "Organ_CerebralVessels") return { title: "Circle of Willis & Cerebral Arterial Tree (Vertebral, Basilar, ACA, MCA, PCA, SCA, AICA, PICA)", group: "Phase 4.6 Central Nervous System", atlasKey: "CraniumMandible", atlasId: "sphenoid_bone", isTooth: false, isJaw: false };
  if (n === "Organ_MeningesDura") return { title: "Cranial Dura Mater (Bilateral Tentorium Cerebelli)", group: "Phase 4.6 Central Nervous System", atlasKey: "CraniumMandible", atlasId: "occipital_bone", isTooth: false, isJaw: false };
  if (n === "Organ_SpinalCord") return { title: "Spinal Cord (C1-L2 Cervical/Lumbosacral Enlargements, Conus Medullaris, Filum Terminale & Cauda Equina)", group: "Phase 4.6 Central Nervous System", atlasKey: "FullSkeleton206", atlasId: "thoracic_t7", isTooth: false, isJaw: false };
  if (n === "Vascular_Arteries") return { title: "Systemic Arterial Tree (Carotids, Vertebrals, Intercostals, Internal Thoracic, Pelvic/Gonadal, Brachial/Palmar & Femoral/Pedal)", group: "Phase 5A Systemic Vascular Tree", atlasKey: "FullSkeleton206", atlasId: "sternum", isTooth: false, isJaw: false };
  if (n === "Vascular_Veins") return { title: "Systemic Venous Tree & Dural Sinuses (Jugulars, Dural Sinuses, Azygos/Hemiazygos, Cephalic/Basilic/Median Cubital & Great/Small Saphenous)", group: "Phase 5A Systemic Vascular Tree", atlasKey: "FullSkeleton206", atlasId: "sternum", isTooth: false, isJaw: false };
  if (n === "Nerves_CranialCN1To12") return { title: "12 Bilateral Cranial Nerves (CN I-XII, Trigeminal V1/V2/V3, Facial CN VII 5-Branch Pes Anserinus, Vagus CN X & Asymmetric Recurrent Laryngeal)", group: "Phase 5B Peripheral & Cranial Nervous System", atlasKey: "CraniumMandible", atlasId: "sphenoid_bone", isTooth: false, isJaw: false };
  if (n === "Nerves_CervicalBrachialPlexus") return { title: "Cervical Plexus, Phrenic Nerves (C3-C5 -> Diaphragm) & 5-Stage Brachial Plexus (Median, Ulnar, Radial Spiral Groove, Axillary, Musculocutaneous)", group: "Phase 5B Peripheral & Cranial Nervous System", atlasKey: "FullSkeleton206", atlasId: "humerus", isTooth: false, isJaw: false };
  if (n === "Nerves_ThoracicAutonomic") return { title: "Thoracic VAN-Triad Intercostals (T3-T12), Bilateral Paravertebral Sympathetic Chains, Splanchnics & Pelvic Hypogastric Plexus", group: "Phase 5B Peripheral & Cranial Nervous System", atlasKey: "FullSkeleton206", atlasId: "thoracic_t7", isTooth: false, isJaw: false };
  if (n === "Nerves_LumbosacralPelvic") return { title: "Lumbosacral Plexus (NAVEL Femoral/Saphenous, Obturator, Sciatic, Tibial/Tarsal Tunnel, Common/Deep/Superficial Fibular, Sural & Pudendal)", group: "Phase 5B Peripheral & Cranial Nervous System", atlasKey: "FullSkeleton206", atlasId: "hip_bone", isTooth: false, isJaw: false };
  if (n === "Nerves_AutonomicGanglia") return { title: "Sympathetic Chain Ganglia (SCG/MCG/Stellate/T1-S4/Ganglion Impar), Prevertebral Celiac/Mesenteric, Trigeminal & Dorsal Root Ganglia (DRG)", group: "Phase 5B Autonomic & Sensory Ganglia", atlasKey: "FullSkeleton206", atlasId: "thoracic_t7", isTooth: false, isJaw: false };
  if (n === "Lymph_HeadNeckWaldeyer") return { title: "Head & Neck Lymphatics: Waldeyer's Tonsillar Ring, Pericranial Collar, Robbins Neck Levels I-VII, Left Virchow Sentinel Node & Scalp/Facial Collectors", group: "Phase 5C Full-Body Lymphatic & Immune System", atlasKey: "CraniumMandible", atlasId: "mandible", isTooth: false, isJaw: false };
  if (n === "Lymph_ThoracicDuctCentral") return { title: "Central Lymphatic Conduits: Saccular Cisterna Chyli (L1-L2), Valved Thoracic Duct (T5 Crossover -> Left Pirogoff Angle) & Right Lymphatic Duct", group: "Phase 5C Full-Body Lymphatic & Immune System", atlasKey: "FullSkeleton206", atlasId: "thoracic_t7", isTooth: false, isJaw: false };
  if (n === "Lymph_MediastinalThoracic") return { title: "Thoracic & Mediastinal Lymphatics: IASLC Stations 2-11 (Paratracheal, Subcarinal, Hilar), Parasternal Internal Mammary, Intercostal & Diaphragmatic Chains", group: "Phase 5C Full-Body Lymphatic & Immune System", atlasKey: "ThoracicCage", atlasId: "sternum", isTooth: false, isJaw: false };
  if (n === "Lymph_AbdominopelvicMesenteric") return { title: "Abdominopelvic & Mesenteric Lymphatics: Celiac/Hepatic/Splenic Hila, 3-Tier SMA Milky Lacteal Arcade, Peyer/Appendiceal GALT, Para-Aortic/Gonadal & Iliac/Obturator", group: "Phase 5C Full-Body Lymphatic & Immune System", atlasKey: "FullSkeleton206", atlasId: "lumbar_l4", isTooth: false, isJaw: false };
  if (n === "Lymph_UpperLimbAxillary") return { title: "Upper Limb & Axillary Lymphatics: Berg Levels I-III (Pectoral/Sorgius, Central, Rotter, Apical), Deltopectoral, Epitrochlear & Basilic/Cephalic/Palmar Collectors", group: "Phase 5C Full-Body Lymphatic & Immune System", atlasKey: "FullSkeleton206", atlasId: "humerus", isTooth: false, isJaw: false };
  if (n === "Lymph_LowerLimbInguinal") return { title: "Lower Limb & Inguinal Lymphatics: Daseler 5-Zone Superficial & Deep Inguinal, Node of Cloquet, Popliteal Fossa & Great/Small Saphenous/Pedal Collectors", group: "Phase 5C Full-Body Lymphatic & Immune System", atlasKey: "FullSkeleton206", atlasId: "femur", isTooth: false, isJaw: false };
  if (n === "Fascia_DeepInvesting") return { title: "Deep Investing Fasciae (Thoracolumbar, Rectus Sheath, Pectoral, Brachial/Antebrachial, Fascia Lata & Crural — Live Conformal)", group: "Phase 6A Deep Fascia & Adipose System", atlasKey: "FullSkeleton206", atlasId: "sternum", isTooth: false, isJaw: false };
  if (n === "Adipose_FacialPads") return { title: "Facial Fat Compartments (Buccal Pads of Bichat, SOOF, Deep Medial Cheek, Temporal & Submental Pads)", group: "Phase 6A Deep Fascia & Adipose System", atlasKey: "CraniumMandible", atlasId: "zygomatic", isTooth: false, isJaw: false };
  if (n === "Adipose_TorsoSubcutaneous") return { title: "Torso Subcutaneous Adipose Tissue (Camper/Scarpa SAT — Live Conformal to Muscle Hypertrophy & Sex Dimorphism)", group: "Phase 6A Deep Fascia & Adipose System", atlasKey: "FullSkeleton206", atlasId: "sternum", isTooth: false, isJaw: false };
  if (n === "Adipose_MammaryCooper") return { title: "Mammary Gland (16 Fibroglandular Parenchyma Lobes, 12 Cooper Suspensory Ligaments & Dimorphic Adipose Envelope)", group: "Phase 6A Deep Fascia & Adipose System", atlasKey: "ThoracicCage", atlasId: "sternum", isTooth: false, isJaw: false };
  if (n === "Adipose_StructuralVisceralPads") return { title: "Visceral & Mechanical Fat Pads (Perirenal/Gerota, Greater Omentum, Epicardial, Retzius, Ischioanal, Hoffa Knee, Kager & Plantar Heel)", group: "Phase 6A Deep Fascia & Adipose System", atlasKey: "FullSkeleton206", atlasId: "hip_bone", isTooth: false, isJaw: false };
  if (n === "Adipose_LimbsGluteal") return { title: "Gluteal, Trochanteric & Extremity Subcutaneous Adipose (Live Conformal to Arm, Forearm, Thigh & Calf Muscles)", group: "Phase 6A Deep Fascia & Adipose System", atlasKey: "FullSkeleton206", atlasId: "femur", isTooth: false, isJaw: false };
  if (n === "Adipose_PerinealGenital") return { title: "External Perineal & Genital Adipose-Mucosal Complex (Mons Pubis, Labia Majora/Minora, Vestibule, Clitoral Complex / Male External Genitalia)", group: "Phase 6A Deep Fascia & Adipose System", atlasKey: "FullSkeleton206", atlasId: "hip_bone", isTooth: false, isJaw: false };
  if (n === "Skin_IntegumentTorso") return { title: "Torso Biological Skin Integument (Epidermis + Dermis, Fitzpatrick I-VI SSS)", group: "Phase 6B Biological Skin & Integument", atlasKey: "FullSkeleton206", atlasId: "sternum", isTooth: false, isJaw: false };
  if (n === "Skin_IntegumentLimbs") return { title: "Extremities & Gluteal Biological Skin Integument", group: "Phase 6B Biological Skin & Integument", atlasKey: "FullSkeleton206", atlasId: "femur", isTooth: false, isJaw: false };
  if (n === "Skin_IntegumentPerineal") return { title: "Perineal & Suprapubic Biological Skin Integument", group: "Phase 6B Biological Skin & Integument", atlasKey: "FullSkeleton206", atlasId: "hip_bone", isTooth: false, isJaw: false };
  if (n === "Skin_Hands") return { title: "Bilateral Fleshy 5-Finger Adult Hands & 10 Keratin Fingernails (BEXT0001)", group: "Stage 4A Fleshy Extremities & Nails", atlasKey: "HandRight27", atlasId: "hand_27", isTooth: false, isJaw: false };
  if (n === "Skin_Feet") return { title: "Bilateral Fleshy 5-Toe Adult Feet & 10 Keratin Toenails (BEXT0001)", group: "Stage 4A Fleshy Extremities & Nails", atlasKey: "FootRight26", atlasId: "foot_26", isTooth: false, isJaw: false };
  if (n === "Skin_HeadFace") return { title: "Craniofacial Skin, Auricles, Eyelids & Vermilion Lips (BFAC0001 SSM + FACS)", group: "Stage 2 Craniofacial & FACS System", atlasKey: "CraniumMandible", atlasId: "frontal_bone", isTooth: false, isJaw: false };
  if (n === "Eyes_GullstrandGlobes") return { title: "Physical Gullstrand (1911) Eyeballs (Cornea IOR 1.376, Iris, Sclera, Caruncle & Meniscus)", group: "Stage 2 Craniofacial & Optical Eyes", atlasKey: "CraniumMandible", atlasId: "sphenoid_bone", isTooth: false, isJaw: false };
  if (n === "Hair_Scalp") return { title: "Scalp Terminal Hair Clumps (Marschner R/TT/TRT Dual-Lobe Cuticle Keratin)", group: "Stage 3 Follicular Hair System", atlasKey: "CraniumMandible", atlasId: "frontal_bone", isTooth: false, isJaw: false };
  if (n === "Hair_Eyebrows") return { title: "Superciliary Eyebrow Strands (Follicle-Anchored Keratin)", group: "Stage 3 Follicular Hair System", atlasKey: "CraniumMandible", atlasId: "frontal_bone", isTooth: false, isJaw: false };
  if (n === "Hair_Eyelashes") return { title: "Upper & Lower Palpebral Eyelashes", group: "Stage 3 Follicular Hair System", atlasKey: "CraniumMandible", atlasId: "frontal_bone", isTooth: false, isJaw: false };
  if (n === "Hair_FacialBeard") return { title: "Androgenic Facial Beard & Stubble Strands", group: "Stage 3 Follicular Hair System", atlasKey: "CraniumMandible", atlasId: "mandible", isTooth: false, isJaw: false };
  if (n === "Clothing_BaseLayer") return { title: "Hannah Athletic One-Piece White Swimsuit (Stretch Elastane Base Layer)", group: "Stage 4 Real-Time Apparel System", atlasKey: "FullSkeleton206", atlasId: "sternum", isTooth: false, isJaw: false };
  if (n.startsWith("Clothing_")) return { title: n.replaceAll("_", " "), group: "Stage 4 Real-Time Apparel System", atlasKey: "FullSkeleton206", atlasId: "sternum", isTooth: false, isJaw: false };
  if (n === "Auricle_ElasticCartilage") return { title: "Bilateral External Ear Elastic Cartilage Framework (Helix, Antihelix, Concha & Tragus)", group: "Stage 4.13 Cranial Sensory Anatomy", atlasKey: "CraniumMandible", atlasId: "temporal_bone", isTooth: false, isJaw: false };
  if (n === "Lacrimal_GlandsAndDrainage") return { title: "Bilateral Lacrimal Glands (Orbital/Palpebral), 12 Ductules, Canaliculi, Sac & Nasolacrimal Duct", group: "Stage 4.10 Lacrimal & Ocular Adnexa", atlasKey: "CraniumMandible", atlasId: "lacrimal_bone", isTooth: false, isJaw: false };
  if (n === "Nasal_HyalineCartilages") return { title: "Nasal Septal, Upper Lateral, Major & Minor Alar Hyaline Cartilages", group: "Stage 4.14 Nasal Cavity & Upper Airway", atlasKey: "CraniumMandible", atlasId: "nasal_bones", isTooth: false, isJaw: false };
  if (n === "Nasal_MucosaAndTurbinates") return { title: "Erectile Nasal Turbinates (Conchae), Kiesselbach Plexus & CN I Olfactory Epithelium", group: "Stage 4.14 Nasal Cavity & Upper Airway", atlasKey: "CraniumMandible", atlasId: "inferior_nasal_concha", isTooth: false, isJaw: false };
  if (n === "Nasal_ParanasalSinuses") return { title: "4 Paired Paranasal Sinuses (Frontal, Maxillary, Ethmoidal Labyrinth & Sphenoidal)", group: "Stage 4.14 Nasal Cavity & Upper Airway", atlasKey: "CraniumMandible", atlasId: "maxilla", isTooth: false, isJaw: false };
  if (n === "Pharynx_LarynxFramework") return { title: "Dimorphic Laryngeal Cartilages (90° Male Adam's Apple / 120° Female Thyroid, Cricoid, Arytenoids & Epiglottis)", group: "Stage 4.16 Pharynx, Larynx & Glottis", atlasKey: "Hyoid", atlasId: "hyoid", isTooth: false, isJaw: false };
  if (n === "Larynx_VocalFoldsGlottis") return { title: "True Vocal Folds (Plicae vocales), Vestibular False Folds & Rima Glottidis", group: "Stage 4.16 Pharynx, Larynx & Glottis", atlasKey: "Hyoid", atlasId: "hyoid", isTooth: false, isJaw: false };
  if (n === "Pharynx_MucosaTonsils") return { title: "Nasopharynx, Oropharynx, Laryngopharynx, Torus Tubarius & Waldeyer Tonsillar Ring", group: "Stage 4.16 Pharynx, Larynx & Glottis", atlasKey: "Hyoid", atlasId: "hyoid", isTooth: false, isJaw: false };
  if (n === "Larynx_IntrinsicMuscles") return { title: "Intrinsic Laryngeal Phonation Muscles (Cricothyroid, PCA, LCA, TA & Interarytenoid)", group: "Stage 4.16 Pharynx, Larynx & Glottis", atlasKey: "Hyoid", atlasId: "hyoid", isTooth: false, isJaw: false };
  if (n === "Muscles_HeadNeck") return { title: "Temporalis, Masseter (~800 N Bite), SCM & Neck Muscles", group: "Phase 3.3 Skeletal Muscle & Tendon", atlasKey: "CraniumMandible", atlasId: "mandible", isTooth: false, isJaw: false };
  if (n === "Muscles_TrunkCore") return { title: "Pectoralis, Rectus Abdominis, Obliques, Trapezius & Lats", group: "Phase 3.3 Skeletal Muscle & Fascia", atlasKey: "ThoracicCage", atlasId: "sternum", isTooth: false, isJaw: false };
  if (n === "Muscles_UpperLimb") return { title: "Deltoid, Rotator Cuff, Biceps, Triceps & Forearm Muscles", group: "Phase 3.3 Skeletal Muscle & Tendon", atlasKey: "ForearmRight", atlasId: "humerus", isTooth: false, isJaw: false };
  if (n === "Muscles_HipThigh") return { title: "Glutes, Quadriceps, Sartorius, IT Band, Adductors & Hamstrings", group: "Phase 3.3 Skeletal Muscle & Fascia", atlasKey: "PelvisSacrum", atlasId: "hip_bone", isTooth: false, isJaw: false };
  if (n === "Muscles_LowerLeg") return { title: "Gastrocnemius, Soleus (Achilles Tendon), Tibialis & Plantar Fascia", group: "Phase 3.3 Skeletal Muscle & Tendon", atlasKey: "LowerLegRight", atlasId: "tibia", isTooth: false, isJaw: false };
  if (n.startsWith("OpenEar_") || n.startsWith("Temporal_")) return { title: n.replaceAll("_", " "), group: "Petrous Temporal Micro-Anatomy", atlasKey: "TemporalPetrousMicroRight", atlasId: "temporal_petrous_micro", isTooth: false, isJaw: false };
  if (n.startsWith("Histology_")) return { title: n.replace("Histology_", "").replace(/([a-z])([A-Z])/g, "$1 $2"), group: "Stage 4.27 Sub-mm 3D Histology", atlasKey: null, atlasId: null, isTooth: false, isJaw: false };
  return { title: n.replaceAll("_", " "), group: "Anatomical Structure", atlasKey: null, atlasId: null, isTooth: false, isJaw: false };
}

// Exact 3D Ray-Surface Part & Point Picker (skips hidden parts so users can dissect layer by layer!)
function pickMeshPoint3D(clientX, clientY) {
  const m = state.activeMesh;
  if (!m || !state.lastMvp || !state.lastModel || !state.lastJointMats || typeof canvas === "undefined" || !canvas) return null;
  const rect = canvas.getBoundingClientRect();
  const w = rect.width, h = rect.height;
  if (w <= 0 || h <= 0) return null;
  const px = clientX - rect.left, py = clientY - rect.top;
  const mvpModel = mat4Mul(state.lastMvp, state.lastModel);
  const tSex = state.sexMorph, tAge = (state.ageYears - 28.0) / (82.0 - 28.0);
  const jm = state.lastJointMats;
  const sm = state.lastSpineMats;
  const sb = state.lastSpineBounds;
  const sz = state.lastSpineZ;
  const useSpline = (m.key === "FullSkeleton206" && sm && sb);
  const isPlayMode = (typeof window !== "undefined" && typeof window.bsGetWorkspaceMode === "function" && window.bsGetWorkspaceMode() !== "atlas");
  const isXrayDraw = (state.renderMode === 1);
  const hasBonesHide = (state.showBones === false) && !isXrayDraw;
  const isPlayOpaqueSkin = isPlayMode && state.showSkin && !isXrayDraw && (state.sliceNorm >= 1.02);

  let bestZ = 1e9, bestLocal = null, bestWorld = null, bestPart = null;
  for (let pi = 0; pi < m.parts.length; ++pi) {
    const pt = m.parts[pi];
    const isOuterSkinPart = (pt.name.startsWith("Skin_") || pt.name.startsWith("Eyes_") || pt.name.startsWith("Hair_") || pt.name.startsWith("Clothing_"));
    const isRespPart = (pt.name.startsWith("Organ_Lung") || pt.name === "Organ_TracheaLarynx" || pt.name === "Organ_BronchialTree" || pt.name === "Organ_Diaphragm" || pt.name === "Organ_ParietalPleura" || pt.name.startsWith("Nasal_") || pt.name.startsWith("Pharynx_") || pt.name.startsWith("Larynx_"));
    const isHepPart = (pt.name === "Organ_Liver" || pt.name === "Organ_GallbladderBiliary" || pt.name === "Organ_PortalHepaticVessels" || pt.name === "Organ_Pancreas" || pt.name === "Organ_Spleen");
    const isGiPart = (pt.name === "Organ_UpperGI" || pt.name === "Organ_SmallIntestine" || pt.name === "Organ_LargeIntestine" || pt.name === "Organ_GiMesentery" || pt.name === "Organ_GiVessels");
    const isRenalPart = (pt.name === "Organ_Kidneys" || pt.name === "Organ_AdrenalGlands" || pt.name === "Organ_UretersBladder" || pt.name === "Organ_RenalVessels");
    const isCnsPart = (pt.name === "Organ_Cerebrum" || pt.name === "Organ_DeepBrainVentricles" || pt.name === "Organ_CerebellumBrainstem" || pt.name === "Organ_CerebralVessels" || pt.name === "Organ_MeningesDura" || pt.name === "Organ_SpinalCord" || pt.name.startsWith("Lacrimal_") || pt.name.startsWith("Auricle_"));
    const isEndoPart = (pt.name === "Organ_EndocrineGlands" || pt.name === "Organ_ReproductiveFemale" || pt.name === "Organ_ReproductiveMale");
    const isLymphPart = (pt.name.startsWith("Lymph_") || pt.name === "Organ_LymphaticSystem" || pt.name === "Organ_LymphVenousConfluence");
    const isVascPart = pt.name.startsWith("Vascular_");
    const isCardPart = pt.name.startsWith("Organ_") && !isRespPart && !isHepPart && !isGiPart && !isRenalPart && !isCnsPart && !isEndoPart && !isLymphPart;
    const isNonBonePart = isOuterSkinPart || pt.name.startsWith("Ligaments_") || pt.name.startsWith("Muscles_") || pt.name.startsWith("Fascia_") || pt.name.startsWith("Adipose_") || pt.name.startsWith("Nerves_") || pt.name.startsWith("Organ_") || isRespPart || isHepPart || isGiPart || isRenalPart || isCnsPart || isEndoPart || isLymphPart || isVascPart;
    const isBonePart = !isNonBonePart;
    const clothDetached = Boolean(window.bsRealtimeActionActive && window.bsRealtimeActionActive() && window.bsRealtimeActionController && window.bsRealtimeActionController.garment && window.bsRealtimeActionController.garment.state !== "worn");
    if (state.hiddenParts.has(pt.name) || (hasBonesHide && isBonePart) || (isPlayOpaqueSkin && !isOuterSkinPart) || (!state.showLigaments && pt.name.startsWith("Ligaments_")) || (!state.showMuscles && pt.name.startsWith("Muscles_")) || (!state.showFascia && pt.name.startsWith("Fascia_")) || (!state.showAdipose && pt.name.startsWith("Adipose_")) || (!state.showSkin && (pt.name.startsWith("Skin_") || pt.name.startsWith("Eyes_"))) || (!state.showHair && pt.name.startsWith("Hair_")) || ((!state.showClothing || clothDetached) && pt.name.startsWith("Clothing_")) || (!state.showNerves && pt.name.startsWith("Nerves_")) || (!state.showOrgans && isCardPart) || (!state.showLungs && isRespPart) || (!state.showHepatobiliary && isHepPart) || (!state.showGI && isGiPart) || (!state.showRenal && isRenalPart) || (!state.showCns && isCnsPart) || (!state.showEndocrine && isEndoPart) || (!state.showLymph && isLymphPart) || (!state.showVessels && isVascPart)) continue;
    const vEnd = pt.vStart + pt.vCount;
    // Keep fine stride=1 on small parts (teeth, ossicles, vertebrae, canals) so every individual tooth picks crisply!
    const stride = pt.vCount > 4500 ? 2 : 1;
    for (let i = pt.vStart; i < vEnd; i += stride) {
      let x = m.posF[i*3]*(1-tSex) + m.posM[i*3]*tSex + (m.posAge[i*3]-m.posF[i*3])*tAge;
      let y = m.posF[i*3+1]*(1-tSex) + m.posM[i*3+1]*tSex + (m.posAge[i*3+1]-m.posF[i*3+1])*tAge;
      let z = m.posF[i*3+2]*(1-tSex) + m.posM[i*3+2]*tSex + (m.posAge[i*3+2]-m.posF[i*3+2])*tAge;
      if (m.rigged) {
        const j = Math.round(m.jid[i]);
        let mat = jm[j];
        if (state.lastPatMats && pt.name === "Patella_L") mat = state.lastPatMats[0];
        else if (state.lastPatMats && pt.name === "Patella_R") mat = state.lastPatMats[1];
        else if (state.lastFingerMats && state.lastFingerMats.has(pt.name)) mat = state.lastFingerMats.get(pt.name);
        else if (useSpline && (j === 1 || j === 2 || j === 3)) {
          let yEff = y;
          if (j === 2 && z > sz + 0.015) yEff += Math.max(0, Math.min(0.085, (z - sz) * 0.28));
          let sf = 0;
          if (yEff <= sb[1]) sf = Math.max(0, Math.min(1, (yEff - sb[0]) / Math.max(0.02, sb[1] - sb[0]))) * 3.0;
          else if (yEff <= sb[2]) sf = 3.0 + Math.max(0, Math.min(1, (yEff - sb[1]) / Math.max(0.02, sb[2] - sb[1]))) * 5.0;
          else sf = 8.0 + Math.max(0, Math.min(1, (yEff - sb[2]) / Math.max(0.02, sb[3] - sb[2]))) * 3.0;
          mat = sm[Math.max(0, Math.min(11, Math.round(sf)))];
        }
        const p = transformPt(mat, [x, y, z]);
        x = p[0]; y = p[1]; z = p[2];
      }
      const sp = projectPt(mvpModel, [x, y, z], w, h);
      if (!sp || sp[2] < -1 || sp[2] > 1) continue;
      const d2 = (sp[0] - px) * (sp[0] - px) + (sp[1] - py) * (sp[1] - py);
      if (d2 < 196.0 && sp[2] < bestZ) {
        bestZ = sp[2];
        bestLocal = [x, y, z];
        bestWorld = transformPt(state.lastModel, [x, y, z]);
        bestPart = pt;
      }
    }
  }
  return bestLocal ? { local: bestLocal, world: bestWorld, part: bestPart } : null;
}

function openContextMenu(clientX, clientY, hit) {
  const cm = document.getElementById("ctx-menu");
  const m = state.activeMesh;
  if (!cm || !m) return;
  const pt = hit ? hit.part : null;
  const info = pt ? describePickedPart(pt.name) : { title: "Viewport Background", group: m.key, isTooth: false, isJaw: false, atlasKey: null };
  const isDentalOrSkull = info.isTooth || info.isJaw || (pt && (pt.name === "Head" || pt.name.startsWith("Molar")));
  const jawDeg = Math.round(state.jointEuler[5][0]);

  cm.innerHTML = `
    <div class="ctx-hdr">
      <strong>${info.title}</strong>
      <small>${info.group}${pt ? ` &middot; ${(pt.iCount / 3).toLocaleString()} tris` : ""}</small>
    </div>
    ${pt ? `
      <button class="ctx-btn warn" id="ctx-hide"><span>Hide "${info.title}"</span><span>&times;</span></button>
      ${info.isJaw ? `<button class="ctx-btn warn" id="ctx-hide-jaw-teeth"><span>Hide Jaw + Lower 16 Teeth</span><span>&times;</span></button>` : ""}
      ${info.isTooth && pt.name.startsWith("Tooth FDI ") ? `<button class="ctx-btn warn" id="ctx-hide-all-teeth"><span>Hide All 32 Teeth</span><span>&times;</span></button>` : ""}
      <button class="ctx-btn" id="ctx-isolate"><span>Isolate Only This Part</span><span>&#9678;</span></button>
      <button class="ctx-btn" id="ctx-focus"><span>Focus Camera Here</span><span>&#8982;</span></button>
      ${info.atlasKey && info.atlasKey !== m.key ? `<button class="ctx-btn" id="ctx-open-atlas"><span>Open High-Res Specimen</span><span>&nearr;</span></button>` : ""}
    ` : ""}
    ${state.hiddenParts.size > 0 ? `<button class="ctx-btn" id="ctx-show-all" style="color:var(--green)"><span>Show All Hidden (${state.hiddenParts.size})</span><span>&#8634;</span></button>` : ""}
    <div class="ctx-sep"></div>
    <div class="ctx-sec">Quick Parameters</div>
    ${isDentalOrSkull && m.rigged ? `
      <div class="ctx-sl">
        <label>TMJ Jaw</label>
        <input type="range" id="ctx-jaw" min="0" max="38" step="1" value="${jawDeg}"/>
        <span id="ctx-jaw-v">${jawDeg}&deg;</span>
      </div>
    ` : ""}
    <div class="ctx-sl">
      <label>Dimorphism</label>
      <input type="range" id="ctx-sex" min="-0.25" max="1.25" step="0.02" value="${state.sexMorph.toFixed(2)}"/>
      <span id="ctx-sex-v">${Math.round(state.sexMorph * 100)}%</span>
    </div>
    <div class="ctx-sl">
      <label>Age</label>
      <input type="range" id="ctx-age" min="18" max="95" step="1" value="${Math.round(state.ageYears)}"/>
      <span id="ctx-age-v">${Math.round(state.ageYears)} y</span>
    </div>
    <div class="ctx-sep"></div>
    <div class="ctx-sec">Experience Mode (Keeps Camera)</div>
    <div style="display:flex;gap:3px;padding:2px 4px">
      <button class="mini-btn ${detectUxModePreset()==="dissection"?"active":""}" data-cux="dissection" style="flex:1;font-size:9.5px">Dissection</button>
      <button class="mini-btn ${detectUxModePreset()==="living_hannah"?"active":""}" data-cux="living_hannah" style="flex:1;font-size:9.5px">Living Hannah</button>
      <button class="mini-btn ${detectUxModePreset()==="living_apartment"?"active":""}" data-cux="living_apartment" style="flex:1;font-size:9.5px">Apartment</button>
    </div>
    <div style="display:flex;gap:4px;padding:2px 4px;margin-top:3px">
      <button class="mini-btn ${state.renderMode===0?"active":""}" data-cmode="0" style="flex:1">Bone</button>
      <button class="mini-btn ${state.renderMode===1?"active":""}" data-cmode="1" style="flex:1">X-Ray</button>
      <button class="mini-btn ${state.renderMode===2?"active":""}" data-cmode="2" style="flex:1">Slice</button>
    </div>
    <div style="display:flex;gap:3px;padding:2px 4px;margin-top:3px">
      <button class="mini-btn ${state.lightPreset===0?"active":""}" data-clit="0" style="flex:1;font-size:9.5px">Studio</button>
      <button class="mini-btn ${state.lightPreset===4?"active":""}" data-clit="4" style="flex:1;font-size:9.5px">Daylight</button>
      <button class="mini-btn ${state.lightPreset===5?"active":""}" data-clit="5" style="flex:1;font-size:9.5px">Golden</button>
      <button class="mini-btn ${state.lightPreset===6?"active":""}" data-clit="6" style="flex:1;font-size:9.5px">Loft</button>
    </div>
    ${isDentalOrSkull ? `<button class="ctx-btn" id="ctx-toggle-caries" style="margin-top:3px"><span>${state.activePathos.has(9) ? "Clear Dental Caries" : "Add Dental Caries (ICDAS)"}</span><span>&#9879;</span></button>
    <button class="ctx-btn" id="ctx-toggle-plaque" style="margin-top:2px"><span>${state.activePathos.has(14) ? "Clear Plaque &amp; Tartar" : "Add Plaque &amp; Dental Calculus"}</span><span>&#9879;</span></button>` : ""}
  `;

  // Position menu cleanly inside viewport bounds
  cm.classList.add("show");
  const mw = cm.offsetWidth || 260, mh = cm.offsetHeight || 260;
  const xPos = Math.min(window.innerWidth - mw - 10, Math.max(8, clientX));
  const yPos = Math.min(window.innerHeight - mh - 10, Math.max(8, clientY));
  cm.style.left = `${xPos}px`;
  cm.style.top = `${yPos}px`;

  const bind = (id, fn) => { const b = cm.querySelector(id); if (b) b.addEventListener("click", fn); };
  bind("#ctx-hide", () => { state.hiddenParts.add(pt.name); updateHiddenPill(); closeContextMenu(); });
  bind("#ctx-hide-jaw-teeth", () => {
    state.hiddenParts.add("Jaw");
    for (const p of m.parts) if (p.name.startsWith("Tooth FDI 3") || p.name.startsWith("Tooth FDI 4")) state.hiddenParts.add(p.name);
    updateHiddenPill(); closeContextMenu();
  });
  bind("#ctx-hide-all-teeth", () => {
    for (const p of m.parts) if (p.name.startsWith("Tooth FDI ")) state.hiddenParts.add(p.name);
    updateHiddenPill(); closeContextMenu();
  });
  bind("#ctx-isolate", () => {
    state.hiddenParts.clear();
    for (const p of m.parts) if (p.name !== pt.name) state.hiddenParts.add(p.name);
    updateHiddenPill(); closeContextMenu();
  });
  bind("#ctx-focus", () => {
    if (state.camMode === "fly") setCamMode("orbit");
    if (hit && hit.world) {
      state.targetPanX = hit.world[0]; state.targetPanY = hit.world[1]; state.targetPanZ = hit.world[2];
      state.targetDist = Math.min(state.targetDist, info.isTooth ? 0.52 : 0.95);
    }
    closeContextMenu();
  });
  bind("#ctx-open-atlas", () => {
    const b = info.atlasId ? findBone(info.atlasId) : null;
    if (b) state.selectedBoneId = b.bone_id;
    selectMeshKey(info.atlasKey, b || { name: info.title });
    state.targetPanX = 0; state.targetPanY = 0; state.targetPanZ = 0; state.targetDist = 1.95;
    if (b) renderAtlasTab(b);
    renderBoneList();
    closeContextMenu();
  });
  bind("#ctx-show-all", () => { state.hiddenParts.clear(); updateHiddenPill(); closeContextMenu(); });
  bind("#ctx-toggle-caries", () => {
    togglePathologyLayer(9);
    if (state.activeTab === "patho") renderPathologyTab();
    if (state.activeTab === "stats") renderStatsTab();
    closeContextMenu();
  });
  bind("#ctx-toggle-plaque", () => {
    togglePathologyLayer(14);
    if (state.activeTab === "patho") renderPathologyTab();
    if (state.activeTab === "stats") renderStatsTab();
    closeContextMenu();
  });
  cm.querySelectorAll("[data-cux]").forEach(b => b.addEventListener("click", () => {
    applyUxModePreset(b.getAttribute("data-cux"), { preserveCamera: true });
    closeContextMenu();
  }));
  cm.querySelectorAll("[data-cmode]").forEach(b => b.addEventListener("click", () => {
    state.renderMode = parseInt(b.dataset.cmode, 10);
    document.querySelectorAll("#mode-toggle button").forEach(x => x.classList.toggle("active", parseInt(x.dataset.mode, 10) === state.renderMode));
    const sl = document.getElementById("slice-slider");
    const sv = document.getElementById("slice-val");
    if (state.renderMode === 2 && state.sliceNorm >= 1.0) {
      state.sliceNorm = 0.04; if (sl) sl.value = "0.04"; if (sv) sv.textContent = "52%";
    } else if (state.renderMode !== 2) {
      state.sliceNorm = 1.05; if (sl) sl.value = "1.05"; if (sv) sv.textContent = "Off";
    }
    closeContextMenu();
  }));
  cm.querySelectorAll("[data-clit]").forEach(b => b.addEventListener("click", () => {
    state.lightPreset = parseInt(b.dataset.clit, 10);
    if (state.activeTab === "cam") renderCamTab();
    cm.querySelectorAll("[data-clit]").forEach(x => x.classList.toggle("active", parseInt(x.dataset.clit, 10) === state.lightPreset));
  }));
  const jSl = cm.querySelector("#ctx-jaw");
  if (jSl) jSl.addEventListener("input", e => {
    const v = parseFloat(e.target.value);
    state.jointEuler[5][0] = v;
    const jv = cm.querySelector("#ctx-jaw-v");
    if (jv) jv.innerHTML = `${Math.round(v)}&deg;`;
  });
  const sSl = cm.querySelector("#ctx-sex");
  if (sSl) sSl.addEventListener("input", e => {
    state.sexMorph = parseFloat(e.target.value);
    const sexSl = document.getElementById("sex-slider");
    const sexVal = document.getElementById("sex-val");
    if (sexSl) sexSl.value = String(state.sexMorph);
    const pct = Math.round(state.sexMorph * 100);
    if (sexVal) sexVal.textContent = pct <= 0 ? `${pct}% F` : `${pct}% M`;
    const csv = cm.querySelector("#ctx-sex-v");
    if (csv) csv.textContent = `${pct}%`;
    if (typeof notifySubjectParamsChanged === "function") notifySubjectParamsChanged();
  });
  const aSl = cm.querySelector("#ctx-age");
  if (aSl) aSl.addEventListener("input", e => {
    state.ageYears = parseFloat(e.target.value);
    const ageSl = document.getElementById("age-slider");
    const ageVal = document.getElementById("age-val");
    if (ageSl) ageSl.value = String(state.ageYears);
    if (ageVal) ageVal.textContent = `${Math.round(state.ageYears)} y`;
    const cav = cm.querySelector("#ctx-age-v");
    if (cav) cav.textContent = `${Math.round(state.ageYears)} y`;
    if (typeof notifySubjectParamsChanged === "function") notifySubjectParamsChanged();
  });
}

function renderPoseTab() {
  const el = document.getElementById("tab-pose");
  if (!el) return;
  const activeUx = detectUxModePreset();
  const sliders = [
    { lbl: "Spine Flex", j: 1, ax: 0, min: -25, max: 50, sym: -1 },
    { lbl: "Spine Twist", j: 2, ax: 1, min: -35, max: 35, sym: -1 },
    { lbl: "Head Nod", j: 3, ax: 0, min: -35, max: 35, sym: -1 },
    { lbl: "Head Turn", j: 4, ax: 1, min: -55, max: 55, sym: -1 },
    { lbl: "TMJ Jaw Open", j: 5, ax: 0, min: 0, max: 38, sym: -1 },
    { lbl: "Hip L Flex", j: 14, ax: 0, min: -125, max: 25, sym: 15, symSign: 1 },
    { lbl: "Hip L Abduct", j: 14, ax: 2, min: -15, max: 55, sym: 15, symSign: -1 },
    { lbl: "Knee L Flex", j: 16, ax: 0, min: 0, max: 145, sym: 17, symSign: 1 },
    { lbl: "Ankle L Flex", j: 18, ax: 0, min: -25, max: 45, sym: 19, symSign: 1 },
    { lbl: "Shoulder L Flex", j: 8, ax: 0, min: -175, max: 45, sym: 9, symSign: 1 },
    { lbl: "Shoulder L Abd", j: 8, ax: 2, min: -35, max: 165, sym: 9, symSign: -1 },
    { lbl: "Elbow L Flex", j: 10, ax: 0, min: -145, max: 0, sym: 11, symSign: 1 },
    { lbl: "Root Tilt X", j: -1, ax: 0, min: -110, max: 110, sym: -1 },
  ];
    const isDrive = (POSE_PRESETS[state.poseName]?.anim === "drivesim");
    const ds = state.driveSpec || (state.driveSpec = makeDriveCockpitPresetJs(state.driveVehicle || "compact"));
    const dl = state.driveLiveInfo;
    const isBars = (ds.steeringKind === "handlebars");
    const driveCardHtml = isDrive ? `
    <div class="card" style="border-color:rgba(82,183,255,0.45)">
      <h3>DriveSim Vehicle Ergonomics <span style="color:#60a5fa;font-size:10px;text-transform:none">38-Bone Grip IK</span></h3>
      <div class="ctrl-row" style="margin-bottom:6px;gap:4px">
        <button class="mini-btn" data-dscam="cockpit" style="flex:1">3/4 View</button>
        <button class="mini-btn" data-dscam="hand_l" style="flex:1">5-Finger Grip</button>
        <button class="mini-btn" data-dscam="hand_r" style="flex:1">Shifter</button>
        <button class="mini-btn" data-dscam="pedals" style="flex:1">Pedals</button>
      </div>
      <div class="kv-grid" id="ds-live-kv" style="margin-bottom:7px">
        <div class="kv"><span>Steer</span><strong>${Math.round(dl.steerDeg)}&deg;</strong></div>
        <div class="kv"><span>Palm Err L/R</span><strong>${dl.palmErrL.toFixed(1)} / ${dl.palmErrR.toFixed(1)} mm</strong></div>
        <div class="kv"><span>Grip L / R</span><strong>${dl.gripL} / ${dl.gripR}</strong></div>
        <div class="kv"><span>Pedals C/B/T</span><strong>${Math.round(dl.clutch01*100)}/${Math.round(dl.brake01*100)}/${Math.round(dl.throttle01*100)}%</strong></div>
      </div>
      <div class="ctrl-row" style="margin-bottom:5px">
        <label><input type="checkbox" id="ds-auto" ${state.driveAutoAnim ? "checked" : ""}/> Live Drive Loop</label>
        <label><input type="checkbox" id="ds-props" ${state.driveShowProps ? "checked" : ""}/> 3D Hardware</label>
        <label><input type="checkbox" id="ds-rhd" ${ds.rightHandDrive ? "checked" : ""}/> RHD</label>
      </div>
      <div class="ctrl-row" style="margin-bottom:4px">
        <label style="min-width:58px">Steering</label>
        <select id="ds-steer-kind" style="flex:1">
          <option value="wheel" ${ds.steeringKind==="wheel"?"selected":""}>Circular Wheel (Car / Bus / Rally)</option>
          <option value="yoke" ${ds.steeringKind==="yoke"?"selected":""}>Butterfly Yoke (Formula / GT)</option>
          <option value="handlebars" ${ds.steeringKind==="handlebars"?"selected":""}>Swept Handlebars (Motorcycle)</option>
        </select>
      </div>
      <div class="ctrl-row" style="margin-bottom:4px">
        <label style="min-width:58px">Shifter</label>
        <select id="ds-shift-kind" style="flex:1">
          <option value="h_pattern" ${ds.shifterKind==="h_pattern"?"selected":""}>Console H-Pattern (Manual)</option>
          <option value="bus_tall" ${ds.shifterKind==="bus_tall"?"selected":""}>Tall Floor Bus Lever</option>
          <option value="rally_seq" ${ds.shifterKind==="rally_seq"?"selected":""}>Upright Rally Sequential Stick</option>
          <option value="paddles" ${ds.shifterKind==="paddles"?"selected":""}>Behind-Wheel Shift Paddles</option>
          <option value="foot_toe" ${ds.shifterKind==="foot_toe"?"selected":""}>Motorcycle Foot Toe Lever</option>
        </select>
      </div>
      <div class="ctrl-row" style="margin-bottom:6px">
        <label style="min-width:58px">Pedals</label>
        <select id="ds-pedal-kind" style="flex:1">
          <option value="three_pedal" ${ds.pedalLayout==="three_pedal"?"selected":""}>3-Pedal Hanging (Clutch/Brake/Gas)</option>
          <option value="two_pedal" ${ds.pedalLayout==="two_pedal"?"selected":""}>2-Pedal Auto / Formula Racing</option>
          <option value="bus_floor" ${ds.pedalLayout==="bus_floor"?"selected":""}>3-Pedal Bus Floor-Hinged</option>
          <option value="moto_pegs" ${ds.pedalLayout==="moto_pegs"?"selected":""}>Motorcycle Rearset Pegs + Toe</option>
        </select>
      </div>
      <div class="j-row">
        <label>${isBars ? "Bar Width" : "Wheel Dia"}</label>
        <input type="range" id="ds-size-sl" min="${isBars?480:260}" max="${isBars?820:540}" step="5" value="${Math.round(isBars ? ds.handlebarHalfWidthM*2000 : ds.wheelRadiusM*2000)}"/>
        <span id="ds-size-v">${Math.round(isBars ? ds.handlebarHalfWidthM*2000 : ds.wheelRadiusM*2000)} mm</span>
      </div>
      ${!isBars ? `<div class="j-row">
        <label>Wheel Tilt</label>
        <input type="range" id="ds-tilt-sl" min="10" max="62" step="1" value="${Math.round(ds.wheelTiltDeg)}"/>
        <span id="ds-tilt-v">${Math.round(ds.wheelTiltDeg)}&deg;</span>
      </div>` : ""}
      <div class="j-row">
        <label>Seat Recline</label>
        <input type="range" id="ds-recline-sl" min="-30" max="36" step="1" value="${Math.round(ds.backrestReclineDeg)}"/>
        <span id="ds-recline-v">${Math.round(ds.backrestReclineDeg)}&deg;</span>
      </div>
      ${!state.driveAutoAnim ? `
      <div class="j-row" style="margin-top:5px">
        <label>Manual Steer</label>
        <input type="range" id="ds-m-steer" min="${isBars?-34:-320}" max="${isBars?34:320}" step="2" value="${Math.round(state.driveManual.steerDeg)}"/>
        <span id="ds-m-steer-v">${Math.round(state.driveManual.steerDeg)}&deg;</span>
      </div>
      <div class="j-row">
        <label>Shift Hand</label>
        <input type="range" id="ds-m-shift" min="0" max="1" step="0.02" value="${state.driveManual.shift01.toFixed(2)}"/>
        <span id="ds-m-shift-v">${Math.round(state.driveManual.shift01*100)}%</span>
      </div>
      <div class="ctrl-row" style="margin-bottom:4px">
        <label style="min-width:58px">Gear</label>
        <select id="ds-m-gear" style="flex:1">
          ${[[0,"Neutral"],[1,"1st Gear"],[2,"2nd Gear"],[3,"3rd Gear"],[4,"4th Gear"],[5,"5th Gear"],[6,"6th Gear"],[7,"Reverse"]].map(([g,lbl]) => `<option value="${g}" ${state.driveManual.gear===g?"selected":""}>${lbl}</option>`).join("")}
        </select>
      </div>
      <div class="j-row">
        <label>Clutch / Brk</label>
        <input type="range" id="ds-m-clutch" min="0" max="1" step="0.02" value="${state.driveManual.clutch01.toFixed(2)}" style="flex:1"/>
        <input type="range" id="ds-m-brake" min="0" max="1" step="0.02" value="${state.driveManual.brake01.toFixed(2)}" style="flex:1"/>
        <span id="ds-m-cb-v">${Math.round(state.driveManual.clutch01*100)}/${Math.round(state.driveManual.brake01*100)}</span>
      </div>
      <div class="j-row">
        <label>Throttle</label>
        <input type="range" id="ds-m-throt" min="0" max="1" step="0.02" value="${state.driveManual.throttle01.toFixed(2)}"/>
        <span id="ds-m-throt-v">${Math.round(state.driveManual.throttle01*100)}%</span>
      </div>` : `<p class="note" style="margin-top:4px">Uncheck <b>Live Drive Loop</b> to manually scrub steering, gear shifts &amp; pedals, or adjust any cockpit dimension live!</p>`}
    </div>` : "";
  el.innerHTML = `
    <div class="card">
      <h3>Mode &amp; Layer Presets <span style="font-size:9.5px;text-transform:none;color:var(--accent)">Camera Preserved</span></h3>
      <div class="pose-grid">
        ${Object.values(UX_MODE_PRESETS).map(p => `
          <button class="pose-btn ${activeUx === p.id ? "active" : ""}" data-ux-preset="${p.id}">
            ${p.label}<small>${p.sub}</small>
          </button>
        `).join("")}
      </div>
    </div>
    <div class="card">
      <h3>Clinical, Everyday &amp; DriveSim Poses <button class="mini-btn" id="btn-reset-pose">Reset</button></h3>
      <div class="pose-grid">
        ${Object.entries(POSE_PRESETS).map(([k, p]) => `
          <button class="pose-btn ${state.poseName === k ? "active" : ""}" data-pose="${k}">
            ${p.name}<small>${p.sub}</small>
          </button>
        `).join("")}
      </div>
    </div>
    ${driveCardHtml}
    <div class="card">
      <h3>Animation &amp; Physiology</h3>
      <div class="ctrl-row">
        <button class="mini-btn ${state.playing ? "active" : ""}" id="btn-play">${state.playing ? "Pause (Space)" : "Play (Space)"}</button>
        <label><input type="checkbox" id="chk-breath" ${state.breathing ? "checked" : ""}/> Breathing</label>
        <label><input type="checkbox" id="chk-sym" ${state.symmetricJoints ? "checked" : ""}/> Sym L=R</label>
      </div>
      <div class="j-row">
        <label>Speed</label>
        <input type="range" id="anim-speed" min="0.1" max="2.2" step="0.05" value="${state.animSpeed}"/>
        <span id="anim-speed-v">${state.animSpeed.toFixed(1)}&times;</span>
      </div>
      <div class="ctrl-row" style="margin-top:4px;margin-bottom:4px">
        <label><input type="checkbox" id="chk-colguard" ${state.selfCollisionGuard ? "checked" : ""}/> Capsule Hitboxes</label>
        <span id="col-guard-lbl" style="font-size:10px;color:${state.lastCollisionLabel.startsWith("Deflected") ? "var(--amber)" : "var(--green)"}">${state.lastCollisionLabel}</span>
      </div>
      <div class="ctrl-row" style="margin-top:4px;margin-bottom:0">
        <button class="mini-btn" id="btn-save-pose">Save Pose</button>
        <button class="mini-btn" id="btn-load-pose">Load Saved</button>
      </div>
    </div>
    <div class="card">
      <h3>Live 20-Joint Kinematics (ROM)</h3>
      ${sliders.map((s, idx) => {
        const v = s.j < 0 ? state.rootRot[s.ax] : state.jointEuler[s.j][s.ax];
        const nearLim = (Math.abs(v - s.min) < 4 || Math.abs(v - s.max) < 4);
        return `<div class="j-row">
          <label>${s.lbl}</label>
          <input type="range" class="j-sl" data-idx="${idx}" min="${s.min}" max="${s.max}" step="1" value="${Math.round(v)}"/>
          <span class="${nearLim ? "rom-warn" : ""}" id="jv-${idx}">${Math.round(v)}&deg;</span>
        </div>`;
      }).join("")}
      <p class="note" style="margin-top:5px">Live morphing: drag <b>Dimorphism (F&harr;M)</b> or <b>Age</b> while Walking or in Lithotomy!</p>
    </div>
  `;
  el.querySelectorAll("[data-ux-preset]").forEach(b => b.addEventListener("click", () => {
    applyUxModePreset(b.getAttribute("data-ux-preset"), { preserveCamera: true });
  }));
  el.querySelectorAll(".pose-btn[data-pose]").forEach(b => b.addEventListener("click", () => applyPosePreset(b.dataset.pose)));
  el.querySelectorAll("[data-dscam]").forEach(b => b.addEventListener("click", () => focusDriveSimCamera(b.dataset.dscam)));
  const dsAuto = el.querySelector("#ds-auto");
  if (dsAuto) dsAuto.addEventListener("change", e => { state.driveAutoAnim = e.target.checked; renderPoseTab(); });
  const dsProps = el.querySelector("#ds-props");
  if (dsProps) dsProps.addEventListener("change", e => { state.driveShowProps = e.target.checked; });
  const dsRhd = el.querySelector("#ds-rhd");
  if (dsRhd) dsRhd.addEventListener("change", e => { if (state.driveSpec) state.driveSpec.rightHandDrive = e.target.checked; });
  const dsStK = el.querySelector("#ds-steer-kind");
  if (dsStK) dsStK.addEventListener("change", e => { if (state.driveSpec) { state.driveSpec.steeringKind = e.target.value; renderPoseTab(); } });
  const dsShK = el.querySelector("#ds-shift-kind");
  if (dsShK) dsShK.addEventListener("change", e => { if (state.driveSpec) { state.driveSpec.shifterKind = e.target.value; renderPoseTab(); } });
  const dsPdK = el.querySelector("#ds-pedal-kind");
  if (dsPdK) dsPdK.addEventListener("change", e => { if (state.driveSpec) { state.driveSpec.pedalLayout = e.target.value; renderPoseTab(); } });
  const dsSz = el.querySelector("#ds-size-sl");
  if (dsSz) dsSz.addEventListener("input", e => {
    const mm = parseFloat(e.target.value);
    if (state.driveSpec) {
      if (state.driveSpec.steeringKind === "handlebars") state.driveSpec.handlebarHalfWidthM = mm / 2000.0;
      else state.driveSpec.wheelRadiusM = mm / 2000.0;
    }
    const sp = el.querySelector("#ds-size-v"); if (sp) sp.textContent = `${Math.round(mm)} mm`;
  });
  const dsTilt = el.querySelector("#ds-tilt-sl");
  if (dsTilt) dsTilt.addEventListener("input", e => {
    const v = parseFloat(e.target.value);
    if (state.driveSpec) state.driveSpec.wheelTiltDeg = v;
    const sp = el.querySelector("#ds-tilt-v"); if (sp) sp.innerHTML = `${Math.round(v)}&deg;`;
  });
  const dsRec = el.querySelector("#ds-recline-sl");
  if (dsRec) dsRec.addEventListener("input", e => {
    const v = parseFloat(e.target.value);
    if (state.driveSpec) state.driveSpec.backrestReclineDeg = v;
    const sp = el.querySelector("#ds-recline-v"); if (sp) sp.innerHTML = `${Math.round(v)}&deg;`;
  });
  const dsMS = el.querySelector("#ds-m-steer");
  if (dsMS) dsMS.addEventListener("input", e => {
    state.driveManual.steerDeg = parseFloat(e.target.value);
    const sp = el.querySelector("#ds-m-steer-v"); if (sp) sp.innerHTML = `${Math.round(state.driveManual.steerDeg)}&deg;`;
  });
  const dsMSh = el.querySelector("#ds-m-shift");
  if (dsMSh) dsMSh.addEventListener("input", e => {
    state.driveManual.shift01 = parseFloat(e.target.value);
    const sp = el.querySelector("#ds-m-shift-v"); if (sp) sp.textContent = `${Math.round(state.driveManual.shift01*100)}%`;
  });
  const dsMG = el.querySelector("#ds-m-gear");
  if (dsMG) dsMG.addEventListener("change", e => { state.driveManual.gear = parseInt(e.target.value, 10); });
  const dsMCl = el.querySelector("#ds-m-clutch"), dsMBr = el.querySelector("#ds-m-brake");
  const updCB = () => { const sp = el.querySelector("#ds-m-cb-v"); if (sp) sp.textContent = `${Math.round(state.driveManual.clutch01*100)}/${Math.round(state.driveManual.brake01*100)}`; };
  if (dsMCl) dsMCl.addEventListener("input", e => { state.driveManual.clutch01 = parseFloat(e.target.value); updCB(); });
  if (dsMBr) dsMBr.addEventListener("input", e => { state.driveManual.brake01 = parseFloat(e.target.value); updCB(); });
  const dsMTh = el.querySelector("#ds-m-throt");
  if (dsMTh) dsMTh.addEventListener("input", e => {
    state.driveManual.throttle01 = parseFloat(e.target.value);
    const sp = el.querySelector("#ds-m-throt-v"); if (sp) sp.textContent = `${Math.round(state.driveManual.throttle01*100)}%`;
  });
  const onP = (sel, ev, fn) => { const n = el.querySelector(sel); if (n) n.addEventListener(ev, fn); };
  onP("#btn-reset-pose", "click", () => applyPosePreset("standing"));
  onP("#btn-play", "click", () => { state.playing = !state.playing; renderPoseTab(); });
  onP("#chk-breath", "change", e => { state.breathing = e.target.checked; });
  onP("#chk-sym", "change", e => { state.symmetricJoints = e.target.checked; });
  onP("#chk-colguard", "change", e => { state.selfCollisionGuard = e.target.checked; renderPoseTab(); });
  onP("#anim-speed", "input", e => {
    state.animSpeed = parseFloat(e.target.value);
    const sp = el.querySelector("#anim-speed-v");
    if (sp) sp.innerHTML = `${state.animSpeed.toFixed(1)}&times;`;
  });
  onP("#btn-save-pose", "click", () => {
    localStorage.setItem("bs_saved_pose_v1", JSON.stringify({
      poseName: state.poseName, rootRot: state.rootRot, rootY: state.rootY,
      jointEuler: state.jointEuler, sexMorph: state.sexMorph, ageYears: state.ageYears,
    }));
    const fps = document.getElementById("hud-fps");
    if (fps) fps.textContent = "Pose Saved to Browser";
  });
  onP("#btn-load-pose", "click", () => {
    const raw = localStorage.getItem("bs_saved_pose_v1");
    if (!raw) return;
    const d = JSON.parse(raw);
    state.poseName = d.poseName || "standing";
    state.rootRot = d.rootRot || [0,0,0];
    state.rootY = d.rootY || 0;
    if (d.jointEuler) state.jointEuler = d.jointEuler;
    if (typeof d.sexMorph === "number") {
      state.sexMorph = d.sexMorph;
      const sx = document.getElementById("sex-slider"); if (sx) sx.value = String(d.sexMorph);
    }
    if (typeof d.ageYears === "number") {
      state.ageYears = d.ageYears;
      const ag = document.getElementById("age-slider"); if (ag) ag.value = String(d.ageYears);
    }
    updateHudBanner(state.currentMeshKey === "FullSkeleton206" ? { name: "Complete 206-Bone Rigged CT Skeleton" } : findBone(state.selectedBoneId));
    renderPoseTab();
  });
  el.querySelectorAll(".j-sl").forEach(inp => {
    inp.addEventListener("input", e => {
      const s = sliders[parseInt(inp.dataset.idx, 10)];
      const val = parseFloat(e.target.value);
      if (s.j < 0) state.rootRot[s.ax] = val;
      else {
        state.jointEuler[s.j][s.ax] = val;
        if (state.symmetricJoints && s.sym >= 0) state.jointEuler[s.sym][s.ax] = val * s.symSign;
      }
      const sp = el.querySelector(`#jv-${inp.dataset.idx}`);
      sp.innerHTML = `${Math.round(val)}&deg;`;
      sp.classList.toggle("rom-warn", Math.abs(val - s.min) < 4 || Math.abs(val - s.max) < 4);
    });
  });
}

function renderCamTab() {
  const el = document.getElementById("tab-cam");
  if (!el) return;
  const activeUx = detectUxModePreset();
  const activeReg = state.activeFocusRegion || "";
  const trackOpts = [
    [0, "Pelvis / Birth Canal"], [2, "Thorax / Ribcage"], [4, "Cranium"], [5, "TMJ Jaw & 32 Teeth"],
    [14, "Left Hip"], [16, "Left Knee"], [13, "Right Hand (27 Bones)"], [19, "Right Foot (28 Bones)"],
  ];
  el.innerHTML = `
    <div class="card">
      <h3>Anatomical Camera Focus <button class="mini-btn" id="btn-cam-reset-top">Full (R)</button></h3>
      <div class="pose-grid" style="margin-bottom:6px">
        ${Object.values(UX_CAMERA_REGIONS).map(r => `
          <button class="pose-btn ${activeReg === r.id ? "active" : ""}" data-ux-focus="${r.id}">
            ${r.label}<small>Smooth Orbit Transition</small>
          </button>
        `).join("")}
      </div>
      <div style="display:flex;gap:4px;flex-wrap:wrap">
        ${Object.values(UX_MODE_PRESETS).map(p => `
          <button class="mini-btn ${activeUx === p.id ? "active" : ""}" data-ux-preset="${p.id}" style="flex:1;font-size:9.5px">${p.short}</button>
        `).join("")}
      </div>
    </div>
    <div class="card">
      <h3>Studio Lighting &amp; Photorealism</h3>
      <div class="pose-grid" style="margin-bottom:6px">
        <button class="pose-btn ${state.lightPreset===0?"active":""}" data-lpre-lit="0">Photo Studio<small>Softbox + AgX</small></button>
        <button class="pose-btn ${state.lightPreset===1?"active":""}" data-lpre-lit="1">Museum Warm<small>Chiaroscuro</small></button>
        <button class="pose-btn ${state.lightPreset===2?"active":""}" data-lpre-lit="2">Surgical OR<small>6200K Crisp</small></button>
        <button class="pose-btn ${state.lightPreset===3?"active":""}" data-lpre-lit="3">Lab Bright<small>White Cyclorama</small></button>
        <button class="pose-btn ${state.lightPreset===4?"active":""}" data-lpre-lit="4">Overcast Window<small>6000K Daylight IBL</small></button>
        <button class="pose-btn ${state.lightPreset===5?"active":""}" data-lpre-lit="5">Golden Hour<small>3800K Sun + Sky</small></button>
        <button class="pose-btn ${state.lightPreset===6?"active":""}" data-lpre-lit="6">Industrial Loft<small>Clerestory + Warm</small></button>
      </div>
      <div class="ctrl-row" style="margin-bottom:6px">
        <label>Quality:</label>
        <div class="seg" id="gfx-qual-seg">
          <button data-q="ultra" class="${state.gfxQuality==="ultra"?"active":""}">Ultra</button>
          <button data-q="balanced" class="${state.gfxQuality==="balanced"?"active":""}">Balanced</button>
          <button data-q="fast" class="${state.gfxQuality==="fast"?"active":""}">Fast</button>
        </div>
      </div>
      <div class="j-row">
        <label>Light Angle</label>
        <input type="range" id="lit-yaw-sl" min="-180" max="180" step="2" value="${Math.round(state.lightYawDeg)}"/>
        <span id="lit-yaw-v">${Math.round(state.lightYawDeg)}&deg;</span>
      </div>
      <div class="j-row">
        <label>Exposure EV</label>
        <input type="range" id="lit-exp-sl" min="0.65" max="1.55" step="0.02" value="${state.exposure.toFixed(2)}"/>
        <span id="lit-exp-v">${state.exposure.toFixed(2)}</span>
      </div>
      <div class="j-row">
        <label>SSAO Depth</label>
        <input type="range" id="lit-ao-sl" min="0.0" max="1.6" step="0.05" value="${state.ssaoStrength.toFixed(2)}"/>
        <span id="lit-ao-v">${state.ssaoStrength.toFixed(2)}</span>
      </div>
    </div>
    <div class="card">
      <h3>Camera Director</h3>
      <div class="j-row">
        <label>Lens FOV</label>
        <input type="range" id="fov-sl" min="18" max="75" step="1" value="${state.fovDeg}"/>
        <span id="fov-v">${state.fovDeg}&deg;</span>
      </div>
      <div class="j-row">
        <label>Fly Speed</label>
        <input type="range" id="fly-sl" min="0.2" max="4.0" step="0.1" value="${state.flySpeed}"/>
        <span id="fly-v">${state.flySpeed.toFixed(1)}</span>
      </div>
      <div class="ctrl-row" style="margin-top:6px">
        <label>Track Target:</label>
        <select id="track-sel">
          ${trackOpts.map(([id, nm]) => `<option value="${id}" ${state.trackJointId === id ? "selected" : ""}>${nm}</option>`).join("")}
        </select>
      </div>
      <div class="ctrl-row">
        <label><input type="checkbox" id="chk-floor" ${state.showStudioFloor ? "checked" : ""}/> Shadow Floor</label>
        <label><input type="checkbox" id="chk-grid" ${state.showFloorGrid ? "checked" : ""}/> Metric Grid</label>
        <button class="mini-btn" id="btn-cam-reset">Reset (R)</button>
      </div>
    </div>
    <div class="card">
      <h3>3D Millimeter Caliper (Ruler)</h3>
      <p class="note">Activate <b>Ruler (mm)</b> and click any 2 points on the CT bones to measure exact 3D clinical distance in millimeters.</p>
      <div class="ctrl-row" style="margin-top:7px;margin-bottom:0">
        <button class="mini-btn ${state.rulerMode ? "active" : ""}" id="btn-ruler2">${state.rulerMode ? "Ruler Active" : "Enable Ruler"}</button>
        <button class="mini-btn" id="btn-ruler-clr">Clear Points</button>
      </div>
    </div>
    <div class="card">
      <h3>Controls &amp; Shortcuts</h3>
      <p class="note">
        <span class="kbd">Left Drag</span> Orbit / Look &middot; <span class="kbd">Right / Shift+Drag</span> Pan<br/>
        <span class="kbd">Wheel</span> Zoom &middot; <span class="kbd">WASD + Q/E</span> Free-Fly 6-DoF<br/>
        <span class="kbd">Shift</span> Fast fly &middot; <span class="kbd">Alt</span> Micro-mm precision<br/>
        <span class="kbd">Space</span> Play/Pause &middot; <span class="kbd">O</span> Ortho/Persp &middot; <span class="kbd">R</span> Reset<br/>
        <span class="kbd">1..8</span> Instant Pose Presets
      </p>
    </div>
  `;
  el.querySelectorAll("[data-ux-focus]").forEach(b => b.addEventListener("click", () => {
    focusAnatomicalRegion(b.getAttribute("data-ux-focus"));
  }));
  el.querySelectorAll("[data-ux-preset]").forEach(b => b.addEventListener("click", () => {
    applyUxModePreset(b.getAttribute("data-ux-preset"), { preserveCamera: true });
  }));
  const topReset = el.querySelector("#btn-cam-reset-top");
  if (topReset) topReset.addEventListener("click", () => focusAnatomicalRegion("full"));
  el.querySelectorAll("[data-lpre-lit]").forEach(b => b.addEventListener("click", () => {
    state.lightPreset = parseInt(b.dataset.lpreLit, 10);
    renderCamTab();
  }));
  el.querySelectorAll("#gfx-qual-seg button").forEach(b => b.addEventListener("click", () => {
    state.gfxQuality = b.dataset.q;
    renderCamTab();
  }));
  const onC = (sel, ev, fn) => { const n = el.querySelector(sel); if (n) n.addEventListener(ev, fn); };
  onC("#lit-yaw-sl", "input", e => {
    state.lightYawDeg = parseFloat(e.target.value);
    const sp = el.querySelector("#lit-yaw-v"); if (sp) sp.innerHTML = `${Math.round(state.lightYawDeg)}&deg;`;
  });
  onC("#lit-exp-sl", "input", e => {
    state.exposure = parseFloat(e.target.value);
    const sp = el.querySelector("#lit-exp-v"); if (sp) sp.textContent = state.exposure.toFixed(2);
  });
  onC("#lit-ao-sl", "input", e => {
    state.ssaoStrength = parseFloat(e.target.value);
    const sp = el.querySelector("#lit-ao-v"); if (sp) sp.textContent = state.ssaoStrength.toFixed(2);
  });
  onC("#fov-sl", "input", e => {
    state.fovDeg = parseFloat(e.target.value);
    const sp = el.querySelector("#fov-v"); if (sp) sp.innerHTML = `${state.fovDeg}&deg;`;
  });
  onC("#fly-sl", "input", e => {
    state.flySpeed = parseFloat(e.target.value);
    const sp = el.querySelector("#fly-v"); if (sp) sp.textContent = state.flySpeed.toFixed(1);
  });
  onC("#track-sel", "change", e => {
    state.trackJointId = parseInt(e.target.value, 10);
    setCamMode("track");
  });
  onC("#chk-floor", "change", e => { state.showStudioFloor = e.target.checked; });
  onC("#chk-grid", "change", e => { state.showFloorGrid = e.target.checked; });
  onC("#btn-cam-reset", "click", resetCamera);
  onC("#btn-ruler2", "click", toggleRuler);
  onC("#btn-ruler-clr", "click", () => { state.rulerPts = []; });
}

function renderAtlasTab(bone) {
  const el = (typeof document !== "undefined") ? document.getElementById("tab-atlas") : null;
  if (!el || !bone) return;
  const m = state.activeMesh;
  const dimsF = m ? `${m.sizeMmF[0].toFixed(1)} &times; ${m.sizeMmF[1].toFixed(1)} &times; ${m.sizeMmF[2].toFixed(1)} mm` : "-";
  const dimsM = m ? `${m.sizeMmM[0].toFixed(1)} &times; ${m.sizeMmM[1].toFixed(1)} &times; ${m.sizeMmM[2].toFixed(1)} mm` : "-";
  const tris = m ? (m.numIndices / 3).toLocaleString() : "-";
  el.innerHTML = `
    <div class="card">
      <h2>${bone.name}</h2>
      <div class="latin">${bone.latin_name}</div>
      <div class="kv-grid">
        <div class="kv"><span>FMA ID</span><strong>${bone.fma_id}</strong></div>
        <div class="kv"><span>Count</span><strong>${bone.canonical_count > 0 ? bone.canonical_count : "Sub-bone / Dental"}</strong></div>
        <div class="kv"><span>Female CT</span><strong>${dimsF}</strong></div>
        <div class="kv"><span>Male CT</span><strong>${dimsM}</strong></div>
        <div class="kv"><span>Triangles</span><strong>${tris}</strong></div>
        <div class="kv"><span>Rigged</span><strong>${m && m.rigged ? "20-Joint GPU Rig" : "Static Isolated"}</strong></div>
      </div>
      ${bone.notes ? `<p class="note" style="margin-top:7px">${bone.notes}</p>` : ""}
    </div>
    <div class="card">
      <h3><span>Micro-Osteology Surgical Views (<span style="text-transform:none">125 &mu;m</span>)</span></h3>
      <div class="pose-grid">
        <button class="mini-btn active" id="btn-micro-petrous" style="padding:5px">Petrous Pyramid (125 &mu;m)</button>
        <button class="mini-btn active" id="btn-micro-base" style="padding:5px">Skull Base (25+ Canals)</button>
        <button class="mini-btn active" id="btn-micro-molar" style="padding:5px">Molar Caries (FDI 46)</button>
        <button class="mini-btn active" id="btn-micro-femur" style="padding:5px">Femur Ward's Triangle</button>
        <button class="mini-btn active" id="btn-micro-l4int" style="padding:5px">L4 Vertebra Cutaway</button>
        <button class="mini-btn active" id="btn-micro-triq" style="padding:5px">Pyramidal (Triquetrum)</button>
      </div>
      <p class="note" style="margin-top:5px">
        <b style="color:#f5cc3d">Gold</b> CN I-XII / IAN &middot; <b style="color:#e0383e">Red</b> Carotid/VA/Nutrient &middot;
        <b style="color:#4885f7">Blue</b> Sinuses &middot; <b style="color:#3ed4dc">Cyan</b> 125 &mu;m Labyrinth &middot;
        <b style="color:#e65568">Pink</b> Dental Pulp &middot; <b style="color:#ff8438">Amber/Dark</b> Caries &middot;
        Switch to <b>X-Ray</b> or <b>Slice</b> to inspect inside!
      </p>
    </div>
    <div class="card">
      <h3><span>3D Cellular &amp; Histological Micro-Units (<span style="text-transform:none">3 &mu;m &ndash; 1.8 mm</span>)</span></h3>
      <div class="pose-grid">
        <button class="mini-btn active" id="btn-histo-nephron" style="padding:5px">Renal Nephron (1.8 mm)</button>
        <button class="mini-btn active" id="btn-histo-lobule" style="padding:5px">Hepatic Lobule (1.2 mm)</button>
        <button class="mini-btn active" id="btn-histo-villus" style="padding:5px">Intestinal Villus (900 &mu;m)</button>
        <button class="mini-btn active" id="btn-histo-islet" style="padding:5px">Islet of Langerhans (450 &mu;m)</button>
        <button class="mini-btn active" id="btn-histo-sarcomere" style="padding:5px">Sarcomere &amp; NMJ (3.2 &mu;m)</button>
      </div>
      <p class="note" style="margin-top:5px">
        Cutaway functional tissue units: Bowman's capsule &amp; glomerular tuft, 6 portal triads &amp; sinusoids,
        brush-border enterocytes &amp; milky lacteal, &beta;/&alpha;/&delta; islet cells, and sliding-filament actin/myosin + ACh vesicles.
      </p>
    </div>
    <div class="card">
      <h3>Landmarks &amp; Apertures</h3>
      <div class="tags">${bone.landmarks.map(l => `<span class="tag">${l}</span>`).join("")}</div>
    </div>
    <div class="card">
      <h3>1-to-1 Reference Models</h3>
      <div class="ext-links">
        <a class="ext-btn" href="${bone.wikipedia_url}" target="_blank" rel="noopener"><span>Wikipedia Osteology</span><span>&nearr;</span></a>
        <a class="ext-btn" href="${bone.bodyparts3d_reference_url}" target="_blank" rel="noopener"><span>BodyParts3D Reference (CC-BY-SA)</span><span>&nearr;</span></a>
        <a class="ext-btn" href="https://doi.org/10.5281/zenodo.22833546" target="_blank" rel="noopener"><span>OpenSkeleton 102-Adult CT (CC-BY-4.0)</span><span>&nearr;</span></a>
      </div>
    </div>
    <div class="card">
      <h3>Curated Peer-Reviewed Papers</h3>
      <div class="ext-links">
        ${bone.curated_papers.map(p => `
          <a class="paper-link" href="${p.url}" target="_blank" rel="noopener">
            ${p.title}<small>${p.pmcid ? p.pmcid + " &middot; " : ""}${p.doi ? "DOI: " + p.doi : "Open Access"}</small>
          </a>
        `).join("")}
      </div>
    </div>
  `;
  const btnPet = el.querySelector("#btn-micro-petrous");
  if (btnPet) btnPet.addEventListener("click", () => {
    state.selectedBoneId = "temporal_petrous_micro";
    const b = findBone("temporal_petrous_micro");
    selectMeshKey("TemporalPetrousMicroRight", b);
    state.targetYaw = 1.95; state.targetPitch = 0.36; state.targetDist = 1.85;
    state.targetPanX = 0; state.targetPanY = 0; state.targetPanZ = 0;
    renderAtlasTab(b);
    renderBoneList();
  });
  const btnBase = el.querySelector("#btn-micro-base");
  if (btnBase) btnBase.addEventListener("click", () => {
    state.selectedBoneId = "cranial_base_canals";
    const b = findBone("cranial_base_canals");
    selectMeshKey("CranialBaseCanals", b);
    state.targetYaw = 0.0; state.targetPitch = 1.32; state.targetDist = 2.05;
    state.targetPanX = 0; state.targetPanY = 0; state.targetPanZ = 0;
    renderAtlasTab(b);
    renderBoneList();
  });
  const btnMolar = el.querySelector("#btn-micro-molar");
  if (btnMolar) btnMolar.addEventListener("click", () => {
    state.selectedBoneId = "molar_caries_fdi46";
    const b = findBone("molar_caries_fdi46");
    selectMeshKey("MolarCariesSpecimen", b);
    state.targetYaw = 0.35; state.targetPitch = 0.24; state.targetDist = 1.90;
    state.targetPanX = 0; state.targetPanY = 0; state.targetPanZ = 0;
    renderAtlasTab(b);
    renderBoneList();
  });
  const btnFemur = el.querySelector("#btn-micro-femur");
  if (btnFemur) btnFemur.addEventListener("click", () => {
    state.selectedBoneId = "femur_proximal_trabecular";
    const b = findBone("femur_proximal_trabecular");
    selectMeshKey("FemurProximalTrabecular", b);
    state.targetYaw = 0.14; state.targetPitch = 0.06; state.targetDist = 2.05;
    state.targetPanX = 0; state.targetPanY = 0; state.targetPanZ = 0;
    renderAtlasTab(b);
    renderBoneList();
  });
  const btnL4Int = el.querySelector("#btn-micro-l4int");
  if (btnL4Int) btnL4Int.addEventListener("click", () => {
    state.selectedBoneId = "vertebra_l4_internal";
    const b = findBone("vertebra_l4_internal");
    selectMeshKey("VertebraL4Internal", b);
    state.targetYaw = 0.56; state.targetPitch = 0.28; state.targetDist = 2.25;
    state.targetPanX = 0; state.targetPanY = 0; state.targetPanZ = 0;
    renderAtlasTab(b);
    renderBoneList();
  });
  const btnTriq = el.querySelector("#btn-micro-triq");
  if (btnTriq) btnTriq.addEventListener("click", () => {
    state.selectedBoneId = "triquetrum";
    const b = findBone("triquetrum");
    selectMeshKey("TriquetrumRight", b);
    state.targetYaw = 0.42; state.targetPitch = 0.24; state.targetDist = 2.75;
    state.targetPanX = 0; state.targetPanY = 0; state.targetPanZ = 0;
    renderAtlasTab(b);
    renderBoneList();
  });
  const HISTO_META = {
    "btn-histo-nephron": {
      key: "HistologyRenalNephron", yaw: 0.28, pitch: 0.14, dist: 1.95,
      meta: {
        name: "Renal Nephron & Glomerular Corpuscle (1.8 mm)", latin_name: "Nephronum & Corpusculum renale",
        fma_id: "FMA17640", canonical_count: 0,
        notes: "Cutaway Bowman's capsule exposing fenestrated glomerular capillary tuft, afferent/efferent arterioles, juxtaglomerular apparatus, PCT, Loop of Henle, DCT, collecting duct & vasa recta hairpin plexus.",
        landmarks: ["Bowman's Capsule", "Glomerular Capillary Tuft", "Afferent/Efferent Arterioles", "PCT & DCT", "Loop of Henle", "Vasa Recta", "Collecting Duct"],
        wikipedia_url: "https://en.wikipedia.org/wiki/Nephron",
        bodyparts3d_reference_url: "https://lifesciencedb.jp/bp3d/",
        curated_papers: [{ title: "Kriz & Kaissling: Structural Organization of the Mammalian Kidney", url: "https://doi.org/10.1016/B978-0-12-381462-3.00020-3", doi: "10.1016/B978-0-12-381462-3.00020-3" }]
      }
    },
    "btn-histo-lobule": {
      key: "HistologyHepaticLobule", yaw: 0.44, pitch: 0.36, dist: 1.90,
      meta: {
        name: "Hexagonal Hepatic Lobule (1.2 mm Kiernan Prism)", latin_name: "Lobulus hepatis",
        fma_id: "FMA14517", canonical_count: 0,
        notes: "Classic 6-sided hepatic lobule with 120-deg anterior wedge cutaway exposing the central hepatic venule, 6 corner portal triads (hepatic artery, portal vein, interlobular bile duct), radiating hepatocyte plates, sinusoids & bile canaliculi.",
        landmarks: ["Central Hepatic Venule", "6 Portal Triads", "Radiating Hepatocyte Plates", "Fenestrated Sinusoids", "Bile Canaliculi", "Glisson Fibrous Septa"],
        wikipedia_url: "https://en.wikipedia.org/wiki/Lobules_of_liver",
        bodyparts3d_reference_url: "https://lifesciencedb.jp/bp3d/",
        curated_papers: [{ title: "Kiernan (1833) & Rappaport Acinus: Hepatic Microarchitecture", url: "https://en.wikipedia.org/wiki/Lobules_of_liver", doi: "" }]
      }
    },
    "btn-histo-villus": {
      key: "HistologyIntestinalVillus", yaw: 0.34, pitch: 0.16, dist: 1.92,
      meta: {
        name: "Duodenal Intestinal Villus & Crypts of Lieberkuhn (900 um)", latin_name: "Villus intestinalis & Glandula intestinalis",
        fma_id: "FMA15072", canonical_count: 0,
        notes: "Cutaway absorptive villus flanked by two Crypts of Lieberkuhn and muscularis mucosae, revealing columnar enterocytes, brush-border microvilli, goblet cells, subepithelial capillary arcade and central milky lacteal (Celiac Marsh 0-3 model).",
        landmarks: ["Columnar Enterocytes", "Brush-Border Microvilli", "Goblet Cells", "Central Milky Lacteal", "Capillary Arcade", "Crypts of Lieberkuhn"],
        wikipedia_url: "https://en.wikipedia.org/wiki/Intestinal_villus",
        bodyparts3d_reference_url: "https://lifesciencedb.jp/bp3d/",
        curated_papers: [{ title: "Marsh (1992): Gluten, MHC and Small Intestinal Mucosa Grading", url: "https://pubmed.ncbi.nlm.nih.gov/1737608/", doi: "" }]
      }
    },
    "btn-histo-islet": {
      key: "HistologyPancreaticIslet", yaw: 0.36, pitch: 0.22, dist: 1.92,
      meta: {
        name: "Pancreatic Islet of Langerhans & Exocrine Acini (450 um)", latin_name: "Insula pancreatica",
        fma_id: "FMA16016", canonical_count: 0,
        notes: "Endocrine pancreatic micro-organ showing central insulin-producing beta cells, peripheral glucagon alpha mantle, somatostatin delta cells, fenestrated islet capillaries, and surrounding exocrine acinar rosettes & ducts (T1DM beta depletion model).",
        landmarks: ["Beta Cells (Insulin Core)", "Alpha Cells (Glucagon Mantle)", "Delta Cells (Somatostatin)", "Islet Capillary Plexus", "Exocrine Acinar Rosettes", "Intercalated Ducts"],
        wikipedia_url: "https://en.wikipedia.org/wiki/Pancreatic_islets",
        bodyparts3d_reference_url: "https://lifesciencedb.jp/bp3d/",
        curated_papers: [{ title: "Brissova et al.: Assessment of Human Pancreatic Islet Architecture", url: "https://pubmed.ncbi.nlm.nih.gov/15972213/", doi: "" }]
      }
    },
    "btn-histo-sarcomere": {
      key: "HistologySarcomereNmj", yaw: 0.26, pitch: 0.22, dist: 2.00,
      meta: {
        name: "Skeletal Muscle Sarcomere & Neuromuscular Junction (3.2 um)", latin_name: "Sarcomerum & Junctio neuromuscularis",
        fma_id: "FMA67450", canonical_count: 0,
        notes: "Myofibrillar contractile unit from Z-disc to Z-disc: central M-line, hexagonal thick myosin lattice with cross-bridge heads, interdigitating thin actin filaments, sarcoplasmic reticulum + T-tubule triads, and motor end-plate with ACh synaptic vesicles.",
        landmarks: ["Z-Discs & M-Line", "Thick Myosin Cross-Bridges", "Thin Actin Filaments", "Sarcoplasmic Reticulum & T-Tubules", "Motor Axon Terminal", "ACh Synaptic Vesicles"],
        wikipedia_url: "https://en.wikipedia.org/wiki/Sarcomere",
        bodyparts3d_reference_url: "https://lifesciencedb.jp/bp3d/",
        curated_papers: [{ title: "Huxley & Niedergerke (1954): Sliding-Filament Mechanism", url: "https://doi.org/10.1038/173971a0", doi: "10.1038/173971a0" }]
      }
    }
  };
  for (const [btnId, cfg] of Object.entries(HISTO_META)) {
    const btn = el.querySelector("#" + btnId);
    if (btn) btn.addEventListener("click", () => {
      selectMeshKey(cfg.key, cfg.meta);
      state.targetYaw = cfg.yaw; state.targetPitch = cfg.pitch; state.targetDist = cfg.dist;
      state.targetPanX = 0; state.targetPanY = 0; state.targetPanZ = 0;
      renderAtlasTab(cfg.meta);
    });
  }
}

function renderBoneList() {
  const list = (typeof document !== "undefined") ? document.getElementById("bone-list") : null;
  if (!list || !state.atlas || !Array.isArray(state.atlas.bones)) return;
  const q = (state.searchText || "").trim().toLowerCase();
  const filtered = state.atlas.bones.filter(b => {
    if (state.regionFilter !== "All" && b.region !== state.regionFilter) return false;
    if (!q) return true;
    return b.name.toLowerCase().includes(q) || b.latin_name.toLowerCase().includes(q) ||
           b.fma_id.toLowerCase().includes(q) || b.landmarks.some(l => l.toLowerCase().includes(q));
  });
  list.innerHTML = filtered.map(b => `
    <div class="bone-item ${b.bone_id === state.selectedBoneId && state.currentMeshKey !== "FullSkeleton206" ? "active" : ""}" data-id="${b.bone_id}">
      <div class="b-name">${b.name}</div>
      <div class="b-sub"><span>${b.latin_name}</span><span>${b.fma_id}</span></div>
    </div>
  `).join("");
  list.querySelectorAll(".bone-item").forEach(el => {
    el.addEventListener("click", () => {
      state.selectedBoneId = el.dataset.id;
      const bone = findBone(state.selectedBoneId);
      selectMeshKey(bone.isolation_mesh_key, bone);
      renderAtlasTab(bone);
      renderBoneList();
      if (state.activeTab !== "atlas" && bone.isolation_mesh_key !== "CraniumMandible") switchTab("atlas");
    });
  });
}

