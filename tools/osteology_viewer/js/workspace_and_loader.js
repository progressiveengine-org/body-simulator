// SPDX-License-Identifier: AGPL-3.0-only
// 3-Mode Workspace Switcher, Toolbar Quick Layer/Inspector Controls & Progressive BSZ Stream Loader
"use strict";

function setElClass(el, cls, on) {
  if (!el || !el.classList) return;
  if (on) el.classList.add(cls);
  else el.classList.remove(cls);
}

// 3-Mode Top Workspace Switcher (Anatomy Atlas | Physics & Action Studio | Living Apartment)
// and Toolbar Quick Layer / Wheel / Inspector Controls
if (typeof state.showBones !== "boolean") state.showBones = true;
let _wsMode = "atlas";
let _wsSyncing = false;
let _wsInspectorOpenInPlay = false;
let _wsAtlasExteriorPrefs = {
  showSkin: Boolean(state.showSkin),
  showAdipose: Boolean(state.showAdipose),
  showFascia: Boolean(state.showFascia),
  showHair: Boolean(state.showHair),
  showClothing: Boolean(state.showClothing),
  showMuscles: Boolean(state.showMuscles),
  showBones: state.showBones !== false,
};
let _wsAtlasSubjectPrefs = {
  sexMode: state.sexMode,
  sexMorph: state.sexMorph,
  ageYears: state.ageYears,
  heightM: state.heightM,
  physBodyFat: state.physBodyFat,
  genotypePresetId: state.genotypePresetId || "canonical_female_23",
};

// Gate the clinical Skin Breach diagnostic banner so it ONLY displays in Anatomy Atlas mode
if (typeof updateContainmentPill === "function" && !updateContainmentPill.__bsPlayGated) {
  const _origUpdateContainmentPill = updateContainmentPill;
  updateContainmentPill = function () {
    const pill = document.getElementById("containment-pill");
    if (_wsMode !== "atlas") {
      if (pill && pill.classList) pill.classList.remove("show", "warn", "ok");
      return;
    }
    return _origUpdateContainmentPill.apply(this, arguments);
  };
  updateContainmentPill.__bsPlayGated = true;
}

function syncLayerButtons() {
  const syncHdr = (id, on) => { const el = document.getElementById(id); setElClass(el, "active", Boolean(on)); };
  syncHdr("btn-skin", state.showSkin);
  syncHdr("btn-adipose", state.showAdipose);
  syncHdr("btn-fascia", state.showFascia);
  syncHdr("btn-hair", state.showHair);
  syncHdr("btn-clothing", state.showClothing);
  syncHdr("btn-muscles", state.showMuscles);
  if (window.bsRealtimeActionController && window.bsRealtimeActionController.garment) {
    window.bsRealtimeActionController.garment.enabled = Boolean(state.showClothing);
    const gv = document.getElementById("rt-garm-vis");
    if (gv) gv.textContent = state.showClothing ? "Suit: On" : "Suit: Off";
  }
  if (typeof updateContainmentPill === "function") updateContainmentPill();
  if (state.activeTab === "genotype" && typeof renderGenotypeTab === "function") renderGenotypeTab();
  if (state.activeTab === "stats" && typeof renderStatsTab === "function") renderStatsTab();
  syncQuickLayerPill();
}

function applyHannahLivingExterior() {
  state.showSkin = true;
  state.showAdipose = false;
  state.showFascia = false;
  state.showHair = true;
  state.showClothing = true;
  state.showMuscles = false;
  // Automatically hide skeletal bones behind living skin in Studio/Apartment unless X-Ray is active
  state.showBones = (state.renderMode === 1);
  // Activate Hannah Moeller (22y F, blue eyes, blonde hair, 1.69 m, 19.5% body fat) when entering Studio / Apartment
  if (!state.genotypePresetId || state.genotypePresetId === "canonical_female_23" || state.genotypePresetId === "hannah_moeller") {
    if (typeof applyGenotypePreset === "function") {
      applyGenotypePreset("hannah_moeller");
    } else {
      state.genotypePresetId = "hannah_moeller";
      state.ageYears = 22.0;
    }
  }
  state.sexMode = "female";
  state.sexMorph = 0.0;
  state.ageYears = 22.0;
  state.heightM = 1.69;
  state.physBodyFat = 0.195;
  state._lastCmpSig = "";
  const ageSl = document.getElementById("age-slider");
  const ageVal = document.getElementById("age-val");
  const sexSl = document.getElementById("sex-slider");
  const sexVal = document.getElementById("sex-val");
  if (ageSl) ageSl.value = "22";
  if (ageVal) ageVal.textContent = "22 y";
  if (sexSl) sexSl.value = "0.0";
  if (sexVal) sexVal.textContent = "0% F";
  if (window.bsRealtimeActionController && window.bsRealtimeActionController.garment) {
    window.bsRealtimeActionController.garment.enabled = true;
  }
}

function applyModeExteriorTransition(prevMode, nextMode) {
  const wasAtlas = (prevMode === "atlas");
  const isAtlas = (nextMode === "atlas");
  if (wasAtlas && !isAtlas) {
    _wsAtlasExteriorPrefs = {
      showSkin: Boolean(state.showSkin),
      showAdipose: Boolean(state.showAdipose),
      showFascia: Boolean(state.showFascia),
      showHair: Boolean(state.showHair),
      showClothing: Boolean(state.showClothing),
      showMuscles: Boolean(state.showMuscles),
      showBones: state.showBones !== false,
    };
    _wsAtlasSubjectPrefs = {
      sexMode: state.sexMode,
      sexMorph: state.sexMorph,
      ageYears: state.ageYears,
      heightM: state.heightM,
      physBodyFat: state.physBodyFat,
      genotypePresetId: state.genotypePresetId || "canonical_female_23",
    };
    _wsInspectorOpenInPlay = false;
    applyHannahLivingExterior();
    syncLayerButtons();
  } else if (!wasAtlas && isAtlas) {
    _wsInspectorOpenInPlay = false;
    state.showSkin = Boolean(_wsAtlasExteriorPrefs.showSkin);
    state.showAdipose = Boolean(_wsAtlasExteriorPrefs.showAdipose);
    state.showFascia = Boolean(_wsAtlasExteriorPrefs.showFascia);
    state.showHair = Boolean(_wsAtlasExteriorPrefs.showHair);
    state.showClothing = Boolean(_wsAtlasExteriorPrefs.showClothing);
    state.showMuscles = Boolean(_wsAtlasExteriorPrefs.showMuscles);
    state.showBones = _wsAtlasExteriorPrefs.showBones !== false;
    if (_wsAtlasSubjectPrefs.genotypePresetId && typeof applyGenotypePreset === "function") {
      applyGenotypePreset(_wsAtlasSubjectPrefs.genotypePresetId);
    }
    state.sexMode = _wsAtlasSubjectPrefs.sexMode || "quartet";
    state.sexMorph = Number.isFinite(_wsAtlasSubjectPrefs.sexMorph) ? _wsAtlasSubjectPrefs.sexMorph : 0.0;
    state.ageYears = Number.isFinite(_wsAtlasSubjectPrefs.ageYears) ? _wsAtlasSubjectPrefs.ageYears : 23.0;
    state.heightM = Number.isFinite(_wsAtlasSubjectPrefs.heightM) ? _wsAtlasSubjectPrefs.heightM : 1.74;
    if (Number.isFinite(_wsAtlasSubjectPrefs.physBodyFat)) state.physBodyFat = _wsAtlasSubjectPrefs.physBodyFat;
    state._lastCmpSig = "";
    const ageSl = document.getElementById("age-slider");
    const ageVal = document.getElementById("age-val");
    if (ageSl) ageSl.value = String(Math.round(state.ageYears));
    if (ageVal) ageVal.textContent = `${Math.round(state.ageYears)} y`;
    syncLayerButtons();
  }
}

function syncQuickLayerPill() {
  const pill = document.getElementById("bs-quick-layer-pill");
  if (!pill) return;
  const inPlay = (_wsMode === "studio" || _wsMode === "apartment");
  setElClass(pill, "show", inPlay);
  const bSkin = document.getElementById("ql-skin");
  const bMus = document.getElementById("ql-muscles");
  const bSkel = document.getElementById("ql-skeleton");
  const bXray = document.getElementById("ql-xray");
  const bInsp = document.getElementById("ql-inspector");
  const hasExterior = Boolean(state.showSkin || state.showHair || state.showClothing);
  const isSkelOnly = (state.showBones !== false) && !hasExterior && !state.showMuscles && !state.showFascia && !state.showAdipose;
  setElClass(bSkin, "active", hasExterior);
  setElClass(bMus, "active", Boolean(state.showMuscles));
  setElClass(bSkel, "active", isSkelOnly);
  setElClass(bXray, "active", state.renderMode === 1);
  setElClass(bInsp, "active", Boolean(_wsInspectorOpenInPlay));
}

function applyWorkspaceLayout() {
  const appEl = document.querySelector(".app");
  if (appEl) {
    const isAtlas = (_wsMode === "atlas");
    const hideSidebars = (!isAtlas && !_wsInspectorOpenInPlay);
    setElClass(appEl, "ws-play-mode", !isAtlas);
    setElClass(appEl, "ws-hide-right", hideSidebars);
    setElClass(appEl, "ws-hide-left", hideSidebars);
  }
  const contPill = document.getElementById("containment-pill");
  if (_wsMode !== "atlas") {
    if (contPill && contPill.classList) contPill.classList.remove("show", "warn", "ok");
  } else if (typeof updateContainmentPill === "function") {
    updateContainmentPill();
  }
  document.querySelectorAll("#bs-workspace-mode-bar button[data-wsmode]").forEach(b => {
    const on = (b.dataset.wsmode === _wsMode);
    setElClass(b, "active", on);
    if (typeof b.setAttribute === "function") b.setAttribute("aria-selected", on ? "true" : "false");
  });
  document.querySelectorAll("#sex-toggle button").forEach(b => {
    setElClass(b, "active", b.dataset.sex === state.sexMode);
  });
  syncQuickLayerPill();
  if (typeof resize === "function") resize();
  if (typeof window !== "undefined" && typeof window.dispatchEvent === "function" && typeof Event === "function") {
    window.dispatchEvent(new Event("resize"));
  }
  if (typeof requestAnimationFrame === "function") {
    requestAnimationFrame(() => { if (typeof resize === "function") resize(); });
  }
}

function toggleInspectorInPlay(forceVal) {
  if (_wsMode === "atlas") {
    _wsInspectorOpenInPlay = false;
    applyWorkspaceLayout();
    return true;
  }
  _wsInspectorOpenInPlay = (typeof forceVal === "boolean") ? forceVal : !_wsInspectorOpenInPlay;
  applyWorkspaceLayout();
  return _wsInspectorOpenInPlay;
}

function handleQuickLayerAction(kind) {
  const inPlay = (_wsMode === "studio" || _wsMode === "apartment");
  if (kind === "skin") {
    const nextExt = !(state.showSkin || state.showHair || state.showClothing);
    state.showSkin = nextExt;
    state.showAdipose = false;
    state.showHair = nextExt;
    state.showClothing = nextExt;
    if (nextExt) {
      state.showMuscles = false;
      state.showBones = inPlay ? (state.renderMode === 1) : (state.showBones !== false);
    } else {
      state.showBones = true;
    }
    syncLayerButtons();
  } else if (kind === "muscles") {
    const nextMus = !state.showMuscles;
    state.showMuscles = nextMus;
    if (nextMus) {
      state.showSkin = false;
      state.showAdipose = false;
      state.showHair = false;
      state.showClothing = false;
      state.showBones = true;
    } else if (!state.showSkin) {
      state.showBones = true;
    }
    syncLayerButtons();
  } else if (kind === "skeleton") {
    const isSkelOnly = (state.showBones !== false) && !state.showSkin && !state.showMuscles && !state.showFascia && !state.showAdipose && !state.showHair && !state.showClothing;
    if (!isSkelOnly) {
      state._prevSoftLayers = {
        skin: state.showSkin, muscles: state.showMuscles, fascia: state.showFascia,
        adipose: state.showAdipose, hair: state.showHair, clothing: state.showClothing,
        bones: state.showBones !== false,
      };
      state.showSkin = state.showMuscles = state.showFascia = state.showAdipose = state.showHair = state.showClothing = false;
      state.showBones = true;
    } else {
      const prev = state._prevSoftLayers || { skin: true, muscles: false, fascia: false, adipose: false, hair: true, clothing: true, bones: false };
      state.showSkin = Boolean(prev.skin); state.showMuscles = Boolean(prev.muscles);
      state.showFascia = Boolean(prev.fascia); state.showAdipose = Boolean(prev.adipose);
      state.showHair = Boolean(prev.hair); state.showClothing = Boolean(prev.clothing);
      state.showBones = (inPlay && state.showSkin && state.renderMode !== 1) ? false : (prev.bones !== false);
    }
    syncLayerButtons();
  } else if (kind === "xray") {
    const nextMode = (state.renderMode === 1) ? 0 : 1;
    const mBtn = document.querySelector('#mode-toggle button[data-mode="' + nextMode + '"]');
    if (mBtn && typeof mBtn.click === "function") mBtn.click();
    else { state.renderMode = nextMode; }
    state.showBones = (state.renderMode === 1) ? true : (inPlay && state.showSkin ? false : true);
    syncQuickLayerPill();
  } else if (kind === "wheel") {
    if (window.bsRadialActionWheel && typeof window.bsRadialActionWheel.toggle === "function") {
      window.bsRadialActionWheel.toggle();
    }
  } else if (kind === "inspector") {
    toggleInspectorInPlay();
  }
}

function setWorkspaceMode(mode) {
  const norm = (mode === "anatomy") ? "atlas" : mode;
  const next = (norm === "studio" || norm === "apartment") ? norm : "atlas";
  if (_wsSyncing) return _wsMode;
  _wsSyncing = true;
  try {
    const prevMode = _wsMode;
    _wsMode = next;
    if (prevMode !== next) _wsInspectorOpenInPlay = false;
    const aptW = (typeof window.bsApartmentWorld !== "undefined" && window.bsApartmentWorld) ? window.bsApartmentWorld : null;
    const setRt = (typeof window.bsRealtimeActionSetEnabled === "function")
      ? window.bsRealtimeActionSetEnabled
      : (typeof window.bsRealtimeToggleWasd === "function" ? window.bsRealtimeToggleWasd : null);

    // Run exterior/subject transition BEFORE activating apartment so sexMode is already "female"
    applyModeExteriorTransition(prevMode, next);

    if (next === "atlas") {
      if (aptW) {
        if (typeof aptW.setAutonomousAI === "function" && aptW.isAutonomousAI && aptW.isAutonomousAI()) aptW.setAutonomousAI(false);
        if (typeof aptW.toggleApartment === "function" && aptW.isEnabled && aptW.isEnabled()) aptW.toggleApartment(false);
      }
      if (setRt) setRt(false);
      if (typeof window.bsRealtimeToggleActionsHud === "function") window.bsRealtimeToggleActionsHud(false);
      if (window.bsRadialActionWheel && typeof window.bsRadialActionWheel.close === "function") window.bsRadialActionWheel.close();
      if (state.keysDown && state.keysDown.clear) state.keysDown.clear();
    } else if (next === "studio") {
      if (aptW) {
        if (typeof aptW.setAutonomousAI === "function" && aptW.isAutonomousAI && aptW.isAutonomousAI()) aptW.setAutonomousAI(false);
        if (typeof aptW.toggleApartment === "function" && aptW.isEnabled && aptW.isEnabled()) aptW.toggleApartment(false);
      }
      if (setRt) setRt(true);
    } else if (next === "apartment") {
      if (aptW) {
        if (prevMode !== "apartment" && typeof aptW.setCutawayWalls === "function") aptW.setCutawayWalls(true);
        if (typeof aptW.toggleApartment === "function" && !(aptW.isEnabled && aptW.isEnabled())) {
          aptW.toggleApartment(true);
        }
      }
      if (setRt && !(typeof window.bsRealtimeActionActive === "function" && window.bsRealtimeActionActive())) {
        setRt(true);
      }
      if (prevMode !== "apartment" && typeof state !== "undefined") {
        if (state.camMode === "fly" && typeof setCamMode === "function") setCamMode("orbit");
        state.targetYaw = -0.34;
        state.targetPitch = 0.72;
        state.targetDist = 6.9;
        while (state.yaw - state.targetYaw > Math.PI) state.yaw -= Math.PI * 2;
        while (state.yaw - state.targetYaw < -Math.PI) state.yaw += Math.PI * 2;
        state.targetPanY = 0.14;
      }
    }
    applyWorkspaceLayout();
  } finally {
    _wsSyncing = false;
  }
  return _wsMode;
}

function syncWorkspaceModeFromState() {
  if (_wsSyncing) return _wsMode;
  const prevMode = _wsMode;
  const aptOn = Boolean(typeof window.bsApartmentWorld !== "undefined" && window.bsApartmentWorld && window.bsApartmentWorld.isEnabled && window.bsApartmentWorld.isEnabled());
  const rtOn = Boolean(typeof window.bsRealtimeActionActive === "function" && window.bsRealtimeActionActive());
  _wsMode = aptOn ? "apartment" : (rtOn ? "studio" : "atlas");
  if (_wsMode !== prevMode) applyModeExteriorTransition(prevMode, _wsMode);
  applyWorkspaceLayout();
  return _wsMode;
}

window.bsSetWorkspaceMode = setWorkspaceMode;
window.bsGetWorkspaceMode = () => _wsMode;
window.bsSyncWorkspaceModeFromState = syncWorkspaceModeFromState;
window.bsSyncQuickLayerPill = syncQuickLayerPill;
window.bsToggleInspector = toggleInspectorInPlay;
window.bsIsInspectorOpen = () => (_wsMode === "atlas" || _wsInspectorOpenInPlay);

function bindWorkspaceControls() {
  const wsBar = document.getElementById("bs-workspace-mode-bar");
  if (wsBar) {
    wsBar.querySelectorAll("button[data-wsmode]").forEach(btn => {
      btn.addEventListener("click", e => {
        if (e && e.__bsHandled) return;
        if (e) e.__bsHandled = true;
        if (e && typeof e.stopPropagation === "function") e.stopPropagation();
        setWorkspaceMode(btn.dataset.wsmode || btn.getAttribute("data-wsmode"));
      });
    });
    wsBar.addEventListener("click", e => {
      if (e && e.__bsHandled) return;
      const b = e && e.target && typeof e.target.closest === "function" ? e.target.closest("button[data-wsmode]") : null;
      if (b) {
        if (e) e.__bsHandled = true;
        setWorkspaceMode(b.dataset.wsmode || b.getAttribute("data-wsmode"));
      }
    });
  }
  const qlPill = document.getElementById("bs-quick-layer-pill");
  if (qlPill) {
    qlPill.querySelectorAll("button[data-qlayer]").forEach(btn => {
      btn.addEventListener("click", e => {
        if (e && e.__bsHandled) return;
        if (e) e.__bsHandled = true;
        if (e && typeof e.stopPropagation === "function") e.stopPropagation();
        handleQuickLayerAction(btn.dataset.qlayer || btn.getAttribute("data-qlayer"));
      });
    });
    qlPill.addEventListener("click", e => {
      if (e && e.__bsHandled) return;
      const b = e && e.target && typeof e.target.closest === "function" ? e.target.closest("button[data-qlayer]") : null;
      if (b) {
        if (e) e.__bsHandled = true;
        handleQuickLayerAction(b.dataset.qlayer || b.getAttribute("data-qlayer"));
      }
    });
  }
  syncLayerButtons();
  applyWorkspaceLayout();
}
bindWorkspaceControls();

document.querySelectorAll(".cam-btns button[data-cam]").forEach(btn => {
  btn.addEventListener("click", () => {
    const c = btn.dataset.cam;
    if (state.camMode === "fly") setCamMode("orbit");
    state.targetPanX = 0; state.targetPanY = 0; state.targetPanZ = 0;
    if (c === "iso") { state.targetYaw = 0.42; state.targetPitch = 0.16; state.targetDist = 2.85; }
    else if (c === "front") { state.targetYaw = 0.0; state.targetPitch = 0.0; state.targetDist = 2.85; }
    else if (c === "back") { state.targetYaw = Math.PI; state.targetPitch = 0.0; state.targetDist = 2.85; }
    else if (c === "left") { state.targetYaw = Math.PI * 0.5; state.targetPitch = 0.0; state.targetDist = 2.85; }
    else if (c === "right") { state.targetYaw = -Math.PI * 0.5; state.targetPitch = 0.0; state.targetDist = 2.85; }
    else if (c === "top") { state.targetYaw = 0.0; state.targetPitch = 1.42; state.targetDist = 2.85; }
    else if (c === "full") {
      state.targetYaw = 0.24; state.targetPitch = 0.08; state.targetDist = 2.85;
      selectMeshKey("FullSkeleton206", { name: "Complete 206-Bone Rigged CT Skeleton" });
      renderBoneList();
    }
  });
});

const APP_VERSION = "v266";
const btnFastGpu = document.getElementById("btn-fast-gpu");
if (btnFastGpu) {
  setElClass(btnFastGpu, "active", state.fastGpuMode);
  btnFastGpu.addEventListener("click", () => {
    state.fastGpuMode = !state.fastGpuMode;
    try { localStorage.setItem("bs_fast_gpu", state.fastGpuMode ? "1" : "0"); } catch (_) {}
    setElClass(btnFastGpu, "active", state.fastGpuMode);
    const h = startProg(VS, state.fastGpuMode ? FS_LITE : FS, state.fastGpuMode ? "PBR_LITE" : "PBR");
    try {
      prog = finishProg(h);
      loc = getMainLocs(prog);
    } catch (e) {
      console.warn("Shader switch failed, keeping active program:", e);
    }
  });
}
const APP_BUILD_SHA = "__BS_BUILD_SHA__";
const APP_BUILD_DATE = "__BS_BUILD_DATE__";
const HAS_BUILD_SHA = Boolean(APP_BUILD_SHA && !APP_BUILD_SHA.startsWith("__BS_"));
const HAS_BUILD_DATE = Boolean(APP_BUILD_DATE && !APP_BUILD_DATE.startsWith("__BS_"));
const APP_BUILD_DATE_STR = HAS_BUILD_DATE ? APP_BUILD_DATE : "2027-01-02";
const APP_BUILD_META = HAS_BUILD_SHA ? `${APP_BUILD_DATE_STR} · ${APP_BUILD_SHA}` : APP_BUILD_DATE_STR;
const APP_BUILD_TAG = HAS_BUILD_SHA ? `${APP_VERSION} (${APP_BUILD_META})` : `${APP_VERSION} · ${APP_BUILD_META}`;
const APP_HDR_LABEL = `${APP_VERSION} · ${APP_BUILD_META}`;
const LOADER_VQ = `?v=${APP_VERSION}`;
{
  const hv = document.getElementById("hdr-version");
  const lv = document.getElementById("load-ver-pill");
  const lf = document.getElementById("load-ver-foot");
  const bf = document.getElementById("load-build-foot");
  if (hv) { hv.textContent = APP_HDR_LABEL; hv.title = `Body Simulator ${APP_BUILD_TAG}`; }
  if (lv) lv.textContent = APP_BUILD_TAG;
  if (lf) lf.textContent = `Body Simulator ${APP_BUILD_TAG}`;
  if (bf) bf.textContent = `Build ${APP_BUILD_DATE_STR} | WebGL2 Studio | AGPL-3.0`;
}
let loaderTimerId = null;
let loaderStartedAt = 0;
let loaderLastChunkAt = 0;
let loaderAbortCtrl = null;
let loaderPendingAction = null;
const loaderWaits = new Map();
let loaderWaitSeq = 0;
const FETCH_HEADER_TIMEOUT_MS = 20000;
const FETCH_MAX_ATTEMPTS = 3;
const DOWNLOAD_STALL_ABORT_S = 30;

function fmtDuration(sec) {
  const s = Math.max(0, Math.floor(sec));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
}

function fmtRate(bytesPerSec) {
  if (!isFinite(bytesPerSec) || bytesPerSec <= 0) return "--";
  if (bytesPerSec >= 1048576) return `${(bytesPerSec / 1048576).toFixed(2)} MiB/s`;
  return `${(bytesPerSec / 1024).toFixed(0)} KiB/s`;
}

function setLoaderStep(idx, status, metaText) {
  const el = document.getElementById(`lstep-${idx}`);
  const m = document.getElementById(`lstep-${idx}-m`);
  if (!el) return;
  el.className = `load-step ${status || ""}`;
  const ic = el.querySelector(".load-step-ic");
  if (ic) {
    ic.textContent = status === "done" ? "\u2713" : (status === "err" ? "!" : (status === "active" ? "\u25B6" : "\u2022"));
  }
  if (m && metaText !== undefined) m.textContent = metaText;
}

function showLoader(title, sub, allowCancel) {
  const ov = document.getElementById("loading-overlay");
  if (!ov) return;
  ov.classList.remove("hidden");
  document.getElementById("load-title").textContent = title;
  document.getElementById("load-sub").textContent = sub;
  document.getElementById("load-pct").textContent = "0%";
  document.getElementById("load-bar-fill").style.width = "2%";
  document.getElementById("load-bytes").textContent = "Preparing request...";
  document.getElementById("load-speed-eta").textContent = "Elapsed 00:00";
  document.getElementById("load-spin").className = "load-spin";
  document.getElementById("load-dot").className = "load-dot";
  document.getElementById("load-activity-txt").textContent = "Connecting to server...";
  const errBox = document.getElementById("load-err-box");
  errBox.className = "load-err-box";
  errBox.textContent = "";
  const acts = document.getElementById("load-actions");
  acts.className = allowCancel ? "load-actions show" : "load-actions";
  document.getElementById("load-retry-btn").style.display = "none";
  document.getElementById("load-cancel-btn").style.display = allowCancel ? "inline-block" : "none";
  loaderStartedAt = performance.now();
  loaderLastChunkAt = loaderStartedAt;
  loaderWaits.clear();
  startLoaderTicker();
}

function startLoaderTicker() {
  if (loaderTimerId) clearInterval(loaderTimerId);
  loaderTimerId = setInterval(() => {
    const now = performance.now();
    const elapsedEl = document.getElementById("load-speed-eta");
    if (elapsedEl) elapsedEl.textContent = `Elapsed ${fmtDuration((now - loaderStartedAt) / 1000)}`;
    if (loaderWaits.size === 0) return;
    let oldest = null;
    loaderWaits.forEach(w => { if (!oldest || w.since < oldest.since) oldest = w; });
    const waitedS = (now - oldest.since) / 1000;
    const bytesEl = document.getElementById("load-bytes");
    if (bytesEl) {
      bytesEl.textContent = `Waiting for server: ${oldest.label} \u00B7 attempt ${oldest.attempt}/${oldest.attempts} \u00B7 ${waitedS.toFixed(0)}s / ${(oldest.limitMs / 1000).toFixed(0)}s`;
    }
    updateLoaderProgress(Math.min(3, 1 + waitedS * 0.1), undefined, undefined,
      waitedS > 6 ? "Server is slow to answer (GitHub Pages CDN may be redeploying). Auto-retrying..." : "Connecting to server...",
      waitedS > 6);
  }, 500);
}

async function fetchWithRetry(url, label, opts) {
  const attempts = (opts && opts.attempts) || FETCH_MAX_ATTEMPTS;
  const limitMs = (opts && opts.timeoutMs) || FETCH_HEADER_TIMEOUT_MS;
  const outer = opts && opts.signal;
  let lastErr = null;
  for (let a = 1; a <= attempts; a++) {
    const ctrl = new AbortController();
    if (outer) {
      if (outer.aborted) { const e = new Error("Aborted"); e.name = "AbortError"; throw e; }
      outer.addEventListener("abort", () => ctrl.abort(), { once: true });
    }
    const waitId = ++loaderWaitSeq;
    loaderWaits.set(waitId, { label, attempt: a, attempts, since: performance.now(), limitMs });
    let timedOut = false;
    const tm = setTimeout(() => { timedOut = true; ctrl.abort(); }, limitMs);
    try {
      const target = a > 1 ? `${url}${url.includes("?") ? "&" : "?"}r=${Date.now()}` : url;
      const res = await fetch(target, { signal: ctrl.signal });
      clearTimeout(tm);
      loaderWaits.delete(waitId);
      if (res.ok) { res.__bsCtrl = ctrl; return res; }
      const err = new Error(`HTTP ${res.status} (${res.statusText || "Fetch failed"}) for ${url}`);
      err.httpStatus = res.status;
      if (res.status === 404 || res.status === 403) throw err;
      lastErr = err;
    } catch (e) {
      clearTimeout(tm);
      loaderWaits.delete(waitId);
      if (e && e.httpStatus === 404) throw e;
      if (outer && outer.aborted) throw e;
      if (e && e.httpStatus === 403) throw e;
      lastErr = timedOut
        ? new Error(`No response from server within ${(limitMs / 1000).toFixed(0)} s for ${label}`)
        : (e instanceof Error ? e : new Error(String(e)));
    }
    if (a < attempts) {
      const backoffMs = 1200 * a;
      updateLoaderProgress(undefined, undefined, undefined,
        `${label}: attempt ${a}/${attempts} failed (${lastErr && lastErr.message ? lastErr.message : "network error"}). Retrying in ${(backoffMs / 1000).toFixed(1)}s...`, true);
      await new Promise(r => setTimeout(r, backoffMs));
    }
  }
  throw new Error(`${lastErr && lastErr.message ? lastErr.message : "Network error"} (gave up after ${attempts} attempts)`);
}

function updateLoaderProgress(pct, bytesTxt, speedTxt, activityTxt, isWait) {
  const clamped = Math.max(0, Math.min(100, (typeof pct === "number" && isFinite(pct)) ? pct : 0));
  const elPct = document.getElementById("load-pct");
  const elBar = document.getElementById("load-bar-fill");
  if (typeof pct === "number" && isFinite(pct)) {
    if (elPct) elPct.textContent = `${Math.round(clamped)}%`;
    if (elBar) elBar.style.width = `${Math.max(2, clamped).toFixed(1)}%`;
  }
  if (bytesTxt !== undefined) document.getElementById("load-bytes").textContent = bytesTxt;
  if (speedTxt !== undefined) document.getElementById("load-speed-eta").textContent = speedTxt;
  if (activityTxt !== undefined) document.getElementById("load-activity-txt").textContent = activityTxt;
  const dot = document.getElementById("load-dot");
  if (dot) dot.className = isWait ? "load-dot wait" : "load-dot";
}

function showLoaderError(errMsg, retryFn, allowCancel) {
  if (loaderTimerId) { clearInterval(loaderTimerId); loaderTimerId = null; }
  document.getElementById("load-spin").className = "load-spin err";
  document.getElementById("load-dot").className = "load-dot err";
  document.getElementById("load-activity-txt").textContent = `Loading paused due to an error (${APP_BUILD_TAG}).`;
  const verMsg = (typeof errMsg === "string" && errMsg.includes(APP_VERSION))
    ? errMsg
    : `[Body Simulator ${APP_BUILD_TAG}] ${errMsg}`;
  const errBox = document.getElementById("load-err-box");
  errBox.textContent = verMsg;
  errBox.className = "load-err-box show";
  document.getElementById("load-actions").className = "load-actions show";
  document.getElementById("load-retry-btn").style.display = "inline-block";
  document.getElementById("load-cancel-btn").style.display = allowCancel ? "inline-block" : "none";
  loaderPendingAction = retryFn;
  const hud = document.getElementById("hud-info");
  if (hud) hud.textContent = verMsg;
}

function hideLoader() {
  if (loaderTimerId) { clearInterval(loaderTimerId); loaderTimerId = null; }
  document.getElementById("load-spin").className = "load-spin done";
  const ov = document.getElementById("loading-overlay");
  if (ov) ov.classList.add("hidden");
}

const loadRetryBtn = document.getElementById("load-retry-btn");
if (loadRetryBtn) {
  loadRetryBtn.addEventListener("click", () => {
    if (typeof loaderPendingAction === "function") loaderPendingAction();
  });
}
const loadCancelBtn = document.getElementById("load-cancel-btn");
if (loadCancelBtn) {
  loadCancelBtn.addEventListener("click", () => {
    if (loaderAbortCtrl) { loaderAbortCtrl.abort(); loaderAbortCtrl = null; }
    hideLoader();
  });
}

function nextFrame() {
  return new Promise(resolve => requestAnimationFrame(() => resolve()));
}

async function streamDecompressGzip(chunks, expectedRawBytes, onProgress) {
  const ds = new DecompressionStream("gzip");
  let srcIdx = 0;
  const srcStream = new ReadableStream({
    pull(controller) {
      if (srcIdx < chunks.length) controller.enqueue(chunks[srcIdx++]);
      else controller.close();
    }
  });
  const outReader = srcStream.pipeThrough(ds).getReader();
  const outChunks = [];
  let outTotal = 0;
  let lastUi = 0;
  while (true) {
    const { done, value } = await outReader.read();
    if (done) break;
    outChunks.push(value);
    outTotal += value.byteLength;
    const now = performance.now();
    if (now - lastUi > 60) {
      lastUi = now;
      if (onProgress) onProgress(outTotal, expectedRawBytes);
    }
  }
  if (onProgress) onProgress(outTotal, Math.max(outTotal, expectedRawBytes || 0));
  const merged = new Uint8Array(outTotal);
  let pos = 0;
  for (const c of outChunks) {
    merged.set(c, pos);
    pos += c.byteLength;
  }
  return merged.buffer;
}

async function fetchBinaryWithProgress(url, isGzip, expectedRawBytes, label, signal) {
  const res = await fetchWithRetry(url, label, { signal });
  let stalled = false;
  const total = parseInt(res.headers.get("Content-Length") || "0", 10);
  const hud = document.getElementById("hud-info");
  const dlStart = performance.now();
  loaderLastChunkAt = dlStart;
  let loaded = 0;
  let smoothRate = 0;
  let lastSampleT = dlStart;
  let lastSampleB = 0;

  if (loaderTimerId) clearInterval(loaderTimerId);
  loaderTimerId = setInterval(() => {
    const now = performance.now();
    const elapsedS = (now - loaderStartedAt) / 1000;
    const idleS = (now - loaderLastChunkAt) / 1000;
    if (idleS >= DOWNLOAD_STALL_ABORT_S && loaded < (total || Infinity) && res.__bsCtrl && !stalled) {
      stalled = true;
      res.__bsCtrl.abort();
    }
    const speedTxt = smoothRate > 0 && total > 0 && loaded < total
      ? `${fmtRate(smoothRate)} \u00B7 ETA ~${fmtDuration((total - loaded) / smoothRate)} \u00B7 ${fmtDuration(elapsedS)}`
      : `${fmtRate(smoothRate)} \u00B7 Elapsed ${fmtDuration(elapsedS)}`;
    if (idleS >= 4.0 && loaded < (total || Infinity)) {
      updateLoaderProgress(
        total > 0 ? (loaded / total) * 76 : 15,
        undefined,
        speedTxt,
        `Waiting for network CDN burst (last packet ${Math.floor(idleS)}s ago, still connected)...`,
        true
      );
    } else {
      document.getElementById("load-speed-eta").textContent = speedTxt;
    }
  }, 500);

  let chunks = [];
  if (!res.body || typeof res.body.getReader !== "function") {
    const buf = await res.arrayBuffer();
    chunks = [new Uint8Array(buf)];
    loaded = buf.byteLength;
  } else {
    const reader = res.body.getReader();
    let lastUiT = 0;
    while (true) {
      let rd;
      try {
        rd = await reader.read();
      } catch (e) {
        if (stalled) throw new Error(`Download stalled: no data for ${DOWNLOAD_STALL_ABORT_S} s at ${(loaded / 1048576).toFixed(1)} MiB (network or CDN issue). Press Retry.`);
        throw e;
      }
      const { done, value } = rd;
      if (done) break;
      chunks.push(value);
      loaded += value.byteLength;
      const now = performance.now();
      loaderLastChunkAt = now;
      const dt = (now - lastSampleT) / 1000;
      if (dt >= 0.4) {
        const instRate = (loaded - lastSampleB) / dt;
        smoothRate = smoothRate > 0 ? (smoothRate * 0.65 + instRate * 0.35) : instRate;
        lastSampleT = now;
        lastSampleB = loaded;
      }
      if (now - lastUiT >= 80 || (total > 0 && loaded >= total)) {
        lastUiT = now;
        const mb = (loaded / 1048576).toFixed(1);
        const dlPct = total > 0 ? Math.min(100, (loaded * 100) / total) : 0;
        const totStr = total > 0 ? ` / ${(total / 1048576).toFixed(1)} MiB (${Math.round(dlPct)}%)` : " MiB";
        const avgRate = loaded / Math.max(0.1, (now - dlStart) / 1000);
        const rateUse = smoothRate > 0 ? smoothRate : avgRate;
        const etaStr = (total > 0 && rateUse > 1024) ? ` \u00B7 ETA ~${fmtDuration((total - loaded) / rateUse)}` : "";
        const elapsedStr = fmtDuration((now - loaderStartedAt) / 1000);
        setLoaderStep(1, "active", `${mb}${total > 0 ? ` / ${(total / 1048576).toFixed(1)} MiB` : " MiB"}`);
        updateLoaderProgress(
          total > 0 ? (dlPct * 0.76) : Math.min(72, 10 + (loaded / 1048576) * 2),
          `Downloaded ${mb}${totStr}`,
          `${fmtRate(rateUse)}${etaStr} \u00B7 ${elapsedStr}`,
          `Streaming ${label}... (${chunks.length} packets received)`,
          false
        );
        if (hud) hud.innerHTML = `<strong>Downloading ${label}...</strong> ${mb}${totStr} &middot; ${fmtRate(rateUse)}`;
      }
    }
  }
  if (loaderTimerId) { clearInterval(loaderTimerId); loaderTimerId = null; }
  setLoaderStep(1, "done", `${(loaded / 1048576).toFixed(1)} MiB`);

  const first = chunks.length > 0 ? chunks[0] : new Uint8Array(0);
  const isGzipBytes = (first.byteLength >= 2 && first[0] === 0x1f && first[1] === 0x8b);
  if ((isGzip || isGzipBytes) && isGzipBytes) {
    setLoaderStep(2, "active", "Streaming...");
    updateLoaderProgress(
      78,
      `Decompressing ${(loaded / 1048576).toFixed(1)} MiB gzip archive...`,
      `Elapsed ${fmtDuration((performance.now() - loaderStartedAt) / 1000)}`,
      "Streaming gzip decompression via Web Streams API...",
      false
    );
    if (hud) hud.innerHTML = `<strong>Decompressing ${label}...</strong>`;
    await nextFrame();
    const rawBuf = await streamDecompressGzip(chunks, expectedRawBytes, (doneB, expB) => {
      const frac = expB > 0 ? Math.min(1, doneB / expB) : 0.5;
      const pct = 78 + frac * 16;
      const dMb = (doneB / 1048576).toFixed(1);
      const eMb = expB > 0 ? ` / ${(expB / 1048576).toFixed(1)} MiB` : " MiB";
      setLoaderStep(2, "active", `${dMb}${eMb}`);
      updateLoaderProgress(
        pct,
        `Decompressed ${dMb}${eMb}`,
        `Elapsed ${fmtDuration((performance.now() - loaderStartedAt) / 1000)}`,
        "Unpacking quantized 16-bit CT vertices & morph targets...",
        false
      );
    });
    setLoaderStep(2, "done", `${(rawBuf.byteLength / 1048576).toFixed(1)} MiB`);
    return rawBuf;
  }

  setLoaderStep(2, "done", "Raw binary");
  const merged = new Uint8Array(loaded);
  let pos = 0;
  for (const c of chunks) { merged.set(c, pos); pos += c.byteLength; }
  return merged.buffer;
}

async function ensureBundleLoaded(binFile, opts) {
  if (state.meshBins.has(binFile)) return state.meshBins.get(binFile);
  if (state.bundlePromises.has(binFile)) return state.bundlePromises.get(binFile);
  const isLocalTools = window.location.pathname.includes("/tools/osteology_viewer/");
  const useCompressed = !isLocalTools && (typeof DecompressionStream === "function");
  const bszName = binFile.replace(/\.bin$/i, ".bsz");
  const primaryUrl = useCompressed ? `./data/${bszName}${LOADER_VQ}` : `./data/${binFile}${LOADER_VQ}`;
  const rawFallbackUrl = `./data/${binFile}${LOADER_VQ}`;
  const bundleInfo = (state.meshIndex && state.meshIndex.bundles && state.meshIndex.bundles[binFile]) || null;
  const expectedRaw = bundleInfo ? bundleInfo.raw_bytes : 0;
  const label = (opts && opts.label) || binFile;

  const p = (async () => {
    loaderAbortCtrl = new AbortController();
    let buf = null;
    try {
      buf = await fetchBinaryWithProgress(primaryUrl, useCompressed, expectedRaw, label, loaderAbortCtrl.signal);
    } catch (err) {
      if (err && err.name === "AbortError") throw err;
      if (useCompressed && err && err.httpStatus === 404) {
        buf = await fetchBinaryWithProgress(rawFallbackUrl, false, expectedRaw, label, loaderAbortCtrl.signal);
      } else {
        throw err;
      }
    } finally {
      loaderAbortCtrl = null;
    }
    state.meshBins.set(binFile, buf);
    if (binFile === "osteology_full.bin" || !state.meshBin) state.meshBin = buf;
    return buf;
  })();
  state.bundlePromises.set(binFile, p);
  try {
    return await p;
  } catch (err) {
    state.bundlePromises.delete(binFile);
    throw err;
  }
}

async function loadBundleAndSelect(binFile, meshKey, boneObj) {
  const viewName = (boneObj && boneObj.name) || meshKey;
  showLoader(
    `Loading Regional View: ${viewName}`,
    "Downloading 51 isolated regional & single-bone CT views (cached once loaded)...",
    true
  );
  setLoaderStep(0, "done", "Cached");
  setLoaderStep(1, "active", "Connecting...");
  setLoaderStep(2, "", "Waiting");
  setLoaderStep(3, "", "Waiting");
  try {
    await ensureBundleLoaded(binFile, { label: "51 Regional CT Views" });
    setLoaderStep(3, "active", "Uploading VBOs...");
    updateLoaderProgress(96, "Uploading WebGL2 GPU buffers...", undefined, `Decoding ${viewName}...`, false);
    await nextFrame();
    selectMeshKey(meshKey, boneObj);
    setLoaderStep(3, "done", "Ready");
    updateLoaderProgress(100, "Complete!", undefined, `${viewName} ready.`, false);
    updateLoadedBytesBadge();
    hideLoader();
  } catch (err) {
    if (err && err.name === "AbortError") return;
    setLoaderStep(1, "err", "Failed");
    showLoaderError(`Failed to load ${binFile}: ${err && err.message ? err.message : String(err)}`,
                    () => loadBundleAndSelect(binFile, meshKey, boneObj), true);
  }
}

function updateLoadedBytesBadge() {
  if (!state.meshIndex) return;
  let loadedBytes = 0;
  state.meshBins.forEach(b => { loadedBytes += b.byteLength; });
  const hasReg = state.meshBins.has("osteology_regions.bin");
  const extraTag = hasReg ? "All 52 Views" : "Full Body Ready \u00B7 51 Regions On-Demand";
  document.getElementById("hud-fps").innerHTML =
    `${extraTag} &middot; 20-Joint GPU Rig (${(loadedBytes / 1048576).toFixed(1)} MiB)`;
}

window.addEventListener("error", ev => {
  const ov = document.getElementById("loading-overlay");
  if (ov && !ov.classList.contains("hidden")) {
    showLoaderError(`Startup error: ${ev.message || "Unexpected runtime error"}`, () => location.reload(), false);
  }
});

async function init() {
  if (typeof window !== "undefined" && window.__BS_SKIP_AUTO_INIT__) return;
  showLoader(
    "Loading Body Simulator 3D Atlas",
    "Progressive 2-stage loader: Full Body Quartet first (~27 MiB) with parallel GPU shader compile",
    false
  );
  setLoaderStep(0, "active", "Fetching JSON...");
  setLoaderStep(1, "", "Waiting");
  setLoaderStep(2, "", "Waiting");
  setLoaderStep(3, "", "Parallel compile");
  try {
    const isLocalTools = window.location.pathname.includes("/tools/osteology_viewer/");
    const atlasUrl = isLocalTools
      ? `../../research/osteology_206_reference_atlas.json${LOADER_VQ}`
      : `./osteology_206_reference_atlas.json${LOADER_VQ}`;
    setLoaderStep(0, "active", "Requesting 3 files...");
    const metaPromise = Promise.all([
      fetchWithRetry(atlasUrl, "clinical atlas JSON"),
      fetchWithRetry(`./data/osteology_meshes_index.json${LOADER_VQ}`, "52-view mesh index"),
      fetchWithRetry(`./data/entheses_atlas.json${LOADER_VQ}`, "entheses atlas", { attempts: 1, timeoutMs: 12000 }).catch(() => null),
    ]);
    await nextFrame();
    kickoffShadersAsync();
    const [atlasRes, idxRes, entRes] = await metaPromise;
    setLoaderStep(0, "active", "Parsing JSON...");
    updateLoaderProgress(3, "Metadata received, parsing...", undefined, "Parsing clinical atlas \u0026 mesh index...", false);
    if (!atlasRes.ok || !idxRes.ok) {
      throw new Error(`Metadata HTTP error (atlas=${atlasRes.status}, index=${idxRes.status}). Run tools/osteology_viewer/launch_viewer.sh locally.`);
    }
    state.atlas = await atlasRes.json();
    state.meshIndex = await idxRes.json();
    if (entRes && entRes.ok) {
      try { state.enthesisAtlas = await entRes.json(); } catch (_) {}
    }
    setLoaderStep(0, "done", `${state.meshIndex.meshes.length} views`);
    updateLoaderProgress(4, "Atlas metadata loaded", `Elapsed ${fmtDuration((performance.now() - loaderStartedAt) / 1000)}`, "Starting Full Body 3D mesh download...", false);

    const fullRec = state.meshIndex.meshes.find(m => m.key === "FullSkeleton206");
    const startupBin = (fullRec && fullRec.bin_file) || state.meshIndex.binary_file || "osteology_full.bin";
    await ensureBundleLoaded(startupBin, { label: "Full Body Quartet (1.48M tris)" });

    setLoaderStep(3, "active", "Finalizing shaders & VBOs...");
    await waitForShadersReady();
    if (typeof window.bsApartmentWorld !== "undefined" && window.bsApartmentWorld && typeof window.bsApartmentWorld.init === "function") {
      window.bsApartmentWorld.init(gl);
    }
    updateLoaderProgress(
      97,
      "Decoding 20-joint GPU rig & uploading 1.81M triangles to WebGL2...",
      `Elapsed ${fmtDuration((performance.now() - loaderStartedAt) / 1000)}`,
      "Compiling geometry buffers & initial Quartet pose...",
      false
    );
    await nextFrame();

    updateLoadedBytesBadge();

    const regions = ["All", ...new Set(state.atlas.bones.map(b => b.region))];
    const rf = document.getElementById("region-filters");
    rf.innerHTML = regions.map(r => `<button class="${r === "All" ? "active" : ""}" data-r="${r}">${r}</button>`).join("");
    rf.querySelectorAll("button").forEach(btn => {
      btn.addEventListener("click", () => {
        state.regionFilter = btn.dataset.r;
        rf.querySelectorAll("button").forEach(b => setElClass(b, "active", b === btn));
        renderBoneList();
      });
    });

    selectMeshKey("FullSkeleton206", { name: "Complete 206-Bone Rigged CT Skeleton" });
    if (typeof updateContainmentPill === "function") updateContainmentPill();
    const contBtn = document.getElementById("btn-containment-inspect");
    if (contBtn) {
      contBtn.addEventListener("click", () => {
        if (typeof switchTab === "function") switchTab("stats");
      });
    }
    renderPoseTab();
    renderAtlasTab(findBone("os_pubis"));
    renderBoneList();
    setLoaderStep(3, "done", "Ready");
    updateLoaderProgress(100, "All 4 Quartet bodies ready!", `Loaded in ${fmtDuration((performance.now() - loaderStartedAt) / 1000)}`, "Rendering WebGL2 scene...", false);
    requestAnimationFrame(frame);
    setTimeout(hideLoader, 160);
  } catch (err) {
    let failedStep = 1;
    for (let si = 3; si >= 0; --si) {
      const el = document.getElementById(`lstep-${si}`);
      if (el && el.classList.contains("active")) { failedStep = si; break; }
    }
    setLoaderStep(failedStep, "err", "Error");
    showLoaderError(`[${APP_BUILD_TAG}] ${String(err && err.message ? err.message : err)}`, () => init(), false);
  }
}
init();
