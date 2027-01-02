// SPDX-License-Identifier: AGPL-3.0-only
// Interactive Real-Time Anatomical Body Layer Inspector for Hannah (6 Strata + Live Weighting)
// Non-conflicting hotkeys: F7 = toggle panel, F8 = cycle Quick Anatomical Strata Preset.
(function () {
  "use strict";

  const clamp = (v, lo, hi) => (v < lo ? lo : (v > hi ? hi : v));
  const finiteOr = (v, fb) => (Number.isFinite(v) ? v : (fb || 0));

  const STRATA = [
    { id: "skin", name: "Skin & Micro-Relief", swatch: "#e6b49a", thickness: "1.5 - 2.5 mm",
      role: "Epidermal barrier, Langer RSTL tension & thermoregulation", keys: ["showSkin"], subKeys: [],
      meta: "Mat 41: multi-scale Langer pores + vascular chromophore mottling" },
    { id: "subcutaneous", name: "Subcutaneous Fat & Fascia", swatch: "#e6b84c", thickness: "2 - 18 mm",
      role: "Impact damping, myofascial gliding planes & force transfer", keys: ["showAdipose", "showFascia"], subKeys: [],
      meta: "Mat 40/184 adipose lobules + Mat 34/35 deep investing fascia" },
    { id: "muscles", name: "Musculature", swatch: "#b63c34", thickness: "4 - 120 mm",
      role: "Active contraction, postural torque & joint stabilization", keys: ["showMuscles"], subKeys: [],
      meta: "Mat 36/39 anisotropic perimysial fascicles + tendon junctions" },
    { id: "skeleton", name: "Skeleton & Entheses", swatch: "#e7dec2", thickness: "0.5 - 45 mm",
      role: "Rigid 206-bone lever frame, mineral reserve & 734 entheses", keys: ["showBones", "showLigaments"],
      subKeys: ["showEnthesisPins"], meta: "Mat 0/1/2 cortical-trabecular bone + sutures + entheses" },
    { id: "viscera", name: "Viscera, CNS & Vessels", swatch: "#c94f58", thickness: "2 - 300 mm",
      role: "Metabolic organ core, neuro-axis, perfusion & lymph nodes", keys: ["showOrgans", "showVessels", "showNerves"],
      subKeys: ["showLungs", "showHepatobiliary", "showGI", "showRenal", "showCns", "showEndocrine", "showLymph"],
      meta: "Mats 100-185 organ histology + CNS + systemic vasculature" },
    { id: "secondary", name: "Hair & Secondary Realism", swatch: "#d9c47a", thickness: "0.05 - 0.09 mm",
      role: "Anisotropic keratin fibers, ponytail inertia & living poise", keys: ["showHair", "showClothing"], subKeys: [],
      meta: "Mat 186/187 Chiang hair sheen + Mat 190/193 swimwear tricot" },
  ];

  const PRESETS = [
    { id: "living_exterior", label: "Skin", hint: "Living skin, nails, hair & swimsuit exterior",
      flags: { showSkin: 1, showHair: 1, showClothing: 1, showBones: 0, showMuscles: 0, showLigaments: 0, showOrgans: 0, showVessels: 0, showNerves: 0 } },
    { id: "myofascial", label: "Myofascial", hint: "Subcutaneous fat, deep fascia, muscles & skeleton",
      flags: { showSkin: 0, showAdipose: 1, showFascia: 1, showMuscles: 1, showLigaments: 1, showBones: 1, showHair: 0, showClothing: 0, showOrgans: 0, showVessels: 0, showNerves: 0 } },
    { id: "viscera", label: "Viscera", hint: "Internal organs, CNS, vessels & skeleton",
      flags: { showSkin: 0, showAdipose: 0, showFascia: 0, showMuscles: 0, showLigaments: 1, showBones: 1, showHair: 0, showClothing: 0, showOrgans: 1, showVessels: 1, showNerves: 1 } },
    { id: "skeleton", label: "Skeleton", hint: "206-bone rig, ligaments & TA2 enthesis pins",
      flags: { showSkin: 0, showAdipose: 0, showFascia: 0, showMuscles: 0, showLigaments: 1, showBones: 1, showHair: 0, showClothing: 0, showOrgans: 0, showVessels: 0, showNerves: 0, showEnthesisPins: 0 } },
    { id: "layered_blend", label: "All Layers", hint: "Layered cutaway blend across all strata",
      flags: { showSkin: 1, showAdipose: 1, showFascia: 1, showMuscles: 1, showLigaments: 1, showBones: 1, showHair: 1, showClothing: 1, showOrgans: 1, showVessels: 1, showNerves: 1 } },
  ];

  const LAYER_BTNS = [
    ["showSkin", "btn-skin"], ["showAdipose", "btn-adipose"], ["showFascia", "btn-fascia"],
    ["showMuscles", "btn-muscles"], ["showLigaments", "btn-ligaments"], ["showHair", "btn-hair"],
    ["showClothing", "btn-clothing"], ["showNerves", "btn-nerves"], ["showOrgans", "btn-organs"],
    ["showLungs", "btn-lungs"], ["showHepatobiliary", "btn-liver"], ["showGI", "btn-gi"],
    ["showRenal", "btn-renal"], ["showCns", "btn-cns"], ["showEndocrine", "btn-endocrine"],
    ["showLymph", "btn-lymph"], ["showVessels", "btn-vessels"],
  ];
  const VISCERA_KEYS = ["showOrgans", "showLungs", "showHepatobiliary", "showGI", "showRenal", "showCns", "showEndocrine", "showLymph", "showVessels", "showNerves"];

  const st = { open: false, activePreset: "living_exterior", lastOpacity01: 0.0, panelEl: null, styleInjected: false };

  function getAppState() {
    return (typeof state !== "undefined" && state) ? state : (typeof globalThis !== "undefined" ? globalThis.state : null);
  }
  function isEditable(el) {
    return Boolean(el && (["INPUT", "TEXTAREA", "SELECT"].includes((el.tagName || "").toUpperCase()) || el.isContentEditable));
  }
  function isPlayMode() {
    return typeof window !== "undefined" && typeof window.bsGetWorkspaceMode === "function" && window.bsGetWorkspaceMode() !== "atlas";
  }
  function syncNativeUi(s) {
    if (typeof document === "undefined" || !s) return;
    for (const [flag, id] of LAYER_BTNS) {
      const el = document.getElementById(id);
      if (el && el.classList) el.classList.toggle("active", Boolean(s[flag]));
    }
    if (s.showClothing && typeof window !== "undefined" && window.bsRealtimeActionController) {
      const g = window.bsRealtimeActionController.garment;
      if (g) g.enabled = true;
    }
    const qlSkin = document.getElementById("ql-skin");
    if (qlSkin && qlSkin.classList) qlSkin.classList.toggle("active", Boolean(s.showSkin || s.showHair || s.showClothing));
    const qlMus = document.getElementById("ql-muscles");
    if (qlMus && qlMus.classList) qlMus.classList.toggle("active", Boolean(s.showMuscles));
    if (typeof window !== "undefined" && typeof window.bsSyncQuickLayerPill === "function") window.bsSyncQuickLayerPill();
  }
  function getLayerActive(s, layer) { return layer.keys.every(k => Boolean(s[k])); }

  function toggleLayer(layerId, force) {
    const s = getAppState();
    const layer = STRATA.find(l => l.id === layerId);
    if (!s || !layer) return false;
    const next = (typeof force === "boolean") ? force : !getLayerActive(s, layer);
    for (const k of layer.keys) s[k] = next;
    if (layerId === "skeleton") s.showBones = next ? true : !(isPlayMode() && s.showSkin);
    if (layerId === "skin" && next) s.showBones = isPlayMode() ? (s.renderMode === 1) : true;
    st.activePreset = "custom";
    syncNativeUi(s);
    renderPanel();
    return next;
  }

  function toggleSubKey(layerId, key, force) {
    const s = getAppState(), layer = STRATA.find(l => l.id === layerId);
    if (!s || !layer || !layer.subKeys.includes(key)) return false;
    s[key] = (typeof force === "boolean") ? force : !s[key];
    st.activePreset = "custom";
    syncNativeUi(s);
    renderPanel();
    return Boolean(s[key]);
  }

  function applyPreset(presetId) {
    const s = getAppState(), p = PRESETS.find(x => x.id === presetId);
    if (!s || !p) return false;
    for (const [k, v] of Object.entries(p.flags)) s[k] = Boolean(v);
    for (const k of VISCERA_KEYS) {
      if (!(k in p.flags)) s[k] = Boolean(p.flags.showOrgans || p.flags.showVessels || p.flags.showNerves);
    }
    if (p.id === "living_exterior") s.showBones = (s.renderMode === 1);
    st.activePreset = p.id;
    st.lastOpacity01 = Math.max(0, PRESETS.findIndex(x => x.id === p.id)) / Math.max(1, PRESETS.length - 1);
    syncNativeUi(s);
    renderPanel();
    return true;
  }

  function cyclePreset() {
    const idx = PRESETS.findIndex(x => x.id === st.activePreset);
    const next = PRESETS[(idx + 1) % PRESETS.length] || PRESETS[0];
    applyPreset(next.id);
    return next.id;
  }

  // Live tissue-opacity / cutaway peel slider (0..1): smoothly transitions outer -> inner strata.
  function setCutawayOpacity(val01) {
    const s = getAppState();
    if (!s) return 0;
    const u = clamp(finiteOr(val01, 0), 0, 1);
    st.lastOpacity01 = u;
    const skinOn = u < 0.22, subcutOn = u >= 0.22 && u < 0.44, muscOn = u >= 0.44 && u < 0.66, vascOn = u >= 0.66 && u < 0.86;
    s.showSkin = skinOn;
    s.showHair = skinOn || u < 0.35;
    s.showClothing = skinOn && u < 0.16;
    s.showAdipose = subcutOn;
    s.showFascia = subcutOn;
    s.showMuscles = muscOn || u >= 0.86;
    s.showBones = !skinOn;
    s.showLigaments = !skinOn;
    s.showOrgans = vascOn || u >= 0.86;
    s.showVessels = vascOn;
    s.showNerves = !skinOn;
    s.showLungs = s.showHepatobiliary = s.showGI = s.showRenal = s.showCns = s.showEndocrine = s.showLymph = s.showOrgans;
    if (s.renderMode !== 1) s.showBones = !skinOn;
    st.activePreset = "custom";
    syncNativeUi(s);
    renderPanel();
    return u;
  }

  function setReliefStrength(val) {
    const s = getAppState();
    if (!s) return 1.0;
    const v = clamp(finiteOr(val, 1.0), 0.15, 1.85);
    s.reliefStrength = v;
    const sl = typeof document !== "undefined" ? document.getElementById("rough-slider") : null;
    if (sl) sl.value = String(v.toFixed(2));
    return v;
  }

  function injectStyles() {
    if (st.styleInjected || typeof document === "undefined" || document.getElementById("bs-anat-overlay-css")) return;
    st.styleInjected = true;
    const s = document.createElement("style");
    s.id = "bs-anat-overlay-css";
    s.textContent = [
      "#bs-anat-insp{position:absolute;right:12px;top:52px;width:288px;max-height:calc(100% - 132px);overflow-y:auto;z-index:27;display:none;flex-direction:column;background:rgba(10,15,25,0.93);backdrop-filter:blur(12px);border:1px solid #2e486b;border-radius:11px;color:#e6edf7;box-shadow:0 14px 38px rgba(0,0,0,0.62);font-size:10px;user-select:none}",
      "#bs-anat-insp.show{display:flex}",
      ".ba-hdr{display:flex;align-items:center;justify-content:space-between;gap:5px;padding:7px 9px;background:rgba(17,25,40,0.96);border-bottom:1px solid #23344d;border-radius:10px 10px 0 0}",
      ".ba-title{font-size:11px;font-weight:700;color:#eef5ff;display:flex;align-items:center;gap:5px}",
      ".ba-tag{font-size:8.5px;color:#7fd3ff;background:rgba(82,183,255,0.16);border:1px solid rgba(82,183,255,0.4);border-radius:99px;padding:1px 5px}",
      ".ba-btn{background:#162338;color:#cde2fa;border:1px solid #2c4364;border-radius:6px;padding:2px 6px;font-size:9.5px;font-weight:600;cursor:pointer}",
      ".ba-btn:hover{border-color:#52b7ff;color:#fff}.ba-btn.on{background:#1b3e62;border-color:#52b7ff;color:#c2e8ff}",
      ".ba-strata-bar{height:10px;display:flex;margin:6px 8px 4px;border-radius:99px;overflow:hidden;border:1px solid #2b3e59;background:#0d1320}",
      ".ba-seg{height:100%;transition:opacity 0.15s;opacity:0.28}.ba-seg.on{opacity:1}",
      ".ba-presets{display:grid;grid-template-columns:repeat(5,1fr);gap:3px;padding:4px 8px 6px}",
      ".ba-pbtn{background:#111a2b;color:#9fb6d6;border:1px solid #263a56;border-radius:5px;padding:3px 2px;font-size:8.8px;font-weight:700;cursor:pointer;text-align:center}",
      ".ba-pbtn:hover{border-color:#52b7ff;color:#fff}.ba-pbtn.active{background:#1d426a;border-color:#5cc0ff;color:#daf2ff}",
      ".ba-peel{padding:4px 8px 6px;border-top:1px solid #1d2b40;border-bottom:1px solid #1d2b40;display:flex;flex-direction:column;gap:4px}",
      ".ba-row{display:flex;align-items:center;gap:6px;color:#a4b9d6}",
      ".ba-row input[type='range']{flex:1;accent-color:#52b7ff;height:12px}",
      ".ba-row strong{color:#e6edf7;min-width:32px;text-align:right;font-variant-numeric:tabular-nums}",
      ".ba-list{padding:6px 8px;display:flex;flex-direction:column;gap:5px}",
      ".ba-card{background:rgba(17,25,39,0.84);border:1px solid #24344c;border-radius:8px;padding:5px 7px}",
      ".ba-card.on{border-color:#3f658f;background:rgba(22,36,58,0.86)}",
      ".ba-card-top{display:flex;align-items:center;justify-content:space-between;gap:5px}",
      ".ba-card-l{display:flex;align-items:center;gap:5px;font-weight:700;color:#eaf2ff;font-size:10px}",
      ".ba-sw{width:10px;height:10px;border-radius:3px;border:1px solid rgba(255,255,255,0.35);flex-shrink:0}",
      ".ba-meta{margin-top:2px;font-size:8.8px;color:#92a8c6;line-height:1.3}.ba-meta b{color:#cde2fa;font-weight:600}",
      ".ba-subs{display:flex;flex-wrap:wrap;gap:3px;margin-top:4px}",
      ".ba-sub{background:#0f1726;color:#8fa5c4;border:1px solid #253750;border-radius:4px;padding:1px 4px;font-size:8.3px;cursor:pointer}",
      ".ba-sub.on{background:#193b5e;border-color:#52b7ff;color:#d0ecff}",
      ".ba-foot{padding:5px 8px 7px;border-top:1px solid #1f2d42;font-size:8.8px;color:#8fa4c2;display:flex;flex-direction:column;gap:4px}",
      ".ba-foot-row{display:flex;align-items:center;justify-content:space-between;gap:4px}",
    ].join("\n");
    document.head.appendChild(s);
  }

  function ensurePanelDom() {
    if (typeof document === "undefined") return null;
    if (st.panelEl && document.body.contains(st.panelEl)) return st.panelEl;
    injectStyles();
    let el = document.getElementById("bs-anat-insp");
    if (!el) {
      el = document.createElement("div");
      el.id = "bs-anat-insp";
      (document.querySelector(".viewport-wrap") || document.body).appendChild(el);
    }
    st.panelEl = el;
    return el;
  }

  function getSummary() {
    const s = getAppState();
    const livingIdle = Boolean(typeof window !== "undefined" && typeof window.bsRealtimeActionLivingIdleEnabled === "function" && window.bsRealtimeActionLivingIdleEnabled());
    return {
      open: st.open, preset: st.activePreset, livingIdle,
      bodyFatPct: s ? Math.round(clamp(finiteOr(s.physBodyFat, 0.195), 0.05, 0.55) * 100) : 20,
      relief: s ? finiteOr(s.reliefStrength, 1.0) : 1.0,
      layers: STRATA.map(l => ({ id: l.id, name: l.name, active: s ? getLayerActive(s, l) : false })),
    };
  }

  function renderPanel() {
    if (typeof document === "undefined") return;
    const el = ensurePanelDom();
    if (!el) return;
    el.classList.toggle("show", st.open);
    if (!st.open) return;
    const s = getAppState();
    if (!s) return;
    const livingIdle = Boolean(typeof window !== "undefined" && typeof window.bsRealtimeActionLivingIdleEnabled === "function" && window.bsRealtimeActionLivingIdleEnabled());
    const bodyFatPct = Math.round(clamp(finiteOr(s.physBodyFat, 0.195), 0.05, 0.55) * 100);
    const relief = finiteOr(s.reliefStrength, 1.0);
    const peelPct = Math.round(clamp(st.lastOpacity01, 0, 1) * 100);

    const barSegs = [["skin", 16, "#e6b49a"], ["subcutaneous", 22, "#e6b84c"], ["muscles", 24, "#b63c34"],
      ["skeleton", 14, "#e7dec2"], ["viscera", 16, "#c94f58"], ["secondary", 8, "#d9c47a"]].map(([id, w, col]) => {
      const l = STRATA.find(x => x.id === id), on = l && getLayerActive(s, l);
      return '<span class="ba-seg' + (on ? " on" : "") + '" style="width:' + w + '%;background:' + col + '"></span>';
    }).join("");

    const presetHtml = PRESETS.map(p =>
      '<button class="ba-pbtn' + (st.activePreset === p.id ? " active" : "") + '" data-ba-preset="' + p.id + '" title="' + p.hint + '">' + p.label + "</button>"
    ).join("");

    const cardsHtml = STRATA.map(l => {
      const on = getLayerActive(s, l);
      const subs = l.subKeys.length ? ('<div class="ba-subs">' + l.subKeys.map(sk =>
        '<button class="ba-sub' + (s[sk] ? " on" : "") + '" data-ba-sub="' + l.id + ':' + sk + '">' + sk.replace(/^show/, "") + "</button>"
      ).join("") + "</div>") : "";
      return '<div class="ba-card' + (on ? " on" : "") + '"><div class="ba-card-top"><span class="ba-card-l"><span class="ba-sw" style="background:' +
        l.swatch + '"></span>' + l.name + '</span><button class="ba-btn' + (on ? " on" : "") + '" data-ba-layer="' + l.id + '">' +
        (on ? "ON" : "OFF") + '</button></div><div class="ba-meta"><b>' + l.thickness + "</b> &middot; " + l.role + "<br>" + l.meta + "</div>" + subs + "</div>";
    }).join("");

    el.innerHTML =
      '<div class="ba-hdr"><div class="ba-title">Body Layer Inspector <span class="ba-tag">[F7]</span></div><button class="ba-btn" id="ba-close">Close</button></div>' +
      '<div class="ba-strata-bar" title="6-Layer Anatomical Stratigraphy">' + barSegs + "</div>" +
      '<div class="ba-presets">' + presetHtml + "</div>" +
      '<div class="ba-peel"><div class="ba-row"><span>Cutaway</span><input type="range" id="ba-peel-sl" min="0" max="0.99" step="0.01" value="' +
      clamp(st.lastOpacity01, 0, 0.99).toFixed(2) + '"/><strong id="ba-peel-v">' + peelPct + "%</strong></div>" +
      '<div class="ba-row"><span>Relief</span><input type="range" id="ba-relief-sl" min="0.2" max="1.8" step="0.05" value="' + relief.toFixed(2) +
      '"/><strong id="ba-relief-v">' + relief.toFixed(2) + "x</strong></div></div>" +
      '<div class="ba-list">' + cardsHtml + "</div>" +
      '<div class="ba-foot"><div class="ba-foot-row"><span>Poise: <b style="color:' + (livingIdle ? "#45d483" : "#f5b942") + '">' +
      (livingIdle ? "Living Idle ON" : "Frozen") + '</b></span><button class="ba-btn' + (livingIdle ? " on" : "") + '" id="ba-poise-btn">Toggle [`]</button></div>' +
      '<div class="ba-foot-row"><span>Fat ~' + bodyFatPct + '% &middot; F8 Cycle &middot; Active: <b>' + st.activePreset + "</b></span></div></div>";

    el.querySelectorAll("[data-ba-layer]").forEach(b => b.addEventListener("click", () => toggleLayer(b.getAttribute("data-ba-layer"))));
    el.querySelectorAll("[data-ba-preset]").forEach(b => b.addEventListener("click", () => applyPreset(b.getAttribute("data-ba-preset"))));
    el.querySelectorAll("[data-ba-sub]").forEach(b => b.addEventListener("click", () => {
      const parts = b.getAttribute("data-ba-sub").split(":");
      toggleSubKey(parts[0], parts[1]);
    }));
    const on = (sel, fn) => { const n = el.querySelector(sel); if (n) n.addEventListener("click", fn); };
    on("#ba-close", () => setOpen(false));
    on("#ba-poise-btn", () => {
      if (typeof window !== "undefined" && typeof window.bsRealtimeToggleLivingIdle === "function") {
        window.bsRealtimeToggleLivingIdle();
        renderPanel();
      }
    });
    const peelSl = el.querySelector("#ba-peel-sl");
    if (peelSl) peelSl.addEventListener("input", e => {
      const v = setCutawayOpacity(parseFloat(e.target.value)), pv = document.getElementById("ba-peel-v");
      if (pv) pv.textContent = Math.round(v * 100) + "%";
    });
    const relSl = el.querySelector("#ba-relief-sl");
    if (relSl) relSl.addEventListener("input", e => {
      const v = setReliefStrength(parseFloat(e.target.value)), rv = document.getElementById("ba-relief-v");
      if (rv) rv.textContent = v.toFixed(2) + "x";
    });
  }

  function setOpen(on) {
    st.open = Boolean(on);
    if (typeof document !== "undefined") {
      ensurePanelDom();
      if (st.panelEl) st.panelEl.classList.toggle("show", st.open);
      if (st.open) renderPanel();
    }
    return st.open;
  }
  function toggle(force) { return setOpen(typeof force === "boolean" ? force : !st.open); }
  function handleKey(code) {
    if (code === "F7") { toggle(); return true; }
    if (code === "F8") { cyclePreset(); return true; }
    return false;
  }
  function bindEvents() {
    if (typeof window === "undefined") return;
    window.addEventListener("keydown", e => {
      if (isEditable(e.target) || isEditable(document.activeElement) || e.ctrlKey || e.altKey || e.metaKey || e.shiftKey) return;
      if (e.code === "F7" || e.code === "F8") { e.preventDefault(); handleKey(e.code); }
      else if (e.code === "Escape" && st.open) setOpen(false);
    }, true);
  }

  const api = {
    STRATA, PRESETS, isOpen: () => st.open, setOpen, toggle, handleKey,
    getLayers: () => STRATA, getPresets: () => PRESETS,
    getLayerState: id => { const s = getAppState(), l = STRATA.find(x => x.id === id); return Boolean(s && l && getLayerActive(s, l)); },
    toggleLayer, toggleSubKey, applyPreset, cyclePreset,
    setCutawayOpacity, setReliefStrength, getSummary, renderPanel,
    sync: () => { syncNativeUi(getAppState()); if (st.open) renderPanel(); },
  };

  if (typeof window !== "undefined") {
    window.bsBodyAnatomyOverlay = api;
    const init = () => { ensurePanelDom(); bindEvents(); };
    if (typeof document !== "undefined") {
      if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
      else init();
    }
  }
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})();
