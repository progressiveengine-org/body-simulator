// SPDX-License-Identifier: AGPL-3.0-only
// Interactive Adult Appearance & Hair Studio (Sliders + Mouse Click/Paint Editor, 18-95y)
// Mirrors C++26 bs::AppearanceControlsSpec 1:1 with live 16x16 pubic mask brush & strand renderers.
(function initAppearanceStudio() {
  "use strict";

  const MASK_DIM = 16;
  const MASK_LEN = MASK_DIM * MASK_DIM;
  const MAX_HISTORY = 25;
  const LS_KEY = "bs_appearance_controls_v1";

  const PUBIC_PRESETS = [
    { id: "NaturalTriangle", label: "Natural Triangle", short: "Natural",
      defaults: { density01: 0.72, abundance01: 0.68, coarsenessUm: 92, curlTightness01: 0.68, lengthMm: 34, superiorExtent01: 0.55, lateralWidth01: 0.55, labialInferiorExtent01: 0.60 } },
    { id: "FullNaturalExtended", label: "Full Natural Extended", short: "Extended",
      defaults: { density01: 0.88, abundance01: 0.86, coarsenessUm: 98, curlTightness01: 0.74, lengthMm: 46, superiorExtent01: 0.82, lateralWidth01: 0.84, labialInferiorExtent01: 0.85 } },
    { id: "TrimmedNeat", label: "Trimmed Neat", short: "Trimmed",
      defaults: { density01: 0.70, abundance01: 0.52, coarsenessUm: 90, curlTightness01: 0.55, lengthMm: 10, superiorExtent01: 0.48, lateralWidth01: 0.45, labialInferiorExtent01: 0.42 } },
    { id: "LandingStrip", label: "Landing Strip", short: "Strip",
      defaults: { density01: 0.76, abundance01: 0.56, coarsenessUm: 90, curlTightness01: 0.52, lengthMm: 12, superiorExtent01: 0.52, lateralWidth01: 0.24, labialInferiorExtent01: 0.30 } },
    { id: "InvertedTriangle", label: "Inverted Triangle", short: "Inv. Tri",
      defaults: { density01: 0.76, abundance01: 0.62, coarsenessUm: 92, curlTightness01: 0.62, lengthMm: 18, superiorExtent01: 0.56, lateralWidth01: 0.50, labialInferiorExtent01: 0.48 } },
    { id: "BrazilianMinimal", label: "Brazilian Minimal", short: "Minimal",
      defaults: { density01: 0.62, abundance01: 0.42, coarsenessUm: 88, curlTightness01: 0.48, lengthMm: 7, superiorExtent01: 0.36, lateralWidth01: 0.22, labialInferiorExtent01: 0.12 } },
    { id: "BareShaved", label: "Bare Shaved", short: "Shaved",
      defaults: { density01: 0.0, abundance01: 0.0, coarsenessUm: 86, curlTightness01: 0.50, lengthMm: 0, superiorExtent01: 0.0, lateralWidth01: 0.0, labialInferiorExtent01: 0.0 } },
    { id: "SparseSenescent", label: "Sparse Senescent (90y)", short: "90y Sparse",
      defaults: { density01: 0.26, abundance01: 0.24, coarsenessUm: 72, curlTightness01: 0.44, lengthMm: 22, superiorExtent01: 0.42, lateralWidth01: 0.40, labialInferiorExtent01: 0.35, graying01: 0.92 } },
    { id: "CustomPaintedMask", label: "Custom Painted Mask", short: "Custom", defaults: null },
  ];

  const CURL_CLASSES = [
    "Type1A", "Type1B", "Type1C",
    "Type2A", "Type2B", "Type2C",
    "Type3A", "Type3B", "Type3C",
    "Type4A", "Type4B", "Type4C",
  ];

  const HAIRLINE_SHAPES = [
    { id: "Oval", label: "Oval (Natural)" },
    { id: "Straight", label: "Straight" },
    { id: "WidowsPeak", label: "Widow's Peak" },
    { id: "RecededM", label: "Receded M-Shape" },
  ];

  const NAIL_SHAPES = [
    { id: "Natural", label: "Natural" },
    { id: "Square", label: "Square" },
    { id: "Oval", label: "Oval" },
    { id: "Almond", label: "Almond" },
  ];

  const ZONES = [
    { id: "scalp", label: "Scalp & Hair", adultOnly: false },
    { id: "face", label: "Face / Brows / Lashes", adultOnly: false },
    { id: "chest", label: "Chest & Areola", adultOnly: false, hasAdultSub: true },
    { id: "axilla", label: "Axillae (Underarms)", adultOnly: false },
    { id: "torso", label: "Torso / Skin / Back", adultOnly: false },
    { id: "pubic", label: "Pubic / Perineal", adultOnly: true },
    { id: "arms", label: "Arms / Hands / Nails", adultOnly: false },
    { id: "legs", label: "Legs / Feet / Toenails", adultOnly: false },
  ];

  const DYE_SWATCHES = [
    { name: "Espresso", hex: "#281b14" },
    { name: "Chestnut", hex: "#5a321e" },
    { name: "Honey Blonde", hex: "#c89b52" },
    { name: "Copper Red", hex: "#a84422" },
    { name: "Platinum", hex: "#dcd4c4" },
    { name: "Burgundy", hex: "#5e1c2b" },
  ];

  const POLISH_SWATCHES = [
    { name: "Sheer Pink", hex: "#eabbc4" },
    { name: "Nude Rose", hex: "#c9968c" },
    { name: "Classic Red", hex: "#b82534" },
    { name: "Deep Berry", hex: "#621b38" },
    { name: "Midnight", hex: "#1b2438" },
  ];

  const OUTFIT_PRESETS = [
    { id: "white_swimsuit",   code: 0, label: "White Swimsuit",   sub: "Lycra Satin",         cli: "hannah_white_swimsuit",   adultOnly: false },
    { id: "white_underwear",  code: 1, label: "White Underwear",  sub: "Cotton Bra+Panties",  cli: "hannah_white_underwear",  adultOnly: false },
    { id: "sonnenfest_denim", code: 3, label: "Sonnenfest Denim", sub: "Tank + Indigo Twill", cli: "hannah_sonnenfest_denim", adultOnly: false },
    { id: "white_panties",    code: 2, label: "White Panties",    sub: "Cotton Briefs",       cli: "hannah_white_panties",    adultOnly: true  },
    { id: "nude",             code: 4, label: "Nude",             sub: "Bare Skin (FULL)",    cli: "none",                    adultOnly: true  },
  ];
  const OUTFIT_MAP = new Map(OUTFIT_PRESETS.map(o => [o.id, o]));

  const ui = {
    mounted: false,
    builtEdition: null,
    openZones: new Set(["pubic", "scalp"]),
    brushTool: "paint",      // "paint" | "erase"
    brushRadius: 2.1,        // [1.0 .. 4.5] grid cells
    brushStrength: 0.65,     // [0.15 .. 1.0]
    brushSymmetry: true,
    showMaskGrid: true,
    painting: false,
    paintEraseStroke: false,
    lastPaintPt: null,
    hoverPt: null,
    undoStack: [],
    redoStack: [],
    last3dPickMsg: "Click any body zone or 3D mesh",
    toastTimer: null,
    pubicCanvas: null,
    scalpCanvas: null,
    pubicRafPending: false,
    scalpRafPending: false,
    controlsMap: new Map(),  // key -> { el, valEl, fmt, get, set }
  };

  function clamp(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
  }

  function smoothstep(e0, e1, x) {
    const t = clamp((x - e0) / (e1 - e0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
  }

  function rgb01ToHex(rgb) {
    const r = clamp(Math.round((rgb[0] || 0) * 255), 0, 255).toString(16).padStart(2, "0");
    const g = clamp(Math.round((rgb[1] || 0) * 255), 0, 255).toString(16).padStart(2, "0");
    const b = clamp(Math.round((rgb[2] || 0) * 255), 0, 255).toString(16).padStart(2, "0");
    return `#${r}${g}${b}`;
  }

  function hexToRgb01(hex) {
    const m = /^#?([0-9a-f]{6})$/i.exec(String(hex || "").trim());
    if (!m) return [0.5, 0.3, 0.2];
    const n = parseInt(m[1], 16);
    return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
  }

  function hash32(x) {
    let h = x >>> 0;
    h = Math.imul(h ^ (h >>> 16), 0x85ebca6b) >>> 0;
    h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35) >>> 0;
    return (h ^ (h >>> 16)) >>> 0;
  }

  function rand01(seed) {
    return hash32(seed) / 4294967296.0;
  }

  function getAp() {
    if (!state.appearanceControls) {
      state.appearanceControls = createDefaultAppearanceControls();
    }
    if (!state.appearanceControls.outfitId || !OUTFIT_MAP.has(state.appearanceControls.outfitId)) {
      state.appearanceControls.outfitId = "white_swimsuit";
    }
    return state.appearanceControls;
  }

  function resolveEffectiveOutfit() {
    const ap = getAp();
    const meta = OUTFIT_MAP.get(ap.outfitId) || OUTFIT_PRESETS[0];
    if (isCensored() && meta.adultOnly) return OUTFIT_PRESETS[0];
    return meta;
  }

  function ensureAppearanceExtraCss() {
    if (typeof document === "undefined" || document.getElementById("ap-w12-extra-css")) return;
    const s = document.createElement("style");
    s.id = "ap-w12-extra-css";
    s.textContent =
      ".ap-age-box{margin:7px 0 6px;padding:6px 7px;border-radius:7px;background:rgba(15,24,38,0.68);border:1px solid rgba(82,183,255,0.22)}" +
      ".ap-age-chips{display:grid;grid-template-columns:repeat(4,1fr);gap:3.5px;margin-top:5px}" +
      ".ap-age-chip{background:#121d2e;color:#c2d7f2;border:1px solid #283f5e;border-radius:5px;padding:3px 2px;font-size:9.3px;font-weight:600;cursor:pointer;text-align:center}" +
      ".ap-age-chip:hover{border-color:#52b7ff;color:#fff}.ap-age-chip.active{background:#173d5c;border-color:#52b7ff;color:#eef8ff}" +
      ".ap-outfit-grid{display:grid;grid-template-columns:1fr 1fr;gap:4.5px;margin-top:4px}" +
      ".ap-outfit-btn{display:flex;flex-direction:column;align-items:flex-start;gap:1px;background:#111b2b;color:#dce8f8;border:1px solid #283d5b;border-radius:6px;padding:5px 7px;font-size:10px;font-weight:700;cursor:pointer;text-align:left}" +
      ".ap-outfit-btn small{font-size:8.6px;font-weight:500;color:#8ea6c7}.ap-outfit-btn:hover:not(.locked){border-color:#52b7ff;color:#fff}" +
      ".ap-outfit-btn.active{background:linear-gradient(135deg,#163e5c,#174738);border-color:#45d483;color:#effff6}.ap-outfit-btn.active small{color:#a8f3cb}" +
      ".ap-outfit-btn.span2{grid-column:span 2;flex-direction:row;align-items:center;justify-content:space-between}" +
      ".ap-outfit-btn.locked{opacity:0.46;border-style:dashed;cursor:not-allowed}";
    document.head.appendChild(s);
  }

  function applyOutfitPreset(outfitId, opts) {
    const ap = getAp();
    const meta = OUTFIT_MAP.get(outfitId);
    if (!meta) return false;
    if (isCensored() && meta.adultOnly) {
      if (!opts || !opts.silent) {
        showToast(`Switch Edition to FULL (18-95y) to unlock ${meta.label}`, true);
      }
      return false;
    }
    ap.outfitId = meta.id;
    const isNude = (meta.id === "nude");
    if (!opts || !opts.skipLayerSync) {
      state.showSkin = true;
      state.showHair = true;
      state.showClothing = !isNude;
      const syncBtn = (id, on) => {
        const b = document.getElementById(id);
        if (b && b.classList) b.classList.toggle("active", Boolean(on));
      };
      syncBtn("btn-skin", state.showSkin);
      syncBtn("btn-hair", state.showHair);
      syncBtn("btn-clothing", state.showClothing);
      if (typeof window !== "undefined" && window.bsRealtimeActionController && window.bsRealtimeActionController.garment) {
        const g = window.bsRealtimeActionController.garment;
        g.enabled = state.showClothing;
        if (state.showClothing && g.state !== "worn") {
          g.state = "worn";
          g.progress = 0.0;
        }
        const gv = document.getElementById("btn-rt-garment");
        if (gv) gv.textContent = state.showClothing ? "Suit: On" : "Suit: Off";
      }
      if (typeof window !== "undefined" && typeof window.bsSyncQuickLayerPill === "function") {
        window.bsSyncQuickLayerPill();
      }
    }
    syncAllInputsFromState();
    updateCliPreview();
    if (!opts || !opts.silent) {
      showToast(`Outfit: ${meta.label} (${meta.sub})`);
    }
    return true;
  }

  function setLiveAgeYears(ageYears, syncTraits) {
    const age = clamp(Math.round(Number(ageYears) || 22), 18, 95);
    state.ageYears = age;
    const agSl = document.getElementById("age-slider");
    const agVal = document.getElementById("age-val");
    if (agSl) agSl.value = String(age);
    if (agVal) agVal.textContent = `${age} y`;
    if (typeof updateContainmentPill === "function") updateContainmentPill();
    if (syncTraits) {
      applyAgeSyncToCurrent(true);
    } else {
      syncAllInputsFromState();
      schedulePubicDraw();
      scheduleScalpDraw();
      updateCliPreview();
    }
    return age;
  }

  function isCensored() {
    return getAp().editionMode === "CENSORED";
  }

  function snakeEnumPubic(pascal) {
    const map = {
      NaturalTriangle: "natural_triangle",
      FullNaturalExtended: "full_natural_extended",
      TrimmedNeat: "trimmed_neat",
      LandingStrip: "landing_strip",
      InvertedTriangle: "inverted_triangle",
      BrazilianMinimal: "brazilian_minimal",
      BareShaved: "bare_shaved",
      SparseSenescent: "sparse_senescent",
      CustomPaintedMask: "custom_painted_mask",
    };
    return map[pascal] || "natural_triangle";
  }

  function parseEnumPubic(val) {
    if (!val) return "NaturalTriangle";
    const norm = String(val).trim().toLowerCase().replace(/[^a-z0-9]/g, "");
    for (const p of PUBIC_PRESETS) {
      if (p.id.toLowerCase() === norm) return p.id;
    }
    return "NaturalTriangle";
  }

  function snakeHairline(pascal) {
    const map = { Oval: "oval", Straight: "straight", WidowsPeak: "widows_peak", RecededM: "receded_m" };
    return map[pascal] || "oval";
  }

  function parseHairline(val) {
    const norm = String(val || "").trim().toLowerCase().replace(/[^a-z0-9]/g, "");
    if (norm === "straight") return "Straight";
    if (norm === "widowspeak") return "WidowsPeak";
    if (norm === "recededm" || norm === "mshaped" || norm === "recedingnorwood") return "RecededM";
    return "Oval";
  }

  function snakeNailShape(pascal) {
    const map = { Natural: "natural", Square: "square", Oval: "oval", Almond: "almond" };
    return map[pascal] || "natural";
  }

  function parseNailShape(val) {
    const norm = String(val || "").trim().toLowerCase().replace(/[^a-z0-9]/g, "");
    if (norm === "square" || norm === "squoval") return "Square";
    if (norm === "oval" || norm === "naturaloval") return "Oval";
    if (norm === "almond" || norm === "stiletto") return "Almond";
    return "Natural";
  }

  function snakeCurl(pascal) {
    return String(pascal || "Type1B").replace(/^Type/i, "").toLowerCase();
  }

  function parseCurl(val) {
    const norm = String(val || "").trim().toLowerCase().replace(/[^a-z0-9]/g, "");
    for (const c of CURL_CLASSES) {
      if (c.toLowerCase() === norm || c.slice(4).toLowerCase() === norm) return c;
    }
    return "Type1B";
  }

  function encodeMaskHex(mask) {
    let out = "";
    for (let i = 0; i < MASK_LEN; ++i) {
      out += clamp(mask[i] | 0, 0, 255).toString(16).padStart(2, "0");
    }
    return out;
  }

  function decodeMaskHex(hex, target) {
    const s = String(hex || "").trim();
    if (s.length !== MASK_LEN * 2 || !/^[0-9a-fA-F]+$/.test(s)) return false;
    for (let i = 0; i < MASK_LEN; ++i) {
      target[i] = parseInt(s.slice(i * 2, i * 2 + 2), 16);
    }
    return true;
  }

  // =========================================================================
  // 1. Analytical Pubic Hair Spatial Mask & Gaussian Mouse-Brush Engine
  //    Convention matches C++ bs::PubicHairSpec:
  //    u_norm in [-1, +1] (anatomical right -> left), v_norm in [0, 1] (inferior -> superior)
  // =========================================================================
  function evalAnalyticalPubicMask(preset, uNorm, vNorm, ph) {
    if (preset === "BareShaved") return 0.0;
    const isMale = (state.sexMorph || 0) >= 0.5;
    const sup = clamp(ph.superiorExtent01, 0.05, 1.0);
    const lat = clamp(ph.lateralWidth01, 0.08, 1.0);
    const inf = clamp(ph.labialInferiorExtent01, 0.0, 1.0);

    const vBot = clamp(0.42 - 0.36 * inf, 0.04, 0.55);
    const vTop = clamp(0.50 + 0.44 * sup, 0.45, 0.96);
    const au = Math.abs(uNorm);

    if (preset === "LandingStrip") {
      const halfW = 0.07 + 0.16 * lat;
      const topGate = 1.0 - smoothstep(vTop - 0.06, vTop + 0.03, vNorm);
      const botGate = smoothstep(vBot - 0.04, vBot + 0.05, vNorm);
      const sideGate = 1.0 - smoothstep(halfW * 0.72, halfW * 1.08, au);
      return clamp(topGate * botGate * sideGate, 0.0, 1.0);
    }

    if (preset === "BrazilianMinimal") {
      const vMin = Math.max(vBot, 0.34);
      const vMax = Math.min(vTop, 0.76);
      const t = clamp((vNorm - vMin) / Math.max(0.12, vMax - vMin), 0.0, 1.0);
      const halfW = (0.04 + 0.22 * lat * Math.pow(t, 0.85)) * (1.0 - 0.18 * Math.pow(t, 3.0));
      const topGate = 1.0 - smoothstep(vMax - 0.06, vMax + 0.04, vNorm);
      const botGate = smoothstep(vMin - 0.04, vMin + 0.05, vNorm);
      const sideGate = 1.0 - smoothstep(halfW * 0.65, halfW * 1.12, au);
      return clamp(topGate * botGate * sideGate, 0.0, 1.0);
    }

    if (preset === "InvertedTriangle") {
      const t = clamp((vNorm - vBot) / Math.max(0.15, vTop - vBot), 0.0, 1.0);
      const halfW = (0.05 + 0.58 * lat * t);
      const topGate = 1.0 - smoothstep(vTop - 0.05, vTop + 0.03, vNorm);
      const botGate = smoothstep(vBot - 0.04, vBot + 0.04, vNorm);
      const sideGate = 1.0 - smoothstep(halfW * 0.78, halfW * 1.06, au);
      return clamp(topGate * botGate * sideGate, 0.0, 1.0);
    }

    if (preset === "TrimmedNeat") {
      const vMax = clamp(vTop - 0.06, 0.44, 0.86);
      const t = clamp((vNorm - vBot) / Math.max(0.15, vMax - vBot), 0.0, 1.0);
      const halfW = (0.07 + 0.46 * lat * Math.pow(t, 0.72)) * (1.0 - 0.12 * Math.max(0, t - 0.75) * 4.0);
      const topGate = 1.0 - smoothstep(vMax - 0.06, vMax + 0.04, vNorm);
      const botGate = smoothstep(vBot - 0.04, vBot + 0.05, vNorm);
      const sideGate = 1.0 - smoothstep(halfW * 0.76, halfW * 1.08, au);
      return clamp(topGate * botGate * sideGate, 0.0, 1.0);
    }

    // NaturalTriangle, FullNaturalExtended, SparseSenescent
    const extBoost = (preset === "FullNaturalExtended") ? 1.24 : 1.0;
    const t = clamp((vNorm - vBot) / Math.max(0.18, vTop - vBot), 0.0, 1.0);
    let halfW = (0.10 + 0.56 * lat * extBoost * Math.pow(t, 0.68)) * (isMale ? 1.08 : 1.0);
    // Natural rounded upper mons border (or male diamond peak toward linea alba)
    let topEdge = vTop - (isMale ? (0.14 * au * au) : (0.06 * au * au));
    if (isMale || preset === "FullNaturalExtended") {
      const trailW = 0.08 + 0.06 * lat;
      if (au < trailW && vNorm >= vTop - 0.08) {
        const trail = (1.0 - smoothstep(trailW * 0.4, trailW * 1.1, au)) *
                      (1.0 - smoothstep(vTop - 0.02, Math.min(0.99, vTop + 0.18), vNorm));
        topEdge = Math.max(topEdge, vTop + 0.14 * trail);
      }
    }
    const topGate = 1.0 - smoothstep(topEdge - 0.10, topEdge + 0.05, vNorm);
    const botGate = smoothstep(vBot - 0.06, vBot + 0.08, vNorm);
    const sideGate = 1.0 - smoothstep(halfW * 0.62, halfW * 1.15, au);
    let d = topGate * botGate * sideGate;

    if (preset === "FullNaturalExtended") {
      // Soft feathering onto medial inguinal creases
      const ing = smoothstep(0.18, 0.46, vNorm) * (1.0 - smoothstep(0.55, 0.85, vNorm)) *
                  (1.0 - smoothstep(halfW * 0.9, Math.min(0.98, halfW * 1.38), au)) * 0.36;
      d = clamp(d + ing, 0.0, 1.0);
    }

    if (preset === "SparseSenescent") {
      // Postmenopausal / geriatric peripheral thinning & subtle organic patchiness
      const core = Math.exp(-((au * au) / 0.16 + Math.pow((vNorm - 0.50) / 0.28, 2.0)));
      const organic = 0.65 + 0.35 * Math.sin(uNorm * 11.3 + vNorm * 7.7) * Math.cos(uNorm * 5.9 - vNorm * 9.1);
      d = clamp(d * (0.28 + 0.62 * core) * organic, 0.0, 0.82);
    }

    return clamp(d, 0.0, 1.0);
  }

  function pushUndoSnapshot() {
    const mask = getAp().pubicHair.customMask;
    ui.undoStack.push(new Uint8Array(mask));
    if (ui.undoStack.length > MAX_HISTORY) ui.undoStack.shift();
    ui.redoStack.length = 0;
  }

  function stampPubicPresetToMask(presetId, applyDefaults, recordUndo) {
    const ap = getAp();
    const ph = ap.pubicHair;
    if (recordUndo) pushUndoSnapshot();
    const meta = PUBIC_PRESETS.find(p => p.id === presetId);
    if (applyDefaults && meta && meta.defaults) {
      Object.assign(ph, meta.defaults);
      if (meta.defaults.graying01 === undefined && presetId !== "SparseSenescent" && ph.graying01 > 0.85) {
        ph.graying01 = -1.0;
      }
    }
    ph.shapePreset = presetId;
    if (presetId !== "CustomPaintedMask") {
      for (let row = 0; row < MASK_DIM; ++row) {
        const vNorm = (row + 0.5) / MASK_DIM;
        for (let col = 0; col < MASK_DIM; ++col) {
          const uNorm = ((col + 0.5) / MASK_DIM) * 2.0 - 1.0;
          const val = evalAnalyticalPubicMask(presetId, uNorm, vNorm, ph);
          ph.customMask[row * MASK_DIM + col] = Math.round(clamp(val, 0.0, 1.0) * 255);
        }
      }
      ph.customMaskActive = false;
    }
  }

  function sampleMaskBilinear(mask, u01, v01) {
    if (u01 < 0.0 || u01 > 1.0 || v01 < 0.0 || v01 > 1.0) return 0.0;
    const fx = u01 * (MASK_DIM - 1);
    const fy = v01 * (MASK_DIM - 1);
    const x0 = clamp(Math.floor(fx), 0, MASK_DIM - 1);
    const y0 = clamp(Math.floor(fy), 0, MASK_DIM - 1);
    const x1 = Math.min(MASK_DIM - 1, x0 + 1);
    const y1 = Math.min(MASK_DIM - 1, y0 + 1);
    const tx = fx - x0;
    const ty = fy - y0;
    const c00 = mask[y0 * MASK_DIM + x0];
    const c10 = mask[y0 * MASK_DIM + x1];
    const c01 = mask[y1 * MASK_DIM + x0];
    const c11 = mask[y1 * MASK_DIM + x1];
    const top = c00 + (c10 - c00) * tx;
    const bot = c01 + (c11 - c01) * tx;
    return (top + (bot - top) * ty) / 255.0;
  }

  function sampleEffectivePubicMask(uNorm, vNorm) {
    const ph = getAp().pubicHair;
    // Apply anatomical horizontal & vertical placement offsets (span 160 mm)
    const uShift = uNorm - (ph.centerOffsetXMm / 80.0);
    const vShift = vNorm - (ph.verticalOffsetMm / 160.0);
    if (uShift < -1.0 || uShift > 1.0 || vShift < 0.0 || vShift > 1.0) return 0.0;
    if (ph.customMaskActive) {
      // Scale painted mask around center subtly with lateral/superior/inferior extent sliders
      const latScale = clamp(0.55 / Math.max(0.18, ph.lateralWidth01), 0.55, 2.2);
      const uScaled = uShift * latScale;
      const u01 = 0.5 * (uScaled + 1.0);
      return sampleMaskBilinear(ph.customMask, u01, vShift);
    }
    return evalAnalyticalPubicMask(ph.shapePreset, uShift, vShift, ph);
  }

  function applyBrushStamp(u01, v01, isErase) {
    const ap = getAp();
    const ph = ap.pubicHair;
    if (!ph.customMaskActive) {
      // Preserve current analytical silhouette as starting canvas before first brush stroke
      for (let row = 0; row < MASK_DIM; ++row) {
        const vn = (row + 0.5) / MASK_DIM;
        for (let col = 0; col < MASK_DIM; ++col) {
          const un = ((col + 0.5) / MASK_DIM) * 2.0 - 1.0;
          ph.customMask[row * MASK_DIM + col] = Math.round(evalAnalyticalPubicMask(ph.shapePreset, un, vn, ph) * 255);
        }
      }
      ph.customMaskActive = true;
      ph.shapePreset = "CustomPaintedMask";
      if (ph.density01 < 0.05 && !isErase) ph.density01 = 0.72;
      if (ph.lengthMm < 1.0 && !isErase) ph.lengthMm = 26.0;
    }

    const rCells = clamp(ui.brushRadius, 0.8, 5.0);
    const sigma = Math.max(0.55, rCells * 0.55);
    const str = clamp(ui.brushStrength, 0.1, 1.0);
    const stampOne = (cu01, cv01) => {
      const gx = cu01 * (MASK_DIM - 1);
      const gy = cv01 * (MASK_DIM - 1);
      for (let row = 0; row < MASK_DIM; ++row) {
        for (let col = 0; col < MASK_DIM; ++col) {
          const d = Math.hypot(col - gx, row - gy);
          if (d > rCells * 1.45) continue;
          const w = Math.exp(-0.5 * (d * d) / (sigma * sigma)) * str * 0.45;
          const idx = row * MASK_DIM + col;
          const cur = ph.customMask[idx] / 255.0;
          const nxt = isErase ? (cur * (1.0 - w) - w * 0.25) : (cur + (1.0 - cur) * w + w * 0.12);
          ph.customMask[idx] = Math.round(clamp(nxt, 0.0, 1.0) * 255);
        }
      }
    };
    stampOne(u01, v01);
    if (ui.brushSymmetry) {
      stampOne(1.0 - u01, v01);
    }
    ap.modified = true;
  }

  function applyBrushSegment(p0, p1, isErase) {
    const dist = Math.hypot(p1.u01 - p0.u01, p1.v01 - p0.v01);
    const steps = Math.max(1, Math.ceil(dist * 32));
    for (let i = 0; i <= steps; ++i) {
      const t = i / steps;
      applyBrushStamp(p0.u01 + (p1.u01 - p0.u01) * t, p0.v01 + (p1.v01 - p0.v01) * t, isErase);
    }
  }

  function smoothPubicMask() {
    const ap = getAp();
    const ph = ap.pubicHair;
    pushUndoSnapshot();
    const src = new Uint8Array(ph.customMask);
    for (let r = 0; r < MASK_DIM; ++r) {
      for (let c = 0; c < MASK_DIM; ++c) {
        let acc = 0, wSum = 0;
        for (let dr = -1; dr <= 1; ++dr) {
          for (let dc = -1; dc <= 1; ++dc) {
            const rr = r + dr, cc = c + dc;
            if (rr < 0 || rr >= MASK_DIM || cc < 0 || cc >= MASK_DIM) continue;
            const w = (dr === 0 && dc === 0) ? 4 : ((dr === 0 || dc === 0) ? 2 : 1);
            acc += src[rr * MASK_DIM + cc] * w;
            wSum += w;
          }
        }
        ph.customMask[r * MASK_DIM + c] = Math.round(acc / Math.max(1, wSum));
      }
    }
    ph.customMaskActive = true;
    ph.shapePreset = "CustomPaintedMask";
    ap.modified = true;
    syncAllInputsFromState();
    schedulePubicDraw();
  }

  function resolvePubicGraying01() {
    const ph = getAp().pubicHair;
    if (ph.graying01 >= 0.0) return clamp(ph.graying01, 0.0, 1.0);
    const age = clamp(state.ageYears || 23, 18, 95);
    const irf4 = (state.genotypeSnps && typeof state.genotypeSnps.irf4 === "number") ? state.genotypeSnps.irf4 : 1;
    const mid = 58.0 - 4.0 * irf4;
    const sig = 1.0 / (1.0 + Math.exp(-(age - mid) / 6.8));
    return clamp(age < 28 ? sig * 0.1 : sig, 0.0, 0.96);
  }

  function resolveBaseHairRgb01(melaninShift) {
    let eum = 0.36;
    let phe = 0.16;
    if (typeof evalViewerGenotypeSkin === "function") {
      try {
        const g = evalViewerGenotypeSkin();
        if (g && g.hairColor && g.hairParams) {
          eum = g.hairColor[3];
          phe = g.hairParams[0];
        }
      } catch (_) {}
    }
    const effEum = clamp(eum + (melaninShift || 0), 0.04, 0.98);
    const rLin = clamp(0.46 * Math.exp(-3.40 * effEum - 0.35 * phe), 0.015, 0.65);
    const gLin = clamp(0.36 * Math.exp(-4.35 * effEum - 1.40 * phe), 0.012, 0.52);
    const bLin = clamp(0.24 * Math.exp(-5.60 * effEum - 3.10 * phe), 0.008, 0.38);
    // Gamma-lift slightly for dark-studio 2D preview readability
    return [
      clamp(Math.pow(rLin, 1.0 / 2.05) * 1.15, 0.08, 0.94),
      clamp(Math.pow(gLin, 1.0 / 2.05) * 1.15, 0.06, 0.88),
      clamp(Math.pow(bLin, 1.0 / 2.05) * 1.15, 0.05, 0.80),
    ];
  }

  // =========================================================================
  // 2. Live Retina 2D Pubic Hair Procedural Strand Canvas Renderer (220x220)
  // =========================================================================
  function schedulePubicDraw() {
    if (ui.pubicRafPending) return;
    ui.pubicRafPending = true;
    requestAnimationFrame(() => {
      ui.pubicRafPending = false;
      drawPubicCanvas();
    });
  }

  function drawPubicCanvas() {
    const cvs = ui.pubicCanvas;
    if (!cvs) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const cssSize = 220;
    if (cvs.width !== cssSize * dpr || cvs.height !== cssSize * dpr) {
      cvs.width = cssSize * dpr;
      cvs.height = cssSize * dpr;
    }
    const ctx = cvs.getContext("2d");
    if (!ctx) return;
    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, cssSize, cssSize);

    const ap = getAp();
    const ph = ap.pubicHair;
    const isMale = (state.sexMorph || 0) >= 0.5;

    // 1) Dark-studio clinical anatomical backdrop contour
    const bgGrad = ctx.createRadialGradient(110, 96, 14, 110, 110, 132);
    bgGrad.addColorStop(0, "#1d2433");
    bgGrad.addColorStop(1, "#0b0f18");
    ctx.fillStyle = bgGrad;
    ctx.fillRect(0, 0, cssSize, cssSize);

    // Subtle warm skin-tone mons / pelvic reference contour
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(22, 18);
    ctx.quadraticCurveTo(110, 6, 198, 18);
    ctx.lineTo(206, 98);
    ctx.quadraticCurveTo(180, 160, 136, 208);
    ctx.lineTo(84, 208);
    ctx.quadraticCurveTo(40, 160, 14, 98);
    ctx.closePath();
    const skinGrad = ctx.createRadialGradient(110, 92, 10, 110, 118, 110);
    skinGrad.addColorStop(0, "rgba(218, 174, 146, 0.22)");
    skinGrad.addColorStop(0.7, "rgba(182, 138, 112, 0.12)");
    skinGrad.addColorStop(1, "rgba(120, 90, 74, 0.04)");
    ctx.fillStyle = skinGrad;
    ctx.fill();
    ctx.strokeStyle = "rgba(230, 198, 150, 0.24)";
    ctx.lineWidth = 1.0;
    ctx.stroke();

    // Dashed inguinal crease & midline anatomical reference guides
    ctx.strokeStyle = "rgba(142, 160, 188, 0.20)";
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(110, 8);
    ctx.lineTo(110, 212);
    ctx.moveTo(28, 76);
    ctx.quadraticCurveTo(72, 134, 92, 206);
    ctx.moveTo(192, 76);
    ctx.quadraticCurveTo(148, 134, 128, 206);
    ctx.stroke();
    ctx.setLineDash([]);

    // Subtle anatomical symphysis / cleft orientation mark
    ctx.strokeStyle = "rgba(230, 198, 150, 0.18)";
    ctx.beginPath();
    if (isMale) {
      ctx.arc(110, 158, 16, Math.PI * 1.1, Math.PI * 1.9);
    } else {
      ctx.moveTo(110, 146);
      ctx.lineTo(110, 196);
    }
    ctx.stroke();
    ctx.restore();

    // 2) Optional 16x16 Mask Density Grid Heatmap
    const cellPx = cssSize / MASK_DIM;
    let coveredCells = 0;
    let maskSum = 0;
    for (let row = 0; row < MASK_DIM; ++row) {
      const py = cssSize - (row + 1) * cellPx; // row 0 = inferior (bottom), row 15 = superior (top)
      const vNorm = (row + 0.5) / MASK_DIM;
      for (let col = 0; col < MASK_DIM; ++col) {
        const px = col * cellPx;
        const uNorm = ((col + 0.5) / MASK_DIM) * 2.0 - 1.0;
        const mVal = ph.customMaskActive
          ? (ph.customMask[row * MASK_DIM + col] / 255.0)
          : evalAnalyticalPubicMask(ph.shapePreset, uNorm, vNorm, ph);
        maskSum += mVal;
        if (mVal > 0.12) coveredCells++;
        if (ui.showMaskGrid) {
          if (mVal > 0.02) {
            ctx.fillStyle = ph.customMaskActive
              ? `rgba(244, 143, 177, ${(mVal * 0.24).toFixed(3)})`
              : `rgba(82, 183, 255, ${(mVal * 0.19).toFixed(3)})`;
            ctx.fillRect(px + 0.5, py + 0.5, cellPx - 1, cellPx - 1);
          }
          ctx.strokeStyle = "rgba(82, 183, 255, 0.07)";
          ctx.lineWidth = 0.5;
          ctx.strokeRect(px, py, cellPx, cellPx);
        }
      }
    }

    // 3) Procedural Curled Terminal Hair Strands (deterministic, zero jitter!)
    const dens = clamp(ph.density01, 0.0, 1.0);
    const abund = clamp(ph.abundance01, 0.0, 1.0);
    const lenMm = clamp(ph.lengthMm, 0.0, 75.0);
    const coarseUm = clamp(ph.coarsenessUm, 50.0, 140.0);
    const curl = clamp(ph.curlTightness01, 0.0, 1.0);
    const grayFrac = resolvePubicGraying01();
    const baseRgb = resolveBaseHairRgb01(ph.melaninShift);

    const maxCandidates = Math.round(1250 * (0.15 + 0.85 * dens) * (0.45 + 0.70 * abund));
    const strokeW = 0.58 + ((coarseUm - 50.0) / 90.0) * 1.48;
    const baseLenPx = lenMm <= 0.4 ? 0.0 : (2.2 + Math.pow(lenMm / 75.0, 0.78) * 28.0);
    let renderedStrands = 0;

    if (baseLenPx > 0.1 && dens > 0.01 && abund > 0.01) {
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      const segs = lenMm > 14 ? 5 : 3;

      for (let i = 0; i < maxCandidates; ++i) {
        const s0 = (i * 19937 + 0x4A13) >>> 0;
        const u01 = rand01(s0 + 1);
        const v01 = rand01(s0 + 2);
        const uNorm = u01 * 2.0 - 1.0;
        const maskVal = sampleEffectivePubicMask(uNorm, v01);
        if (maskVal <= 0.03) continue;
        // Soft abundance-scaled edge probability
        const thresh = rand01(s0 + 3);
        const prob = clamp(Math.pow(maskVal, 1.05 - 0.35 * abund), 0.0, 1.0);
        if (thresh > prob) continue;

        renderedStrands++;
        const x0 = u01 * cssSize;
        const y0 = (1.0 - v01) * cssSize;

        // Anatomical growth flow: converges softly down and inward toward midline
        const dirX = -uNorm * (0.34 + 0.18 * (1.0 - v01)) + (rand01(s0 + 4) - 0.5) * 0.55;
        const dirY = 0.84 + 0.25 * rand01(s0 + 5);
        const dNorm = Math.hypot(dirX, dirY) || 1.0;
        const ux = dirX / dNorm;
        const uy = dirY / dNorm;
        const pxPerp = -uy;
        const pyPerp = ux;

        const strandLen = baseLenPx * (0.62 + 0.56 * rand01(s0 + 6)) * (0.65 + 0.35 * maskVal);
        const curlPh = rand01(s0 + 7) * Math.PI * 2.0;
        const curlTurns = (0.4 + 2.8 * curl) * (0.55 + 0.65 * (lenMm / 45.0));
        const curlAmp = (0.6 + 4.4 * curl) * Math.min(1.15, strandLen / 12.0);

        const isGray = rand01(s0 + 8) < grayFrac;
        const shade = 0.76 + 0.42 * rand01(s0 + 9);
        const alpha = clamp(0.45 + 0.42 * maskVal * (0.6 + 0.4 * abund), 0.28, 0.92);

        if (isGray) {
          const gVal = clamp(Math.round(205 * shade), 155, 245);
          ctx.strokeStyle = `rgba(${gVal}, ${Math.min(250, gVal + 5)}, ${Math.min(255, gVal + 12)}, ${alpha.toFixed(2)})`;
        } else {
          const cr = clamp(Math.round(baseRgb[0] * 255 * shade), 14, 245);
          const cg = clamp(Math.round(baseRgb[1] * 255 * shade), 10, 232);
          const cb = clamp(Math.round(baseRgb[2] * 255 * shade), 8, 215);
          ctx.strokeStyle = `rgba(${cr}, ${cg}, ${cb}, ${alpha.toFixed(2)})`;
        }

        ctx.lineWidth = strokeW * (0.82 + 0.34 * rand01(s0 + 10));
        ctx.beginPath();
        ctx.moveTo(x0, y0);
        for (let k = 1; k <= segs; ++k) {
          const frac = k / segs;
          const ang = curlPh + frac * curlTurns * Math.PI;
          const wobble = Math.sin(ang) * curlAmp * Math.sin(frac * Math.PI * 0.85);
          const loopBack = Math.cos(ang) * curlAmp * 0.32 * curl * frac;
          const qx = x0 + ux * (strandLen * frac - loopBack) + pxPerp * wobble;
          const qy = y0 + uy * (strandLen * frac - loopBack) + pyPerp * wobble;
          ctx.lineTo(qx, qy);
        }
        ctx.stroke();
      }
    }

    // 4) Live Mouse Brush Hover Ring (+ Symmetry Ghost Ring)
    if (ui.hoverPt) {
      const rPx = ui.brushRadius * cellPx;
      const erasing = ui.paintEraseStroke || ui.brushTool === "erase";
      const hx = ui.hoverPt.u01 * cssSize;
      const hy = (1.0 - ui.hoverPt.v01) * cssSize;
      ctx.save();
      ctx.strokeStyle = erasing ? "rgba(255, 107, 107, 0.90)" : "rgba(82, 183, 255, 0.90)";
      ctx.lineWidth = 1.4;
      if (erasing) ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.arc(hx, hy, rPx, 0, Math.PI * 2);
      ctx.stroke();
      if (ui.brushSymmetry) {
        const mx = (1.0 - ui.hoverPt.u01) * cssSize;
        ctx.strokeStyle = erasing ? "rgba(255, 107, 107, 0.42)" : "rgba(82, 183, 255, 0.42)";
        ctx.beginPath();
        ctx.arc(mx, hy, rPx, 0, Math.PI * 2);
        ctx.stroke();
      }
      ctx.restore();
    }

    ctx.restore();

    // Update telemetry pill under canvas
    const metaEl = document.getElementById("ap-pubic-meta");
    if (metaEl) {
      const pctArea = Math.round((maskSum / MASK_LEN) * 100);
      const modeTag = ph.customMaskActive ? "Custom Mask" : ph.shapePreset;
      metaEl.innerHTML = `<span><strong>${modeTag}</strong> (${coveredCells}/256 cells)</span><span>${pctArea}% &middot; ${renderedStrands} strands</span>`;
    }
  }

  // =========================================================================
  // 3. Live Full-Length Scalp Hair Profile Canvas Renderer (266x124)
  // =========================================================================
  function scheduleScalpDraw() {
    if (ui.scalpRafPending) return;
    ui.scalpRafPending = true;
    requestAnimationFrame(() => {
      ui.scalpRafPending = false;
      drawScalpCanvas();
    });
  }

  function curlParamsForClass(curlClass) {
    const idx = Math.max(0, CURL_CLASSES.indexOf(curlClass));
    // Returns { freq, amp, zig } across Type1A (0) .. Type4C (11)
    if (idx <= 2) return { freq: 0.5 + idx * 0.4, amp: 0.8 + idx * 1.4, zig: 0.0 };
    if (idx <= 5) return { freq: 2.0 + (idx - 3) * 0.9, amp: 3.4 + (idx - 3) * 1.8, zig: 0.0 };
    if (idx <= 8) return { freq: 4.8 + (idx - 6) * 1.4, amp: 5.8 + (idx - 6) * 1.5, zig: 0.25 };
    return { freq: 9.2 + (idx - 9) * 2.2, amp: 6.5 + (idx - 9) * 1.1, zig: 0.85 };
  }

  function drawScalpCanvas() {
    const cvs = ui.scalpCanvas;
    if (!cvs) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const W = 266;
    const H = 124;
    if (cvs.width !== W * dpr || cvs.height !== H * dpr) {
      cvs.width = W * dpr;
      cvs.height = H * dpr;
    }
    const ctx = cvs.getContext("2d");
    if (!ctx) return;
    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, W, H);

    const sc = getAp().scalpHair;
    const bg = ctx.createLinearGradient(0, 0, 0, H);
    bg.addColorStop(0, "#151d2d");
    bg.addColorStop(1, "#0a0e16");
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, W, H);

    // Right-side length scale ruler (0..90 cm)
    const rootBaseY = 20 + clamp(sc.hairlineHeightMm, -15, 20) * 0.22;
    const maxFallPx = H - rootBaseY - 8;
    const ticks = [10, 30, 60, 90];
    ctx.font = "9px system-ui, sans-serif";
    ctx.textAlign = "right";
    for (const cm of ticks) {
      const ty = rootBaseY + (cm / 90.0) * maxFallPx;
      ctx.strokeStyle = "rgba(142, 160, 188, 0.14)";
      ctx.lineWidth = 0.7;
      ctx.beginPath();
      ctx.moveTo(14, ty);
      ctx.lineTo(W - 32, ty);
      ctx.stroke();
      ctx.fillStyle = "rgba(142, 160, 188, 0.65)";
      ctx.fillText(`${cm}cm`, W - 4, ty + 3);
    }

    // Hairline crown guide curve
    const partX = 122 + clamp(sc.partPosition, -1, 1) * 58;
    ctx.strokeStyle = "rgba(230, 198, 150, 0.34)";
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    for (let x = 26; x <= 218; x += 4) {
      const u = (x - 122) / 96.0; // -1..+1
      let y = rootBaseY;
      if (sc.hairlineShape === "Oval") y += 6.0 * u * u;
      else if (sc.hairlineShape === "Straight") y += 1.5 * u * u;
      else if (sc.hairlineShape === "WidowsPeak") y += 6.5 * u * u + 7.5 * Math.exp(-u * u * 24.0);
      else if (sc.hairlineShape === "RecededM") y += 5.0 * u * u - 6.5 * Math.exp(-Math.pow(Math.abs(u) - 0.52, 2.0) * 26.0);
      if (x === 26) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Resolve root and sun-bleached tip colors
    const natRgb = resolveBaseHairRgb01(0.0);
    const dyeB = clamp(sc.dyeBlend01, 0.0, 1.0);
    const rootRgb = [
      natRgb[0] * (1.0 - dyeB) + sc.dyeRgb[0] * dyeB,
      natRgb[1] * (1.0 - dyeB) + sc.dyeRgb[1] * dyeB,
      natRgb[2] * (1.0 - dyeB) + sc.dyeRgb[2] * dyeB,
    ];
    const bleach = clamp(sc.tipSunBleach01, 0.0, 1.0);
    const tipRgb = [
      clamp(rootRgb[0] + bleach * (0.94 - rootRgb[0]) * 0.72, 0.05, 0.98),
      clamp(rootRgb[1] + bleach * (0.82 - rootRgb[1]) * 0.65, 0.04, 0.94),
      clamp(rootRgb[2] + bleach * (0.60 - rootRgb[2]) * 0.52, 0.03, 0.86),
    ];

    const cp = curlParamsForClass(sc.curlClass);
    const effAmp = cp.amp * (0.45 + 1.15 * clamp(sc.waveAmplitude01, 0.0, 1.0));
    const loft = clamp(sc.volumeLoft01, 0.0, 1.0);
    const dens = clamp(sc.density01, 0.0, 1.0);
    const frizz = clamp(sc.frizzFlyaways01, 0.0, 1.0);
    const lineW = 0.75 + ((clamp(sc.coarsenessUm, 45, 115) - 45.0) / 70.0) * 1.55;
    const fallPx = Math.max(4.0, (clamp(sc.lengthCm, 0.5, 90.0) / 90.0) * maxFallPx);
    const strandCount = Math.round(14 + 34 * dens);

    ctx.lineCap = "round";
    for (let i = 0; i < strandCount; ++i) {
      const s = (i * 7919 + 0x21B7) >>> 0;
      const fracX = strandCount > 1 ? (i / (strandCount - 1)) : 0.5;
      const u = fracX * 2.0 - 1.0; // -1..1
      const rx = 34 + fracX * 176 + (rand01(s + 1) - 0.5) * 4.0;
      const sideSign = rx >= partX ? 1.0 : -1.0;
      const ry = rootBaseY + 4.0 * u * u;
      const sLen = fallPx * (0.86 + 0.24 * rand01(s + 2));
      const yEnd = Math.min(H - 3, ry + sLen);

      const grad = ctx.createLinearGradient(rx, ry, rx, yEnd);
      const shade = 0.78 + 0.36 * rand01(s + 3);
      const r0 = clamp(Math.round(rootRgb[0] * 255 * shade), 12, 248);
      const g0 = clamp(Math.round(rootRgb[1] * 255 * shade), 10, 240);
      const b0 = clamp(Math.round(rootRgb[2] * 255 * shade), 8, 228);
      const r1 = clamp(Math.round(tipRgb[0] * 255 * shade), 18, 255);
      const g1 = clamp(Math.round(tipRgb[1] * 255 * shade), 14, 248);
      const b1 = clamp(Math.round(tipRgb[2] * 255 * shade), 10, 236);
      grad.addColorStop(0.0, `rgba(${r0},${g0},${b0},0.92)`);
      grad.addColorStop(0.55, `rgba(${Math.round((r0 + r1) * 0.5)},${Math.round((g0 + g1) * 0.5)},${Math.round((b0 + b1) * 0.5)},0.88)`);
      grad.addColorStop(1.0, `rgba(${r1},${g1},${b1},0.30)`);

      ctx.strokeStyle = grad;
      ctx.lineWidth = lineW * (0.8 + 0.35 * rand01(s + 4));
      const ph = rand01(s + 5) * Math.PI * 2.0;
      const steps = 22;
      ctx.beginPath();
      for (let k = 0; k <= steps; ++k) {
        const t = k / steps;
        const flare = sideSign * loft * 14.0 * Math.sin(t * Math.PI * 0.75) * Math.min(1.0, Math.abs(rx - partX) / 48.0 + 0.25);
        const waveArg = ph + t * cp.freq * Math.PI * 2.0;
        let wave = Math.sin(waveArg);
        if (cp.zig > 0.01) {
          // Sharp zigzag coil contribution for Type 3C-4C
          const tri = (2.0 / Math.PI) * Math.asin(Math.sin(waveArg));
          wave = wave * (1.0 - cp.zig) + tri * cp.zig;
        }
        const fz = frizz > 0.02 ? (Math.sin(t * 27.0 + s) * frizz * 4.2 * t) : 0.0;
        const x = rx + flare + wave * effAmp * (0.25 + 0.75 * t) + fz;
        const y = ry + sLen * t - Math.sin(t * Math.PI) * loft * 4.0;
        if (k === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    }

    // Active parting indicator dot & length marker
    ctx.fillStyle = "#52b7ff";
    ctx.beginPath();
    ctx.arc(partX, rootBaseY + 1, 3.0, 0, Math.PI * 2);
    ctx.fill();

    const activeY = clamp(rootBaseY + fallPx, rootBaseY + 4, H - 5);
    ctx.strokeStyle = "rgba(82, 183, 255, 0.75)";
    ctx.setLineDash([2, 2]);
    ctx.lineWidth = 1.0;
    ctx.beginPath();
    ctx.moveTo(16, activeY);
    ctx.lineTo(W - 32, activeY);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.fillStyle = "#bfe4ff";
    ctx.font = "bold 9.5px system-ui, sans-serif";
    ctx.textAlign = "left";
    ctx.fillText(`${sc.curlClass} | ${sc.lengthCm.toFixed(1)} cm | ${Math.round(sc.coarsenessUm)} um`, 8, 12);

    ctx.restore();
  }

  function updateNailPreview() {
    const svg = document.getElementById("ap-nail-svg");
    if (!svg) return;
    const n = getAp().nails;
    const lenExtra = clamp(n.fingernailLengthMm, 0, 18) * 1.45; // 0..26 px
    const topY = Math.max(4, 34 - lenExtra);
    let d = "";
    if (n.nailShape === "Square") {
      d = `M 16 44 L 16 ${topY + 2} Q 16 ${topY} 19 ${topY} L 37 ${topY} Q 40 ${topY} 40 ${topY + 2} L 40 44 Q 28 49 16 44 Z`;
    } else if (n.nailShape === "Oval") {
      d = `M 16 44 L 16 ${topY + 9} Q 16 ${topY} 28 ${topY} Q 40 ${topY} 40 ${topY + 9} L 40 44 Q 28 49 16 44 Z`;
    } else if (n.nailShape === "Almond") {
      d = `M 16 44 L 18 ${topY + 11} Q 22 ${topY} 28 ${topY - 2} Q 34 ${topY} 38 ${topY + 11} L 40 44 Q 28 49 16 44 Z`;
    } else {
      d = `M 16 44 L 16 ${topY + 6} Q 16 ${topY} 28 ${topY} Q 40 ${topY} 40 ${topY + 6} L 40 44 Q 28 49 16 44 Z`;
    }
    const op = clamp(n.polishOpacity01, 0, 1);
    const pr = Math.round(n.polishRgb[0] * 255);
    const pg = Math.round(n.polishRgb[1] * 255);
    const pb = Math.round(n.polishRgb[2] * 255);
    const nailEl = svg.querySelector("#ap-nail-plate");
    const polEl = svg.querySelector("#ap-nail-polish");
    const tipLbl = document.getElementById("ap-nail-readout");
    if (nailEl) nailEl.setAttribute("d", d);
    if (polEl) {
      polEl.setAttribute("d", d);
      polEl.setAttribute("fill", `rgba(${pr},${pg},${pb},${op.toFixed(2)})`);
    }
    if (tipLbl) {
      tipLbl.textContent = `${n.nailShape} | Finger ${n.fingernailLengthMm.toFixed(1)} mm | Toe ${n.toenailLengthMm.toFixed(1)} mm | Polish ${Math.round(op * 100)}%`;
    }
  }

  // =========================================================================
  // 4. Character & Age Sync Presets (Hannah 22y, Hannah 90y, Kira 21y, Lukas 22y, Neutral)
  // =========================================================================
  function syncGlobalSexAge(sexMorph, ageYears, genotypeId) {
    if (typeof applyGenotypePreset === "function" && genotypeId) {
      try { applyGenotypePreset(genotypeId); } catch (_) {}
    }
    state.sexMorph = sexMorph;
    state.ageYears = ageYears;
    if (state.sexMode === "female" || state.sexMode === "male") {
      state.sexMode = sexMorph >= 0.5 ? "male" : "female";
    }
    const sxSl = document.getElementById("sex-slider");
    const sxVal = document.getElementById("sex-val");
    if (sxSl) sxSl.value = String(sexMorph);
    if (sxVal) {
      const pct = Math.round(sexMorph * 100);
      sxVal.textContent = pct <= 0 ? `${pct}% F` : `${pct}% M`;
    }
    const agSl = document.getElementById("age-slider");
    const agVal = document.getElementById("age-val");
    if (agSl) agSl.value = String(Math.round(ageYears));
    if (agVal) agVal.textContent = `${Math.round(ageYears)} y`;
    if (typeof updateContainmentPill === "function") updateContainmentPill();
  }

  function applyCharacterAppearancePreset(presetKey) {
    const prevEdition = getAp().editionMode;
    const prevOutfit = getAp().outfitId || "white_swimsuit";
    const fresh = createDefaultAppearanceControls();
    fresh.editionMode = prevEdition;
    fresh.outfitId = prevOutfit;
    fresh.presetId = presetKey;
    fresh.modified = (presetKey !== "neutral");

    if (presetKey === "hannah_22") {
      syncGlobalSexAge(0.0, 22, "hannah_moeller");
      Object.assign(fresh.pubicHair, {
        shapePreset: "NaturalTriangle", density01: 0.74, abundance01: 0.70, coarsenessUm: 86,
        curlTightness01: 0.64, lengthMm: 30, superiorExtent01: 0.56, lateralWidth01: 0.54,
        labialInferiorExtent01: 0.58, graying01: 0.0, melaninShift: 0.08,
      });
      Object.assign(fresh.scalpHair, {
        lengthCm: 58.0, density01: 0.86, coarsenessUm: 68, curlClass: "Type1C",
        waveAmplitude01: 0.30, volumeLoft01: 0.58, partPosition: -0.15, hairlineHeightMm: 0.0,
        hairlineShape: "Oval", frizzFlyaways01: 0.22, tipSunBleach01: 0.28, dyeBlend01: 0.0,
      });
      Object.assign(fresh.regionalBodyHair.eyebrows, { thickness01: 0.46, archHeight01: 0.58, density01: 0.74, glabellaFill01: 0.04, tailLength01: 0.70 });
      Object.assign(fresh.regionalBodyHair.eyelashes, { upperLengthMm: 10.2, lowerLengthMm: 5.6, curl01: 0.62, density01: 0.78 });
      Object.assign(fresh.regionalBodyHair.axillary, { density01: 0.42, lengthMm: 14, coarsenessUm: 76, coverage01: 0.55, shaved01: 0.35, trimLengthMm: -1 });
      Object.assign(fresh.skinDetails, { freckleDensity01: 0.72, freckleSpreadBody01: 0.48, moleNevusDensity01: 0.16, veinVisibility01: 0.24, skinOilinessSheen01: 0.30, tanIntensity01: 0.18, wrinkleDepthScale: 0.65, poreSizeScale: 0.88 });
      Object.assign(fresh.nails, { fingernailLengthMm: 2.4, toenailLengthMm: 1.0, nailShape: "Natural", polishOpacity01: 0.0 });
      Object.assign(fresh.mammaryDetails, { areolaDiameterMm: 36, areolaPigment01: 0.26, nippleDiameterMm: 10.5, nippleProjectionMm: 6.5, montgomeryTubercles01: 0.28 });
      Object.assign(fresh.faceMicro, { canthalTiltDeg: 4.0, eyelidCreaseDepth01: 0.60, upperLipFullness: 0.56, lowerLipFullness: 0.62, earSizeScale: 0.96, earProtrusionDeg: -1.0, earlobeAttached01: 0.18, cheekboneProminence: 0.58, jawWidthScale: 0.94, clavicleDefinition01: 0.62, navelDepth01: 0.58 });
    } else if (presetKey === "hannah_90") {
      syncGlobalSexAge(0.0, 90, "hannah_moeller");
      Object.assign(fresh.pubicHair, {
        shapePreset: "SparseSenescent", density01: 0.24, abundance01: 0.22, coarsenessUm: 72,
        curlTightness01: 0.44, lengthMm: 20, superiorExtent01: 0.40, lateralWidth01: 0.38,
        labialInferiorExtent01: 0.32, graying01: 0.94, melaninShift: -0.10,
      });
      Object.assign(fresh.scalpHair, {
        lengthCm: 28.0, density01: 0.52, coarsenessUm: 58, curlClass: "Type2A",
        waveAmplitude01: 0.32, volumeLoft01: 0.34, partPosition: -0.12, hairlineHeightMm: 7.5,
        hairlineShape: "Oval", frizzFlyaways01: 0.36, tipSunBleach01: 0.05, dyeBlend01: 0.0,
      });
      Object.assign(fresh.regionalBodyHair.eyebrows, { thickness01: 0.30, archHeight01: 0.44, density01: 0.38, glabellaFill01: 0.02, tailLength01: 0.42 });
      Object.assign(fresh.regionalBodyHair.eyelashes, { upperLengthMm: 7.0, lowerLengthMm: 3.8, curl01: 0.38, density01: 0.44 });
      Object.assign(fresh.regionalBodyHair.axillary, { density01: 0.10, lengthMm: 10, coarsenessUm: 62, coverage01: 0.24, shaved01: 0.0, trimLengthMm: -1 });
      Object.assign(fresh.regionalBodyHair.lowerLegsThighs, { density01: 0.08, lengthMm: 6, coarsenessUm: 44, coverage01: 0.22 });
      Object.assign(fresh.skinDetails, { freckleDensity01: 0.58, freckleSpreadBody01: 0.66, moleNevusDensity01: 0.36, veinVisibility01: 0.68, skinOilinessSheen01: 0.12, stretchMarks01: 0.32, cellulite01: 0.46, tanIntensity01: 0.14, wrinkleDepthScale: 1.92, poreSizeScale: 1.24 });
      Object.assign(fresh.nails, { fingernailLengthMm: 1.4, toenailLengthMm: 0.8, nailShape: "Natural", polishOpacity01: 0.0 });
      Object.assign(fresh.mammaryDetails, { areolaDiameterMm: 42, areolaPigment01: 0.30, nippleDiameterMm: 11.5, nippleProjectionMm: 5.0, montgomeryTubercles01: 0.18 });
      Object.assign(fresh.faceMicro, { canthalTiltDeg: 0.5, eyelidCreaseDepth01: 0.78, upperLipFullness: 0.32, lowerLipFullness: 0.38, earSizeScale: 1.12, earProtrusionDeg: 2.0, earlobeAttached01: 0.24, cheekboneProminence: 0.52, jawWidthScale: 0.92, clavicleDefinition01: 0.72, navelDepth01: 0.44 });
    } else if (presetKey === "kira_21") {
      syncGlobalSexAge(0.0, 21, "kira_neumann");
      Object.assign(fresh.pubicHair, {
        shapePreset: "TrimmedNeat", density01: 0.76, abundance01: 0.56, coarsenessUm: 94,
        curlTightness01: 0.60, lengthMm: 11, superiorExtent01: 0.48, lateralWidth01: 0.44,
        labialInferiorExtent01: 0.42, graying01: 0.0, melaninShift: 0.14,
      });
      Object.assign(fresh.scalpHair, {
        lengthCm: 54.0, density01: 0.90, coarsenessUm: 78, curlClass: "Type2B",
        waveAmplitude01: 0.56, volumeLoft01: 0.68, partPosition: 0.28, hairlineHeightMm: -1.5,
        hairlineShape: "Oval", frizzFlyaways01: 0.24, tipSunBleach01: 0.18, dyeBlend01: 0.15, dyeRgb: [0.18, 0.11, 0.08],
      });
      Object.assign(fresh.regionalBodyHair.eyebrows, { thickness01: 0.62, archHeight01: 0.60, density01: 0.86, glabellaFill01: 0.08, tailLength01: 0.74 });
      Object.assign(fresh.regionalBodyHair.eyelashes, { upperLengthMm: 11.4, lowerLengthMm: 6.2, curl01: 0.70, density01: 0.86 });
      Object.assign(fresh.regionalBodyHair.axillary, { density01: 0.35, lengthMm: 6, coarsenessUm: 78, coverage01: 0.45, shaved01: 0.75, trimLengthMm: 2 });
      Object.assign(fresh.skinDetails, { freckleDensity01: 0.22, freckleSpreadBody01: 0.16, moleNevusDensity01: 0.14, veinVisibility01: 0.18, skinOilinessSheen01: 0.36, stretchMarks01: 0.04, cellulite01: 0.06, tanIntensity01: 0.34, wrinkleDepthScale: 0.55, poreSizeScale: 0.86 });
      Object.assign(fresh.nails, { fingernailLengthMm: 3.5, toenailLengthMm: 1.0, nailShape: "Oval", polishOpacity01: 0.35, polishRgb: [0.84, 0.64, 0.62] });
      Object.assign(fresh.mammaryDetails, { areolaDiameterMm: 34, areolaPigment01: 0.42, nippleDiameterMm: 10.0, nippleProjectionMm: 6.8, montgomeryTubercles01: 0.26 });
      Object.assign(fresh.faceMicro, { canthalTiltDeg: 5.5, eyelidCreaseDepth01: 0.62, upperLipFullness: 0.64, lowerLipFullness: 0.68, earSizeScale: 0.95, earProtrusionDeg: -2.0, earlobeAttached01: 0.20, cheekboneProminence: 0.66, jawWidthScale: 0.96, dimpleDepth01: 0.32, clavicleDefinition01: 0.68, navelDepth01: 0.60 });
    } else if (presetKey === "lukas_22") {
      syncGlobalSexAge(1.0, 22, "lukas_weber");
      Object.assign(fresh.pubicHair, {
        shapePreset: "FullNaturalExtended", density01: 0.86, abundance01: 0.82, coarsenessUm: 104,
        curlTightness01: 0.72, lengthMm: 42, superiorExtent01: 0.84, lateralWidth01: 0.76,
        labialInferiorExtent01: 0.78, graying01: 0.0, melaninShift: 0.10,
      });
      Object.assign(fresh.scalpHair, {
        lengthCm: 13.0, density01: 0.84, coarsenessUm: 74, curlClass: "Type1B",
        waveAmplitude01: 0.22, volumeLoft01: 0.56, partPosition: -0.42, hairlineHeightMm: 2.0,
        hairlineShape: "Straight", frizzFlyaways01: 0.16, tipSunBleach01: 0.20, dyeBlend01: 0.0,
      });
      Object.assign(fresh.regionalBodyHair.axillary, { density01: 0.78, lengthMm: 32, coarsenessUm: 96, coverage01: 0.78, shaved01: 0.0, trimLengthMm: -1 });
      Object.assign(fresh.regionalBodyHair.forearmsHands, { density01: 0.56, lengthMm: 16, coarsenessUm: 70, coverage01: 0.74 });
      Object.assign(fresh.regionalBodyHair.lowerLegsThighs, { density01: 0.68, lengthMm: 22, coarsenessUm: 78, coverage01: 0.80 });
      Object.assign(fresh.regionalBodyHair.chestAbdomen, { density01: 0.44, lengthMm: 20, coarsenessUm: 76, coverage01: 0.52 });
      Object.assign(fresh.regionalBodyHair.backLumbar, { density01: 0.16, lengthMm: 12, coarsenessUm: 62, coverage01: 0.24 });
      Object.assign(fresh.regionalBodyHair.eyebrows, { thickness01: 0.68, archHeight01: 0.36, density01: 0.82, glabellaFill01: 0.24, tailLength01: 0.72 });
      Object.assign(fresh.regionalBodyHair.eyelashes, { upperLengthMm: 8.8, lowerLengthMm: 4.8, curl01: 0.42, density01: 0.72 });
      Object.assign(fresh.skinDetails, { freckleDensity01: 0.14, freckleSpreadBody01: 0.12, moleNevusDensity01: 0.16, veinVisibility01: 0.30, skinOilinessSheen01: 0.42, stretchMarks01: 0.03, cellulite01: 0.0, tanIntensity01: 0.26, wrinkleDepthScale: 0.72, poreSizeScale: 1.08 });
      Object.assign(fresh.nails, { fingernailLengthMm: 0.8, toenailLengthMm: 0.6, nailShape: "Square", polishOpacity01: 0.0 });
      Object.assign(fresh.mammaryDetails, { areolaDiameterMm: 24, areolaPigment01: 0.30, nippleDiameterMm: 7.5, nippleProjectionMm: 3.5, montgomeryTubercles01: 0.08 });
      Object.assign(fresh.faceMicro, { canthalTiltDeg: 1.0, eyelidCreaseDepth01: 0.48, upperLipFullness: 0.44, lowerLipFullness: 0.48, earSizeScale: 1.04, earProtrusionDeg: 2.5, earlobeAttached01: 0.26, cheekboneProminence: 0.56, jawWidthScale: 1.12, chinProjectionMm: 3.0, clavicleDefinition01: 0.54, navelDepth01: 0.52 });
    } else {
      syncGlobalSexAge(0.0, 23, "canonical_female_23");
    }

    const dst = getAp();
    dst.editionMode = fresh.editionMode;
    dst.outfitId = fresh.outfitId;
    dst.presetId = fresh.presetId;
    dst.modified = fresh.modified;
    const savedMask = dst.pubicHair.customMask;
    Object.assign(dst.pubicHair, fresh.pubicHair);
    dst.pubicHair.customMask = savedMask;
    dst.pubicHair.customMask.set(fresh.pubicHair.customMask);
    Object.assign(dst.regionalBodyHair.axillary, fresh.regionalBodyHair.axillary);
    Object.assign(dst.regionalBodyHair.forearmsHands, fresh.regionalBodyHair.forearmsHands);
    Object.assign(dst.regionalBodyHair.lowerLegsThighs, fresh.regionalBodyHair.lowerLegsThighs);
    Object.assign(dst.regionalBodyHair.chestAbdomen, fresh.regionalBodyHair.chestAbdomen);
    Object.assign(dst.regionalBodyHair.backLumbar, fresh.regionalBodyHair.backLumbar);
    Object.assign(dst.regionalBodyHair.eyebrows, fresh.regionalBodyHair.eyebrows);
    Object.assign(dst.regionalBodyHair.eyelashes, fresh.regionalBodyHair.eyelashes);
    dst.regionalBodyHair.facialVellus01 = fresh.regionalBodyHair.facialVellus01;
    Object.assign(dst.scalpHair, fresh.scalpHair);
    dst.scalpHair.dyeRgb = fresh.scalpHair.dyeRgb.slice();
    Object.assign(dst.skinDetails, fresh.skinDetails);
    Object.assign(dst.nails, fresh.nails);
    dst.nails.polishRgb = fresh.nails.polishRgb.slice();
    Object.assign(dst.mammaryDetails, fresh.mammaryDetails);
    Object.assign(dst.faceMicro, fresh.faceMicro);

    stampPubicPresetToMask(dst.pubicHair.shapePreset, false, false);
    ui.undoStack.length = 0;
    ui.redoStack.length = 0;
    syncAllInputsFromState();
    updateBodyMapSilhouette();
    schedulePubicDraw();
    scheduleScalpDraw();
    updateNailPreview();
    updateCliPreview();
    const niceLabel = presetKey === "hannah_22" ? "22y Hannah" : (presetKey === "hannah_90" ? "90y Elderly" : presetKey.replace("_", " "));
    showToast(`Applied preset: ${niceLabel}`);
  }

  function applyAgeSyncToCurrent(silent) {
    const ap = getAp();
    const age = clamp(state.ageYears || 23, 18, 95);
    const ger = smoothstep(55, 90, age);
    const isMale = (state.sexMorph || 0) >= 0.5;
    ap.pubicHair.graying01 = -1.0; // auto-follow age/IRF4
    ap.pubicHair.density01 = clamp((isMale ? 0.82 : 0.72) * (1.0 - (isMale ? 0.40 : 0.68) * ger), 0.12, 1.0);
    ap.pubicHair.abundance01 = clamp((isMale ? 0.78 : 0.68) * (1.0 - (isMale ? 0.38 : 0.66) * ger), 0.12, 1.0);
    ap.pubicHair.coarsenessUm = clamp((isMale ? 100 : 90) - 20 * ger, 50, 140);
    if (ger > 0.65 && !ap.pubicHair.customMaskActive) {
      stampPubicPresetToMask("SparseSenescent", false, !silent);
    } else if (ger < 0.25 && !ap.pubicHair.customMaskActive && ap.pubicHair.shapePreset === "SparseSenescent") {
      stampPubicPresetToMask("NaturalTriangle", false, !silent);
    }
    ap.scalpHair.density01 = clamp(0.84 - 0.34 * ger, 0.30, 1.0);
    ap.scalpHair.coarsenessUm = clamp(72 - 14 * ger, 45, 115);
    ap.scalpHair.hairlineHeightMm = clamp((isMale ? 14.0 : 6.5) * ger, -15, 20);
    ap.skinDetails.wrinkleDepthScale = clamp(0.65 + 1.25 * smoothstep(28, 90, age), 0.2, 2.0);
    ap.skinDetails.veinVisibility01 = clamp(0.20 + 0.50 * ger, 0.0, 1.0);
    ap.skinDetails.skinOilinessSheen01 = clamp(0.36 * (1.0 - 0.65 * ger), 0.06, 1.0);
    ap.modified = true;
    syncAllInputsFromState();
    schedulePubicDraw();
    scheduleScalpDraw();
    updateCliPreview();
    if (!silent) showToast(`Synced hair & skin aging to ${Math.round(age)}y`);
  }

  // =========================================================================
  // 5. Canonical bs::AppearanceControlsSpec JSON Import / Export & CLI Builder
  // =========================================================================
  function exportAppearanceJsonObject() {
    const ap = getAp();
    const cen = isCensored();
    const ph = ap.pubicHair;
    const bh = ap.regionalBodyHair;
    const sc = ap.scalpHair;
    const sk = ap.skinDetails;
    const nl = ap.nails;
    const mm = ap.mammaryDetails;
    const fm = ap.faceMicro;
    const r3 = v => Math.round(v * 1000) / 1000;

    return {
      schema_version: "1.0",
      edition_mode: ap.editionMode,
      outfit_preset: resolveEffectiveOutfit().id,
      pubic_hair: cen ? {
        shape_preset: "bare_shaved",
        density_01: 0.0,
        abundance_01: 0.0,
        coarseness_um: 86.0,
        curl_tightness_01: 0.5,
        length_mm: 0.0,
        superior_extent_01: 0.0,
        lateral_width_01: 0.0,
        labial_inferior_extent_01: 0.0,
        center_offset_x_mm: 0.0,
        vertical_offset_mm: 0.0,
        graying_01: -1.0,
        melanin_shift: 0.0,
        custom_mask_active: false,
        custom_mask_hex: "0".repeat(MASK_LEN * 2),
      } : {
        shape_preset: snakeEnumPubic(ph.shapePreset),
        density_01: r3(ph.density01),
        abundance_01: r3(ph.abundance01),
        coarseness_um: r3(ph.coarsenessUm),
        curl_tightness_01: r3(ph.curlTightness01),
        length_mm: r3(ph.lengthMm),
        superior_extent_01: r3(ph.superiorExtent01),
        lateral_width_01: r3(ph.lateralWidth01),
        labial_inferior_extent_01: r3(ph.labialInferiorExtent01),
        center_offset_x_mm: r3(ph.centerOffsetXMm),
        vertical_offset_mm: r3(ph.verticalOffsetMm),
        graying_01: r3(ph.graying01),
        melanin_shift: r3(ph.melaninShift),
        custom_mask_active: !!ph.customMaskActive,
        custom_mask_hex: encodeMaskHex(ph.customMask),
      },
      body_hair: {
        axillary: {
          density_01: r3(bh.axillary.density01),
          length_mm: r3(bh.axillary.lengthMm),
          coarseness_um: r3(bh.axillary.coarsenessUm),
          coverage_01: r3(bh.axillary.coverage01),
          shaved_01: r3(bh.axillary.shaved01),
          trim_length_mm: r3(bh.axillary.trimLengthMm),
        },
        forearms_hands: {
          density_01: r3(bh.forearmsHands.density01),
          length_mm: r3(bh.forearmsHands.lengthMm),
          coarseness_um: r3(bh.forearmsHands.coarsenessUm),
          coverage_01: r3(bh.forearmsHands.coverage01),
        },
        lower_legs_thighs: {
          density_01: r3(bh.lowerLegsThighs.density01),
          length_mm: r3(bh.lowerLegsThighs.lengthMm),
          coarseness_um: r3(bh.lowerLegsThighs.coarsenessUm),
          coverage_01: r3(bh.lowerLegsThighs.coverage01),
        },
        chest_abdomen: {
          density_01: r3(bh.chestAbdomen.density01),
          length_mm: r3(bh.chestAbdomen.lengthMm),
          coarseness_um: r3(bh.chestAbdomen.coarsenessUm),
          coverage_01: r3(bh.chestAbdomen.coverage01),
        },
        back_lumbar: {
          density_01: r3(bh.backLumbar.density01),
          length_mm: r3(bh.backLumbar.lengthMm),
          coarseness_um: r3(bh.backLumbar.coarsenessUm),
          coverage_01: r3(bh.backLumbar.coverage01),
        },
        eyebrows: {
          thickness_01: r3(bh.eyebrows.thickness01),
          arch_height_01: r3(bh.eyebrows.archHeight01),
          density_01: r3(bh.eyebrows.density01),
          glabella_fill_01: r3(bh.eyebrows.glabellaFill01),
          tail_length_01: r3(bh.eyebrows.tailLength01),
        },
        eyelashes: {
          upper_length_mm: r3(bh.eyelashes.upperLengthMm),
          lower_length_mm: r3(bh.eyelashes.lowerLengthMm),
          curl_01: r3(bh.eyelashes.curl01),
          density_01: r3(bh.eyelashes.density01),
        },
        facial_vellus_01: r3(bh.facialVellus01),
      },
      scalp_hair: {
        length_cm: r3(sc.lengthCm),
        density_01: r3(sc.density01),
        coarseness_um: r3(sc.coarsenessUm),
        curl_class: snakeCurl(sc.curlClass),
        wave_amplitude_01: r3(sc.waveAmplitude01),
        volume_loft_01: r3(sc.volumeLoft01),
        part_position: r3(sc.partPosition),
        hairline_height_mm: r3(sc.hairlineHeightMm),
        hairline_shape: snakeHairline(sc.hairlineShape),
        frizz_flyaways_01: r3(sc.frizzFlyaways01),
        tip_sun_bleach_01: r3(sc.tipSunBleach01),
        dye_blend_01: r3(sc.dyeBlend01),
        dye_rgb: [r3(sc.dyeRgb[0]), r3(sc.dyeRgb[1]), r3(sc.dyeRgb[2])],
      },
      skin_micro: {
        freckle_density_01: r3(sk.freckleDensity01),
        freckle_spread_body_01: r3(sk.freckleSpreadBody01),
        mole_nevus_density_01: r3(sk.moleNevusDensity01),
        vein_visibility_01: r3(sk.veinVisibility01),
        skin_oiliness_sheen_01: r3(sk.skinOilinessSheen01),
        stretch_marks_01: r3(sk.stretchMarks01),
        cellulite_01: r3(sk.cellulite01),
        tan_intensity_01: r3(sk.tanIntensity01),
        wrinkle_depth_scale: r3(sk.wrinkleDepthScale),
        pore_size_scale: r3(sk.poreSizeScale),
        scar_intensity_01: r3(sk.scarIntensity01),
      },
      nails: {
        fingernail_length_mm: r3(nl.fingernailLengthMm),
        toenail_length_mm: r3(nl.toenailLengthMm),
        nail_shape: snakeNailShape(nl.nailShape),
        polish_opacity_01: r3(nl.polishOpacity01),
        polish_rgb: [r3(nl.polishRgb[0]), r3(nl.polishRgb[1]), r3(nl.polishRgb[2])],
      },
      mammary_detail: cen ? {
        areola_diameter_mm: 38.0,
        areola_pigment_01: 0.0,
        nipple_diameter_mm: 11.0,
        nipple_projection_mm: 2.0,
        montgomery_tubercles_01: 0.0,
      } : {
        areola_diameter_mm: r3(mm.areolaDiameterMm),
        areola_pigment_01: r3(mm.areolaPigment01),
        nipple_diameter_mm: r3(mm.nippleDiameterMm),
        nipple_projection_mm: r3(mm.nippleProjectionMm),
        montgomery_tubercles_01: r3(mm.montgomeryTubercles01),
      },
      face_micro: {
        canthal_tilt_deg: r3(fm.canthalTiltDeg),
        eyelid_crease_depth_01: r3(fm.eyelidCreaseDepth01),
        upper_lip_fullness: r3(fm.upperLipFullness),
        lower_lip_fullness: r3(fm.lowerLipFullness),
        ear_size_scale: r3(fm.earSizeScale),
        ear_protrusion_deg: r3(fm.earProtrusionDeg),
        earlobe_attached_01: r3(fm.earlobeAttached01),
        cheekbone_prominence: r3(fm.cheekboneProminence),
        jaw_width_scale: r3(fm.jawWidthScale),
        chin_projection_mm: r3(fm.chinProjectionMm),
        dimple_depth_01: r3(fm.dimpleDepth01),
        clavicle_definition_01: r3(fm.clavicleDefinition01),
        navel_depth_01: r3(fm.navelDepth01),
      },
    };
  }

  function pickNum(obj, keys, fallback, lo, hi) {
    if (!obj || typeof obj !== "object") return fallback;
    for (const k of keys) {
      if (typeof obj[k] === "number" && isFinite(obj[k])) {
        return clamp(obj[k], lo, hi);
      }
    }
    return fallback;
  }

  function pickRgb(obj, keys, fallback) {
    if (!obj || typeof obj !== "object") return fallback.slice();
    for (const k of keys) {
      const a = obj[k];
      if (Array.isArray(a) && a.length >= 3 && a.every(x => typeof x === "number" && isFinite(x))) {
        return [clamp(a[0], 0, 1), clamp(a[1], 0, 1), clamp(a[2], 0, 1)];
      }
    }
    return fallback.slice();
  }

  function importAppearanceJsonObject(raw) {
    if (!raw || typeof raw !== "object") return false;
    const ap = getAp();
    pushUndoSnapshot();

    const outfitRaw = raw.outfit_preset || raw.outfitPreset;
    if (typeof outfitRaw === "string" && OUTFIT_MAP.has(outfitRaw)) {
      applyOutfitPreset(outfitRaw, { silent: true });
    }

    const pSrc = raw.pubic_hair || raw.pubicHair;
    if (pSrc && typeof pSrc === "object") {
      const ph = ap.pubicHair;
      const presetVal = pSrc.shape_preset ?? pSrc.shapePreset;
      if (presetVal !== undefined) ph.shapePreset = parseEnumPubic(presetVal);
      ph.density01 = pickNum(pSrc, ["density_01", "density01"], ph.density01, 0, 1);
      ph.abundance01 = pickNum(pSrc, ["abundance_01", "abundance01"], ph.abundance01, 0, 1);
      ph.coarsenessUm = pickNum(pSrc, ["coarseness_um", "coarsenessUm"], ph.coarsenessUm, 50, 140);
      ph.curlTightness01 = pickNum(pSrc, ["curl_tightness_01", "curlTightness01"], ph.curlTightness01, 0, 1);
      ph.lengthMm = pickNum(pSrc, ["length_mm", "lengthMm"], ph.lengthMm, 0, 75);
      ph.superiorExtent01 = pickNum(pSrc, ["superior_extent_01", "superiorExtent01"], ph.superiorExtent01, 0, 1);
      ph.lateralWidth01 = pickNum(pSrc, ["lateral_width_01", "lateralWidth01"], ph.lateralWidth01, 0, 1);
      ph.labialInferiorExtent01 = pickNum(pSrc, ["labial_inferior_extent_01", "labialInferiorExtent01"], ph.labialInferiorExtent01, 0, 1);
      ph.centerOffsetXMm = pickNum(pSrc, ["center_offset_x_mm", "centerOffsetXMm"], ph.centerOffsetXMm, -15, 15);
      ph.verticalOffsetMm = pickNum(pSrc, ["vertical_offset_mm", "verticalOffsetMm"], ph.verticalOffsetMm, -20, 20);
      const rawGray = pSrc.graying_01 ?? pSrc.graying01;
      if (typeof rawGray === "number" && isFinite(rawGray)) {
        ph.graying01 = rawGray < 0 ? -1.0 : clamp(rawGray, 0, 1);
      }
      ph.melaninShift = pickNum(pSrc, ["melanin_shift", "melaninShift"], ph.melaninShift, -0.5, 0.5);
      const hexStr = pSrc.custom_mask_hex ?? pSrc.customMaskHex;
      const arrMask = pSrc.custom_mask ?? pSrc.customMask;
      let loadedMask = false;
      if (typeof hexStr === "string" && decodeMaskHex(hexStr, ph.customMask)) {
        loadedMask = true;
      } else if (typeof arrMask === "string" && decodeMaskHex(arrMask, ph.customMask)) {
        loadedMask = true;
      } else if (Array.isArray(arrMask) && arrMask.length === MASK_LEN) {
        const isNorm = arrMask.every(v => typeof v === "number" && v >= 0 && v <= 1.0);
        for (let i = 0; i < MASK_LEN; ++i) {
          const v = Number(arrMask[i]) || 0;
          ph.customMask[i] = Math.round(clamp(isNorm ? v * 255 : v, 0, 255));
        }
        loadedMask = true;
      }
      const actFlag = pSrc.custom_mask_active ?? pSrc.customMaskActive;
      ph.customMaskActive = typeof actFlag === "boolean" ? actFlag : (loadedMask && ph.shapePreset === "CustomPaintedMask");
      if (!loadedMask && !ph.customMaskActive) {
        stampPubicPresetToMask(ph.shapePreset, false, false);
      }
    }

    const bSrc = raw.body_hair || raw.regionalBodyHair;
    if (bSrc && typeof bSrc === "object") {
      const bh = ap.regionalBodyHair;
      const ax = bSrc.axillary;
      if (ax) {
        bh.axillary.density01 = pickNum(ax, ["density_01", "density01"], bh.axillary.density01, 0, 1);
        bh.axillary.lengthMm = pickNum(ax, ["length_mm", "lengthMm"], bh.axillary.lengthMm, 0, 65);
        bh.axillary.coarsenessUm = pickNum(ax, ["coarseness_um", "coarsenessUm"], bh.axillary.coarsenessUm, 35, 135);
        bh.axillary.coverage01 = pickNum(ax, ["coverage_01", "coverage01"], bh.axillary.coverage01, 0, 1);
        bh.axillary.shaved01 = pickNum(ax, ["shaved_01", "shaved01"], bh.axillary.shaved01, 0, 1);
        const rawTrim = ax.trim_length_mm ?? ax.trimLengthMm;
        if (typeof rawTrim === "number" && isFinite(rawTrim)) {
          bh.axillary.trimLengthMm = rawTrim < 0 ? -1.0 : clamp(rawTrim, 0, 65);
        }
      }
      const loadZone = (dst, src) => {
        if (!src || typeof src !== "object") return;
        dst.density01 = pickNum(src, ["density_01", "density01"], dst.density01, 0, 1);
        dst.lengthMm = pickNum(src, ["length_mm", "lengthMm"], dst.lengthMm, 0, 60);
        dst.coarsenessUm = pickNum(src, ["coarseness_um", "coarsenessUm"], dst.coarsenessUm, 25, 130);
        dst.coverage01 = pickNum(src, ["coverage_01", "coverage01"], dst.coverage01, 0, 1);
      };
      loadZone(bh.forearmsHands, bSrc.forearms_hands || bSrc.forearmsHands);
      loadZone(bh.lowerLegsThighs, bSrc.lower_legs_thighs || bSrc.lowerLegsThighs);
      loadZone(bh.chestAbdomen, bSrc.chest_abdomen || bSrc.chestAbdomen);
      loadZone(bh.backLumbar, bSrc.back_lumbar || bSrc.backLumbar);
      const eb = bSrc.eyebrows;
      if (eb) {
        bh.eyebrows.thickness01 = pickNum(eb, ["thickness_01", "thickness01"], bh.eyebrows.thickness01, 0, 1);
        bh.eyebrows.archHeight01 = pickNum(eb, ["arch_height_01", "archHeight01", "arch01"], bh.eyebrows.archHeight01, 0, 1);
        bh.eyebrows.density01 = pickNum(eb, ["density_01", "density01"], bh.eyebrows.density01, 0, 1);
        bh.eyebrows.glabellaFill01 = pickNum(eb, ["glabella_fill_01", "glabellaFill01", "glabella01"], bh.eyebrows.glabellaFill01, 0, 1);
        bh.eyebrows.tailLength01 = pickNum(eb, ["tail_length_01", "tailLength01"], bh.eyebrows.tailLength01, 0, 1);
      }
      const el = bSrc.eyelashes;
      if (el) {
        bh.eyelashes.upperLengthMm = pickNum(el, ["upper_length_mm", "upperLengthMm"], bh.eyelashes.upperLengthMm, 3, 18);
        bh.eyelashes.lowerLengthMm = pickNum(el, ["lower_length_mm", "lowerLengthMm"], bh.eyelashes.lowerLengthMm, 1.5, 11);
        bh.eyelashes.curl01 = pickNum(el, ["curl_01", "curl01"], bh.eyelashes.curl01, 0, 1);
        bh.eyelashes.density01 = pickNum(el, ["density_01", "density01"], bh.eyelashes.density01, 0, 1);
      }
      bh.facialVellus01 = pickNum(bSrc, ["facial_vellus_01", "facialVellus01"], bh.facialVellus01, 0, 1);
    }

    const sSrc = raw.scalp_hair || raw.scalpHair;
    if (sSrc && typeof sSrc === "object") {
      const sc = ap.scalpHair;
      sc.lengthCm = pickNum(sSrc, ["length_cm", "lengthCm"], sc.lengthCm, 0.5, 90);
      sc.density01 = pickNum(sSrc, ["density_01", "density01"], sc.density01, 0, 1);
      sc.coarsenessUm = pickNum(sSrc, ["coarseness_um", "coarsenessUm"], sc.coarsenessUm, 45, 115);
      if ((sSrc.curl_class ?? sSrc.curlClass) !== undefined) sc.curlClass = parseCurl(sSrc.curl_class ?? sSrc.curlClass);
      sc.waveAmplitude01 = pickNum(sSrc, ["wave_amplitude_01", "waveAmplitude01"], sc.waveAmplitude01, 0, 1);
      sc.volumeLoft01 = pickNum(sSrc, ["volume_loft_01", "volumeLoft01"], sc.volumeLoft01, 0, 1);
      sc.partPosition = pickNum(sSrc, ["part_position", "partPosition"], sc.partPosition, -1, 1);
      sc.hairlineHeightMm = pickNum(sSrc, ["hairline_height_mm", "hairlineHeightMm"], sc.hairlineHeightMm, -15, 20);
      if ((sSrc.hairline_shape ?? sSrc.hairlineShape) !== undefined) sc.hairlineShape = parseHairline(sSrc.hairline_shape ?? sSrc.hairlineShape);
      sc.frizzFlyaways01 = pickNum(sSrc, ["frizz_flyaways_01", "frizzFlyaways01"], sc.frizzFlyaways01, 0, 1);
      sc.tipSunBleach01 = pickNum(sSrc, ["tip_sun_bleach_01", "tipSunBleach01"], sc.tipSunBleach01, 0, 1);
      sc.dyeBlend01 = pickNum(sSrc, ["dye_blend_01", "dyeBlend01"], sc.dyeBlend01, 0, 1);
      sc.dyeRgb = pickRgb(sSrc, ["dye_rgb", "dyeRgb"], sc.dyeRgb);
    }

    const kSrc = raw.skin_micro || raw.skinDetails;
    if (kSrc && typeof kSrc === "object") {
      const sk = ap.skinDetails;
      sk.freckleDensity01 = pickNum(kSrc, ["freckle_density_01", "freckleDensity01"], sk.freckleDensity01, 0, 1);
      sk.freckleSpreadBody01 = pickNum(kSrc, ["freckle_spread_body_01", "freckleSpreadBody01"], sk.freckleSpreadBody01, 0, 1);
      sk.moleNevusDensity01 = pickNum(kSrc, ["mole_nevus_density_01", "moleNevusDensity01"], sk.moleNevusDensity01, 0, 1);
      sk.veinVisibility01 = pickNum(kSrc, ["vein_visibility_01", "veinVisibility01"], sk.veinVisibility01, 0, 1);
      sk.skinOilinessSheen01 = pickNum(kSrc, ["skin_oiliness_sheen_01", "skinOilinessSheen01"], sk.skinOilinessSheen01, 0, 1);
      sk.stretchMarks01 = pickNum(kSrc, ["stretch_marks_01", "stretchMarks01"], sk.stretchMarks01, 0, 1);
      sk.cellulite01 = pickNum(kSrc, ["cellulite_01", "cellulite01"], sk.cellulite01, 0, 1);
      sk.tanIntensity01 = pickNum(kSrc, ["tan_intensity_01", "tanIntensity01"], sk.tanIntensity01, 0, 1);
      sk.wrinkleDepthScale = pickNum(kSrc, ["wrinkle_depth_scale", "wrinkleDepthScale"], sk.wrinkleDepthScale, 0.2, 2.0);
      sk.poreSizeScale = pickNum(kSrc, ["pore_size_scale", "poreSizeScale"], sk.poreSizeScale, 0.5, 1.8);
      sk.scarIntensity01 = pickNum(kSrc, ["scar_intensity_01", "scarIntensity01"], sk.scarIntensity01, 0, 1);
    }

    const nSrc = raw.nails;
    if (nSrc && typeof nSrc === "object") {
      const nl = ap.nails;
      nl.fingernailLengthMm = pickNum(nSrc, ["fingernail_length_mm", "fingernailLengthMm"], nl.fingernailLengthMm, 0, 18);
      nl.toenailLengthMm = pickNum(nSrc, ["toenail_length_mm", "toenailLengthMm"], nl.toenailLengthMm, 0, 6);
      if ((nSrc.nail_shape ?? nSrc.nailShape) !== undefined) nl.nailShape = parseNailShape(nSrc.nail_shape ?? nSrc.nailShape);
      nl.polishOpacity01 = pickNum(nSrc, ["polish_opacity_01", "polishOpacity01"], nl.polishOpacity01, 0, 1);
      nl.polishRgb = pickRgb(nSrc, ["polish_rgb", "polishRgb"], nl.polishRgb);
    }

    const mSrc = raw.mammary_detail || raw.mammaryDetails;
    if (mSrc && typeof mSrc === "object") {
      const mm = ap.mammaryDetails;
      mm.areolaDiameterMm = pickNum(mSrc, ["areola_diameter_mm", "areolaDiameterMm"], mm.areolaDiameterMm, 18, 68);
      mm.areolaPigment01 = pickNum(mSrc, ["areola_pigment_01", "areolaPigment01"], mm.areolaPigment01, 0, 1);
      mm.nippleDiameterMm = pickNum(mSrc, ["nipple_diameter_mm", "nippleDiameterMm"], mm.nippleDiameterMm, 6, 18);
      mm.nippleProjectionMm = pickNum(mSrc, ["nipple_projection_mm", "nippleProjectionMm"], mm.nippleProjectionMm, 2, 16);
      mm.montgomeryTubercles01 = pickNum(mSrc, ["montgomery_tubercles_01", "montgomeryTubercles01"], mm.montgomeryTubercles01, 0, 1);
    }

    const fSrc = raw.face_micro || raw.faceMicro;
    if (fSrc && typeof fSrc === "object") {
      const fm = ap.faceMicro;
      fm.canthalTiltDeg = pickNum(fSrc, ["canthal_tilt_deg", "canthalTiltDeg"], fm.canthalTiltDeg, -8, 10);
      fm.eyelidCreaseDepth01 = pickNum(fSrc, ["eyelid_crease_depth_01", "eyelidCreaseDepth01"], fm.eyelidCreaseDepth01, 0, 1);
      fm.upperLipFullness = pickNum(fSrc, ["upper_lip_fullness", "upperLipFullness"], fm.upperLipFullness, 0, 1);
      fm.lowerLipFullness = pickNum(fSrc, ["lower_lip_fullness", "lowerLipFullness"], fm.lowerLipFullness, 0, 1);
      fm.earSizeScale = pickNum(fSrc, ["ear_size_scale", "earSizeScale"], fm.earSizeScale, 0.75, 1.30);
      fm.earProtrusionDeg = pickNum(fSrc, ["ear_protrusion_deg", "earProtrusionDeg"], fm.earProtrusionDeg, -10, 20);
      fm.earlobeAttached01 = pickNum(fSrc, ["earlobe_attached_01", "earlobeAttached01"], fm.earlobeAttached01, 0, 1);
      fm.cheekboneProminence = pickNum(fSrc, ["cheekbone_prominence", "cheekboneProminence"], fm.cheekboneProminence, 0, 1);
      fm.jawWidthScale = pickNum(fSrc, ["jaw_width_scale", "jawWidthScale"], fm.jawWidthScale, 0.75, 1.25);
      fm.chinProjectionMm = pickNum(fSrc, ["chin_projection_mm", "chinProjectionMm"], fm.chinProjectionMm, -12, 12);
      fm.dimpleDepth01 = pickNum(fSrc, ["dimple_depth_01", "dimpleDepth01"], fm.dimpleDepth01, 0, 1);
      fm.clavicleDefinition01 = pickNum(fSrc, ["clavicle_definition_01", "clavicleDefinition01"], fm.clavicleDefinition01, 0, 1);
      fm.navelDepth01 = pickNum(fSrc, ["navel_depth_01", "navelDepth01"], fm.navelDepth01, 0, 1);
    }

    ap.modified = true;
    syncAllInputsFromState();
    schedulePubicDraw();
    scheduleScalpDraw();
    updateNailPreview();
    updateCliPreview();
    return true;
  }

  function buildStudioRenderCli() {
    const ap = getAp();
    const ph = ap.pubicHair;
    const sc = ap.scalpHair;
    const sk = ap.skinDetails;
    const fm = ap.faceMicro;
    const sexSlug = (state.sexMorph >= 0.5) ? "male" : "female";
    const ageInt = Math.round(clamp(state.ageYears || 23, 18, 95));
    const charSlug = (state.genotypePresetId && state.genotypePresetId !== "custom")
      ? state.genotypePresetId
      : "canonical_female_23";

    const outfitMeta = resolveEffectiveOutfit();
    const parts = [
      "./build/bs_studio_render",
      "--target FullSkeleton206",
      `--character ${charSlug}`,
      `--sex ${sexSlug}`,
      `--age ${ageInt}`,
      `--outfit ${outfitMeta.cli}`,
      "--skin full --face full --hair full --extremities full",
      `--freckles ${sk.freckleDensity01.toFixed(2)}`,
      `--ear-flare ${(20.0 + fm.earProtrusionDeg).toFixed(1)}`,
      `--ear-lobe-attach ${fm.earlobeAttached01.toFixed(2)}`,
      "--appearance-json appearance_controls.json",
      `--appearance-scalp.length_cm=${sc.lengthCm.toFixed(1)}`,
      `--appearance-scalp.curl_class=${snakeCurl(sc.curlClass)}`,
      `--appearance-scalp.hairline_shape=${snakeHairline(sc.hairlineShape)}`,
      `--appearance-nails.nail_shape=${snakeNailShape(ap.nails.nailShape)}`,
    ];
    if (!isCensored()) {
      parts.push(
        `--appearance-pubic.shape_preset=${snakeEnumPubic(ph.shapePreset)}`,
        `--appearance-pubic.density_01=${ph.density01.toFixed(2)}`,
        `--appearance-pubic.abundance_01=${ph.abundance01.toFixed(2)}`,
        `--appearance-pubic.coarseness_um=${ph.coarsenessUm.toFixed(0)}`,
        `--appearance-pubic.curl_tightness_01=${ph.curlTightness01.toFixed(2)}`,
        `--appearance-pubic.length_mm=${ph.lengthMm.toFixed(1)}`
      );
    }
    return parts.join(" ");
  }

  function updateCliPreview() {
    const box = document.getElementById("ap-cli-preview");
    if (box) box.textContent = buildStudioRenderCli();
    const ta = document.getElementById("ap-json-ta");
    if (ta && ta.style.display !== "none" && document.activeElement !== ta) {
      ta.value = JSON.stringify(exportAppearanceJsonObject(), null, 2);
    }
  }

  function showToast(msg, isErr) {
    const el = document.getElementById("ap-toast");
    if (!el) return;
    el.textContent = msg;
    el.className = isErr ? "ap-toast err show" : "ap-toast show";
    if (ui.toastTimer) clearTimeout(ui.toastTimer);
    ui.toastTimer = setTimeout(() => { el.classList.remove("show"); }, 3200);
  }

  // =========================================================================
  // 6. Declarative Control Builders (Zero Full-DOM Rebuild During Drag!)
  // =========================================================================
  function sliderRowHtml(id, label, min, max, step, val, fmtVal) {
    return `
      <div class="ap-sl-row">
        <label for="${id}" title="${label}">${label}</label>
        <input type="range" id="${id}" min="${min}" max="${max}" step="${step}" value="${val}" />
        <span id="${id}-v">${fmtVal}</span>
      </div>
    `;
  }

  function selectRowHtml(id, label, options, current) {
    return `
      <div class="ctrl-row" style="margin-bottom:5px">
        <label for="${id}" style="color:var(--muted);font-size:10.5px">${label}</label>
        <select id="${id}" style="max-width:155px">
          ${options.map(o => {
            const val = typeof o === "string" ? o : o.id;
            const txt = typeof o === "string" ? o : o.label;
            return `<option value="${val}"${val === current ? " selected" : ""}>${txt}</option>`;
          }).join("")}
        </select>
      </div>
    `;
  }

  function bindRange(root, id, get, set, fmt, onAfter) {
    const el = root.querySelector("#" + id);
    const valEl = root.querySelector("#" + id + "-v");
    if (!el) return;
    ui.controlsMap.set(id, { kind: "range", el, valEl, get, fmt });
    el.addEventListener("input", () => {
      const v = parseFloat(el.value);
      set(v);
      getAp().modified = true;
      if (valEl) valEl.textContent = fmt(v);
      if (onAfter) onAfter(v);
      updateCliPreview();
    });
  }

  function bindSelect(root, id, get, set, onAfter) {
    const el = root.querySelector("#" + id);
    if (!el) return;
    ui.controlsMap.set(id, { kind: "select", el, get });
    el.addEventListener("change", () => {
      set(el.value);
      getAp().modified = true;
      if (onAfter) onAfter(el.value);
      updateCliPreview();
    });
  }

  function bindColor(root, id, getRgb, setRgb, onAfter) {
    const el = root.querySelector("#" + id);
    if (!el) return;
    ui.controlsMap.set(id, { kind: "color", el, get: () => rgb01ToHex(getRgb()) });
    el.addEventListener("input", () => {
      setRgb(hexToRgb01(el.value));
      getAp().modified = true;
      if (onAfter) onAfter();
      updateCliPreview();
    });
  }

  function syncAllInputsFromState() {
    for (const rec of ui.controlsMap.values()) {
      const val = rec.get();
      if (rec.kind === "range") {
        rec.el.value = String(val);
        if (rec.valEl) rec.valEl.textContent = rec.fmt(val);
      } else if (rec.kind === "select" || rec.kind === "color") {
        rec.el.value = String(val);
      }
    }
    const ap = getAp();
    // Sync pubic graying auto-age checkbox
    const autoGrayChk = document.getElementById("ap-pub-gray-auto");
    const graySl = document.getElementById("ap-pub-gray");
    if (autoGrayChk && graySl) {
      const isAuto = ap.pubicHair.graying01 < 0;
      autoGrayChk.checked = isAuto;
      graySl.disabled = isAuto;
      const gVal = document.getElementById("ap-pub-gray-v");
      if (gVal) gVal.textContent = isAuto ? `Auto (${Math.round(resolvePubicGraying01() * 100)}%)` : `${Math.round(ap.pubicHair.graying01 * 100)}%`;
    }
    // Sync axillary untrimmed checkbox
    const axAutoChk = document.getElementById("ap-ax-trim-auto");
    const axTrimSl = document.getElementById("ap-ax-trim");
    if (axAutoChk && axTrimSl) {
      const isUntrimmed = ap.regionalBodyHair.axillary.trimLengthMm < 0;
      axAutoChk.checked = isUntrimmed;
      axTrimSl.disabled = isUntrimmed;
      const tVal = document.getElementById("ap-ax-trim-v");
      if (tVal) tVal.textContent = isUntrimmed ? "Auto" : `${ap.regionalBodyHair.axillary.trimLengthMm.toFixed(0)} mm`;
    }
    // Sync pubic stamp buttons
    document.querySelectorAll("#tab-appearance .ap-stamp-btn").forEach(btn => {
      btn.classList.toggle("active", !ap.pubicHair.customMaskActive && btn.dataset.pstamp === ap.pubicHair.shapePreset);
    });
    // Sync character preset buttons
    document.querySelectorAll("#tab-appearance .ap-preset-btn").forEach(btn => {
      btn.classList.toggle("active", btn.dataset.cpreset === ap.presetId);
    });
    // Sync live age slider & quick age chips
    const ageInt = Math.round(clamp(state.ageYears || 22, 18, 95));
    const apAgeSl = document.getElementById("ap-age-sl");
    const apAgeVal = document.getElementById("ap-age-sl-v");
    if (apAgeSl) apAgeSl.value = String(ageInt);
    if (apAgeVal) apAgeVal.textContent = `${ageInt} y`;
    document.querySelectorAll("#tab-appearance .ap-age-chip").forEach(ch => {
      const targetAge = parseInt(ch.dataset.agejump || "0", 10);
      ch.classList.toggle("active", Math.abs(ageInt - targetAge) <= 1);
    });
    // Sync outfit switcher buttons & badge
    const effOutfit = resolveEffectiveOutfit();
    const cen = isCensored();
    document.querySelectorAll("#tab-appearance .ap-outfit-btn").forEach(btn => {
      const oid = btn.dataset.outfit;
      const meta = OUTFIT_MAP.get(oid);
      const locked = Boolean(cen && meta && meta.adultOnly);
      btn.classList.toggle("active", !locked && oid === effOutfit.id);
      btn.classList.toggle("locked", locked);
    });
    const outfitBadge = document.getElementById("ap-outfit-badge");
    if (outfitBadge) outfitBadge.textContent = effOutfit.label;
    // Sync skin button hint
    const skinHint = document.getElementById("ap-btn-show-skin");
    if (skinHint) {
      skinHint.textContent = state.showSkin ? "3D Skin: ON" : "Enable 3D Skin";
      skinHint.classList.toggle("active", !!state.showSkin);
    }
  }

  // =========================================================================
  // 7. Interactive Body-Zone Map & 3D Viewport Click-to-Zone Mapping
  // =========================================================================
  function updateBodyMapSilhouette() {
    const svg = document.getElementById("ap-body-svg");
    if (!svg) return;
    const isMale = (state.sexMorph || 0) >= 0.5;
    const cen = isCensored();
    const active = getAp().activeZone;
    const torsoPath = svg.querySelector("#ap-sil-torso");
    if (torsoPath) {
      torsoPath.setAttribute(
        "d",
        isMale
          ? "M 32 54 L 88 54 L 82 112 L 80 144 L 40 144 L 38 112 Z"
          : "M 36 55 L 84 55 L 78 104 L 88 144 L 32 144 L 42 104 Z"
      );
    }
    svg.querySelectorAll(".ap-zone-hit").forEach(zEl => {
      const zid = zEl.dataset.zone;
      const locked = cen && (zid === "pubic");
      zEl.classList.toggle("active", zid === active);
      zEl.classList.toggle("locked", locked);
    });
    document.querySelectorAll("#tab-appearance .ap-zone-pill").forEach(pEl => {
      const zid = pEl.dataset.zone;
      const locked = cen && (zid === "pubic");
      pEl.classList.toggle("active", zid === active);
      pEl.classList.toggle("locked", locked);
    });
    document.querySelectorAll("#tab-appearance .ap-section").forEach(sec => {
      const zid = sec.dataset.zone;
      sec.classList.toggle("zone-active", zid === active);
      sec.classList.toggle("open", ui.openZones.has(zid));
    });
    const pickEl = document.getElementById("ap-pick-status");
    if (pickEl) {
      const zMeta = ZONES.find(z => z.id === active);
      pickEl.innerHTML = `<span>${ui.last3dPickMsg}</span><strong>${zMeta ? zMeta.label : active}</strong>`;
    }
  }

  function selectZone(zoneId, scrollIntoView, sourceLabel) {
    if (!ZONES.some(z => z.id === zoneId)) return;
    getAp().activeZone = zoneId;
    ui.openZones.add(zoneId);
    if (sourceLabel) ui.last3dPickMsg = sourceLabel;
    updateBodyMapSilhouette();
    if (zoneId === "pubic") schedulePubicDraw();
    if (zoneId === "scalp") scheduleScalpDraw();
    if (zoneId === "arms" || zoneId === "legs") updateNailPreview();
    if (scrollIntoView) {
      const sec = document.querySelector(`#tab-appearance .ap-section[data-zone="${zoneId}"]`);
      if (sec && typeof sec.scrollIntoView === "function") {
        sec.scrollIntoView({ behavior: "smooth", block: "nearest" });
      }
    }
  }

  function mapPickedPartToZone(partName) {
    const n = String(partName || "");
    if (!n) return null;
    if (n === "Hair_Scalp") return "scalp";
    if (n === "Skin_HeadFace" || n === "Head" || n === "Jaw" || n.startsWith("Hair_Eyebrow") ||
        n.startsWith("Hair_Eyelash") || n.startsWith("Hair_Facial") || n.startsWith("Eyes_") ||
        n.startsWith("Auricle_") || n.startsWith("Nasal_") || n.startsWith("Lacrimal_") || n.startsWith("Tooth ")) {
      return "face";
    }
    if (n === "Adipose_MammaryCooper" || n === "Sternum" || n === "XiphoidProcess" || n.startsWith("Rib") || n === "HyalineCostalCartilages20") {
      return "chest";
    }
    if (n === "Lymph_UpperLimbAxillary" || n === "Ligaments_ShoulderGirdle") return "axilla";
    if (n === "Skin_IntegumentPerineal" || n === "Adipose_PerinealGenital" || n === "Hair_PubicAxillary" ||
        n === "PubicSymphysisFibrocartilage" || n.startsWith("Pelvis_") || n === "Sacrum" || n === "CoccyxCo1ToCo4") {
      return "pubic";
    }
    if (n === "Skin_Hands" || n.startsWith("Hand") || n.startsWith("Humerus") || n.startsWith("Radius") ||
        n.startsWith("Ulna") || n === "Muscles_UpperLimb" || n === "Ligaments_ElbowForearm") {
      return "arms";
    }
    if (n === "Skin_Feet" || n.startsWith("Foot") || n.startsWith("Femur") || n.startsWith("Patella") ||
        n.startsWith("Tibia") || n.startsWith("Fibula") || n === "Muscles_HipThigh" || n === "Muscles_LowerLeg" ||
        n === "Skin_IntegumentLimbs" || n === "Adipose_LimbsGluteal") {
      return "legs";
    }
    if (n === "Skin_IntegumentTorso" || n === "Adipose_TorsoSubcutaneous" || n === "Muscles_TrunkCore" ||
        n === "Fascia_DeepInvesting" || n.startsWith("Organ_")) {
      return "torso";
    }
    return "torso";
  }

  // =========================================================================
  // 8. Build Complete "Appearance & Hair Studio" Tab DOM & Wire Events
  // =========================================================================
  function buildAppearanceTabDom() {
    const el = document.getElementById("tab-appearance");
    if (!el) return;
    ensureAppearanceExtraCss();
    const ap = getAp();
    const ph = ap.pubicHair;
    const bh = ap.regionalBodyHair;
    const sc = ap.scalpHair;
    const sk = ap.skinDetails;
    const nl = ap.nails;
    const mm = ap.mammaryDetails;
    const fm = ap.faceMicro;
    const cen = isCensored();
    const pct = v => `${Math.round(v * 100)}%`;

    ui.controlsMap.clear();

    const pubicSectionBody = cen ? `
      <div class="ap-lock-card">
        <strong>Adult-Only Pubic Hair Studio Locked (CENSORED Mode)</strong>
        Pubic hair shape, mask painting, and perineal extent controls are disabled in CENSORED edition mode.
        Switch the Edition toggle above to <b>FULL (18-95y)</b> to unlock interactive brush painting and sliders.
      </div>
    ` : `
      <div class="ap-pubic-stage">
        <div class="ap-canvas-frame">
          <span class="ap-axis-lbl top">Sup (Mons)</span>
          <span class="ap-axis-lbl bot">Inf (Perineal)</span>
          <span class="ap-axis-lbl lft">R</span>
          <span class="ap-axis-lbl rgt">L</span>
          <canvas id="ap-pubic-canvas" class="ap-pubic-canvas" width="220" height="220"
            title="Left-drag: Paint/Grow hair | Right-drag or Shift+drag: Trim/Shave"></canvas>
        </div>
        <div class="ap-canvas-meta" id="ap-pubic-meta">
          <span><strong>${ph.shapePreset}</strong></span><span>16x16 Mask Ready</span>
        </div>
        <div class="ap-tool-bar">
          <button class="mini-btn${ui.brushTool === "paint" ? " active" : ""}" id="ap-tool-paint" title="Left-drag paints / grows follicles">Paint / Grow</button>
          <button class="mini-btn${ui.brushTool === "erase" ? " erase-on" : ""}" id="ap-tool-erase" title="Right-drag or Shift+drag also erases">Trim / Shave</button>
          <button class="mini-btn${ui.brushSymmetry ? " active" : ""}" id="ap-tool-sym" title="Mirror strokes symmetrically left-to-right">Sym L=R</button>
          <button class="mini-btn${ui.showMaskGrid ? " active" : ""}" id="ap-tool-grid" title="Show 16x16 spatial density grid">Grid</button>
        </div>
        <div class="ap-tool-bar">
          <button class="mini-btn" id="ap-mask-undo" title="Undo last stroke">Undo</button>
          <button class="mini-btn" id="ap-mask-redo" title="Redo stroke">Redo</button>
          <button class="mini-btn" id="ap-mask-smooth" title="Soften / feather 16x16 mask">Feather</button>
          <button class="mini-btn" id="ap-mask-clear" title="Shave / clear entire mask">Shave All</button>
        </div>
      </div>

      ${sliderRowHtml("ap-brush-rad", "Brush Radius", 1.0, 4.5, 0.1, ui.brushRadius, `${ui.brushRadius.toFixed(1)} cell`)}
      ${sliderRowHtml("ap-brush-str", "Brush Strength", 0.15, 1.0, 0.05, ui.brushStrength, pct(ui.brushStrength))}

      <div class="ap-subhdr"><span>One-Click Shape Preset Stamps</span><span>16x16</span></div>
      <div class="ap-stamp-grid">
        ${PUBIC_PRESETS.filter(p => p.id !== "CustomPaintedMask").map(p => `
          <button class="ap-stamp-btn${!ph.customMaskActive && ph.shapePreset === p.id ? " active" : ""}" data-pstamp="${p.id}" title="Stamp ${p.label}">${p.short}</button>
        `).join("")}
      </div>

      <div class="ap-subhdr"><span>Follicle Mechanics &amp; Placement</span><span>50-140 &mu;m</span></div>
      ${selectRowHtml("ap-pub-preset", "Shape Preset", PUBIC_PRESETS, ph.shapePreset)}
      ${sliderRowHtml("ap-pub-dens", "Density", 0, 1, 0.01, ph.density01, pct(ph.density01))}
      ${sliderRowHtml("ap-pub-abund", "Abundance", 0, 1, 0.01, ph.abundance01, pct(ph.abundance01))}
      ${sliderRowHtml("ap-pub-coarse", "Coarseness", 50, 140, 1, ph.coarsenessUm, `${Math.round(ph.coarsenessUm)} um`)}
      ${sliderRowHtml("ap-pub-curl", "Curl Tightness", 0, 1, 0.01, ph.curlTightness01, pct(ph.curlTightness01))}
      ${sliderRowHtml("ap-pub-len", "Length", 0, 75, 1, ph.lengthMm, `${Math.round(ph.lengthMm)} mm`)}
      ${sliderRowHtml("ap-pub-sup", "Superior Extent", 0, 1, 0.01, ph.superiorExtent01, pct(ph.superiorExtent01))}
      ${sliderRowHtml("ap-pub-lat", "Lateral Width", 0, 1, 0.01, ph.lateralWidth01, pct(ph.lateralWidth01))}
      ${sliderRowHtml("ap-pub-inf", "Labial/Inf Extent", 0, 1, 0.01, ph.labialInferiorExtent01, pct(ph.labialInferiorExtent01))}
      ${sliderRowHtml("ap-pub-offx", "Center Offset X", -15, 15, 0.5, ph.centerOffsetXMm, `${ph.centerOffsetXMm.toFixed(1)} mm`)}
      ${sliderRowHtml("ap-pub-offy", "Vertical Offset", -20, 20, 0.5, ph.verticalOffsetMm, `${ph.verticalOffsetMm.toFixed(1)} mm`)}
      <div class="ctrl-row" style="margin:4px 0 3px;font-size:10.5px">
        <label style="display:inline-flex;align-items:center;gap:5px;color:var(--muted);cursor:pointer">
          <input type="checkbox" id="ap-pub-gray-auto"${ph.graying01 < 0 ? " checked" : ""} /> Auto Graying (Age/IRF4)
        </label>
        <span style="font-size:9.5px;color:var(--warm)">Right-drag erases</span>
      </div>
      ${sliderRowHtml("ap-pub-gray", "Graying Override", 0, 1, 0.01, ph.graying01 < 0 ? resolvePubicGraying01() : ph.graying01, ph.graying01 < 0 ? `Auto (${pct(resolvePubicGraying01())})` : pct(ph.graying01))}
      ${sliderRowHtml("ap-pub-mel", "Melanin Shift", -0.5, 0.5, 0.02, ph.melaninShift, `${ph.melaninShift >= 0 ? "+" : ""}${ph.melaninShift.toFixed(2)}`)}
    `;

    const mammarySectionHtml = cen ? `
      <div class="ap-lock-card" style="margin-bottom:7px">
        <strong>Areola &amp; Nipple Controls Locked (CENSORED Mode)</strong>
        Bare mammary detail controls require FULL edition mode. Chest &amp; abdomen hair controls remain available below.
      </div>
    ` : `
      <div class="ap-subhdr"><span>Mammary &amp; Areola Details (FULL)</span><span>mm</span></div>
      ${sliderRowHtml("ap-mam-adia", "Areola Diameter", 18, 68, 0.5, mm.areolaDiameterMm, `${mm.areolaDiameterMm.toFixed(1)} mm`)}
      ${sliderRowHtml("ap-mam-apig", "Areola Pigment", 0, 1, 0.01, mm.areolaPigment01, pct(mm.areolaPigment01))}
      ${sliderRowHtml("ap-mam-ndia", "Nipple Diameter", 6, 18, 0.2, mm.nippleDiameterMm, `${mm.nippleDiameterMm.toFixed(1)} mm`)}
      ${sliderRowHtml("ap-mam-nproj", "Nipple Projection", 2, 16, 0.2, mm.nippleProjectionMm, `${mm.nippleProjectionMm.toFixed(1)} mm`)}
      ${sliderRowHtml("ap-mam-mont", "Montgomery Tub.", 0, 1, 0.01, mm.montgomeryTubercles01, pct(mm.montgomeryTubercles01))}
    `;

    el.innerHTML = `
      <div class="card">
        <div class="ap-edition-bar">
          <span class="ap-badge ${cen ? "censored" : "full"}" id="ap-edition-badge">${cen ? "CENSORED LOCK" : "FULL EDITION"}</span>
          <div class="seg" id="ap-edition-seg">
            <button data-ed="FULL" class="${!cen ? "active" : ""}">FULL</button>
            <button data-ed="CENSORED" class="${cen ? "active" : ""}">CENSORED</button>
          </div>
        </div>
        <h3><span>Appearance &amp; Hair Studio</span><button class="mini-btn" id="ap-btn-age-sync" title="Sync hair graying &amp; skin aging to current Age slider">Sync Age</button></h3>
        <div class="ap-preset-grid">
          <button class="ap-preset-btn${ap.presetId === "hannah_22" ? " active" : ""}" data-cpreset="hannah_22">22y Hannah<small>Blonde / Freckles</small></button>
          <button class="ap-preset-btn${ap.presetId === "hannah_90" ? " active" : ""}" data-cpreset="hannah_90">90y Elderly<small>Silver / Sparse</small></button>
          <button class="ap-preset-btn${ap.presetId === "kira_21" ? " active" : ""}" data-cpreset="kira_21">Kira 21y<small>Espresso / Wavy</small></button>
          <button class="ap-preset-btn${ap.presetId === "lukas_22" ? " active" : ""}" data-cpreset="lukas_22">Lukas 22y<small>Male / Full Hair</small></button>
          <button class="ap-preset-btn${ap.presetId === "neutral" ? " active" : ""}" data-cpreset="neutral">Reset Neutral<small>23y Baseline</small></button>
          <button class="mini-btn${state.showSkin ? " active" : ""}" id="ap-btn-show-skin" style="height:100%;font-size:9.5px">${state.showSkin ? "3D Skin: ON" : "Enable 3D Skin"}</button>
        </div>
        <div class="ap-age-box">
          ${sliderRowHtml("ap-age-sl", "Live Age", 18, 95, 1, Math.round(clamp(state.ageYears || 22, 18, 95)), `${Math.round(clamp(state.ageYears || 22, 18, 95))} y`)}
          <div class="ap-age-chips">
            <button class="ap-age-chip" data-agejump="22" data-agepreset="hannah_22" title="22y Hannah preset">22y Hannah</button>
            <button class="ap-age-chip" data-agejump="40" title="Set age to 40y with smooth aging sync">40y Adult</button>
            <button class="ap-age-chip" data-agejump="65" title="Set age to 65y with smooth aging sync">65y Mature</button>
            <button class="ap-age-chip" data-agejump="90" data-agepreset="hannah_90" title="90y Elderly senescent preset">90y Elderly</button>
          </div>
        </div>
        <div class="ap-sync-row">
          <label><input type="checkbox" id="ap-live-sync"${ap.liveShaderSync ? " checked" : ""} /> Live 3D Shader Sync</label>
          <span style="font-size:9.5px;color:var(--muted)">Adults 18-95y</span>
        </div>
      </div>

      <div class="card">
        <h3><span>Live Outfit Switcher</span><span id="ap-outfit-badge" style="font-size:9.2px;color:var(--accent)">${resolveEffectiveOutfit().label}</span></h3>
        <div class="ap-outfit-grid">
          ${OUTFIT_PRESETS.map((o, idx) => {
            const locked = cen && o.adultOnly;
            const active = !locked && resolveEffectiveOutfit().id === o.id;
            const spanCls = (idx === OUTFIT_PRESETS.length - 1 && OUTFIT_PRESETS.length % 2 === 1) ? " span2" : "";
            const subTxt = locked ? "Unlock in FULL" : o.sub;
            return `<button class="ap-outfit-btn${active ? " active" : ""}${locked ? " locked" : ""}${spanCls}" data-outfit="${o.id}" title="${o.label} - ${subTxt}"><span>${o.label}</span><small>${subTxt}</small></button>`;
          }).join("")}
        </div>
      </div>

      <div class="card">
        <h3><span>Interactive Body-Zone Map</span><span style="font-size:9px;color:var(--accent)">Click Zone</span></h3>
        <div class="ap-bodymap-grid">
          <div class="ap-svg-box">
            <svg id="ap-body-svg" class="ap-svg-body" viewBox="0 0 120 218" aria-label="Interactive Body Zone Map">
              <!-- Base subtle silhouette outline -->
              <path id="ap-sil-torso" d="M 36 55 L 84 55 L 78 104 L 88 144 L 32 144 L 42 104 Z" fill="rgba(142,160,188,0.07)" stroke="rgba(142,160,188,0.22)" stroke-width="1" />
              <!-- 1. Scalp / Hair -->
              <path class="ap-zone-hit" data-zone="scalp" d="M 44 20 C 44 6, 76 6, 76 20 C 74 14, 46 14, 44 20 Z" />
              <!-- 2. Face / Brows / Lashes -->
              <ellipse class="ap-zone-hit" data-zone="face" cx="60" cy="30" rx="14" ry="15" />
              <!-- 3. Chest / Areola -->
              <rect class="ap-zone-hit" data-zone="chest" x="39" y="56" width="42" height="27" rx="6" />
              <!-- 4. Axillae (Left & Right) -->
              <circle class="ap-zone-hit" data-zone="axilla" cx="34" cy="66" r="7" />
              <circle class="ap-zone-hit" data-zone="axilla" cx="86" cy="66" r="7" />
              <!-- 5. Torso / Skin / Back -->
              <path class="ap-zone-hit" data-zone="torso" d="M 41 85 L 79 85 L 82 117 L 38 117 Z" />
              <!-- 6. Pubic / Perineal -->
              <path class="ap-zone-hit pubic-zone" data-zone="pubic" d="M 42 120 L 78 120 L 60 144 Z" />
              <!-- 7. Arms / Hands / Nails -->
              <path class="ap-zone-hit" data-zone="arms" d="M 27 62 L 15 128 L 24 130 L 34 74 Z" />
              <path class="ap-zone-hit" data-zone="arms" d="M 93 62 L 105 128 L 96 130 L 86 74 Z" />
              <!-- 8. Legs / Feet / Toenails -->
              <path class="ap-zone-hit" data-zone="legs" d="M 38 145 L 57 145 L 54 209 L 42 209 Z" />
              <path class="ap-zone-hit" data-zone="legs" d="M 63 145 L 82 145 L 78 209 L 66 209 Z" />
            </svg>
          </div>
          <div class="ap-zone-pills">
            ${ZONES.map(z => `
              <button class="ap-zone-pill" data-zone="${z.id}">
                <span>${z.label}</span>
                <span class="ap-zone-dot"></span>
              </button>
            `).join("")}
          </div>
        </div>
        <div class="ap-pick-status" id="ap-pick-status">
          <span>${ui.last3dPickMsg}</span><strong>Pubic / Perineal</strong>
        </div>
      </div>

      <!-- SECTION 1: PUBIC & PERINEAL HAIR STUDIO -->
      <div class="ap-section" data-zone="pubic">
        <button class="ap-sec-hdr" type="button">
          <span class="ap-sec-title">Pubic &amp; Perineal Hair <span class="ap-sec-tag">${cen ? "Locked" : "Brush + 16x16"}</span></span>
          <span class="ap-sec-chev">&rsaquo;</span>
        </button>
        <div class="ap-sec-body">${pubicSectionBody}</div>
      </div>

      <!-- SECTION 2: SCALP HAIR STUDIO -->
      <div class="ap-section" data-zone="scalp">
        <button class="ap-sec-hdr" type="button">
          <span class="ap-sec-title">Scalp Hair Studio <span class="ap-sec-tag">0.5-90 cm</span></span>
          <span class="ap-sec-chev">&rsaquo;</span>
        </button>
        <div class="ap-sec-body">
          <div class="ap-scalp-stage">
            <canvas id="ap-scalp-canvas" class="ap-scalp-canvas" width="266" height="124"></canvas>
          </div>
          ${sliderRowHtml("ap-sc-len", "Length", 0.5, 90, 0.5, sc.lengthCm, `${sc.lengthCm.toFixed(1)} cm`)}
          ${sliderRowHtml("ap-sc-dens", "Density", 0, 1, 0.01, sc.density01, pct(sc.density01))}
          ${sliderRowHtml("ap-sc-coarse", "Coarseness", 45, 115, 1, sc.coarsenessUm, `${Math.round(sc.coarsenessUm)} um`)}
          ${selectRowHtml("ap-sc-curl", "Curl Class", CURL_CLASSES, sc.curlClass)}
          ${sliderRowHtml("ap-sc-wave", "Wave Amplitude", 0, 1, 0.01, sc.waveAmplitude01, pct(sc.waveAmplitude01))}
          ${sliderRowHtml("ap-sc-loft", "Volume / Loft", 0, 1, 0.01, sc.volumeLoft01, pct(sc.volumeLoft01))}
          ${sliderRowHtml("ap-sc-part", "Part Position", -1, 1, 0.02, sc.partPosition, sc.partPosition.toFixed(2))}
          ${sliderRowHtml("ap-sc-hlh", "Hairline Height", -15, 20, 0.5, sc.hairlineHeightMm, `${sc.hairlineHeightMm >= 0 ? "+" : ""}${sc.hairlineHeightMm.toFixed(1)} mm`)}
          ${selectRowHtml("ap-sc-hls", "Hairline Shape", HAIRLINE_SHAPES, sc.hairlineShape)}
          ${sliderRowHtml("ap-sc-frizz", "Frizz / Flyaways", 0, 1, 0.01, sc.frizzFlyaways01, pct(sc.frizzFlyaways01))}
          ${sliderRowHtml("ap-sc-bleach", "Tip Sun-Bleach", 0, 1, 0.01, sc.tipSunBleach01, pct(sc.tipSunBleach01))}
          ${sliderRowHtml("ap-sc-dyeb", "Dye Blend", 0, 1, 0.01, sc.dyeBlend01, pct(sc.dyeBlend01))}
          <div class="ap-color-row">
            <span>Dye Color</span>
            <div class="ap-color-ctrls">
              ${DYE_SWATCHES.map(sw => `<button class="ap-swatch" data-dyesw="${sw.hex}" style="background:${sw.hex}" title="${sw.name}"></button>`).join("")}
              <input type="color" id="ap-sc-dyergb" value="${rgb01ToHex(sc.dyeRgb)}" />
            </div>
          </div>
        </div>
      </div>

      <!-- SECTION 3: FACE, BROWS, LASHES & MICRO-CONTROLS -->
      <div class="ap-section" data-zone="face">
        <button class="ap-sec-hdr" type="button">
          <span class="ap-sec-title">Face, Brows &amp; Lashes <span class="ap-sec-tag">Micro</span></span>
          <span class="ap-sec-chev">&rsaquo;</span>
        </button>
        <div class="ap-sec-body">
          <div class="ap-subhdr"><span>Eyebrows &amp; Eyelashes</span><span>Follicular</span></div>
          ${sliderRowHtml("ap-eb-thick", "Brow Thickness", 0, 1, 0.01, bh.eyebrows.thickness01, pct(bh.eyebrows.thickness01))}
          ${sliderRowHtml("ap-eb-arch", "Brow Arch", 0, 1, 0.01, bh.eyebrows.archHeight01, pct(bh.eyebrows.archHeight01))}
          ${sliderRowHtml("ap-eb-dens", "Brow Density", 0, 1, 0.01, bh.eyebrows.density01, pct(bh.eyebrows.density01))}
          ${sliderRowHtml("ap-eb-glab", "Glabella Fill", 0, 1, 0.01, bh.eyebrows.glabellaFill01, pct(bh.eyebrows.glabellaFill01))}
          ${sliderRowHtml("ap-eb-tail", "Brow Tail Length", 0, 1, 0.01, bh.eyebrows.tailLength01, pct(bh.eyebrows.tailLength01))}
          ${sliderRowHtml("ap-el-ulen", "Upper Lash Len", 3, 18, 0.2, bh.eyelashes.upperLengthMm, `${bh.eyelashes.upperLengthMm.toFixed(1)} mm`)}
          ${sliderRowHtml("ap-el-llen", "Lower Lash Len", 1.5, 11, 0.2, bh.eyelashes.lowerLengthMm, `${bh.eyelashes.lowerLengthMm.toFixed(1)} mm`)}
          ${sliderRowHtml("ap-el-curl", "Lash Curl", 0, 1, 0.01, bh.eyelashes.curl01, pct(bh.eyelashes.curl01))}
          ${sliderRowHtml("ap-el-dens", "Lash Density", 0, 1, 0.01, bh.eyelashes.density01, pct(bh.eyelashes.density01))}
          ${sliderRowHtml("ap-fv-dens", "Facial Vellus", 0, 1, 0.01, bh.facialVellus01, pct(bh.facialVellus01))}

          <div class="ap-subhdr"><span>Facial &amp; Anatomical Micro-Sculpt</span><span>13 Params</span></div>
          ${sliderRowHtml("ap-fm-cant", "Canthal Tilt", -8, 10, 0.2, fm.canthalTiltDeg, `${fm.canthalTiltDeg >= 0 ? "+" : ""}${fm.canthalTiltDeg.toFixed(1)} deg`)}
          ${sliderRowHtml("ap-fm-lid", "Eyelid Crease", 0, 1, 0.01, fm.eyelidCreaseDepth01, pct(fm.eyelidCreaseDepth01))}
          ${sliderRowHtml("ap-fm-ulip", "Upper Lip Full.", 0, 1, 0.01, fm.upperLipFullness, pct(fm.upperLipFullness))}
          ${sliderRowHtml("ap-fm-llip", "Lower Lip Full.", 0, 1, 0.01, fm.lowerLipFullness, pct(fm.lowerLipFullness))}
          ${sliderRowHtml("ap-fm-esiz", "Ear Size Scale", 0.75, 1.30, 0.01, fm.earSizeScale, `${fm.earSizeScale.toFixed(2)}x`)}
          ${sliderRowHtml("ap-fm-epro", "Ear Protrusion", -10, 20, 0.5, fm.earProtrusionDeg, `${fm.earProtrusionDeg >= 0 ? "+" : ""}${fm.earProtrusionDeg.toFixed(1)} deg`)}
          ${sliderRowHtml("ap-fm-elob", "Earlobe Attached", 0, 1, 0.01, fm.earlobeAttached01, pct(fm.earlobeAttached01))}
          ${sliderRowHtml("ap-fm-chk", "Cheekbone Prom.", 0, 1, 0.01, fm.cheekboneProminence, pct(fm.cheekboneProminence))}
          ${sliderRowHtml("ap-fm-jaw", "Jaw Width Scale", 0.75, 1.25, 0.01, fm.jawWidthScale, `${fm.jawWidthScale.toFixed(2)}x`)}
          ${sliderRowHtml("ap-fm-chin", "Chin Projection", -12, 12, 0.5, fm.chinProjectionMm, `${fm.chinProjectionMm >= 0 ? "+" : ""}${fm.chinProjectionMm.toFixed(1)} mm`)}
          ${sliderRowHtml("ap-fm-dimp", "Cheek Dimples", 0, 1, 0.01, fm.dimpleDepth01, pct(fm.dimpleDepth01))}
          ${sliderRowHtml("ap-fm-clav", "Clavicle Def.", 0, 1, 0.01, fm.clavicleDefinition01, pct(fm.clavicleDefinition01))}
          ${sliderRowHtml("ap-fm-nav", "Navel Depth", 0, 1, 0.01, fm.navelDepth01, pct(fm.navelDepth01))}
        </div>
      </div>

      <!-- SECTION 4: CHEST & MAMMARY / AREOLA -->
      <div class="ap-section" data-zone="chest">
        <button class="ap-sec-hdr" type="button">
          <span class="ap-sec-title">Chest &amp; Areola <span class="ap-sec-tag">${cen ? "Hair Only" : "FULL"}</span></span>
          <span class="ap-sec-chev">&rsaquo;</span>
        </button>
        <div class="ap-sec-body">
          ${mammarySectionHtml}
          <div class="ap-subhdr"><span>Chest &amp; Abdomen Hair</span><span>Trunk</span></div>
          ${sliderRowHtml("ap-ch-dens", "Density", 0, 1, 0.01, bh.chestAbdomen.density01, pct(bh.chestAbdomen.density01))}
          ${sliderRowHtml("ap-ch-len", "Length", 0, 60, 1, bh.chestAbdomen.lengthMm, `${Math.round(bh.chestAbdomen.lengthMm)} mm`)}
          ${sliderRowHtml("ap-ch-coarse", "Coarseness", 25, 130, 1, bh.chestAbdomen.coarsenessUm, `${Math.round(bh.chestAbdomen.coarsenessUm)} um`)}
          ${sliderRowHtml("ap-ch-cov", "Coverage / Trail", 0, 1, 0.01, bh.chestAbdomen.coverage01, pct(bh.chestAbdomen.coverage01))}
        </div>
      </div>

      <!-- SECTION 5: AXILLAE (UNDERARMS) -->
      <div class="ap-section" data-zone="axilla">
        <button class="ap-sec-hdr" type="button">
          <span class="ap-sec-title">Axillary Hair <span class="ap-sec-tag">Underarms</span></span>
          <span class="ap-sec-chev">&rsaquo;</span>
        </button>
        <div class="ap-sec-body">
          ${sliderRowHtml("ap-ax-dens", "Density", 0, 1, 0.01, bh.axillary.density01, pct(bh.axillary.density01))}
          ${sliderRowHtml("ap-ax-len", "Terminal Length", 0, 65, 1, bh.axillary.lengthMm, `${Math.round(bh.axillary.lengthMm)} mm`)}
          ${sliderRowHtml("ap-ax-coarse", "Coarseness", 35, 135, 1, bh.axillary.coarsenessUm, `${Math.round(bh.axillary.coarsenessUm)} um`)}
          ${sliderRowHtml("ap-ax-cov", "Fossa Coverage", 0, 1, 0.01, bh.axillary.coverage01, pct(bh.axillary.coverage01))}
          ${sliderRowHtml("ap-ax-shav", "Shaved Amount", 0, 1, 0.01, bh.axillary.shaved01, pct(bh.axillary.shaved01))}
          <div class="ctrl-row" style="margin:4px 0 3px;font-size:10.5px">
            <label style="display:inline-flex;align-items:center;gap:5px;color:var(--muted);cursor:pointer">
              <input type="checkbox" id="ap-ax-trim-auto"${bh.axillary.trimLengthMm < 0 ? " checked" : ""} /> Untrimmed (Natural)
            </label>
          </div>
          ${sliderRowHtml("ap-ax-trim", "Trim Cap", 0, 65, 1, bh.axillary.trimLengthMm < 0 ? bh.axillary.lengthMm : bh.axillary.trimLengthMm, bh.axillary.trimLengthMm < 0 ? "Auto" : `${Math.round(bh.axillary.trimLengthMm)} mm`)}
        </div>
      </div>

      <!-- SECTION 6: TORSO SKIN DETAILS & BACK HAIR -->
      <div class="ap-section" data-zone="torso">
        <button class="ap-sec-hdr" type="button">
          <span class="ap-sec-title">Skin Details &amp; Back Hair <span class="ap-sec-tag">Micro</span></span>
          <span class="ap-sec-chev">&rsaquo;</span>
        </button>
        <div class="ap-sec-body">
          <div class="ap-subhdr"><span>Cutaneous Micro-Details</span><span>Dermis</span></div>
          ${sliderRowHtml("ap-sk-freck", "Freckle Density", 0, 1, 0.01, sk.freckleDensity01, pct(sk.freckleDensity01))}
          ${sliderRowHtml("ap-sk-fbody", "Body Freckles", 0, 1, 0.01, sk.freckleSpreadBody01, pct(sk.freckleSpreadBody01))}
          ${sliderRowHtml("ap-sk-mole", "Moles / Nevi", 0, 1, 0.01, sk.moleNevusDensity01, pct(sk.moleNevusDensity01))}
          ${sliderRowHtml("ap-sk-vein", "Vein Visibility", 0, 1, 0.01, sk.veinVisibility01, pct(sk.veinVisibility01))}
          ${sliderRowHtml("ap-sk-oil", "Oiliness / Sheen", 0, 1, 0.01, sk.skinOilinessSheen01, pct(sk.skinOilinessSheen01))}
          ${sliderRowHtml("ap-sk-str", "Stretch Marks", 0, 1, 0.01, sk.stretchMarks01, pct(sk.stretchMarks01))}
          ${sliderRowHtml("ap-sk-cell", "Cellulite Relief", 0, 1, 0.01, sk.cellulite01, pct(sk.cellulite01))}
          ${sliderRowHtml("ap-sk-tan", "UV Tan Intensity", 0, 1, 0.01, sk.tanIntensity01, pct(sk.tanIntensity01))}
          ${sliderRowHtml("ap-sk-wrink", "Wrinkle Depth", 0.2, 2.0, 0.02, sk.wrinkleDepthScale, `${sk.wrinkleDepthScale.toFixed(2)}x`)}
          ${sliderRowHtml("ap-sk-pore", "Pore Size Scale", 0.5, 1.8, 0.02, sk.poreSizeScale, `${sk.poreSizeScale.toFixed(2)}x`)}
          ${sliderRowHtml("ap-sk-scar", "Scar Intensity", 0, 1, 0.01, sk.scarIntensity01, pct(sk.scarIntensity01))}

          <div class="ap-subhdr"><span>Back &amp; Lumbar Hair</span><span>Dorsal</span></div>
          ${sliderRowHtml("ap-bk-dens", "Density", 0, 1, 0.01, bh.backLumbar.density01, pct(bh.backLumbar.density01))}
          ${sliderRowHtml("ap-bk-len", "Length", 0, 60, 1, bh.backLumbar.lengthMm, `${Math.round(bh.backLumbar.lengthMm)} mm`)}
          ${sliderRowHtml("ap-bk-coarse", "Coarseness", 25, 130, 1, bh.backLumbar.coarsenessUm, `${Math.round(bh.backLumbar.coarsenessUm)} um`)}
          ${sliderRowHtml("ap-bk-cov", "Coverage", 0, 1, 0.01, bh.backLumbar.coverage01, pct(bh.backLumbar.coverage01))}
        </div>
      </div>

      <!-- SECTION 7: ARMS, HANDS & NAILS -->
      <div class="ap-section" data-zone="arms">
        <button class="ap-sec-hdr" type="button">
          <span class="ap-sec-title">Arms, Hands &amp; Nails <span class="ap-sec-tag">Keratin</span></span>
          <span class="ap-sec-chev">&rsaquo;</span>
        </button>
        <div class="ap-sec-body">
          <div class="ap-nail-preview">
            <svg id="ap-nail-svg" width="56" height="58" viewBox="0 0 56 58" style="flex-shrink:0">
              <path d="M 11 56 L 11 26 Q 11 10 28 10 Q 45 10 45 26 L 45 56 Z" fill="#c99c84" stroke="#8a6452" stroke-width="1.2" />
              <path id="ap-nail-plate" d="M 16 44 L 16 32 Q 16 26 28 26 Q 40 26 40 32 L 40 44 Q 28 49 16 44 Z" fill="#ebd2c9" stroke="#a68178" stroke-width="1" />
              <path id="ap-nail-polish" d="M 16 44 L 16 32 Q 16 26 28 26 Q 40 26 40 32 L 40 44 Q 28 49 16 44 Z" fill="rgba(199,56,71,0)" />
            </svg>
            <div style="font-size:10px;color:var(--muted);line-height:1.35">
              <strong style="display:block;color:var(--text);font-size:10.5px;margin-bottom:2px">Live Keratin Nail Plate</strong>
              <span id="ap-nail-readout">Natural | Finger 2.0 mm</span>
            </div>
          </div>
          ${sliderRowHtml("ap-nl-flen", "Fingernail Len", 0, 18, 0.2, nl.fingernailLengthMm, `${nl.fingernailLengthMm.toFixed(1)} mm`)}
          ${selectRowHtml("ap-nl-shape", "Nail Shape", NAIL_SHAPES, nl.nailShape)}
          ${sliderRowHtml("ap-nl-pop", "Polish Opacity", 0, 1, 0.02, nl.polishOpacity01, pct(nl.polishOpacity01))}
          <div class="ap-color-row">
            <span>Polish Color</span>
            <div class="ap-color-ctrls">
              ${POLISH_SWATCHES.map(sw => `<button class="ap-swatch" data-polsw="${sw.hex}" style="background:${sw.hex}" title="${sw.name}"></button>`).join("")}
              <input type="color" id="ap-nl-prgb" value="${rgb01ToHex(nl.polishRgb)}" />
            </div>
          </div>

          <div class="ap-subhdr"><span>Forearms &amp; Hands Hair</span><span>Upper Limb</span></div>
          ${sliderRowHtml("ap-fa-dens", "Density", 0, 1, 0.01, bh.forearmsHands.density01, pct(bh.forearmsHands.density01))}
          ${sliderRowHtml("ap-fa-len", "Length", 0, 60, 1, bh.forearmsHands.lengthMm, `${Math.round(bh.forearmsHands.lengthMm)} mm`)}
          ${sliderRowHtml("ap-fa-coarse", "Coarseness", 25, 130, 1, bh.forearmsHands.coarsenessUm, `${Math.round(bh.forearmsHands.coarsenessUm)} um`)}
          ${sliderRowHtml("ap-fa-cov", "Coverage", 0, 1, 0.01, bh.forearmsHands.coverage01, pct(bh.forearmsHands.coverage01))}
        </div>
      </div>

      <!-- SECTION 8: LEGS, FEET & TOENAILS -->
      <div class="ap-section" data-zone="legs">
        <button class="ap-sec-hdr" type="button">
          <span class="ap-sec-title">Legs, Feet &amp; Toenails <span class="ap-sec-tag">Lower Limb</span></span>
          <span class="ap-sec-chev">&rsaquo;</span>
        </button>
        <div class="ap-sec-body">
          <div class="ap-subhdr"><span>Lower Legs &amp; Thighs Hair</span><span>Extremity</span></div>
          ${sliderRowHtml("ap-lg-dens", "Density", 0, 1, 0.01, bh.lowerLegsThighs.density01, pct(bh.lowerLegsThighs.density01))}
          ${sliderRowHtml("ap-lg-len", "Length", 0, 60, 1, bh.lowerLegsThighs.lengthMm, `${Math.round(bh.lowerLegsThighs.lengthMm)} mm`)}
          ${sliderRowHtml("ap-lg-coarse", "Coarseness", 25, 130, 1, bh.lowerLegsThighs.coarsenessUm, `${Math.round(bh.lowerLegsThighs.coarsenessUm)} um`)}
          ${sliderRowHtml("ap-lg-cov", "Coverage", 0, 1, 0.01, bh.lowerLegsThighs.coverage01, pct(bh.lowerLegsThighs.coverage01))}
          <div class="ap-subhdr"><span>Toenails</span><span>Pedal</span></div>
          ${sliderRowHtml("ap-nl-tlen", "Toenail Length", 0, 6, 0.1, nl.toenailLengthMm, `${nl.toenailLengthMm.toFixed(1)} mm`)}
        </div>
      </div>

      <!-- SECTION 9: ENGINE SYNC, JSON EXPORT/IMPORT & CLI FLAGS -->
      <div class="card">
        <h3><span>Engine Sync &amp; JSON Export</span><span style="font-size:9px;color:var(--green)">bs_core 1:1</span></h3>
        <div class="ap-io-grid">
          <button class="pose-btn" id="ap-btn-export">Export JSON<small>appearance_controls.json</small></button>
          <button class="pose-btn" id="ap-btn-import">Import JSON<small>Restore sliders + mask</small></button>
          <button class="pose-btn" id="ap-btn-copy-cli">Copy CLI Flags<small>bs_studio_render</small></button>
          <button class="pose-btn" id="ap-btn-toggle-json">Inspect JSON<small>View / Paste payload</small></button>
        </div>
        <div style="display:flex;gap:4px;margin-bottom:6px">
          <button class="mini-btn" id="ap-btn-ls-save" style="flex:1">Save Browser</button>
          <button class="mini-btn" id="ap-btn-ls-load" style="flex:1">Restore Browser</button>
        </div>
        <div class="ap-cli-box" id="ap-cli-preview"></div>
        <input type="file" id="ap-file-import" accept=".json,application/json" style="display:none" />
        <div id="ap-json-drawer" style="display:none">
          <textarea class="ap-json-ta" id="ap-json-ta" spellcheck="false"></textarea>
          <div style="display:flex;gap:4px;margin-top:4px">
            <button class="mini-btn active" id="ap-btn-apply-ta" style="flex:1">Apply Pasted JSON</button>
            <button class="mini-btn" id="ap-btn-copy-ta" style="flex:1">Copy JSON</button>
          </div>
        </div>
        <div class="ap-toast" id="ap-toast"></div>
      </div>
    `;

    wireAppearanceTabEvents(el);
    ui.mounted = true;
    ui.builtEdition = ap.editionMode;
    updateBodyMapSilhouette();
    syncAllInputsFromState();
    schedulePubicDraw();
    scheduleScalpDraw();
    updateNailPreview();
    updateCliPreview();
  }

  function wireAppearanceTabEvents(el) {
    const gPh = () => getAp().pubicHair;
    const gBh = () => getAp().regionalBodyHair;
    const gSc = () => getAp().scalpHair;
    const gSk = () => getAp().skinDetails;
    const gNl = () => getAp().nails;
    const gMm = () => getAp().mammaryDetails;
    const gFm = () => getAp().faceMicro;
    const pct = v => `${Math.round(v * 100)}%`;

    // Edition switch
    el.querySelectorAll("#ap-edition-seg button").forEach(btn => {
      btn.addEventListener("click", () => {
        const nextEd = btn.dataset.ed;
        if (getAp().editionMode === nextEd) return;
        getAp().editionMode = nextEd;
        if (nextEd === "CENSORED") {
          const curO = OUTFIT_MAP.get(getAp().outfitId);
          if (curO && curO.adultOnly) {
            applyOutfitPreset("white_swimsuit", { silent: true });
          }
        }
        buildAppearanceTabDom();
        showToast(nextEd === "CENSORED" ? "Switched to CENSORED mode (adult-only controls & outfits locked)" : "Switched to FULL edition (18-95y controls & outfits unlocked)");
      });
    });

    // Character presets
    el.querySelectorAll(".ap-preset-btn").forEach(btn => {
      btn.addEventListener("click", () => applyCharacterAppearancePreset(btn.dataset.cpreset));
    });
    const ageSyncBtn = el.querySelector("#ap-btn-age-sync");
    if (ageSyncBtn) ageSyncBtn.addEventListener("click", () => applyAgeSyncToCurrent(false));

    // Live Age Slider & Quick Age Jump Chips
    const apAgeSl = el.querySelector("#ap-age-sl");
    if (apAgeSl) {
      apAgeSl.addEventListener("input", () => {
        setLiveAgeYears(parseFloat(apAgeSl.value), true);
      });
    }
    el.querySelectorAll(".ap-age-chip").forEach(chip => {
      chip.addEventListener("click", () => {
        const preset = chip.dataset.agepreset;
        if (preset) {
          applyCharacterAppearancePreset(preset);
        } else {
          const yr = parseInt(chip.dataset.agejump || "22", 10);
          setLiveAgeYears(yr, true);
          showToast(`Age set to ${yr}y (live skin & hair aging synced)`);
        }
      });
    });

    // Live Outfit Switcher Buttons
    el.querySelectorAll(".ap-outfit-btn").forEach(btn => {
      btn.addEventListener("click", () => {
        applyOutfitPreset(btn.dataset.outfit);
      });
    });

    const skinBtn = el.querySelector("#ap-btn-show-skin");
    if (skinBtn) {
      skinBtn.addEventListener("click", () => {
        const topSkin = document.getElementById("btn-skin");
        if (topSkin) topSkin.click();
        else { state.showSkin = !state.showSkin; }
        syncAllInputsFromState();
      });
    }

    const liveSyncChk = el.querySelector("#ap-live-sync");
    if (liveSyncChk) {
      liveSyncChk.addEventListener("change", e => {
        getAp().liveShaderSync = e.target.checked;
      });
    }

    // Body-zone SVG & pill click handlers
    el.querySelectorAll(".ap-zone-hit, .ap-zone-pill").forEach(node => {
      node.addEventListener("click", () => {
        selectZone(node.dataset.zone, true, "Map Click");
      });
    });

    // Accordion section headers
    el.querySelectorAll(".ap-section .ap-sec-hdr").forEach(hdr => {
      hdr.addEventListener("click", () => {
        const sec = hdr.closest(".ap-section");
        if (!sec) return;
        const zid = sec.dataset.zone;
        if (ui.openZones.has(zid)) {
          ui.openZones.delete(zid);
        } else {
          ui.openZones.add(zid);
          getAp().activeZone = zid;
        }
        updateBodyMapSilhouette();
        if (zid === "pubic" && ui.openZones.has("pubic")) schedulePubicDraw();
        if (zid === "scalp" && ui.openZones.has("scalp")) scheduleScalpDraw();
        if ((zid === "arms" || zid === "legs") && ui.openZones.has(zid)) updateNailPreview();
      });
    });

    // Pubic Hair Canvas + Brush Controls (FULL edition)
    ui.pubicCanvas = el.querySelector("#ap-pubic-canvas");
    if (ui.pubicCanvas) {
      const cvs = ui.pubicCanvas;
      const toNormPt = ev => {
        const rect = cvs.getBoundingClientRect();
        const u01 = clamp((ev.clientX - rect.left) / Math.max(1, rect.width), 0, 1);
        const v01 = clamp(1.0 - (ev.clientY - rect.top) / Math.max(1, rect.height), 0, 1);
        return { u01, v01 };
      };
      cvs.addEventListener("contextmenu", e => e.preventDefault());
      cvs.addEventListener("pointerdown", e => {
        e.preventDefault();
        if (typeof cvs.setPointerCapture === "function") {
          try { cvs.setPointerCapture(e.pointerId); } catch (_) {}
        }
        pushUndoSnapshot();
        ui.painting = true;
        ui.paintEraseStroke = (e.button === 2 || e.shiftKey || ui.brushTool === "erase");
        const pt = toNormPt(e);
        ui.lastPaintPt = pt;
        ui.hoverPt = pt;
        applyBrushStamp(pt.u01, pt.v01, ui.paintEraseStroke);
        syncAllInputsFromState();
        schedulePubicDraw();
        updateCliPreview();
      });
      cvs.addEventListener("pointermove", e => {
        const pt = toNormPt(e);
        ui.hoverPt = pt;
        if (ui.painting && ui.lastPaintPt) {
          applyBrushSegment(ui.lastPaintPt, pt, ui.paintEraseStroke);
          ui.lastPaintPt = pt;
          updateCliPreview();
        }
        schedulePubicDraw();
      });
      const stopPaint = () => {
        if (!ui.painting) return;
        ui.painting = false;
        ui.paintEraseStroke = false;
        ui.lastPaintPt = null;
        syncAllInputsFromState();
        schedulePubicDraw();
      };
      cvs.addEventListener("pointerup", stopPaint);
      cvs.addEventListener("pointercancel", stopPaint);
      cvs.addEventListener("pointerleave", () => {
        ui.hoverPt = null;
        if (!ui.painting) schedulePubicDraw();
      });

      const bindClick = (id, fn) => { const b = el.querySelector("#" + id); if (b) b.addEventListener("click", fn); };
      bindClick("ap-tool-paint", () => {
        ui.brushTool = "paint";
        el.querySelector("#ap-tool-paint").classList.add("active");
        el.querySelector("#ap-tool-erase").classList.remove("erase-on");
        schedulePubicDraw();
      });
      bindClick("ap-tool-erase", () => {
        ui.brushTool = "erase";
        el.querySelector("#ap-tool-paint").classList.remove("active");
        el.querySelector("#ap-tool-erase").classList.add("erase-on");
        schedulePubicDraw();
      });
      bindClick("ap-tool-sym", () => {
        ui.brushSymmetry = !ui.brushSymmetry;
        el.querySelector("#ap-tool-sym").classList.toggle("active", ui.brushSymmetry);
        schedulePubicDraw();
      });
      bindClick("ap-tool-grid", () => {
        ui.showMaskGrid = !ui.showMaskGrid;
        el.querySelector("#ap-tool-grid").classList.toggle("active", ui.showMaskGrid);
        schedulePubicDraw();
      });
      bindClick("ap-mask-undo", () => {
        if (ui.undoStack.length === 0) return;
        const p = gPh();
        ui.redoStack.push(new Uint8Array(p.customMask));
        p.customMask.set(ui.undoStack.pop());
        p.customMaskActive = true;
        p.shapePreset = "CustomPaintedMask";
        syncAllInputsFromState();
        schedulePubicDraw();
        updateCliPreview();
      });
      bindClick("ap-mask-redo", () => {
        if (ui.redoStack.length === 0) return;
        const p = gPh();
        ui.undoStack.push(new Uint8Array(p.customMask));
        p.customMask.set(ui.redoStack.pop());
        p.customMaskActive = true;
        p.shapePreset = "CustomPaintedMask";
        syncAllInputsFromState();
        schedulePubicDraw();
        updateCliPreview();
      });
      bindClick("ap-mask-smooth", smoothPubicMask);
      bindClick("ap-mask-clear", () => {
        const p = gPh();
        pushUndoSnapshot();
        p.customMask.fill(0);
        p.customMaskActive = true;
        p.shapePreset = "BareShaved";
        p.lengthMm = 0;
        p.density01 = 0;
        getAp().modified = true;
        syncAllInputsFromState();
        schedulePubicDraw();
        updateCliPreview();
      });

      const radSl = el.querySelector("#ap-brush-rad");
      const radV = el.querySelector("#ap-brush-rad-v");
      if (radSl) radSl.addEventListener("input", () => {
        ui.brushRadius = parseFloat(radSl.value);
        if (radV) radV.textContent = `${ui.brushRadius.toFixed(1)} cell`;
        schedulePubicDraw();
      });
      const strSl = el.querySelector("#ap-brush-str");
      const strV = el.querySelector("#ap-brush-str-v");
      if (strSl) strSl.addEventListener("input", () => {
        ui.brushStrength = parseFloat(strSl.value);
        if (strV) strV.textContent = pct(ui.brushStrength);
      });

      // One-click Shape Preset Stamp Buttons
      el.querySelectorAll(".ap-stamp-btn").forEach(btn => {
        btn.addEventListener("click", () => {
          stampPubicPresetToMask(btn.dataset.pstamp, true, true);
          getAp().modified = true;
          syncAllInputsFromState();
          schedulePubicDraw();
          updateCliPreview();
        });
      });

      // Pubic Hair Sliders & Select
      bindSelect(el, "ap-pub-preset", () => gPh().shapePreset, v => {
        const p = gPh();
        if (v === "CustomPaintedMask") {
          p.shapePreset = v;
          p.customMaskActive = true;
        } else {
          stampPubicPresetToMask(v, false, true);
        }
      }, () => { syncAllInputsFromState(); schedulePubicDraw(); });
      bindRange(el, "ap-pub-dens", () => gPh().density01, v => { gPh().density01 = v; }, pct, schedulePubicDraw);
      bindRange(el, "ap-pub-abund", () => gPh().abundance01, v => { gPh().abundance01 = v; }, pct, schedulePubicDraw);
      bindRange(el, "ap-pub-coarse", () => gPh().coarsenessUm, v => { gPh().coarsenessUm = v; }, v => `${Math.round(v)} um`, schedulePubicDraw);
      bindRange(el, "ap-pub-curl", () => gPh().curlTightness01, v => { gPh().curlTightness01 = v; }, pct, schedulePubicDraw);
      bindRange(el, "ap-pub-len", () => gPh().lengthMm, v => { gPh().lengthMm = v; }, v => `${Math.round(v)} mm`, schedulePubicDraw);
      const restampIfAnalytical = () => {
        const p = gPh();
        if (!p.customMaskActive && p.shapePreset !== "CustomPaintedMask") {
          stampPubicPresetToMask(p.shapePreset, false, false);
        }
        schedulePubicDraw();
      };
      bindRange(el, "ap-pub-sup", () => gPh().superiorExtent01, v => { gPh().superiorExtent01 = v; }, pct, restampIfAnalytical);
      bindRange(el, "ap-pub-lat", () => gPh().lateralWidth01, v => { gPh().lateralWidth01 = v; }, pct, restampIfAnalytical);
      bindRange(el, "ap-pub-inf", () => gPh().labialInferiorExtent01, v => { gPh().labialInferiorExtent01 = v; }, pct, restampIfAnalytical);
      bindRange(el, "ap-pub-offx", () => gPh().centerOffsetXMm, v => { gPh().centerOffsetXMm = v; }, v => `${v.toFixed(1)} mm`, schedulePubicDraw);
      bindRange(el, "ap-pub-offy", () => gPh().verticalOffsetMm, v => { gPh().verticalOffsetMm = v; }, v => `${v.toFixed(1)} mm`, schedulePubicDraw);
      bindRange(el, "ap-pub-gray", () => (gPh().graying01 < 0 ? resolvePubicGraying01() : gPh().graying01), v => { gPh().graying01 = v; }, pct, schedulePubicDraw);
      bindRange(el, "ap-pub-mel", () => gPh().melaninShift, v => { gPh().melaninShift = v; }, v => `${v >= 0 ? "+" : ""}${v.toFixed(2)}`, schedulePubicDraw);

      const autoGrayChk = el.querySelector("#ap-pub-gray-auto");
      if (autoGrayChk) {
        autoGrayChk.addEventListener("change", e => {
          gPh().graying01 = e.target.checked ? -1.0 : resolvePubicGraying01();
          getAp().modified = true;
          syncAllInputsFromState();
          schedulePubicDraw();
          updateCliPreview();
        });
      }
    }

    // Scalp Hair Canvas & Sliders
    ui.scalpCanvas = el.querySelector("#ap-scalp-canvas");
    bindRange(el, "ap-sc-len", () => gSc().lengthCm, v => { gSc().lengthCm = v; }, v => `${v.toFixed(1)} cm`, scheduleScalpDraw);
    bindRange(el, "ap-sc-dens", () => gSc().density01, v => { gSc().density01 = v; }, pct, scheduleScalpDraw);
    bindRange(el, "ap-sc-coarse", () => gSc().coarsenessUm, v => { gSc().coarsenessUm = v; }, v => `${Math.round(v)} um`, scheduleScalpDraw);
    bindSelect(el, "ap-sc-curl", () => gSc().curlClass, v => { gSc().curlClass = v; }, scheduleScalpDraw);
    bindRange(el, "ap-sc-wave", () => gSc().waveAmplitude01, v => { gSc().waveAmplitude01 = v; }, pct, scheduleScalpDraw);
    bindRange(el, "ap-sc-loft", () => gSc().volumeLoft01, v => { gSc().volumeLoft01 = v; }, pct, scheduleScalpDraw);
    bindRange(el, "ap-sc-part", () => gSc().partPosition, v => { gSc().partPosition = v; }, v => v.toFixed(2), scheduleScalpDraw);
    bindRange(el, "ap-sc-hlh", () => gSc().hairlineHeightMm, v => { gSc().hairlineHeightMm = v; }, v => `${v >= 0 ? "+" : ""}${v.toFixed(1)} mm`, scheduleScalpDraw);
    bindSelect(el, "ap-sc-hls", () => gSc().hairlineShape, v => { gSc().hairlineShape = v; }, scheduleScalpDraw);
    bindRange(el, "ap-sc-frizz", () => gSc().frizzFlyaways01, v => { gSc().frizzFlyaways01 = v; }, pct, scheduleScalpDraw);
    bindRange(el, "ap-sc-bleach", () => gSc().tipSunBleach01, v => { gSc().tipSunBleach01 = v; }, pct, scheduleScalpDraw);
    bindRange(el, "ap-sc-dyeb", () => gSc().dyeBlend01, v => { gSc().dyeBlend01 = v; }, pct, scheduleScalpDraw);
    bindColor(el, "ap-sc-dyergb", () => gSc().dyeRgb, rgb => { gSc().dyeRgb = rgb; }, scheduleScalpDraw);
    el.querySelectorAll("[data-dyesw]").forEach(sw => {
      sw.addEventListener("click", () => {
        const s = gSc();
        s.dyeRgb = hexToRgb01(sw.dataset.dyesw);
        if (s.dyeBlend01 < 0.15) s.dyeBlend01 = 0.70;
        getAp().modified = true;
        syncAllInputsFromState();
        scheduleScalpDraw();
        updateCliPreview();
      });
    });

    // Eyebrows, Eyelashes, Vellus & Face Micro-Controls
    bindRange(el, "ap-eb-thick", () => gBh().eyebrows.thickness01, v => { gBh().eyebrows.thickness01 = v; }, pct);
    bindRange(el, "ap-eb-arch", () => gBh().eyebrows.archHeight01, v => { gBh().eyebrows.archHeight01 = v; }, pct);
    bindRange(el, "ap-eb-dens", () => gBh().eyebrows.density01, v => { gBh().eyebrows.density01 = v; }, pct);
    bindRange(el, "ap-eb-glab", () => gBh().eyebrows.glabellaFill01, v => { gBh().eyebrows.glabellaFill01 = v; }, pct);
    bindRange(el, "ap-eb-tail", () => gBh().eyebrows.tailLength01, v => { gBh().eyebrows.tailLength01 = v; }, pct);
    bindRange(el, "ap-el-ulen", () => gBh().eyelashes.upperLengthMm, v => { gBh().eyelashes.upperLengthMm = v; }, v => `${v.toFixed(1)} mm`);
    bindRange(el, "ap-el-llen", () => gBh().eyelashes.lowerLengthMm, v => { gBh().eyelashes.lowerLengthMm = v; }, v => `${v.toFixed(1)} mm`);
    bindRange(el, "ap-el-curl", () => gBh().eyelashes.curl01, v => { gBh().eyelashes.curl01 = v; }, pct);
    bindRange(el, "ap-el-dens", () => gBh().eyelashes.density01, v => { gBh().eyelashes.density01 = v; }, pct);
    bindRange(el, "ap-fv-dens", () => gBh().facialVellus01, v => { gBh().facialVellus01 = v; }, pct);

    bindRange(el, "ap-fm-cant", () => gFm().canthalTiltDeg, v => { gFm().canthalTiltDeg = v; }, v => `${v >= 0 ? "+" : ""}${v.toFixed(1)} deg`);
    bindRange(el, "ap-fm-lid", () => gFm().eyelidCreaseDepth01, v => { gFm().eyelidCreaseDepth01 = v; }, pct);
    bindRange(el, "ap-fm-ulip", () => gFm().upperLipFullness, v => { gFm().upperLipFullness = v; }, pct);
    bindRange(el, "ap-fm-llip", () => gFm().lowerLipFullness, v => { gFm().lowerLipFullness = v; }, pct);
    bindRange(el, "ap-fm-esiz", () => gFm().earSizeScale, v => { gFm().earSizeScale = v; }, v => `${v.toFixed(2)}x`);
    bindRange(el, "ap-fm-epro", () => gFm().earProtrusionDeg, v => { gFm().earProtrusionDeg = v; }, v => `${v >= 0 ? "+" : ""}${v.toFixed(1)} deg`);
    bindRange(el, "ap-fm-elob", () => gFm().earlobeAttached01, v => { gFm().earlobeAttached01 = v; }, pct);
    bindRange(el, "ap-fm-chk", () => gFm().cheekboneProminence, v => { gFm().cheekboneProminence = v; }, pct);
    bindRange(el, "ap-fm-jaw", () => gFm().jawWidthScale, v => { gFm().jawWidthScale = v; }, v => `${v.toFixed(2)}x`);
    bindRange(el, "ap-fm-chin", () => gFm().chinProjectionMm, v => { gFm().chinProjectionMm = v; }, v => `${v >= 0 ? "+" : ""}${v.toFixed(1)} mm`);
    bindRange(el, "ap-fm-dimp", () => gFm().dimpleDepth01, v => { gFm().dimpleDepth01 = v; }, pct);
    bindRange(el, "ap-fm-clav", () => gFm().clavicleDefinition01, v => { gFm().clavicleDefinition01 = v; }, pct);
    bindRange(el, "ap-fm-nav", () => gFm().navelDepth01, v => { gFm().navelDepth01 = v; }, pct);

    // Chest & Mammary
    bindRange(el, "ap-mam-adia", () => gMm().areolaDiameterMm, v => { gMm().areolaDiameterMm = v; }, v => `${v.toFixed(1)} mm`);
    bindRange(el, "ap-mam-apig", () => gMm().areolaPigment01, v => { gMm().areolaPigment01 = v; }, pct);
    bindRange(el, "ap-mam-ndia", () => gMm().nippleDiameterMm, v => { gMm().nippleDiameterMm = v; }, v => `${v.toFixed(1)} mm`);
    bindRange(el, "ap-mam-nproj", () => gMm().nippleProjectionMm, v => { gMm().nippleProjectionMm = v; }, v => `${v.toFixed(1)} mm`);
    bindRange(el, "ap-mam-mont", () => gMm().montgomeryTubercles01, v => { gMm().montgomeryTubercles01 = v; }, pct);
    bindRange(el, "ap-ch-dens", () => gBh().chestAbdomen.density01, v => { gBh().chestAbdomen.density01 = v; }, pct);
    bindRange(el, "ap-ch-len", () => gBh().chestAbdomen.lengthMm, v => { gBh().chestAbdomen.lengthMm = v; }, v => `${Math.round(v)} mm`);
    bindRange(el, "ap-ch-coarse", () => gBh().chestAbdomen.coarsenessUm, v => { gBh().chestAbdomen.coarsenessUm = v; }, v => `${Math.round(v)} um`);
    bindRange(el, "ap-ch-cov", () => gBh().chestAbdomen.coverage01, v => { gBh().chestAbdomen.coverage01 = v; }, pct);

    // Axilla
    bindRange(el, "ap-ax-dens", () => gBh().axillary.density01, v => { gBh().axillary.density01 = v; }, pct);
    bindRange(el, "ap-ax-len", () => gBh().axillary.lengthMm, v => { gBh().axillary.lengthMm = v; }, v => `${Math.round(v)} mm`);
    bindRange(el, "ap-ax-coarse", () => gBh().axillary.coarsenessUm, v => { gBh().axillary.coarsenessUm = v; }, v => `${Math.round(v)} um`);
    bindRange(el, "ap-ax-cov", () => gBh().axillary.coverage01, v => { gBh().axillary.coverage01 = v; }, pct);
    bindRange(el, "ap-ax-shav", () => gBh().axillary.shaved01, v => { gBh().axillary.shaved01 = v; }, pct);
    bindRange(el, "ap-ax-trim", () => (gBh().axillary.trimLengthMm < 0 ? gBh().axillary.lengthMm : gBh().axillary.trimLengthMm), v => { gBh().axillary.trimLengthMm = v; }, v => `${Math.round(v)} mm`);
    const axAutoChk = el.querySelector("#ap-ax-trim-auto");
    if (axAutoChk) {
      axAutoChk.addEventListener("change", e => {
        const ax = gBh().axillary;
        ax.trimLengthMm = e.target.checked ? -1.0 : Math.min(ax.lengthMm, 8.0);
        getAp().modified = true;
        syncAllInputsFromState();
        updateCliPreview();
      });
    }

    // Skin Details & Back Hair
    bindRange(el, "ap-sk-freck", () => gSk().freckleDensity01, v => { gSk().freckleDensity01 = v; }, pct);
    bindRange(el, "ap-sk-fbody", () => gSk().freckleSpreadBody01, v => { gSk().freckleSpreadBody01 = v; }, pct);
    bindRange(el, "ap-sk-mole", () => gSk().moleNevusDensity01, v => { gSk().moleNevusDensity01 = v; }, pct);
    bindRange(el, "ap-sk-vein", () => gSk().veinVisibility01, v => { gSk().veinVisibility01 = v; }, pct);
    bindRange(el, "ap-sk-oil", () => gSk().skinOilinessSheen01, v => { gSk().skinOilinessSheen01 = v; }, pct);
    bindRange(el, "ap-sk-str", () => gSk().stretchMarks01, v => { gSk().stretchMarks01 = v; }, pct);
    bindRange(el, "ap-sk-cell", () => gSk().cellulite01, v => { gSk().cellulite01 = v; }, pct);
    bindRange(el, "ap-sk-tan", () => gSk().tanIntensity01, v => { gSk().tanIntensity01 = v; }, pct);
    bindRange(el, "ap-sk-wrink", () => gSk().wrinkleDepthScale, v => { gSk().wrinkleDepthScale = v; }, v => `${v.toFixed(2)}x`);
    bindRange(el, "ap-sk-pore", () => gSk().poreSizeScale, v => { gSk().poreSizeScale = v; }, v => `${v.toFixed(2)}x`);
    bindRange(el, "ap-sk-scar", () => gSk().scarIntensity01, v => { gSk().scarIntensity01 = v; }, pct);
    bindRange(el, "ap-bk-dens", () => gBh().backLumbar.density01, v => { gBh().backLumbar.density01 = v; }, pct);
    bindRange(el, "ap-bk-len", () => gBh().backLumbar.lengthMm, v => { gBh().backLumbar.lengthMm = v; }, v => `${Math.round(v)} mm`);
    bindRange(el, "ap-bk-coarse", () => gBh().backLumbar.coarsenessUm, v => { gBh().backLumbar.coarsenessUm = v; }, v => `${Math.round(v)} um`);
    bindRange(el, "ap-bk-cov", () => gBh().backLumbar.coverage01, v => { gBh().backLumbar.coverage01 = v; }, pct);

    // Nails, Forearms & Legs
    bindRange(el, "ap-nl-flen", () => gNl().fingernailLengthMm, v => { gNl().fingernailLengthMm = v; }, v => `${v.toFixed(1)} mm`, updateNailPreview);
    bindSelect(el, "ap-nl-shape", () => gNl().nailShape, v => { gNl().nailShape = v; }, updateNailPreview);
    bindRange(el, "ap-nl-pop", () => gNl().polishOpacity01, v => { gNl().polishOpacity01 = v; }, pct, updateNailPreview);
    bindColor(el, "ap-nl-prgb", () => gNl().polishRgb, rgb => { gNl().polishRgb = rgb; }, updateNailPreview);
    el.querySelectorAll("[data-polsw]").forEach(sw => {
      sw.addEventListener("click", () => {
        const n = gNl();
        n.polishRgb = hexToRgb01(sw.dataset.polsw);
        if (n.polishOpacity01 < 0.15) n.polishOpacity01 = 0.85;
        getAp().modified = true;
        syncAllInputsFromState();
        updateNailPreview();
        updateCliPreview();
      });
    });
    bindRange(el, "ap-fa-dens", () => gBh().forearmsHands.density01, v => { gBh().forearmsHands.density01 = v; }, pct);
    bindRange(el, "ap-fa-len", () => gBh().forearmsHands.lengthMm, v => { gBh().forearmsHands.lengthMm = v; }, v => `${Math.round(v)} mm`);
    bindRange(el, "ap-fa-coarse", () => gBh().forearmsHands.coarsenessUm, v => { gBh().forearmsHands.coarsenessUm = v; }, v => `${Math.round(v)} um`);
    bindRange(el, "ap-fa-cov", () => gBh().forearmsHands.coverage01, v => { gBh().forearmsHands.coverage01 = v; }, pct);
    bindRange(el, "ap-lg-dens", () => gBh().lowerLegsThighs.density01, v => { gBh().lowerLegsThighs.density01 = v; }, pct);
    bindRange(el, "ap-lg-len", () => gBh().lowerLegsThighs.lengthMm, v => { gBh().lowerLegsThighs.lengthMm = v; }, v => `${Math.round(v)} mm`);
    bindRange(el, "ap-lg-coarse", () => gBh().lowerLegsThighs.coarsenessUm, v => { gBh().lowerLegsThighs.coarsenessUm = v; }, v => `${Math.round(v)} um`);
    bindRange(el, "ap-lg-cov", () => gBh().lowerLegsThighs.coverage01, v => { gBh().lowerLegsThighs.coverage01 = v; }, pct);
    bindRange(el, "ap-nl-tlen", () => gNl().toenailLengthMm, v => { gNl().toenailLengthMm = v; }, v => `${v.toFixed(1)} mm`, updateNailPreview);

    // Import / Export / CLI / LocalStorage Buttons
    const copyText = (txt, okMsg) => {
      if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
        navigator.clipboard.writeText(txt).then(() => showToast(okMsg)).catch(() => fallbackCopy(txt, okMsg));
      } else {
        fallbackCopy(txt, okMsg);
      }
    };
    const fallbackCopy = (txt, okMsg) => {
      const tmp = document.createElement("textarea");
      tmp.value = txt;
      tmp.style.position = "fixed";
      tmp.style.opacity = "0";
      document.body.appendChild(tmp);
      tmp.select();
      try {
        document.execCommand("copy");
        showToast(okMsg);
      } catch (_) {
        showToast("Clipboard unavailable; select text from box below", true);
      }
      document.body.removeChild(tmp);
    };

    const expBtn = el.querySelector("#ap-btn-export");
    if (expBtn) expBtn.addEventListener("click", () => {
      const payload = JSON.stringify(exportAppearanceJsonObject(), null, 2);
      const blob = new Blob([payload], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "appearance_controls.json";
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      setTimeout(() => URL.revokeObjectURL(url), 1000);
      showToast("Exported appearance_controls.json (bs_core 1:1)");
    });

    const impBtn = el.querySelector("#ap-btn-import");
    const fileInp = el.querySelector("#ap-file-import");
    if (impBtn && fileInp) {
      impBtn.addEventListener("click", () => { fileInp.value = ""; fileInp.click(); });
      fileInp.addEventListener("change", () => {
        const f = fileInp.files && fileInp.files[0];
        if (!f) return;
        const reader = new FileReader();
        reader.onload = () => {
          try {
            const parsed = JSON.parse(String(reader.result || ""));
            if (importAppearanceJsonObject(parsed)) {
              showToast(`Imported ${f.name} (all sliders & 16x16 mask restored)`);
            } else {
              showToast("Invalid appearance JSON payload", true);
            }
          } catch (err) {
            showToast(`JSON parse error: ${err.message}`, true);
          }
        };
        reader.readAsText(f);
      });
    }

    const cliBtn = el.querySelector("#ap-btn-copy-cli");
    if (cliBtn) cliBtn.addEventListener("click", () => {
      copyText(buildStudioRenderCli(), "Copied bs_studio_render CLI flags to clipboard");
    });

    const togJsonBtn = el.querySelector("#ap-btn-toggle-json");
    const drawer = el.querySelector("#ap-json-drawer");
    const ta = el.querySelector("#ap-json-ta");
    if (togJsonBtn && drawer && ta) {
      togJsonBtn.addEventListener("click", () => {
        const show = drawer.style.display === "none";
        drawer.style.display = show ? "block" : "none";
        if (show) ta.value = JSON.stringify(exportAppearanceJsonObject(), null, 2);
      });
    }
    const applyTaBtn = el.querySelector("#ap-btn-apply-ta");
    if (applyTaBtn && ta) applyTaBtn.addEventListener("click", () => {
      try {
        const parsed = JSON.parse(ta.value);
        if (importAppearanceJsonObject(parsed)) showToast("Applied pasted JSON to all controls");
        else showToast("Invalid JSON structure", true);
      } catch (err) {
        showToast(`JSON error: ${err.message}`, true);
      }
    });
    const copyTaBtn = el.querySelector("#ap-btn-copy-ta");
    if (copyTaBtn && ta) copyTaBtn.addEventListener("click", () => {
      copyText(ta.value || JSON.stringify(exportAppearanceJsonObject(), null, 2), "Copied JSON payload to clipboard");
    });

    const lsSave = el.querySelector("#ap-btn-ls-save");
    if (lsSave) lsSave.addEventListener("click", () => {
      try {
        localStorage.setItem(LS_KEY, JSON.stringify(exportAppearanceJsonObject()));
        showToast("Saved Appearance Studio state to browser storage");
      } catch (_) {
        showToast("Unable to write localStorage", true);
      }
    });
    const lsLoad = el.querySelector("#ap-btn-ls-load");
    if (lsLoad) lsLoad.addEventListener("click", () => {
      try {
        const raw = localStorage.getItem(LS_KEY);
        if (!raw) { showToast("No saved Appearance Studio profile in browser", true); return; }
        if (importAppearanceJsonObject(JSON.parse(raw))) {
          showToast("Restored Appearance Studio profile from browser");
        }
      } catch (err) {
        showToast(`Restore failed: ${err.message}`, true);
      }
    });
  }

  function renderAppearanceTab() {
    const ap = getAp();
    // Initialize analytical 16x16 mask on first visit if still empty and not BareShaved
    if (!ap.pubicHair.customMaskActive && ap.pubicHair.shapePreset !== "BareShaved") {
      let sum = 0;
      for (let i = 0; i < MASK_LEN; ++i) sum += ap.pubicHair.customMask[i];
      if (sum === 0) stampPubicPresetToMask(ap.pubicHair.shapePreset, false, false);
    }
    if (!ui.mounted || ui.builtEdition !== ap.editionMode) {
      buildAppearanceTabDom();
    } else {
      syncAllInputsFromState();
      updateBodyMapSilhouette();
      schedulePubicDraw();
      scheduleScalpDraw();
      updateNailPreview();
      updateCliPreview();
    }
  }

  // =========================================================================
  // 9. Non-Intrusive Integration Hooks (switchTab, WebGL2 Uniforms, 3D Picking)
  // =========================================================================
  if (typeof switchTab === "function") {
    const origSwitchTab = switchTab;
    switchTab = function appearanceWrappedSwitchTab(t) {
      origSwitchTab(t);
      const apEl = document.getElementById("tab-appearance");
      if (apEl) apEl.style.display = (t === "appearance") ? "flex" : "none";
      if (t === "appearance") renderAppearanceTab();
    };
  }

  if (typeof evalViewerGenotypeSkin === "function") {
    const origEvalSkin = evalViewerGenotypeSkin;
    evalViewerGenotypeSkin = function appearanceWrappedEvalSkin(sexOverride = null) {
      const base = origEvalSkin(sexOverride);
      const ap = state.appearanceControls;
      if (!ap) return base;

      // Always forward active outfit mode in uDiseaseFace.w (0=Swimsuit, 1=Underwear, 2=Panties, 3=Denim, 4=Nude)
      const effOutfit = resolveEffectiveOutfit();
      const outfitCode = effOutfit ? effOutfit.code : 0;
      const baseDF = Array.isArray(base.diseaseFace) ? base.diseaseFace : [0, 0, 0, 0];
      const diseaseFaceOut = [baseDF[0], baseDF[1], baseDF[2], outfitCode];

      if (!ap.liveShaderSync || !ap.modified) {
        return { ...base, diseaseFace: diseaseFaceOut };
      }

      const sk = ap.skinDetails;
      const sc = ap.scalpHair;
      // Modulate skin chromophores, freckles, oiliness & elastosis cleanly
      const tanDelta = (sk.tanIntensity01 - 0.12) * 0.11;
      const effEum = clamp(base.pigment[0] + tanDelta, 0.014, 0.455);
      const freck = clamp(sk.freckleDensity01, 0.0, 1.0);
      const sebum = clamp(0.10 + sk.skinOilinessSheen01 * 0.78, 0.08, 0.90);
      const elast = clamp(base.surface[3] * sk.wrinkleDepthScale, 0.0, 1.0);

      // Modulate Marschner hair albedo, roughness, density & length from Scalp Hair controls
      const dyeB = clamp(sc.dyeBlend01, 0.0, 1.0);
      const bleach = clamp(sc.tipSunBleach01, 0.0, 1.0) * 0.22;
      const hr = clamp(base.hairColor[0] * (1.0 - dyeB) + (sc.dyeRgb[0] * sc.dyeRgb[0] * 0.52) * dyeB + bleach * 0.18, 0.01, 0.62);
      const hg = clamp(base.hairColor[1] * (1.0 - dyeB) + (sc.dyeRgb[1] * sc.dyeRgb[1] * 0.46) * dyeB + bleach * 0.14, 0.008, 0.54);
      const hb = clamp(base.hairColor[2] * (1.0 - dyeB) + (sc.dyeRgb[2] * sc.dyeRgb[2] * 0.38) * dyeB + bleach * 0.09, 0.005, 0.44);
      const curlIdx = Math.max(0, CURL_CLASSES.indexOf(sc.curlClass));
      const rough = clamp(0.22 + (curlIdx / 11.0) * 0.18 + sc.frizzFlyaways01 * 0.10, 0.18, 0.55);
      // Pack live scalp hair density (0..100) + length (0.5..58+ cm -> 0..100) into uHairParams.w
      const densInt = Math.round(clamp(sc.density01, 0.0, 1.0) * 100.0);
      const lenNorm = sc.lengthCm >= 56.0 ? 0.98 : clamp((sc.lengthCm - 0.5) / 55.5, 0.0, 0.93);
      const lenInt = Math.round(lenNorm * 100.0);
      const packedHairW = 100.5 + densInt + lenInt * 1000.0;

      return {
        ...base,
        pigment: [effEum, base.pigment[1], base.pigment[2], base.pigment[3]],
        surface: [freck, sebum, base.surface[2], elast],
        diseaseFace: diseaseFaceOut,
        hairColor: [hr, hg, hb, base.hairColor[3]],
        hairParams: [base.hairParams[0], base.hairParams[1], rough, packedHairW],
      };
    };
  }

  // Non-intrusive listeners for global HUD controls & 3D viewport click-to-zone sync
  const refreshIfActive = () => {
    if (state.activeTab === "appearance" && ui.mounted) {
      syncAllInputsFromState();
      updateBodyMapSilhouette();
      schedulePubicDraw();
      scheduleScalpDraw();
      updateCliPreview();
    }
  };
  const bindGlobal = (id, evName) => {
    const node = document.getElementById(id);
    if (node) node.addEventListener(evName, refreshIfActive);
  };
  bindGlobal("sex-toggle", "click");
  bindGlobal("sex-slider", "input");
  bindGlobal("age-slider", "input");
  bindGlobal("btn-skin", "click");
  const clothBtnGlobal = document.getElementById("btn-clothing");
  if (clothBtnGlobal) {
    clothBtnGlobal.addEventListener("click", () => {
      setTimeout(() => {
        const ap = getAp();
        if (!state.showClothing && !isCensored()) ap.outfitId = "nude";
        else if (state.showClothing && ap.outfitId === "nude") ap.outfitId = "white_swimsuit";
        refreshIfActive();
      }, 0);
    });
  }

  if (typeof canvas !== "undefined" && canvas) {
    window.addEventListener("mouseup", e => {
      if (state.activeTab !== "appearance" || e.button !== 0 || e.target !== canvas || state.rulerMode) return;
      const moved = Math.hypot(e.clientX - (state.lDownX || 0), e.clientY - (state.lDownY || 0));
      if (moved >= 5.0 || typeof pickMeshPoint3D !== "function") return;
      const hit = pickMeshPoint3D(e.clientX, e.clientY);
      if (hit && hit.part && hit.part.name) {
        const z = mapPickedPartToZone(hit.part.name);
        if (z) {
          selectZone(z, true, `3D Pick: ${hit.part.name}`);
        }
      }
    });
  }

  // Stamp default analytical pattern immediately so state.appearanceControls.pubicHair.customMask is ready at startup
  stampPubicPresetToMask(getAp().pubicHair.shapePreset, false, false);

  // Public API for console inspection, automated tests, and external extensions
  if (typeof window !== "undefined") {
    window.renderAppearanceTab = renderAppearanceTab;
    window.AppearanceStudio = {
      render: renderAppearanceTab,
      selectZone,
      applyPreset: applyCharacterAppearancePreset,
      stampPubicPreset: (presetId, applyDefaults = true) => {
        stampPubicPresetToMask(presetId, applyDefaults, true);
        syncAllInputsFromState();
        schedulePubicDraw();
        updateCliPreview();
      },
      setEditionMode: mode => {
        getAp().editionMode = (mode === "CENSORED") ? "CENSORED" : "FULL";
        if (getAp().editionMode === "CENSORED") {
          const curO = OUTFIT_MAP.get(getAp().outfitId);
          if (curO && curO.adultOnly) applyOutfitPreset("white_swimsuit", { silent: true });
        }
        if (ui.mounted) buildAppearanceTabDom();
      },
      setOutfit: (outfitId, opts) => applyOutfitPreset(outfitId, opts),
      getOutfits: () => OUTFIT_PRESETS.map(o => ({ ...o })),
      setAge: (ageYears, syncTraits = true) => setLiveAgeYears(ageYears, syncTraits),
      exportJsonObject: exportAppearanceJsonObject,
      importJsonObject: importAppearanceJsonObject,
      buildCliCommand: buildStudioRenderCli,
    };
  }
})();
