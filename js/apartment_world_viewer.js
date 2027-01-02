// SPDX-License-Identifier: AGPL-3.0-only
// Real-Time 3D WebGL2 Interactive Twin-Apartment World & Contextual Life-Action Module
// True 1:1 metric Twin Baunatal Apartments (Apt 3A + Apt 3B + Shared Treppenhaus Stairwell,
// 1.0 unit == 1.0 m), 2D collision clamping across Wanddurchbruch & two front doors,
// 15 smart-object life/self-care actions, quick cutaway camera presets, ICS uroflowmetry,
// Bristol 1-7 evacuation, Autonomous AI ([F9]) / Manual WASD & live physiology HUD.
(function () {
  "use strict";

  const DEG2RAD = Math.PI / 180.0;
  const APT_HALF_X = 5.0, APT_HALF_Z = 3.75, APT_WALL_H = 2.80, APT_WALL_T = 0.12;
  const TWIN_EAST_X = 12.20, STAIR_MIN_X = 2.35, STAIR_MAX_X = 7.65, STAIR_LAND_MAX_Z = 5.54;
  const DEFAULT_CHAR_RADIUS = 0.24, INTERACT_RANGE_M = 1.15;

  const clamp = (v, lo, hi) => (v < lo ? lo : (v > hi ? hi : v));
  const lerp = (a, b, t) => a + (b - a) * t;
  const finiteOr = (v, fb) => (Number.isFinite(v) ? v : (fb || 0.0));

  function m4Mul(a, b) {
    const o = new Float32Array(16);
    for (let c = 0; c < 4; ++c) for (let r = 0; r < 4; ++r)
      o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
    return o;
  }

  function m4Invert(m) {
    const o = new Float32Array(16);
    const a00 = m[0], a01 = m[1], a02 = m[2], a03 = m[3], a10 = m[4], a11 = m[5], a12 = m[6], a13 = m[7];
    const a20 = m[8], a21 = m[9], a22 = m[10], a23 = m[11], a30 = m[12], a31 = m[13], a32 = m[14], a33 = m[15];
    const b00 = a00 * a11 - a01 * a10, b01 = a00 * a12 - a02 * a10, b02 = a00 * a13 - a03 * a10, b03 = a01 * a12 - a02 * a11;
    const b04 = a01 * a13 - a03 * a11, b05 = a02 * a13 - a03 * a12, b06 = a20 * a31 - a21 * a30, b07 = a20 * a32 - a22 * a30;
    const b08 = a20 * a33 - a23 * a30, b09 = a21 * a32 - a22 * a31, b10 = a21 * a33 - a23 * a31, b11 = a22 * a33 - a23 * a32;
    let det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
    if (Math.abs(det) < 1e-12) return null;
    det = 1.0 / det;
    o[0] = (a11 * b11 - a12 * b10 + a13 * b09) * det; o[1] = (a02 * b10 - a01 * b11 - a03 * b09) * det;
    o[2] = (a31 * b05 - a32 * b04 + a33 * b03) * det; o[3] = (a22 * b04 - a21 * b05 - a23 * b03) * det;
    o[4] = (a12 * b08 - a10 * b11 - a13 * b07) * det; o[5] = (a00 * b11 - a02 * b08 + a03 * b07) * det;
    o[6] = (a32 * b02 - a30 * b05 - a33 * b01) * det; o[7] = (a20 * b05 - a22 * b02 + a23 * b01) * det;
    o[8] = (a10 * b10 - a11 * b08 + a13 * b06) * det; o[9] = (a01 * b08 - a00 * b10 - a03 * b06) * det;
    o[10] = (a30 * b04 - a31 * b02 + a33 * b00) * det; o[11] = (a21 * b02 - a20 * b04 - a23 * b00) * det;
    o[12] = (a11 * b07 - a10 * b09 - a12 * b06) * det; o[13] = (a00 * b09 - a01 * b07 + a02 * b06) * det;
    o[14] = (a31 * b01 - a30 * b03 - a32 * b00) * det; o[15] = (a20 * b03 - a21 * b01 + a22 * b00) * det;
    return o;
  }

  function rayHitAabb(orig, dir, box) {
    let tmin = 0.001, tmax = 100.0;
    const mn = [box.minX, box.minY, box.minZ], mx = [box.maxX, box.maxY, box.maxZ];
    for (let i = 0; i < 3; ++i) {
      if (Math.abs(dir[i]) < 1e-7) { if (orig[i] < mn[i] || orig[i] > mx[i]) return -1; }
      else {
        const inv = 1.0 / dir[i];
        let t1 = (mn[i] - orig[i]) * inv, t2 = (mx[i] - orig[i]) * inv;
        if (t1 > t2) { const tmp = t1; t1 = t2; t2 = tmp; }
        if (t1 > tmin) tmin = t1;
        if (t2 < tmax) tmax = t2;
        if (tmin > tmax) return -1;
      }
    }
    return tmin;
  }

  // ============================================================================
  // 1. 1:1 Metric Twin Floorplan (Apt 3A + Apt 3B + Shared Stairwell), Colliders & Smart Objects
  // ============================================================================
  const ROOM_META = {
    living:      { id: "living",      label: "Apt 3A: Living Studio" },
    kitchenette: { id: "kitchenette", label: "Apt 3A: Kitchenette" },
    bedroom:     { id: "bedroom",     label: "Apt 3A: Bedroom" },
    bathroom:    { id: "bathroom",    label: "Apt 3A: Bath / Foyer" },
    twin_study:  { id: "twin_study",  label: "Apt 3B: Twin Study" },
    twin_suite:  { id: "twin_suite",  label: "Apt 3B: North Suite" },
    stairwell:   { id: "stairwell",   label: "Stairwell 3A / 3B" },
  };

  function getRoomAt(x, z) {
    const px = finiteOr(x, 0.0), pz = finiteOr(z, 0.0);
    if (pz > 3.75) return "stairwell";
    if (px >= 5.03) return (pz < -0.75) ? "twin_suite" : "twin_study";
    if (px >= 0.50 && pz >= 0.25) return "bathroom";
    if (px >= 0.50 && pz < 0.25) return "bedroom";
    if (px < 0.50 && pz < -0.60) return "kitchenette";
    return "living";
  }

  const WALL_COLLIDERS = [
    // Apt 3A interior partitions
    { id: "wall_spine_n",    minX: 0.44, maxX: 0.56, minZ: -3.75, maxZ: -1.90 },
    { id: "wall_spine_m",    minX: 0.44, maxX: 0.56, minZ: -0.65, maxZ: 1.80 },
    { id: "wall_spine_s",    minX: 0.44, maxX: 0.56, minZ: 2.95,  maxZ: 3.75 },
    { id: "wall_bed_bath",   minX: 0.50, maxX: 4.90, minZ: 0.19,  maxZ: 0.31 },
    // Thickened 26 cm structural party wall (x = 4.90..5.16), open at Wanddurchbruch (z = 1.80..3.40)
    { id: "wall_party_n",    minX: 4.90, maxX: 5.16, minZ: -3.75, maxZ: 1.80 },
    { id: "wall_party_s",    minX: 4.90, maxX: 5.16, minZ: 3.40,  maxZ: 3.75 },
    // South stairwell entry facade (z = 3.75), open at Front Door 3A (3.05..4.05) & Front Door 3B (5.95..6.95)
    { id: "wall_south_w",    minX: -5.00, maxX: 3.05,  minZ: 3.69, maxZ: 3.81 },
    { id: "wall_south_mid",  minX: 4.05,  maxX: 5.95,  minZ: 3.69, maxZ: 3.81 },
    { id: "wall_south_e",    minX: 6.95,  maxX: 12.20, minZ: 3.69, maxZ: 3.81 },
    // Shared Stairwell (Treppenhaus) perimeter & exterior south void guards
    { id: "south_outside_w", minX: -5.00, maxX: 2.35,  minZ: 3.75, maxZ: 6.95 },
    { id: "south_outside_e", minX: 7.65,  maxX: 12.20, minZ: 3.75, maxZ: 6.95 },
    { id: "wall_stair_w",    minX: 2.29,  maxX: 2.41,  minZ: 3.75, maxZ: 6.95 },
    { id: "wall_stair_e",    minX: 7.59,  maxX: 7.71,  minZ: 3.75, maxZ: 6.95 },
    { id: "wall_stair_drop", minX: 2.35,  maxX: 7.65,  minZ: 5.56, maxZ: 6.95 },
    // Apt 3B Lichthof courtyard void & Twin Study / North Suite partition (doorway x = 7.90..8.85)
    { id: "lichthof_void",   minX: 5.16,  maxX: 7.60,  minZ: -3.75, maxZ: -0.69 },
    { id: "wall_twin_p_w",   minX: 7.60,  maxX: 7.90,  minZ: -0.81, maxZ: -0.69 },
    { id: "wall_twin_p_e",   minX: 8.85,  maxX: 12.20, minZ: -0.81, maxZ: -0.69 },
  ];

  const FURNITURE_COLLIDERS = [
    { id: "counter",         minX: -4.90, maxX: -1.42, minZ: -3.69, maxZ: -2.94 },
    { id: "fridge",          minX: -1.28, maxX: -0.40, minZ: -3.69, maxZ: -2.88 },
    { id: "sofa",            minX: -4.90, maxX: -3.84, minZ: 0.35,  maxZ: 2.45 },
    { id: "coffee_table",    minX: -3.28, maxX: -2.66, minZ: 0.84,  maxZ: 1.96 },
    { id: "media_console",   minX: -2.18, maxX: -1.84, minZ: 0.76,  maxZ: 2.04 },
    { id: "desk",            minX: -4.90, maxX: -4.06, minZ: -1.75, maxZ: -0.45 },
    { id: "desk_chair",      minX: -3.98, maxX: -3.44, minZ: -1.35, maxZ: -0.85 },
    { id: "gym_ball",        minX: -1.65, maxX: -0.99, minZ: 1.22,  maxZ: 1.88 },
    { id: "pullup_post_l",   minX: -2.46, maxX: -2.26, minZ: 2.86,  maxZ: 3.54 },
    { id: "pullup_post_r",   minX: -1.34, maxX: -1.14, minZ: 2.86,  maxZ: 3.54 },
    { id: "plant",           minX: -4.84, maxX: -4.26, minZ: 2.96,  maxZ: 3.54 },
    { id: "bed",             minX: 2.84,  maxX: 4.90,  minZ: -2.88, maxZ: -1.22 },
    { id: "nightstand_n",    minX: 4.36,  maxX: 4.90,  minZ: -3.46, maxZ: -2.92 },
    { id: "nightstand_s",    minX: 4.36,  maxX: 4.90,  minZ: -1.18, maxZ: -0.64 },
    { id: "wardrobe",        minX: 0.66,  maxX: 2.08,  minZ: -3.69, maxZ: -2.96 },
    { id: "hamper",          minX: 0.82,  maxX: 1.34,  minZ: -0.48, maxZ: 0.04 },
    { id: "vanity_sink",     minX: 0.72,  maxX: 1.78,  minZ: 0.31,  maxZ: 0.88 },
    { id: "toilet",          minX: 2.24,  maxX: 2.74,  minZ: 0.31,  maxZ: 0.98 },
    { id: "shower_glass_w",  minX: 3.64,  maxX: 3.74,  minZ: 0.31,  maxZ: 1.64 },
    { id: "shower_glass_s",  minX: 4.28,  maxX: 4.90,  minZ: 1.58,  maxZ: 1.68 },
    // Foyers 3A/3B, Stairwell Mailboxes & Twin Apt 3B Furnishings
    { id: "foyer_screen_3a", minX: 2.84,  maxX: 3.60,  minZ: 1.64,  maxZ: 1.74 },
    { id: "foyer_bench_3a",  minX: 2.42,  maxX: 2.98,  minZ: 3.34,  maxZ: 3.66 },
    { id: "foyer_bench_3b",  minX: 5.22,  maxX: 5.84,  minZ: 3.34,  maxZ: 3.66 },
    { id: "stair_mailboxes", minX: 2.41,  maxX: 2.58,  minZ: 4.26,  maxZ: 5.44 },
    { id: "twin_workbench",  minX: 7.40,  maxX: 9.60,  minZ: 1.55,  maxZ: 2.35 },
    { id: "twin_bookcase",   minX: 9.40,  maxX: 11.75, minZ: -0.66, maxZ: -0.22 },
    { id: "twin_armchair",   minX: 10.62, maxX: 11.48, minZ: 2.50,  maxZ: 3.30 },
    { id: "twin_daybed",     minX: 10.65, maxX: 11.96, minZ: -3.38, maxZ: -1.46 },
    { id: "twin_side_table", minX: 8.20,  maxX: 8.95,  minZ: -3.56, maxZ: -3.02 },
  ];

  const mkObj = (id, name, room, x, z, standX, standZ, seatX, seatZ, seatY, yawDeg, radius, seatable, pb) => ({
    id, name, room, x, z, standX, standZ, seatX, seatZ, seatY, yawDeg, radius, seatable,
    pickBox: { minX: pb[0], maxX: pb[1], minY: pb[2], maxY: pb[3], minZ: pb[4], maxZ: pb[5] },
  });

  const SMART_OBJECTS = [
    mkObj("toilet",       "Ceramic Toilet", "bathroom",    2.48,  0.72,  2.48,  1.30,  2.48,  0.74, 0.42,    0, 1.15, true,  [2.18, 2.78, 0.00, 0.90, 0.31, 1.02]),
    mkObj("bidet",        "Handheld Bidet", "bathroom",    2.94,  0.54,  2.88,  1.24,  2.48,  0.74, 0.42,    0, 1.15, false, [2.80, 3.10, 0.35, 0.90, 0.34, 0.72]),
    mkObj("brush_teeth",  "Brush Teeth",    "bathroom",    1.56,  0.58,  1.45,  1.26,  1.45,  1.26, 0.00,  180, 1.15, false, [1.44, 1.72, 0.84, 1.15, 0.42, 0.72]),
    mkObj("vanity_sink",  "Vanity Sink",    "bathroom",    1.15,  0.58,  1.15,  1.26,  1.15,  1.26, 0.00,  180, 1.15, false, [0.72, 1.44, 0.00, 1.78, 0.31, 0.88]),
    mkObj("shower",       "Walk-In Shower", "bathroom",    4.28,  0.98,  4.28,  0.98,  4.28,  0.98, 0.04,  180, 1.35, false, [3.66, 4.92, 0.00, 2.30, 0.32, 1.66]),
    mkObj("towel",        "Bath Towel",     "bathroom",    0.62,  1.24,  1.06,  1.26,  1.06,  1.26, 0.00,  -90, 1.15, false, [0.54, 0.76, 0.78, 1.60, 0.94, 1.54]),
    mkObj("water_glass",  "Glass of Water", "kitchenette",-1.95, -3.14, -1.95, -2.56, -1.95, -2.56, 0.00,  180, 1.15, false, [-2.12,-1.78, 0.88, 1.18,-3.30,-2.98]),
    mkObj("food_plate",   "Kitchen Meal",   "kitchenette",-2.55, -3.14, -2.55, -2.56, -2.55, -2.56, 0.00,  180, 1.15, false, [-2.78,-2.32, 0.88, 1.06,-3.36,-2.92]),
    mkObj("bed",          "Bedroom Bed",    "bedroom",     3.86, -2.05,  2.42, -2.05,  3.86, -2.05, 0.52,  -90, 1.65, true,  [2.84, 4.90, 0.00, 1.05,-2.88,-1.22]),
    mkObj("yoga_mat",     "Crash Mat",      "living",     -0.35,  1.85, -0.35,  1.85, -0.35,  1.85, 0.052,   0, 1.25, true,  [-0.88, 0.18, 0.00, 0.18, 0.92, 2.78]),
    mkObj("pullup_bar",   "Pull-Up Bar",    "living",     -1.80,  3.20, -1.80,  3.16, -1.80,  3.16, 0.34,  180, 1.25, true,  [-2.46,-1.14, 0.00, 2.30, 2.86, 3.54]),
    mkObj("gym_ball",     "65cm Gym Ball",  "living",     -1.32,  1.55, -1.32,  0.88, -1.32,  1.55, 0.54,    0, 1.20, true,  [-1.67,-0.97, 0.00, 0.72, 1.20, 1.90]),
    mkObj("ballet_barre", "Ballet Barre",   "living",      0.24,  0.88, -0.22,  0.88, -0.22,  0.88, 0.00,   90, 1.15, true,  [0.14, 0.44, 0.85, 1.25, 0.18, 1.58]),
    mkObj("sofa",         "Living Sofa",    "living",     -4.35,  1.40, -3.54,  1.40, -4.22,  1.40, 0.44,   90, 1.30, true,  [-4.90,-3.82, 0.00, 0.92, 0.32, 2.48]),
    mkObj("desk_chair",   "Studio Desk",    "living",     -3.70, -1.10, -3.04, -1.10, -3.72, -1.10, 0.45,  -90, 1.15, true,  [-4.90,-3.42, 0.00, 1.10,-1.76,-0.44]),
  ];
  const SMART_OBJ_MAP = new Map(SMART_OBJECTS.map((o) => [o.id, o]));

  // ============================================================================
  // 2. Live Physiology, Life Actions & Autonomous AI Director
  // ============================================================================
  const BRISTOL_PROFILES = [
    null,
    { scale: 1, name: "Type 1: Hard separate lumps",  minStrain: 0.58, rateMlS: 7.5,  color: [0.27, 0.17, 0.09, 1.0], pellet: true },
    { scale: 2, name: "Type 2: Lumpy sausage",        minStrain: 0.46, rateMlS: 10.5, color: [0.31, 0.20, 0.10, 1.0], pellet: false },
    { scale: 3, name: "Type 3: Cracked sausage",      minStrain: 0.34, rateMlS: 14.0, color: [0.36, 0.23, 0.11, 1.0], pellet: false },
    { scale: 4, name: "Type 4: Smooth soft sausage",  minStrain: 0.22, rateMlS: 18.0, color: [0.40, 0.26, 0.12, 1.0], pellet: false },
    { scale: 5, name: "Type 5: Soft clear-cut blobs", minStrain: 0.16, rateMlS: 23.0, color: [0.44, 0.30, 0.14, 1.0], pellet: false },
    { scale: 6, name: "Type 6: Mushy ragged pieces",  minStrain: 0.10, rateMlS: 30.0, color: [0.48, 0.34, 0.15, 0.92], pellet: false },
    { scale: 7, name: "Type 7: Liquid consistency",   minStrain: 0.05, rateMlS: 42.0, color: [0.50, 0.37, 0.16, 0.80], pellet: false },
  ];

  function createInitialState() {
    return {
      enabled: false, cutawayWalls: true, autonomousAI: false, aiGoal: null, aiWorkoutIdx: 0,
      simTime: 0, simClockMin: 540, charX: 0, charZ: 0, charYawDeg: 0, room: "living", prevSexMode: null,
      hydration: 0.74, stomachWaterMl: 60, bladderMl: 240, bladderCapacityMl: 500, bladderUrge: 0.36,
      urineOsmolarityMosm: 440, rectalStoolMl: 180, bowelUrge: 0.45, bristolScale: 4,
      skinWetness: 0, skinSebum: 0.38, oralHygiene: 0.62, perinealClean: 0.78, fatigue: 0.28,
      glassWaterMl: 300, glassMaxMl: 350, showerOn: false, seatedObject: null, activeAction: null,
      actionTimer: 0, drinkProgress: 0, drinkTargetTransferMl: 0, dryProgress: 0, brushProgress: 0, bidetProgress: 0, washProgress: 0,
      strainUrinate: false, strainDefecate: false, strainKeyHeld: false, valsalvaStrain01: 0,
      urineFlowMlPerSec: 0, stoolFlowMlPerSec: 0, stoolAccumForPieceMl: 0,
      toiletBowlState: {
        waterLevel01: 1, urineMl: 0, stoolMl: 0, stoolBristol: 4, tintRgba: [0.56, 0.84, 0.96, 0.72],
        ripple01: 0, flushing: false, flushProgress01: 0, lidOpen01: 1, stoolPieces: [],
      },
      urineParticles: [], showerParticles: [], bidetParticles: [],
      statusMessage: "Walk with WASD, press [E] or click objects, or [F9] for Autonomous AI.",
    };
  }

  let apt = createInitialState();

  function computeUrineTint(osm) {
    const u = clamp((osm - 180.0) / 860.0, 0, 1);
    return [lerp(0.95, 0.82, u), lerp(0.93, 0.56, u), lerp(0.62, 0.09, u), lerp(0.55, 0.86, u)];
  }

  function refreshDerivedPhysiology() {
    apt.hydration = clamp(finiteOr(apt.hydration, 0.7), 0.10, 1.0);
    apt.stomachWaterMl = clamp(finiteOr(apt.stomachWaterMl, 0), 0, 1200);
    apt.bladderMl = clamp(finiteOr(apt.bladderMl, 0), 0, 620);
    apt.rectalStoolMl = clamp(finiteOr(apt.rectalStoolMl, 0), 0, 450);
    apt.bristolScale = clamp(Math.round(finiteOr(apt.bristolScale, 4)), 1, 7);
    apt.skinWetness = clamp(finiteOr(apt.skinWetness, 0), 0, 1);
    apt.skinSebum = clamp(finiteOr(apt.skinSebum, 0.2), 0.02, 1);
    apt.oralHygiene = clamp(finiteOr(apt.oralHygiene, 0.7), 0.05, 1);
    apt.perinealClean = clamp(finiteOr(apt.perinealClean, 0.8), 0.10, 1);
    apt.fatigue = clamp(finiteOr(apt.fatigue, 0.2), 0, 1);
    apt.glassWaterMl = clamp(finiteOr(apt.glassWaterMl, 0), 0, apt.glassMaxMl);

    const bf = apt.bladderMl / apt.bladderCapacityMl;
    apt.bladderUrge = clamp(bf < 0.24 ? bf * 0.45 : (0.108 + Math.pow((bf - 0.24) / 0.76, 1.25) * 0.892), 0, 1);
    apt.urineOsmolarityMosm = clamp(lerp(980, 220, apt.hydration), 120, 1150);
    apt.bowelUrge = clamp((apt.rectalStoolMl / 260) * (apt.bristolScale >= 6 ? 1.25 : 1), 0, 1);

    const bowl = apt.toiletBowlState, bProf = BRISTOL_PROFILES[apt.bristolScale] || BRISTOL_PROFILES[4];
    const uTint = computeUrineTint(apt.urineOsmolarityMosm);
    const uMix = clamp(bowl.urineMl / 240, 0, 0.85), sMix = clamp((bowl.stoolMl / 180) * (bowl.stoolBristol >= 6 ? 1 : 0.42), 0, 0.88);
    bowl.tintRgba = [
      lerp(lerp(0.56, uTint[0], uMix), bProf.color[0], sMix),
      lerp(lerp(0.84, uTint[1], uMix), bProf.color[1], sMix),
      lerp(lerp(0.96, uTint[2], uMix), bProf.color[2], sMix),
      clamp(0.70 + 0.22 * Math.max(uMix, sMix), 0.65, 0.94),
    ];
    apt.room = getRoomAt(apt.charX, apt.charZ);
  }

  function advanceMetabolicMinutes(minutes) {
    const mins = clamp(finiteOr(minutes, 0), 0, 240);
    if (mins <= 0) return;
    apt.simClockMin = (apt.simClockMin + mins) % 1440;
    const absMl = apt.stomachWaterMl * (1 - Math.exp(-(Math.LN2 / 20) * mins));
    apt.stomachWaterMl = Math.max(0, apt.stomachWaterMl - absMl);
    apt.hydration = clamp(apt.hydration + absMl / 1450 - mins * 0.00075, 0.12, 1);
    apt.bladderMl = clamp(apt.bladderMl + (0.85 + Math.max(0, apt.hydration - 0.50) * 3.8) * mins + absMl * 0.62, 0, 580);
    apt.rectalStoolMl = clamp(apt.rectalStoolMl + mins * 0.28, 0, 420);
    apt.skinSebum = clamp(apt.skinSebum + mins * 0.0012, 0.02, 1);
    apt.oralHygiene = clamp(apt.oralHygiene - mins * 0.0009, 0.10, 1);
    apt.skinWetness = clamp(apt.skinWetness - mins * 0.06, 0, 1);
    const fDelta = apt.seatedObject === "bed" ? -0.009 : (apt.seatedObject === "sofa" ? -0.003 : 0.0014);
    apt.fatigue = clamp(apt.fatigue + mins * fDelta, 0, 1);
    refreshDerivedPhysiology();
  }

  function resolveWalkPosition(x, z, radius) {
    let px = finiteOr(x, 0), pz = finiteOr(z, 0), collided = false;
    const r = clamp(finiteOr(radius, DEFAULT_CHAR_RADIUS), 0.08, 0.60);
    const mnX = -APT_HALF_X + APT_WALL_T * 0.5 + r, mxX = TWIN_EAST_X - APT_WALL_T * 0.5 - r;
    const mnZ = -APT_HALF_Z + APT_WALL_T * 0.5 + r, mxZ = STAIR_LAND_MAX_Z - r;
    if (px < mnX || px > mxX || pz < mnZ || pz > mxZ) { px = clamp(px, mnX, mxX); pz = clamp(pz, mnZ, mxZ); collided = true; }

    for (let iter = 0; iter < 3; ++iter) {
      for (const list of [WALL_COLLIDERS, FURNITURE_COLLIDERS]) {
        for (let i = 0; i < list.length; ++i) {
          const b = list[i];
          if (apt.seatedObject && b.id === apt.seatedObject) continue;
          const dx = px - clamp(px, b.minX, b.maxX), dz = pz - clamp(pz, b.minZ, b.maxZ), d2 = dx * dx + dz * dz;
          if (d2 < r * r) {
            collided = true;
            if (d2 > 1e-10) { const d = Math.sqrt(d2), p = (r - d) + 1e-4; px += (dx / d) * p; pz += (dz / d) * p; }
            else {
              const dL = Math.abs(px - b.minX), dR = Math.abs(b.maxX - px), dN = Math.abs(pz - b.minZ), dS = Math.abs(b.maxZ - pz);
              const m = Math.min(dL, dR, dN, dS);
              if (m === dL) px = b.minX - r - 1e-4; else if (m === dR) px = b.maxX + r + 1e-4;
              else if (m === dN) pz = b.minZ - r - 1e-4; else pz = b.maxZ + r + 1e-4;
            }
          }
        }
      }
      px = clamp(px, mnX, mxX); pz = clamp(pz, mnZ, mxZ);
    }
    const room = getRoomAt(px, pz);
    return { x: px, z: pz, collided, room, roomLabel: ROOM_META[room] ? ROOM_META[room].label : room };
  }

  function formatObjectPrompt(obj) {
    if (!obj) return "";
    if (apt.seatedObject === obj.id) {
      return obj.id === "toilet" ? "[E] Stand Up | [H] Strain | [F] Flush" : "[E] Step Off " + obj.name;
    }
    const b = apt.toiletBowlState;
    const map = {
      toilet:       (b.urineMl > 5 || b.stoolMl > 5) ? "[E] Sit on Toilet | [F] Flush" : "[E] Sit on Toilet",
      bidet:        "[E] Intimate Wash / Bidet",
      brush_teeth:  "[E] Brush Teeth (" + Math.round(apt.oralHygiene * 100) + "% clean)",
      vanity_sink:  "[E] Wash Hands & Face",
      shower:       apt.showerOn ? "[E] Turn Off Shower" : "[E] Turn On Shower",
      towel:        "[E] Dry with Towel (" + Math.round(apt.skinWetness * 100) + "% wet)",
      water_glass:  apt.glassWaterMl >= 20 ? "[E] Drink Water (" + Math.round(apt.glassWaterMl) + " mL)" : "[E] Refill Water Glass (300 mL)",
      food_plate:   "[E] Eat Kitchen Meal",
      bed:          "[E] Lie on Bed (2.0x1.6 m)",
      yoga_mat:     "[E] Yoga Mat Split",
      pullup_bar:   "[E] Do Pull-Ups",
      gym_ball:     "[E] 65cm Gym Ball Stretch",
      ballet_barre: "[E] Ballet Barre Stretch",
      sofa:         "[E] Sit on Sofa",
      desk_chair:   "[E] Sit at Desk",
    };
    return map[obj.id] || ("[E] Use " + obj.name);
  }

  function getNearestObject(x, z) {
    const px = (typeof x === "number" && Number.isFinite(x)) ? x : apt.charX;
    const pz = (typeof z === "number" && Number.isFinite(z)) ? z : apt.charZ;
    let best = null, bestD = Infinity;
    for (let i = 0; i < SMART_OBJECTS.length; ++i) {
      const o = SMART_OBJECTS[i], d = Math.hypot(px - o.x, pz - o.z);
      if (d < bestD) { bestD = d; best = o; }
    }
    if (!best) return null;
    const effR = Math.max(INTERACT_RANGE_M, best.radius || INTERACT_RANGE_M);
    return { id: best.id, name: best.name, room: best.room, dist: bestD, inRange: bestD <= effR || apt.seatedObject === best.id, prompt: formatObjectPrompt(best), x: best.x, z: best.z };
  }

  function syncControllerTransform(x, z, yawDeg) {
    apt.charX = finiteOr(x, apt.charX); apt.charZ = finiteOr(z, apt.charZ);
    apt.charYawDeg = finiteOr(yawDeg, apt.charYawDeg); apt.room = getRoomAt(apt.charX, apt.charZ);
    if (typeof window !== "undefined" && window.bsRealtimeActionController) {
      window.bsRealtimeActionController.worldX = apt.charX;
      window.bsRealtimeActionController.worldZ = apt.charZ;
      window.bsRealtimeActionController.worldYawDeg = apt.charYawDeg;
    }
  }

  function standUp() {
    if (!apt.seatedObject) return false;
    const prev = SMART_OBJ_MAP.get(apt.seatedObject);
    apt.seatedObject = null; apt.activeAction = null;
    apt.strainUrinate = apt.strainDefecate = apt.strainKeyHeld = false;
    apt.valsalvaStrain01 = apt.urineFlowMlPerSec = apt.stoolFlowMlPerSec = 0;
    if (prev) {
      const res = resolveWalkPosition(prev.standX, prev.standZ, DEFAULT_CHAR_RADIUS);
      syncControllerTransform(res.x, res.z, prev.yawDeg);
      apt.statusMessage = "Stepped away from " + prev.name + ".";
    }
    return true;
  }

  function flushToilet() {
    const b = apt.toiletBowlState;
    if (b.flushing) return false;
    b.flushing = true; b.flushProgress01 = 0; b.ripple01 = 1;
    apt.statusMessage = "Flushing toilet vortex...";
    return true;
  }

  function refillWaterGlass() {
    const obj = SMART_OBJ_MAP.get("water_glass");
    if (obj) syncControllerTransform(obj.standX, obj.standZ, obj.yawDeg);
    apt.glassWaterMl = 300; apt.activeAction = "refill_water"; apt.actionTimer = 0.7;
    apt.statusMessage = "Refilled glass to 300 mL.";
    refreshDerivedPhysiology();
    syncHudDom(true);
    return true;
  }

  function setStrain(mode, active) {
    const on = Boolean(active);
    if (apt.seatedObject !== "toilet" && on) triggerContextAction("toilet");
    if (mode === "urinate") { apt.strainUrinate = on; if (on) apt.strainDefecate = false; }
    else if (mode === "defecate") { apt.strainDefecate = on; if (on) apt.strainUrinate = false; }
    else if (mode === "both" || mode === "auto") apt.strainKeyHeld = on;
    else { apt.strainUrinate = apt.strainDefecate = apt.strainKeyHeld = false; }
    return true;
  }

  function setBristolScale(val) {
    apt.bristolScale = clamp(Math.round(finiteOr(val, 4)), 1, 7);
    refreshDerivedPhysiology();
    return apt.bristolScale;
  }

  function setAutonomousAI(forceOn) {
    apt.autonomousAI = (typeof forceOn === "boolean") ? forceOn : !apt.autonomousAI;
    apt.aiGoal = null;
    apt.statusMessage = apt.autonomousAI ? "Autonomous AI active ([F9] or WASD for manual)." : "Manual WASD control active ([F9] for AI).";
    syncHudDom(true);
    return apt.autonomousAI;
  }

  const SEAT_ACTIONS = {
    toilet:       ["toilet_seated",    "Seated on Toilet. Hold [H] / Strain, Bidet wash, or [F] Flush."],
    bed:          ["sleeping",         "Sleeping on 2.0x1.6 m bed (recovering fatigue)."],
    yoga_mat:     ["yoga_split",       "Yoga Mat Split stretch active."],
    pullup_bar:   ["pullups",          "Gymnastics Pull-Ups on studio bar."],
    gym_ball:     ["gym_ball_stretch", "65 cm Gym Ball balance & core stretch."],
    ballet_barre: ["ballet_barre",     "Ballet Barre stretch at studio mirror."],
    sofa:         ["sitting_sofa",     "Relaxing on living sofa."],
    desk_chair:   ["sitting_desk",     "Seated at studio laptop desk."],
  };

  function triggerContextAction(forcedObjectId) {
    let obj = forcedObjectId && SMART_OBJ_MAP.has(forcedObjectId) ? SMART_OBJ_MAP.get(forcedObjectId) : null;
    if (!obj) {
      if (apt.seatedObject) { standUp(); return { ok: true, objectId: null, action: "stand_up", message: apt.statusMessage }; }
      const near = getNearestObject(apt.charX, apt.charZ);
      if (near && near.inRange) obj = SMART_OBJ_MAP.get(near.id);
    }
    if (!obj) { apt.statusMessage = "Move closer to an object (< 1.15 m) or click one."; return { ok: false, objectId: null, action: "none", message: apt.statusMessage }; }
    if (apt.seatedObject === obj.id && obj.id !== "bidet") { standUp(); return { ok: true, objectId: obj.id, action: "stand_up", message: apt.statusMessage }; }
    if (apt.seatedObject && apt.seatedObject !== obj.id && !(apt.seatedObject === "toilet" && obj.id === "bidet")) {
      apt.seatedObject = null; apt.strainUrinate = apt.strainDefecate = apt.strainKeyHeld = false;
    }

    if (SEAT_ACTIONS[obj.id]) {
      apt.seatedObject = obj.id; apt.activeAction = SEAT_ACTIONS[obj.id][0]; apt.statusMessage = SEAT_ACTIONS[obj.id][1];
      if (obj.id === "toilet") apt.toiletBowlState.lidOpen01 = 1;
      syncControllerTransform(obj.seatX, obj.seatZ, obj.yawDeg);
    } else if (obj.id === "bidet") {
      if (apt.seatedObject !== "toilet") { apt.seatedObject = "toilet"; syncControllerTransform(obj.seatX, obj.seatZ, obj.yawDeg); }
      apt.activeAction = "bidet_wash"; apt.bidetProgress = 0.001; apt.statusMessage = "Intimate Wash / Bidet rinsing warm water...";
    } else if (obj.id === "brush_teeth") {
      syncControllerTransform(obj.standX, obj.standZ, obj.yawDeg);
      apt.activeAction = "brushing_teeth"; apt.brushProgress = 0.001; apt.statusMessage = "Brushing teeth at vanity sink...";
    } else if (obj.id === "vanity_sink") {
      syncControllerTransform(obj.standX, obj.standZ, obj.yawDeg);
      apt.activeAction = "washing"; apt.washProgress = 0.001;
      apt.skinSebum = clamp(apt.skinSebum - 0.08, 0.04, 1); apt.skinWetness = clamp(apt.skinWetness + 0.12, 0, 1);
      apt.statusMessage = "Washed hands and face at vanity sink.";
    } else if (obj.id === "water_glass") {
      syncControllerTransform(obj.standX, obj.standZ, obj.yawDeg);
      if (apt.glassWaterMl < 20) { apt.glassWaterMl = 300; apt.activeAction = "refill_water"; apt.actionTimer = 0.7; apt.statusMessage = "Refilled glass to 300 mL."; }
      else { const sip = Math.min(apt.glassWaterMl, 180); apt.activeAction = "drinking"; apt.drinkProgress = 0.001; apt.drinkTargetTransferMl = sip; apt.statusMessage = "Drinking " + Math.round(sip) + " mL fresh water..."; }
    } else if (obj.id === "food_plate") {
      syncControllerTransform(obj.standX, obj.standZ, obj.yawDeg);
      apt.activeAction = "eating"; apt.actionTimer = 1.8; apt.fatigue = clamp(apt.fatigue - 0.06, 0, 1);
      apt.rectalStoolMl = clamp(apt.rectalStoolMl + 35, 0, 420); apt.oralHygiene = clamp(apt.oralHygiene - 0.10, 0.10, 1);
      apt.statusMessage = "Ate kitchenette meal (+energy, +GI fill).";
    } else if (obj.id === "shower") {
      apt.showerOn = !apt.showerOn; syncControllerTransform(obj.standX, obj.standZ, obj.yawDeg);
      apt.activeAction = apt.showerOn ? "showering" : null;
      apt.statusMessage = apt.showerOn ? "Shower ON: warm rain rinsing skin & sebum." : "Shower turned OFF.";
    } else if (obj.id === "towel") {
      syncControllerTransform(obj.standX, obj.standZ, obj.yawDeg);
      apt.activeAction = "drying"; apt.dryProgress = 0.001; apt.statusMessage = "Drying skin with bath towel...";
    }
    refreshDerivedPhysiology();
    return { ok: true, objectId: obj.id, action: apt.activeAction, message: apt.statusMessage };
  }

  function buildRoomWaypoints(fx, fz, obj) {
    const rF = getRoomAt(fx, fz), rT = obj.room, pts = [];
    if (rF === "bathroom" && fx > 3.55 && fz < 1.65) pts.push([4.00, 2.02]);
    if (rF !== rT) {
      if (rF === "bedroom") pts.push([0.96, -1.28], [0.05, -1.28]);
      if (rF === "bathroom") pts.push([0.96, 2.38], [0.05, 2.38]);
      if (rT === "bedroom") pts.push([0.05, -1.28], [0.96, -1.28]);
      if (rT === "bathroom") pts.push([0.05, 2.38], [0.96, 2.38]);
    }
    if (obj.id === "shower") pts.push([4.00, 2.02]);
    pts.push([obj.standX, obj.standZ]);
    return pts;
  }

  function stepAutonomousAI(dt) {
    if (!apt.autonomousAI) return;
    if (!apt.aiGoal) {
      const gym = ["yoga_mat", "gym_ball", "pullup_bar", "ballet_barre", "sofa"];
      const pick = (apt.bladderUrge > 0.62 || apt.bowelUrge > 0.65) ? ["toilet_cycle", "toilet"]
        : apt.hydration < 0.62 ? ["drink", "water_glass"]
        : apt.skinWetness > 0.30 ? ["dry", "towel"]
        : apt.skinSebum > 0.56 ? ["shower", "shower"]
        : apt.oralHygiene < 0.56 ? ["brush", "brush_teeth"]
        : apt.fatigue > 0.62 ? ["sleep", "bed"]
        : apt.rectalStoolMl < 95 ? ["eat", "food_plate"]
        : ["studio", gym[apt.aiWorkoutIdx++ % gym.length]];
      const obj = SMART_OBJ_MAP.get(pick[1]);
      if (apt.seatedObject) standUp();
      apt.aiGoal = { kind: pick[0], objId: pick[1], waypoints: buildRoomWaypoints(apt.charX, apt.charZ, obj), stage: "walk", timer: 0 };
      apt.statusMessage = "[AI] Heading to " + obj.name + "...";
    }
    const g = apt.aiGoal;
    if (g.stage === "walk") {
      if (!g.waypoints.length) { triggerContextAction(g.objId); g.stage = "act"; g.timer = 0; return; }
      const wp = g.waypoints[0], dx = wp[0] - apt.charX, dz = wp[1] - apt.charZ, d = Math.hypot(dx, dz);
      if (d < 0.14) { g.waypoints.shift(); return; }
      const s = Math.min(d, 1.35 * dt), res = resolveWalkPosition(apt.charX + (dx / d) * s, apt.charZ + (dz / d) * s, DEFAULT_CHAR_RADIUS);
      syncControllerTransform(res.x, res.z, Math.atan2(dx, dz) / DEG2RAD);
      if ((g.timer += dt) > 12) g.waypoints.length = 0;
      return;
    }
    g.timer += dt;
    if (g.kind === "toilet_cycle") {
      if (apt.bladderMl > 8) { setStrain("urinate", true); return; }
      if (apt.rectalStoolMl > 20) { setStrain("defecate", true); return; }
      setStrain("none", false);
      if (apt.perinealClean < 0.92 && apt.activeAction !== "bidet_wash") { triggerContextAction("bidet"); return; }
      if (apt.activeAction === "bidet_wash") return;
      if (apt.toiletBowlState.urineMl > 5 || apt.toiletBowlState.stoolMl > 5) { if (!apt.toiletBowlState.flushing) flushToilet(); return; }
      if (!apt.toiletBowlState.flushing) { standUp(); apt.aiGoal = null; }
    } else if (g.kind === "drink") {
      if (apt.activeAction === "drinking" || apt.activeAction === "refill_water") return;
      if (apt.glassWaterMl < 25) triggerContextAction("water_glass"); else if (g.timer > 0.4) apt.aiGoal = null;
    } else if (g.kind === "shower") {
      if (!apt.showerOn && g.timer < 0.5) triggerContextAction("shower");
      if (apt.skinSebum <= 0.10 || g.timer > 4.5) { if (apt.showerOn) triggerContextAction("shower"); apt.aiGoal = null; }
    } else if (g.kind === "dry" || g.kind === "brush") {
      if (apt.activeAction !== "drying" && apt.activeAction !== "brushing_teeth" && g.timer > 0.4) apt.aiGoal = null;
    } else if (g.kind === "sleep") {
      if (apt.fatigue <= 0.15 || g.timer > 5.0) { standUp(); apt.aiGoal = null; }
    } else if (g.timer > 4.0) { if (apt.seatedObject) standUp(); apt.aiGoal = null; }
  }

  function stepFluidParticles(dt) {
    const up = apt.urineParticles;
    if (apt.seatedObject === "toilet" && apt.urineFlowMlPerSec > 0.6) {
      const fN = clamp(apt.urineFlowMlPerSec / 26, 0.15, 1.2), emit = Math.min(6, Math.max(1, Math.round(fN * 4))), tint = computeUrineTint(apt.urineOsmolarityMosm);
      for (let i = 0; i < emit && up.length < 96; ++i) {
        const jx = Math.sin(apt.simTime * 57.3 + i * 3.1) * 0.004, jz = Math.cos(apt.simTime * 43.1 + i * 2.7) * 0.005;
        up.push({ x: 2.48 + jx, y: 0.39, z: 0.74 + jz, vx: jx * 1.4, vy: -0.75 - fN * 0.95, vz: 0.18 + fN * 0.22, life: 0.45, r: 0.0065 + 0.003 * fN, col: tint, splash: false });
      }
    }
    for (let i = up.length - 1; i >= 0; --i) {
      const p = up[i]; p.life -= dt; p.vy -= 9.81 * dt; p.x += p.vx * dt; p.y += p.vy * dt; p.z += p.vz * dt;
      if (!p.splash && p.y <= 0.24) {
        p.y = 0.245; p.vy = 0.26 + Math.abs(Math.sin(i * 1.9 + apt.simTime * 11)) * 0.22;
        p.vx = Math.cos(i * 2.4 + apt.simTime * 9) * 0.18; p.vz = Math.sin(i * 2.4 + apt.simTime * 9) * 0.18;
        p.r *= 0.65; p.life = Math.min(p.life, 0.16); p.splash = true;
        apt.toiletBowlState.ripple01 = Math.min(1, apt.toiletBowlState.ripple01 + 0.14);
      }
      if (p.life <= 0 || p.y < 0.18) up.splice(i, 1);
    }
    const bp = apt.bidetParticles;
    if (apt.activeAction === "bidet_wash" && apt.bidetProgress > 0) {
      for (let i = 0; i < 4 && bp.length < 48; ++i)
        bp.push({ x: 2.74, y: 0.36, z: 0.68, vx: -0.72 + Math.sin(apt.simTime * 31 + i) * 0.08, vy: 0.28 + i * 0.04, vz: 0.12 + Math.cos(apt.simTime * 27 + i) * 0.06, life: 0.34 });
    }
    for (let i = bp.length - 1; i >= 0; --i) {
      const p = bp[i]; p.life -= dt; p.vy -= 5.5 * dt; p.x += p.vx * dt; p.y += p.vy * dt; p.z += p.vz * dt;
      if (p.life <= 0 || p.y < 0.20) bp.splice(i, 1);
    }
    const sp = apt.showerParticles;
    if (apt.showerOn) {
      while (sp.length < 96) {
        const idx = sp.length, a = idx * 2.39996 + apt.simTime * 3.7, r = Math.sqrt(((idx % 37) + 0.5) / 37) * 0.20;
        sp.push({ x: 4.28 + Math.cos(a) * r, y: 0.08 + (idx / 96) * 2.08, z: 0.98 + Math.sin(a) * r, vy: -3.3 - (idx % 5) * 0.25 });
      }
      for (let i = 0; i < sp.length; ++i) {
        const d = sp[i]; d.y += d.vy * dt;
        if (d.y <= 0.05) { const a = i * 2.39996 + apt.simTime * 7.3, r = Math.sqrt(((i % 37) + 0.5) / 37) * 0.21; d.x = 4.28 + Math.cos(a) * r; d.z = 0.98 + Math.sin(a) * r; d.y = 2.16 - (i % 7) * 0.02; }
      }
    } else if (sp.length) sp.length = 0;
  }

  function stepPhysiology(dt) {
    advanceMetabolicMinutes((dt / 60) * 3);
    if (apt.activeAction === "drinking" && apt.drinkProgress > 0) {
      const prev = apt.drinkProgress; apt.drinkProgress = Math.min(1, apt.drinkProgress + dt / 2.6);
      const ml = Math.min(apt.glassWaterMl, Math.max(0, (clamp((apt.drinkProgress - 0.22) / 0.6, 0, 1) - clamp((prev - 0.22) / 0.6, 0, 1)) * apt.drinkTargetTransferMl));
      apt.glassWaterMl -= ml; apt.stomachWaterMl += ml; apt.hydration = clamp(apt.hydration + ml / 4200, 0.1, 1);
      if (apt.drinkProgress >= 1) { apt.drinkProgress = 0; apt.activeAction = null; apt.statusMessage = "Drank water! Stomach: " + Math.round(apt.stomachWaterMl) + " mL (+30m/+60m filters to bladder)."; }
    }
    if (apt.activeAction === "brushing_teeth" && apt.brushProgress > 0) {
      apt.brushProgress = Math.min(1, apt.brushProgress + dt / 2.4); apt.oralHygiene = clamp(apt.oralHygiene + dt * 0.28, 0.05, 1);
      if (apt.brushProgress >= 1) { apt.brushProgress = 0; apt.oralHygiene = 1; apt.activeAction = null; apt.statusMessage = "Teeth brushed mint fresh (100% oral clean)."; }
    }
    if (apt.activeAction === "bidet_wash" && apt.bidetProgress > 0) {
      apt.bidetProgress = Math.min(1, apt.bidetProgress + dt / 2.2); apt.perinealClean = clamp(apt.perinealClean + dt * 0.35, 0.1, 1);
      apt.skinSebum = clamp(apt.skinSebum - dt * 0.06, 0.05, 1); apt.skinWetness = clamp(apt.skinWetness + dt * 0.14, 0, 0.45);
      apt.toiletBowlState.ripple01 = Math.min(1, apt.toiletBowlState.ripple01 + dt * 0.8);
      if (apt.bidetProgress >= 1) { apt.bidetProgress = 0; apt.perinealClean = 1; apt.activeAction = apt.seatedObject === "toilet" ? "toilet_seated" : null; apt.statusMessage = "Intimate Wash / Bidet complete."; }
    }
    if (apt.activeAction === "drying" && apt.dryProgress > 0) {
      apt.dryProgress = Math.min(1, apt.dryProgress + dt / 2.0); apt.skinWetness = Math.max(0, apt.skinWetness - dt * 0.65);
      if (apt.dryProgress >= 1) { apt.dryProgress = 0; apt.skinWetness = 0; apt.activeAction = null; apt.statusMessage = "Skin completely dry & fresh."; }
    }
    if (apt.activeAction === "washing" && apt.washProgress > 0 && (apt.washProgress = Math.min(1, apt.washProgress + dt / 1.4)) >= 1) { apt.washProgress = 0; apt.activeAction = null; }
    if (apt.actionTimer > 0 && (apt.actionTimer = Math.max(0, apt.actionTimer - dt)) <= 0 && (apt.activeAction === "eating" || apt.activeAction === "refill_water")) apt.activeAction = null;

    if (apt.showerOn && apt.charX >= 3.60 && apt.charX <= 4.94 && apt.charZ >= 0.30 && apt.charZ <= 1.66) {
      apt.skinWetness = clamp(apt.skinWetness + dt * 0.42, 0, 1); apt.skinSebum = clamp(apt.skinSebum - dt * 0.14, 0.05, 1);
      apt.perinealClean = clamp(apt.perinealClean + dt * 0.25, 0.1, 1); apt.fatigue = clamp(apt.fatigue - dt * 0.012, 0, 1);
    }
    if (apt.seatedObject === "bed") apt.fatigue = clamp(apt.fatigue - dt * 0.045, 0, 1);
    else if (apt.seatedObject === "sofa") apt.fatigue = clamp(apt.fatigue - dt * 0.018, 0, 1);
    else if (apt.seatedObject === "pullup_bar") { apt.fatigue = clamp(apt.fatigue + dt * 0.016, 0, 1); apt.skinSebum = clamp(apt.skinSebum + dt * 0.008, 0.02, 1); }
    else if (apt.seatedObject === "yoga_mat" || apt.seatedObject === "gym_ball" || apt.seatedObject === "ballet_barre") apt.fatigue = clamp(apt.fatigue - dt * 0.006, 0, 1);

    const bowl = apt.toiletBowlState;
    bowl.ripple01 = Math.max(0, bowl.ripple01 - dt * 0.85);
    if (apt.seatedObject === "toilet") {
      const wantU = apt.strainUrinate || (apt.strainKeyHeld && apt.bladderMl > 4);
      const wantD = apt.strainDefecate || (apt.strainKeyHeld && apt.bladderMl <= 4 && apt.rectalStoolMl > 4);
      apt.valsalvaStrain01 = lerp(apt.valsalvaStrain01, (wantU || wantD) ? 1 : 0, 1 - Math.exp(-dt * 7.5));
      if (wantU && apt.bladderMl > 0.5) {
        const ff = Math.pow(clamp(apt.bladderMl / 300, 0.08, 1.25), 0.55);
        const q = clamp(Math.sqrt(Math.max(0, 26 * ff + 50 * apt.valsalvaStrain01 - 14)) * 3.45 * ff, 0, 31);
        const v = Math.min(apt.bladderMl, q * dt);
        apt.bladderMl = Math.max(0, apt.bladderMl - v); apt.urineFlowMlPerSec = q; bowl.urineMl += v;
        bowl.ripple01 = Math.min(1, bowl.ripple01 + dt * 1.4); apt.perinealClean = clamp(apt.perinealClean - dt * 0.06, 0.35, 1);
        apt.activeAction = "urinating";
        if (apt.bladderMl <= 0.5) { apt.bladderMl = 0; apt.strainUrinate = false; apt.urineFlowMlPerSec = 0; apt.activeAction = "toilet_seated"; apt.statusMessage = "Bladder emptied. Use Bidet or [F] Flush."; }
      } else apt.urineFlowMlPerSec = 0;

      if (wantD && apt.rectalStoolMl > 0.5) {
        const prof = BRISTOL_PROFILES[apt.bristolScale] || BRISTOL_PROFILES[4];
        if (apt.valsalvaStrain01 >= prof.minStrain * 0.65) {
          const rate = prof.rateMlS * clamp((apt.valsalvaStrain01 - prof.minStrain * 0.5) / (1 - prof.minStrain * 0.5), 0.2, 1);
          const evac = Math.min(apt.rectalStoolMl, rate * dt);
          apt.rectalStoolMl = Math.max(0, apt.rectalStoolMl - evac); apt.stoolFlowMlPerSec = rate;
          bowl.stoolMl += evac; bowl.stoolBristol = apt.bristolScale; bowl.ripple01 = Math.min(1, bowl.ripple01 + dt * 1.6);
          apt.perinealClean = clamp(apt.perinealClean - dt * 0.14, 0.20, 1); apt.stoolAccumForPieceMl += evac; apt.activeAction = "defecating";
          const thr = prof.pellet ? 14 : (apt.bristolScale >= 6 ? 26 : 28);
          if (apt.stoolAccumForPieceMl >= thr && bowl.stoolPieces.length < 18) {
            apt.stoolAccumForPieceMl = 0;
            const n = bowl.stoolPieces.length, a = n * 2.39996, rad = 0.02 + (n % 5) * 0.014;
            bowl.stoolPieces.push({
              x: 2.48 + Math.cos(a) * rad, z: 0.74 + Math.sin(a) * rad, scale: apt.bristolScale, yaw: a, color: prof.color,
              rx: prof.pellet ? 0.014 : (apt.bristolScale >= 6 ? 0.032 : 0.024),
              ry: prof.pellet ? 0.012 : (apt.bristolScale >= 6 ? 0.008 : 0.015),
              rz: prof.pellet ? 0.015 : (apt.bristolScale >= 6 ? 0.034 : 0.048),
            });
          }
          if (apt.rectalStoolMl <= 0.5) { apt.rectalStoolMl = 0; apt.strainDefecate = false; apt.stoolFlowMlPerSec = 0; apt.activeAction = "toilet_seated"; apt.statusMessage = "Evacuation complete (Type " + apt.bristolScale + "). Use Bidet & [F] Flush."; }
        }
      } else apt.stoolFlowMlPerSec = 0;
    } else { apt.valsalvaStrain01 = Math.max(0, apt.valsalvaStrain01 - dt * 5); apt.urineFlowMlPerSec = apt.stoolFlowMlPerSec = 0; }

    if (bowl.flushing) {
      bowl.flushProgress01 = Math.min(1, bowl.flushProgress01 + dt / 2.2);
      const fp = bowl.flushProgress01; bowl.ripple01 = 1;
      if (fp < 0.55) {
        bowl.waterLevel01 = lerp(1, 0.32, fp / 0.55);
        bowl.urineMl *= Math.max(0, 1 - dt * 3.2); bowl.stoolMl *= Math.max(0, 1 - dt * 3.2);
        const ca = Math.cos(dt * 9), sa = Math.sin(dt * 9);
        for (const s of bowl.stoolPieces) { const dx = s.x - 2.48, dz = s.z - 0.74; s.x = 2.48 + (dx * ca - dz * sa) * (1 - dt * 1.6); s.z = 0.74 + (dx * sa + dz * ca) * (1 - dt * 1.6); }
      } else { bowl.urineMl = bowl.stoolMl = 0; bowl.stoolPieces.length = 0; bowl.waterLevel01 = lerp(0.32, 1, (fp - 0.55) / 0.45); }
      if (fp >= 1) { bowl.flushing = false; bowl.flushProgress01 = 0; bowl.waterLevel01 = 1; apt.statusMessage = "Toilet flushed crystal clean."; }
    }
    stepFluidParticles(dt);
    refreshDerivedPhysiology();
  }

  function getPoseOverride() {
    if (!apt.enabled) return { active: false };
    const j = {}, t = apt.simTime; let rootRot = [0, 0, 0], seatY = 0, active = false;
    if (apt.seatedObject === "toilet") {
      active = true; seatY = 0.42; const st = apt.valsalvaStrain01;
      rootRot = [6 + 14 * st, 0, st > 0.2 ? Math.sin(t * 22) * 0.4 * st : 0];
      j[1] = [10 + 12 * st, 0, 0]; j[2] = [8 + 10 * st, 0, 0]; j[3] = [-4 + 6 * st, 0, 0];
      j[8] = [-38 - 14 * st, -22, 10]; j[9] = [-38 - 14 * st, 22, -10]; j[10] = [-62 - 12 * st, 0, 0]; j[11] = [-62 - 12 * st, 0, 0];
      j[14] = [-94 - 6 * st, 12, 10]; j[15] = [-94 - 6 * st, -12, -10]; j[16] = [94 + 4 * st, 0, 0]; j[17] = [94 + 4 * st, 0, 0];
      if (apt.activeAction === "bidet_wash") { j[9] = [-16, 18, -22]; j[11] = [-78, 0, 0]; }
    } else if (apt.seatedObject === "bed") {
      active = true; seatY = 0.52; rootRot = [-90, 0, 0];
      j[2] = [Math.sin(t * 1.1) * 1.2, 0, 0]; j[8] = [-6, -12, 12]; j[9] = [-6, 12, -12]; j[10] = [-14, 0, 0]; j[11] = [-14, 0, 0];
    } else if (apt.seatedObject === "yoga_mat") {
      active = true; seatY = 0.04; const p = Math.sin(t * 1.4) * 3; rootRot = [12 + p * 0.4, 0, 0];
      j[8] = [-110 + p, -10, 26]; j[9] = [-110 + p, 10, -26]; j[14] = [-82, 12, 16]; j[15] = [72, -10, -14];
    } else if (apt.seatedObject === "pullup_bar") {
      active = true; const rep = 0.5 + 0.5 * Math.sin(t * 2.2); seatY = 0.24 + rep * 0.34;
      j[8] = [-158 + rep * 52, 8, 16]; j[9] = [-158 + rep * 52, -8, -16]; j[10] = [-12 - rep * 102, 0, 0]; j[11] = [-12 - rep * 102, 0, 0]; j[16] = j[17] = [48, 0, 0];
    } else if (apt.seatedObject === "gym_ball") {
      active = true; seatY = 0.54; const sw = Math.sin(t * 1.8) * 12; rootRot = [-10, sw * 0.3, sw * 0.4];
      j[8] = [-45, -15, 42]; j[9] = [-45, 15, -42]; j[14] = [-86, 14, 16]; j[15] = [-86, -14, -16]; j[16] = j[17] = [88, 0, 0];
    } else if (apt.seatedObject === "ballet_barre") {
      active = true; const p = Math.sin(t * 1.5) * 6;
      j[8] = [-72, -18, 22]; j[9] = [-128 + p, 12, -24]; j[14] = [-96 + p, 14, 20]; j[16] = [10, 0, 0];
    } else if (apt.seatedObject === "sofa" || apt.seatedObject === "desk_chair") {
      active = true; seatY = apt.seatedObject === "sofa" ? 0.44 : 0.45; rootRot = apt.seatedObject === "sofa" ? [-14, 4, 0] : [-4, 0, 0];
      j[8] = [-32, -20, 8]; j[9] = [-32, 20, -8]; j[10] = j[11] = [-68, 0, 0]; j[14] = [-88, 8, 8]; j[15] = [-88, -8, -8]; j[16] = j[17] = [88, 0, 0];
    } else if (apt.activeAction === "drinking" && apt.drinkProgress > 0) {
      active = true; const l = Math.sin(clamp(apt.drinkProgress, 0, 1) * Math.PI);
      j[3] = [-16 * l, 0, 0]; j[4] = [-12 * l, 0, 0]; j[9] = [-64 * l, 24 * l, -10 * l]; j[11] = [-112 * l, 0, 0];
    } else if (apt.activeAction === "brushing_teeth" && apt.brushProgress > 0) {
      active = true; const o = Math.sin(t * 16) * 8; j[9] = [-72, 26 + o * 0.4, -14]; j[11] = [-118 + o, 0, 0];
    } else if (apt.activeAction === "drying" && apt.dryProgress > 0) {
      active = true; const sw = Math.sin(t * 10.5) * 14; j[8] = [-62 + sw, -24, 18]; j[9] = [-62 - sw, 24, -18]; j[10] = j[11] = [-82, 0, 0];
    }
    return { active, actionLabel: apt.activeAction || apt.seatedObject || "idle", rootRot, seatY, jointEuler: j };
  }

  // ============================================================================
  // 3. Procedural WebGL2 Apartment Shader & 1:1 Metric 3D Geometry Delegation
  //    (Loaded from apartment_world_geometry.js)
  // ============================================================================
  function getApartmentGeo() {
    if (typeof window !== "undefined" && window.bsApartmentGeometry) return window.bsApartmentGeometry;
    if (typeof require === "function") {
      try { return require("./apartment_world_geometry.js"); } catch (_) {}
    }
    return null;
  }

  function buildStaticApartmentMeshes(cutaway) {
    const geo = getApartmentGeo();
    return geo ? geo.buildStaticApartmentMeshes(cutaway) : { opaque: { verts: new Float32Array(0), indices: new Uint32Array(0), numIndices: 0 }, trans: { verts: new Float32Array(0), indices: new Uint32Array(0), numIndices: 0 } };
  }

  function buildDynamicApartmentMeshes() {
    const geo = getApartmentGeo();
    return geo ? geo.buildDynamicApartmentMeshes(apt, getNearestObject) : { opaque: { verts: new Float32Array(0), indices: new Uint32Array(0), numIndices: 0 }, trans: { verts: new Float32Array(0), indices: new Uint32Array(0), numIndices: 0 } };
  }

  // ============================================================================
  // 4. WebGL2 GPU Pipeline, Scandinavian Parity Shader & 3D Ray-AABB Picking
  // ============================================================================
  const APT_PARITY_FS = `#version 300 es
  precision highp float;
  in vec3 vWorldPos, vLocalPos, vNorm;
  in vec4 vCol;
  in vec2 vMat;
  uniform mat4 uView;
  uniform vec3 uCamPos;
  uniform float uTime, uExposure, uHdrEncode, uBowlRipple, uFlushSwirl;
  uniform int uDirectOut;
  layout(location=0) out vec4 fragColor;
  layout(location=1) out vec4 fragNorm;

  float aptHash21(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
  }

  float aptNoise2(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    float a = aptHash21(i);
    float b = aptHash21(i + vec2(1.0, 0.0));
    float c = aptHash21(i + vec2(0.0, 1.0));
    float d = aptHash21(i + vec2(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
  }

  float aptFbm2(vec2 p) {
    return aptNoise2(p) * 0.65 + aptNoise2(p * 2.13 + vec2(11.7, 5.3)) * 0.35;
  }

  vec3 aptLinearToSrgb(vec3 lin) {
    vec3 c = clamp(lin, 0.0, 1.0);
    vec3 lo = c * 12.92;
    vec3 hi = 1.055 * pow(max(c, vec3(1e-6)), vec3(1.0 / 2.4)) - 0.055;
    return mix(lo, hi, step(vec3(0.0031308), c));
  }

  vec3 aptAcesFilmic(vec3 col) {
    const mat3 acesIn = mat3(
      0.59719, 0.07600, 0.02840,
      0.35458, 0.90834, 0.13383,
      0.04823, 0.01566, 0.83777
    );
    const mat3 acesOut = mat3(
       1.60475, -0.10208, -0.00327,
      -0.53108,  1.10813, -0.07276,
      -0.07367, -0.00605,  1.07602
    );
    vec3 v = acesIn * (max(col, vec3(0.0)) * 1.06);
    vec3 a = v * (v + 0.0245786) - 0.000090537;
    vec3 b = v * (0.983729 * v + 0.4329510) + 0.238081;
    vec3 mapped = clamp(acesOut * (a / max(b, vec3(1e-5))), 0.0, 1.0);
    float luma = dot(mapped, vec3(0.2126, 0.7152, 0.0722));
    return aptLinearToSrgb(clamp(mix(vec3(luma), mapped, 1.04), 0.0, 1.0));
  }

  vec3 aptPointLight(vec3 p, vec3 n, vec3 lPos, vec3 lCol, float radius) {
    vec3 d = lPos - p;
    float dist = length(d);
    float att = clamp(1.0 - dist / radius, 0.0, 1.0);
    att = att * att / (1.0 + 0.82 * dist * dist);
    float ndl = max(dot(n, d / max(dist, 0.001)), 0.0);
    return lCol * (att * (0.26 + 0.74 * ndl));
  }

  // Physically-placed cool Scandinavian North/West/Courtyard window portal daylight fill
  vec3 aptWindowPortalFill(vec3 p, vec3 n, vec3 wCtr, vec3 wNorm, vec3 wCol, float span) {
    vec3 toWin = wCtr - p;
    float dist = length(toWin);
    vec3 wi = toWin / max(dist, 0.001);
    float facing = max(0.0, dot(n, wi)) * 0.78 + 0.22 * max(0.0, dot(n, wNorm));
    float sideVis = smoothstep(-0.12, 0.45, dot(-wi, wNorm));
    float att = 1.0 / (1.0 + (dist * dist) / (span * span));
    return wCol * (facing * sideVis * att);
  }

  // Energy-conserving Trowbridge-Reitz GGX microfacet specular + Schlick Fresnel
  vec3 aptEvalGGX(vec3 n, vec3 v, vec3 l, float rough, vec3 f0) {
    float ndl = max(0.0, dot(n, l));
    float ndv = max(0.001, dot(n, v));
    if (ndl <= 0.0) return vec3(0.0);
    vec3 h = normalize(l + v);
    float ndh = max(0.0, dot(n, h));
    float vdh = max(0.0, dot(v, h));
    float a = max(0.04, rough * rough);
    float a2 = a * a;
    float dDen = ndh * ndh * (a2 - 1.0) + 1.0;
    float D = a2 / (3.14159265 * dDen * dDen + 1e-5);
    float k = (rough + 1.0);
    k = (k * k) * 0.125;
    float gV = ndv / (ndv * (1.0 - k) + k);
    float gL = ndl / (ndl * (1.0 - k) + k);
    vec3 F = f0 + (vec3(1.0) - f0) * pow(1.0 - vdh, 5.0);
    return (D * gV * gL / max(4.0 * ndv * ndl, 1e-4)) * F * ndl;
  }

  // Architectural baseboard/cornice/corner AO + subtle screen-space normal-curvature contact AO
  float aptContactAo(vec3 p, vec3 n, bool isOutdoor) {
    if (isOutdoor) return mix(0.86, 1.0, smoothstep(-0.14, 0.45, p.y));
    float floorAo = mix(0.76, 1.0, smoothstep(0.0, 0.30, p.y));
    float ceilAo  = mix(0.86, 1.0, smoothstep(2.80, 2.46, p.y));
    float dPartyX = min(abs(p.x - 4.90), abs(p.x - 5.16));
    float dStairX = min(abs(p.x - 2.35), abs(p.x - 7.65));
    float dWallX = min(min(abs(p.x + 5.0), abs(p.x - 0.50)), min(min(dPartyX, abs(p.x - 12.2)), dStairX));
    float dWallZ = min(min(abs(p.z + 3.75), abs(p.z - 0.25)), min(abs(p.z - 3.75), abs(p.z - 6.95)));
    float cornerProx = (1.0 - smoothstep(0.0, 0.38, dWallX)) * (1.0 - smoothstep(0.0, 0.38, dWallZ));
    float cornerAo = 1.0 - 0.18 * cornerProx;
    // Screen-space geometric crease attenuation (grounds furniture bases, cabinets, vanities & bezels)
    float curv = length(fwidth(n)) / max(length(fwidth(p)) * 18.0 + 0.08, 0.08);
    float ssCrease = 1.0 - 0.14 * smoothstep(0.35, 1.85, curv);
    return clamp(floorAo * ceilAo * cornerAo * ssCrease, 0.58, 1.0);
  }

  void main() {
    vec3 n = normalize(vNorm);
    vec3 base = vCol.rgb;
    float alpha = vCol.a;
    float rough = clamp(vMat.x, 0.05, 0.98);
    float mk = vMat.y;

    bool inStairwell = (vLocalPos.x >= 2.34 && vLocalPos.x <= 7.66 && vLocalPos.z >= 3.74 && vLocalPos.z <= 6.96);
    bool inLichthof = (vLocalPos.x > 5.14 && vLocalPos.x < 7.58 && vLocalPos.z < -0.77);
    bool inBath = (vLocalPos.x >= 0.50 && vLocalPos.x <= 4.92 && vLocalPos.z >= 0.25 && vLocalPos.z <= 3.75);
    bool inKitchen = (vLocalPos.x < 0.50 && vLocalPos.z < -0.60);

    // 1. Floors: Honey-blonde Scandinavian oak parquet, honed limestone & stairwell Jura terrazzo
    if (mk < 0.12 && vLocalPos.y < 0.022 && n.y > 0.85 && !inLichthof &&
        ((vLocalPos.x >= -5.02 && vLocalPos.x <= 12.22 && abs(vLocalPos.z) <= 3.77) || inStairwell)) {
      if (inStairwell) {
        vec2 uv = vLocalPos.xz / 0.50;
        vec2 g = fract(uv);
        vec2 tid = floor(uv);
        vec2 fw = max(vec2(0.015), fwidth(uv) * 1.35);
        float tileMask = smoothstep(0.0, fw.x, min(g.x, 1.0 - g.x)) * smoothstep(0.0, fw.y, min(g.y, 1.0 - g.y));
        float tv = aptHash21(tid + vec2(29.0, 13.0));
        float speck = aptNoise2(vLocalPos.xz * 26.0 + vec2(tv * 5.0, tv * 9.0));
        float vein = aptFbm2(vLocalPos.xz * 4.2 + tv * 4.0);
        vec3 jura = mix(vec3(0.75, 0.74, 0.70), vec3(0.84, 0.82, 0.78), vein * 0.65 + tv * 0.25 + speck * 0.10);
        jura = mix(jura, vec3(0.56, 0.55, 0.52), smoothstep(0.78, 0.94, speck) * 0.22);
        base = mix(vec3(0.55, 0.54, 0.51), jura, tileMask);
        rough = mix(0.76, 0.34, tileMask);
      } else if (inBath) {
        vec2 uv = vLocalPos.xz / 0.60;
        vec2 g = fract(uv);
        vec2 tid = floor(uv);
        vec2 fw = max(vec2(0.014), fwidth(uv) * 1.35);
        float tileMask = smoothstep(0.0, fw.x, min(g.x, 1.0 - g.x)) * smoothstep(0.0, fw.y, min(g.y, 1.0 - g.y));
        float tv = aptHash21(tid);
        float vein = aptFbm2(vLocalPos.xz * 3.4 + vec2(tv * 7.0, tv * 3.0));
        vec3 stone = mix(vec3(0.79, 0.78, 0.75), vec3(0.87, 0.86, 0.83), vein * 0.7 + tv * 0.3);
        base = mix(vec3(0.60, 0.60, 0.58), stone, tileMask);
        bool inShower = (vLocalPos.x >= 3.66 && vLocalPos.z <= 1.66);
        rough = mix(0.72, inShower ? 0.20 : 0.32, tileMask);
      } else if (inKitchen) {
        vec2 uv = vLocalPos.xz / 0.60;
        vec2 g = fract(uv);
        vec2 tid = floor(uv);
        vec2 fw = max(vec2(0.014), fwidth(uv) * 1.35);
        float tileMask = smoothstep(0.0, fw.x, min(g.x, 1.0 - g.x)) * smoothstep(0.0, fw.y, min(g.y, 1.0 - g.y));
        float tv = aptHash21(tid + vec2(17.0, 9.0));
        float mottle = aptFbm2(vLocalPos.xz * 2.8 + tv * 5.0);
        vec3 stone = mix(vec3(0.81, 0.79, 0.75), vec3(0.89, 0.87, 0.83), mottle * 0.65 + tv * 0.35);
        base = mix(vec3(0.62, 0.60, 0.56), stone, tileMask);
        rough = mix(0.74, 0.34, tileMask);
      } else {
        float ux = vLocalPos.x / 0.18;
        float row = floor(ux);
        float px = fract(ux);
        float uz = (vLocalPos.z + mod(row, 3.0) * 0.50) / 1.50;
        float colIdx = floor(uz);
        float pz = fract(uz);
        vec2 pid = vec2(row, colIdx);
        float h1 = aptHash21(pid);
        float h2 = aptHash21(pid + vec2(37.1, 19.4));
        float bwX = max(0.018, fwidth(ux) * 1.50);
        float bwZ = max(0.0045, fwidth(uz) * 1.50);
        float plankMask = smoothstep(0.0, bwX, min(px, 1.0 - px)) * smoothstep(0.0, bwZ, min(pz, 1.0 - pz));
        float warp = aptFbm2(vec2(px * 2.6 + h1 * 11.0, pz * 5.2 + h2 * 7.0));
        float rings = 0.5 + 0.5 * sin((px * 5.4 + warp * 2.3 + h2 * 4.0) * 3.14159);
        float fibers = aptNoise2(vec2(px * 28.0 + h1 * 5.0, pz * 12.0));
        float grain = clamp(rings * 0.58 + fibers * 0.42, 0.0, 1.0);
        vec3 oakLight = vec3(0.84, 0.69, 0.47);
        vec3 oakMid   = vec3(0.75, 0.58, 0.37);
        vec3 oakDeep  = vec3(0.62, 0.45, 0.27);
        vec3 plankBase = mix(oakDeep, oakLight, 0.22 + 0.58 * h1 + 0.20 * h2);
        vec3 oakCol = mix(plankBase * 0.85, mix(oakMid, oakLight, grain), 0.62);
        base = mix(vec3(0.30, 0.20, 0.11), oakCol, plankMask);
        rough = mix(0.72, 0.26 + 0.10 * (1.0 - grain) + 0.04 * h2, plankMask);
      }
      // Sunlit Scandinavian floor bounce patches near North, West & Twin-Wing windows
      float sunKitchen = smoothstep(2.0, 0.0, length((vLocalPos.xz - vec2(-2.60, -2.15)) * vec2(0.72, 0.92)));
      float sunBedroom = smoothstep(2.1, 0.0, length((vLocalPos.xz - vec2(3.25, -2.15)) * vec2(0.72, 0.92)));
      float sunLiving  = smoothstep(2.5, 0.0, length((vLocalPos.xz - vec2(-3.10, 1.40)) * vec2(0.82, 0.70)));
      float sunTwinS   = smoothstep(2.5, 0.0, length((vLocalPos.xz - vec2(9.20, 1.75)) * vec2(0.68, 0.76)));
      float sunTwinN   = smoothstep(2.1, 0.0, length((vLocalPos.xz - vec2(9.80, -2.15)) * vec2(0.72, 0.90)));
      base += vec3(0.11, 0.095, 0.068) * (sunKitchen * 0.85 + sunBedroom * 0.85 + sunLiving * 0.82 + sunTwinS * 0.80 + sunTwinN * 0.82);
    }

    // 2. Furniture oak fine satin grain (mk ~ 0.20)
    if (mk > 0.14 && mk < 0.28) {
      vec2 gUv = (abs(n.y) > 0.5) ? vLocalPos.xz : ((abs(n.x) > 0.5) ? vLocalPos.zy : vLocalPos.xy);
      float gr = aptNoise2(vec2(gUv.x * 24.0, gUv.y * 5.0)) * 0.5 + aptNoise2(vec2(gUv.x * 9.0, gUv.y * 2.2)) * 0.5;
      base *= (0.91 + 0.16 * gr);
      rough = clamp(rough + (0.5 - gr) * 0.06, 0.22, 0.68);
    }

    // 3. Woven linen / upholstery / rug micro-weave (mk ~ 0.35)
    if (mk > 0.30 && mk < 0.42) {
      vec2 tUv = (abs(n.y) > 0.5) ? vLocalPos.xz : ((abs(n.x) > 0.5) ? vLocalPos.zy : vLocalPos.xy);
      float w1 = sin(tUv.x * 160.0) * sin(tUv.y * 160.0);
      float w2 = aptNoise2(tUv * 26.0);
      base *= (0.95 + 0.05 * w1 + 0.05 * (w2 - 0.5));
    }

    // 4. Pebbled crash-mat vinyl micro-grain (mk ~ 0.62)
    if (mk > 0.56 && mk < 0.68) {
      float peb = aptNoise2(vLocalPos.xz * 85.0);
      base *= (0.95 + 0.08 * peb);
      rough = clamp(rough + (peb - 0.5) * 0.08, 0.32, 0.72);
    }

    // 5. Glossy staggered subway tile for kitchen backsplash & shower splash walls (mk ~ 0.75)
    if (mk > 0.69 && mk < 0.84) {
      float uAxis = (abs(n.x) > 0.5) ? vLocalPos.z : vLocalPos.x;
      float vy = vLocalPos.y / 0.075;
      float rIdx = floor(vy);
      float vx = (uAxis + mod(rIdx, 2.0) * 0.11) / 0.22;
      vec2 f = vec2(fract(vx), fract(vy));
      vec2 fw = max(vec2(0.025, 0.055), vec2(fwidth(vx), fwidth(vy)) * 1.4);
      float mask = smoothstep(0.0, fw.x, min(f.x, 1.0 - f.x)) * smoothstep(0.0, fw.y, min(f.y, 1.0 - f.y));
      float tv = aptHash21(vec2(floor(vx), rIdx));
      base = mix(vec3(0.76, 0.77, 0.76), base * (0.97 + 0.05 * tv), mask);
      rough = mix(0.68, 0.13, mask);
    }

    // 5B. European silver birch bark (mk ~ 0.45)
    if (mk > 0.43 && mk < 0.48) {
      float angB = atan(vLocalPos.z, vLocalPos.x);
      float barkN = aptNoise2(vec2(angB * 3.5, vLocalPos.y * 18.0));
      float lenticel = smoothstep(0.66, 0.86, sin(vLocalPos.y * 62.0 + barkN * 6.5) * 0.5 + 0.5)
                     * smoothstep(0.42, 0.82, aptNoise2(vec2((vLocalPos.x + vLocalPos.z) * 16.0, vLocalPos.y * 28.0)));
      float baseDark = (1.0 - smoothstep(0.0, 0.55, vLocalPos.y)) * smoothstep(0.32, 0.72, barkN);
      base = mix(base * (0.94 + 0.10 * barkN), vec3(0.18, 0.16, 0.14), clamp(lenticel * 0.62 + baseDark * 0.65, 0.0, 0.82));
      rough = clamp(0.76 + lenticel * 0.14, 0.68, 0.94);
    }

    // 5C. Sunlit Scandinavian birch/linden foliage & courtyard lawn (mk ~ 0.52)
    if (mk > 0.49 && mk < 0.55) {
      float dap = aptFbm2(vLocalPos.xz * 2.3 + vec2(vLocalPos.y * 1.7, vLocalPos.x * 1.1));
      float microL = aptNoise2(vLocalPos.xz * 14.0 + vec2(vLocalPos.y * 11.0, 2.7));
      base = mix(base * 0.84, base * vec3(1.18, 1.14, 0.88), clamp(dap * 0.72 + microL * 0.28, 0.0, 1.0));
      rough = clamp(rough + (0.5 - microL) * 0.12, 0.44, 0.86);
    }

    // 5D. Nordic exterior warm lime-plaster & stone paving (mk ~ 0.86)
    if (mk > 0.84 && mk < 0.88) {
      vec2 pUv = (abs(n.y) > 0.5) ? vLocalPos.xz : ((abs(n.x) > 0.5) ? vLocalPos.zy : vLocalPos.xy);
      float st = aptFbm2(pUv * 4.5);
      base *= (0.93 + 0.13 * st);
      rough = clamp(rough + (0.5 - st) * 0.08, 0.54, 0.92);
    }

    // 6. Animated toilet bowl water ripple & flush vortex (mk ~ 3.0)
    if (mk > 2.75 && mk < 3.4) {
      vec2 rel = vLocalPos.xz - vec2(2.48, 0.74);
      float rad = length(rel);
      float ang = atan(rel.y, rel.x);
      float wv = sin(rad * 72.0 - uTime * 9.5) * uBowlRipple * 0.18;
      float sw = sin(ang * 3.0 + rad * 45.0 - uTime * 15.0) * uFlushSwirl * 0.28;
      n = normalize(n + vec3(cos(ang) * (wv + sw), 0.0, sin(ang) * (wv + sw)));
      base += vec3(0.14, 0.18, 0.22) * (0.5 + 0.5 * sw) * uFlushSwirl;
    }

    // 7. Emissive practical lights (mk ~ 2.0) & Nordic daylight sky vista gradient (mk ~ 2.15)
    if (mk > 2.10 && mk < 2.25) {
      float skyT = clamp((vLocalPos.y - 0.65) / 4.20, 0.0, 1.0);
      float wisp = aptFbm2(vec2((vLocalPos.x + vLocalPos.z) * 0.26, vLocalPos.y * 0.55));
      vec3 skyCol = mix(vec3(0.95, 0.93, 0.88), vec3(0.56, 0.76, 0.94), smoothstep(0.0, 0.88, skyT));
      skyCol = mix(skyCol, vec3(0.98, 0.98, 0.96), smoothstep(0.56, 0.82, wisp) * 0.28 * smoothstep(0.18, 0.80, skyT));
      vec3 emSky = skyCol * 1.18 * uExposure;
      fragColor = (uDirectOut == 1) ? vec4(aptAcesFilmic(emSky), alpha) : vec4(emSky * uHdrEncode, alpha);
      fragNorm = vec4(0.5, 0.5, 1.0, 0.0);
      return;
    }
    if (mk > 1.75 && mk < 2.08) {
      vec3 em = base * 1.40 * uExposure;
      fragColor = (uDirectOut == 1) ? vec4(aptAcesFilmic(em), alpha) : vec4(em * uHdrEncode, alpha);
      fragNorm = vec4(0.5, 0.5, 1.0, 0.0);
      return;
    }

    vec3 v = normalize(uCamPos - vWorldPos);
    vec3 lSun = normalize(vec3(-0.38, 0.80, 0.46));
    vec3 lSky = normalize(vec3(0.48, 0.72, -0.50));
    bool isOutdoor = (!inStairwell) && (vLocalPos.x < -5.05 || vLocalPos.z < -3.80 || vLocalPos.x > 12.26 || vLocalPos.z > 3.80 ||
                      (vLocalPos.x > 5.14 && vLocalPos.x < 7.58 && vLocalPos.z < -0.79));
    float ao = aptContactAo(vLocalPos, n, isOutdoor);

    // Hemispheric warm honey-oak parquet floor bounce vs clean cool Scandinavian skylight zenith
    vec3 oakBounce = (inBath || inKitchen || inStairwell) ? vec3(0.33, 0.32, 0.30) : vec3(0.44, 0.32, 0.19);
    float lowFloorProx = 1.0 - smoothstep(0.0, 1.55, vLocalPos.y);
    float downFacing = clamp(0.5 - 0.5 * n.y, 0.0, 1.0);
    vec3 hemiIn  = mix(oakBounce, vec3(0.46, 0.50, 0.55), 0.5 + 0.5 * n.y) * ao;
    hemiIn += oakBounce * (downFacing * 0.22 + lowFloorProx * (1.0 - abs(n.y)) * 0.14) * ao;
    vec3 hemiOut = mix(vec3(0.34, 0.33, 0.28), vec3(0.56, 0.65, 0.76), 0.5 + 0.5 * n.y) * ao;
    vec3 hemi = isOutdoor ? hemiOut : hemiIn;

    vec3 keyLit  = vec3(1.02, 0.94, 0.83) * max(dot(n, lSun), 0.0) * (isOutdoor ? 1.08 : 0.72);
    vec3 fillLit = vec3(0.52, 0.60, 0.72) * max(dot(n, lSky), 0.0) * (isOutdoor ? 0.40 : 0.26);

    // Cool North/West Window & Lichthof Courtyard Daylight Portals + Warm 2700K Interior Practical Lamps
    vec3 winFill = vec3(0.0);
    vec3 prac = vec3(0.0);
    if (!isOutdoor) {
      vec3 coolDay = vec3(0.54, 0.66, 0.82);
      vec3 westDay = vec3(0.66, 0.74, 0.84);
      winFill = aptWindowPortalFill(vLocalPos, n, vec3(-4.92, 1.55,  1.25), vec3( 1.0, -0.18, 0.0), westDay * 0.56, 3.6)
              + aptWindowPortalFill(vLocalPos, n, vec3(-2.55, 1.60, -3.68), vec3( 0.0, -0.18, 1.0), coolDay * 0.48, 3.2)
              + aptWindowPortalFill(vLocalPos, n, vec3( 3.25, 1.60, -3.68), vec3( 0.0, -0.18, 1.0), coolDay * 0.50, 3.4)
              + aptWindowPortalFill(vLocalPos, n, vec3( 6.30, 1.65, -0.95), vec3( 0.12,-0.15, 0.98), coolDay * 0.46, 3.6)
              + aptWindowPortalFill(vLocalPos, n, vec3( 9.60, 1.55,  3.65), vec3( 0.0, -0.18,-1.0), westDay * 0.44, 3.4);
      winFill *= ao;

      vec3 warmCol = vec3(1.0, 0.82, 0.56);
      prac = aptPointLight(vLocalPos, n, vec3(4.62, 0.82, -3.19), warmCol * 0.46, 2.5)
           + aptPointLight(vLocalPos, n, vec3(4.62, 0.82, -0.91), warmCol * 0.46, 2.5)
           + aptPointLight(vLocalPos, n, vec3(-4.18, 1.44, -3.38), warmCol * 0.54, 2.2)
           + aptPointLight(vLocalPos, n, vec3(1.25, 1.38, 0.44), warmCol * 0.48, 2.1)
           + aptPointLight(vLocalPos, n, vec3(-4.58, 1.56, -0.08), warmCol * 0.40, 2.4)
           + aptPointLight(vLocalPos, n, vec3(8.55, 1.24, 1.85), warmCol * 0.52, 2.8)
           + aptPointLight(vLocalPos, n, vec3(11.35, 1.56, 3.12), warmCol * 0.46, 2.6)
           + aptPointLight(vLocalPos, n, vec3(5.00, 1.72, 4.10), warmCol * 0.62, 3.8)
           + aptPointLight(vLocalPos, n, vec3(5.00, 1.50, 6.10), warmCol * 0.36, 3.4);
    }

    vec3 leafTrans = (mk > 0.49 && mk < 0.55)
                   ? (base * vec3(1.15, 1.08, 0.65) * (0.14 + 0.22 * pow(max(dot(-v, lSun), 0.0), 2.2)))
                   : vec3(0.0);

    vec3 col = base * (hemi + keyLit + fillLit + winFill + prac) + leafTrans;

    float ndv = max(dot(n, v), 0.0);
    float fres = pow(1.0 - ndv, 4.0);
    float isMetal  = (mk > 0.88 && mk < 1.25) ? 1.0 : 0.0;
    float isMirror = (mk > 1.32 && mk < 1.70) ? 1.0 : 0.0;
    float isGlass  = (mk > 2.35 && mk < 2.72) ? 1.0 : 0.0;
    vec3 f0 = mix(vec3(0.04), max(base, vec3(0.55)), isMetal);
    vec3 specDir = aptEvalGGX(n, v, lSun, rough, f0) * vec3(1.04, 0.97, 0.88)
                 + aptEvalGGX(n, v, lSky, clamp(rough + 0.08, 0.08, 0.96), f0) * vec3(0.56, 0.64, 0.76) * 0.65;
    float envSw = isMirror > 0.5 ? 0.92 : (isGlass > 0.5 ? 0.82 : (isMetal > 0.5 ? 0.86 : ((mk > 0.44 && mk < 0.84) ? 0.40 : 0.22)));
    vec3 envTint = mix(vec3(0.86, 0.90, 0.95), oakBounce * 1.9, clamp(0.5 - 0.5 * reflect(-v, n).y, 0.0, 1.0));
    col += (specDir * (0.75 + 0.65 * isMetal) + envTint * (fres * envSw * 0.30 * (1.0 - 0.55 * rough))) * ao;

    // 8. Silvered mirror reflection (backlit bathroom mirror & full-length gym mirror)
    if (isMirror > 0.5) {
      vec3 rv = reflect(-v, n);
      float ry = clamp(rv.y * 0.5 + 0.5, 0.0, 1.0);
      vec3 refEnv = mix(vec3(0.68, 0.56, 0.40), vec3(0.86, 0.85, 0.82), smoothstep(0.24, 0.54, ry));
      refEnv = mix(refEnv, vec3(0.92, 0.95, 0.99), smoothstep(0.62, 0.92, ry));
      float winGlint = pow(max(dot(rv, normalize(vec3(-0.4, 0.35, -0.85))), 0.0), 14.0);
      refEnv += vec3(0.26, 0.25, 0.23) * winGlint;
      col = mix(col * 0.26, refEnv, 0.80 + 0.14 * fres);
    }

    // 9. Clean semi-transparent frameless shower glass & clear architectural window glazing
    if (isGlass > 0.5 && mk < 2.56) {
      vec3 rv = reflect(-v, n);
      vec3 glassRef = mix(vec3(0.74, 0.83, 0.89), vec3(0.96, 0.98, 1.0), clamp(rv.y * 0.5 + 0.5, 0.0, 1.0));
      col = mix(col, glassRef, 0.36 + 0.44 * fres);
      alpha = clamp(vCol.a + 0.28 * fres, 0.07, 0.48);
    }

    col *= uExposure;
    fragColor = (uDirectOut == 1) ? vec4(aptAcesFilmic(col), alpha) : vec4(col * uHdrEncode, alpha);
    vec3 nV = normalize(mat3(uView) * n);
    fragNorm = (alpha > 0.92) ? vec4(nV * 0.5 + 0.5, 0.72) : vec4(0.5, 0.5, 1.0, 0.0);
  }`;

  const gpu = { gl: null, prog: null, loc: null, staticCutaway: null, staticOp: null, staticTr: null, dynOp: null, dynTr: null, lastViewMat: null, lastProjMat: null, lastFloorY: 0 };

  function makeGpuPair(gl, usage) {
    const vao = gl.createVertexArray(), vbo = gl.createBuffer(), ibo = gl.createBuffer();
    gl.bindVertexArray(vao); gl.bindBuffer(gl.ARRAY_BUFFER, vbo); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 48, 0);
    gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 48, 12);
    gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 4, gl.FLOAT, false, 48, 24);
    gl.enableVertexAttribArray(3); gl.vertexAttribPointer(3, 2, gl.FLOAT, false, 48, 40);
    gl.bindVertexArray(null);
    return { vao, vbo, ibo, numIndices: 0, usage };
  }

  function uploadMesh(gl, pair, mesh) {
    pair.numIndices = mesh ? mesh.numIndices : 0;
    if (!mesh || !mesh.numIndices) return;
    gl.bindVertexArray(pair.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, pair.vbo); gl.bufferData(gl.ARRAY_BUFFER, mesh.verts, pair.usage);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, pair.ibo); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, mesh.indices, pair.usage);
    gl.bindVertexArray(null);
  }

  function initWebGL(gl) {
    if (!gl || (typeof gl.isContextLost === "function" && gl.isContextLost())) return false;
    if (gpu.gl === gl && gpu.prog) return true;
    const geo = getApartmentGeo();
    if (!geo) return false;
    const vs = gl.createShader(gl.VERTEX_SHADER); gl.shaderSource(vs, geo.APT_VS); gl.compileShader(vs);
    let fs = gl.createShader(gl.FRAGMENT_SHADER); gl.shaderSource(fs, APT_PARITY_FS); gl.compileShader(fs);
    let prog = gl.createProgram(); gl.attachShader(prog, vs); gl.attachShader(prog, fs); gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      console.warn("[bsApartmentWorld] parity FS fallback:", gl.getProgramInfoLog(prog));
      gl.deleteProgram(prog); gl.deleteShader(fs);
      fs = gl.createShader(gl.FRAGMENT_SHADER); gl.shaderSource(fs, geo.APT_FS); gl.compileShader(fs);
      prog = gl.createProgram(); gl.attachShader(prog, vs); gl.attachShader(prog, fs); gl.linkProgram(prog);
      if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) { console.warn("[bsApartmentWorld]", gl.getProgramInfoLog(prog)); return false; }
    }
    gpu.gl = gl; gpu.prog = prog;
    gpu.loc = {};
    for (const u of ["uVP", "uView", "uFloorY", "uCamPos", "uTime", "uExposure", "uHdrEncode", "uDirectOut", "uBowlRipple", "uFlushSwirl"])
      gpu.loc[u] = gl.getUniformLocation(prog, u);
    gpu.staticOp = makeGpuPair(gl, gl.STATIC_DRAW); gpu.staticTr = makeGpuPair(gl, gl.STATIC_DRAW);
    gpu.dynOp = makeGpuPair(gl, gl.DYNAMIC_DRAW); gpu.dynTr = makeGpuPair(gl, gl.DYNAMIC_DRAW);
    gpu.staticCutaway = null;
    return true;
  }

  function renderApartment(gl, viewMat, projMat, camPos, opts) {
    if (!apt.enabled || !gl || (typeof gl.isContextLost === "function" && gl.isContextLost())) return;
    if (!initWebGL(gl)) return;
    if (gpu.staticCutaway !== apt.cutawayWalls) {
      const st = buildStaticApartmentMeshes(apt.cutawayWalls);
      uploadMesh(gl, gpu.staticOp, st.opaque); uploadMesh(gl, gpu.staticTr, st.trans);
      gpu.staticCutaway = apt.cutawayWalls;
    }
    const dyn = buildDynamicApartmentMeshes();
    uploadMesh(gl, gpu.dynOp, dyn.opaque); uploadMesh(gl, gpu.dynTr, dyn.trans);

    let floorY = 0;
    if (opts && Number.isFinite(opts.floorY)) floorY = opts.floorY;
    else if (typeof state !== "undefined" && state.activeMesh && state.activeMesh.key === "FullSkeleton206") {
      const m = state.activeMesh, hs = state.heightM / (1.624 * (1 - state.sexMorph) + 1.753 * state.sexMorph);
      floorY = (-m.center[1]) * m.normScale * hs - 0.002;
    }
    gpu.lastViewMat = viewMat; gpu.lastProjMat = projMat; gpu.lastFloorY = floorY;
    const directOut = (opts && typeof opts.directOut === "number") ? opts.directOut : (gl.getParameter(gl.FRAMEBUFFER_BINDING) === null ? 1 : 0);
    const hdrEncode = (opts && typeof opts.hdrEncode === "number") ? opts.hdrEncode : (typeof HDR_ENCODE !== "undefined" ? HDR_ENCODE : 1);
    const exposure = (opts && typeof opts.exposure === "number") ? opts.exposure : (typeof state !== "undefined" && Number.isFinite(state.exposure) ? state.exposure : 1.08);

    const prevProg = gl.getParameter(gl.CURRENT_PROGRAM), prevBlend = gl.isEnabled(gl.BLEND);
    const prevCull = gl.isEnabled(gl.CULL_FACE), prevDepth = gl.isEnabled(gl.DEPTH_TEST), prevMask = gl.getParameter(gl.DEPTH_WRITEMASK);

    gl.useProgram(gpu.prog);
    gl.uniformMatrix4fv(gpu.loc.uVP, false, m4Mul(projMat, viewMat)); gl.uniformMatrix4fv(gpu.loc.uView, false, viewMat);
    gl.uniform1f(gpu.loc.uFloorY, floorY); gl.uniform3f(gpu.loc.uCamPos, camPos[0], camPos[1], camPos[2]);
    gl.uniform1f(gpu.loc.uTime, apt.simTime); gl.uniform1f(gpu.loc.uExposure, exposure);
    gl.uniform1f(gpu.loc.uHdrEncode, hdrEncode); gl.uniform1i(gpu.loc.uDirectOut, directOut);
    gl.uniform1f(gpu.loc.uBowlRipple, apt.toiletBowlState.ripple01); gl.uniform1f(gpu.loc.uFlushSwirl, apt.toiletBowlState.flushing ? 1 : 0);

    gl.enable(gl.DEPTH_TEST); gl.depthMask(true); gl.disable(gl.BLEND); gl.disable(gl.CULL_FACE);
    for (const p of [gpu.staticOp, gpu.dynOp]) if (p.numIndices > 0) { gl.bindVertexArray(p.vao); gl.drawElements(gl.TRIANGLES, p.numIndices, gl.UNSIGNED_INT, 0); }
    gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA); gl.depthMask(false);
    for (const p of [gpu.staticTr, gpu.dynTr]) if (p.numIndices > 0) { gl.bindVertexArray(p.vao); gl.drawElements(gl.TRIANGLES, p.numIndices, gl.UNSIGNED_INT, 0); }

    gl.bindVertexArray(null); gl.depthMask(prevMask);
    if (prevBlend) gl.enable(gl.BLEND); else gl.disable(gl.BLEND);
    if (prevCull) gl.enable(gl.CULL_FACE); else gl.disable(gl.CULL_FACE);
    if (prevDepth) gl.enable(gl.DEPTH_TEST); else gl.disable(gl.DEPTH_TEST);
    gl.useProgram(prevProg);
  }

  function pickObjectAtScreen(cx, cy) {
    if (!apt.enabled || typeof document === "undefined") return null;
    const cvs = document.getElementById("glcanvas"); if (!cvs) return null;
    const mvp = (gpu.lastViewMat && gpu.lastProjMat) ? m4Mul(gpu.lastProjMat, gpu.lastViewMat) : (typeof state !== "undefined" ? state.lastMvp : null);
    const inv = mvp ? m4Invert(mvp) : null; if (!inv) return null;
    const r = cvs.getBoundingClientRect(), nx = ((cx - r.left) / Math.max(1, r.width)) * 2 - 1, ny = 1 - ((cy - r.top) / Math.max(1, r.height)) * 2;
    const up = (z) => { const w = inv[3] * nx + inv[7] * ny + inv[11] * z + inv[15]; return Math.abs(w) > 1e-6 ? [(inv[0] * nx + inv[4] * ny + inv[8] * z + inv[12]) / w, (inv[1] * nx + inv[5] * ny + inv[9] * z + inv[13]) / w, (inv[2] * nx + inv[6] * ny + inv[10] * z + inv[14]) / w] : [0, 0, 0]; };
    const p0 = up(-1), p1 = up(1), dx = p1[0] - p0[0], dy = p1[1] - p0[1], dz = p1[2] - p0[2], l = Math.hypot(dx, dy, dz) || 1;
    let hit = null, bestT = Infinity;
    for (const o of SMART_OBJECTS) { const t = rayHitAabb([p0[0], p0[1] - gpu.lastFloorY, p0[2]], [dx / l, dy / l, dz / l], o.pickBox); if (t > 0 && t < bestT) { bestT = t; hit = o; } }
    return hit;
  }

  // ============================================================================
  // 5. Quick Cutaway Camera Presets, Apartment HUD, [F9] AI Pill & Events
  // ============================================================================
  const CAMERA_PRESETS = [
    {
      id: "twin_stairwell", label: "Twin Apts + Stairwell", featured: true,
      title: "Elevated cutaway of Apt 3A, Apt 3B, Wanddurchbruch & Shared Stairwell (3A/3B front doors + stairs)",
      yaw: -0.08, pitch: 0.76, dist: 13.2, panX: 3.60, panY: 0.10, panZ: 1.85, cutaway: true,
      msg: "View: Twin Apts 3A/3B + Shared Stairwell cutaway (orbit to inspect both front doors & stairs).",
    },
    {
      id: "stairwell", label: "Stairwell 3A/3B", featured: false,
      title: "Close cutaway of Shared Stairwell landing, Doors 3A & 3B, plaques, intercom, mailboxes & oak stairs",
      yaw: 0.18, pitch: 0.56, dist: 6.4, panX: 5.00, panY: 0.15, panZ: 4.95, cutaway: true,
      msg: "View: Shared Stairwell (Treppenhaus) - Front Doors 3A & 3B, plaques, intercom, mailboxes & stairs.",
    },
    {
      id: "archway", label: "Wanddurchbruch", featured: false,
      title: "Thickened 26 cm party wall & framed Wanddurchbruch connecting Apt 3A and Apt 3B",
      yaw: -0.32, pitch: 0.56, dist: 6.2, panX: 5.03, panY: 0.15, panZ: 2.55, cutaway: true,
      msg: "View: Framed structural party-wall Wanddurchbruch connecting Apt 3A & Apt 3B.",
    },
    {
      id: "living", label: "Living 3A", featured: false,
      title: "Hannah's Living & Gymnastics Studio in Apt 3A",
      yaw: -0.34, pitch: 0.72, dist: 6.9, panX: 0.0, panY: 0.14, panZ: 0.0, cutaway: true,
      msg: "View: Apt 3A Living / Gymnastics Studio.",
    },
  ];
  const CAMERA_PRESET_MAP = new Map(CAMERA_PRESETS.map((p) => [p.id, p]));
  let activeCameraPreset = "living";

  function setCameraPreset(presetId) {
    const p = CAMERA_PRESET_MAP.get(presetId) || CAMERA_PRESETS[0];
    if (!p) return null;
    if (!apt.enabled) toggleApartment(true);
    activeCameraPreset = p.id;
    if (typeof p.cutaway === "boolean") apt.cutawayWalls = p.cutaway;
    if (typeof state !== "undefined") {
      if (state.camMode === "fly" && typeof setCamMode === "function") setCamMode("orbit");
      state.targetYaw = p.yaw;
      state.targetPitch = p.pitch;
      state.targetDist = p.dist;
      while (state.yaw - state.targetYaw > Math.PI) state.yaw -= Math.PI * 2;
      while (state.yaw - state.targetYaw < -Math.PI) state.yaw += Math.PI * 2;
      state.targetPanX = p.panX;
      state.targetPanY = p.panY;
      state.targetPanZ = p.panZ;
    }
    apt.statusMessage = p.msg;
    syncHudDom(true);
    return p;
  }

  let hud = null, lastHudSyncMs = 0, hudCollapsed = false;
  const fmtClock = (m) => { const mm = ((Math.floor(m) % 1440) + 1440) % 1440; return String(Math.floor(mm / 60)).padStart(2, "0") + ":" + String(mm % 60).padStart(2, "0"); };
  const meterHtml = (id, lbl, col) => '<div class="apt-m"><div class="apt-ml"><span>' + lbl + '</span><strong id="apt-v-' + id + '">--</strong></div><div class="apt-bar"><div class="apt-fill" id="apt-b-' + id + '" style="width:0%;background:' + col + '"></div></div></div>';

  function setHudCollapsed(val) {
    hudCollapsed = (typeof val === "boolean") ? val : !hudCollapsed;
    if (hud && hud.panel) hud.panel.classList.toggle("collapsed", hudCollapsed);
    if (hud && hud.collapseBtn) {
      hud.collapseBtn.textContent = hudCollapsed ? "+" : "-";
      hud.collapseBtn.title = hudCollapsed ? "Expand Apartment HUD" : "Collapse Apartment HUD";
    }
    return hudCollapsed;
  }

  function mountHudDom() {
    if (typeof document === "undefined" || hud) return;
    if (!document.getElementById("bs-apt-hud-css")) {
      const s = document.createElement("style"); s.id = "bs-apt-hud-css";
      s.textContent =
        "#btn-apt-toggle.active{background:#45d483;color:#071710;border-color:#45d483}#bs-apt-root{position:absolute;inset:0;pointer-events:none;z-index:24;font-family:inherit}" +
        ".apt-panel{position:absolute;left:10px;top:76px;width:248px;max-width:254px;max-height:calc(100% - 178px);overflow-y:auto;pointer-events:auto;display:none;flex-direction:column;gap:5px;background:rgba(10,16,26,0.90);backdrop-filter:blur(10px);border:1px solid #2b4464;border-radius:10px;padding:7px 8px;color:#e6edf7;font-size:10px;box-shadow:0 12px 30px rgba(0,0,0,0.58)}.apt-panel.show{display:flex}.apt-panel.collapsed{max-height:none;overflow:visible;padding:5px 8px}.apt-panel.collapsed .apt-body{display:none}" +
        ".apt-body{display:flex;flex-direction:column;gap:5px}" +
        ".apt-hdr,.apt-row{display:flex;align-items:center;justify-content:space-between;gap:4px;flex-wrap:wrap}.apt-hdr{flex-wrap:nowrap}.apt-title{font-weight:700;font-size:10.6px;color:#eef6ff;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}" +
        ".apt-hdr-r{display:inline-flex;align-items:center;gap:4px;flex-shrink:0}" +
        ".apt-room{font-size:8.6px;color:#8ef0ff;background:rgba(82,183,255,0.16);border:1px solid rgba(82,183,255,0.4);border-radius:99px;padding:1px 6px;white-space:nowrap;max-width:96px;overflow:hidden;text-overflow:ellipsis}" +
        ".apt-coll-btn{background:#162235;color:#cde2fa;border:1px solid #2c4362;border-radius:5px;width:19px;height:18px;line-height:14px;font-size:11px;font-weight:700;cursor:pointer;padding:0;text-align:center}.apt-coll-btn:hover{border-color:#52b7ff;color:#fff}" +
        ".apt-cam-box{display:flex;flex-direction:column;gap:3px;padding:4px 5px;border-radius:7px;background:rgba(16,28,44,0.72);border:1px solid #243d5e}" +
        ".apt-cam-btn{background:#132136;color:#d0e5ff;border:1px solid #2c486e;border-radius:6px;padding:3px 6px;font-size:9.2px;font-weight:600;cursor:pointer;text-align:center}.apt-cam-btn:hover{border-color:#52b7ff;color:#fff}.apt-cam-btn.feat{width:100%;background:linear-gradient(90deg,#16385a,#18443a);border-color:#52b7ff;color:#eef9ff;font-weight:700;font-size:9.6px;padding:4px 7px}.apt-cam-btn.active{background:#1b4d3b;border-color:#45d483;color:#c5fbe0}" +
        ".apt-cam-sub{display:grid;grid-template-columns:repeat(3,1fr);gap:3px}" +
        ".apt-ai-pill{width:100%;display:flex;align-items:center;justify-content:space-between;padding:3.5px 7px;border-radius:99px;border:1px solid #2d4c70;background:#101c2d;color:#cde4ff;font-size:9.6px;font-weight:700;cursor:pointer}.apt-ai-pill.ai-on{background:#123b2c;border-color:#45d483;color:#b8f7d3}" +
        ".apt-ai-pill span.tag{font-size:8.6px;padding:1px 5px;border-radius:99px;background:rgba(255,255,255,0.10)}" +
        ".apt-btn{background:#162235;color:#d4e6fc;border:1px solid #2c4362;border-radius:6px;padding:2.5px 6px;font-size:9.5px;font-weight:600;cursor:pointer}.apt-btn:hover{border-color:#52b7ff;color:#fff}.apt-btn.on{background:#1a4232;border-color:#45d483;color:#b8f7d3}.apt-btn.warn{background:#3f2a14;border-color:#f5b942;color:#ffe0a3}.apt-btn.flush{background:#163654;border-color:#52b7ff;color:#bfe8ff}" +
        ".apt-meters{display:grid;grid-template-columns:1fr 1fr;gap:3.5px 6px}.apt-m{display:flex;flex-direction:column;gap:1.5px}.apt-ml{display:flex;justify-content:space-between;font-size:8.9px;color:#9eb4d2}.apt-ml strong{color:#e6edf7;font-variant-numeric:tabular-nums}" +
        ".apt-bar{height:4.5px;background:#0d1420;border-radius:99px;overflow:hidden;border:1px solid #1e2d42}.apt-fill{height:100%;border-radius:99px}" +
        ".apt-toilet{display:none;flex-direction:column;gap:5px;padding:6px;border-radius:8px;background:rgba(16,28,44,0.92);border:1px solid #355a84}.apt-toilet.show{display:flex}.apt-toilet input[type='range']{width:100%;accent-color:#f5b942}" +
        ".apt-chips{display:flex;flex-wrap:wrap;gap:2.5px}.apt-chip{background:#0e1624;color:#b9cde6;border:1px solid #24364f;border-radius:5px;padding:2px 4.5px;font-size:8.8px;cursor:pointer}.apt-chip:hover{border-color:#52b7ff;color:#fff}" +
        ".apt-msg{font-size:9px;color:#a4b9d6;border-top:1px solid #1e2e44;padding-top:3.5px;line-height:1.3}" +
        ".apt-prompt{position:absolute;left:50%;bottom:106px;transform:translateX(-50%);pointer-events:auto;display:none;align-items:center;gap:8px;padding:5px 13px;border-radius:99px;cursor:pointer;background:rgba(9,16,28,0.94);border:1.5px solid #52b7ff;color:#eef6ff;font-size:11.5px;font-weight:700;box-shadow:0 8px 24px rgba(0,0,0,0.62)}.apt-prompt.show{display:flex}.apt-prompt span.k{background:#1c3b5e;border:1px solid #52b7ff;border-radius:5px;padding:1px 6px;color:#8ef0ff}";
      document.head.appendChild(s);
    }

    const toolbar = document.querySelector(".toolbar-top");
    let toggleBtn = document.getElementById("btn-apt-toggle");
    if (!toggleBtn) {
      toggleBtn = document.createElement("button"); toggleBtn.id = "btn-apt-toggle"; toggleBtn.textContent = "Apartment";
      toggleBtn.title = "Toggle Twin Baunatal Apartments (3A/3B) & Shared Stairwell (1:1 Interactive 3D)";
      if (toolbar) { const seg = document.createElement("div"); seg.className = "seg"; seg.id = "apt-toggle-seg"; seg.appendChild(toggleBtn); toolbar.appendChild(seg); }
      else { toggleBtn.style.cssText = "position:fixed;top:10px;left:10px;z-index:50;padding:5px 10px;border-radius:6px;"; document.body.appendChild(toggleBtn); }
    }
    toggleBtn.addEventListener("click", () => {
      if (typeof window !== "undefined" && typeof window.bsSetWorkspaceMode === "function") {
        window.bsSetWorkspaceMode(apt.enabled ? "atlas" : "apartment");
      } else {
        toggleApartment();
      }
    });

    const vp = document.querySelector(".viewport-wrap") || document.body;
    const root = document.createElement("div"); root.id = "bs-apt-root";
    const featPreset = CAMERA_PRESETS[0];
    const subPresets = CAMERA_PRESETS.slice(1);
    root.innerHTML =
      '<div class="apt-panel" id="apt-panel">' +
        '<div class="apt-hdr"><span class="apt-title">Twin Apts 3A/3B + Stairwell</span><span class="apt-hdr-r"><span class="apt-room" id="apt-room-lbl">Living</span><button class="apt-coll-btn" id="apt-collapse-btn" title="Collapse Apartment HUD">-</button></span></div>' +
        '<div class="apt-body">' +
        '<div class="apt-cam-box" id="apt-cam-box">' +
          '<button class="apt-cam-btn feat" data-campreset="' + featPreset.id + '" title="' + featPreset.title + '">Cutaway: ' + featPreset.label + '</button>' +
          '<div class="apt-cam-sub">' + subPresets.map((p) => '<button class="apt-cam-btn" data-campreset="' + p.id + '" title="' + p.title + '">' + p.label + '</button>').join("") + '</div>' +
        '</div>' +
        '<button class="apt-ai-pill" id="apt-ai-pill"><span id="apt-ai-txt">Manual WASD Control</span><span class="tag">[F9] Switch</span></button>' +
        '<div class="apt-row"><span style="color:#9eb4d2">Clock: <strong id="apt-clock" style="color:#fff">09:00</strong></span><div style="display:flex;gap:3px"><button class="apt-btn" id="apt-ff-30">+30m</button><button class="apt-btn" id="apt-ff-60">+60m</button><button class="apt-btn on" id="apt-cutaway">Cutaway</button></div></div>' +
        '<div class="apt-meters">' + meterHtml("hyd", "Hydration", "#52b7ff") + meterHtml("stom", "Stomach H2O", "#38bdf8") + meterHtml("blad", "Bladder", "#f5b942") + meterHtml("rect", "Rectal Stool", "#c08457") + meterHtml("wet", "Skin Wet", "#60a5fa") + meterHtml("seb", "Skin Sebum", "#eab308") + meterHtml("oral", "Oral Clean", "#34d399") + meterHtml("peri", "Bidet Clean", "#38bdf8") + meterHtml("fat", "Fatigue", "#a78bfa") + meterHtml("gls", "Water Glass", "#22d3ee") + '</div>' +
        '<div class="apt-toilet" id="apt-toilet-box"><div class="apt-row"><strong style="color:#bfe4ff">Toilet &amp; Bidet Controls</strong><span id="apt-flow-lbl" style="color:#8ef0ff;font-size:9.3px">Idle</span></div>' +
          '<div class="apt-row"><button class="apt-btn warn" id="apt-strain-u">Strain: Urinate [H]</button><button class="apt-btn warn" id="apt-strain-d">Strain: Defecate</button></div>' +
          '<div><div class="apt-ml"><span>Bristol Stool Scale</span><strong id="apt-bristol-lbl">Type 4</strong></div><input type="range" id="apt-bristol-sl" min="1" max="7" step="1" value="4" /></div>' +
          '<div class="apt-row"><button class="apt-btn flush" id="apt-bidet-btn">Bidet Wash</button><button class="apt-btn flush" id="apt-flush-btn">Flush [F]</button><button class="apt-btn" id="apt-stand-btn">Stand [E]</button></div></div>' +
        '<div class="apt-chips" id="apt-chips">' + SMART_OBJECTS.map((o) => '<button class="apt-chip" data-oid="' + o.id + '">' + o.name + '</button>').join("") + '</div>' +
        '<div class="apt-msg" id="apt-msg"></div></div></div>' +
      '<button class="apt-prompt" id="apt-prompt"><span class="k">E</span><span id="apt-prompt-txt">Interact</span></button>';
    vp.appendChild(root);

    const $ = (id) => document.getElementById(id);
    hud = { toggleBtn, panel: $("apt-panel"), collapseBtn: $("apt-collapse-btn"), camBox: $("apt-cam-box"), roomLbl: $("apt-room-lbl"), aiPill: $("apt-ai-pill"), aiTxt: $("apt-ai-txt"), clock: $("apt-clock"), cutawayBtn: $("apt-cutaway"), toiletBox: $("apt-toilet-box"), flowLbl: $("apt-flow-lbl"), strainU: $("apt-strain-u"), strainD: $("apt-strain-d"), bristolSl: $("apt-bristol-sl"), bristolLbl: $("apt-bristol-lbl"), msg: $("apt-msg"), prompt: $("apt-prompt"), promptTxt: $("apt-prompt-txt") };
    if (hud.collapseBtn) hud.collapseBtn.addEventListener("click", () => setHudCollapsed());
    if (hud.camBox) {
      hud.camBox.addEventListener("click", (e) => {
        const b = e.target.closest("button[data-campreset]");
        if (b) setCameraPreset(b.getAttribute("data-campreset"));
      });
    }
    hud.aiPill.addEventListener("click", () => setAutonomousAI());
    $("apt-ff-30").addEventListener("click", () => { advanceMetabolicMinutes(30); syncHudDom(true); });
    $("apt-ff-60").addEventListener("click", () => { advanceMetabolicMinutes(60); syncHudDom(true); });
    hud.cutawayBtn.addEventListener("click", () => { apt.cutawayWalls = !apt.cutawayWalls; hud.cutawayBtn.classList.toggle("on", apt.cutawayWalls); });
    hud.strainU.addEventListener("click", () => { setStrain("urinate", !apt.strainUrinate); syncHudDom(true); });
    hud.strainD.addEventListener("click", () => { setStrain("defecate", !apt.strainDefecate); syncHudDom(true); });
    hud.bristolSl.addEventListener("input", (e) => { setBristolScale(parseInt(e.target.value, 10)); syncHudDom(true); });
    $("apt-bidet-btn").addEventListener("click", () => { triggerContextAction("bidet"); syncHudDom(true); });
    $("apt-flush-btn").addEventListener("click", () => { flushToilet(); syncHudDom(true); });
    $("apt-stand-btn").addEventListener("click", () => { standUp(); syncHudDom(true); });
    hud.prompt.addEventListener("click", () => { triggerContextAction(); syncHudDom(true); });
    $("apt-chips").addEventListener("click", (e) => { const b = e.target.closest("button[data-oid]"); if (b) { apt.autonomousAI = false; apt.aiGoal = null; triggerContextAction(b.getAttribute("data-oid")); syncHudDom(true); } });
  }

  function syncHudDom(force) {
    if (!hud) return;
    const now = (typeof performance !== "undefined") ? performance.now() : Date.now();
    if (!force && now - lastHudSyncMs < 110) return;
    lastHudSyncMs = now;
    hud.toggleBtn.classList.toggle("active", apt.enabled); hud.panel.classList.toggle("show", apt.enabled);
    if (!apt.enabled) { hud.prompt.classList.remove("show"); return; }

    hud.roomLbl.textContent = (ROOM_META[apt.room] || ROOM_META.living).label;
    if (hud.camBox) {
      hud.camBox.querySelectorAll("button[data-campreset]").forEach((b) => {
        b.classList.toggle("active", b.getAttribute("data-campreset") === activeCameraPreset);
      });
    }
    hud.aiPill.classList.toggle("ai-on", apt.autonomousAI);
    hud.aiTxt.textContent = apt.autonomousAI ? "Autonomous AI Living" : "Manual WASD Control";
    hud.clock.textContent = fmtClock(apt.simClockMin); hud.cutawayBtn.classList.toggle("on", apt.cutawayWalls);

    const setM = (id, pct, txt) => { const v = document.getElementById("apt-v-" + id), b = document.getElementById("apt-b-" + id); if (v) v.textContent = txt; if (b) b.style.width = clamp(pct, 0, 100).toFixed(1) + "%"; };
    setM("hyd", apt.hydration * 100, Math.round(apt.hydration * 100) + "%"); setM("stom", apt.stomachWaterMl / 6, Math.round(apt.stomachWaterMl) + " mL");
    setM("blad", (apt.bladderMl / apt.bladderCapacityMl) * 100, Math.round(apt.bladderMl) + " mL (" + Math.round(apt.bladderUrge * 100) + "%)");
    setM("rect", apt.rectalStoolMl / 3.5, Math.round(apt.rectalStoolMl) + " mL"); setM("wet", apt.skinWetness * 100, Math.round(apt.skinWetness * 100) + "%");
    setM("seb", apt.skinSebum * 100, Math.round(apt.skinSebum * 100) + "%"); setM("oral", apt.oralHygiene * 100, Math.round(apt.oralHygiene * 100) + "%");
    setM("peri", apt.perinealClean * 100, Math.round(apt.perinealClean * 100) + "%"); setM("fat", apt.fatigue * 100, Math.round(apt.fatigue * 100) + "%");
    setM("gls", (apt.glassWaterMl / apt.glassMaxMl) * 100, Math.round(apt.glassWaterMl) + " mL");

    const near = getNearestObject(apt.charX, apt.charZ);
    const showT = apt.seatedObject === "toilet" || (near && (near.id === "toilet" || near.id === "bidet") && near.inRange);
    hud.toiletBox.classList.toggle("show", Boolean(showT));
    if (showT) {
      hud.bristolLbl.textContent = (BRISTOL_PROFILES[apt.bristolScale] || BRISTOL_PROFILES[4]).name;
      hud.bristolSl.value = String(apt.bristolScale);
      hud.strainU.classList.toggle("on", apt.strainUrinate || apt.strainKeyHeld); hud.strainD.classList.toggle("on", apt.strainDefecate);
      hud.flowLbl.textContent = apt.toiletBowlState.flushing ? "Flushing..." : (apt.urineFlowMlPerSec > 0.5 ? "Q=" + apt.urineFlowMlPerSec.toFixed(1) + " mL/s" : (apt.stoolFlowMlPerSec > 0.5 ? "Type " + apt.bristolScale : "U:" + Math.round(apt.toiletBowlState.urineMl) + " / S:" + Math.round(apt.toiletBowlState.stoolMl) + " mL"));
    }
    hud.msg.textContent = apt.statusMessage;
    if (near && near.inRange) { hud.prompt.classList.add("show"); hud.promptTxt.textContent = near.prompt.replace(/^\[E\]\s*/, ""); }
    else hud.prompt.classList.remove("show");
  }

  function bindBrowserEvents() {
    if (typeof window === "undefined" || typeof document === "undefined") return;
    window.addEventListener("keydown", (e) => {
      if (!apt.enabled) return;
      const ae = document.activeElement;
      if (ae && (ae.tagName === "INPUT" || ae.tagName === "TEXTAREA" || ae.tagName === "SELECT")) return;
      if (e.code === "F9" && !e.repeat) { e.preventDefault(); e.stopImmediatePropagation(); setAutonomousAI(); return; }
      if (e.code === "KeyE" && !e.repeat) {
        const near = getNearestObject(apt.charX, apt.charZ);
        if (apt.seatedObject || (near && near.inRange)) { e.preventDefault(); e.stopImmediatePropagation(); apt.autonomousAI = false; apt.aiGoal = null; triggerContextAction(); syncHudDom(true); }
        return;
      }
      if (e.code === "KeyH" && apt.seatedObject === "toilet") { e.preventDefault(); e.stopImmediatePropagation(); apt.strainKeyHeld = true; syncHudDom(true); return; }
      if (e.code === "KeyF" && !e.repeat) {
        const near = getNearestObject(apt.charX, apt.charZ);
        if (apt.seatedObject === "toilet" || (near && near.id === "toilet" && near.inRange)) { e.preventDefault(); e.stopImmediatePropagation(); flushToilet(); syncHudDom(true); }
        return;
      }
      if (e.code === "KeyW" || e.code === "KeyS" || e.code === "KeyA" || e.code === "KeyD") {
        if (apt.autonomousAI) setAutonomousAI(false);
        if (apt.seatedObject) { standUp(); syncHudDom(true); }
      }
    }, true);
    window.addEventListener("keyup", (e) => { if (e.code === "KeyH") { apt.strainKeyHeld = false; syncHudDom(true); } });
    let dx0 = 0, dy0 = 0; const cvs = document.getElementById("glcanvas");
    if (cvs) {
      cvs.addEventListener("mousedown", (e) => { if (e.button === 0) { dx0 = e.clientX; dy0 = e.clientY; } });
      cvs.addEventListener("mouseup", (e) => {
        if (!apt.enabled || e.button !== 0 || Math.hypot(e.clientX - dx0, e.clientY - dy0) >= 5) return;
        if (typeof state !== "undefined" && state.rulerMode) return;
        const hit = pickObjectAtScreen(e.clientX, e.clientY);
        if (hit) { apt.autonomousAI = false; apt.aiGoal = null; triggerContextAction(hit.id); syncHudDom(true); }
      });
    }
  }

  // ============================================================================
  // 6. Public Hooks (window.bsApartmentWorld)
  // ============================================================================
  function toggleApartment(forceOn) {
    const next = (typeof forceOn === "boolean") ? forceOn : !apt.enabled;
    const changed = (next !== apt.enabled);
    apt.enabled = next;
    if (!apt.enabled) {
      apt.autonomousAI = false; apt.aiGoal = null;
      apt.seatedObject = null; apt.activeAction = null;
      apt.strainUrinate = apt.strainDefecate = apt.strainKeyHeld = false;
      apt.valsalvaStrain01 = apt.urineFlowMlPerSec = apt.stoolFlowMlPerSec = 0;
    }
    if (typeof state !== "undefined" && changed) {
      if (apt.enabled) {
        apt.cutawayWalls = true;
        if (state.sexMode === "quartet" || state.sexMode === "compare") { apt.prevSexMode = state.sexMode; state.sexMode = "female"; state.sexMorph = 0; state._lastCmpSig = ""; }
        if (state.camMode === "fly" && typeof setCamMode === "function") setCamMode("orbit");
        // Elevated 3/4 South-West cutaway framing Hannah + Living Studio + Oak Parquet + Balcony
        activeCameraPreset = "living";
        state.targetYaw = -0.34; state.targetPitch = 0.72; state.targetDist = 6.9;
        while (state.yaw - state.targetYaw > Math.PI) state.yaw -= Math.PI * 2;
        while (state.yaw - state.targetYaw < -Math.PI) state.yaw += Math.PI * 2;
        state.targetPanX = apt.charX; state.targetPanY = 0.14; state.targetPanZ = apt.charZ;
      } else if (apt.prevSexMode) { state.sexMode = apt.prevSexMode; apt.prevSexMode = null; state._lastCmpSig = ""; }
    }
    if (apt.enabled && typeof window !== "undefined") {
      if (typeof window.bsRealtimeActionSetEnabled === "function") {
        if (!window.bsRealtimeActionActive || !window.bsRealtimeActionActive()) window.bsRealtimeActionSetEnabled(true);
      } else if (typeof window.bsRealtimeToggleWasd === "function") {
        if (!window.bsRealtimeActionActive || !window.bsRealtimeActionActive()) window.bsRealtimeToggleWasd(true);
      }
    }
    syncHudDom(true);
    if (typeof window !== "undefined" && typeof window.bsSyncWorkspaceModeFromState === "function") {
      window.bsSyncWorkspaceModeFromState();
    }
    return apt.enabled;
  }

  function tick(rawDt, charState) {
    const dt = clamp(finiteOr(rawDt, 1 / 60), 0.0005, 0.1);
    apt.simTime += dt;
    if (apt.autonomousAI) stepAutonomousAI(dt);
    else {
      let src = charState || null;
      if (!src && typeof window !== "undefined" && window.bsRealtimeActionController && window.bsRealtimeActionController.active) {
        const rt = window.bsRealtimeActionController; src = { x: rt.worldX, z: rt.worldZ, yawDeg: rt.worldYawDeg, _rt: rt };
      }
      if (src) {
        if (apt.seatedObject) { const so = SMART_OBJ_MAP.get(apt.seatedObject); if (so) { apt.charX = so.seatX; apt.charZ = so.seatZ; apt.charYawDeg = so.yawDeg; } }
        else { const res = resolveWalkPosition(src.x, src.z, DEFAULT_CHAR_RADIUS); apt.charX = res.x; apt.charZ = res.z; if (Number.isFinite(src.yawDeg)) apt.charYawDeg = src.yawDeg; }
        if (src._rt) { src._rt.worldX = apt.charX; src._rt.worldZ = apt.charZ; src._rt.worldYawDeg = apt.charYawDeg; }
        else if (charState && typeof charState === "object") { charState.x = apt.charX; charState.z = apt.charZ; charState.yawDeg = apt.charYawDeg; }
      }
    }
    stepPhysiology(dt); syncHudDom(false);
    return getPhysiologyState();
  }

  function getPhysiologyState() {
    const b = apt.toiletBowlState;
    return {
      enabled: apt.enabled, autonomousAI: apt.autonomousAI, room: apt.room, roomLabel: (ROOM_META[apt.room] || ROOM_META.living).label,
      simClockMin: apt.simClockMin, charX: apt.charX, charZ: apt.charZ, charYawDeg: apt.charYawDeg,
      hydration: apt.hydration, stomachWaterMl: apt.stomachWaterMl, bladderMl: apt.bladderMl, bladderCapacityMl: apt.bladderCapacityMl,
      bladderUrge: apt.bladderUrge, urineOsmolarityMosm: apt.urineOsmolarityMosm, rectalStoolMl: apt.rectalStoolMl, bowelUrge: apt.bowelUrge,
      bristolScale: apt.bristolScale, skinWetness: apt.skinWetness, skinSebum: apt.skinSebum, oralHygiene: apt.oralHygiene, perinealClean: apt.perinealClean,
      fatigue: apt.fatigue, glassWaterMl: apt.glassWaterMl, showerOn: apt.showerOn, seatedObject: apt.seatedObject, activeAction: apt.activeAction,
      valsalvaStrain01: apt.valsalvaStrain01, urineFlowMlPerSec: apt.urineFlowMlPerSec, stoolFlowMlPerSec: apt.stoolFlowMlPerSec,
      toiletBowlState: { waterLevel01: b.waterLevel01, urineMl: b.urineMl, stoolMl: b.stoolMl, stoolBristol: b.stoolBristol, tintRgba: b.tintRgba.slice(), ripple01: b.ripple01, flushing: b.flushing, flushProgress01: b.flushProgress01, lidOpen01: b.lidOpen01, stoolPieceCount: b.stoolPieces.length },
    };
  }

  function resetState() { const was = apt.enabled; apt = createInitialState(); apt.enabled = was; refreshDerivedPhysiology(); syncHudDom(true); return getPhysiologyState(); }

  const api = {
    init: initWebGL, toggleApartment, isEnabled: () => apt.enabled, tick, render: renderApartment,
    resolveWalk: resolveWalkPosition, resolveWalkPosition, triggerContextAction, getNearestObject, getPhysiologyState,
    getRoomAt, getSmartObjects: () => SMART_OBJECTS.slice(), getPoseOverride,
    setCutawayWalls: (on) => { apt.cutawayWalls = Boolean(on); syncHudDom(true); return apt.cutawayWalls; },
    isCutawayWalls: () => apt.cutawayWalls,
    setAutonomousAI, isAutonomousAI: () => apt.autonomousAI,
    fastForwardMinutes: (m) => { advanceMetabolicMinutes(m); syncHudDom(true); return getPhysiologyState(); },
    setStrain, setBristolScale, flushToilet, refillWaterGlass, standUp, pickObjectAtScreen, resetState,
    setHudCollapsed, isHudCollapsed: () => hudCollapsed,
    setCameraPreset, getCameraPresets: () => CAMERA_PRESETS.map((p) => ({ ...p })),
    buildStaticApartmentMeshes, buildDynamicApartmentMeshes,
  };

  if (typeof window !== "undefined") {
    window.bsApartmentWorld = api;
    if (typeof document !== "undefined") {
      const boot = () => { mountHudDom(); bindBrowserEvents(); };
      if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot); else boot();
    }
  }
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})();
