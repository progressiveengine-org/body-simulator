// SPDX-License-Identifier: AGPL-3.0-only
// Biomechanically-Realistic 10-Finger Tendon Solver, 38-Bone WebGL2 Skinning &
// Dual-Hand Multitasking Keyboard+Mouse Controller (1:1 parity with C++23 bs::physics)
(function () {
  "use strict";

  const DEG2RAD = Math.PI / 180.0;
  const TOTAL_FINGERS = 10;
  const FDP_DIP_RATIO = 0.67, DIP_FREE_MAX_DEG = 78.0, DIP_CONTACT_MIN_DEG = -18.0, DIP_CONTACT_MAX_DEG = 85.0;
  const POWER_MCP_MAX = 82.0, POWER_PIP_MAX = 100.0, HOOK_MCP_MAX = 12.0, HOOK_PIP_MAX = 105.0;
  const INTRINSIC_MCP_MAX = 88.0, INTRINSIC_PIP_MAX = 4.0;
  const THUMB_CMC_OPP_MAX = 62.0, THUMB_CMC_ABD_MAX = 48.0, THUMB_CMC_PRON_RATIO = 0.68, THUMB_CMC_PRON_MAX = 42.0;
  const THUMB_MCP_POWER = 48.0, THUMB_MCP_INTRINSIC = 58.0, THUMB_MCP_HOOK = 12.0;
  const THUMB_IP_POWER = 64.0, THUMB_IP_HOOK = 74.0, THUMB_IP_INTRINSIC = 4.0;
  const APLEY_NEIGHBOR_THR = 0.75, APLEY_MAX_RING_GAP_DEG = 38.0;
  const WRIST_FLEX_MIN = -68.0, WRIST_FLEX_MAX = 72.0, WRIST_DEV_MIN = -20.0, WRIST_DEV_MAX = 32.0;
  const FOREARM_PRON_MIN = -80.0, FOREARM_PRON_MAX = 85.0, ELBOW_SWIVEL_MIN = -75.0, ELBOW_SWIVEL_MAX = 75.0;

  const MAX_DIGIT_SPREAD_DEG = [22.0, 12.0, 15.0, 24.0];
  const DIGIT_SHORT = ["T", "I", "M", "R", "P"];
  const DIGIT_NAMES = ["Thumb", "Index", "Middle", "Ring", "Little"];

  // Inter-finger flexor enslaving matrix [dst][src] (juncturae tendinum + shared FDP belly).
  const FLEX_ENSLAVING = [
    [0.00, 0.02, 0.00, 0.00, 0.00], // Thumb  (>=98% independent)
    [0.01, 0.00, 0.03, 0.01, 0.00], // Index  (>=95% independent)
    [0.00, 0.05, 0.00, 0.22, 0.06], // Middle (pulled 0.22 by Ring)
    [0.00, 0.02, 0.24, 0.00, 0.26], // Ring   (pulled 0.24 by Mid, 0.26 by Little)
    [0.00, 0.00, 0.05, 0.30, 0.00], // Little (pulled 0.30 by Ring)
  ];

  const DIGIT_CODES = ["Digit1", "Digit2", "Digit3", "Digit4", "Digit5", "Digit6", "Digit7", "Digit8", "Digit9", "Digit0"];
  const DIGIT_KEY_LABELS = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "0"];
  const LAYOUT_MIRROR = [4, 3, 2, 1, 0, 5, 6, 7, 8, 9];
  const LAYOUT_LINEAR = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];

  const clamp = (v, lo, hi) => (v < lo ? lo : (v > hi ? hi : v));
  const finiteOr = (v, fb = 0.0) => (Number.isFinite(v) ? v : fb);
  const clamp01 = (v) => clamp(finiteOr(v, 0.0), 0.0, 1.0);
  const lerp = (a, b, t) => a + (b - a) * t;

  function dampSpring(cur, vel, tgt, dt, smoothTime) {
    const safeDt = clamp(finiteOr(dt, 1 / 60), 0.0005, 0.05);
    const omega = 2.0 / Math.max(0.015, smoothTime), x = omega * safeDt;
    const expF = 1.0 / (1.0 + x + 0.48 * x * x + 0.235 * x * x * x);
    const ch = cur - tgt, tmp = (vel + omega * ch) * safeDt;
    return [finiteOr(tgt + (ch + tmp) * expF, tgt), finiteOr((vel - omega * tmp) * expF, 0.0)];
  }

  function makeFingerInput(curl = 0.0, balance = 0.0, spread = 0.0, contact = 0.0, dipDelta = 0.0) {
    return {
      curl01: clamp01(curl), muscleBalance: clamp(finiteOr(balance), -1.0, 1.0),
      spreadS11: clamp(finiteOr(spread), -1.0, 1.0), externalTipContact01: clamp01(contact),
      contactDipDeltaDeg: clamp(finiteOr(dipDelta), -30.0, 25.0),
    };
  }
  const cloneFinger = (f) => makeFingerInput(f.curl01, f.muscleBalance, f.spreadS11, f.externalTipContact01, f.contactDipDeltaDeg);

  function makeGripPreset(id) {
    if (id === "fist") return [makeFingerInput(0.86, 0.05, 0.82), makeFingerInput(1), makeFingerInput(1), makeFingerInput(1), makeFingerInput(1)];
    if (id === "pinch") return [makeFingerInput(0.54, -0.15, 0.94, 0.25, -4), makeFingerInput(0.60, 0.08, -0.12, 0.25, -3), makeFingerInput(0.36, 0, 0.06), makeFingerInput(0.46, 0, -0.04), makeFingerInput(0.56, 0, -0.10)];
    if (id === "point") return [makeFingerInput(0.66, 0, 0.72), makeFingerInput(0, 0, 0.04), makeFingerInput(0.96), makeFingerInput(0.98), makeFingerInput(0.98)];
    if (id === "tabletop") return [makeFingerInput(0.48, -0.85, 0.42), makeFingerInput(0.95, -1), makeFingerInput(0.95, -1), makeFingerInput(0.95, -1), makeFingerInput(0.95, -1)];
    if (id === "hook") return [makeFingerInput(0.26, 0.50, 0.30), makeFingerInput(0.96, 1), makeFingerInput(0.96, 1), makeFingerInput(0.96, 1), makeFingerInput(0.96, 1)];
    return [makeFingerInput(0.14, 0, 0.12), makeFingerInput(0.16, 0, 0.08), makeFingerInput(0.22), makeFingerInput(0.28, 0, -0.05), makeFingerInput(0.34, 0, -0.10)];
  }

  // Exact 1:1 biomechanical hand tendon solver mirroring C++ solve_single_hand_biomech.
  function solveSingleHandBiomech(side, rawFingers, rawWrist) {
    const wrist = {
      flexionDeg: clamp(finiteOr(rawWrist.flexionDeg), WRIST_FLEX_MIN, WRIST_FLEX_MAX),
      deviationDeg: clamp(finiteOr(rawWrist.deviationDeg), WRIST_DEV_MIN, WRIST_DEV_MAX),
      pronationDeg: clamp(finiteOr(rawWrist.pronationDeg), FOREARM_PRON_MIN, FOREARM_PRON_MAX),
      tenodesisGain: clamp(finiteOr(rawWrist.tenodesisGain, 0.10), 0.0, 0.25),
    };
    const inp = rawFingers.map(cloneFinger);
    const tenodesisBias = (-wrist.flexionDeg / 68.0) * wrist.tenodesisGain;

    // 1. Inter-finger flexor enslaving (juncturae tendinum + shared FDP belly)
    const cEff = [0, 0, 0, 0, 0], bEff = [0, 0, 0, 0, 0], enslaveDelta = [0, 0, 0, 0, 0];
    for (let i = 0; i < 5; ++i) {
      const ci = inp[i].curl01;
      let pull = 0.0, pullBalSum = 0.0;
      for (let j = 0; j < 5; ++j) {
        if (i === j || FLEX_ENSLAVING[i][j] <= 0.0) continue;
        const contrib = FLEX_ENSLAVING[i][j] * Math.max(0.0, inp[j].curl01 - ci);
        pull += contrib; pullBalSum += contrib * inp[j].muscleBalance;
      }
      const baseC = (i === 0) ? ci : clamp01(ci + tenodesisBias * (1.0 - 0.5 * ci));
      const ec = clamp01(baseC + pull);
      cEff[i] = ec; enslaveDelta[i] = Math.max(0.0, ec - baseC);
      bEff[i] = (pull > 1e-4 && ec > 1e-4)
        ? clamp(lerp(inp[i].muscleBalance, pullBalSum / pull, clamp(pull / ec, 0.0, 0.75)), -1.0, 1.0)
        : inp[i].muscleBalance;
    }

    const fingers = new Array(5);
    // 2. Thumb (0): 3-DoF CMC saddle + MCP + IP
    {
      const c = cEff[0], b = bEff[0], sp = inp[0].spreadS11;
      const oppBase = 34.0 * c, abdBase = 12.0 + 26.0 * c;
      const cmcOpp = clamp(sp >= 0 ? lerp(oppBase, THUMB_CMC_OPP_MAX, sp) : oppBase * (1 + sp), 0, THUMB_CMC_OPP_MAX);
      const cmcAbd = clamp(sp >= 0 ? lerp(abdBase, THUMB_CMC_ABD_MAX, sp) : lerp(abdBase, 4.0, -sp), 0, THUMB_CMC_ABD_MAX);
      const cmcPron = clamp(cmcOpp * THUMB_CMC_PRON_RATIO, 0, THUMB_CMC_PRON_MAX);
      const mcpMax = b >= 0 ? lerp(THUMB_MCP_POWER, THUMB_MCP_HOOK, b) : lerp(THUMB_MCP_POWER, THUMB_MCP_INTRINSIC, -b);
      const ipMax = b >= 0 ? lerp(THUMB_IP_POWER, THUMB_IP_HOOK, b) : lerp(THUMB_IP_POWER, THUMB_IP_INTRINSIC, -b);
      const mcpDeg = clamp(c * mcpMax, 0, THUMB_MCP_INTRINSIC);
      const ipFree = clamp(c * ipMax, 0, THUMB_IP_HOOK);
      const k = inp[0].externalTipContact01;
      const ipDeg = k <= 0 ? ipFree : clamp(ipFree + inp[0].contactDipDeltaDeg * k, -24, 82);
      fingers[0] = {
        digit: 0, isThumb: true, cmcOppositionDeg: cmcOpp, cmcAbductionDeg: cmcAbd, cmcPronationDeg: cmcPron,
        mcpFlexDeg: mcpDeg, pipFlexDeg: 0, dipFlexDeg: 0, ipFlexDeg: ipDeg, mcpSpreadDeg: 0,
        effectiveCurl01: c, effectiveBalance: b, enslavedCurlDelta: enslaveDelta[0],
        collateralSpreadScale: 1, dipCoupledDeg: ipFree, dipContactOffsetDeg: ipDeg - ipFree, apleyRingCapActive: false,
      };
    }

    // 3. Digits 2..5 (Index..Little): Intrinsic Plus <-> Power Curl <-> Extrinsic Hook
    for (let f = 1; f < 5; ++f) {
      const c = cEff[f], b = bEff[f];
      const mcpMax = b >= 0 ? lerp(POWER_MCP_MAX, HOOK_MCP_MAX, b) : lerp(POWER_MCP_MAX, INTRINSIC_MCP_MAX, -b);
      const pipMax = b >= 0 ? lerp(POWER_PIP_MAX, HOOK_PIP_MAX, b) : lerp(POWER_PIP_MAX, INTRINSIC_PIP_MAX, -b);
      fingers[f] = {
        digit: f, isThumb: false, cmcOppositionDeg: 0, cmcAbductionDeg: 0, cmcPronationDeg: 0,
        mcpFlexDeg: clamp(c * mcpMax, 0, 92), pipFlexDeg: clamp(c * pipMax, 0, 108),
        dipFlexDeg: 0, ipFlexDeg: 0, mcpSpreadDeg: 0, effectiveCurl01: c, effectiveBalance: b,
        enslavedCurlDelta: enslaveDelta[f], collateralSpreadScale: 1,
        dipCoupledDeg: 0, dipContactOffsetDeg: 0, apleyRingCapActive: false,
      };
    }

    // 4. Apley / Juncturae Tendinum Ring Extension Cap when BOTH Middle & Little > 0.75
    let apleyRingCapped = false;
    const minML = Math.min(inp[2].curl01, inp[4].curl01);
    if (minML > APLEY_NEIGHBOR_THR) {
      const mcpFloor = Math.max(0, Math.min(fingers[2].mcpFlexDeg, fingers[4].mcpFlexDeg) - APLEY_MAX_RING_GAP_DEG);
      const pipFloor = Math.max(0, Math.min(fingers[2].pipFlexDeg, fingers[4].pipFlexDeg) - APLEY_MAX_RING_GAP_DEG);
      const ring = fingers[3];
      if (ring.mcpFlexDeg < mcpFloor || ring.pipFlexDeg < pipFloor) {
        ring.mcpFlexDeg = Math.max(ring.mcpFlexDeg, mcpFloor);
        ring.pipFlexDeg = Math.max(ring.pipFlexDeg, pipFloor);
        ring.effectiveCurl01 = Math.max(ring.effectiveCurl01, minML - 0.35);
        ring.apleyRingCapActive = true;
        apleyRingCapped = true;
      }
    }

    // 5. Strict FDP / Landsmeer DIP coupling + MCP collateral spread attenuation (`cos(mcp_rad)`)
    let maxFreeErr = 0.0;
    for (let f = 1; f < 5; ++f) {
      const fp = fingers[f], dipCoupled = clamp(FDP_DIP_RATIO * fp.pipFlexDeg, 0, DIP_FREE_MAX_DEG);
      const k = inp[f].externalTipContact01;
      if (k <= 0.0) {
        fp.dipFlexDeg = dipCoupled; fp.dipContactOffsetDeg = 0;
        maxFreeErr = Math.max(maxFreeErr, Math.abs(fp.dipFlexDeg - dipCoupled));
      } else {
        fp.dipFlexDeg = clamp(dipCoupled + inp[f].contactDipDeltaDeg * k, DIP_CONTACT_MIN_DEG, DIP_CONTACT_MAX_DEG);
        fp.dipContactOffsetDeg = fp.dipFlexDeg - dipCoupled;
      }
      fp.dipCoupledDeg = dipCoupled;
      const cScale = Math.max(0, Math.cos(clamp(fp.mcpFlexDeg, 0, 90) * DEG2RAD));
      fp.collateralSpreadScale = cScale;
      fp.mcpSpreadDeg = inp[f].spreadS11 * MAX_DIGIT_SPREAD_DEG[f - 1] * cScale;
    }
    return { side, fingers, wrist, apleyRingCapped, maxFreeErr };
  }

  // ============================================================================
  // Stateful 60 FPS Dual-Hand Multitasking Controller
  // ============================================================================
  function createHandFingerController() {
    const mkSide = () => {
      const rel = makeGripPreset("relaxed");
      return {
        targetFingers: rel.map(cloneFinger), curFingers: rel.map(cloneFinger),
        vel: Array.from({ length: 5 }, () => ({ c: 0, b: 0, s: 0, k: 0, d: 0 })),
        targetWrist: { flexionDeg: 0, deviationDeg: 0, pronationDeg: 0, tenodesisGain: 0.10 },
        curWrist: { flexionDeg: 0, deviationDeg: 0, pronationDeg: 0, tenodesisGain: 0.10 },
        velWrist: [0, 0, 0],
        manualReachActive: false, pinned: false, elbowSwivelDeg: 0.0,
        targetCharLocalPos: [0, 1.0, 0.25], pinWorldPos: [0, 1.0, 0.25], pinHandRot: [0, 0, 0],
        pinnedFingers: rel.map(cloneFinger),
        lastWristCharLocal: [0, 1.0, 0.1], lastShoulderCharLocal: [0, 1.38, 0.0], lastArmReachLen: 0.56,
        solved: null,
      };
    };

    const ctrl = {
      active: false, mirrorLayout: true, activeHand: 1, selected: new Set([5, 6, 7, 8, 9]),
      hands: [mkSide(), mkSide()], surfaceContactTest: false, presetName: ["Relaxed", "Relaxed"],
      reachHeldSide: -1, dragMode: "none", dragLastX: 0, dragLastY: 0,
      lastSnap: { floorSnapY: 0, x: 0, z: 0, yawDeg: 0 },
      _hasCustomPose: false, _hudDirty: true, _lastHudMs: 0,

      isActive() { return ctrl.active; },
      isPoseActive() {
        return ctrl.active || ctrl._hasCustomPose || ctrl.hands[0].pinned || ctrl.hands[1].pinned ||
          ctrl.hands[0].manualReachActive || ctrl.hands[1].manualReachActive;
      },
      getLayoutMap() { return ctrl.mirrorLayout ? LAYOUT_MIRROR : LAYOUT_LINEAR; },
      digitCodeToFinger(code) { const i = DIGIT_CODES.indexOf(code); return i < 0 ? -1 : ctrl.getLayoutMap()[i]; },
      fingerToDigitLabel(gIdx) { const i = ctrl.getLayoutMap().indexOf(gIdx); return i >= 0 ? DIGIT_KEY_LABELS[i] : "?"; },

      setActive(on) {
        const next = Boolean(on);
        if (next === ctrl.active) return ctrl.active;
        ctrl.active = next; ctrl.reachHeldSide = -1; ctrl.dragMode = "none";
        if (next) {
          ctrl._hasCustomPose = true;
          if (typeof state !== "undefined" && state.currentMeshKey !== "FullSkeleton206" && typeof selectMeshKey === "function") {
            selectMeshKey("FullSkeleton206", { name: "Complete 206-Bone Rigged CT Skeleton" });
          }
        }
        ctrl._hudDirty = true; updateHandHudDom(true); syncExternalHandButton();
        return ctrl.active;
      },
      toggleActive() { return ctrl.setActive(!ctrl.active); },
      toggleNumberingLayout() { ctrl.mirrorLayout = !ctrl.mirrorLayout; ctrl._hudDirty = true; updateHandHudDom(true); },

      selectFinger(gIdx, multiToggle = false) {
        if (gIdx < 0 || gIdx >= TOTAL_FINGERS) return;
        if (multiToggle) {
          if (ctrl.selected.has(gIdx) && ctrl.selected.size > 1) ctrl.selected.delete(gIdx);
          else ctrl.selected.add(gIdx);
        } else { ctrl.selected.clear(); ctrl.selected.add(gIdx); }
        ctrl.activeHand = gIdx < 5 ? 0 : 1;
        ctrl._hudDirty = true; updateHandHudDom(true);
      },
      selectWholeHand(side) {
        const s = side === 0 ? 0 : 1;
        ctrl.selected.clear();
        for (let f = 0; f < 5; ++f) ctrl.selected.add(s * 5 + f);
        ctrl.activeHand = s; ctrl._hudDirty = true; updateHandHudDom(true);
      },
      selectAllTen() {
        ctrl.selected.clear();
        for (let i = 0; i < TOTAL_FINGERS; ++i) ctrl.selected.add(i);
        ctrl._hudDirty = true; updateHandHudDom(true);
      },

      charLocalToWorld(pLoc) {
        const sn = ctrl.lastSnap, yr = sn.yawDeg * DEG2RAD, cy = Math.cos(yr), sy = Math.sin(yr);
        return [sn.x + cy * pLoc[0] + sy * pLoc[2], pLoc[1] + sn.floorSnapY, sn.z - sy * pLoc[0] + cy * pLoc[2]];
      },
      worldToCharLocal(pW) {
        const sn = ctrl.lastSnap, dx = pW[0] - sn.x, dz = pW[2] - sn.z;
        const yr = sn.yawDeg * DEG2RAD, cy = Math.cos(yr), sy = Math.sin(yr);
        return [cy * dx - sy * dz, pW[1] - sn.floorSnapY, sy * dx + cy * dz];
      },

      pinHand(side) {
        const s = side === 0 ? 0 : 1, h = ctrl.hands[s];
        h.pinned = true; h.manualReachActive = true;
        const baseLoc = h.lastWristCharLocal ? h.lastWristCharLocal.slice() : h.targetCharLocalPos.slice();
        h.targetCharLocalPos = baseLoc;
        h.pinWorldPos = ctrl.charLocalToWorld(baseLoc);
        h.pinHandRot = [h.targetWrist.flexionDeg, h.targetWrist.deviationDeg, h.targetWrist.pronationDeg];
        h.curWrist = { ...h.targetWrist };
        h.pinnedFingers = h.targetFingers.map(cloneFinger);
        h.curFingers = h.targetFingers.map(cloneFinger);
        const allOnPinned = ctrl.selected.size > 0 && Array.from(ctrl.selected).every(i => (i < 5 ? 0 : 1) === s);
        if (allOnPinned && !ctrl.hands[1 - s].pinned) ctrl.selectWholeHand(1 - s);
        ctrl._hasCustomPose = true; ctrl._hudDirty = true; updateHandHudDom(true);
        return true;
      },
      unpinHand(side) {
        const s = side === 0 ? 0 : 1, h = ctrl.hands[s];
        if (!h.pinned) return false;
        h.pinned = false;
        h.targetCharLocalPos = ctrl.worldToCharLocal(h.pinWorldPos);
        h.targetFingers = h.pinnedFingers.map(cloneFinger);
        h.curFingers = h.pinnedFingers.map(cloneFinger);
        h.targetWrist.flexionDeg = h.pinHandRot[0];
        h.targetWrist.deviationDeg = h.pinHandRot[1];
        h.targetWrist.pronationDeg = h.pinHandRot[2];
        h.curWrist = { ...h.targetWrist };
        ctrl._hudDirty = true; updateHandHudDom(true);
        return false;
      },
      togglePin(side) {
        const s = (side === 0 || side === 1) ? side : ctrl.activeHand;
        return ctrl.hands[s].pinned ? ctrl.unpinHand(s) : ctrl.pinHand(s);
      },

      applyPreset(presetId, targetSide = -1) {
        const s = targetSide >= 0 ? targetSide : ctrl.activeHand, h = ctrl.hands[s];
        if (h.pinned) return;
        const pF = makeGripPreset(presetId);
        const labels = { relaxed: "Relaxed", fist: "Fist", pinch: "Pinch", point: "Point", tabletop: "Flat/Intr", hook: "Hook" };
        const selOnSide = Array.from(ctrl.selected).filter(i => (i < 5 ? 0 : 1) === s);
        const applyAll = selOnSide.length === 0 || selOnSide.length === 5 || presetId === "relaxed" || presetId === "pinch" || presetId === "point";
        for (let f = 0; f < 5; ++f) {
          if (applyAll || ctrl.selected.has(s * 5 + f)) {
            h.targetFingers[f] = cloneFinger(pF[f]);
            if (ctrl.surfaceContactTest && f > 0) {
              h.targetFingers[f].externalTipContact01 = 1.0; h.targetFingers[f].contactDipDeltaDeg = -18.0;
            }
          }
        }
        if (presetId === "relaxed") h.targetWrist.flexionDeg = h.targetWrist.deviationDeg = h.targetWrist.pronationDeg = 0;
        ctrl.presetName[s] = labels[presetId] || "Custom";
        ctrl._hasCustomPose = true; ctrl._hudDirty = true; updateHandHudDom(true);
      },

      resetArms() {
        for (let s = 0; s < 2; ++s) {
          const h = ctrl.hands[s];
          h.pinned = h.manualReachActive = false; h.elbowSwivelDeg = 0;
          h.targetWrist.flexionDeg = h.targetWrist.deviationDeg = h.targetWrist.pronationDeg = 0;
        }
        ctrl._hudDirty = true; updateHandHudDom(true);
      },

      toggleSurfaceContactTest() {
        ctrl.surfaceContactTest = !ctrl.surfaceContactTest;
        for (const idx of ctrl.selected) {
          const s = idx < 5 ? 0 : 1, f = idx % 5;
          if (ctrl.hands[s].pinned) continue;
          ctrl.hands[s].targetFingers[f].externalTipContact01 = ctrl.surfaceContactTest ? 1.0 : 0.0;
          ctrl.hands[s].targetFingers[f].contactDipDeltaDeg = ctrl.surfaceContactTest ? -18.0 : 0.0;
        }
        ctrl._hudDirty = true; updateHandHudDom(true);
      },

      adjustSelectedCurl(deltaCurl) {
        let touched = false;
        for (const idx of ctrl.selected) {
          const s = idx < 5 ? 0 : 1, f = idx % 5, h = ctrl.hands[s];
          if (h.pinned) continue;
          h.targetFingers[f].curl01 = clamp01(h.targetFingers[f].curl01 + deltaCurl);
          ctrl.presetName[s] = "Custom"; touched = true;
        }
        if (touched) { ctrl._hasCustomPose = true; ctrl._hudDirty = true; }
      },

      adjustSelectedBalanceAndSpread(deltaBal, deltaSpread) {
        let touched = false;
        for (const idx of ctrl.selected) {
          const s = idx < 5 ? 0 : 1, f = idx % 5, h = ctrl.hands[s];
          if (h.pinned) continue;
          const tf = h.targetFingers[f];
          if (Math.abs(deltaBal) > 1e-6) {
            tf.muscleBalance = clamp(tf.muscleBalance + deltaBal, -1.0, 1.0);
            if (tf.curl01 < 0.62 && Math.abs(tf.muscleBalance) > 0.15) tf.curl01 = clamp01(tf.curl01 + Math.abs(deltaBal) * 0.45);
          }
          if (Math.abs(deltaSpread) > 1e-6) {
            tf.spreadS11 = clamp(tf.spreadS11 + deltaSpread * (f === 0 ? (s === 0 ? -1 : 1) : 1), -1.0, 1.0);
          }
          ctrl.presetName[s] = "Custom"; touched = true;
        }
        if (touched) { ctrl._hasCustomPose = true; ctrl._hudDirty = true; }
      },

      adjustActiveWrist(dFlex, dPron, dDev) {
        const h = ctrl.hands[ctrl.activeHand];
        if (h.pinned) return;
        const w = h.targetWrist;
        w.flexionDeg = clamp(w.flexionDeg + dFlex, WRIST_FLEX_MIN, WRIST_FLEX_MAX);
        w.pronationDeg = clamp(w.pronationDeg + dPron, FOREARM_PRON_MIN, FOREARM_PRON_MAX);
        w.deviationDeg = clamp(w.deviationDeg + dDev, WRIST_DEV_MIN, WRIST_DEV_MAX);
        ctrl._hasCustomPose = true; ctrl._hudDirty = true;
      },

      beginReach(side) {
        const s = side === 0 ? 0 : 1, h = ctrl.hands[s];
        ctrl.activeHand = s; ctrl.reachHeldSide = s;
        if (h.pinned) ctrl.unpinHand(s);
        if (!h.manualReachActive) {
          h.manualReachActive = true;
          h.targetCharLocalPos = h.lastWristCharLocal ? h.lastWristCharLocal.slice() : [s === 0 ? 0.22 : -0.22, 1.05, 0.28];
        }
        ctrl._hasCustomPose = true; ctrl._hudDirty = true; updateHandHudDom(true);
      },

      nudgeReachScreen(side, dxPx, dyPx, depthDeltaM) {
        const s = side === 0 ? 0 : 1, h = ctrl.hands[s];
        if (h.pinned) return;
        if (!h.manualReachActive) ctrl.beginReach(s);
        const relYaw = ((typeof state !== "undefined" && Number.isFinite(state.yaw)) ? state.yaw : 0.0) - ctrl.lastSnap.yawDeg * DEG2RAD;
        const camR = [Math.cos(relYaw), 0, -Math.sin(relYaw)], camF = [-Math.sin(relYaw), 0, -Math.cos(relYaw)];
        const p = h.targetCharLocalPos, sc = 0.0014;
        p[0] += camR[0] * dxPx * sc + camF[0] * depthDeltaM;
        p[1] += -dyPx * sc;
        p[2] += camR[2] * dxPx * sc + camF[2] * depthDeltaM;
        const sh = h.lastShoulderCharLocal || [s === 0 ? 0.175 : -0.175, 1.38, 0];
        const rx = p[0] - sh[0], ry = p[1] - sh[1], rz = p[2] - sh[2], d = Math.hypot(rx, ry, rz);
        const maxR = Math.max(0.42, (h.lastArmReachLen || 0.56) * 0.985);
        if (d > maxR && d > 1e-5) { const k = maxR / d; p[0] = sh[0] + rx * k; p[1] = sh[1] + ry * k; p[2] = sh[2] + rz * k; }
        p[1] = clamp(p[1], 0.12, 2.08);
        ctrl._hudDirty = true;
      },

      adjustElbowSwivel(side, deltaDeg) {
        const s = side === 0 ? 0 : 1, h = ctrl.hands[s];
        if (h.pinned) return;
        if (!h.manualReachActive) ctrl.beginReach(s);
        h.elbowSwivelDeg = clamp(h.elbowSwivelDeg + deltaDeg, ELBOW_SWIVEL_MIN, ELBOW_SWIVEL_MAX);
        ctrl._hudDirty = true;
      },

      solveNow() {
        for (let s = 0; s < 2; ++s) {
          const h = ctrl.hands[s];
          const srcF = h.pinned ? h.pinnedFingers : h.curFingers;
          const srcW = h.pinned
            ? { flexionDeg: h.pinHandRot[0], deviationDeg: h.pinHandRot[1], pronationDeg: h.pinHandRot[2], tenodesisGain: h.curWrist.tenodesisGain }
            : h.curWrist;
          h.solved = solveSingleHandBiomech(s, srcF, srcW);
        }
        return [ctrl.hands[0].solved, ctrl.hands[1].solved];
      },

      tick(dt) {
        const smooth = 0.045;
        for (let s = 0; s < 2; ++s) {
          const h = ctrl.hands[s];
          if (h.pinned) continue;
          for (let f = 0; f < 5; ++f) {
            const cf = h.curFingers[f], tf = h.targetFingers[f], vf = h.vel[f];
            let r = dampSpring(cf.curl01, vf.c, tf.curl01, dt, smooth); cf.curl01 = clamp01(r[0]); vf.c = r[1];
            r = dampSpring(cf.muscleBalance, vf.b, tf.muscleBalance, dt, smooth); cf.muscleBalance = clamp(r[0], -1, 1); vf.b = r[1];
            r = dampSpring(cf.spreadS11, vf.s, tf.spreadS11, dt, smooth); cf.spreadS11 = clamp(r[0], -1, 1); vf.s = r[1];
            r = dampSpring(cf.externalTipContact01, vf.k, tf.externalTipContact01, dt, smooth); cf.externalTipContact01 = clamp01(r[0]); vf.k = r[1];
            r = dampSpring(cf.contactDipDeltaDeg, vf.d, tf.contactDipDeltaDeg, dt, smooth); cf.contactDipDeltaDeg = clamp(r[0], -30, 25); vf.d = r[1];
          }
          const cw = h.curWrist, tw = h.targetWrist, vw = h.velWrist;
          let rw = dampSpring(cw.flexionDeg, vw[0], tw.flexionDeg, dt, smooth); cw.flexionDeg = clamp(rw[0], WRIST_FLEX_MIN, WRIST_FLEX_MAX); vw[0] = rw[1];
          rw = dampSpring(cw.deviationDeg, vw[1], tw.deviationDeg, dt, smooth); cw.deviationDeg = clamp(rw[0], WRIST_DEV_MIN, WRIST_DEV_MAX); vw[1] = rw[1];
          rw = dampSpring(cw.pronationDeg, vw[2], tw.pronationDeg, dt, smooth); cw.pronationDeg = clamp(rw[0], FOREARM_PRON_MIN, FOREARM_PRON_MAX); vw[2] = rw[1];
        }
        ctrl.solveNow();
        if (ctrl.active) updateHandHudDom(false);
      },

      // Dual-hand 2-bone arm IK hook called from rig_and_drivesim.js before self-collision guard.
      applyArmIkToRig(hier, evalHierarchy, pivots, effEuler, rtXform) {
        if (rtXform) {
          ctrl.lastSnap.x = finiteOr(rtXform.x, 0); ctrl.lastSnap.z = finiteOr(rtXform.z, 0); ctrl.lastSnap.yawDeg = finiteOr(rtXform.yawDeg, 0);
        }
        let curHier = hier;
        for (let side = 0; side < 2; ++side) {
          const h = ctrl.hands[side], sgn = side === 0 ? 1.0 : -1.0;
          const jPar = side === 0 ? 6 : 7, jSh = side === 0 ? 8 : 9, jEl = side === 0 ? 10 : 11, jWr = side === 0 ? 12 : 13;
          const pShW = transformPt(curHier.outM[jSh], pivots[jSh]);
          h.lastShoulderCharLocal = pShW;
          h.lastWristCharLocal = transformPt(curHier.outM[jWr], pivots[jWr]);
          h.lastArmReachLen = dsLen(dsSub(pivots[jEl], pivots[jSh])) + dsLen(dsSub(pivots[jWr], pivots[jEl]));
          if (!h.manualReachActive && !h.pinned) continue;
          const goalLoc = h.pinned ? ctrl.worldToCharLocal(h.pinWorldPos) : h.targetCharLocalPos;
          const tDir = dsNorm(dsSub(goalLoc, pShW));
          const swivPole = dsRotVecAxis(dsNorm([sgn * 0.56, -0.68, -0.48]), tDir, sgn * h.elbowSwivelDeg * DEG2RAD);
          const ik = dsSolveTwoBoneLocal(pivots[jSh], pivots[jEl], pivots[jWr], dsInvRigidPt(curHier.outM[jPar], goalLoc), dsInvRigidDir(curHier.outM[jPar], swivPole), -1, 6, 144);
          effEuler[jSh] = ik.upperEuler; effEuler[jEl] = ik.lowerEuler;
          curHier = evalHierarchy(0.0);
        }
        return curHier;
      },

      // Wrist flexion/deviation + Kapandji anatomical Radius pronation (zero wrist shear/gap).
      applyWristAndPronation(hier, pivots, effEuler, floorSnapY) {
        ctrl.lastSnap.floorSnapY = finiteOr(floorSnapY, 0);
        if (!ctrl.hands[0].solved || !ctrl.hands[1].solved) ctrl.solveNow();
        let radMatL = null, radMatR = null;
        for (let side = 0; side < 2; ++side) {
          const jEl = side === 0 ? 10 : 11, jWr = side === 0 ? 12 : 13, sgn = side === 0 ? 1.0 : -1.0;
          const w = ctrl.hands[side].solved ? ctrl.hands[side].solved.wrist : null;
          if (!w || (Math.abs(w.flexionDeg) <= 0.05 && Math.abs(w.deviationDeg) <= 0.05 && Math.abs(w.pronationDeg) <= 0.05)) continue;
          const rb = dsHandRestBasis(sgn), pWr = pivots[jWr];
          const mWrLocal = mat4Mul(dsMat4RotAround(pWr, rb.c2, -sgn * w.deviationDeg * DEG2RAD), dsMat4RotAround(pWr, rb.c0, -w.flexionDeg * DEG2RAD));
          const kap = dsKapandjiForearmAxis(pivots, side);
          const mPron = dsMat4RotAround(kap.pRh, kap.pronAx, sgn * w.pronationDeg * DEG2RAD);
          if (Math.abs(w.pronationDeg) > 0.05) {
            const rMat = mat4Mul(hier.outM[jEl], mPron);
            if (side === 0) radMatL = rMat; else radMatR = rMat;
          }
          const eWr = (effEuler && effEuler[jWr]) ? effEuler[jWr] : [0, 0, 0];
          const mWrAnim = mat4Mul(mat4Trans(pWr[0], pWr[1], pWr[2]), mat4Mul(mat4EulerXYZ(eWr[0], eWr[1], eWr[2]), mat4Trans(-pWr[0], -pWr[1], -pWr[2])));
          hier.outM[jWr] = mat4Mul(hier.outM[jEl], mat4Mul(mPron, mat4Mul(mWrAnim, mWrLocal)));
        }
        return { radMatL, radMatR };
      },

      // Live 60 FPS 38-bone GPU finger/thumb + Kapandji Radius matrix builder.
      buildFingerMats(m, sexMorph, handMatL, handMatR, radMatL = null, radMatR = null) {
        if (typeof getHandRigPivots !== "function") return null;
        const hr = getHandRigPivots(m);
        if (!hr) return null;
        if (!ctrl.hands[0].solved || !ctrl.hands[1].solved) ctrl.solveNow();
        const out = new Map();
        if (radMatL) out.set("Radius_L", radMatL);
        if (radMatR) out.set("Radius_R", radMatR);
        const tS = clamp01(sexMorph), lp = (a, b) => dsLerp(a, b, tS);

        for (let side = 0; side < 2; ++side) {
          const sgn = side === 0 ? 1.0 : -1.0, mHand = side === 0 ? handMatL : handMatR;
          const solved = ctrl.hands[side].solved;
          if (!solved) continue;
          const sF = hr.F[side], sM = hr.M[side], rb = dsHandRestBasis(sgn), hx = rb.c0, hz = rb.c2;

          for (let f = 0; f < 4; ++f) {
            const fgF = sF.fingers[f], fgM = sM.fingers[f];
            if (!fgF || !fgM) continue;
            const fp = solved.fingers[f + 1];
            const pMcp = lp(fgF.pMcp, fgM.pMcp), pPip0 = lp(fgF.pPip, fgM.pPip), pDip0 = lp(fgF.pDip, fgM.pDip);
            const splayRad = sgn * fp.mcpSpreadDeg * DEG2RAD;
            const mSplay = dsMat4RotAround(pMcp, hz, splayRad);
            const curHx = dsNorm(dsRotVecAxis(hx, hz, splayRad));
            const mProx = mat4Mul(dsMat4RotAround(pMcp, curHx, -fp.mcpFlexDeg * DEG2RAD), mSplay);
            out.set(fgF.proxName, mat4Mul(mHand, mProx));
            if (fgF.midName) {
              const pPipW = transformPt(mProx, pPip0);
              const mMid = mat4Mul(dsMat4RotAround(pPipW, curHx, -fp.pipFlexDeg * DEG2RAD), mProx);
              out.set(fgF.midName, mat4Mul(mHand, mMid));
              if (fgF.distName) {
                const pDipW = transformPt(mMid, pDip0);
                out.set(fgF.distName, mat4Mul(mHand, mat4Mul(dsMat4RotAround(pDipW, curHx, -fp.dipFlexDeg * DEG2RAD), mMid)));
              }
            }
          }

          const thF = sF.thumb, thM = sM.thumb, thP = solved.fingers[0];
          if (thF && thM && thP) {
            const pCmc = lp(thF.pCmc, thM.pCmc), pTmcp0 = lp(thF.pTmcp, thM.pTmcp), pTip0 = lp(thF.pTip, thM.pTip);
            const mAbd = dsMat4RotAround(pCmc, hx, -thP.cmcAbductionDeg * DEG2RAD);
            const tHz = dsNorm(dsRotVecAxis(hz, hx, -thP.cmcAbductionDeg * DEG2RAD));
            const mOpp = mat4Mul(dsMat4RotAround(pCmc, dsMul(tHz, sgn), -thP.cmcOppositionDeg * DEG2RAD), mAbd);
            const metaAx = dsNorm(dsSub(transformPt(mOpp, pTmcp0), pCmc));
            const mTmeta = mat4Mul(dsMat4RotAround(pCmc, metaAx, sgn * thP.cmcPronationDeg * DEG2RAD), mOpp);
            const restAx = dsNorm(dsAdd(dsMul(hx, -0.35), dsMul(hz, sgn * 0.94)));
            const axTmcp = dsNorm([
              mTmeta[0] * restAx[0] + mTmeta[4] * restAx[1] + mTmeta[8] * restAx[2],
              mTmeta[1] * restAx[0] + mTmeta[5] * restAx[1] + mTmeta[9] * restAx[2],
              mTmeta[2] * restAx[0] + mTmeta[6] * restAx[1] + mTmeta[10] * restAx[2],
            ]);
            const pTmcp1 = transformPt(mTmeta, pTmcp0);
            const mTprox = mat4Mul(dsMat4RotAround(pTmcp1, axTmcp, -thP.mcpFlexDeg * DEG2RAD), mTmeta);
            const wMeta = mat4Mul(mHand, mTmeta);
            out.set(thF.metaName, wMeta);
            if (thF.sesName) out.set(thF.sesName, wMeta);
            out.set(thF.proxName, mat4Mul(mHand, mTprox));
            if (thF.distName) {
              const pTip1 = transformPt(mTprox, pTip0);
              out.set(thF.distName, mat4Mul(mHand, mat4Mul(dsMat4RotAround(pTip1, axTmcp, -thP.ipFlexDeg * DEG2RAD), mTprox)));
            }
          }
        }
        return out;
      },
    };
    ctrl.solveNow();
    return ctrl;
  }

  const controller = createHandFingerController();
  let hudEl = null;

  function syncExternalHandButton() {
    if (typeof document === "undefined") return;
    const b = document.getElementById("rt-hands-btn");
    if (b) { b.classList.toggle("on", controller.active); b.textContent = controller.active ? "Hands ON [G]" : "Hands [G]"; }
  }

  function injectHandHudStyles() {
    if (typeof document === "undefined" || document.getElementById("bs-hand-hud-css")) return;
    const st = document.createElement("style");
    st.id = "bs-hand-hud-css";
    st.textContent = [
      "#bs-hand-hud{position:absolute;left:50%;bottom:84px;transform:translateX(-50%);z-index:24;pointer-events:auto;display:none;flex-direction:column;gap:5px;min-width:520px;max-width:96%;background:rgba(10,15,24,0.92);backdrop-filter:blur(12px);border:1px solid #2e5378;border-radius:12px;padding:7px 10px;color:#e6edf7;box-shadow:0 12px 34px rgba(0,0,0,0.62);font-family:inherit;font-size:10px;user-select:none}",
      "#bs-hand-hud.show{display:flex} .bh-top{display:flex;align-items:center;gap:6px;flex-wrap:wrap}",
      ".bh-dot{width:7px;height:7px;border-radius:50%;background:#38e2b2;box-shadow:0 0 8px #38e2b2;flex-shrink:0} .bh-title{font-weight:700;color:#bff4ff}",
      ".bh-badge{padding:1.5px 6px;border-radius:99px;font-size:9.5px;font-weight:700;border:1px solid #2d4462;background:#131d2d;color:#9fb8d8;cursor:pointer}",
      ".bh-badge:hover{border-color:#52b7ff;color:#fff} .bh-badge.pin-on{background:#3c2a0d;border-color:#f5b942;color:#ffe09c;box-shadow:0 0 8px rgba(245,185,66,0.35)}",
      ".bh-badge.mode-intr{background:#123446;border-color:#44c8ff;color:#a8ecff} .bh-badge.mode-hook{background:#3c1f2e;border-color:#ff78a8;color:#ffd0e1}",
      ".bh-badge.mode-pwr{background:#143829;border-color:#45d483;color:#b8f5d2} .bh-badge.contact-on{background:#382313;border-color:#ff9c47;color:#ffd7b3}",
      ".bh-sep{width:1px;height:13px;background:#263850} .bh-telemetry{color:#9ab2cf;font-variant-numeric:tabular-nums;white-space:nowrap} .bh-telemetry strong{color:#e6edf7}",
      ".bh-fingers{display:flex;align-items:stretch;gap:8px;justify-content:center}",
      ".bh-hand-grp{display:flex;align-items:center;gap:3px;padding:3px 5px;border-radius:8px;background:rgba(17,25,38,0.78);border:1px solid #24364e}",
      ".bh-hand-grp.active-hand{border-color:#4bb5ff;background:rgba(20,35,56,0.86)} .bh-hand-grp.pinned-hand{border-color:#f5b942;background:rgba(44,32,14,0.68)}",
      ".bh-hlbl{font-size:9px;font-weight:700;color:#829ec0;padding:0 3px;cursor:pointer}",
      ".bh-fchip{display:flex;flex-direction:column;align-items:center;gap:2px;width:36px;padding:3px 2px;border-radius:6px;background:#0c121d;border:1px solid #24334a;cursor:pointer;color:#cbd9ec}",
      ".bh-fchip:hover{border-color:#52b7ff} .bh-fchip.sel{border-color:#38e2b2;background:#112b32;box-shadow:0 0 0 1px rgba(56,226,178,0.45)}",
      ".bh-fkey{font-family:monospace;font-size:8.5px;color:#e6c696;line-height:1}",
      ".bh-gauge{position:relative;width:12px;height:28px;border-radius:3px;background:#172133;overflow:hidden;border:1px solid #283850}",
      ".bh-fill-ensl{position:absolute;left:0;right:0;bottom:0;background:rgba(245,185,66,0.68)}",
      ".bh-fill-act{position:absolute;left:0;right:0;bottom:0;background:linear-gradient(180deg,#52d4ff,#38e2b2)}",
      ".bh-fname{font-size:8.5px;font-weight:700;color:#a8bed8;line-height:1} .bh-fdeg{font-size:7.5px;color:#7e98b8;font-variant-numeric:tabular-nums;line-height:1}",
      ".bh-bot{display:flex;align-items:center;justify-content:space-between;gap:6px;flex-wrap:wrap;padding-top:2px;border-top:1px solid #1e2d42}",
      ".bh-presets{display:flex;align-items:center;gap:3px;flex-wrap:wrap}",
      ".bh-pbtn{background:#152033;color:#cde2fa;border:1px solid #2b405f;border-radius:5px;padding:2px 6px;font-size:9.5px;font-weight:600;cursor:pointer}",
      ".bh-pbtn:hover{border-color:#52b7ff;color:#fff} .bh-pbtn.exit{background:#351922;border-color:#7c3345;color:#ffc2c2} .bh-hint{color:#86a0be;font-size:9px}",
    ].join("\n");
    document.head.appendChild(st);
  }

  function buildHandHudDom() {
    if (typeof document === "undefined") return;
    injectHandHudStyles();
    const wrap = document.querySelector(".viewport-wrap");
    if (!wrap || document.getElementById("bs-hand-hud")) return;
    hudEl = document.createElement("div");
    hudEl.id = "bs-hand-hud";
    hudEl.innerHTML =
      '<div class="bh-top"><span class="bh-dot"></span><span class="bh-title">HANDS &amp; TENDON LAB [G]</span>' +
      '<button class="bh-badge" id="bh-pin-l" title="Pin / Unpin Left Hand [F / Middle-Click]">L FREE</button>' +
      '<button class="bh-badge" id="bh-pin-r" title="Pin / Unpin Right Hand [F / Middle-Click]">R FREE</button><span class="bh-sep"></span>' +
      '<span class="bh-badge mode-pwr" id="bh-mode-badge">POWER CURL</span>' +
      '<button class="bh-badge" id="bh-fdp-badge" title="Toggle fingertip surface contact (passive DIP decoupling)">DIP=0.67*PIP</button>' +
      '<span class="bh-telemetry" id="bh-wrist-txt">Wrist F:0 D:0 P:0</span>' +
      '<button class="bh-badge" id="bh-layout-btn" style="margin-left:auto" title="Toggle Mirror Palms vs Linear 1..0 numbering">Mirror L5..1|R1..5</button>' +
      '<button class="bh-pbtn exit" id="bh-close-btn">Off [G]</button></div>' +
      '<div class="bh-fingers" id="bh-fingers"></div>' +
      '<div class="bh-bot"><div class="bh-presets">' +
      '<button class="bh-pbtn" data-hpreset="relaxed">Relax [Z]</button><button class="bh-pbtn" data-hpreset="fist">Fist [X]</button>' +
      '<button class="bh-pbtn" data-hpreset="pinch">Pinch [C]</button><button class="bh-pbtn" data-hpreset="point">Point [V]</button>' +
      '<button class="bh-pbtn" data-hpreset="tabletop">Flat/Intr [B]</button><button class="bh-pbtn" data-hpreset="hook">Hook</button>' +
      '<button class="bh-pbtn" id="bh-reset-arms">Reset Arms</button></div>' +
      '<div class="bh-hint">Wheel:Curl | LMB:Hook/Intr+Spread | RMB:Wrist/Pron | Q/E+Mouse:3D Reach | F/MMB:Pin | WASD:Walk</div></div>';
    wrap.appendChild(hudEl);
    hudEl.addEventListener("mousedown", e => e.stopPropagation());
    hudEl.addEventListener("wheel", e => e.stopPropagation());
    const on = (id, fn) => { const el = document.getElementById(id); if (el) el.addEventListener("click", fn); };
    on("bh-pin-l", () => controller.togglePin(0)); on("bh-pin-r", () => controller.togglePin(1));
    on("bh-fdp-badge", () => controller.toggleSurfaceContactTest());
    on("bh-layout-btn", () => controller.toggleNumberingLayout());
    on("bh-close-btn", () => controller.setActive(false)); on("bh-reset-arms", () => controller.resetArms());
    hudEl.querySelectorAll("button[data-hpreset]").forEach(btn => btn.addEventListener("click", () => controller.applyPreset(btn.getAttribute("data-hpreset"))));
    const fgHost = document.getElementById("bh-fingers");
    if (fgHost) {
      fgHost.addEventListener("click", e => {
        const hl = e.target.closest("[data-hside]");
        if (hl) { controller.selectWholeHand(parseInt(hl.getAttribute("data-hside"), 10)); return; }
        const chip = e.target.closest("[data-fidx]");
        if (chip) controller.selectFinger(parseInt(chip.getAttribute("data-fidx"), 10), e.ctrlKey || e.metaKey);
      });
    }
    updateHandHudDom(true);
  }

  function updateHandHudDom(force) {
    if (typeof document === "undefined" || !hudEl) return;
    const now = typeof performance !== "undefined" ? performance.now() : Date.now();
    if (!force && !controller._hudDirty && now - controller._lastHudMs < 90) return;
    controller._lastHudMs = now; controller._hudDirty = false;
    hudEl.classList.toggle("show", controller.active);
    if (!controller.active) return;

    const syncPin = (id, s, tag) => {
      const el = document.getElementById(id);
      if (!el) return;
      el.classList.toggle("pin-on", controller.hands[s].pinned);
      el.textContent = controller.hands[s].pinned ? (tag + " PINNED") : (controller.hands[s].manualReachActive ? (tag + " REACH") : (tag + " FREE"));
    };
    syncPin("bh-pin-l", 0, "L"); syncPin("bh-pin-r", 1, "R");
    const layBtn = document.getElementById("bh-layout-btn");
    if (layBtn) layBtn.textContent = controller.mirrorLayout ? "Mirror L5..1|R1..5" : "Linear L1..5|R1..5";

    let sumB = 0, cnt = 0, anyContact = false;
    for (const idx of controller.selected) {
      const cf = controller.hands[idx < 5 ? 0 : 1].curFingers[idx % 5];
      sumB += cf.muscleBalance; cnt += 1;
      if (cf.externalTipContact01 > 0.01) anyContact = true;
    }
    const avgB = cnt > 0 ? sumB / cnt : 0, mBadge = document.getElementById("bh-mode-badge");
    if (mBadge) {
      mBadge.classList.remove("mode-intr", "mode-pwr", "mode-hook");
      if (avgB < -0.25) { mBadge.classList.add("mode-intr"); mBadge.textContent = "INTRINSIC PLUS (" + Math.round(avgB * 100) + "%)"; }
      else if (avgB > 0.25) { mBadge.classList.add("mode-hook"); mBadge.textContent = "EXTRINSIC HOOK (+" + Math.round(avgB * 100) + "%)"; }
      else { mBadge.classList.add("mode-pwr"); mBadge.textContent = "POWER CURL"; }
    }
    const ah = controller.hands[controller.activeHand], fdpBadge = document.getElementById("bh-fdp-badge");
    if (fdpBadge) {
      fdpBadge.classList.toggle("contact-on", anyContact);
      fdpBadge.textContent = anyContact ? "CONTACT DIP FREE" : ((ah.solved && ah.solved.apleyRingCapped) ? "DIP=0.67*PIP | APLEY CAP" : "DIP=0.67*PIP LOCK");
    }
    const wTxt = document.getElementById("bh-wrist-txt");
    if (wTxt && ah.solved) {
      const w = ah.solved.wrist;
      wTxt.innerHTML = (controller.activeHand === 0 ? "L" : "R") + " Wrist <strong>F:" + Math.round(w.flexionDeg) + "&deg; D:" + Math.round(w.deviationDeg) + "&deg; P:" + Math.round(w.pronationDeg) + "&deg;</strong>" + (controller.reachHeldSide >= 0 ? " [3D REACH]" : "");
    }

    const fgHost = document.getElementById("bh-fingers");
    if (!fgHost) return;
    const renderGrp = (side, order, label) => {
      const h = controller.hands[side];
      let html = '<div class="bh-hand-grp' + (controller.activeHand === side ? " active-hand" : "") + (h.pinned ? " pinned-hand" : "") + '"><span class="bh-hlbl" data-hside="' + side + '" title="Select whole ' + label + ' hand (Shift+' + label[0] + ')">' + label + "</span>";
      for (const gIdx of order) {
        const f = gIdx % 5, fp = h.solved ? h.solved.fingers[f] : null;
        const rawC = h.curFingers[f].curl01, effC = fp ? fp.effectiveCurl01 : rawC;
        const degLbl = fp ? (fp.isThumb ? Math.round(fp.cmcOppositionDeg) + "o" : Math.round(fp.pipFlexDeg) + "&deg;") : "0&deg;";
        const tip = fp ? (fp.isThumb ? (label + " Thumb | Opp:" + fp.cmcOppositionDeg.toFixed(0) + " Abd:" + fp.cmcAbductionDeg.toFixed(0) + " MCP:" + fp.mcpFlexDeg.toFixed(0) + " IP:" + fp.ipFlexDeg.toFixed(0)) : (label + " " + DIGIT_NAMES[f] + " | MCP:" + fp.mcpFlexDeg.toFixed(0) + " PIP:" + fp.pipFlexDeg.toFixed(0) + " DIP:" + fp.dipFlexDeg.toFixed(0))) : DIGIT_NAMES[f];
        html += '<div class="bh-fchip' + (controller.selected.has(gIdx) ? " sel" : "") + '" data-fidx="' + gIdx + '" title="' + tip + '"><span class="bh-fkey">' + controller.fingerToDigitLabel(gIdx) + '</span><div class="bh-gauge"><div class="bh-fill-ensl" style="height:' + Math.round(effC * 100) + '%"></div><div class="bh-fill-act" style="height:' + Math.round(rawC * 100) + '%"></div></div><span class="bh-fname">' + DIGIT_SHORT[f] + '</span><span class="bh-fdeg">' + degLbl + "</span></div>";
      }
      return html + "</div>";
    };
    fgHost.innerHTML = renderGrp(0, controller.mirrorLayout ? [4, 3, 2, 1, 0] : [0, 1, 2, 3, 4], "LEFT") + renderGrp(1, [5, 6, 7, 8, 9], "RIGHT");
  }

  // ============================================================================
  // Capture-Phase Non-Conflicting Keyboard & Mouse Bindings
  // ============================================================================
  const isEditable = (el) => Boolean(el && (["INPUT", "TEXTAREA", "SELECT"].includes((el.tagName || "").toUpperCase()) || el.isContentEditable));

  function bindHandInputListeners() {
    if (typeof window === "undefined") return;
    window.addEventListener("keydown", e => {
      if (isEditable(document.activeElement) || isEditable(e.target) || e.metaKey) return;
      if (e.code === "KeyG" && !e.ctrlKey && !e.altKey && !e.shiftKey && !e.repeat) {
        e.preventDefault(); e.stopImmediatePropagation(); controller.toggleActive(); return;
      }
      if (!controller.active) return;
      if (["KeyW", "KeyA", "KeyS", "KeyD", "Space", "Tab", "Slash", "KeyP", "Minus", "Equal"].includes(e.code)) {
        if (e.code === "KeyA" && e.shiftKey && !e.ctrlKey && !e.altKey && !e.repeat) { e.preventDefault(); e.stopImmediatePropagation(); controller.selectAllTen(); }
        return;
      }
      if (DIGIT_CODES.includes(e.code) && !e.altKey && !e.shiftKey) {
        e.preventDefault(); e.stopImmediatePropagation();
        if (!e.repeat) { const gIdx = controller.digitCodeToFinger(e.code); if (gIdx >= 0) controller.selectFinger(gIdx, e.ctrlKey); }
        return;
      }
      if (e.shiftKey && !e.ctrlKey && !e.altKey && (e.code === "KeyL" || e.code === "KeyR")) {
        e.preventDefault(); e.stopImmediatePropagation();
        if (!e.repeat) controller.selectWholeHand(e.code === "KeyL" ? 0 : 1);
        return;
      }
      if ((e.code === "KeyQ" || e.code === "KeyE") && !e.ctrlKey && !e.altKey) {
        e.preventDefault(); e.stopImmediatePropagation();
        if (!e.repeat) controller.beginReach(e.code === "KeyQ" ? 0 : 1);
        return;
      }
      if (e.code === "KeyF" && !e.ctrlKey && !e.altKey && !e.shiftKey) {
        e.preventDefault(); e.stopImmediatePropagation();
        if (!e.repeat) controller.togglePin(controller.activeHand);
        return;
      }
      if (!e.ctrlKey && !e.altKey && !e.shiftKey) {
        const pm = { KeyZ: "relaxed", KeyX: "fist", KeyC: "pinch", KeyV: "point", KeyB: "tabletop" };
        if (pm[e.code]) { e.preventDefault(); e.stopImmediatePropagation(); if (!e.repeat) controller.applyPreset(pm[e.code]); }
      }
    }, true);

    window.addEventListener("keyup", e => {
      if (e.code === "KeyQ" && controller.reachHeldSide === 0) { controller.reachHeldSide = -1; controller._hudDirty = true; }
      if (e.code === "KeyE" && controller.reachHeldSide === 1) { controller.reachHeldSide = -1; controller._hudDirty = true; }
    }, true);
    window.addEventListener("blur", () => { controller.reachHeldSide = -1; controller.dragMode = "none"; });

    window.addEventListener("mousedown", e => {
      if (!controller.active) return;
      const cv = document.getElementById("glcanvas");
      if (!cv || e.target !== cv) return;
      if (e.button === 1) { e.preventDefault(); e.stopImmediatePropagation(); controller.togglePin(controller.activeHand); return; }
      if (e.altKey) return;
      if (e.button === 0 || e.button === 2) {
        e.preventDefault(); e.stopImmediatePropagation();
        controller.dragMode = e.button === 0 ? "lmb" : "rmb";
        controller.dragLastX = e.clientX; controller.dragLastY = e.clientY;
      }
    }, true);

    window.addEventListener("contextmenu", e => {
      if (controller.active && !e.altKey && e.target === document.getElementById("glcanvas")) {
        e.preventDefault(); e.stopImmediatePropagation();
      }
    }, true);

    window.addEventListener("mousemove", e => {
      if (!controller.active) { controller.dragLastX = e.clientX; controller.dragLastY = e.clientY; return; }
      if (controller.reachHeldSide >= 0) {
        const rawDx = e.clientX - controller.dragLastX, rawDy = e.clientY - controller.dragLastY;
        const dx = Math.abs(rawDx) < 120 ? rawDx : (Number.isFinite(e.movementX) ? e.movementX : 0);
        const dy = Math.abs(rawDy) < 120 ? rawDy : (Number.isFinite(e.movementY) ? e.movementY : 0);
        controller.dragLastX = e.clientX; controller.dragLastY = e.clientY;
        controller.nudgeReachScreen(controller.reachHeldSide, dx, dy, 0.0);
        return;
      }
      if (controller.dragMode === "none") { controller.dragLastX = e.clientX; controller.dragLastY = e.clientY; return; }
      const dx = e.clientX - controller.dragLastX, dy = e.clientY - controller.dragLastY;
      controller.dragLastX = e.clientX; controller.dragLastY = e.clientY;
      e.preventDefault(); e.stopImmediatePropagation();
      if (controller.dragMode === "lmb") controller.adjustSelectedBalanceAndSpread(-dy * 0.0075, dx * 0.0075);
      else if (controller.dragMode === "rmb") controller.adjustActiveWrist(dy * 0.42, e.shiftKey ? 0 : dx * 0.48, e.shiftKey ? dx * 0.30 : 0);
    }, true);

    window.addEventListener("mouseup", e => {
      if (controller.active && ((controller.dragMode === "lmb" && e.button === 0) || (controller.dragMode === "rmb" && e.button === 2))) {
        e.preventDefault(); e.stopImmediatePropagation(); controller.dragMode = "none";
      }
    }, true);

    window.addEventListener("wheel", e => {
      if (!controller.active) return;
      const cv = document.getElementById("glcanvas");
      if (!cv || e.target !== cv) return;
      const stepSign = e.deltaY > 0 ? 1.0 : -1.0;
      if (controller.reachHeldSide >= 0) {
        e.preventDefault(); e.stopImmediatePropagation();
        if (e.altKey) controller.adjustElbowSwivel(controller.reachHeldSide, stepSign * 7.5);
        else controller.nudgeReachScreen(controller.reachHeldSide, 0, 0, -stepSign * 0.032);
        return;
      }
      if (e.altKey) return;
      e.preventDefault(); e.stopImmediatePropagation();
      controller.adjustSelectedCurl(stepSign * 0.065);
    }, { capture: true, passive: false });
  }

  if (typeof window !== "undefined") {
    window.bsHandFingerController = controller;
    if (typeof document !== "undefined") {
      const init = () => { buildHandHudDom(); bindHandInputListeners(); syncExternalHandButton(); };
      if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
      else init();
    }
  }
  if (typeof module !== "undefined" && module.exports) {
    module.exports = {
      FDP_DIP_RATIO, DIP_FREE_MAX_DEG, FLEX_ENSLAVING, LAYOUT_MIRROR, LAYOUT_LINEAR,
      makeFingerInput, makeGripPreset, solveSingleHandBiomech, createHandFingerController, controller,
    };
  }
})();
