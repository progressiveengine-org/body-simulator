// SPDX-License-Identifier: AGPL-3.0-only
// Biomechanically-Realistic 10-Finger Tendon Solver, 38-Bone WebGL2 Skinning &
// Dual-Hand Multitasking Keyboard+Mouse Controller (1:1 parity with C++23 bs::physics)
(function () {
  "use strict";

  const DEG2RAD = Math.PI / 180.0;
  const TOTAL_FINGERS = 10;
  const FDP_DIP_RATIO = 0.67, DIP_FREE_MAX_DEG = 78.0, DIP_CONTACT_MIN_DEG = -18.0, DIP_CONTACT_MAX_DEG = 85.0;
  const POWER_MCP_MAX = 82.0, POWER_PIP_MAX = 100.0, HOOK_MCP_MAX = 12.0, HOOK_PIP_MAX = 105.0;
  const DEEP_PROX_MCP_MAX = 92.0, DEEP_PROX_PIP_MAX = 104.0, DEEP_PROX_MCP_BOOST = 10.0, DIP_CONTACT_NO_PIP_CAP = 18.0;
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

  function makeFingerInput(curl = 0.0, balance = 0.0, spread = 0.0, contact = 0.0, dipDelta = 0.0, phalanxBias = 0.0) {
    return {
      curl01: clamp01(curl), muscleBalance: clamp(finiteOr(balance), -1.0, 1.0),
      spreadS11: clamp(finiteOr(spread), -1.0, 1.0), externalTipContact01: clamp01(contact),
      contactDipDeltaDeg: clamp(finiteOr(dipDelta), -30.0, 25.0),
      phalanxBias: clamp(finiteOr(phalanxBias), -1.0, 1.0),
    };
  }
  const cloneFinger = (f) => makeFingerInput(
    f.curl01, f.muscleBalance, f.spreadS11, f.externalTipContact01, f.contactDipDeltaDeg, f.phalanxBias
  );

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
    const cEff = [0, 0, 0, 0, 0], bEff = [0, 0, 0, 0, 0], pBiasEff = [0, 0, 0, 0, 0], enslaveDelta = [0, 0, 0, 0, 0];
    for (let i = 0; i < 5; ++i) {
      const ci = inp[i].curl01;
      let pull = 0.0, pullBalSum = 0.0, pullBiasSum = 0.0;
      for (let j = 0; j < 5; ++j) {
        if (i === j || FLEX_ENSLAVING[i][j] <= 0.0) continue;
        const contrib = FLEX_ENSLAVING[i][j] * Math.max(0.0, inp[j].curl01 - ci);
        pull += contrib; pullBalSum += contrib * inp[j].muscleBalance; pullBiasSum += contrib * inp[j].phalanxBias;
      }
      const baseC = (i === 0) ? ci : clamp01(ci + tenodesisBias * (1.0 - 0.5 * ci));
      const ec = clamp01(baseC + pull);
      cEff[i] = ec; enslaveDelta[i] = Math.max(0.0, ec - baseC);
      const wPull = (pull > 1e-4 && ec > 1e-4) ? clamp(pull / ec, 0.0, 0.75) : 0.0;
      bEff[i] = wPull > 0.0 ? clamp(lerp(inp[i].muscleBalance, pullBalSum / pull, wPull), -1.0, 1.0) : inp[i].muscleBalance;
      pBiasEff[i] = wPull > 0.0 ? clamp(lerp(inp[i].phalanxBias, pullBiasSum / pull, wPull), -1.0, 1.0) : inp[i].phalanxBias;
    }

    const fingers = new Array(5);
    // 2. Thumb (0): 3-DoF CMC saddle + MCP + IP (drag DOWN deepens palmar opposition & MCP curl; drag UP biases IP)
    {
      const c = cEff[0], b = bEff[0], pb = pBiasEff[0], sp = inp[0].spreadS11;
      const proxDepth = Math.max(0.0, -pb), distBias = Math.max(0.0, pb);
      const effBal = distBias > 1e-4 ? Math.max(b, distBias) : b;
      const oppBase = 34.0 * c, abdBase = 12.0 + 26.0 * c;
      let cmcOpp = clamp(sp >= 0 ? lerp(oppBase, THUMB_CMC_OPP_MAX, sp) : oppBase * (1 + sp), 0, THUMB_CMC_OPP_MAX);
      if (proxDepth > 1e-4) {
        cmcOpp = clamp(lerp(cmcOpp, THUMB_CMC_OPP_MAX, proxDepth * (0.35 + 0.50 * c)), 0, THUMB_CMC_OPP_MAX);
      }
      const cmcAbd = clamp(sp >= 0 ? lerp(abdBase, THUMB_CMC_ABD_MAX, sp) : lerp(abdBase, 4.0, -sp), 0, THUMB_CMC_ABD_MAX);
      const cmcPron = clamp(cmcOpp * THUMB_CMC_PRON_RATIO, 0, THUMB_CMC_PRON_MAX);
      let mcpDeg, ipFree;
      if (proxDepth > 1e-4) {
        const mcpMax = lerp(THUMB_MCP_POWER, THUMB_MCP_INTRINSIC, proxDepth);
        const ipMax = lerp(THUMB_IP_POWER, 58.0, proxDepth);
        mcpDeg = clamp(c * mcpMax + 8.0 * proxDepth * Math.min(1.0, c * 1.4), 0, THUMB_MCP_INTRINSIC);
        ipFree = clamp(c * ipMax, 0, THUMB_IP_HOOK);
      } else {
        const mcpMax = effBal >= 0 ? lerp(THUMB_MCP_POWER, THUMB_MCP_HOOK, effBal) : lerp(THUMB_MCP_POWER, THUMB_MCP_INTRINSIC, -effBal);
        const ipMax = effBal >= 0 ? lerp(THUMB_IP_POWER, THUMB_IP_HOOK, effBal) : lerp(THUMB_IP_POWER, THUMB_IP_INTRINSIC, -effBal);
        mcpDeg = clamp(c * mcpMax, 0, THUMB_MCP_INTRINSIC);
        ipFree = clamp(c * ipMax, 0, THUMB_IP_HOOK);
      }
      const k = inp[0].externalTipContact01;
      const ipDeg = k <= 0 ? ipFree : clamp(ipFree + inp[0].contactDipDeltaDeg * k, -24, 82);
      fingers[0] = {
        digit: 0, isThumb: true, cmcOppositionDeg: cmcOpp, cmcAbductionDeg: cmcAbd, cmcPronationDeg: cmcPron,
        mcpFlexDeg: mcpDeg, pipFlexDeg: 0, dipFlexDeg: 0, ipFlexDeg: ipDeg, mcpSpreadDeg: 0,
        effectiveCurl01: c, effectiveBalance: effBal, effectivePhalanxBias: pb, enslavedCurlDelta: enslaveDelta[0],
        collateralSpreadScale: 1, dipCoupledDeg: ipFree, dipContactOffsetDeg: ipDeg - ipFree, apleyRingCapActive: false,
      };
    }

    // 3. Digits 2..5 (Index..Little): Deep Proximal+Mid (drag DOWN) <-> Uniform Coupled <-> Distal Hook (drag UP)
    for (let f = 1; f < 5; ++f) {
      const c = cEff[f], b = bEff[f], pb = pBiasEff[f];
      const proxDepth = Math.max(0.0, -pb), distBias = Math.max(0.0, pb);
      const effBal = distBias > 1e-4 ? Math.max(b, distBias) : b;
      let mcpDeg, pipDeg;
      if (proxDepth > 1e-4) {
        const mcpMax = lerp(POWER_MCP_MAX, DEEP_PROX_MCP_MAX, proxDepth);
        const pipMax = lerp(POWER_PIP_MAX, DEEP_PROX_PIP_MAX, proxDepth);
        const mcpBoost = DEEP_PROX_MCP_BOOST * proxDepth * Math.min(1.0, c * 1.5);
        mcpDeg = clamp(c * mcpMax + mcpBoost, 0, 92);
        pipDeg = clamp(c * pipMax, 0, 108);
      } else {
        const mcpMax = effBal >= 0 ? lerp(POWER_MCP_MAX, HOOK_MCP_MAX, effBal) : lerp(POWER_MCP_MAX, INTRINSIC_MCP_MAX, -effBal);
        const pipMax = effBal >= 0 ? lerp(POWER_PIP_MAX, HOOK_PIP_MAX, effBal) : lerp(POWER_PIP_MAX, INTRINSIC_PIP_MAX, -effBal);
        mcpDeg = clamp(c * mcpMax, 0, 92);
        pipDeg = clamp(c * pipMax, 0, 108);
      }
      fingers[f] = {
        digit: f, isThumb: false, cmcOppositionDeg: 0, cmcAbductionDeg: 0, cmcPronationDeg: 0,
        mcpFlexDeg: mcpDeg, pipFlexDeg: pipDeg,
        dipFlexDeg: 0, ipFlexDeg: 0, mcpSpreadDeg: 0, effectiveCurl01: c, effectiveBalance: effBal,
        effectivePhalanxBias: pb, enslavedCurlDelta: enslaveDelta[f], collateralSpreadScale: 1,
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
    // Guarantees DIP cannot flex unphysically (>35 deg) independently without PIP flexion.
    let maxFreeErr = 0.0;
    for (let f = 1; f < 5; ++f) {
      const fp = fingers[f], dipCoupled = clamp(FDP_DIP_RATIO * fp.pipFlexDeg, 0, DIP_FREE_MAX_DEG);
      const k = inp[f].externalTipContact01;
      if (k <= 0.0) {
        fp.dipFlexDeg = dipCoupled; fp.dipContactOffsetDeg = 0;
        maxFreeErr = Math.max(maxFreeErr, Math.abs(fp.dipFlexDeg - dipCoupled));
      } else {
        const maxPosContact = Math.min(25.0, DIP_CONTACT_NO_PIP_CAP + 0.35 * fp.pipFlexDeg);
        const safeDelta = clamp(inp[f].contactDipDeltaDeg, -30.0, maxPosContact);
        fp.dipFlexDeg = clamp(dipCoupled + safeDelta * k, DIP_CONTACT_MIN_DEG, DIP_CONTACT_MAX_DEG);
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
        vel: Array.from({ length: 5 }, () => ({ c: 0, b: 0, s: 0, k: 0, d: 0, p: 0 })),
        targetWrist: { flexionDeg: 0, deviationDeg: 0, pronationDeg: 0, tenodesisGain: 0.10 },
        curWrist: { flexionDeg: 0, deviationDeg: 0, pronationDeg: 0, tenodesisGain: 0.10 },
        velWrist: [0, 0, 0],
        manualReachActive: false, pinned: false, poseLocked: false, elbowSwivelDeg: 0.0,
        targetCharLocalPos: [0, 1.0, 0.25], pinWorldPos: [0, 1.0, 0.25], pinHandRot: [0, 0, 0],
        pinnedFingers: rel.map(cloneFinger),
        lockedFingers: rel.map(cloneFinger),
        lockedWrist: { flexionDeg: 0, deviationDeg: 0, pronationDeg: 0, tenodesisGain: 0.10 },
        lastWristCharLocal: [0, 1.0, 0.1], lastShoulderCharLocal: [0, 1.38, 0.0], lastArmReachLen: 0.56,
        solved: null,
      };
    };

    const ctrl = {
      active: false, mirrorLayout: false, activeHand: 1, selected: new Set([5, 6, 7, 8, 9]),
      hands: [mkSide(), mkSide()], surfaceContactTest: false, presetName: ["Relaxed", "Relaxed"],
      reachHeldSide: -1, dragMode: "none", dragLastX: 0, dragLastY: 0,
      ctrlHeld: false, ctrlDragActive: false, ctrlDragMovedPx: 0, poseLocked: false,
      _hasMousePos: false, _ctrlAnchorReady: false,
      lastSnap: { floorSnapY: 0, x: 0, z: 0, yawDeg: 0 },
      _hasCustomPose: false, _hudDirty: true, _lastHudMs: 0,

      isActive() { return ctrl.active; },
      isPoseLocked(side = -1) {
        if (side === 0 || side === 1) return Boolean(ctrl.hands[side].poseLocked);
        return Boolean(ctrl.hands[0].poseLocked || ctrl.hands[1].poseLocked);
      },
      isPoseActive() {
        return ctrl.active || ctrl._hasCustomPose || ctrl.poseLocked ||
          ctrl.hands[0].poseLocked || ctrl.hands[1].poseLocked ||
          ctrl.hands[0].pinned || ctrl.hands[1].pinned ||
          ctrl.hands[0].manualReachActive || ctrl.hands[1].manualReachActive;
      },
      getLayoutMap() { return ctrl.mirrorLayout ? LAYOUT_MIRROR : LAYOUT_LINEAR; },
      digitCodeToFinger(code) { const i = DIGIT_CODES.indexOf(code); return i < 0 ? -1 : ctrl.getLayoutMap()[i]; },
      fingerToDigitLabel(gIdx) { const i = ctrl.getLayoutMap().indexOf(gIdx); return i >= 0 ? DIGIT_KEY_LABELS[i] : "?"; },
      fingerSlotTag(gIdx) {
        if (gIdx < 0 || gIdx >= TOTAL_FINGERS) return "?";
        return (gIdx < 5 ? "L" : "R") + String((gIdx % 5) + 1);
      },
      getSelectedLabels() {
        return Array.from(ctrl.selected).sort((a, b) => a - b).map(i => ctrl.fingerSlotTag(i));
      },
      getSelectedSummary() {
        const sorted = Array.from(ctrl.selected).sort((a, b) => a - b);
        if (sorted.length === 0) return "None";
        if (sorted.length === TOTAL_FINGERS) return "L1..R5 (10)";
        if (sorted.length === 5 && sorted[0] === 0 && sorted[4] === 4) return "L1..L5";
        if (sorted.length === 5 && sorted[0] === 5 && sorted[4] === 9) return "R1..R5";
        const tags = sorted.map(i => ctrl.fingerSlotTag(i));
        return tags.length <= 5 ? tags.join(" ") : (tags.slice(0, 4).join(" ") + " +" + (tags.length - 4));
      },

      setActive(on) {
        const next = Boolean(on);
        if (next === ctrl.active) return ctrl.active;
        ctrl.active = next; ctrl.reachHeldSide = -1; ctrl.dragMode = "none";
        ctrl.ctrlDragActive = false; ctrl.ctrlDragMovedPx = 0;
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
      handleDigitKey(code, multiToggle = false) {
        const gIdx = ctrl.digitCodeToFinger(code);
        if (gIdx < 0) return -1;
        ctrl.selectFinger(gIdx, multiToggle);
        return gIdx;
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

      setPoseLocked(locked, side = -1) {
        const next = Boolean(locked);
        const sides = (side === 0 || side === 1) ? [side] : [0, 1];
        for (const s of sides) {
          const h = ctrl.hands[s];
          if (next) {
            h.poseLocked = true;
            h.lockedFingers = h.targetFingers.map(cloneFinger);
            h.curFingers = h.targetFingers.map(cloneFinger);
            h.lockedWrist = { ...h.targetWrist };
            h.curWrist = { ...h.targetWrist };
            for (let f = 0; f < 5; ++f) h.vel[f] = { c: 0, b: 0, s: 0, k: 0, d: 0, p: 0 };
            h.velWrist = [0, 0, 0];
            ctrl._hasCustomPose = true;
          } else {
            if (h.poseLocked) {
              h.targetFingers = h.lockedFingers.map(cloneFinger);
              h.curFingers = h.lockedFingers.map(cloneFinger);
              h.targetWrist = { ...h.lockedWrist };
              h.curWrist = { ...h.lockedWrist };
            }
            h.poseLocked = false;
          }
        }
        ctrl.poseLocked = ctrl.isPoseLocked();
        ctrl.solveNow();
        ctrl._hudDirty = true; updateHandHudDom(true); syncExternalHandButton();
        return ctrl.poseLocked;
      },
      togglePoseLock(side = -1) {
        return ctrl.setPoseLocked(!ctrl.isPoseLocked(side), side);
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
        if (h.pinned || h.poseLocked) return;
        const pF = makeGripPreset(presetId);
        const labels = { relaxed: "Relaxed", fist: "Fist", pinch: "Pinch", point: "Point", tabletop: "Flat/Intr", hook: "Hook" };
        const selOnSide = Array.from(ctrl.selected).filter(i => (i < 5 ? 0 : 1) === s);
        const applyAll = selOnSide.length === 0 || selOnSide.length === 5 || presetId === "relaxed" || presetId === "pinch" || presetId === "point";
        for (let f = 0; f < 5; ++f) {
          if (applyAll || ctrl.selected.has(s * 5 + f)) {
            h.targetFingers[f] = cloneFinger(pF[f]);
            if (presetId === "hook") h.targetFingers[f].phalanxBias = 0.85;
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
          if (!h.poseLocked) h.targetWrist.flexionDeg = h.targetWrist.deviationDeg = h.targetWrist.pronationDeg = 0;
        }
        ctrl._hudDirty = true; updateHandHudDom(true);
      },

      toggleSurfaceContactTest() {
        ctrl.surfaceContactTest = !ctrl.surfaceContactTest;
        for (const idx of ctrl.selected) {
          const s = idx < 5 ? 0 : 1, f = idx % 5;
          if (ctrl.hands[s].pinned || ctrl.hands[s].poseLocked) continue;
          ctrl.hands[s].targetFingers[f].externalTipContact01 = ctrl.surfaceContactTest ? 1.0 : 0.0;
          ctrl.hands[s].targetFingers[f].contactDipDeltaDeg = ctrl.surfaceContactTest ? -18.0 : 0.0;
        }
        ctrl._hudDirty = true; updateHandHudDom(true);
      },

      adjustSelectedCurl(deltaCurl) {
        let touched = false;
        for (const idx of ctrl.selected) {
          const s = idx < 5 ? 0 : 1, f = idx % 5, h = ctrl.hands[s];
          if (h.pinned || h.poseLocked) continue;
          h.targetFingers[f].curl01 = clamp01(h.targetFingers[f].curl01 + deltaCurl);
          ctrl.presetName[s] = "Custom"; touched = true;
        }
        if (touched) { ctrl._hasCustomPose = true; ctrl._hudDirty = true; }
      },

      applyWheelCurl(deltaCurl, opts = {}) {
        if (opts && opts.resetNeutralBias) {
          for (const idx of ctrl.selected) {
            const s = idx < 5 ? 0 : 1, f = idx % 5, h = ctrl.hands[s];
            if (h.pinned || h.poseLocked) continue;
            if (Math.abs(h.targetFingers[f].phalanxBias) < 0.08) h.targetFingers[f].phalanxBias = 0.0;
          }
        }
        ctrl.adjustSelectedCurl(deltaCurl);
      },

      resetPhalanxBias() {
        let touched = false;
        for (const idx of ctrl.selected) {
          const s = idx < 5 ? 0 : 1, f = idx % 5, h = ctrl.hands[s];
          if (h.pinned || h.poseLocked) continue;
          h.targetFingers[f].phalanxBias = 0.0;
          h.targetFingers[f].muscleBalance = 0.0;
          touched = true;
        }
        if (touched) { ctrl._hasCustomPose = true; ctrl._hudDirty = true; updateHandHudDom(true); }
      },

      // Vertical drag UP (dyPx < 0) -> distal/distal-middle phalanx bias (FDP/FDS coupled DIP=0.67*PIP).
      // Vertical drag DOWN (dyPx > 0) -> deeper middle + proximal MCP curl & thumb palmar opposition.
      // Horizontal drag (dxPx) -> natural finger abduction/splay (attenuated by MCP collateral ligaments).
      applyPhalanxDrag(dxPx, dyPx) {
        const dBias = -finiteOr(dyPx, 0) * 0.0085;
        const dSpread = finiteOr(dxPx, 0) * 0.0085;
        let touched = false;
        for (const idx of ctrl.selected) {
          const s = idx < 5 ? 0 : 1, f = idx % 5, h = ctrl.hands[s];
          if (h.pinned || h.poseLocked) continue;
          const tf = h.targetFingers[f];
          if (Math.abs(dBias) > 1e-6) {
            tf.phalanxBias = clamp(tf.phalanxBias + dBias, -1.0, 1.0);
            tf.muscleBalance = tf.phalanxBias > 0.0 ? tf.phalanxBias : 0.0;
            if (tf.curl01 < 0.68 && Math.abs(tf.phalanxBias) > 0.10) {
              tf.curl01 = clamp01(tf.curl01 + Math.abs(dBias) * 0.55);
            }
          }
          if (Math.abs(dSpread) > 1e-6) {
            tf.spreadS11 = clamp(tf.spreadS11 + dSpread * (f === 0 ? (s === 0 ? -1 : 1) : 1), -1.0, 1.0);
          }
          ctrl.presetName[s] = "Custom"; touched = true;
        }
        if (touched) { ctrl._hasCustomPose = true; ctrl._hudDirty = true; }
      },

      adjustSelectedBalanceAndSpread(deltaBal, deltaSpread) {
        let touched = false;
        for (const idx of ctrl.selected) {
          const s = idx < 5 ? 0 : 1, f = idx % 5, h = ctrl.hands[s];
          if (h.pinned || h.poseLocked) continue;
          const tf = h.targetFingers[f];
          if (Math.abs(deltaBal) > 1e-6) {
            tf.phalanxBias = clamp(tf.phalanxBias + deltaBal, -1.0, 1.0);
            tf.muscleBalance = tf.phalanxBias > 0.0 ? tf.phalanxBias : 0.0;
            if (tf.curl01 < 0.65 && Math.abs(tf.phalanxBias) > 0.12) tf.curl01 = clamp01(tf.curl01 + Math.abs(deltaBal) * 0.50);
          }
          if (Math.abs(deltaSpread) > 1e-6) {
            tf.spreadS11 = clamp(tf.spreadS11 + deltaSpread * (f === 0 ? (s === 0 ? -1 : 1) : 1), -1.0, 1.0);
          }
          ctrl.presetName[s] = "Custom"; touched = true;
        }
        if (touched) { ctrl._hasCustomPose = true; ctrl._hudDirty = true; }
      },

      getPhalanxBiasMode() {
        let sumPB = 0, sumB = 0, cnt = 0;
        for (const idx of ctrl.selected) {
          const h = ctrl.hands[idx < 5 ? 0 : 1];
          const src = h.pinned ? h.pinnedFingers : (h.poseLocked ? h.lockedFingers : h.curFingers);
          const cf = src[idx % 5];
          sumPB += cf.phalanxBias; sumB += cf.muscleBalance; cnt += 1;
        }
        const avgPB = cnt > 0 ? sumPB / cnt : 0.0;
        const avgB = cnt > 0 ? sumB / cnt : 0.0;
        if (avgPB > 0.18) return { code: "distal", label: "DISTAL BIAS (+" + Math.round(avgPB * 100) + "%)", avgBias: avgPB };
        if (avgPB < -0.18) return { code: "proximal", label: "PROX+MID+OPP (" + Math.round(avgPB * 100) + "%)", avgBias: avgPB };
        if (avgB < -0.25) return { code: "intrinsic", label: "INTRINSIC FLAT (" + Math.round(avgB * 100) + "%)", avgBias: avgPB };
        return { code: "uniform", label: "UNIFORM COUPLED", avgBias: avgPB };
      },

      getHudSnapshot() {
        return {
          active: ctrl.active,
          poseLocked: ctrl.isPoseLocked(),
          poseLockedSides: [ctrl.hands[0].poseLocked, ctrl.hands[1].poseLocked],
          pinnedSides: [ctrl.hands[0].pinned, ctrl.hands[1].pinned],
          ctrlHeld: ctrl.ctrlHeld,
          mirrorLayout: ctrl.mirrorLayout,
          activeHand: ctrl.activeHand,
          selectedIndices: Array.from(ctrl.selected).sort((a, b) => a - b),
          selectedLabels: ctrl.getSelectedLabels(),
          selectedSummary: ctrl.getSelectedSummary(),
          biasMode: ctrl.getPhalanxBiasMode(),
        };
      },

      adjustActiveWrist(dFlex, dPron, dDev) {
        const h = ctrl.hands[ctrl.activeHand];
        if (h.pinned || h.poseLocked) return;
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
          const srcF = h.pinned ? h.pinnedFingers : (h.poseLocked ? h.lockedFingers : h.curFingers);
          const srcW = h.pinned
            ? { flexionDeg: h.pinHandRot[0], deviationDeg: h.pinHandRot[1], pronationDeg: h.pinHandRot[2], tenodesisGain: h.curWrist.tenodesisGain }
            : (h.poseLocked ? h.lockedWrist : h.curWrist);
          h.solved = solveSingleHandBiomech(s, srcF, srcW);
        }
        return [ctrl.hands[0].solved, ctrl.hands[1].solved];
      },

      tick(dt) {
        const smooth = 0.045;
        for (let s = 0; s < 2; ++s) {
          const h = ctrl.hands[s];
          if (h.pinned || h.poseLocked) continue;
          for (let f = 0; f < 5; ++f) {
            const cf = h.curFingers[f], tf = h.targetFingers[f], vf = h.vel[f];
            let r = dampSpring(cf.curl01, vf.c, tf.curl01, dt, smooth); cf.curl01 = clamp01(r[0]); vf.c = r[1];
            r = dampSpring(cf.muscleBalance, vf.b, tf.muscleBalance, dt, smooth); cf.muscleBalance = clamp(r[0], -1, 1); vf.b = r[1];
            r = dampSpring(cf.spreadS11, vf.s, tf.spreadS11, dt, smooth); cf.spreadS11 = clamp(r[0], -1, 1); vf.s = r[1];
            r = dampSpring(cf.externalTipContact01, vf.k, tf.externalTipContact01, dt, smooth); cf.externalTipContact01 = clamp01(r[0]); vf.k = r[1];
            r = dampSpring(cf.contactDipDeltaDeg, vf.d, tf.contactDipDeltaDeg, dt, smooth); cf.contactDipDeltaDeg = clamp(r[0], -30, 25); vf.d = r[1];
            r = dampSpring(cf.phalanxBias, vf.p, tf.phalanxBias, dt, smooth); cf.phalanxBias = clamp(r[0], -1, 1); vf.p = r[1];
          }
          const cw = h.curWrist, tw = h.targetWrist, vw = h.velWrist;
          let rw = dampSpring(cw.flexionDeg, vw[0], tw.flexionDeg, dt, smooth); cw.flexionDeg = clamp(rw[0], WRIST_FLEX_MIN, WRIST_FLEX_MAX); vw[0] = rw[1];
          rw = dampSpring(cw.deviationDeg, vw[1], tw.deviationDeg, dt, smooth); cw.deviationDeg = clamp(rw[0], WRIST_DEV_MIN, WRIST_DEV_MAX); vw[1] = rw[1];
          rw = dampSpring(cw.pronationDeg, vw[2], tw.pronationDeg, dt, smooth); cw.pronationDeg = clamp(rw[0], FOREARM_PRON_MIN, FOREARM_PRON_MAX); vw[2] = rw[1];
        }
        ctrl.solveNow();
        if (ctrl.active || ctrl.poseLocked || ctrl.hands[0].pinned || ctrl.hands[1].pinned) updateHandHudDom(false);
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
  let hudEl = null, miniHudEl = null;

  function syncExternalHandButton() {
    if (typeof document === "undefined") return;
    const b = document.getElementById("rt-hands-btn");
    if (b) {
      const locked = controller.isPoseLocked();
      b.classList.toggle("on", controller.active || locked);
      b.textContent = controller.active
        ? (locked ? "Hands LOCK [G]" : "Hands ON [G]")
        : (locked ? "Grip LOCK [Shift+F]" : "Hands [G]");
    }
  }

  function injectHandHudStyles() {
    if (typeof document === "undefined" || document.getElementById("bs-hand-hud-css")) return;
    const st = document.createElement("style");
    st.id = "bs-hand-hud-css";
    st.textContent = [
      "#bs-hand-hud{position:absolute;left:50%;bottom:84px;transform:translateX(-50%);z-index:24;pointer-events:auto;display:none;flex-direction:column;gap:5px;min-width:548px;max-width:96%;background:rgba(10,15,24,0.92);backdrop-filter:blur(12px);border:1px solid #2e5378;border-radius:12px;padding:7px 10px;color:#e6edf7;box-shadow:0 12px 34px rgba(0,0,0,0.62);font-family:inherit;font-size:10px;user-select:none}",
      "#bs-hand-hud.show{display:flex} .bh-top{display:flex;align-items:center;gap:5px;flex-wrap:wrap}",
      "#bs-hand-mini-hud{position:absolute;left:50%;bottom:86px;transform:translateX(-50%);z-index:23;pointer-events:auto;display:none;align-items:center;gap:6px;background:rgba(10,16,26,0.90);backdrop-filter:blur(10px);border:1px solid #38e2b2;border-radius:99px;padding:3px 10px;color:#e6edf7;font-family:inherit;font-size:10px;box-shadow:0 8px 22px rgba(0,0,0,0.52);user-select:none}",
      "#bs-hand-mini-hud.show{display:flex}",
      ".bh-dot{width:7px;height:7px;border-radius:50%;background:#38e2b2;box-shadow:0 0 8px #38e2b2;flex-shrink:0} .bh-title{font-weight:700;color:#bff4ff}",
      ".bh-badge{padding:1.5px 6px;border-radius:99px;font-size:9.5px;font-weight:700;border:1px solid #2d4462;background:#131d2d;color:#9fb8d8;cursor:pointer}",
      ".bh-badge:hover{border-color:#52b7ff;color:#fff} .bh-badge.pin-on{background:#3c2a0d;border-color:#f5b942;color:#ffe09c;box-shadow:0 0 8px rgba(245,185,66,0.35)}",
      ".bh-badge.lock-on{background:#12382c;border-color:#38e2b2;color:#b8ffe8;box-shadow:0 0 8px rgba(56,226,178,0.40)}",
      ".bh-badge.ctrl-on{background:#232852;border-color:#7aa6ff;color:#d6e4ff;box-shadow:0 0 8px rgba(122,166,255,0.40)}",
      ".bh-badge.sel-pill{background:#102235;border-color:#35628c;color:#bce4ff;font-family:monospace;cursor:default}",
      ".bh-badge.mode-intr{background:#123446;border-color:#44c8ff;color:#a8ecff} .bh-badge.mode-hook{background:#3c1f2e;border-color:#ff78a8;color:#ffd0e1}",
      ".bh-badge.mode-prox{background:#1b2c4e;border-color:#68b0ff;color:#cde4ff}",
      ".bh-badge.mode-pwr{background:#143829;border-color:#45d483;color:#b8f5d2} .bh-badge.contact-on{background:#382313;border-color:#ff9c47;color:#ffd7b3}",
      ".bh-sep{width:1px;height:13px;background:#263850} .bh-telemetry{color:#9ab2cf;font-variant-numeric:tabular-nums;white-space:nowrap} .bh-telemetry strong{color:#e6edf7}",
      ".bh-fingers{display:flex;align-items:stretch;gap:8px;justify-content:center}",
      ".bh-hand-grp{display:flex;align-items:center;gap:3px;padding:3px 5px;border-radius:8px;background:rgba(17,25,38,0.78);border:1px solid #24364e}",
      ".bh-hand-grp.active-hand{border-color:#4bb5ff;background:rgba(20,35,56,0.86)} .bh-hand-grp.pinned-hand{border-color:#f5b942;background:rgba(44,32,14,0.68)}",
      ".bh-hand-grp.locked-hand{border-color:#38e2b2;background:rgba(14,42,36,0.72)}",
      ".bh-hlbl{font-size:9px;font-weight:700;color:#829ec0;padding:0 3px;cursor:pointer}",
      ".bh-fchip{display:flex;flex-direction:column;align-items:center;gap:1.5px;width:40px;padding:3px 2px;border-radius:6px;background:#0c121d;border:1px solid #24334a;cursor:pointer;color:#cbd9ec}",
      ".bh-fchip:hover{border-color:#52b7ff} .bh-fchip.sel{border-color:#38e2b2;background:#112b32;box-shadow:0 0 0 1px rgba(56,226,178,0.45)}",
      ".bh-fkey{font-family:monospace;font-size:8px;color:#e6c696;line-height:1}",
      ".bh-gauge{position:relative;width:12px;height:26px;border-radius:3px;background:#172133;overflow:hidden;border:1px solid #283850}",
      ".bh-fill-ensl{position:absolute;left:0;right:0;bottom:0;background:rgba(245,185,66,0.68)}",
      ".bh-fill-act{position:absolute;left:0;right:0;bottom:0;background:linear-gradient(180deg,#52d4ff,#38e2b2)}",
      ".bh-fname{font-size:8px;font-weight:700;color:#a8bed8;line-height:1} .bh-fdeg{font-size:7.5px;color:#7e98b8;font-variant-numeric:tabular-nums;line-height:1}",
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
      '<div class="bh-top"><span class="bh-dot"></span><span class="bh-title">10-FINGER LAB [G]</span>' +
      '<span class="bh-badge sel-pill" id="bh-sel-pill" title="Selected fingers (1..5=L1..L5, 6..0=R1..R5, Ctrl+1..0 multi-select)">Sel: R1..R5</span>' +
      '<button class="bh-badge mode-pwr" id="bh-mode-badge" title="Click to reset phalanx bias to neutral Uniform Coupled [N]">UNIFORM COUPLED</button>' +
      '<button class="bh-badge" id="bh-lock-btn" title="Freeze / Lock hand grip pose for WASD multitasking [Shift+F]">GRIP FREE [Shift+F]</button>' +
      '<span class="bh-badge" id="bh-ctrl-badge" style="display:none">CTRL MULTI+DRAG</span>' +
      '<button class="bh-badge" id="bh-pin-l" title="World-Pin Left Arm/Hand [F / MMB]">L FREE</button>' +
      '<button class="bh-badge" id="bh-pin-r" title="World-Pin Right Arm/Hand [F / MMB]">R FREE</button>' +
      '<button class="bh-badge" id="bh-fdp-badge" title="Toggle fingertip contact (passive DIP offset)">DIP=0.67*PIP</button>' +
      '<span class="bh-telemetry" id="bh-wrist-txt">Wrist F:0 D:0 P:0</span>' +
      '<button class="bh-badge" id="bh-layout-btn" style="margin-left:auto" title="Toggle Linear L1..R5 vs Mirror Palms">Linear L1..5|R1..5</button>' +
      '<button class="bh-pbtn exit" id="bh-close-btn">Off [G]</button></div>' +
      '<div class="bh-fingers" id="bh-fingers"></div>' +
      '<div class="bh-bot"><div class="bh-presets">' +
      '<button class="bh-pbtn" data-hpreset="relaxed">Relax [Z]</button><button class="bh-pbtn" data-hpreset="fist">Fist [X]</button>' +
      '<button class="bh-pbtn" data-hpreset="pinch">Pinch [C]</button><button class="bh-pbtn" data-hpreset="point">Point [V]</button>' +
      '<button class="bh-pbtn" data-hpreset="tabletop">Flat/Intr [B]</button><button class="bh-pbtn" data-hpreset="hook">Hook</button>' +
      '<button class="bh-pbtn" id="bh-neutral-bias" title="Reset phalanx bias to uniform coupled curl [N]">Uniform [N]</button>' +
      '<button class="bh-pbtn" id="bh-reset-arms">Reset Arms</button></div>' +
      '<div class="bh-hint">1..0:Select | Ctrl+1..0:Multi | Wheel:Curl | Ctrl/LMB Drag Up=Distal Down=Prox+Opp L/R=Splay | Shift+F:Lock | WASD:Walk</div></div>';
    wrap.appendChild(hudEl);

    miniHudEl = document.createElement("div");
    miniHudEl.id = "bs-hand-mini-hud";
    miniHudEl.innerHTML =
      '<span class="bh-dot"></span><span class="bh-title" id="bhm-status">HAND GRIP LOCKED</span>' +
      '<span class="bh-badge sel-pill" id="bhm-sel">Sel: R1..R5</span>' +
      '<span class="bh-badge mode-pwr" id="bhm-mode">UNIFORM COUPLED</span>' +
      '<button class="bh-pbtn" id="bhm-unlock">Unlock [Shift+F]</button>' +
      '<button class="bh-pbtn" id="bhm-open">Edit [G]</button>';
    wrap.appendChild(miniHudEl);

    hudEl.addEventListener("mousedown", e => e.stopPropagation());
    hudEl.addEventListener("wheel", e => e.stopPropagation());
    miniHudEl.addEventListener("mousedown", e => e.stopPropagation());
    const on = (id, fn) => { const el = document.getElementById(id); if (el) el.addEventListener("click", fn); };
    on("bh-pin-l", () => controller.togglePin(0)); on("bh-pin-r", () => controller.togglePin(1));
    on("bh-lock-btn", () => controller.togglePoseLock());
    on("bh-mode-badge", () => controller.resetPhalanxBias());
    on("bh-neutral-bias", () => controller.resetPhalanxBias());
    on("bh-fdp-badge", () => controller.toggleSurfaceContactTest());
    on("bh-layout-btn", () => controller.toggleNumberingLayout());
    on("bh-close-btn", () => controller.setActive(false)); on("bh-reset-arms", () => controller.resetArms());
    on("bhm-unlock", () => controller.togglePoseLock());
    on("bhm-open", () => controller.setActive(true));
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
    const locked = controller.isPoseLocked();
    const anyPinned = controller.hands[0].pinned || controller.hands[1].pinned;
    hudEl.classList.toggle("show", controller.active);
    if (miniHudEl) {
      const showMini = !controller.active && (locked || anyPinned);
      miniHudEl.classList.toggle("show", showMini);
      if (showMini) {
        const stEl = document.getElementById("bhm-status");
        const slEl = document.getElementById("bhm-sel");
        const mdEl = document.getElementById("bhm-mode");
        const bm = controller.getPhalanxBiasMode();
        if (stEl) stEl.textContent = locked ? "HAND GRIP LOCKED (WASD OK)" : "HAND PINNED (WASD OK)";
        if (slEl) slEl.textContent = "Sel: " + controller.getSelectedSummary();
        if (mdEl) {
          mdEl.className = "bh-badge " + (bm.code === "distal" ? "mode-hook" : (bm.code === "proximal" ? "mode-prox" : (bm.code === "intrinsic" ? "mode-intr" : "mode-pwr")));
          mdEl.textContent = bm.label;
        }
      }
    }
    if (!controller.active) return;

    const syncPin = (id, s, tag) => {
      const el = document.getElementById(id);
      if (!el) return;
      el.classList.toggle("pin-on", controller.hands[s].pinned);
      el.textContent = controller.hands[s].pinned ? (tag + " PINNED") : (controller.hands[s].manualReachActive ? (tag + " REACH") : (tag + " FREE"));
    };
    syncPin("bh-pin-l", 0, "L"); syncPin("bh-pin-r", 1, "R");
    const selPill = document.getElementById("bh-sel-pill");
    if (selPill) selPill.textContent = "Sel: " + controller.getSelectedSummary();
    const lockBtn = document.getElementById("bh-lock-btn");
    if (lockBtn) {
      lockBtn.classList.toggle("lock-on", locked);
      lockBtn.textContent = locked ? "GRIP LOCKED [Shift+F]" : "GRIP FREE [Shift+F]";
    }
    const ctrlBadge = document.getElementById("bh-ctrl-badge");
    if (ctrlBadge) {
      ctrlBadge.style.display = controller.ctrlHeld ? "inline-block" : "none";
      ctrlBadge.classList.toggle("ctrl-on", controller.ctrlHeld);
    }
    const layBtn = document.getElementById("bh-layout-btn");
    if (layBtn) layBtn.textContent = controller.mirrorLayout ? "Mirror L5..1|R1..5" : "Linear L1..5|R1..5";

    let anyContact = false;
    for (const idx of controller.selected) {
      const cf = controller.hands[idx < 5 ? 0 : 1].curFingers[idx % 5];
      if (cf.externalTipContact01 > 0.01) anyContact = true;
    }
    const bm = controller.getPhalanxBiasMode(), mBadge = document.getElementById("bh-mode-badge");
    if (mBadge) {
      mBadge.classList.remove("mode-intr", "mode-pwr", "mode-hook", "mode-prox");
      mBadge.classList.add(bm.code === "distal" ? "mode-hook" : (bm.code === "proximal" ? "mode-prox" : (bm.code === "intrinsic" ? "mode-intr" : "mode-pwr")));
      mBadge.textContent = bm.label;
    }
    const ah = controller.hands[controller.activeHand], fdpBadge = document.getElementById("bh-fdp-badge");
    if (fdpBadge) {
      fdpBadge.classList.toggle("contact-on", anyContact);
      fdpBadge.textContent = anyContact ? "CONTACT DIP" : ((ah.solved && ah.solved.apleyRingCapped) ? "DIP=0.67*PIP | APLEY" : "DIP=0.67*PIP LOCK");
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
      let html = '<div class="bh-hand-grp' + (controller.activeHand === side ? " active-hand" : "") + (h.pinned ? " pinned-hand" : "") + (h.poseLocked ? " locked-hand" : "") + '"><span class="bh-hlbl" data-hside="' + side + '" title="Select whole ' + label + ' hand (Shift+' + label[0] + ')">' + label + "</span>";
      for (const gIdx of order) {
        const f = gIdx % 5, fp = h.solved ? h.solved.fingers[f] : null;
        const srcF = h.pinned ? h.pinnedFingers[f] : (h.poseLocked ? h.lockedFingers[f] : h.curFingers[f]);
        const rawC = srcF.curl01, effC = fp ? fp.effectiveCurl01 : rawC;
        const degLbl = fp ? (fp.isThumb ? Math.round(fp.cmcOppositionDeg) + "o" : Math.round(fp.pipFlexDeg) + "&deg;") : "0&deg;";
        const slot = controller.fingerSlotTag(gIdx);
        const tip = fp ? (fp.isThumb ? (slot + " " + label + " Thumb | Opp:" + fp.cmcOppositionDeg.toFixed(0) + " Abd:" + fp.cmcAbductionDeg.toFixed(0) + " MCP:" + fp.mcpFlexDeg.toFixed(0) + " IP:" + fp.ipFlexDeg.toFixed(0)) : (slot + " " + label + " " + DIGIT_NAMES[f] + " | MCP:" + fp.mcpFlexDeg.toFixed(0) + " PIP:" + fp.pipFlexDeg.toFixed(0) + " DIP:" + fp.dipFlexDeg.toFixed(0))) : DIGIT_NAMES[f];
        html += '<div class="bh-fchip' + (controller.selected.has(gIdx) ? " sel" : "") + '" data-fidx="' + gIdx + '" title="' + tip + '"><span class="bh-fkey">' + controller.fingerToDigitLabel(gIdx) + ":" + slot + '</span><div class="bh-gauge"><div class="bh-fill-ensl" style="height:' + Math.round(effC * 100) + '%"></div><div class="bh-fill-act" style="height:' + Math.round(rawC * 100) + '%"></div></div><span class="bh-fname">' + DIGIT_SHORT[f] + '</span><span class="bh-fdeg">' + degLbl + "</span></div>";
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
      if (e.code === "ControlLeft" || e.code === "ControlRight") {
        if (!controller.ctrlHeld) {
          controller.ctrlHeld = true; controller.ctrlDragActive = false; controller.ctrlDragMovedPx = 0;
          controller._ctrlAnchorReady = false;
          controller._hudDirty = true; updateHandHudDom(true);
        }
        return;
      }
      if (e.code === "KeyG" && !e.ctrlKey && !e.altKey && !e.shiftKey && !e.repeat) {
        e.preventDefault(); e.stopImmediatePropagation(); controller.toggleActive(); return;
      }
      // Shift+F: Freeze / unfreeze hand pose for WASD multitasking (works even when Hand Lab HUD is closed!)
      if (e.code === "KeyF" && e.shiftKey && !e.ctrlKey && !e.altKey && !e.repeat) {
        e.preventDefault(); e.stopImmediatePropagation(); controller.togglePoseLock(); return;
      }
      if (!controller.active) return;
      if (["KeyW", "KeyA", "KeyS", "KeyD", "Space", "Tab", "Slash", "KeyH", "KeyP", "Minus", "Equal"].includes(e.code)) {
        if (e.code === "KeyA" && e.shiftKey && !e.ctrlKey && !e.altKey && !e.repeat) { e.preventDefault(); e.stopImmediatePropagation(); controller.selectAllTen(); }
        return;
      }
      if (DIGIT_CODES.includes(e.code) && !e.altKey && !e.shiftKey) {
        e.preventDefault(); e.stopImmediatePropagation();
        if (!e.repeat) controller.handleDigitKey(e.code, e.ctrlKey);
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
      if ((e.code === "KeyN" || e.code === "Backspace") && !e.ctrlKey && !e.altKey && !e.shiftKey) {
        e.preventDefault(); e.stopImmediatePropagation();
        if (!e.repeat) controller.resetPhalanxBias();
        return;
      }
      if (!e.ctrlKey && !e.altKey && !e.shiftKey) {
        const pm = { KeyZ: "relaxed", KeyX: "fist", KeyC: "pinch", KeyV: "point", KeyB: "tabletop" };
        if (pm[e.code]) { e.preventDefault(); e.stopImmediatePropagation(); if (!e.repeat) controller.applyPreset(pm[e.code]); }
      }
    }, true);

    window.addEventListener("keyup", e => {
      if (e.code === "ControlLeft" || e.code === "ControlRight") {
        controller.ctrlHeld = false; controller.ctrlDragActive = false; controller.ctrlDragMovedPx = 0;
        controller._hudDirty = true; updateHandHudDom(true);
      }
      if (e.code === "KeyQ" && controller.reachHeldSide === 0) { controller.reachHeldSide = -1; controller._hudDirty = true; }
      if (e.code === "KeyE" && controller.reachHeldSide === 1) { controller.reachHeldSide = -1; controller._hudDirty = true; }
    }, true);
    window.addEventListener("blur", () => {
      controller.reachHeldSide = -1; controller.dragMode = "none";
      controller.ctrlHeld = false; controller.ctrlDragActive = false; controller.ctrlDragMovedPx = 0;
      controller._hasMousePos = false; controller._ctrlAnchorReady = false;
    });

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
        controller._hasMousePos = true;
      }
    }, true);

    window.addEventListener("contextmenu", e => {
      if (controller.active && !e.altKey && e.target === document.getElementById("glcanvas")) {
        e.preventDefault(); e.stopImmediatePropagation();
      }
    }, true);

    window.addEventListener("mousemove", e => {
      if (!controller._hasMousePos) {
        controller.dragLastX = e.clientX; controller.dragLastY = e.clientY;
        controller._hasMousePos = true;
        if (e.ctrlKey) controller._ctrlAnchorReady = true;
        return;
      }
      if (!controller.active) { controller.dragLastX = e.clientX; controller.dragLastY = e.clientY; return; }
      if (controller.reachHeldSide >= 0) {
        const rawDx = e.clientX - controller.dragLastX, rawDy = e.clientY - controller.dragLastY;
        const dx = Math.abs(rawDx) < 120 ? rawDx : (Number.isFinite(e.movementX) ? e.movementX : 0);
        const dy = Math.abs(rawDy) < 120 ? rawDy : (Number.isFinite(e.movementY) ? e.movementY : 0);
        controller.dragLastX = e.clientX; controller.dragLastY = e.clientY;
        controller.nudgeReachScreen(controller.reachHeldSide, dx, dy, 0.0);
        return;
      }
      const dx = e.clientX - controller.dragLastX, dy = e.clientY - controller.dragLastY;
      controller.dragLastX = e.clientX; controller.dragLastY = e.clientY;
      if (controller.dragMode === "lmb") {
        e.preventDefault(); e.stopImmediatePropagation();
        controller.applyPhalanxDrag(dx, dy);
        return;
      }
      if (controller.dragMode === "rmb") {
        e.preventDefault(); e.stopImmediatePropagation();
        controller.adjustActiveWrist(dy * 0.42, e.shiftKey ? 0 : dx * 0.48, e.shiftKey ? dx * 0.30 : 0);
        return;
      }
      // Holding Ctrl over the canvas engages live hover-drag phalanx bias + splay after a tiny 6px deadzone
      if (e.ctrlKey && !e.altKey && e.target === document.getElementById("glcanvas")) {
        controller.ctrlHeld = true;
        if (!controller._ctrlAnchorReady) { controller._ctrlAnchorReady = true; return; }
        controller.ctrlDragMovedPx += Math.hypot(dx, dy);
        if (controller.ctrlDragMovedPx >= 6.0) {
          controller.ctrlDragActive = true;
          e.preventDefault(); e.stopImmediatePropagation();
          controller.applyPhalanxDrag(dx, dy);
        }
      }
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
      controller.applyWheelCurl(stepSign * 0.065, { resetNeutralBias: !controller.ctrlDragActive && controller.dragMode !== "lmb" });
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
      FDP_DIP_RATIO, DIP_FREE_MAX_DEG, DIP_CONTACT_NO_PIP_CAP, FLEX_ENSLAVING, LAYOUT_MIRROR, LAYOUT_LINEAR,
      DIGIT_CODES, DIGIT_KEY_LABELS,
      makeFingerInput, makeGripPreset, solveSingleHandBiomech, createHandFingerController, controller,
    };
  }
})();
