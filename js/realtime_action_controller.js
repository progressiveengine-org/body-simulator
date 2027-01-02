// SPDX-License-Identifier: AGPL-3.0-only
// Real-Time 60 FPS WASD Character Controller, 77-Action 4-Layer Multitask Runtime,
// Full Keyboard+Modifier Chords, Mouse Gaze/Pick, & Live World-Space WebGL2 Garment/Duvet Physics
(function () {
  "use strict";

  const CAT = (typeof window !== "undefined" && window.bsRealtimeActionCatalog)
    ? window.bsRealtimeActionCatalog
    : (typeof require === "function" ? require("./realtime_action_catalog.js") : null);
  if (!CAT) throw new Error("realtime_action_catalog.js must be loaded before realtime_action_controller.js");

  const {
    NUM_JOINTS, DEG2RAD, UPPER_MASK, HEAD_MASK,
    BS_ACTION_CATEGORIES, BS_HUMAN_ACTIONS, ACTION_MAP,
    PLAIN_DIGIT_MAP, SHIFT_DIGIT_MAP, ALT_DIGIT_MAP, CTRL_DIGIT_MAP,
    CTRL_SHIFT_DIGIT_MAP = {}, LETTER_ACTION_MAP, SHIFT_LETTER_ACTION_MAP = {}, APT_ACTION_TO_BASE,
    clamp, lerp, finiteOr, smoothstep, wrapAngleRad, wrapAngleDeg, shortestAngleDeg,
    makeEmptyPose, clearPose, dampSpringStep, evalActionPose,
  } = CAT;
  const FLOOR_RADIUS_LIMIT_M = 3.2;
  const LIVING_IDLE_BREATH_HZ = 0.25;
  const LIVING_IDLE_BREATH_W = 2.0 * Math.PI * LIVING_IDLE_BREATH_HZ;
  const LIVING_IDLE_WEIGHT_W = 1.45;

  // Deterministic, bounded organic Living Idle / Natural Poise pose generator:
  // ~0.25 Hz thoracic/abdominal breathing, contrapposto weight-shift sway, natural relaxed
  // elbow bend (~8-14 deg), soft inward wrist relaxation, and subtle micro-head drift.
  function evalLivingIdlePoise(tSec, brSec, out) {
    const t = finiteOr(tSec, 0.0);
    const bt = finiteOr(brSec, t) * LIVING_IDLE_BREATH_W;
    const br = Math.sin(bt);
    const brEase = br * Math.abs(br);
    const sw1 = Math.sin(t * LIVING_IDLE_WEIGHT_W);
    const sw2 = Math.sin(t * 0.72 + 1.15);
    const shift = clamp(sw1 * 0.72 + sw2 * 0.28, -1.0, 1.0);
    const posShift = Math.max(0.0, shift), negShift = Math.max(0.0, -shift);
    const yawDrift = Math.sin(t * 0.39 + 0.55) * 3.6 + Math.sin(t * 0.19 + 2.1) * 1.4;
    const pitchDrift = Math.sin(t * 0.31 + 1.35) * 1.7 + br * 0.55;
    const rollDrift = -shift * 1.1;

    out.rootRot[0] = -0.7 + br * 0.35;
    out.rootRot[1] = clamp(shift * 1.45, -2.2, 2.2);
    out.rootRot[2] = clamp(-shift * 1.75, -2.0, 2.0);
    out.rootOffset[0] = clamp(shift * 0.013, -0.016, 0.016);
    out.rootOffset[1] = 0.0;
    out.rootOffset[2] = 0.0;
    out.airY = 0.0;
    out.spinYawRate = 0.0;

    // Spine & abdominal breathing + contrapposto S-curve balance
    out.j[1][0] = 1.1 + br * 0.42;
    out.j[1][1] = -shift * 0.95;
    out.j[1][2] = -shift * 1.15;
    out.j[2][0] = -1.1 - brEase * 1.35;
    out.j[2][1] = shift * 1.15;
    out.j[2][2] = shift * 1.45;
    out.j[3][0] = pitchDrift * 0.52;
    out.j[3][1] = yawDrift * 0.54;
    out.j[3][2] = rollDrift * 0.55 + shift * 0.4;
    out.j[4][0] = pitchDrift * 0.42;
    out.j[4][1] = yawDrift * 0.46;
    out.j[4][2] = rollDrift * 0.40;
    out.j[5][0] = clamp(0.4 + Math.max(0, pitchDrift) * 0.25, 0.0, 1.2);

    // Clavicles & shoulders: gentle thoracic inhalation rise + contrapposto leveling
    out.j[6][0] = -brEase * 0.55;
    out.j[6][1] = 0.0;
    out.j[6][2] = 1.35 + brEase * 1.65 + posShift * 0.55;
    out.j[7][0] = -brEase * 0.55;
    out.j[7][1] = 0.0;
    out.j[7][2] = -1.35 - brEase * 1.65 - negShift * 0.55;

    // Relaxed asymmetric arms: natural elbow bend (~8-14 deg) & soft inward wrists
    out.j[8][0] = -3.6 + brEase * 0.85 + shift * 0.55;
    out.j[8][1] = -8.5 - shift * 1.35;
    out.j[8][2] = 4.0 + shift * 1.65 + negShift * 1.2;
    out.j[9][0] = -3.1 + brEase * 0.85 - shift * 0.55;
    out.j[9][1] = 8.5 - shift * 1.35;
    out.j[9][2] = -4.0 + shift * 1.65 - posShift * 1.2;

    const elL = clamp(-10.8 - brEase * 1.15 - shift * 1.85, -14.2, -8.0);
    const elR = clamp(-11.6 - brEase * 1.15 + shift * 1.85, -14.2, -8.0);
    out.j[10][0] = elL; out.j[10][1] = 4.5 + shift * 0.8; out.j[10][2] = 0.0;
    out.j[11][0] = elR; out.j[11][1] = -4.5 + shift * 0.8; out.j[11][2] = 0.0;

    out.j[12][0] = -4.2 - br * 0.45 + shift * 0.5;
    out.j[12][1] = 5.5 + shift * 1.0;
    out.j[12][2] = -3.6 - shift * 1.1;
    out.j[13][0] = -4.2 - br * 0.45 - shift * 0.5;
    out.j[13][1] = -5.5 + shift * 1.0;
    out.j[13][2] = 3.6 - shift * 1.1;

    // Contrapposto stance: loaded leg straightens, unloaded knee gently softens
    out.j[14][0] = -1.8 + posShift * 2.6;
    out.j[14][1] = 4.8;
    out.j[14][2] = 2.8 + shift * 1.15;
    out.j[15][0] = -1.8 + negShift * 2.6;
    out.j[15][1] = -4.8;
    out.j[15][2] = -2.8 + shift * 1.15;
    out.j[16][0] = 3.2 + negShift * 3.4;
    out.j[17][0] = 3.2 + posShift * 3.4;
    out.j[18][0] = -1.2 - negShift * 1.4;
    out.j[19][0] = -1.2 - posShift * 1.4;
    return { br, brEase, shift, yawDrift, pitchDrift, headYawRate: Math.cos(t * 0.39 + 0.55) * 1.4 + Math.cos(t * 0.19 + 2.1) * 0.27, headPitchRate: Math.cos(t * 0.31 + 1.35) * 0.53 + Math.cos(bt) * LIVING_IDLE_BREATH_W * 0.55 };
  }

  // Slow heavy ponytail damped-pendulum inertia state (strictly bounded, deterministic)
  const hairSway = { x: 0, z: 0, vx: 0, vz: 0, angX: 0, angZ: 0, lastHeadYaw: 0, lastHeadPitch: 0, lastVelX: 0, lastVelZ: 0, hasInit: false };
  function stepHairSway(dt, headYawDeg, headPitchDeg, bodyVx, bodyVz, idleT, idleAmp) {
    const d = clamp(finiteOr(dt, 1 / 60), 0.0005, 0.05);
    const hy = finiteOr(headYawDeg, 0), hp = finiteOr(headPitchDeg, 0);
    const bvx = finiteOr(bodyVx, 0), bvz = finiteOr(bodyVz, 0);
    if (!hairSway.hasInit) { hairSway.lastHeadYaw = hy; hairSway.lastHeadPitch = hp; hairSway.lastVelX = bvx; hairSway.lastVelZ = bvz; hairSway.hasInit = true; }
    const dYaw = clamp((hy - hairSway.lastHeadYaw) / d, -180, 180);
    const dPitch = clamp((hp - hairSway.lastHeadPitch) / d, -180, 180);
    hairSway.lastHeadYaw = hy; hairSway.lastHeadPitch = hp; hairSway.lastVelX = bvx; hairSway.lastVelZ = bvz;
    const k = 8.2, c = 3.6, amp = clamp(finiteOr(idleAmp, 0), 0.0, 1.0), it = finiteOr(idleT, 0);
    const idleFx = (Math.sin(it * LIVING_IDLE_WEIGHT_W + 0.4) * 0.22 + Math.sin(it * LIVING_IDLE_BREATH_W) * 0.10) * amp;
    const idleFz = (Math.cos(it * 0.72 + 0.9) * 0.18 + Math.sin(it * 1.3) * 0.08) * amp;
    const driveX = clamp(-dYaw * 0.004 - bvx * 0.08 + idleFx, -0.34, 0.34);
    const driveZ = clamp(-dPitch * 0.004 - bvz * 0.07 + idleFz, -0.34, 0.34);
    hairSway.vx += (driveX - k * hairSway.x - c * hairSway.vx) * d;
    hairSway.vz += (driveZ - k * hairSway.z - c * hairSway.vz) * d;
    hairSway.x = clamp(finiteOr(hairSway.x + hairSway.vx * d, 0), -0.055, 0.055);
    hairSway.z = clamp(finiteOr(hairSway.z + hairSway.vz * d, 0), -0.055, 0.055);
    hairSway.angX = hairSway.z * (180.0 / Math.PI);
    hairSway.angZ = hairSway.x * (180.0 / Math.PI);
    return hairSway;
  }

  function isHandLayerActive() {
    return Boolean(typeof window !== "undefined" && window.bsHandFingerController &&
      typeof window.bsHandFingerController.isActive === "function" && window.bsHandFingerController.isActive());
  }

  function getAptWorld() {
    return (typeof window !== "undefined" && window.bsApartmentWorld && typeof window.bsApartmentWorld.isEnabled === "function")
      ? window.bsApartmentWorld : null;
  }

  function computeAptAirY(poseOv, aptPhys) {
    if (!poseOv || !poseOv.active) return 0.0;
    const sy = finiteOr(poseOv.seatY, 0);
    if (sy <= 0.001) return 0.0;
    const seated = aptPhys ? aptPhys.seatedObject : null;
    if (seated === "bed" || seated === "pullup_bar" || seated === "yoga_mat") return sy;
    return Math.max(0.0, sy - 0.43);
  }

  // ============================================================================
  // Stateful 60 FPS Character Controller + World-Space Garment State Machine
  // ============================================================================
  function createRealtimeActionRuntime() {
    const curEuler = Array.from({ length: NUM_JOINTS }, () => [0, 0, 0]);
    const velEuler = Array.from({ length: NUM_JOINTS }, () => [0, 0, 0]);
    const curRootRot = [0, 0, 0], velRootRot = [0, 0, 0], curRootOff = [0, 0, 0], velRootOff = [0, 0, 0];
    const basePose = makeEmptyPose(), upperPose = makeEmptyPose(), headPose = makeEmptyPose(), targetPose = makeEmptyPose(), idlePose = makeEmptyPose();
    const lastAtlasIdle = Array.from({ length: NUM_JOINTS }, () => [0, 0, 0]);
    const lastAtlasRoot = [0, 0, 0];

    const rt = {
      active: false, hudOpen: false, cheatsheetOpen: false, paused: false,
      speedMult: 1.0, followCam: true, breathingEnabled: true,
      livingIdleEnabled: true, livingIdleAtlasArmed: true, livingIdleWeight: 1.0, livingIdleTime: 0,
      worldX: 0, worldY: 0, worldZ: 0, worldYawDeg: 0,
      velFwd: 0, velStrafe: 0, speedMps: 0, yawRateDeg: 0, navTarget: null,
      crouchToggled: false, crouchHeld: false, inAir: false, isHighLeap: false, jumpVelY: 0, jumpAirY: 0, landPulse: 0,
      gazeEnabled: true, gazeTargetYaw: 0, gazeTargetPitch: 0, gazeYaw: 0, gazePitch: 0,
      outfitId: "white_swimsuit", duvetCovered: false, duvetProgress: 0,
      garment: { enabled: true, state: "worn", progress: 0, worldX: 0, worldY: 0, worldZ: 0, worldYawDeg: 0, dropVelY: 0, dropAirY: 0, swayX: 0, swayZ: 0, lastHandWorld: null, afterPickup: null },
      baseActionId: "idle_breathe", manualBaseId: "idle_breathe",
      upperActionId: null, upperWeight: 0, headActionId: null, headWeight: 0,
      actionTime: 0, upperTime: 0, headTime: 0, locoPhaseTime: 0, blendTimeSec: 0.14,
      keys: new Set(), curEuler, curRootRot, curRootOff, curAirY: 0,
      aptPoseLabel: null, _hasLastApt: false, _lastAptX: 0, _lastAptZ: 0,
      selectedCategory: "all", searchQuery: "", camPresetIdx: 0,

      setActive(on) {
        const next = Boolean(on);
        if (next === rt.active) return;
        rt.active = next; rt.keys.clear(); rt.crouchHeld = false; rt.navTarget = null;
        if (next) rt.syncFromExternalState();
      },
      syncFromExternalState(extState) {
        const s = extState || (typeof state !== "undefined" ? state : null);
        if (!s) return;
        for (let i = 0; i < NUM_JOINTS; ++i) for (let k = 0; k < 3; ++k) {
          curEuler[i][k] = finiteOr(s.jointEuler && s.jointEuler[i] ? s.jointEuler[i][k] : 0, 0); velEuler[i][k] = 0;
        }
        for (let k = 0; k < 3; ++k) { curRootRot[k] = finiteOr(s.rootRot ? s.rootRot[k] : 0, 0); velRootRot[k] = curRootOff[k] = velRootOff[k] = 0; }
      },
      resetPosition() {
        const aptW = getAptWorld();
        if (aptW && aptW.isEnabled() && typeof aptW.standUp === "function") aptW.standUp();
        rt.worldX = rt.worldY = rt.worldZ = rt.worldYawDeg = rt.velFwd = rt.velStrafe = rt.speedMps = 0;
        rt.inAir = rt.isHighLeap = false; rt.jumpVelY = rt.jumpAirY = rt.curAirY = rt.landPulse = 0; rt.navTarget = null;
        rt.aptPoseLabel = null; rt._hasLastApt = false;
        if (rt.garment.state === "on_floor") {
          let gx = 0.25, gz = 0.25;
          if (aptW && aptW.isEnabled() && typeof aptW.resolveWalk === "function") {
            const wRes = aptW.resolveWalk(gx, gz, 0.16); gx = wRes.x; gz = wRes.z;
          }
          rt.garment.worldX = gx; rt.garment.worldZ = gz; rt.garment.dropAirY = 0;
        }
      },
      setWalkTarget(x, z, onArrive) {
        const aptW = getAptWorld();
        let tx = x, tz = z;
        if (aptW && aptW.isEnabled() && typeof aptW.resolveWalk === "function") {
          const wRes = aptW.resolveWalk(x, z, 0.24);
          tx = wRes.x; tz = wRes.z;
        } else {
          const r = Math.hypot(x, z);
          const sc = r > FLOOR_RADIUS_LIMIT_M ? FLOOR_RADIUS_LIMIT_M / r : 1;
          tx = x * sc; tz = z * sc;
        }
        rt.navTarget = { x: tx, z: tz, onArrive: onArrive || null };
        rt.crouchToggled = false; rt.manualBaseId = "idle_breathe";
      },
      triggerJump(highLeap) {
        if (rt.inAir) return;
        rt.navTarget = null; rt.crouchToggled = false; rt.inAir = true; rt.isHighLeap = Boolean(highLeap);
        rt.jumpVelY = highLeap ? 3.60 : 2.85; rt.jumpAirY = 0.001; rt.landPulse = 0;
      },
      toggleCrouch() {
        rt.crouchToggled = !rt.crouchToggled;
        rt.manualBaseId = rt.crouchToggled ? "crouch_sneak" : (rt.manualBaseId === "crouch_sneak" ? "idle_breathe" : rt.manualBaseId);
      },
      clearUpper() { rt.upperActionId = null; },
      clearHead() { rt.headActionId = null; },
      applyOutfit(outfitId) {
        const nextId = outfitId || "white_swimsuit";
        const studio = (typeof window !== "undefined" && window.AppearanceStudio) ? window.AppearanceStudio : null;
        if (studio && typeof studio.setOutfit === "function") {
          studio.setOutfit(nextId);
        }
        rt.outfitId = nextId;
        const isBare = (nextId === "nude");
        rt.garment.enabled = !isBare;
        rt.garment.state = isBare ? "on_floor" : "worn";
        rt.garment.progress = isBare ? 1 : 0;
        if (typeof state !== "undefined") {
          state.showClothing = !isBare;
          const cBtn = typeof document !== "undefined" ? document.getElementById("btn-clothing") : null;
          if (cBtn) cBtn.classList.toggle("active", state.showClothing);
          if (typeof window !== "undefined" && typeof window.bsSyncQuickLayerPill === "function") window.bsSyncQuickLayerPill();
        }
        return rt.outfitId;
      },
      toggleUnderwear() {
        const cur = (typeof state !== "undefined" && state.appearanceControls && state.appearanceControls.outfitId)
          ? state.appearanceControls.outfitId : rt.outfitId;
        const next = (cur === "white_underwear") ? "white_swimsuit" : "white_underwear";
        rt.applyOutfit(next);
        rt.upperActionId = "toggle_underwear"; rt.upperTime = 0;
        return next;
      },
      cycleOutfit() {
        const studio = (typeof window !== "undefined" && window.AppearanceStudio && typeof window.AppearanceStudio.getOutfits === "function")
          ? window.AppearanceStudio : null;
        const censored = Boolean(typeof state !== "undefined" && state.appearanceControls && state.appearanceControls.editionMode === "CENSORED");
        const presets = studio
          ? studio.getOutfits().filter(o => !censored || !o.adultOnly).map(o => o.id)
          : (censored ? ["white_swimsuit", "white_underwear", "sonnenfest_denim"] : ["white_swimsuit", "white_underwear", "sonnenfest_denim", "white_panties", "nude"]);
        const cur = (typeof state !== "undefined" && state.appearanceControls && state.appearanceControls.outfitId)
          ? state.appearanceControls.outfitId : rt.outfitId;
        const idx = presets.indexOf(cur);
        const next = presets[(idx + 1 + presets.length) % presets.length] || "white_swimsuit";
        rt.applyOutfit(next);
        rt.upperActionId = "cycle_outfit"; rt.upperTime = 0;
        return next;
      },
      setDuvetCovered(on) {
        const next = Boolean(on);
        rt.duvetCovered = next;
        rt.upperActionId = next ? "duvet_cover" : "duvet_uncover";
        rt.upperTime = 0;
        const aptW = getAptWorld();
        if (aptW && aptW.isEnabled() && typeof aptW.setDuvetCovered === "function") aptW.setDuvetCovered(next);
        return rt.duvetCovered;
      },
      toggleDuvetCover() { return rt.setDuvetCovered(!rt.duvetCovered); },
      toggleLivingIdle(force) {
        rt.livingIdleEnabled = (typeof force === "boolean") ? force : !rt.livingIdleEnabled;
        if (rt.livingIdleEnabled) { rt.livingIdleAtlasArmed = true; rt.livingIdleWeight = Math.max(rt.livingIdleWeight, 0.35); }
        updatePillDom(true);
        return rt.livingIdleEnabled;
      },
      getHairSway() {
        return { x: hairSway.x, z: hairSway.z, angleXDeg: hairSway.angX, angleZDeg: hairSway.angZ, velX: hairSway.vx, velZ: hairSway.vz };
      },
      stepAtlasLivingIdle(rawDt, extState) {
        const s = extState || (typeof state !== "undefined" ? state : null);
        if (!s || !s.jointEuler || !s.rootRot) return;
        const dt = clamp(finiteOr(rawDt, 1 / 60), 0.0005, 0.05);
        const isStanding = (!s.poseName || s.poseName === "standing");
        const isPlaying = (s.playing !== false);
        const doBreath = rt.breathingEnabled && (typeof s.breathing === "boolean" ? s.breathing : true);
        let maxZero = 0, maxDiff = 0;
        for (let i = 0; i < NUM_JOINTS; ++i) for (let k = 0; k < 3; ++k) {
          const cur = finiteOr(s.jointEuler[i] ? s.jointEuler[i][k] : 0, 0);
          maxZero = Math.max(maxZero, Math.abs(cur));
          maxDiff = Math.max(maxDiff, Math.abs(cur - lastAtlasIdle[i][k]));
        }
        for (let k = 0; k < 3; ++k) maxZero = Math.max(maxZero, Math.abs(finiteOr(s.rootRot[k], 0)));
        if (!isStanding) rt.livingIdleAtlasArmed = false;
        else if (maxZero < 0.08) rt.livingIdleAtlasArmed = true;
        else if (rt.livingIdleAtlasArmed && maxDiff > 0.65) rt.livingIdleAtlasArmed = false;
        const canIdle = rt.livingIdleEnabled && isStanding && isPlaying && !s.dragging && doBreath && rt.livingIdleAtlasArmed;
        let headYaw = finiteOr((s.jointEuler[3] ? s.jointEuler[3][1] : 0) + (s.jointEuler[4] ? s.jointEuler[4][1] : 0), 0);
        let headPitch = finiteOr((s.jointEuler[3] ? s.jointEuler[3][0] : 0) + (s.jointEuler[4] ? s.jointEuler[4][0] : 0), 0);
        let hRateYaw = 0, hRatePitch = 0;
        if (!rt.livingIdleEnabled) {
          rt.livingIdleWeight = 0;
          if (rt.livingIdleAtlasArmed && maxZero > 1e-4) {
            const fade = 1 - Math.exp(-dt * 7.5);
            for (let k = 0; k < 3; ++k) { const nv = lerp(finiteOr(s.rootRot[k], 0), 0, fade); s.rootRot[k] = Math.abs(nv) < 0.005 ? 0 : nv; lastAtlasRoot[k] = s.rootRot[k]; }
            for (let i = 0; i < NUM_JOINTS; ++i) for (let k = 0; k < 3; ++k) { const nv = lerp(finiteOr(s.jointEuler[i][k], 0), 0, fade); s.jointEuler[i][k] = Math.abs(nv) < 0.005 ? 0 : nv; lastAtlasIdle[i][k] = s.jointEuler[i][k]; }
            headYaw = 0; headPitch = 0;
          }
        } else {
          rt.livingIdleWeight = lerp(rt.livingIdleWeight, canIdle ? 1.0 : 0.0, 1 - Math.exp(-dt * 6.0));
          if (rt.livingIdleWeight < 0.0005) rt.livingIdleWeight = 0;
          if (canIdle && isPlaying) rt.livingIdleTime += dt * clamp(finiteOr(s.animSpeed, 1.0), 0.1, 2.2);
          const w = rt.livingIdleWeight;
          if (rt.livingIdleAtlasArmed && w > 0.0005) {
            const res = evalLivingIdlePoise(rt.livingIdleTime, rt.livingIdleTime, idlePose);
            for (let k = 0; k < 3; ++k) s.rootRot[k] = lastAtlasRoot[k] = finiteOr(idlePose.rootRot[k] * w, 0);
            for (let i = 0; i < NUM_JOINTS; ++i) for (let k = 0; k < 3; ++k) { const v = finiteOr(idlePose.j[i][k] * w, 0); s.jointEuler[i][k] = lastAtlasIdle[i][k] = v; }
            headYaw = (idlePose.j[3][1] + idlePose.j[4][1]) * w;
            headPitch = (idlePose.j[3][0] + idlePose.j[4][0]) * w;
            hRateYaw = res.headYawRate * w; hRatePitch = res.headPitchRate * w;
          }
        }
        if (isPlaying) stepHairSway(dt, headYaw, headPitch, 0, 0, rt.livingIdleTime, rt.livingIdleWeight + Math.min(1, Math.abs(hRateYaw) + Math.abs(hRatePitch)) * 0.4);
      },
      returnToIdle() {
        const aptW = getAptWorld();
        if (aptW && aptW.isEnabled() && typeof aptW.standUp === "function") aptW.standUp();
        rt.crouchToggled = false; rt.navTarget = null; rt.manualBaseId = rt.baseActionId = "idle_breathe";
        rt.upperActionId = null; rt.headActionId = null; rt.actionTime = 0;
        rt.duvetCovered = false;
        rt.aptPoseLabel = null;
        const g = rt.garment;
        if (g.state === "undressing") { g.state = "on_floor"; g.progress = 1; }
        else if (g.state === "putting_on") { g.state = "worn"; g.progress = 0; }
        else if (g.state === "picking_up") { g.state = "held"; g.progress = 1; }
      },
      startUndress() {
        const g = rt.garment; g.enabled = true;
        if (g.state !== "worn") return false;
        rt.navTarget = null; rt.crouchToggled = false; rt.upperActionId = null;
        g.state = "undressing"; g.progress = 0; g.afterPickup = null;
        g.worldX = rt.worldX; g.worldZ = rt.worldZ; g.worldYawDeg = rt.worldYawDeg;
        rt.manualBaseId = rt.baseActionId = "undress_garment"; rt.actionTime = 0;
        return true;
      },
      startPickup(afterMode) {
        const g = rt.garment;
        if (!g.enabled) return false;
        if (g.state === "held") {
          if (afterMode === "put_on") return rt.startPutOn();
          if (afterMode === "inspect") { rt.upperActionId = "inspect_garment"; rt.upperTime = 0; return true; }
          return false;
        }
        if (g.state !== "on_floor") return false;
        g.afterPickup = afterMode || null;
        const dx = g.worldX - rt.worldX, dz = g.worldZ - rt.worldZ, dist = Math.hypot(dx, dz);
        if (dist > 0.52) {
          rt.setWalkTarget(g.worldX - (dx / dist) * 0.32, g.worldZ - (dz / dist) * 0.32, () => {
            rt.worldYawDeg = wrapAngleDeg(Math.atan2(g.worldX - rt.worldX, g.worldZ - rt.worldZ) / DEG2RAD);
            g.state = "picking_up"; g.progress = 0; rt.manualBaseId = rt.baseActionId = "pickup_garment"; rt.actionTime = 0;
          });
          return true;
        }
        if (dist > 0.05) rt.worldYawDeg = wrapAngleDeg(Math.atan2(dx, dz) / DEG2RAD);
        rt.navTarget = null; rt.crouchToggled = false; rt.upperActionId = null;
        g.state = "picking_up"; g.progress = 0; rt.manualBaseId = rt.baseActionId = "pickup_garment"; rt.actionTime = 0;
        return true;
      },
      startDropGarment() {
        const g = rt.garment;
        if (!g.enabled || g.state !== "held") return false;
        const rad = rt.worldYawDeg * DEG2RAD;
        g.state = "on_floor"; g.progress = 1; g.afterPickup = null;
        let gx = rt.worldX + Math.sin(rad) * 0.28 - Math.cos(rad) * 0.14;
        let gz = rt.worldZ + Math.cos(rad) * 0.28 + Math.sin(rad) * 0.14;
        const aptW = getAptWorld();
        if (aptW && aptW.isEnabled() && typeof aptW.resolveWalk === "function") {
          const wRes = aptW.resolveWalk(gx, gz, 0.16);
          gx = wRes.x; gz = wRes.z;
        } else {
          gx = clamp(gx, -FLOOR_RADIUS_LIMIT_M, FLOOR_RADIUS_LIMIT_M);
          gz = clamp(gz, -FLOOR_RADIUS_LIMIT_M, FLOOR_RADIUS_LIMIT_M);
        }
        g.worldX = gx; g.worldZ = gz;
        g.worldYawDeg = rt.worldYawDeg; g.dropAirY = 0.72; g.dropVelY = -0.35;
        rt.upperActionId = "drop_garment"; rt.upperTime = 0;
        return true;
      },
      startPutOn() {
        const g = rt.garment; g.enabled = true;
        if (g.state === "worn" || g.state === "putting_on") return false;
        if (g.state === "on_floor") return rt.startPickup("put_on");
        if (g.state !== "held") return false;
        rt.navTarget = null; rt.crouchToggled = false; rt.upperActionId = null;
        g.state = "putting_on"; g.progress = 0; g.afterPickup = null;
        rt.manualBaseId = rt.baseActionId = "put_on_garment"; rt.actionTime = 0;
        return true;
      },
      triggerContextInteract() {
        const g = rt.garment;
        const gDist = (g.enabled && g.state === "on_floor")
          ? Math.hypot(g.worldX - rt.worldX, g.worldZ - rt.worldZ)
          : Infinity;
        const hasGarment = gDist < 1.35;

        const aptW = getAptWorld();
        if (aptW && aptW.isEnabled()) {
          const phys = typeof aptW.getPhysiologyState === "function" ? aptW.getPhysiologyState() : null;
          const near = typeof aptW.getNearestObject === "function" ? aptW.getNearestObject(rt.worldX, rt.worldZ) : null;
          const aptSeated = Boolean(phys && phys.seatedObject);
          const hasAptObj = aptSeated || Boolean(near && near.inRange);
          const aptDist = aptSeated ? 0.0 : (near && near.inRange ? near.dist : Infinity);

          if (hasGarment && (!hasAptObj || gDist < aptDist)) {
            return rt.startPickup(null);
          }
          if (hasAptObj && typeof aptW.triggerContextAction === "function") {
            if (typeof aptW.isAutonomousAI === "function" && aptW.isAutonomousAI() && typeof aptW.setAutonomousAI === "function") {
              aptW.setAutonomousAI(false);
            }
            const res = aptW.triggerContextAction();
            if (res && res.ok) {
              rt.navTarget = null;
              rt.velFwd = 0; rt.velStrafe = 0; rt.speedMps = 0;
              return true;
            }
          }
        }
        return hasGarment ? rt.startPickup(null) : false;
      },
      triggerAction(actionId) {
        if (actionId === "drop_or_grab") return rt.garment.state === "held" ? rt.startDropGarment() : rt.triggerAction("reach_grab");
        if (actionId === "pickup_or_drink") return rt.garment.state === "on_floor" ? rt.startPickup(null) : rt.triggerAction("drink_cup");
        if (actionId === "undress_garment") return rt.startUndress();
        if (actionId === "pickup_garment") return rt.startPickup(null);
        if (actionId === "put_on_garment") return rt.startPutOn();
        if (actionId === "drop_garment") return rt.startDropGarment();
        if (actionId === "toggle_underwear") { rt.toggleUnderwear(); return true; }
        if (actionId === "cycle_outfit") { rt.cycleOutfit(); return true; }
        if (actionId === "duvet_cover") { rt.setDuvetCovered(true); return true; }
        if (actionId === "duvet_uncover") { rt.setDuvetCovered(false); return true; }
        if (actionId === "toggle_duvet") { rt.toggleDuvetCover(); return true; }
        if (actionId === "inspect_garment") {
          if (rt.garment.state === "on_floor") return rt.startPickup("inspect");
          rt.upperActionId = (rt.upperActionId === "inspect_garment") ? null : "inspect_garment"; rt.upperTime = 0; return true;
        }
        const act = ACTION_MAP.get(actionId);
        if (!act) return false;
        if (act.id === "idle_breathe") { rt.returnToIdle(); return true; }
        if (act.id === "jump_land") { rt.triggerJump(false); return true; }
        if (act.id === "high_leap") { rt.triggerJump(true); return true; }
        if (act.id === "crouch_sneak") { rt.toggleCrouch(); return true; }
        if (act.layer === "head") {
          rt.headActionId = (rt.headActionId === act.id) ? null : act.id; rt.headTime = 0; return true;
        }
        if (act.layer === "upper") {
          rt.upperActionId = (rt.upperActionId === act.id) ? null : act.id; rt.upperTime = 0; return true;
        }
        rt.navTarget = null; rt.crouchToggled = false; rt.manualBaseId = rt.baseActionId = act.id; rt.actionTime = 0;
        if (act.category === "athletics" || act.category === "postures" || act.category === "bathroom" || act.id === "spin_pirouette") {
          rt.upperActionId = null;
        }
        return true;
      },
      step(rawDt, extState) {
        if (!rt.active) return;
        const dt = clamp(finiteOr(rawDt, 1 / 60), 0.0005, 0.05);
        const effDt = rt.paused ? 0 : dt * clamp(rt.speedMult, 0.25, 2.0);
        rt.actionTime += effDt; rt.upperTime += effDt; rt.headTime += effDt;
        if (!rt.paused) {
          rt.duvetProgress = lerp(rt.duvetProgress, rt.duvetCovered ? 1.0 : 0.0, 1 - Math.exp(-dt * 4.5));
          if (rt.duvetProgress < 0.002 && !rt.duvetCovered) rt.duvetProgress = 0;
        }

        // 1. Garment timeline & floor drop gravity
        const g = rt.garment;
        if (!rt.paused) {
          if (g.state === "on_floor" && g.dropAirY > 0) {
            g.dropAirY += g.dropVelY * dt; g.dropVelY -= 9.81 * dt;
            if (g.dropAirY <= 0) { g.dropAirY = g.dropVelY = 0; }
          }
          if (g.state === "undressing") {
            g.progress = clamp(g.progress + effDt / 2.0, 0, 1);
            if (g.progress >= 1) {
              const rad = rt.worldYawDeg * DEG2RAD;
              let gx = rt.worldX + Math.sin(rad) * 0.14, gz = rt.worldZ + Math.cos(rad) * 0.14;
              const aptW0 = getAptWorld();
              if (aptW0 && aptW0.isEnabled() && typeof aptW0.resolveWalk === "function") {
                const wRes = aptW0.resolveWalk(gx, gz, 0.16); gx = wRes.x; gz = wRes.z;
              }
              g.state = "on_floor"; g.worldX = gx; g.worldZ = gz;
              g.worldYawDeg = rt.worldYawDeg; g.dropAirY = 0; rt.manualBaseId = "idle_breathe";
            }
          } else if (g.state === "picking_up") {
            g.progress = clamp(g.progress + effDt / 0.95, 0, 1);
            if (g.progress >= 1) {
              g.state = "held"; const nextAct = g.afterPickup; g.afterPickup = null;
              if (nextAct === "put_on") { g.state = "putting_on"; g.progress = 0; rt.manualBaseId = "put_on_garment"; rt.actionTime = 0; }
              else if (nextAct === "inspect") { rt.manualBaseId = "idle_breathe"; rt.upperActionId = "inspect_garment"; rt.upperTime = 0; }
              else rt.manualBaseId = "idle_breathe";
            }
          } else if (g.state === "putting_on") {
            g.progress = clamp(g.progress + effDt / 2.0, 0, 1);
            if (g.progress >= 1) { g.state = "worn"; g.progress = 0; rt.manualBaseId = "idle_breathe"; }
          }
        }

        // 2. WASD + Q/E + Shift/Ctrl/Alt + autonomous walk-to-point
        const handLayerOn = isHandLayerActive();
        const kW = rt.keys.has("KeyW") ? 1 : 0, kS = rt.keys.has("KeyS") ? 1 : 0;
        const kA = rt.keys.has("KeyA") ? 1 : 0, kD = rt.keys.has("KeyD") ? 1 : 0;
        const kQ = (!handLayerOn && rt.keys.has("KeyQ")) ? 1 : 0;
        const kE = (!handLayerOn && rt.keys.has("KeyE")) ? 1 : 0;
        const sprinting = rt.keys.has("ShiftLeft") || rt.keys.has("ShiftRight");
        const altSlow = rt.keys.has("AltLeft") || rt.keys.has("AltRight");
        const crouching = rt.crouchToggled || (!handLayerOn && rt.crouchHeld);

        const aptW = getAptWorld();
        const aptEnabled = Boolean(aptW && aptW.isEnabled());
        let aptPhys = (aptEnabled && typeof aptW.getPhysiologyState === "function") ? aptW.getPhysiologyState() : null;
        let aptPoseOv = (aptEnabled && typeof aptW.getPoseOverride === "function") ? aptW.getPoseOverride() : null;

        let inpFwd = kW - kS, inpTurn = kA - kD, inpStrafe = kQ - kE;
        const manualKeys = (inpFwd !== 0 || inpTurn !== 0 || inpStrafe !== 0);
        if (manualKeys) rt.navTarget = null;
        if (aptEnabled && manualKeys) {
          if (typeof aptW.isAutonomousAI === "function" && aptW.isAutonomousAI() && typeof aptW.setAutonomousAI === "function") {
            aptW.setAutonomousAI(false);
          }
          if (aptPhys && aptPhys.seatedObject && typeof aptW.standUp === "function") {
            aptW.standUp();
            aptPhys = typeof aptW.getPhysiologyState === "function" ? aptW.getPhysiologyState() : aptPhys;
            aptPoseOv = typeof aptW.getPoseOverride === "function" ? aptW.getPoseOverride() : null;
          }
        }
        const aptAI = Boolean(aptEnabled && aptPhys && aptPhys.autonomousAI);
        const aptPoseActive = Boolean(aptEnabled && aptPoseOv && aptPoseOv.active);
        const aptLocked = Boolean(aptEnabled && (aptAI || aptPoseActive || (aptPhys && aptPhys.seatedObject)));

        if (!manualKeys && !aptLocked && rt.navTarget && !rt.paused) {
          const dx = rt.navTarget.x - rt.worldX, dz = rt.navTarget.z - rt.worldZ, dist = Math.hypot(dx, dz);
          if (dist < 0.09) { const cb = rt.navTarget.onArrive; rt.navTarget = null; if (typeof cb === "function") cb(); }
          else {
            const err = shortestAngleDeg(rt.worldYawDeg, wrapAngleDeg(Math.atan2(dx, dz) / DEG2RAD));
            rt.worldYawDeg = wrapAngleDeg(rt.worldYawDeg + clamp(err * 6.5, -240, 240) * dt);
            inpFwd = Math.abs(err) < 55 ? clamp(dist * 2.2, 0.35, 1) : 0.15;
          }
        }

        const hasMove = (Math.abs(inpFwd) > 0.01 || Math.abs(inpStrafe) > 0.01);
        const busyG = (g.state === "undressing" || g.state === "picking_up" || g.state === "putting_on");
        if (manualKeys && hasMove && !busyG && rt.manualBaseId !== "idle_breathe" && rt.manualBaseId !== "crouch_sneak") {
          rt.manualBaseId = crouching ? "crouch_sneak" : "idle_breathe";
        }

        const turnRate = aptLocked ? 0 : (sprinting ? 165 : (altSlow ? 95 : 135)) * inpTurn;
        rt.yawRateDeg = turnRate;
        if (!rt.paused && Math.abs(turnRate) > 1e-4) rt.worldYawDeg = wrapAngleDeg(rt.worldYawDeg + turnRate * dt);

        const maxFwd = crouching ? 0.85 : (altSlow ? 0.78 : (sprinting && inpFwd > 0 ? 3.8 : (inpFwd < 0 ? 1.05 : 1.4)));
        const maxStrafe = crouching ? 0.72 : (sprinting ? 2.1 : (altSlow ? 0.65 : 1.15));
        const aStep = 1 - Math.exp(-(hasMove ? 11 : 13) * dt);
        if (!rt.paused && !aptLocked) {
          rt.velFwd = lerp(rt.velFwd, busyG ? 0 : inpFwd * maxFwd, aStep);
          rt.velStrafe = lerp(rt.velStrafe, busyG ? 0 : inpStrafe * maxStrafe, aStep);
          if (Math.abs(rt.velFwd) < 0.01 && inpFwd === 0) rt.velFwd = 0;
          if (Math.abs(rt.velStrafe) < 0.01 && inpStrafe === 0) rt.velStrafe = 0;
        } else if (!rt.paused && aptLocked) {
          let aiSpd = 0;
          if (aptAI && aptPhys && !aptPoseActive && !aptPhys.seatedObject && rt._hasLastApt) {
            const extDist = Math.hypot(aptPhys.charX - rt._lastAptX, aptPhys.charZ - rt._lastAptZ);
            if (extDist < 0.35) aiSpd = clamp(extDist / Math.max(0.004, dt), 0, 2.2);
          }
          rt.velFwd = lerp(rt.velFwd, aiSpd, 1 - Math.exp(-dt * 12));
          rt.velStrafe = lerp(rt.velStrafe, 0, 1 - Math.exp(-dt * 14));
          if (rt.velFwd < 0.02 && aiSpd === 0) rt.velFwd = 0;
        }
        rt.speedMps = Math.hypot(rt.velFwd, rt.velStrafe);
        const yawRad = rt.worldYawDeg * DEG2RAD;
        if (!rt.paused && !aptLocked && rt.speedMps > 1e-4) {
          const mvS = dt * clamp(rt.speedMult, 0.25, 2);
          rt.worldX += (Math.sin(yawRad) * rt.velFwd + Math.cos(yawRad) * rt.velStrafe) * mvS;
          rt.worldZ += (Math.cos(yawRad) * rt.velFwd - Math.sin(yawRad) * rt.velStrafe) * mvS;
          if (aptEnabled && typeof aptW.resolveWalk === "function") {
            const wRes = aptW.resolveWalk(rt.worldX, rt.worldZ, 0.24);
            rt.worldX = wRes.x;
            rt.worldZ = wRes.z;
          } else {
            const r = Math.hypot(rt.worldX, rt.worldZ);
            if (r > FLOOR_RADIUS_LIMIT_M) { rt.worldX *= FLOOR_RADIUS_LIMIT_M / r; rt.worldZ *= FLOOR_RADIUS_LIMIT_M / r; }
          }
        } else if (!rt.paused && aptLocked && aptPhys) {
          const pBlend = 1 - Math.exp(-dt * (aptAI ? 18 : 14));
          rt.worldX = lerp(rt.worldX, finiteOr(aptPhys.charX, rt.worldX), pBlend);
          rt.worldZ = lerp(rt.worldZ, finiteOr(aptPhys.charZ, rt.worldZ), pBlend);
          const yawErr = shortestAngleDeg(rt.worldYawDeg, wrapAngleDeg(finiteOr(aptPhys.charYawDeg, rt.worldYawDeg)));
          rt.worldYawDeg = wrapAngleDeg(rt.worldYawDeg + yawErr * pBlend);
        }
        if (aptEnabled && aptPhys) {
          rt._lastAptX = finiteOr(aptPhys.charX, rt.worldX);
          rt._lastAptZ = finiteOr(aptPhys.charZ, rt.worldZ);
          rt._hasLastApt = true;
        } else {
          rt._hasLastApt = false;
        }
        // Prevent keyboard/manual action from fighting living idle: keys/actions take priority seamlessly
        if (manualKeys || rt.speedMps > 0.08) rt.livingIdleAtlasArmed = true;
        const swD = 1 - Math.exp(-dt * 7.5);
        g.swayX = lerp(g.swayX, clamp(-rt.velStrafe * 0.16 - rt.yawRateDeg * 0.0012, -0.35, 0.35), swD);
        g.swayZ = lerp(g.swayZ, clamp(-rt.velFwd * 0.14, -0.45, 0.45), swD);

        // 3. Ballistic jump / high leap
        if (!rt.paused) {
          if (rt.inAir) {
            rt.jumpAirY += rt.jumpVelY * dt; rt.jumpVelY -= 9.81 * dt;
            if (rt.jumpAirY <= 0) { rt.jumpAirY = rt.jumpVelY = 0; rt.inAir = false; rt.landPulse = 1; }
          } else if (rt.landPulse > 0) rt.landPulse = Math.max(0, rt.landPulse - dt / 0.22);
        }

        // 4. Select active base action & advance gait phase
        let activeBase = rt.manualBaseId;
        rt.aptPoseLabel = aptPoseActive ? (aptPoseOv.actionLabel || (aptPhys && aptPhys.seatedObject) || null) : (aptEnabled && aptPhys && aptPhys.activeAction ? aptPhys.activeAction : null);
        if (busyG) activeBase = g.state === "undressing" ? "undress_garment" : (g.state === "picking_up" ? "pickup_garment" : "put_on_garment");
        else if (aptPoseActive) activeBase = APT_ACTION_TO_BASE[aptPoseOv.actionLabel] || "idle_breathe";
        else if (rt.inAir || rt.landPulse > 0.05) activeBase = rt.isHighLeap ? "high_leap" : "jump_land";
        else if (rt.speedMps > 0.08) {
          activeBase = crouching ? "crouch_sneak" : (altSlow ? "catwalk_tiptoe"
            : (Math.abs(rt.velStrafe) > Math.abs(rt.velFwd) * 1.15 && Math.abs(rt.velStrafe) > 0.15 ? "sidestep_strafe"
            : (rt.speedMps >= 2.25 && rt.velFwd > 0.5 ? "run_sprint" : "walk")));
        } else if (crouching && activeBase === "idle_breathe") activeBase = "crouch_sneak";
        rt.baseActionId = activeBase;

        const locoRate = activeBase === "run_sprint" ? clamp(rt.speedMps / 3.4, 0.55, 1.35)
          : (activeBase === "catwalk_tiptoe" ? clamp(rt.speedMps / 0.78, 0.55, 1.15) : clamp(rt.speedMps / 1.35, 0.45, 1.25));
        rt.locoPhaseTime += effDt * (rt.speedMps > 0.08 ? locoRate : 1);

        // 5. Evaluate Base + Dual-Layer Upper/Head + Apartment Fixture Override + Held-Garment + Gaze + Breathing
        clearPose(basePose);
        const baseAct = ACTION_MAP.get(activeBase) || ACTION_MAP.get("idle_breathe");
        const isLoco = (activeBase === "walk" || activeBase === "run_sprint" || activeBase === "sidestep_strafe" || activeBase === "catwalk_tiptoe");
        const idlePoiseEligible = (activeBase === "idle_breathe" && rt.livingIdleEnabled && !busyG && !aptPoseActive && rt.upperWeight <= 0.004 && rt.headWeight <= 0.004 && rt.speedMps <= 0.08 && !manualKeys);
        rt.livingIdleWeight = lerp(rt.livingIdleWeight, idlePoiseEligible ? 1.0 : 0.0, 1 - Math.exp(-dt * 6.5));
        if (rt.livingIdleWeight < 0.002) rt.livingIdleWeight = 0;
        const evalCtx = {
          speedMps: rt.speedMps, moveDir: rt.velFwd < -0.05 ? -1 : 1, strafeDir: rt.velStrafe < -0.05 ? -1 : 1,
          locoAmp: rt.speedMps > 0.08 ? clamp(rt.speedMps / (activeBase === "run_sprint" ? 3.5 : 1.25), 0.25, 1.1) : 1,
          isLiveJump: (rt.inAir || rt.landPulse > 0.01), jumpAirY: rt.jumpAirY, landPulse: rt.landPulse, garmentProg: g.progress,
        };
        if (idlePoiseEligible && rt.livingIdleWeight > 0.5) {
          evalLivingIdlePoise(rt.actionTime, rt.actionTime, basePose);
        } else {
          if (baseAct) baseAct.evalPose(isLoco ? rt.locoPhaseTime : rt.actionTime, evalCtx, basePose);
        }
        if (aptPoseActive && !busyG) {
          if (Array.isArray(aptPoseOv.rootRot) && aptPoseOv.rootRot.length >= 3) {
            basePose.rootRot[0] = finiteOr(aptPoseOv.rootRot[0], 0);
            basePose.rootRot[1] = finiteOr(aptPoseOv.rootRot[1], 0);
            basePose.rootRot[2] = finiteOr(aptPoseOv.rootRot[2], 0);
          }
          const oj = aptPoseOv.jointEuler;
          if (oj) {
            for (const k in oj) {
              const ji = parseInt(k, 10), v = oj[k];
              if (ji >= 0 && ji < NUM_JOINTS && Array.isArray(v) && v.length >= 3) {
                basePose.j[ji][0] = finiteOr(v[0], 0);
                basePose.j[ji][1] = finiteOr(v[1], 0);
                basePose.j[ji][2] = finiteOr(v[2], 0);
              }
            }
          }
          basePose.airY = computeAptAirY(aptPoseOv, aptPhys);
          basePose.spinYawRate = 0;
        }
        if (!rt.paused && basePose.spinYawRate !== 0) rt.worldYawDeg = wrapAngleDeg(rt.worldYawDeg + basePose.spinYawRate * effDt);
        if ((rt.upperActionId === "drop_garment" && rt.upperTime > 0.95) ||
            (rt.upperActionId === "duvet_cover" && rt.upperTime > 1.15) ||
            (rt.upperActionId === "duvet_uncover" && rt.upperTime > 1.00) ||
            ((rt.upperActionId === "toggle_underwear" || rt.upperActionId === "cycle_outfit") && rt.upperTime > 0.85)) {
          rt.upperActionId = null;
        }

        const aptUpperId = (!rt.upperActionId && aptEnabled && !aptPoseActive && aptPhys)
          ? (aptPhys.activeAction === "eating" ? "eat_bite" : (aptPhys.activeAction === "refill_water" ? "reach_grab" : null))
          : null;
        const effUpperId = rt.upperActionId || aptUpperId;
        const wantUp = (effUpperId && ACTION_MAP.has(effUpperId)) ? 1 : 0;
        rt.upperWeight = lerp(rt.upperWeight, wantUp, 1 - Math.exp(-dt / 0.09));
        if (rt.upperWeight < 0.004 && wantUp === 0) rt.upperWeight = 0;

        const wantHd = (rt.headActionId && ACTION_MAP.has(rt.headActionId)) ? 1 : 0;
        rt.headWeight = lerp(rt.headWeight, wantHd, 1 - Math.exp(-dt / 0.08));
        if (rt.headWeight < 0.004 && wantHd === 0) rt.headWeight = 0;

        for (let k = 0; k < 3; ++k) { targetPose.rootRot[k] = basePose.rootRot[k]; targetPose.rootOffset[k] = basePose.rootOffset[k]; }
        targetPose.airY = Math.max(0, finiteOr(basePose.airY, 0));
        for (let i = 0; i < NUM_JOINTS; ++i) { targetPose.j[i][0] = basePose.j[i][0]; targetPose.j[i][1] = basePose.j[i][1]; targetPose.j[i][2] = basePose.j[i][2]; }

        if (g.enabled && g.state === "held" && rt.upperWeight < 0.25 && !aptPoseActive) {
          const cw = 1 - rt.upperWeight * 4;
          targetPose.j[9][0] = lerp(targetPose.j[9][0], -22 + Math.sin(rt.locoPhaseTime * 6) * (rt.speedMps > 0.1 ? 6 : 0.5), cw);
          targetPose.j[9][2] = lerp(targetPose.j[9][2], -12, cw);
          targetPose.j[11][0] = lerp(targetPose.j[11][0], -56, cw);
          targetPose.j[13][0] = lerp(targetPose.j[13][0], 12, cw);
        }
        if (rt.upperWeight > 0.004 && effUpperId) {
          const uAct = ACTION_MAP.get(effUpperId);
          if (uAct) {
            clearPose(upperPose); uAct.evalPose(rt.upperTime, evalCtx, upperPose);
            const mask = (uAct.layer === "head") ? HEAD_MASK : UPPER_MASK;
            for (let i = 0; i < NUM_JOINTS; ++i) {
              const w = mask[i] * rt.upperWeight;
              if (w <= 0.0001) continue;
              targetPose.j[i][0] = lerp(targetPose.j[i][0], upperPose.j[i][0], w);
              targetPose.j[i][1] = lerp(targetPose.j[i][1], upperPose.j[i][1], w);
              targetPose.j[i][2] = lerp(targetPose.j[i][2], upperPose.j[i][2], w);
            }
          }
        }
        // Independent Head/Gaze multitasking layer (allows walking + waving/drinking + nodding simultaneously!)
        if (rt.headWeight > 0.004 && rt.headActionId) {
          const hAct = ACTION_MAP.get(rt.headActionId);
          if (hAct) {
            clearPose(headPose); hAct.evalPose(rt.headTime, evalCtx, headPose);
            for (let i = 0; i < NUM_JOINTS; ++i) {
              const w = HEAD_MASK[i] * rt.headWeight;
              if (w <= 0.0001) continue;
              targetPose.j[i][0] = lerp(targetPose.j[i][0], headPose.j[i][0], w);
              targetPose.j[i][1] = lerp(targetPose.j[i][1], headPose.j[i][1], w);
              targetPose.j[i][2] = lerp(targetPose.j[i][2], headPose.j[i][2], w);
            }
          }
        }

        const gStep = 1 - Math.exp(-dt * 8);
        rt.gazeYaw = lerp(rt.gazeYaw, rt.gazeEnabled ? rt.gazeTargetYaw : 0, gStep);
        rt.gazePitch = lerp(rt.gazePitch, rt.gazeEnabled ? rt.gazeTargetPitch : 0, gStep);
        const headBusy = (rt.headWeight > 0.25 || effUpperId === "nod_yes" || effUpperId === "shake_head_no" || effUpperId === "hair_flip_slow" || activeBase === "vertical_split" || activeBase === "lie_prone" || activeBase === "backbend_bridge" || (aptPhys && aptPhys.seatedObject === "bed"));
        if (!headBusy && (Math.abs(rt.gazeYaw) > 0.1 || Math.abs(rt.gazePitch) > 0.1)) {
          targetPose.j[3][1] = clamp(targetPose.j[3][1] + rt.gazeYaw * 0.55, -42, 42);
          targetPose.j[4][1] = clamp(targetPose.j[4][1] + rt.gazeYaw * 0.45, -38, 38);
          targetPose.j[3][0] = clamp(targetPose.j[3][0] + rt.gazePitch * 0.55, -34, 38);
          targetPose.j[4][0] = clamp(targetPose.j[4][0] + rt.gazePitch * 0.45, -22, 24);
        }

        const doBreath = rt.breathingEnabled && (extState ? extState.breathing !== false : (typeof state === "undefined" || state.breathing));
        if (doBreath && !rt.paused) {
          const brAmt = 1.0 - 0.85 * rt.livingIdleWeight * (activeBase === "idle_breathe" ? 1 : 0);
          const br = Math.sin(rt.actionTime * LIVING_IDLE_BREATH_W);
          targetPose.j[2][0] += br * 0.95 * brAmt; targetPose.j[6][2] += br * 0.75 * brAmt; targetPose.j[7][2] -= br * 0.75 * brAmt;
        }

        // 6. Critically-damped spring smooth blend -> viewer global state
        const sTime = (activeBase === "jump_land" || activeBase === "high_leap" || activeBase === "run_sprint") ? 0.085 : rt.blendTimeSec;
        for (let i = 0; i < NUM_JOINTS; ++i) for (let k = 0; k < 3; ++k) {
          const r = dampSpringStep(curEuler[i][k], velEuler[i][k], finiteOr(targetPose.j[i][k], 0), dt, sTime);
          curEuler[i][k] = r[0]; velEuler[i][k] = r[1];
        }
        for (let k = 0; k < 3; ++k) {
          const rr = dampSpringStep(curRootRot[k], velRootRot[k], finiteOr(targetPose.rootRot[k], 0), dt, sTime);
          curRootRot[k] = rr[0]; velRootRot[k] = rr[1];
          const ro = dampSpringStep(curRootOff[k], velRootOff[k], finiteOr(targetPose.rootOffset[k], 0), dt, sTime);
          curRootOff[k] = ro[0]; velRootOff[k] = ro[1];
        }
        rt.curAirY = rt.inAir ? Math.max(0, rt.jumpAirY) : lerp(rt.curAirY, targetPose.airY, 1 - Math.exp(-dt * 24));
        if (!rt.inAir && rt.curAirY < 0.0005) rt.curAirY = 0;
        rt.worldY = rt.curAirY;

        const s = extState || (typeof state !== "undefined" ? state : null);
        if (s && s.jointEuler && s.rootRot) {
          for (let i = 0; i < NUM_JOINTS; ++i) { s.jointEuler[i][0] = curEuler[i][0]; s.jointEuler[i][1] = curEuler[i][1]; s.jointEuler[i][2] = curEuler[i][2]; }
          s.rootRot[0] = curRootRot[0]; s.rootRot[1] = curRootRot[1]; s.rootRot[2] = curRootRot[2]; s.rootY = 0;
        }
        if (!rt.paused) {
          const hdYaw = curEuler[3][1] + curEuler[4][1], hdPitch = curEuler[3][0] + curEuler[4][0];
          const bodyVx = rt.velStrafe + rt.yawRateDeg * 0.01;
          stepHairSway(dt, hdYaw, hdPitch, bodyVx, rt.velFwd, rt.actionTime, rt.livingIdleWeight);
        }
      },
      applyFollowCamera(dt, scaleS, extState) {
        const s = extState || (typeof state !== "undefined" ? state : null);
        if (!rt.active || !rt.followCam || !s) return;
        const aptW = getAptWorld(), aptOn = Boolean(aptW && aptW.isEnabled());
        const sc = finiteOr(scaleS, 1), posSc = aptOn ? 1.0 : sc;
        const fR = 1 - Math.exp(-clamp(dt, 0.001, 0.05) * 9);
        s.targetPanX = lerp(s.targetPanX, rt.worldX * posSc, fR);
        s.targetPanY = lerp(s.targetPanY, rt.worldY * 0.45 * sc + (aptOn ? 0.12 : 0), fR);
        s.targetPanZ = lerp(s.targetPanZ, rt.worldZ * posSc, fR);
        const allowYawFollow = !aptOn || (s.targetDist <= 3.5);
        if (!s.dragging && allowYawFollow && (rt.speedMps > 0.08 || Math.abs(rt.yawRateDeg) > 1)) {
          s.targetYaw += wrapAngleRad(rt.worldYawDeg * DEG2RAD + Math.PI - s.targetYaw) * (1 - Math.exp(-clamp(dt, 0.001, 0.05) * 3.8));
        }
      },
      getTransform() { return { active: rt.active, x: rt.worldX, y: 0, z: rt.worldZ, yawDeg: rt.worldYawDeg }; },
      getStatusSummary() {
        const b = ACTION_MAP.get(rt.baseActionId), u = rt.upperActionId ? ACTION_MAP.get(rt.upperActionId) : null;
        const hd = rt.headActionId ? ACTION_MAP.get(rt.headActionId) : null;
        const handLocked = Boolean(typeof window !== "undefined" && window.bsHandFingerController &&
          typeof window.bsHandFingerController.isPoseLocked === "function" && window.bsHandFingerController.isPoseLocked());
        return {
          active: rt.active, paused: rt.paused, speedMps: rt.speedMps,
          baseId: rt.baseActionId, baseName: b ? b.name : "Idle Breathe", aptActionLabel: rt.aptPoseLabel,
          upperId: rt.upperActionId, upperName: u ? u.name : null,
          headId: rt.headActionId, headName: hd ? hd.name : null,
          handPoseLocked: handLocked, outfitId: rt.outfitId,
          duvetCovered: rt.duvetCovered, duvetProgress: rt.duvetProgress,
          followCam: rt.followCam, crouching: rt.crouchToggled || rt.crouchHeld,
          garmentState: rt.garment.enabled ? rt.garment.state : "hidden",
          x: rt.worldX, z: rt.worldZ, yawDeg: rt.worldYawDeg,
        };
      },
    };
    return rt;
  }

  // ============================================================================
  // Procedural WebGL2 World-Space Swimsuit / Garment VAO Renderer (Charlie Sheen)
  // ============================================================================
  const garmentGpu = { vao: null, vbPos: null, vbNorm: null, vbMat: null, vbAo: null, vbJid: null, vbFib: null, ibo: null, numIndices: 0, lastKey: "" };

  function ensureGarmentGpu(gl) {
    if (garmentGpu.vao) return garmentGpu;
    const vao = gl.createVertexArray(); gl.bindVertexArray(vao);
    const mk = () => gl.createBuffer();
    garmentGpu.vbPos = mk(); garmentGpu.vbNorm = mk(); garmentGpu.vbMat = mk(); garmentGpu.vbAo = mk();
    garmentGpu.vbJid = mk(); garmentGpu.vbFib = mk(); garmentGpu.ibo = mk();
    const bindF = (l, b, sz) => { gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.enableVertexAttribArray(l); gl.vertexAttribPointer(l, sz, gl.FLOAT, false, 0, 0); };
    bindF(0, garmentGpu.vbPos, 3); bindF(1, garmentGpu.vbNorm, 3); bindF(2, garmentGpu.vbPos, 3); bindF(3, garmentGpu.vbNorm, 3);
    bindF(4, garmentGpu.vbPos, 3); bindF(5, garmentGpu.vbMat, 1); bindF(6, garmentGpu.vbAo, 1); bindF(7, garmentGpu.vbJid, 1);
    gl.bindBuffer(gl.ARRAY_BUFFER, garmentGpu.vbFib); gl.enableVertexAttribArray(8); gl.vertexAttribPointer(8, 2, gl.BYTE, true, 0, 0);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, garmentGpu.ibo); gl.bindVertexArray(null);
    garmentGpu.vao = vao; return garmentGpu;
  }

  function triGrid(idx, base, rows, segs, flip) {
    for (let r = 0; r < rows; ++r) for (let s = 0; s < segs; ++s) {
      const sn = (s + 1) % segs, i0 = base + r * segs + s, i1 = base + r * segs + sn, i2 = base + (r + 1) * segs + s, i3 = base + (r + 1) * segs + sn;
      if (flip) idx.push(i0, i2, i1, i1, i2, i3); else idx.push(i0, i1, i2, i1, i3, i2);
    }
  }

  function buildGarmentGeometry(gl, mode, peel01, sxMorph) {
    const key = mode + ":" + Math.round(peel01 * 40) + ":" + Math.round(sxMorph * 10);
    if (garmentGpu.lastKey === key && garmentGpu.numIndices > 0) return;
    garmentGpu.lastKey = key;
    const pos = [], norm = [], mat = [], ao = [], jid = [], idx = [], MAT_SUIT = 190.0;

    if (mode === "floor") {
      const rings = 10, segs = 26;
      for (let r = 0; r <= rings; ++r) {
        const u = r / rings;
        for (let s = 0; s < segs; ++s) {
          const th = (s / segs) * Math.PI * 2;
          const rad = u * 0.165 * (1 + 0.14 * Math.sin(th * 2 + 0.6) + 0.08 * Math.cos(th * 3 - 0.4));
          const x = Math.cos(th) * rad, z = Math.sin(th) * rad * 0.82;
          const y = Math.max(0.003, Math.cos(u * Math.PI * 0.5) * 0.032 + 0.008 * Math.sin(th * 4 + u * 5) * (1 - u * 0.65) + (1 - u) * 0.004);
          const nx = Math.cos(th) * u * 0.42, nz = Math.sin(th) * u * 0.42, nl = Math.hypot(nx, 0.92, nz) || 1;
          pos.push(x, y, z); norm.push(nx / nl, 0.92 / nl, nz / nl); mat.push(MAT_SUIT); ao.push(0.76 + 0.22 * (1 - u)); jid.push(0);
        }
      }
      triGrid(idx, 0, rings, segs, true);
    } else if (mode === "held") {
      const rows = 12, segs = 18;
      for (let r = 0; r <= rows; ++r) {
        const u = r / rows, y = -u * 0.26, rx = lerp(0.020, 0.095, Math.pow(u, 0.72)), rz = lerp(0.018, 0.054, Math.pow(u, 0.75));
        for (let s = 0; s < segs; ++s) {
          const th = (s / segs) * Math.PI * 2, pl = 1 + 0.16 * u * Math.sin(th * 5 + u * 2.5);
          const cx = Math.cos(th), sn = Math.sin(th), nl = Math.hypot(cx, 0.18, sn) || 1;
          pos.push(cx * rx * pl, y, sn * rz * pl); norm.push(cx / nl, 0.18 / nl, sn / nl); mat.push(MAT_SUIT); ao.push(0.78 + 0.20 * u); jid.push(0);
        }
      }
      triGrid(idx, 0, rows, segs, true);
    } else if (mode === "duvet") {
      // Soft plush quilted bed duvet draping smoothly over lying torso/legs as cover01 ramps 0..1
      const rows = 14, cols = 18, cov = clamp(peel01, 0.05, 1.0);
      const zMin = -0.82, zMax = lerp(-0.22, 0.44, cov), halfW = 0.46;
      for (let r = 0; r <= rows; ++r) {
        const v = r / rows, z = lerp(zMin, zMax, v);
        const bodyBump = 0.145 * Math.sin(clamp((v * 0.85 + 0.12), 0, 1) * Math.PI);
        for (let c = 0; c <= cols; ++c) {
          const u = c / cols, x = lerp(-halfW, halfW, u), ux = (u - 0.5) * 2.0;
          const arch = Math.max(0.0, 1.0 - ux * ux * 0.92);
          const quilt = 0.007 * Math.sin(u * Math.PI * 8) * Math.sin(v * Math.PI * 10);
          const y = 0.04 + (0.09 + bodyBump) * Math.pow(arch, 0.65) + quilt;
          const nx = ux * 0.58, ny = 0.82, nl = Math.hypot(nx, ny, 0.08) || 1;
          pos.push(x, y, z); norm.push(nx / nl, ny / nl, 0.08 / nl); mat.push(MAT_SUIT); ao.push(0.82 + 0.16 * arch); jid.push(0);
        }
      }
      const stride = cols + 1;
      for (let r = 0; r < rows; ++r) for (let c = 0; c < cols; ++c) {
        const i0 = r * stride + c, i1 = i0 + 1, i2 = i0 + stride, i3 = i2 + 1;
        idx.push(i0, i2, i1, i1, i2, i3);
      }
    } else {
      // Soft gathered matte-white cloth ring sliding down hips/thighs during undressing/putting_on (zero floating straps)
      const rows = 12, segs = 24, peel = clamp(peel01, 0, 1);
      const yTop = lerp(0.92, 0.14, smoothstep(0.0, 1.0, peel));
      const bandH = lerp(0.24, 0.09, smoothstep(0.2, 1.0, peel));
      const yBot = Math.max(0.02, yTop - bandH);
      const mS = lerp(1.0, 1.05, clamp(sxMorph, 0, 1));
      for (let r = 0; r <= rows; ++r) {
        const u = r / rows, y = lerp(yBot, yTop, u), midB = Math.sin(u * Math.PI);
        const rx = (0.155 + 0.024 * midB) * mS * lerp(1.0, 1.08, peel);
        const rz = (0.112 + 0.018 * midB) * mS;
        for (let s = 0; s < segs; ++s) {
          const th = (s / segs) * Math.PI * 2, cs = Math.cos(th), sn = Math.sin(th);
          const fold = (0.008 + 0.006 * peel) * Math.sin(u * 14 + th * 4);
          const nl = Math.hypot(cs / rx, 0.06, sn / rz) || 1;
          pos.push(cs * (rx + fold), Math.max(0.015, y), 0.010 + sn * (rz + fold));
          norm.push((cs / rx) / nl, 0.06 / nl, (sn / rz) / nl); mat.push(MAT_SUIT); ao.push(0.82 + 0.16 * midB); jid.push(0);
        }
      }
      triGrid(idx, 0, rows, segs, false);
    }

    ensureGarmentGpu(gl);
    const nv = pos.length / 3, fib = new Int8Array(nv * 2);
    for (let i = 0; i < nv; ++i) fib[i * 2 + 1] = 127;
    gl.bindBuffer(gl.ARRAY_BUFFER, garmentGpu.vbPos);  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(pos), gl.DYNAMIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, garmentGpu.vbNorm); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(norm), gl.DYNAMIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, garmentGpu.vbMat);  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(mat), gl.DYNAMIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, garmentGpu.vbAo);   gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(ao), gl.DYNAMIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, garmentGpu.vbJid);  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(jid), gl.DYNAMIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, garmentGpu.vbFib);  gl.bufferData(gl.ARRAY_BUFFER, fib, gl.DYNAMIC_DRAW);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, garmentGpu.ibo); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint32Array(idx), gl.DYNAMIC_DRAW);
    garmentGpu.numIndices = idx.length;
  }

  function makeWorldXform(sc, yawDeg, tx, ty, tz, tiltX, tiltZ) {
    const r = yawDeg * DEG2RAD, cy = Math.cos(r), sy = Math.sin(r);
    const sx = Math.sin(tiltX || 0), cx = Math.cos(tiltX || 0), sz = Math.sin(tiltZ || 0), cz = Math.cos(tiltZ || 0);
    return new Float32Array([
      cy*cz*sc, cy*sz*sc, -sy*sc, 0,
      (sx*sy*cz-cx*sz)*sc, (sx*sy*sz+cx*cz)*sc, sx*cy*sc, 0,
      (cx*sy*cz+sx*sz)*sc, (cx*sy*sz-sx*cz)*sc, cx*cy*sc, 0,
      tx, ty, tz, 1,
    ]);
  }

  function drawRealtimeGarment(gl, actLoc, inst, m, scaleS, floorY, isShadowPass) {
    if (!runtime.active || !m || m.key !== "FullSkeleton206" || !actLoc || !actLoc.uModel) return;
    const g = runtime.garment;
    const clothOn = (typeof state === "undefined" || state.showClothing !== false);
    const aptW = getAptWorld(), posSc = (aptW && aptW.isEnabled()) ? 1.0 : scaleS;
    const aptPhys = (aptW && aptW.isEnabled() && typeof aptW.getPhysiologyState === "function") ? aptW.getPhysiologyState() : null;
    const isLying = (runtime.baseActionId === "lie_supine" || runtime.baseActionId === "lie_prone" ||
      runtime.baseActionId === "lie_side" || runtime.baseActionId === "lounging_recline" ||
      (aptPhys && aptPhys.seatedObject === "bed"));
    const drawDuvet = (runtime.duvetProgress > 0.01 && isLying);
    const drawSuit = (g.enabled && clothOn && g.state !== "worn");
    if (!drawDuvet && !drawSuit) return;

    const prevCull = gl.isEnabled(gl.CULL_FACE);
    gl.disable(gl.CULL_FACE);
    const drawWith = (mdl, useRig) => {
      gl.uniformMatrix4fv(actLoc.uModel, false, mdl);
      if (actLoc.uUseRig) gl.uniform1i(actLoc.uUseRig, useRig);
      gl.bindVertexArray(garmentGpu.vao);
      gl.drawElements(gl.TRIANGLES, garmentGpu.numIndices, gl.UNSIGNED_INT, 0);
    };
    if (drawSuit) {
      if (g.state === "undressing" || g.state === "putting_on") {
        buildGarmentGeometry(gl, "peel", g.state === "undressing" ? g.progress : 1 - g.progress, inst.sxMorph || 0);
        drawWith(inst.model, 0);
      } else if (g.state === "on_floor" || (g.state === "picking_up" && g.progress < 0.55)) {
        buildGarmentGeometry(gl, "floor", 1, 0);
        const lift = g.state === "picking_up" ? smoothstep(0.35, 0.55, g.progress) * 0.14 : g.dropAirY;
        drawWith(makeWorldXform(scaleS, g.worldYawDeg, g.worldX * posSc, floorY + lift * scaleS, g.worldZ * posSc, 0, 0), 0);
      } else if (g.state === "held" || (g.state === "picking_up" && g.progress >= 0.55)) {
        buildGarmentGeometry(gl, "held", 1, 0);
        let pW = [runtime.worldX * posSc, floorY + 0.92 * scaleS, runtime.worldZ * posSc];
        if (inst.rigData && inst.rigData.mats && inst.rigData.mats[13] && m.rig && m.rig[13] && typeof transformPt === "function") {
          const j13 = m.rig[13], sxm = inst.sxMorph || 0;
          pW = transformPt(inst.model, transformPt(inst.rigData.mats[13], [lerp(j13.pf[0], j13.pm[0], sxm), lerp(j13.pf[1], j13.pm[1], sxm) - 0.082, lerp(j13.pf[2], j13.pm[2], sxm) + 0.015]));
        }
        g.lastHandWorld = pW;
        drawWith(makeWorldXform(scaleS, runtime.worldYawDeg, pW[0], pW[1], pW[2], g.swayZ, g.swayX), 0);
      }
    }
    if (drawDuvet) {
      buildGarmentGeometry(gl, "duvet", runtime.duvetProgress, inst.sxMorph || 0);
      const bedY = floorY + runtime.curAirY * scaleS;
      drawWith(makeWorldXform(scaleS, runtime.worldYawDeg, runtime.worldX * posSc, bedY, runtime.worldZ * posSc, 0, 0), 0);
    }
    gl.uniformMatrix4fv(actLoc.uModel, false, inst.model);
    if (actLoc.uUseRig) gl.uniform1i(actLoc.uUseRig, m.rigged ? 1 : 0);
    gl.bindVertexArray(null);
    if (prevCull && !isShadowPass) gl.enable(gl.CULL_FACE);
  }

  // ============================================================================
  // Browser HUD, Full Visual Keybind Cheatsheet (/), Mouse Ray-Pick & Events
  // ============================================================================
  const runtime = createRealtimeActionRuntime();
  let hudEls = null, lastPillMs = 0;
  const isEditableTarget = (el) => Boolean(el && (["INPUT", "TEXTAREA", "SELECT"].includes((el.tagName || "").toUpperCase()) || el.isContentEditable));

  function injectHudStyles() {
    if (typeof document === "undefined" || document.getElementById("rt-action-hud-css")) return;
    const s = document.createElement("style"); s.id = "rt-action-hud-css";
    s.textContent = [
      "#rt-action-hud{position:absolute;inset:0;pointer-events:none;z-index:22;font-family:inherit}",
      ".rt-pill{position:absolute;left:50%;transform:translateX(-50%);top:42px;pointer-events:auto;display:none;align-items:center;gap:5px;flex-wrap:nowrap;max-width:94%;background:rgba(11,16,26,0.90);backdrop-filter:blur(10px);border:1px solid #2c4a6e;border-radius:99px;padding:3px 9px;font-size:10px;color:#e6edf7;box-shadow:0 6px 20px rgba(0,0,0,0.48)}",
      ".rt-pill.show{display:flex} .rt-dot{width:7px;height:7px;border-radius:50%;background:#45d483;box-shadow:0 0 8px #45d483;flex-shrink:0} .rt-dot.paused{background:#f5b942;box-shadow:0 0 8px #f5b942}",
      ".rt-sep{width:1px;height:12px;background:#263650} .rt-stat{color:#9fb4d1;font-variant-numeric:tabular-nums;white-space:nowrap} .rt-stat strong{color:#e6edf7;font-weight:700}",
      ".rt-stat.upper strong{color:#45d483} .rt-stat.garm strong{color:#f5b942}",
      ".rt-pbtn{background:#182336;color:#cde2fa;border:1px solid #2d4261;border-radius:99px;padding:2px 7px;font-size:10px;font-weight:600;cursor:pointer;white-space:nowrap}",
      ".rt-pbtn:hover{border-color:#52b7ff;color:#fff} .rt-pbtn.on{background:#1b3e62;border-color:#52b7ff;color:#bfe4ff} .rt-pbtn.exit{background:#351922;border-color:#7c3345;color:#ffc2c2}",
      ".rt-drawer{position:absolute;right:10px;top:46px;bottom:122px;width:312px;pointer-events:auto;display:none;flex-direction:column;background:rgba(12,17,27,0.93);backdrop-filter:blur(12px);border:1px solid #2c415e;border-radius:11px;box-shadow:0 14px 36px rgba(0,0,0,0.62);overflow:hidden}",
      ".rt-drawer.show{display:flex} .rt-dhdr{display:flex;align-items:center;justify-content:space-between;gap:6px;padding:7px 9px;background:rgba(18,26,40,0.95);border-bottom:1px solid #24334a}",
      ".rt-dtitle{font-size:11.5px;font-weight:700;color:#eef5ff;display:flex;align-items:center;gap:6px} .rt-dtitle span{font-size:9.5px;color:#8dd6ff;background:rgba(82,183,255,0.16);border:1px solid rgba(82,183,255,0.4);border-radius:99px;padding:1px 6px}",
      ".rt-dctrls{display:flex;align-items:center;gap:5px;padding:5px 8px;border-bottom:1px solid #1f2b3e;font-size:10px;color:#9fb4d1} .rt-dctrls input[type='range']{width:68px;accent-color:#52b7ff}",
      ".rt-dsearch{padding:5px 8px;border-bottom:1px solid #1f2b3e} .rt-dsearch input{width:100%;background:#0a0e16;color:#e6edf7;border:1px solid #26344a;border-radius:6px;padding:4px 7px;font-size:11px;outline:none} .rt-dsearch input:focus{border-color:#52b7ff}",
      ".rt-cats{display:flex;flex-wrap:wrap;gap:3px;padding:5px 8px;border-bottom:1px solid #1f2b3e} .rt-cat{background:#111826;color:#8ea0bc;border:1px solid #253349;border-radius:5px;padding:2px 5.5px;font-size:9.5px;font-weight:600;cursor:pointer}",
      ".rt-cat:hover{border-color:#52b7ff;color:#e6edf7} .rt-cat.active{background:#1b3658;border-color:#52b7ff;color:#bfe4ff}",
      ".rt-grid{flex:1;overflow-y:auto;padding:6px 8px;display:grid;grid-template-columns:1fr 1fr;gap:4px;align-content:start}",
      ".rt-act{display:flex;align-items:center;justify-content:space-between;gap:3px;text-align:left;background:#0d131f;color:#dce7f7;border:1px solid #243248;border-radius:6px;padding:5px 6px;font-size:10px;font-weight:600;cursor:pointer;min-height:28px}",
      ".rt-act:hover{border-color:#52b7ff;background:#142034} .rt-act.base-on{background:#173355;border-color:#52b7ff;color:#bfe4ff} .rt-act.upper-on{background:#133829;border-color:#45d483;color:#b8f5d2}",
      ".rt-act-l{display:flex;align-items:center;gap:4px;min-width:0} .rt-act-l span{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}",
      ".rt-ldot{width:5px;height:5px;border-radius:50%;background:#52b7ff;flex-shrink:0} .rt-ldot.up{background:#45d483}",
      ".rt-hk{background:#161f30;border:1px solid #2c3e58;border-radius:4px;padding:0 3.5px;font-family:monospace;font-size:8.5px;color:#e6c696;flex-shrink:0}",
      ".rt-foot{padding:6px 8px;background:rgba(9,13,21,0.92);border-top:1px solid #1f2b3e;font-size:9.5px;color:#8ea0bc;line-height:1.4} .rt-foot-row{display:flex;align-items:center;justify-content:space-between;gap:4px;margin-top:4px;flex-wrap:wrap}",
      ".rt-cheat{position:absolute;left:50%;top:50%;transform:translate(-50%,-50%);pointer-events:auto;display:none;width:min(740px,92%);max-height:82%;overflow-y:auto;background:rgba(10,15,24,0.96);backdrop-filter:blur(14px);border:1px solid #35527a;border-radius:12px;padding:14px 16px;color:#e6edf7;box-shadow:0 18px 48px rgba(0,0,0,0.75);z-index:30}",
      ".rt-cheat.show{display:block} .rt-cheat-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:10px;margin-top:10px;font-size:10.5px}",
      ".rt-cheat-sec{background:#0f1624;border:1px solid #24344d;border-radius:8px;padding:8px 10px} .rt-cheat-sec h4{font-size:10px;text-transform:uppercase;letter-spacing:0.06em;color:#52b7ff;margin-bottom:5px}",
      ".rt-cheat-row{display:flex;justify-content:space-between;gap:6px;padding:2px 0;border-bottom:1px solid rgba(38,52,74,0.45)} .rt-cheat-row:last-child{border-bottom:none} .rt-cheat-row b{font-family:monospace;color:#e6c696;font-size:10px}",
      "#btn-wasd-mode.active{background:#45d483;color:#081611}",
    ].join("\n");
    document.head.appendChild(s);
  }

  function applyCamPreset(idx) {
    if (typeof state === "undefined") return;
    const wy = runtime.worldYawDeg * DEG2RAD;
    const ps = [
      [true, wy + Math.PI + 0.25, 0.20, 2.65], [false, wy + 0.12, 0.08, 0.85], [false, wy, 0.08, 2.85],
      [false, wy + Math.PI * 0.5, 0.08, 2.75], [false, wy - Math.PI * 0.5, 0.08, 2.75], [false, wy + Math.PI, 1.28, 3.85],
    ];
    const i = ((idx % ps.length) + ps.length) % ps.length, p = ps[i];
    runtime.camPresetIdx = i; runtime.followCam = p[0];
    if (state.camMode === "fly" && typeof setCamMode === "function") setCamMode("orbit");
    state.targetYaw = p[1]; state.targetPitch = p[2]; state.targetDist = p[3];
    updatePillDom(true);
  }

  function toggleWasdMode(forceVal) {
    const next = (typeof forceVal === "boolean") ? forceVal : !runtime.active;
    if (next) {
      if (typeof state !== "undefined") {
        if (state.currentMeshKey !== "FullSkeleton206" && typeof selectMeshKey === "function") selectMeshKey("FullSkeleton206", { name: "Complete 206-Bone Rigged CT Skeleton" });
        if (state.camMode === "fly" && typeof setCamMode === "function") setCamMode("orbit");
        if (state.keysDown && state.keysDown.clear) state.keysDown.clear();
      }
      runtime.setActive(true);
      const aptW = getAptWorld();
      if (runtime.followCam && !(aptW && aptW.isEnabled())) applyCamPreset(0);
    } else {
      runtime.setActive(false);
      runtime.velFwd = runtime.velStrafe = runtime.speedMps = runtime.yawRateDeg = 0;
      toggleCheatsheet(false);
      closeRadialWheel();
    }
    syncHeaderButtons(); updatePillDom(true); refreshGridHighlights();
    if (typeof window !== "undefined" && typeof window.bsSyncWorkspaceModeFromState === "function") {
      window.bsSyncWorkspaceModeFromState();
    }
    return runtime.active;
  }
  function setRealtimeActionEnabled(enabled) { return toggleWasdMode(Boolean(enabled)); }
  function toggleActionsDrawer(forceVal) {
    runtime.hudOpen = (typeof forceVal === "boolean") ? forceVal : !runtime.hudOpen;
    if (hudEls && hudEls.drawer) hudEls.drawer.classList.toggle("show", runtime.hudOpen);
    syncHeaderButtons(); if (runtime.hudOpen) renderActionGrid();
  }
  function toggleCheatsheet(forceVal) {
    runtime.cheatsheetOpen = (typeof forceVal === "boolean") ? forceVal : !runtime.cheatsheetOpen;
    if (hudEls && hudEls.cheat) hudEls.cheat.classList.toggle("show", runtime.cheatsheetOpen);
  }
  function syncHeaderButtons() {
    if (typeof document === "undefined") return;
    const bW = document.getElementById("btn-wasd-mode"), bH = document.getElementById("btn-actions-hud");
    if (bW) { bW.classList.toggle("active", runtime.active); bW.textContent = runtime.active ? "WASD ON [P]" : "WASD Play [P]"; }
    if (bH) { bH.classList.toggle("active", runtime.hudOpen); bH.textContent = "Actions (" + BS_HUMAN_ACTIONS.length + ")"; }
  }
  function updatePillDom(force) {
    if (!hudEls) return;
    const now = (typeof performance !== "undefined") ? performance.now() : Date.now();
    if (!force && now - lastPillMs < 90) return;
    lastPillMs = now;
    hudEls.pill.classList.toggle("show", runtime.active);
    if (!runtime.active) return;
    const st = runtime.getStatusSummary();
    hudEls.dot.classList.toggle("paused", st.paused);
    hudEls.spd.textContent = st.speedMps.toFixed(1) + " m/s";
    hudEls.base.textContent = st.baseName + (st.crouching && st.baseId !== "crouch_sneak" ? " (Crouch)" : "");
    hudEls.garm.textContent = st.garmentState.toUpperCase() + (st.duvetCovered ? " + DUVET" : "");
    hudEls.upperWrap.style.display = st.upperName ? "inline" : "none";
    if (st.upperName) hudEls.upper.textContent = st.upperName;
    if (hudEls.headWrap && hudEls.head) {
      hudEls.headWrap.style.display = st.headName ? "inline" : "none";
      if (st.headName) hudEls.head.textContent = st.headName;
    }
    hudEls.camBtn.textContent = st.followCam ? "Follow [Tab]" : "Orbit [Tab]";
    hudEls.camBtn.classList.toggle("on", st.followCam);
    const poiseBtn = document.getElementById("rt-poise-btn");
    if (poiseBtn) {
      poiseBtn.classList.toggle("on", Boolean(runtime.livingIdleEnabled));
      poiseBtn.textContent = runtime.livingIdleEnabled ? "Poise ON [`]" : "Poise OFF [`]";
    }
    const handsBtn = document.getElementById("rt-hands-btn");
    if (handsBtn && typeof window !== "undefined" && window.bsHandFingerController) {
      const hAct = window.bsHandFingerController.isActive();
      const hLock = typeof window.bsHandFingerController.isPoseLocked === "function" && window.bsHandFingerController.isPoseLocked();
      handsBtn.classList.toggle("on", hAct || hLock);
      handsBtn.textContent = hAct ? (hLock ? "Hands LOCK [G]" : "Hands ON [G]") : (hLock ? "Grip LOCK [Shift+F]" : "Hands [G]");
    }
    if (hudEls.playBtn) { hudEls.playBtn.textContent = st.paused ? "Play" : "Pause"; hudEls.playBtn.classList.toggle("on", !st.paused); }
    const spV = document.getElementById("rt-speed-val"), spS = document.getElementById("rt-speed-sl");
    if (spV) spV.textContent = runtime.speedMult.toFixed(2) + "x";
    if (spS) spS.value = String(runtime.speedMult);
  }
  function renderActionGrid() {
    if (!hudEls || !hudEls.grid) return;
    const q = runtime.searchQuery.trim().toLowerCase(), cat = runtime.selectedCategory, html = [];
    for (const a of BS_HUMAN_ACTIONS) {
      if (cat !== "all" && a.category !== cat) continue;
      if (q && !(a.name + " " + a.id + " " + a.sub + " " + a.hotkey).toLowerCase().includes(q)) continue;
      const isL = (a.layer === "upper" || a.layer === "head");
      const isUpOn = runtime.active && (runtime.upperActionId === a.id || runtime.headActionId === a.id);
      html.push('<button class="rt-act' + (runtime.active && runtime.baseActionId === a.id ? " base-on" : "") + (isUpOn ? " upper-on" : "") + '" data-act="' + a.id + '" title="' + a.sub + '"><span class="rt-act-l"><i class="rt-ldot' + (isL ? " up" : "") + '"></i><span>' + a.name + "</span></span>" + (a.hotkey ? '<span class="rt-hk">' + a.hotkey + "</span>" : "") + "</button>");
    }
    hudEls.grid.innerHTML = html.length ? html.join("") : '<div style="grid-column:1/-1;padding:10px;text-align:center;color:#8ea0bc">No matches.</div>';
  }
  function refreshGridHighlights() {
    if (!hudEls || !hudEls.grid || !runtime.hudOpen) return;
    hudEls.grid.querySelectorAll("button[data-act]").forEach(b => {
      const id = b.getAttribute("data-act");
      b.classList.toggle("base-on", runtime.active && runtime.baseActionId === id);
      b.classList.toggle("upper-on", runtime.active && (runtime.upperActionId === id || runtime.headActionId === id));
    });
  }

  function buildCheatsheetHtml() {
    const sec = (t, rows) => '<div class="rt-cheat-sec"><h4>' + t + "</h4>" + rows.map(r => '<div class="rt-cheat-row"><span>' + r[0] + "</span><b>" + r[1] + "</b></div>").join("") + "</div>";
    return '<div style="display:flex;justify-content:space-between;align-items:center"><div><strong style="font-size:13px;color:#bfe4ff">Keyboard, Mouse &amp; 10-Finger Ergonomic Controls</strong><div style="font-size:10px;color:#8ea0bc">Press [?], [/], [H], or [Esc] to close | Toggle Play Mode with [P] | Radial Wheel [Alt+RClick]</div></div><button class="rt-pbtn exit" id="rt-close-cheat">Close [?/H]</button></div><div class="rt-cheat-grid">' +
      sec("Movement & Mouse Multitask", [["Walk / Turn","W A S D"],["Sprint / Jog","Shift + WASD"],["Crouch Sneak","Ctrl+WASD / C"],["Catwalk Tiptoe","Alt + WASD"],["Jump / High Leap","Space / Shift+Spc"],["Strafe / Interact","Q / E"],["Head Gaze + Orbit","Mouse / R-Drag"],["Radial Action Wheel","Alt+RClick / Alt+Spc"],["Walk To Floor Point","Shift + L-Click"]]) +
      sec("10-Finger Tendon Lab [G]", [["Toggle Hand Layer","G"],["Select L1..L5 / R1..R5","1..5 / 6..0"],["Multi-Select Fingers","Ctrl + 1..0"],["Select Hand / All 10","Shift+L,R / Shift+A"],["Uniform Coupled Curl","Mouse Wheel"],["Distal Bias (DIP=0.67*PIP)","Ctrl/LMB Drag UP"],["Deep MCP+Mid+Opposition","Ctrl/LMB Drag DOWN"],["Natural Finger Splay","Ctrl/LMB Drag L / R"],["Freeze Hand Grip (WASD)","Shift + F"],["3D Reach / World Pin","Q,E+Mouse / F,MMB"],["Wrist Flex / Pron / Dev","RMB Drag (+Shift)"],["Presets / Uniform Bias","Z X C V B / N"]]) +
      sec("Garment, Outfit & Duvet", [["Undress Swimsuit","O / Alt+1"],["Pick Up -> Hand","U / Alt+2 / E"],["Put Garment On","Shift+O / Alt+3"],["Drop Held -> Floor","Alt+4"],["Inspect / Adjust","Alt+5 / Alt+6"],["Underwear <-> Suit","Shift+U"],["Cycle All Outfits","Alt+0"],["Bed Duvet Cover/Uncover","Shift+C / Shift+V"]]) +
      sec("Bathroom & Gymnastics", [["Toilet Seated","Ctrl+Shift+1"],["Toilet Hover","Ctrl+Shift+2"],["Bathroom Deep Squat","Ctrl+8"],["Standing Aimed","Ctrl+0"],["Vertical / Front Split","8 / 9"],["Pull-Up Bar / Gym Ball","Ctrl+Shift+3 / 4"],["Deep Squat / Bridge","4 / 0"],["Pushups / Lunge / Tree","Shift+3 / 4 / 5"]]) +
      sec("Grooming & Self-Regulation", [["Drink Cup / Eat Bite","Alt+7 / Alt+8"],["Brush Hair","B / Alt+9"],["Deep Breath / Yawn","Ctrl+1 / Ctrl+2"],["Cough / Sneeze","Ctrl+3 (X) / 4 (Z)"],["Shiver / Laugh / Swallow","Ctrl+5 (V) / 6 / 7"],["Wound Exam / Tamponade","Ctrl+9 (x2)"],["Wave / Reach Grab","Shift+H / Shift+G"],["Clap / Shrug / Cross / Pt","J / K / L / F"],["Nod Yes / Shake No (Head)","Y / N"]]) +
      sec("Postures & System Tools", [["Sit / Cross-Leg / Kneel","1 / 2 / 3"],["Supine / Prone / Side","5 / 6 / 7"],["Dance / Pirouette / Hair","M / R / T"],["Living Idle Poise","` (Toggle)"],["Keybind Reference","? / / / H"],["Anatomy Overlay","F8 / F7"],["Camera / Speed","Tab F1..F6 / - ="]]) +
      "</div>";
  }

  // ============================================================================
  // Context-Aware 8-Slice Radial Action Wheel (Alt+Right-Click / Wheel Button)
  // ============================================================================
  const radialState = { open: false, context: "general", slices: [], backdrop: null, wheel: null, hubTag: null, hubTxt: null };

  function getRadialContext() {
    const aptW = getAptWorld();
    if (aptW && aptW.isEnabled()) {
      const phys = typeof aptW.getPhysiologyState === "function" ? aptW.getPhysiologyState() : null;
      const near = typeof aptW.getNearestObject === "function" ? aptW.getNearestObject(runtime.worldX, runtime.worldZ) : null;
      const oid = (phys && phys.seatedObject) || (near && near.inRange ? near.id : null);
      if (oid === "toilet" || oid === "bidet") return "toilet";
      if (oid === "bed" || oid === "twin_daybed") return "bed";
      if (oid === "water_glass" || oid === "food_plate") return "kitchen";
      if (oid === "yoga_mat" || oid === "pullup_bar" || oid === "gym_ball" || oid === "ballet_barre") return "gym";
      const liveRoom = (typeof aptW.getRoomAt === "function") ? aptW.getRoomAt(runtime.worldX, runtime.worldZ) : (phys ? phys.room : null);
      if (liveRoom === "kitchenette") return "kitchen";
    }
    if (runtime.baseActionId === "lie_supine" || runtime.baseActionId === "lie_prone" || runtime.baseActionId === "lie_side") return "bed";
    if (runtime.baseActionId === "bathroom_seated" || runtime.baseActionId === "bathroom_hover" || runtime.baseActionId === "urination_squat" || runtime.baseActionId === "urination_stand") return "toilet";
    if (runtime.baseActionId === "vertical_split" || runtime.baseActionId === "pullup_bar" || runtime.baseActionId === "balance_ball") return "gym";
    return "general";
  }

  function getRadialSlices(forcedCtx) {
    const ctx = forcedCtx || getRadialContext();
    const aptW = getAptWorld();
    const phys = (aptW && aptW.isEnabled() && typeof aptW.getPhysiologyState === "function") ? aptW.getPhysiologyState() : null;
    const standFirst = () => { if (aptW && aptW.isEnabled() && typeof aptW.standUp === "function") aptW.standUp(); };
    if (ctx === "toilet") {
      return [
        { id: "seated", label: "Seated", hint: "Toilet Seated [Ctrl+Shift+1]", run: () => { if (aptW && aptW.isEnabled()) aptW.triggerContextAction("toilet"); else runtime.triggerAction("bathroom_seated"); } },
        { id: "hover", label: "Hover", hint: "Toilet Hover [Ctrl+Shift+2]", run: () => { standFirst(); runtime.triggerAction("bathroom_hover"); } },
        { id: "squat", label: "Deep Squat", hint: "Bathroom Squat [Ctrl+8]", run: () => { standFirst(); runtime.triggerAction("urination_squat"); } },
        { id: "stand_aim", label: "Stand Aim", hint: "Standing Aimed [Ctrl+0]", run: () => { standFirst(); runtime.triggerAction("urination_stand"); } },
        { id: "urinate", label: "Urinate", hint: "Urinate Strain [H]", run: () => aptW && aptW.setStrain("urinate", !(phys && phys.urineFlowMlPerSec > 0.5)) },
        { id: "bidet", label: "Bidet", hint: "Intimate Bidet Wash", run: () => aptW && aptW.triggerContextAction("bidet") },
        { id: "flush", label: "Flush", hint: "Flush Toilet [F]", run: () => aptW && aptW.flushToilet() },
        { id: "stand_up", label: "Stand / Wash", hint: "Stand Up & Wash Hands", run: () => { standFirst(); runtime.triggerAction("wash_hands"); } },
      ];
    }
    if (ctx === "bed") {
      return [
        { id: "duvet_cover", label: "Cover Duvet", hint: "Pull Duvet Up [Shift+C]", run: () => runtime.setDuvetCovered(true) },
        { id: "duvet_uncover", label: "Uncover", hint: "Fold Duvet Back [Shift+V]", run: () => runtime.setDuvetCovered(false) },
        { id: "lie_supine", label: "Supine", hint: "Lie Supine [5]", run: () => runtime.triggerAction("lie_supine") },
        { id: "lie_side", label: "Lie Side", hint: "Lie Side [7]", run: () => runtime.triggerAction("lie_side") },
        { id: "underwear", label: "Underwear", hint: "Toggle Underwear [Shift+U]", run: () => runtime.toggleUnderwear() },
        { id: "undress", label: "Undress", hint: "Undress Swimsuit [O]", run: () => { standFirst(); runtime.startUndress(); } },
        { id: "stand_up", label: "Stand Up", hint: "Return to Idle [Esc]", run: () => runtime.returnToIdle() },
        { id: "actions", label: "Actions...", hint: "Open Full Actions Panel", run: () => toggleActionsDrawer(true) },
      ];
    }
    if (ctx === "kitchen") {
      return [
        { id: "drink", label: "Drink", hint: "Drink Water [Alt+7]", run: () => (aptW && aptW.isEnabled()) ? aptW.triggerContextAction("water_glass") : runtime.triggerAction("drink_cup") },
        { id: "refill", label: "Refill Glass", hint: "Refill Glass (300 mL)", run: () => aptW && (typeof aptW.refillWaterGlass === "function" ? aptW.refillWaterGlass() : aptW.triggerContextAction("water_glass")) },
        { id: "eat", label: "Eat Meal", hint: "Eat Kitchen Meal [Alt+8]", run: () => (aptW && aptW.isEnabled()) ? aptW.triggerContextAction("food_plate") : runtime.triggerAction("eat_bite") },
        { id: "wash_hands", label: "Wash Hands", hint: "Wash Hands", run: () => runtime.triggerAction("wash_hands") },
        { id: "brush_teeth", label: "Brush Teeth", hint: "Brush Teeth Grooming", run: () => runtime.triggerAction("brush_teeth") },
        { id: "sit", label: "Sit", hint: "Sit Chair Posture [1]", run: () => { standFirst(); runtime.triggerAction("sit_chair"); } },
        { id: "underwear", label: "Underwear", hint: "Toggle Underwear [Shift+U]", run: () => runtime.toggleUnderwear() },
        { id: "actions", label: "Actions...", hint: "Open Full Actions Panel", run: () => toggleActionsDrawer(true) },
      ];
    }
    if (ctx === "gym") {
      return [
        { id: "vertical_split", label: "Vert Split", hint: "Vertical Split [8]", run: () => { standFirst(); runtime.triggerAction("vertical_split"); } },
        { id: "pullup_bar", label: "Pull-Up Bar", hint: "Pull-Up Bar [Ctrl+Shift+3]", run: () => { if (aptW && aptW.isEnabled()) aptW.triggerContextAction("pullup_bar"); else runtime.triggerAction("pullup_bar"); } },
        { id: "balance_ball", label: "Balance Ball", hint: "65cm Balance Ball [Ctrl+Shift+4]", run: () => { if (aptW && aptW.isEnabled()) aptW.triggerContextAction("gym_ball"); else runtime.triggerAction("balance_ball"); } },
        { id: "deep_squat", label: "Deep Squat", hint: "Deep Squat [4]", run: () => { standFirst(); runtime.triggerAction("deep_squat"); } },
        { id: "front_split", label: "Front Split", hint: "Front Split [9]", run: () => { standFirst(); runtime.triggerAction("front_split"); } },
        { id: "backbend", label: "Backbend", hint: "Backbend Bridge [0]", run: () => { standFirst(); runtime.triggerAction("backbend_bridge"); } },
        { id: "handstand", label: "Handstand", hint: "Gymnastic Handstand", run: () => { standFirst(); runtime.triggerAction("handstand"); } },
        { id: "actions", label: "Actions...", hint: "Open Full Actions Panel", run: () => toggleActionsDrawer(true) },
      ];
    }
    return [
      { id: "undress", label: "Undress", hint: "Undress Swimsuit [O]", run: () => runtime.startUndress() },
      { id: "pickup_on", label: "PickUp / On", hint: "Pick Up / Redress [U / Shift+O]", run: () => runtime.garment.state === "held" ? runtime.startPutOn() : (runtime.garment.state === "on_floor" ? runtime.startPickup(null) : runtime.startUndress()) },
      { id: "underwear", label: "Underwear", hint: "Toggle Underwear [Shift+U]", run: () => runtime.toggleUnderwear() },
      { id: "hands", label: "Hands [G]", hint: "10-Finger Tendon Lab [G]", run: () => { if (typeof window !== "undefined" && window.bsHandFingerController) window.bsHandFingerController.toggleActive(); } },
      { id: "duvet", label: "Duvet", hint: "Cover / Uncover Duvet [Shift+C]", run: () => runtime.toggleDuvetCover() },
      { id: "brush_hair", label: "Brush Hair", hint: "Brush Hair [B]", run: () => runtime.triggerAction("brush_hair") },
      { id: "deep_breath", label: "Deep Breath", hint: "Self-Reg Breath [Ctrl+1]", run: () => runtime.triggerAction("deep_breath") },
      { id: "keys", label: "Keys [?/H]", hint: "Toggle Keybind Reference", run: () => toggleCheatsheet() },
    ];
  }

  function closeRadialWheel() {
    radialState.open = false;
    if (radialState.backdrop) radialState.backdrop.classList.remove("show");
    if (typeof document !== "undefined") {
      const b2 = document.getElementById("ql-wheel");
      if (b2) b2.classList.remove("active");
    }
  }

  function executeRadialSlice(index) {
    const sl = radialState.slices[index];
    if (!sl) return false;
    if (!runtime.active) toggleWasdMode(true);
    closeRadialWheel();
    sl.run();
    updatePillDom(true);
    refreshGridHighlights();
    return true;
  }

  function renderRadialWheelSvg() {
    if (!radialState.wheel) return;
    const cx = 128, cy = 128, rIn = 43, rOut = 120, n = radialState.slices.length || 8;
    const step = (Math.PI * 2) / n, gap = 0.022;
    const paths = [];
    for (let i = 0; i < n; ++i) {
      const a0 = -Math.PI * 0.5 + (i - 0.5) * step + gap;
      const a1 = -Math.PI * 0.5 + (i + 0.5) * step - gap;
      const am = 0.5 * (a0 + a1);
      const x0 = cx + Math.cos(a0) * rOut, y0 = cy + Math.sin(a0) * rOut;
      const x1 = cx + Math.cos(a1) * rOut, y1 = cy + Math.sin(a1) * rOut;
      const x2 = cx + Math.cos(a1) * rIn,  y2 = cy + Math.sin(a1) * rIn;
      const x3 = cx + Math.cos(a0) * rIn,  y3 = cy + Math.sin(a0) * rIn;
      const lx = cx + Math.cos(am) * 82,   ly = cy + Math.sin(am) * 82;
      const d = "M" + x0.toFixed(1) + "," + y0.toFixed(1) + " A" + rOut + "," + rOut + " 0 0,1 " + x1.toFixed(1) + "," + y1.toFixed(1) +
                " L" + x2.toFixed(1) + "," + y2.toFixed(1) + " A" + rIn + "," + rIn + " 0 0,0 " + x3.toFixed(1) + "," + y3.toFixed(1) + " Z";
      paths.push('<path class="rt-wheel-wedge" data-widx="' + i + '" d="' + d + '"></path>' +
                 '<text class="rt-wheel-lbl" x="' + lx.toFixed(1) + '" y="' + ly.toFixed(1) + '">' + radialState.slices[i].label + "</text>");
    }
    const ctxTitles = { toilet: "BATHROOM", bed: "BED / DUVET", kitchen: "KITCHEN", gym: "GYM", general: "BODY" };
    radialState.wheel.innerHTML =
      '<svg viewBox="0 0 256 256" aria-label="Radial Action Wheel">' + paths.join("") + "</svg>" +
      '<button type="button" class="rt-wheel-hub" id="rt-wheel-hub"><span class="rt-wheel-hub-tag" id="rt-wheel-tag">' + (ctxTitles[radialState.context] || "BODY") + '</span><span class="rt-wheel-hub-txt" id="rt-wheel-txt">Close</span></button>';
    radialState.hubTag = document.getElementById("rt-wheel-tag");
    radialState.hubTxt = document.getElementById("rt-wheel-txt");
    const hub = document.getElementById("rt-wheel-hub");
    if (hub) hub.addEventListener("click", (e) => { e.stopPropagation(); closeRadialWheel(); });
    radialState.wheel.querySelectorAll("path[data-widx]").forEach(p => {
      const idx = parseInt(p.getAttribute("data-widx"), 10);
      p.addEventListener("mouseenter", () => { if (radialState.hubTxt && radialState.slices[idx]) radialState.hubTxt.textContent = radialState.slices[idx].hint; });
      p.addEventListener("mouseleave", () => { if (radialState.hubTxt) radialState.hubTxt.textContent = "Close"; });
      p.addEventListener("click", (e) => { e.stopPropagation(); executeRadialSlice(idx); });
    });
  }

  function openRadialWheel(clientX, clientY, forcedCtx) {
    const aptW = getAptWorld();
    const inPlayMode = runtime.active || Boolean(aptW && aptW.isEnabled());
    if (!inPlayMode && !forcedCtx) return false;
    radialState.context = forcedCtx || getRadialContext();
    radialState.slices = getRadialSlices(radialState.context);
    radialState.open = true;
    if (typeof document !== "undefined" && radialState.backdrop && radialState.wheel) {
      const vp = document.querySelector(".viewport-wrap");
      const rect = vp ? vp.getBoundingClientRect() : { left: 0, top: 0, width: window.innerWidth || 960, height: window.innerHeight || 640 };
      const relX = Number.isFinite(clientX) ? (clientX - rect.left) : rect.width * 0.5;
      const relY = Number.isFinite(clientY) ? (clientY - rect.top) : rect.height * 0.5;
      const wx = clamp(relX, 138, Math.max(138, rect.width - 138));
      const wy = clamp(relY, 138, Math.max(138, rect.height - 138));
      radialState.wheel.style.left = wx.toFixed(0) + "px";
      radialState.wheel.style.top = wy.toFixed(0) + "px";
      renderRadialWheelSvg();
      radialState.backdrop.classList.add("show");
      const b2 = document.getElementById("ql-wheel");
      if (b2) b2.classList.add("active");
    }
    return true;
  }

  function toggleRadialWheel(clientX, clientY) {
    if (radialState.open) { closeRadialWheel(); return false; }
    return openRadialWheel(clientX, clientY);
  }

  function buildHudDom() {
    if (typeof document === "undefined") return;
    injectHudStyles();
    const anchor = document.getElementById("rt-action-hud");
    if (!anchor) return;
    anchor.innerHTML =
      '<div class="rt-pill" id="rt-pill"><span class="rt-dot" id="rt-dot"></span><span class="rt-stat"><strong>WASD</strong></span><span class="rt-sep"></span><span class="rt-stat"><strong id="rt-spd">0.0 m/s</strong></span><span class="rt-sep"></span><span class="rt-stat">Base: <strong id="rt-base">Idle Breathe</strong></span><span class="rt-stat upper" id="rt-upper-wrap" style="display:none"> | Up: <strong id="rt-upper"></strong> <button class="rt-pbtn" id="rt-clear-up">x</button></span><span class="rt-stat upper" id="rt-head-wrap" style="display:none"> | Hd: <strong id="rt-head"></strong> <button class="rt-pbtn" id="rt-clear-hd">x</button></span><span class="rt-sep"></span><span class="rt-stat garm">Suit: <strong id="rt-garm">WORN</strong></span><span class="rt-sep"></span><button class="rt-pbtn" id="rt-hands-btn" title="Toggle 10-Finger Biomechanical Hand Control Layer (Hotkey: G, Freeze Grip: Shift+F)">Hands [G]</button><button class="rt-pbtn on" id="rt-poise-btn" title="Toggle Living Idle / Natural Poise Animation (Hotkey: `)">Poise [`]</button><button class="rt-pbtn on" id="rt-cam-btn">Follow [Tab]</button><button class="rt-pbtn" id="rt-reset-pos-pill">Origin</button><button class="rt-pbtn" id="rt-cheat-btn">Keys [?/H]</button><button class="rt-pbtn" id="rt-open-drawer">Actions</button><button class="rt-pbtn exit" id="rt-exit-wasd">Off [P]</button></div>' +
      '<div class="rt-drawer" id="rt-drawer"><div class="rt-dhdr"><div class="rt-dtitle">Human Actions <span>' + BS_HUMAN_ACTIONS.length + '</span></div><div style="display:flex;gap:4px"><button class="rt-pbtn on" id="rt-play-btn">Pause</button><button class="rt-pbtn" id="rt-close-drawer">Close</button></div></div><div class="rt-dctrls"><span>Speed</span><input type="range" id="rt-speed-sl" min="0.25" max="2.0" step="0.05" value="1.0" /><strong id="rt-speed-val" style="min-width:34px;color:#e6edf7">1.00x</strong><button class="rt-pbtn" id="rt-garm-vis" style="margin-left:auto">Suit: On</button></div><div class="rt-dsearch"><input id="rt-search" type="text" placeholder="Search ' + BS_HUMAN_ACTIONS.length + ' actions or hotkey..." /></div><div class="rt-cats" id="rt-cats">' +
      BS_ACTION_CATEGORIES.map(c => '<button class="rt-cat' + (c.id === "all" ? " active" : "") + '" data-cat="' + c.id + '">' + c.label + "</button>").join("") +
      '</div><div class="rt-grid" id="rt-grid"></div><div class="rt-foot"><div><strong>WASD</strong> Move | <strong>G</strong> Hands | <strong>Shift+F</strong> Lock Grip | <strong>O/Shift+U</strong> Suit/Underwear | <strong>Shift+C</strong> Duvet | <strong>?/H</strong> Keys</div><div class="rt-foot-row"><button class="rt-pbtn" id="rt-btn-idle">Idle</button><button class="rt-pbtn" id="rt-btn-reset">Origin</button><button class="rt-pbtn" id="rt-btn-cam">Cam [Tab]</button><button class="rt-pbtn" id="rt-btn-cheat">Keys [?/H]</button></div></div></div>' +
      '<div class="rt-cheat" id="rt-cheat">' + buildCheatsheetHtml() + "</div>" +
      '<div class="rt-wheel-backdrop" id="bs-radial-backdrop"><div class="rt-wheel" id="bs-radial-wheel"></div></div>';

    const $ = (id) => document.getElementById(id);
    hudEls = { pill:$("rt-pill"), dot:$("rt-dot"), spd:$("rt-spd"), base:$("rt-base"), upperWrap:$("rt-upper-wrap"), upper:$("rt-upper"), headWrap:$("rt-head-wrap"), head:$("rt-head"), garm:$("rt-garm"), camBtn:$("rt-cam-btn"), drawer:$("rt-drawer"), grid:$("rt-grid"), playBtn:$("rt-play-btn"), cheat:$("rt-cheat") };
    radialState.backdrop = $("bs-radial-backdrop");
    radialState.wheel = $("bs-radial-wheel");
    if (radialState.backdrop) {
      radialState.backdrop.addEventListener("mousedown", (e) => { if (e.target === radialState.backdrop) closeRadialWheel(); });
      radialState.backdrop.addEventListener("contextmenu", (e) => e.preventDefault());
    }
    const on = (id, fn) => { const el = $(id); if (el) el.addEventListener("click", fn); };
    const doReset = () => { runtime.resetPosition(); if (typeof state !== "undefined") { state.targetPanX = state.targetPanY = state.targetPanZ = 0; } updatePillDom(true); };
    const doCam = () => { runtime.followCam = !runtime.followCam; if (runtime.followCam && runtime.active) applyCamPreset(0); updatePillDom(true); };
    const doTogglePlay = () => {
      if (typeof window !== "undefined" && typeof window.bsSetWorkspaceMode === "function") {
        window.bsSetWorkspaceMode(runtime.active ? "atlas" : "studio");
      } else {
        toggleWasdMode();
      }
    };
    const doExitPlay = () => {
      if (typeof window !== "undefined" && typeof window.bsSetWorkspaceMode === "function") {
        window.bsSetWorkspaceMode("atlas");
      } else {
        toggleWasdMode(false);
      }
    };
    on("btn-wasd-mode", doTogglePlay); on("btn-actions-hud", () => toggleActionsDrawer());
    on("rt-open-drawer", () => toggleActionsDrawer()); on("rt-close-drawer", () => toggleActionsDrawer(false));
    on("rt-exit-wasd", doExitPlay);
    on("rt-cheat-btn", () => toggleCheatsheet());
    on("rt-btn-cheat", () => toggleCheatsheet()); on("rt-close-cheat", () => toggleCheatsheet(false));
    on("rt-clear-up", () => { runtime.clearUpper(); updatePillDom(true); refreshGridHighlights(); });
    on("rt-clear-hd", () => { runtime.clearHead(); updatePillDom(true); refreshGridHighlights(); });
    on("rt-btn-idle", () => { if (!runtime.active) toggleWasdMode(true); runtime.returnToIdle(); updatePillDom(true); refreshGridHighlights(); });
    on("rt-reset-pos-pill", doReset); on("rt-btn-reset", doReset); on("rt-cam-btn", doCam); on("rt-btn-cam", doCam);
    on("rt-hands-btn", () => { if (window.bsHandFingerController && typeof window.bsHandFingerController.toggleActive === "function") window.bsHandFingerController.toggleActive(); });
    on("rt-poise-btn", () => { runtime.toggleLivingIdle(); });
    on("rt-play-btn", () => { runtime.paused = !runtime.paused; updatePillDom(true); });
    on("rt-garm-vis", e => {
      runtime.garment.enabled = !runtime.garment.enabled;
      e.currentTarget.textContent = runtime.garment.enabled ? "Suit: On" : "Suit: Off";
      if (typeof state !== "undefined") {
        state.showClothing = runtime.garment.enabled;
        const cBtn = document.getElementById("btn-clothing");
        if (cBtn) cBtn.classList.toggle("active", state.showClothing);
        if (typeof window.bsSyncQuickLayerPill === "function") window.bsSyncQuickLayerPill();
      }
      updatePillDom(true);
    });
    const spdSl = $("rt-speed-sl"); if (spdSl) spdSl.addEventListener("input", e => { runtime.speedMult = clamp(parseFloat(e.target.value) || 1, 0.25, 2); updatePillDom(true); });
    const srch = $("rt-search"); if (srch) srch.addEventListener("input", e => { runtime.searchQuery = e.target.value || ""; renderActionGrid(); });
    const cats = $("rt-cats"); if (cats) cats.addEventListener("click", e => { const b = e.target.closest("button[data-cat]"); if (!b) return; runtime.selectedCategory = b.getAttribute("data-cat") || "all"; cats.querySelectorAll("button").forEach(x => x.classList.toggle("active", x === b)); renderActionGrid(); });
    if (hudEls.grid) hudEls.grid.addEventListener("click", e => { const b = e.target.closest("button[data-act]"); if (!b) return; if (!runtime.active) toggleWasdMode(true); runtime.triggerAction(b.getAttribute("data-act")); updatePillDom(true); refreshGridHighlights(); });
    renderActionGrid(); syncHeaderButtons();
  }

  function raycastFloorMeters(clientX, clientY) {
    if (typeof state === "undefined" || !state.lastMvp || !state.activeMesh || typeof mat4Invert !== "function") return null;
    const cv = document.getElementById("glcanvas"); if (!cv) return null;
    const rect = cv.getBoundingClientRect(), nx = ((clientX - rect.left) / Math.max(1, rect.width)) * 2 - 1, ny = 1 - ((clientY - rect.top) / Math.max(1, rect.height)) * 2;
    const inv = mat4Invert(state.lastMvp);
    const unproj = (z) => { const w = inv[3]*nx+inv[7]*ny+inv[11]*z+inv[15]; return Math.abs(w) > 1e-6 ? [(inv[0]*nx+inv[4]*ny+inv[8]*z+inv[12])/w, (inv[1]*nx+inv[5]*ny+inv[9]*z+inv[13])/w, (inv[2]*nx+inv[6]*ny+inv[10]*z+inv[14])/w] : null; };
    const p0 = unproj(-1), p1 = unproj(1); if (!p0 || !p1) return null;
    const m = state.activeMesh, isQ = (state.sexMode === "quartet" && m.key === "FullSkeleton206"), isC = (state.sexMode === "compare") || (state.sexMode === "quartet" && !isQ);
    const hScale = m.key === "FullSkeleton206" ? (state.heightM / (1.624 * (1 - state.sexMorph) + 1.753 * state.sexMorph)) : 1;
    const sc = m.normScale * (isQ ? 0.78 : (isC ? 0.68 : 1)) * hScale, dy = p1[1] - p0[1];
    if (Math.abs(dy) < 1e-5) return null;
    const t = (-m.center[1] * sc - 0.002 - p0[1]) / dy;
    const aptW = getAptWorld(), posSc = (aptW && aptW.isEnabled()) ? 1.0 : sc;
    return t > 0 ? { x: (p0[0] + (p1[0] - p0[0]) * t) / posSc, z: (p0[2] + (p1[2] - p0[2]) * t) / posSc } : null;
  }

  function bindInputListeners() {
    if (typeof window === "undefined") return;
    window.addEventListener("keydown", e => {
      if (isEditableTarget(document.activeElement) || isEditableTarget(e.target) || e.metaKey) return;
      if (e.code === "KeyP" && !e.ctrlKey && !e.altKey && !e.shiftKey && !e.repeat) {
        e.preventDefault();
        if (typeof window.bsSetWorkspaceMode === "function") {
          const cur = typeof window.bsGetWorkspaceMode === "function" ? window.bsGetWorkspaceMode() : (runtime.active ? "studio" : "atlas");
          window.bsSetWorkspaceMode(cur === "atlas" ? "studio" : "atlas");
        } else {
          toggleWasdMode();
        }
        return;
      }
      if (e.code === "Backquote" && !e.ctrlKey && !e.altKey && !e.shiftKey && !e.repeat) {
        e.preventDefault();
        runtime.toggleLivingIdle();
        return;
      }
      // Compact Keybind Reference Overlay: always toggleable with ? or / (and H unless seated on apartment toilet)
      if ((e.code === "Slash" || e.key === "?") && !e.ctrlKey && !e.altKey && !e.repeat) {
        e.preventDefault(); toggleCheatsheet(); return;
      }
      if (e.code === "Escape" && !e.repeat && runtime.cheatsheetOpen && !runtime.active) {
        e.preventDefault(); toggleCheatsheet(false); return;
      }
      if (!runtime.active) {
        if (e.code === "KeyH" && !e.ctrlKey && !e.altKey && !e.shiftKey && !e.repeat) {
          const aptW0 = getAptWorld();
          const p0 = (aptW0 && aptW0.isEnabled() && typeof aptW0.getPhysiologyState === "function") ? aptW0.getPhysiologyState() : null;
          if (!(p0 && p0.seatedObject === "toilet")) { e.preventDefault(); toggleCheatsheet(); }
        }
        return;
      }
      if ((e.code === "ContextMenu" || (e.code === "Space" && e.altKey)) && !e.repeat) {
        e.preventDefault(); e.stopImmediatePropagation(); toggleRadialWheel(); return;
      }
      if (["ShiftLeft", "ShiftRight", "AltLeft", "AltRight"].includes(e.code)) { runtime.keys.add(e.code); return; }
      const handOn = isHandLayerActive();
      if (e.code === "KeyG" && !e.ctrlKey && !e.altKey && !e.shiftKey) return;
      if (e.code === "ControlLeft" || e.code === "ControlRight") {
        if (!handOn) { runtime.crouchHeld = true; updatePillDom(true); }
        return;
      }
      if (["KeyW", "KeyA", "KeyS", "KeyD", "KeyQ", "KeyE"].includes(e.code)) {
        if (handOn && (e.code === "KeyQ" || e.code === "KeyE")) return;
        if (e.code === "KeyE" && !e.repeat && !e.ctrlKey && !e.altKey && runtime.triggerContextInteract()) {
          e.preventDefault(); e.stopImmediatePropagation(); updatePillDom(true); refreshGridHighlights(); return;
        }
        if (e.altKey || (e.ctrlKey && e.code !== "KeyW")) e.preventDefault();
        runtime.keys.add(e.code); return;
      }
      if (e.code === "Space") { e.preventDefault(); if (!e.repeat) { runtime.triggerJump(e.shiftKey); updatePillDom(true); refreshGridHighlights(); } return; }
      if (e.code === "Tab" && !e.repeat) { e.preventDefault(); runtime.followCam = !runtime.followCam; if (runtime.followCam) applyCamPreset(0); updatePillDom(true); return; }
      if (e.code === "Escape" && !e.repeat) { e.preventDefault(); if (radialState.open) closeRadialWheel(); else if (runtime.cheatsheetOpen) toggleCheatsheet(false); else { runtime.returnToIdle(); updatePillDom(true); refreshGridHighlights(); } return; }
      if (e.code === "Minus" || e.code === "Equal") { e.preventDefault(); runtime.speedMult = clamp(runtime.speedMult + (e.code === "Equal" ? 0.15 : -0.15), 0.25, 2); updatePillDom(true); return; }
      if ((e.code === "BracketLeft" || e.code === "BracketRight") && !e.repeat) {
        e.preventDefault(); const d = e.code === "BracketRight" ? 1 : -1;
        if (e.shiftKey) applyCamPreset(runtime.camPresetIdx + d);
        else {
          const list = BS_HUMAN_ACTIONS.filter(a => runtime.selectedCategory === "all" || a.category === runtime.selectedCategory);
          const ci = Math.max(0, list.findIndex(a => a.id === runtime.baseActionId || a.id === runtime.upperActionId));
          if (list.length) runtime.triggerAction(list[(ci + d + list.length) % list.length].id);
          updatePillDom(true); refreshGridHighlights();
        }
        return;
      }
      if (/^F[1-6]$/.test(e.code) && !e.repeat) { e.preventDefault(); applyCamPreset(parseInt(e.code.slice(1), 10) - 1); return; }
      if (!e.repeat && e.code.startsWith("Digit")) {
        let id = null;
        if (e.ctrlKey && e.shiftKey && CTRL_SHIFT_DIGIT_MAP[e.code]) id = CTRL_SHIFT_DIGIT_MAP[e.code];
        else if (e.ctrlKey && !e.shiftKey && CTRL_DIGIT_MAP[e.code]) id = (e.code === "Digit9" && runtime.upperActionId === "inspect_forearm_wound") ? "tamponade_press" : CTRL_DIGIT_MAP[e.code];
        else if (e.altKey && ALT_DIGIT_MAP[e.code]) id = ALT_DIGIT_MAP[e.code];
        else if (e.shiftKey && !e.ctrlKey && SHIFT_DIGIT_MAP[e.code]) id = SHIFT_DIGIT_MAP[e.code];
        else if (!e.ctrlKey && !e.altKey && !e.shiftKey && PLAIN_DIGIT_MAP[e.code]) id = PLAIN_DIGIT_MAP[e.code];
        if (id) { e.preventDefault(); runtime.triggerAction(id); updatePillDom(true); refreshGridHighlights(); return; }
      }
      if (e.code === "KeyC" && !e.ctrlKey && !e.altKey && !e.shiftKey && !e.repeat) { e.preventDefault(); runtime.toggleCrouch(); updatePillDom(true); refreshGridHighlights(); return; }
      const aptW = getAptWorld();
      if (aptW && aptW.isEnabled()) {
        const phys = typeof aptW.getPhysiologyState === "function" ? aptW.getPhysiologyState() : null;
        if (e.code === "KeyH" && !e.shiftKey && phys && phys.seatedObject === "toilet") return;
        if (e.code === "KeyF" && !e.shiftKey) {
          const near = typeof aptW.getNearestObject === "function" ? aptW.getNearestObject(runtime.worldX, runtime.worldZ) : null;
          if ((phys && phys.seatedObject === "toilet") || (near && near.id === "toilet" && near.inRange)) return;
        }
      }
      if (e.code === "KeyH" && !e.ctrlKey && !e.altKey && !e.shiftKey && !e.repeat) {
        e.preventDefault(); toggleCheatsheet(); return;
      }
      if (!e.ctrlKey && !e.altKey && e.shiftKey && !e.repeat && SHIFT_LETTER_ACTION_MAP[e.code]) {
        e.preventDefault(); runtime.triggerAction(SHIFT_LETTER_ACTION_MAP[e.code]); updatePillDom(true); refreshGridHighlights(); return;
      }
      if (!e.ctrlKey && !e.altKey && !e.shiftKey && !e.repeat && LETTER_ACTION_MAP[e.code]) {
        e.preventDefault(); runtime.triggerAction(LETTER_ACTION_MAP[e.code]); updatePillDom(true); refreshGridHighlights();
      }
    }, true);

    window.addEventListener("keyup", e => {
      runtime.keys.delete(e.code);
      if (e.code === "ControlLeft" || e.code === "ControlRight") { runtime.crouchHeld = false; if (runtime.active) updatePillDom(true); }
    });
    window.addEventListener("blur", () => { runtime.keys.clear(); runtime.crouchHeld = false; });

    let downX = 0, downY = 0, downBtn = -1, downShift = false;
    window.addEventListener("mousemove", e => {
      if (!runtime.active || typeof state === "undefined") return;
      if (isHandLayerActive() && window.bsHandFingerController &&
          (window.bsHandFingerController.dragMode !== "none" || window.bsHandFingerController.ctrlDragActive || window.bsHandFingerController.reachHeldSide >= 0)) return;
      const cv = document.getElementById("glcanvas"); if (!cv) return;
      const rect = cv.getBoundingClientRect();
      if (e.clientX < rect.left || e.clientX > rect.right || e.clientY < rect.top || e.clientY > rect.bottom) return;
      const nx = clamp(((e.clientX - rect.left) / Math.max(1, rect.width)) * 2 - 1, -1, 1);
      const ny = clamp(((e.clientY - rect.top) / Math.max(1, rect.height)) * 2 - 1, -1, 1);
      const frontSign = Math.cos(wrapAngleRad((state.yaw || 0) - runtime.worldYawDeg * DEG2RAD)) >= 0 ? 1 : -1;
      const boost = (e.buttons & 2) ? 1.25 : 0.72;
      runtime.gazeTargetYaw = clamp(nx * 28 * frontSign * boost, -36, 36);
      runtime.gazeTargetPitch = clamp(ny * 16 * boost, -18, 20);
      if ((e.buttons & 2) && state.dragging) state.panning = false;
    });
    window.addEventListener("contextmenu", e => {
      const aptW = getAptWorld();
      const inPlay = runtime.active || Boolean(aptW && aptW.isEnabled());
      if (inPlay && e.altKey && e.target === document.getElementById("glcanvas")) {
        e.preventDefault(); e.stopImmediatePropagation();
      }
    }, true);
    window.addEventListener("mousedown", e => {
      const aptW = getAptWorld();
      const inPlay = runtime.active || Boolean(aptW && aptW.isEnabled());
      if (inPlay && e.button === 2 && e.altKey && e.target === document.getElementById("glcanvas")) {
        e.preventDefault(); e.stopImmediatePropagation();
        openRadialWheel(e.clientX, e.clientY);
        return;
      }
      if (!runtime.active || e.target !== document.getElementById("glcanvas")) return;
      if (isHandLayerActive() && !e.altKey) return;
      downX = e.clientX; downY = e.clientY; downBtn = e.button; downShift = e.shiftKey;
    }, true);
    window.addEventListener("mouseup", e => {
      if (!runtime.active || downBtn !== 0) { downBtn = -1; return; }
      if (isHandLayerActive() && !e.altKey) { downBtn = -1; return; }
      downBtn = -1;
      if (e.target !== document.getElementById("glcanvas") || Math.hypot(e.clientX - downX, e.clientY - downY) > 6) return;
      const hit = raycastFloorMeters(e.clientX, e.clientY); if (!hit) return;
      const g = runtime.garment;
      if (g.enabled && g.state === "on_floor" && Math.hypot(hit.x - g.worldX, hit.z - g.worldZ) < 0.45) {
        runtime.startPickup(null); updatePillDom(true); refreshGridHighlights(); return;
      }
      if (downShift || e.shiftKey) { runtime.setWalkTarget(hit.x, hit.z, null); updatePillDom(true); }
    });
  }

  function drawOverlay2D(ctx2d, mvp, w, h, scaleS, floorY) {
    if (!runtime.active || !ctx2d || !mvp || typeof projectPt !== "function") return;
    const g = runtime.garment, aptW = getAptWorld(), posSc = (aptW && aptW.isEnabled()) ? 1.0 : scaleS;
    if (g.enabled && g.state === "on_floor") {
      const sp = projectPt(mvp, [g.worldX * posSc, floorY + 0.14 * scaleS, g.worldZ * posSc], w, h);
      if (sp) {
        const near = Math.hypot(g.worldX - runtime.worldX, g.worldZ - runtime.worldZ) < 1.35;
        const txt = near ? "Swimsuit on Floor - Click or [U]/[E] Pick Up" : "Swimsuit on Floor (Click to Fetch)";
        ctx2d.save(); ctx2d.font = "bold 10.5px system-ui, sans-serif";
        const tw = ctx2d.measureText(txt).width + 14;
        ctx2d.fillStyle = "rgba(10,16,28,0.90)"; ctx2d.strokeStyle = near ? "#45d483" : "#f5b942"; ctx2d.lineWidth = 1.4;
        ctx2d.fillRect(sp[0] - tw / 2, sp[1] - 18, tw, 18); ctx2d.strokeRect(sp[0] - tw / 2, sp[1] - 18, tw, 18);
        ctx2d.fillStyle = near ? "#b8f5d2" : "#ffe09e"; ctx2d.textAlign = "center"; ctx2d.fillText(txt, sp[0], sp[1] - 5);
        ctx2d.restore();
      }
    }
    if (runtime.navTarget) {
      const sp = projectPt(mvp, [runtime.navTarget.x * posSc, floorY + 0.01, runtime.navTarget.z * posSc], w, h);
      if (sp) { ctx2d.save(); ctx2d.strokeStyle = "#52e5ff"; ctx2d.lineWidth = 2; ctx2d.beginPath(); ctx2d.arc(sp[0], sp[1], 8, 0, Math.PI * 2); ctx2d.stroke(); ctx2d.restore(); }
    }
  }

  let lastBaseUI = "", lastGarmUI = "";
  function browserTick(dt) {
    if (!runtime.active) {
      runtime.stepAtlasLivingIdle(dt);
      return;
    }
    runtime.step(dt); updatePillDom(false);
    if (runtime.baseActionId !== lastBaseUI || runtime.garment.state !== lastGarmUI) {
      lastBaseUI = runtime.baseActionId; lastGarmUI = runtime.garment.state; refreshGridHighlights();
    }
  }

  if (typeof window !== "undefined") {
    window.BS_HUMAN_ACTIONS = BS_HUMAN_ACTIONS;
    window.BS_ACTION_CATEGORIES = BS_ACTION_CATEGORIES;
    window.bsRealtimeActionController = runtime;
    window.bsRealtimeActionTick = browserTick;
    window.bsRealtimeActionActive = () => runtime.active;
    window.bsRealtimeActionTransform = () => runtime.getTransform();
    window.bsRealtimeActionAirY = () => (runtime.active ? runtime.curAirY : 0);
    window.bsRealtimeActionRootOffset = () => (runtime.active ? runtime.curRootOff : null);
    window.bsRealtimeActionApplyCamera = (dt, scaleS) => runtime.applyFollowCamera(dt, scaleS);
    window.bsRealtimeDrawGarment = drawRealtimeGarment;
    window.bsRealtimeDrawOverlay2D = drawOverlay2D;
    window.bsRealtimeActionLivingIdleEnabled = () => runtime.livingIdleEnabled;
    window.bsRealtimeToggleLivingIdle = (force) => runtime.toggleLivingIdle(force);
    window.bsRealtimeActionHairSway = () => runtime.getHairSway();
    window.bsRealtimeToggleWasd = toggleWasdMode;
    window.bsRealtimeActionSetEnabled = setRealtimeActionEnabled;
    window.bsRealtimeToggleActionsHud = toggleActionsDrawer;
    window.bsRealtimeToggleCheatsheet = toggleCheatsheet;
    window.bsRadialActionWheel = {
      open: openRadialWheel, close: closeRadialWheel, toggle: toggleRadialWheel,
      isOpen: () => radialState.open, getContext: getRadialContext,
      getSlicesForContext: getRadialSlices, executeSlice: executeRadialSlice,
    };
    if (typeof document !== "undefined") {
      const init = () => { buildHudDom(); bindInputListeners(); };
      if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
      else init();
    }
  }

  if (typeof module !== "undefined" && module.exports) {
    module.exports = {
      BS_HUMAN_ACTIONS, BS_ACTION_CATEGORIES, ACTION_MAP,
      PLAIN_DIGIT_MAP, SHIFT_DIGIT_MAP, ALT_DIGIT_MAP, CTRL_DIGIT_MAP, CTRL_SHIFT_DIGIT_MAP,
      LETTER_ACTION_MAP, SHIFT_LETTER_ACTION_MAP,
      createRealtimeActionRuntime, evalActionPose, dampSpringStep, drawRealtimeGarment, runtime,
      evalLivingIdlePoise, stepHairSway, hairSway,
      setRealtimeActionEnabled, getRadialContext, getRadialSlices, openRadialWheel, closeRadialWheel, executeRadialSlice,
    };
  }
})();
