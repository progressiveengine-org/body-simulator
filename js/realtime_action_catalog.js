// SPDX-License-Identifier: AGPL-3.0-only
// Real-Time 77-Action Biomechanical Pose Catalog, Gait Curves & Keybind Maps
(function () {
  "use strict";

  const NUM_JOINTS = 20;
  const DEG2RAD = Math.PI / 180.0;

  // Joint masks for concurrent dual-layer action blending (upper-body & head-only)
  const UPPER_MASK = [0, 0.35, 0.85, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0];
  const HEAD_MASK  = [0, 0,    0.15, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

  const BS_ACTION_CATEGORIES = [
    { id: "all", label: "All" }, { id: "locomotion", label: "Move" },
    { id: "postures", label: "Posture" }, { id: "bathroom", label: "Bath" },
    { id: "athletics", label: "Athletic" }, { id: "garment", label: "Garment" },
    { id: "gestures", label: "Gesture" }, { id: "daily", label: "Daily" },
    { id: "physiology", label: "Physio" }, { id: "expressive", label: "Dance+" },
  ];

  const clamp = (v, lo, hi) => (v < lo ? lo : (v > hi ? hi : v));
  const lerp = (a, b, t) => a + (b - a) * t;
  const finiteOr = (v, fb) => (Number.isFinite(v) ? v : (fb || 0.0));
  const smoothstep = (a, b, x) => { const u = clamp((x - a) / Math.max(1e-5, b - a), 0, 1); return u * u * (3 - 2 * u); };
  const wrapAngleRad = (a) => { let r = a; while (r > Math.PI) r -= Math.PI * 2; while (r < -Math.PI) r += Math.PI * 2; return r; };
  const wrapAngleDeg = (a) => ((a % 360) + 360) % 360;
  const shortestAngleDeg = (cur, tgt) => ((tgt - cur + 540) % 360) - 180;

  // Periodic cubic Catmull-Rom curve sampler (Winter 2009 / Perry 2010 normative gait)
  function sampleCurve(pts, u01) {
    const u = ((u01 % 1) + 1) % 1, n = pts.length;
    let i1 = 0;
    for (let i = 0; i < n - 1; ++i) { if (u >= pts[i][0] && u <= pts[i + 1][0]) { i1 = i; break; } }
    const i0 = (i1 - 1 + (n - 1)) % (n - 1), i2 = i1 + 1, i3 = (i2 + 1) % (n - 1);
    const s = (u - pts[i1][0]) / Math.max(1e-5, pts[i2][0] - pts[i1][0]), s2 = s * s, s3 = s2 * s;
    const p0 = pts[i0][1], p1 = pts[i1][1], p2 = pts[i2][1], p3 = pts[i3][1];
    return 0.5 * ((2 * p1) + (-p0 + p2) * s + (2 * p0 - 5 * p1 + 4 * p2 - p3) * s2 + (-p0 + 3 * p1 - 3 * p2 + p3) * s3);
  }

  const WALK_HIP   = [[0,-28],[0.14,-21],[0.32,-3],[0.52,13],[0.64,-6],[0.82,-31],[0.94,-30],[1,-28]];
  const WALK_KNEE  = [[0,4],[0.13,17],[0.38,4],[0.54,18],[0.64,45],[0.74,63],[0.88,22],[0.97,3],[1,4]];
  const WALK_ANKLE = [[0,0],[0.08,8],[0.26,-3],[0.47,-11],[0.63,18],[0.76,2],[0.86,-3],[1,0]];
  const WALK_ARM   = [[0,15],[0.25,2],[0.50,-16],[0.75,-2],[1,15]];
  const WALK_ELBOW = [[0,-18],[0.25,-26],[0.50,-38],[0.75,-25],[1,-18]];
  const RUN_HIP    = [[0,-42],[0.16,-14],[0.34,20],[0.50,24],[0.68,-28],[0.84,-58],[1,-42]];
  const RUN_KNEE   = [[0,16],[0.16,38],[0.36,16],[0.54,54],[0.72,102],[0.88,46],[1,16]];
  const RUN_ANKLE  = [[0,-8],[0.18,4],[0.42,28],[0.66,8],[0.84,-10],[1,-8]];

  const makeEmptyPose = () => ({ rootRot: [0,0,0], rootOffset: [0,0,0], airY: 0, spinYawRate: 0, j: Array.from({ length: NUM_JOINTS }, () => [0,0,0]) });
  function clearPose(p) {
    p.rootRot[0] = p.rootRot[1] = p.rootRot[2] = p.rootOffset[0] = p.rootOffset[1] = p.rootOffset[2] = p.airY = p.spinYawRate = 0;
    for (let i = 0; i < NUM_JOINTS; ++i) { p.j[i][0] = p.j[i][1] = p.j[i][2] = 0; }
  }
  const setJ = (out, idx, rx, ry, rz) => { out.j[idx][0] = rx; out.j[idx][1] = ry; out.j[idx][2] = rz; };
  const setRoot = (out, rx, ry, rz) => { out.rootRot[0] = rx; out.rootRot[1] = ry; out.rootRot[2] = rz; };
  function setTbl(out, rr, joints) {
    if (rr) setRoot(out, rr[0], rr[1], rr[2]);
    for (const k in joints) { const v = joints[k]; setJ(out, parseInt(k, 10), v[0], v[1], v[2]); }
  }

  // Analytical critically-damped spring (unconditionally stable, C1 smooth, zero overshoot)
  function dampSpringStep(cur, vel, tgt, dt, smoothTime) {
    const omega = 2.0 / Math.max(0.02, smoothTime), x = omega * dt;
    const exp = 1.0 / (1.0 + x + 0.48 * x * x + 0.235 * x * x * x), ch = cur - tgt, tmp = (vel + omega * ch) * dt;
    return [finiteOr(tgt + (ch + tmp) * exp, tgt), finiteOr((vel - omega * tmp) * exp, 0)];
  }

  const mkAct = (id, name, category, layer, hotkey, sub, evalPose) => ({ id, name, category, layer, hotkey, sub, evalPose });
  const mkStatic = (id, name, category, layer, hotkey, sub, rr, joints, brFreq, brAmp) =>
    mkAct(id, name, category, layer, hotkey, sub, (t, ctx, out) => {
      setTbl(out, rr, joints);
      if (brAmp) out.j[2][0] += Math.sin(t * (brFreq || 1.4)) * brAmp;
    });

  // ============================================================================
  // 66 Realistic Human Actions across 8 Categories (BS_HUMAN_ACTIONS)
  // ============================================================================
  const BS_HUMAN_ACTIONS = [
    // --- 1. LOCOMOTION & STANCE (9) ---
    mkAct("idle_breathe", "Idle Breathe", "locomotion", "full", "Esc", "Calm standing & weight shift", (t, ctx, out) => {
      const sw = Math.sin(t * 0.65), br = Math.sin(t * 1.65);
      out.rootOffset[0] = sw * 0.012;
      setTbl(out, [-1, sw * 1.8, sw * 1.6], {
        1:[1.5,-sw*1.5,-sw*1.4], 2:[1+br*1.1,-sw*1.2,-sw*0.8], 3:[-1,Math.sin(t*0.42)*3,-sw*0.8], 4:[-0.5,Math.sin(t*0.42+0.4)*2.5,0],
        6:[0,0,1.5+br*0.8], 7:[0,0,-1.5-br*0.8], 8:[-2.5+br*0.6,-8,5], 9:[-2.5+br*0.6,8,-5], 10:[-12,0,0], 11:[-12,0,0],
        14:[-2+Math.max(0,sw)*2.5,4,2.5-sw*1.6], 15:[-2+Math.max(0,-sw)*2.5,-4,-2.5-sw*1.6],
        16:[3+Math.max(0,-sw)*4.5,0,0], 17:[3+Math.max(0,sw)*4.5,0,0], 18:[-1,0,0], 19:[-1,0,0],
      });
    }),
    mkAct("walk", "Walk", "locomotion", "full", "WASD", "Normative 1.4 m/s gait", (t, ctx, out) => {
      const dir = (ctx && ctx.moveDir < 0) ? -1 : 1, amp = clamp((ctx && ctx.locoAmp) || 1, 0.25, 1.2);
      const uL = ((t * 0.94 * dir) % 1 + 1) % 1, uR = (uL + 0.5) % 1, ph = uL * Math.PI * 2;
      out.rootOffset[0] = Math.sin(ph) * 0.016 * amp;
      setTbl(out, [(4.5 * dir + Math.cos(ph * 2) * 1.5) * amp, Math.cos(ph) * 4.8 * amp, -Math.sin(ph) * 3.4 * amp], {
        1:[2*amp,-Math.cos(ph)*3.4*amp,Math.sin(ph)*1.6*amp], 2:[2*amp,-Math.cos(ph)*6.8*amp,Math.sin(ph)*1.4*amp],
        3:[-3*amp,Math.cos(ph)*3.5*amp,0], 4:[-1.5*amp,Math.cos(ph)*2*amp,0],
        8:[sampleCurve(WALK_ARM,uL)*amp,-12,4.5], 9:[sampleCurve(WALK_ARM,uR)*amp,12,-4.5],
        10:[sampleCurve(WALK_ELBOW,uL)*amp,0,0], 11:[sampleCurve(WALK_ELBOW,uR)*amp,0,0],
        14:[sampleCurve(WALK_HIP,uL)*amp,3,2], 15:[sampleCurve(WALK_HIP,uR)*amp,-3,-2],
        16:[Math.max(0,sampleCurve(WALK_KNEE,uL)*amp),0,0], 17:[Math.max(0,sampleCurve(WALK_KNEE,uR)*amp),0,0],
        18:[sampleCurve(WALK_ANKLE,uL)*amp,0,0], 19:[sampleCurve(WALK_ANKLE,uR)*amp,0,0],
      });
    }),
    mkAct("run_sprint", "Run / Sprint", "locomotion", "full", "Shift+W", "Dynamic 3.8 m/s sprint", (t, ctx, out) => {
      const amp = clamp((ctx && ctx.locoAmp) || 1, 0.4, 1.15);
      const uL = ((t * 1.62) % 1 + 1) % 1, uR = (uL + 0.5) % 1, ph = uL * Math.PI * 2;
      out.airY = Math.max(0, Math.sin(ph * 2 - 0.5)) * 0.065 * amp;
      out.rootOffset[0] = Math.sin(ph) * 0.022 * amp;
      setTbl(out, [(13.5 + Math.cos(ph * 2) * 2.8) * amp, Math.cos(ph) * 9.5 * amp, -Math.sin(ph) * 4.5 * amp], {
        1:[7*amp,-Math.cos(ph)*6.5*amp,Math.sin(ph)*2.5*amp], 2:[6.5*amp,-Math.cos(ph)*12.5*amp,Math.sin(ph)*2*amp],
        3:[-10*amp,Math.cos(ph)*7.5*amp,0], 4:[-5*amp,Math.cos(ph)*4*amp,0],
        8:[(46*Math.cos(ph)-4)*amp,-10,9], 9:[(-46*Math.cos(ph)-4)*amp,10,-9],
        10:[(-88-14*Math.sin(ph))*amp,0,0], 11:[(-88+14*Math.sin(ph))*amp,0,0],
        14:[sampleCurve(RUN_HIP,uL)*amp,2,2.5], 15:[sampleCurve(RUN_HIP,uR)*amp,-2,-2.5],
        16:[Math.max(4,sampleCurve(RUN_KNEE,uL)*amp),0,0], 17:[Math.max(4,sampleCurve(RUN_KNEE,uR)*amp),0,0],
        18:[sampleCurve(RUN_ANKLE,uL)*amp,0,0], 19:[sampleCurve(RUN_ANKLE,uR)*amp,0,0],
      });
    }),
    mkAct("catwalk_tiptoe", "Catwalk / Tiptoe", "locomotion", "full", "Alt+W", "Slow graceful runway tiptoe", (t, ctx, out) => {
      const uL = ((t * 0.72) % 1 + 1) % 1, uR = (uL + 0.5) % 1, ph = uL * Math.PI * 2;
      out.rootOffset[0] = Math.sin(ph) * 0.036;
      setTbl(out, [-2.5, Math.cos(ph) * 10, -Math.sin(ph) * 8.5], {
        1:[1.5,-Math.cos(ph)*8,Math.sin(ph)*6.5], 2:[-2,-Math.cos(ph)*6,Math.sin(ph)*4], 3:[1,Math.cos(ph)*5,0], 4:[0,Math.cos(ph)*4,0],
        8:[sampleCurve(WALK_ARM,uL)*0.75,-14,7], 9:[sampleCurve(WALK_ARM,uR)*0.75,14,-7], 10:[-14,0,0], 11:[-14,0,0],
        14:[sampleCurve(WALK_HIP,uL)*0.72,4,-2.5+Math.sin(ph)*2], 15:[sampleCurve(WALK_HIP,uR)*0.72,-4,2.5+Math.sin(ph)*2],
        16:[Math.max(2,sampleCurve(WALK_KNEE,uL)*0.72),0,0], 17:[Math.max(2,sampleCurve(WALK_KNEE,uR)*0.72),0,0],
        18:[22+sampleCurve(WALK_ANKLE,uL)*0.4,0,0], 19:[22+sampleCurve(WALK_ANKLE,uR)*0.4,0,0],
      });
    }),
    mkAct("crouch_sneak", "Crouch / Sneak", "locomotion", "full", "Ctrl/C", "Low stealth crouch & walk", (t, ctx, out) => {
      const mv = (ctx && ctx.speedMps > 0.12) ? clamp(ctx.speedMps / 0.85, 0, 1) : 0;
      const ph = t * 5.2, sw = Math.sin(ph) * mv, cw = Math.cos(ph) * mv;
      setTbl(out, [20 + Math.abs(cw) * 2.5, cw * 5.5, -sw * 3], {
        1:[16,-cw*4,0], 2:[12,-cw*6,0], 3:[-20,cw*4,0], 4:[-12,0,0],
        8:[-32+cw*14,-16,16], 9:[-32-cw*14,16,-16], 10:[-68-sw*8,0,0], 11:[-68+sw*8,0,0],
        14:[-76-cw*16,10,12], 15:[-76+cw*16,-10,-12], 16:[92+Math.max(0,sw)*18,0,0], 17:[92+Math.max(0,-sw)*18,0,0],
        18:[-20+sw*8,0,0], 19:[-20-sw*8,0,0],
      });
    }),
    mkAct("jump_land", "Jump & Land", "locomotion", "full", "Space", "Ballistic jump & landing flex", (t, ctx, out) => {
      let airN = 0, landF = 0;
      if (ctx && ctx.isLiveJump) { airN = clamp(ctx.jumpAirY / 0.42, 0, 1); landF = clamp(ctx.landPulse || 0, 0, 1); out.airY = Math.max(0, ctx.jumpAirY); }
      else { const u = ((t * 0.85) % 1 + 1) % 1; if (u < 0.22) landF = Math.sin(u / 0.22 * Math.PI); else if (u < 0.78) { airN = Math.sin((u - 0.22) / 0.56 * Math.PI); out.airY = airN * 0.42; } else landF = Math.sin((u - 0.78) / 0.22 * Math.PI) * 0.85; }
      setTbl(out, [18 * landF - 6 * airN, 0, 0], {
        1:[14*landF-5*airN,0,0], 2:[8*landF-6*airN,0,0], 3:[-12*landF+4*airN,0,0], 6:[-6*airN,0,12*airN], 7:[-6*airN,0,-12*airN],
        8:[22*landF-118*airN,-10,10+18*airN], 9:[22*landF-118*airN,10,-10-18*airN], 10:[-34-24*airN,0,0], 11:[-34-24*airN,0,0],
        14:[-68*landF-34*airN,8,8], 15:[-68*landF-34*airN,-8,-8], 16:[84*landF+54*airN,0,0], 17:[84*landF+54*airN,0,0],
        18:[-18*landF+34*airN,0,0], 19:[-18*landF+34*airN,0,0],
      });
    }),
    mkAct("high_leap", "High Athletic Leap", "locomotion", "full", "Shift+Spc", "Split-stride airborne leap", (t, ctx, out) => {
      let airN = 0, landF = 0;
      if (ctx && ctx.isLiveJump) { airN = clamp(ctx.jumpAirY / 0.65, 0, 1); landF = clamp(ctx.landPulse || 0, 0, 1); out.airY = Math.max(0, ctx.jumpAirY); }
      else { const u = ((t * 0.72) % 1 + 1) % 1; if (u < 0.2) landF = Math.sin(u / 0.2 * Math.PI); else if (u < 0.8) { airN = Math.sin((u - 0.2) / 0.6 * Math.PI); out.airY = airN * 0.66; } else landF = Math.sin((u - 0.8) / 0.2 * Math.PI); }
      setTbl(out, [14 * landF + 10 * airN, -6 * airN, 0], {
        1:[12*landF-8*airN,0,0], 2:[8*landF-10*airN,0,0], 3:[-10*landF-8*airN,0,0], 6:[-10*airN,0,16*airN], 7:[-10*airN,0,-16*airN],
        8:[18*landF-142*airN,-12,24*airN+8], 9:[18*landF-126*airN,12,-28*airN-8], 10:[-24-18*airN,0,0], 11:[-24-28*airN,0,0],
        14:[-64*landF-78*airN,6,6], 15:[-64*landF+24*airN,-6,-6], 16:[82*landF+64*airN,0,0], 17:[82*landF+92*airN,0,0],
        18:[-16*landF+38*airN,0,0], 19:[-16*landF+42*airN,0,0],
      });
    }),
    mkAct("hip_sway", "Hip Sway", "locomotion", "full", "I", "Contrapposto weight shift", (t, ctx, out) => {
      const s = Math.sin(t * 1.6), c = Math.cos(t * 1.6);
      out.rootOffset[0] = s * 0.042;
      setTbl(out, [-2.5, s * 6, s * 8.5], {
        1:[2,-s*5,-s*7.5], 2:[1,-s*4,-s*4.5], 3:[-1,s*4.5,s*3.5], 4:[0,s*3,s*2.5],
        8:[-4+c*4,-18,12+Math.max(0,s)*8], 9:[-4-c*4,18,-12-Math.max(0,-s)*8], 10:[-24-Math.max(0,s)*18,0,0], 11:[-24-Math.max(0,-s)*18,0,0],
        14:[-4-Math.max(0,-s)*10,8,5-s*7], 15:[-4-Math.max(0,s)*10,-8,-5-s*7], 16:[4+Math.max(0,-s)*20,0,0], 17:[4+Math.max(0,s)*20,0,0],
        18:[Math.max(0,-s)*10,0,0], 19:[Math.max(0,s)*10,0,0],
      });
    }),
    mkAct("sidestep_strafe", "Sidestep Strafe", "locomotion", "full", "Q/E", "Lateral athletic sidestep", (t, ctx, out) => {
      const dir = (ctx && ctx.strafeDir < 0) ? -1 : 1, ph = t * 6.4, s = Math.sin(ph), c = Math.cos(ph), op = Math.max(0, s);
      out.rootOffset[0] = dir * s * 0.03;
      setTbl(out, [8, dir * 8, -dir * c * 4.5], {
        1:[6,-dir*4,dir*c*3], 2:[4,-dir*4,0], 8:[-22,-16,18+op*14], 9:[-22,16,-18-op*14], 10:[-48,0,0], 11:[-48,0,0],
        14:[-22-Math.max(0,-s)*12,8,8+op*24], 15:[-22-Math.max(0,s)*12,-8,-8-op*24],
        16:[28+Math.max(0,-s)*26,0,0], 17:[28+Math.max(0,s)*26,0,0], 18:[-8,0,-op*10], 19:[-8,0,op*10],
      });
    }),

    // --- 2. POSTURES & FLOOR (8) ---
    mkStatic("sit_chair", "Sit Chair", "postures", "full", "1", "90 deg chair posture", [-6,0,0],
      { 1:[10,0,0], 2:[6,0,0], 3:[-4,0,0], 8:[-26,-22,8], 9:[-26,22,-8], 10:[-64,0,0], 11:[-64,0,0], 14:[-88,6,8], 15:[-88,-6,-8], 16:[86,0,0], 17:[86,0,0], 18:[4,0,0], 19:[4,0,0] }, 1.5, 1.0),
    mkStatic("sit_cross_legged", "Sit Cross-Legged", "postures", "full", "2", "Floor meditation seat", [-4,0,0],
      { 1:[6,0,0], 2:[4,0,0], 3:[-3,0,0], 4:[-2,0,0], 8:[-22,-16,16], 9:[-22,16,-16], 10:[-52,0,0], 11:[-52,0,0], 12:[12,0,0], 13:[12,0,0], 14:[-96,40,38], 15:[-92,-40,-38], 16:[128,10,0], 17:[126,-10,0], 18:[24,0,-14], 19:[24,0,14] }, 1.2, 1.2),
    mkStatic("kneel", "Kneel", "postures", "full", "3", "Upright kneeling on shins", [4,0,0],
      { 1:[4,0,0], 2:[2,0,0], 3:[-2,0,0], 8:[-18,-18,10], 9:[-18,18,-10], 10:[-42,0,0], 11:[-42,0,0], 14:[-10,6,8], 15:[-10,-6,-8], 16:[134,0,0], 17:[134,0,0], 18:[40,0,0], 19:[40,0,0] }, 1.5, 1.0),
    mkStatic("deep_squat", "Deep Squat", "postures", "full", "4", "Full deep floor squat", [24,0,0],
      { 1:[20,0,0], 2:[14,0,0], 3:[-20,0,0], 4:[-12,0,0], 8:[-62,-14,18], 9:[-62,14,-18], 10:[-52,0,0], 11:[-52,0,0], 14:[-118,22,24], 15:[-118,-22,-24], 16:[132,0,0], 17:[132,0,0], 18:[-24,0,0], 19:[-24,0,0] }, 1.6, 1.2),
    mkStatic("lie_supine", "Lie Supine", "postures", "full", "5", "Lying flat on back", [-90,0,0],
      { 8:[-4,-10,10], 9:[-4,10,-10], 10:[-10,0,0], 11:[-10,0,0], 14:[3,12,6], 15:[3,-12,-6], 16:[6,0,0], 17:[6,0,0], 18:[18,0,0], 19:[18,0,0] }, 1.3, 1.4),
    mkStatic("lie_prone", "Lie Prone", "postures", "full", "6", "Lying face-down, head turned", [90,0,0],
      { 1:[-4,0,0], 2:[-3,0,0], 3:[-6,32,-5], 4:[-3,36,-3], 6:[0,0,-5], 7:[0,0,5], 8:[6,-12,18], 9:[6,12,-18], 10:[-18,0,0], 11:[-18,0,0], 14:[1,-4,4], 15:[1,4,-4], 16:[3,0,0], 17:[3,0,0], 18:[28,0,0], 19:[28,0,0] }, 1.3, 1.0),
    mkStatic("lie_side", "Lie Side", "postures", "full", "7", "Lateral side-lying recovery", [0,0,88],
      { 1:[4,-4,-4], 2:[4,-6,-4], 3:[4,-8,-10], 4:[2,-6,-6], 8:[-38,-28,16], 9:[-112,12,-24], 10:[-64,0,0], 11:[-116,0,0], 14:[-56,-12,14], 15:[-18,6,-4], 16:[72,0,0], 17:[24,0,0], 18:[12,0,0], 19:[16,0,0] }, 1.3, 1.1),
    mkStatic("lounging_recline", "Lounge Recline", "postures", "full", "", "Asymmetric floor lounge", [-24,8,-4],
      { 1:[8,-4,2], 2:[6,-4,2], 3:[8,6,-2], 8:[-18,-16,20], 9:[22,14,-22], 10:[-46,0,0], 11:[-24,0,0], 14:[-96,18,22], 15:[-68,-10,-12], 16:[112,0,0], 17:[62,0,0], 18:[14,0,0], 19:[18,0,0] }, 1.3, 1.0),

    // --- 3. ATHLETICS & GYMNASTICS (10) ---
    mkAct("vertical_split", "Vertical Split", "athletics", "full", "8", "Standing gymnastic vertical split", (t, ctx, out) => {
      const b = Math.sin(t * 1.4);
      setTbl(out, [128 + b * 0.8, 0, b * 0.8], { 1:[30,0,0], 2:[14,0,0], 3:[-34,0,0], 4:[-24,0,0], 6:[-12,0,6], 7:[-12,0,-6], 8:[-94,-14,4], 9:[-94,14,-4], 10:[-6,0,0], 11:[-6,0,0], 14:[-128,0,1], 15:[55+b*1.5,-6,-2], 19:[44,0,0] });
    }),
    mkAct("front_split", "Front Split", "athletics", "full", "9", "Floor 180 deg split", (t, ctx, out) => {
      const b = Math.sin(t * 1.5);
      setTbl(out, [24,0,0], { 1:[-18,0,0], 2:[-10+b,0,0], 3:[4,0,0], 6:[-4,0,8], 7:[-4,0,-8], 8:[-12,6,78+b*3], 9:[-12,-6,-78-b*3], 10:[-10,0,0], 11:[-10,0,0], 14:[-112,4,4], 15:[64,-4,-4], 17:[2,0,0], 18:[36,0,0], 19:[42,0,0] });
    }),
    mkStatic("backbend_bridge", "Backbend Bridge", "athletics", "full", "0", "Gymnastic wheel / bridge arch", [-108,0,0],
      { 1:[-24,0,0], 2:[-20,0,0], 3:[-24,0,0], 4:[-18,0,0], 6:[-14,0,20], 7:[-14,0,-20], 8:[-152,8,12], 9:[-152,-8,-12], 10:[-14,0,0], 11:[-14,0,0], 12:[52,0,0], 13:[52,0,0], 14:[-18,8,10], 15:[-18,-8,-10], 16:[88,0,0], 17:[88,0,0], 18:[-16,0,0], 19:[-16,0,0] }, 1.4, 1.5),
    mkAct("overhead_stretch", "Overhead Stretch", "athletics", "full", "Shift+1", "Tall rib-cage overhead reach", (t, ctx, out) => {
      const sw = Math.sin(t * 1.5);
      setTbl(out, [-4,0,sw*2.5], { 1:[-6,0,sw*5], 2:[-8,0,sw*6], 3:[-8,0,-sw*4], 4:[-6,0,0], 6:[-18,0,24+Math.max(0,-sw)*4], 7:[-18,0,-24-Math.max(0,sw)*4], 8:[-146-Math.max(0,-sw)*10,12,10], 9:[-146-Math.max(0,sw)*10,-12,-10], 10:[-10,0,0], 11:[-10,0,0], 14:[2,4,4], 15:[2,-4,-4], 18:[12,0,0], 19:[12,0,0] });
    }),
    mkAct("forward_fold", "Forward Fold", "athletics", "full", "Shift+2", "Uttanasana hamstring stretch", (t, ctx, out) => {
      const p = Math.sin(t * 1.6) * 4;
      setTbl(out, [76+p*0.5,0,0], { 1:[34+p*0.5,0,0], 2:[20,0,0], 3:[12,0,0], 4:[8,0,0], 8:[-98,-6,6], 9:[-98,6,-6], 10:[-8,0,0], 11:[-8,0,0], 14:[-78-p*0.5,2,4], 15:[-78-p*0.5,-2,-4], 16:[4,0,0], 17:[4,0,0] });
    }),
    mkAct("pushups", "Pushups", "athletics", "full", "Shift+3", "Live cyclic plank pushups", (t, ctx, out) => {
      const d = 0.5 - 0.5 * Math.cos(t * 3.1);
      setTbl(out, [lerp(70,84,d),0,0], { 1:[-4,0,0], 2:[2,0,0], 3:[-22,0,0], 4:[-16,0,0], 6:[4*d,0,4], 7:[4*d,0,-4], 8:[lerp(-78,-22,d),lerp(-12,-32,d),lerp(14,58,d)], 9:[lerp(-78,-22,d),lerp(12,32,d),lerp(-14,-58,d)], 10:[lerp(-14,-106,d),0,0], 11:[lerp(-14,-106,d),0,0], 12:[lerp(56,44,d),0,0], 13:[lerp(56,44,d),0,0], 14:[-4,2,4], 15:[-4,-2,-4], 16:[4,0,0], 17:[4,0,0], 18:[-22,0,0], 19:[-22,0,0] });
    }),
    mkAct("lunge", "Split Lunge", "athletics", "full", "Shift+4", "Athletic pulsing forward lunge", (t, ctx, out) => {
      const p = 0.5 + 0.5 * Math.sin(t * 2.2);
      setTbl(out, [10,0,0], { 1:[-4,0,0], 2:[-4,0,0], 8:[-34,-8,14], 9:[20,8,-14], 10:[-66,0,0], 11:[-56,0,0], 14:[-74-16*p,6,6], 15:[22+4*p,-4,-6], 16:[78+18*p,0,0], 17:[46+22*p,0,0], 18:[-10,0,0], 19:[28,0,0] });
    }),
    mkAct("yoga_tree", "Yoga Tree", "athletics", "full", "Shift+5", "Vrksasana single-leg balance", (t, ctx, out) => {
      const sw = Math.sin(t * 1.1);
      setTbl(out, [-1,0,sw*2.2], { 1:[0,0,-sw*1.8], 2:[-2,0,-sw*1.2], 6:[-12,0,18], 7:[-12,0,-18], 8:[-140,18,22], 9:[-140,-18,-22], 10:[-34,0,0], 11:[-34,0,0], 14:[-2,2,1-sw*1.5], 15:[-44,-44,-42], 16:[2,0,0], 17:[118,0,0], 19:[28,0,0] });
    }),
    mkAct("jumping_jacks", "Jumping Jacks", "athletics", "full", "Shift+6", "Rhythmic cardio jacks", (t, ctx, out) => {
      const ph = t * 5.8, op = 0.5 - 0.5 * Math.cos(ph), hop = Math.max(0, Math.sin(ph)) * 0.14;
      out.airY = hop;
      setTbl(out, [2*(1-op),0,0], { 6:[-8*op,0,20*op], 7:[-8*op,0,-20*op], 8:[-14*op,8*op,lerp(8,152,op)], 9:[-14*op,-8*op,lerp(-8,-152,op)], 10:[-18,0,0], 11:[-18,0,0], 14:[-8*(1-op),6*op,lerp(3,28,op)], 15:[-8*(1-op),-6*op,lerp(-3,-28,op)], 16:[14*(1-op),0,0], 17:[14*(1-op),0,0], 18:[100*hop,0,0], 19:[100*hop,0,0] });
    }),
    mkAct("handstand", "Handstand", "athletics", "full", "", "Inverted gymnastic handstand balance", (t, ctx, out) => {
      const sw = Math.sin(t * 1.45) * 2.2;
      setTbl(out, [176 + sw * 0.6, 0, sw * 0.5], { 1:[-6,0,-sw*0.4], 2:[-5,0,-sw*0.3], 3:[-22,0,0], 4:[-16,0,0], 6:[-14,0,20], 7:[-14,0,-20], 8:[-172,4,8], 9:[-172,-4,-8], 10:[-4,0,0], 11:[-4,0,0], 12:[78,0,0], 13:[78,0,0], 14:[-3+sw*0.3,2,2], 15:[-3-sw*0.3,-2,-2], 16:[2,0,0], 17:[2,0,0], 18:[38,0,0], 19:[38,0,0] });
    }),
    mkAct("pullup_bar", "Pull-Up Bar", "athletics", "full", "Ctrl+Shift+3", "Overhead bar grip cyclic pull-ups", (t, ctx, out) => {
      const rep = 0.5 + 0.5 * Math.sin(t * 2.2);
      out.airY = 0.24 + rep * 0.34;
      setTbl(out, [-4 + rep * 6, 0, 0], {
        1:[-4+rep*4,0,0], 2:[-4+rep*4,0,0], 3:[-10+rep*8,0,0], 4:[-6+rep*6,0,0],
        6:[-16+rep*10,0,22-rep*10], 7:[-16+rep*10,0,-22+rep*10],
        8:[-158+rep*52,8,16+rep*14], 9:[-158+rep*52,-8,-16-rep*14],
        10:[-12-rep*102,0,0], 11:[-12-rep*102,0,0], 12:[-10,0,0], 13:[-10,0,0],
        14:[-14-rep*8,6,4], 15:[-14-rep*8,-6,-4], 16:[46+rep*12,0,0], 17:[46+rep*12,0,0], 18:[22,0,0], 19:[22,0,0],
      });
    }),
    mkAct("balance_ball", "Balance Ball", "athletics", "full", "Ctrl+Shift+4", "65cm stability ball core balance", (t, ctx, out) => {
      const sw = Math.sin(t * 1.75), c = Math.cos(t * 1.75);
      out.airY = 0.14;
      out.rootOffset[0] = sw * 0.026;
      setTbl(out, [-8 + c * 3, sw * 4.5, sw * 6.0], {
        1:[6,-sw*3.5,-sw*5.0], 2:[4,-sw*3.0,-sw*3.5], 3:[-4,sw*3.0,sw*2.5], 4:[-2,sw*2.0,0],
        8:[-42+c*5,-14,44+sw*6], 9:[-42-c*5,14,-44+sw*6], 10:[-28,0,0], 11:[-28,0,0],
        14:[-86,14,16-sw*3], 15:[-86,-14,-16-sw*3], 16:[88,0,0], 17:[88,0,0], 18:[4,0,0], 19:[4,0,0],
      });
    }),

    // --- 4. WORLD-SPACE GARMENT, OUTFIT & OBJECT ACTIONS (8) ---
    mkAct("undress_garment", "Undress Swimsuit", "garment", "full", "Alt+1/O", "Peel swimsuit off onto floor", (t, ctx, out) => {
      const u = clamp(ctx && typeof ctx.garmentProg === "number" ? ctx.garmentProg : ((t * 0.42) % 1), 0, 1);
      const st = smoothstep(0, 0.25, u) * (1 - smoothstep(0.32, 0.48, u)), sl = smoothstep(0.28, 0.72, u) * (1 - smoothstep(0.84, 1, u)), so = smoothstep(0.72, 0.96, u);
      setTbl(out, [36*sl+6*so, 6*so, 4*so], { 1:[24*sl,0,0], 2:[14*sl,0,0], 3:[12*st+16*sl,0,0], 4:[8*st+10*sl,0,0], 6:[-6*st,0,10*st], 7:[-6*st,0,-10*st], 8:[-74*st-54*sl,-22*st-16*sl,26*st+14*sl], 9:[-74*st-54*sl,22*st+16*sl,-26*st-14*sl], 10:[-112*st-34*sl,0,0], 11:[-112*st-34*sl,0,0], 14:[-44*sl-26*so,8,10+8*so], 15:[-44*sl,-8,-10], 16:[52*sl+38*so,0,0], 17:[52*sl,0,0], 18:[-12*sl+14*so,0,0], 19:[-12*sl,0,0] });
    }),
    mkAct("pickup_garment", "Pick Up Garment", "garment", "full", "Alt+2/U", "Bend & pick floor garment into hand", (t, ctx, out) => {
      const u = clamp(ctx && typeof ctx.garmentProg === "number" ? ctx.garmentProg : ((t * 0.8) % 1), 0, 1), b = Math.sin(u * Math.PI);
      setTbl(out, [34*b, 8*b, 0], { 1:[24*b,6*b,0], 2:[18*b,10*b,0], 3:[-10*b,-8*b,0], 4:[-6*b,0,0], 8:[-22*b,-10,14], 10:[-42*b,0,0], 9:[lerp(-20,-96,b),10*b,-10], 11:[lerp(-42,-16,b),0,0], 14:[-76*b,10,12], 15:[-68*b,-10,-12], 16:[92*b,0,0], 17:[84*b,0,0], 18:[-18*b,0,0], 19:[-16*b,0,0] });
    }),
    mkAct("put_on_garment", "Put Garment On", "garment", "full", "Alt+3/Shift+O", "Step in & pull swimsuit back on", (t, ctx, out) => {
      const u = 1 - clamp(ctx && typeof ctx.garmentProg === "number" ? ctx.garmentProg : ((t * 0.42) % 1), 0, 1);
      const st = smoothstep(0, 0.28, u) * (1 - smoothstep(0.32, 0.5, u)), sl = smoothstep(0.28, 0.72, u) * (1 - smoothstep(0.84, 1, u)), si = smoothstep(0.72, 0.96, u);
      setTbl(out, [32*sl+6*si, -6*si, -4*si], { 1:[22*sl,0,0], 2:[12*sl,0,0], 3:[10*st+14*sl,0,0], 4:[6*st+8*sl,0,0], 6:[-6*st,0,10*st], 7:[-6*st,0,-10*st], 8:[-74*st-50*sl,-22*st-14*sl,26*st+14*sl], 9:[-74*st-50*sl,22*st+14*sl,-26*st-14*sl], 10:[-110*st-34*sl,0,0], 11:[-110*st-34*sl,0,0], 14:[-42*sl,8,10], 15:[-42*sl-28*si,-8,-10-8*si], 16:[48*sl,0,0], 17:[48*sl+42*si,0,0], 18:[-12*sl,0,0], 19:[-12*sl+16*si,0,0] });
    }),
    mkAct("drop_garment", "Drop / Toss Garment", "garment", "upper", "Alt+4", "Drop held garment to floor", (t, ctx, out) => {
      const p = Math.sin(clamp(t * 2.4, 0, Math.PI));
      setTbl(out, null, { 2:[6*p,8*p,0], 3:[14*p,-6*p,0], 9:[-52*p-12,10,-16], 11:[-38*p-12,0,0], 13:[28*p,0,0] });
    }),
    mkAct("inspect_garment", "Inspect Held Garment", "garment", "upper", "Alt+5", "Hold & examine swimsuit fabric", (t, ctx, out) => {
      const sw = Math.sin(t * 1.8);
      setTbl(out, null, { 2:[4,sw*5,0], 3:[14,sw*8,0], 4:[10,sw*6,0], 8:[-56,-14+sw*6,16], 9:[-62,14+sw*6,-16], 10:[-76,18,0], 11:[-82,-18,0], 12:[8,0,0], 13:[8,0,0] });
    }),
    mkAct("adjust_garment", "Adjust Straps / Hem", "garment", "upper", "Alt+6", "Shoulder strap & hem adjustment", (t, ctx, out) => {
      const u = 0.5 - 0.5 * Math.cos(t * 2.1);
      setTbl(out, null, { 2:[4*u,-6*u,-4*u], 3:[10*u,14*u,-6*u], 4:[8*u,8*u,0], 6:[-4*u,0,8*u], 8:[lerp(-28,-58,u),lerp(-32,-14,u),lerp(14,24,u)], 10:[lerp(-76,-118,u),0,0], 9:[lerp(-44,-68,u),lerp(44,24,u),lerp(-12,-26,u)], 11:[lerp(-96,-116,u),0,0] });
    }),
    mkAct("toggle_underwear", "Toggle Underwear", "garment", "upper", "Shift+U", "Switch swimsuit <-> white underwear", (t, ctx, out) => {
      const p = Math.sin(clamp(t * 3.6, 0, Math.PI));
      setTbl(out, null, { 2:[4*p,0,0], 3:[12*p,0,0], 8:[-34*p-8,-24*p-10,16*p+8], 9:[-34*p-8,24*p+10,-16*p-8], 10:[-76*p-16,0,0], 11:[-76*p-16,0,0] });
    }),
    mkAct("cycle_outfit", "Cycle Outfit", "garment", "upper", "Alt+0", "Cycle swimsuit / underwear / denim / bare", (t, ctx, out) => {
      const p = Math.sin(clamp(t * 3.6, 0, Math.PI));
      setTbl(out, null, { 2:[-3*p,0,0], 3:[8*p,0,0], 6:[-4*p,0,8*p], 7:[-4*p,0,-8*p], 8:[-48*p-6,-18*p-8,20*p+6], 9:[-48*p-6,18*p+8,-20*p-6], 10:[-88*p-14,0,0], 11:[-88*p-14,0,0] });
    }),

    // --- 5. GESTURES - LAYERABLE (9) ---
    mkAct("wave_hello", "Wave Hello", "gestures", "upper", "Shift+H", "Friendly overhead hand wave", (t, ctx, out) => {
      const w = Math.sin(t * 7.8);
      setTbl(out, null, { 1:[0,-4,-2], 2:[-2,-6,-3], 3:[-2,4,-6+w*2.5], 4:[-2,4,-4], 7:[-10,0,-18], 8:[-6,-12,8], 10:[-18,0,0], 9:[-124,-18+w*10,-44-w*14], 11:[-96+w*16,0,0], 13:[0,0,w*24] });
    }),
    mkAct("clap", "Clap Hands", "gestures", "upper", "J", "Rhythmic applause in front", (t, ctx, out) => {
      const s = 0.5 + 0.5 * Math.sin(t * 15.5);
      setTbl(out, null, { 2:[2+s*1.5,0,0], 3:[2,0,Math.sin(t*2.2)*4], 8:[-56,-42+s*18,12+s*12], 9:[-56,42-s*18,-12-s*12], 10:[-98+s*14,0,0], 11:[-98+s*14,0,0], 12:[10,0,-8], 13:[10,0,8] });
    }),
    mkAct("shrug", "Shrug", "gestures", "upper", "K", "Shoulders lifted palms-up", (t, ctx, out) => {
      const p = 0.7 + 0.3 * Math.sin(t * 2.4);
      setTbl(out, null, { 2:[-2,0,0], 3:[4,6,12*p], 4:[2,4,8*p], 6:[-6*p,0,24*p], 7:[-6*p,0,-24*p], 8:[-18,28*p,24*p], 9:[-18,-28*p,-24*p], 10:[-94*p,52*p,0], 11:[-94*p,-52*p,0], 12:[-18,0,12], 13:[-18,0,-12] });
    }),
    mkStatic("cross_arms", "Cross Arms", "gestures", "upper", "L", "Arms folded across chest", null,
      { 2:[2,0,0], 6:[4,8,2], 7:[4,-8,-2], 8:[-36,-56,14], 9:[-44,58,-14], 10:[-108,0,0], 11:[-114,0,0] }, 1.5, 1.0),
    mkStatic("hands_on_hips", "Hands on Hips", "gestures", "upper", "", "Confident akimbo stance", null,
      { 2:[-3,0,0], 6:[-2,-4,4], 7:[-2,4,-4], 8:[8,-42,48], 9:[8,42,-48], 10:[-98,0,0], 11:[-98,0,0], 12:[28,0,-16], 13:[28,0,16] }, 1.5, 1.0),
    mkAct("point_forward", "Point Forward", "gestures", "upper", "F", "Right arm pointing ahead", (t, ctx, out) => {
      setTbl(out, null, { 1:[2,6,0], 2:[2,10,0], 3:[0,-10,0], 4:[0,-6,0], 7:[-4,-10,-4], 8:[4,-10,6], 10:[-18,0,0], 9:[-88+Math.sin(t*2.4)*2.5,-4,-6], 11:[-8,0,0] });
    }),
    mkAct("nod_yes", "Nod Yes", "gestures", "head", "Y", "Affirmative double nod", (t, ctx, out) => {
      const n = Math.sin(t * 6.2); setJ(out, 3, 4 + n * 14, 0, 0); setJ(out, 4, 2 + n * 12, 0, 0);
    }),
    mkAct("shake_head_no", "Shake Head No", "gestures", "head", "N", "Negative head shake", (t, ctx, out) => {
      const s = Math.sin(t * 6.8); setJ(out, 3, 2, s * 22, -s * 3); setJ(out, 4, 0, s * 22, 0);
    }),
    mkAct("thumbs_up", "Thumbs Up", "gestures", "upper", "", "Approving forearm raise & nod", (t, ctx, out) => {
      const p = Math.sin(t * 4);
      setTbl(out, null, { 3:[3+p*5,-4,-4], 4:[2+p*4,-2,0], 8:[-4,-10,6], 10:[-16,0,0], 9:[-56+p*6,8,-14], 11:[-94-p*8,0,0] });
    }),

    // --- 6. DAILY LIFE, GROOMING & BED DUVET - LAYERABLE (12) ---
    mkAct("reach_grab", "Reach & Grab", "daily", "upper", "Shift+G", "Forward object reach & retrieve", (t, ctx, out) => {
      const r = 0.5 - 0.5 * Math.cos(t * 2.4);
      setTbl(out, null, { 1:[6*r,8*r,0], 2:[8*r,12*r,0], 3:[-6*r,-10*r,0], 7:[4*r,-12*r,-4*r], 8:[6*r,-10,8], 10:[-24,0,0], 9:[lerp(-32,-96,r),lerp(14,4,r),-10], 11:[lerp(-74,-12,r),0,0], 13:[lerp(8,-14,r),0,0] });
    }),
    mkAct("drink_cup", "Drink Cup", "daily", "upper", "Alt+7", "Lift cup to lips & sip", (t, ctx, out) => {
      const u = ((t * 0.34) % 1 + 1) % 1, lf = smoothstep(0.05, 0.35, u) * (1 - smoothstep(0.68, 0.95, u)), sp = smoothstep(0.35, 0.5, u) * (1 - smoothstep(0.58, 0.72, u));
      setTbl(out, null, { 2:[-2*sp,4*lf,0], 3:[-10*sp,-4*lf,0], 4:[-8*sp,0,0], 5:[6*sp,0,0], 8:[-8,-12,8], 10:[-24,0,0], 9:[lerp(-28,-74,lf),lerp(16,32,lf),lerp(-10,-18,lf)], 11:[lerp(-64,-126,lf),0,0], 13:[-18*sp,0,14*lf] });
    }),
    mkAct("eat_bite", "Eat Bite", "daily", "upper", "Alt+8", "Fork to mouth & rhythmic chew", (t, ctx, out) => {
      const u = ((t * 0.36) % 1 + 1) % 1, br = smoothstep(0.05, 0.28, u) * (1 - smoothstep(0.38, 0.55, u)), cw = u > 0.45 ? Math.max(0, Math.sin((u - 0.45) * 34)) : 0;
      setTbl(out, null, { 3:[6*br,-3,0], 4:[4*br,0,0], 5:[16*br+10*cw,0,0], 8:[-32,-24,10], 10:[-76,0,0], 9:[lerp(-36,-72,br),lerp(20,34,br),-14], 11:[lerp(-82,-126,br),0,0] });
    }),
    mkAct("brush_hair", "Brush Hair", "daily", "upper", "Alt+9/B", "Smooth crown-to-tip hair stroke", (t, ctx, out) => {
      const u = ((t * 0.55) % 1 + 1) % 1, p = smoothstep(0.15, 0.8, u) * (1 - smoothstep(0.8, 1, u));
      setTbl(out, null, { 2:[-2,6,-4], 3:[4*p,10,-14], 4:[2*p,8,-8], 7:[-10*(1-p),0,-16*(1-0.5*p)], 8:[-10,-14,8], 10:[-24,0,0], 9:[lerp(-132,-52,p),lerp(14,-8,p),lerp(-42,-32,p)], 11:[lerp(-124,-46,p),0,0], 13:[lerp(16,-24,p),0,-12] });
    }),
    mkAct("tie_ponytail", "Tie Ponytail", "daily", "upper", "", "Both hands gathering hair at crown", (t, ctx, out) => {
      const w = Math.sin(t * 4.5);
      setTbl(out, null, { 2:[-4,0,0], 3:[10,0,w*3], 4:[6,0,0], 6:[-12,0,20], 7:[-12,0,-20], 8:[-138,22+w*6,44], 9:[-138,-22-w*6,-44], 10:[-128+w*10,0,0], 11:[-128-w*10,0,0], 12:[w*18,0,0], 13:[-w*18,0,0] });
    }),
    mkStatic("check_watch", "Check Watch", "daily", "upper", "", "Raise left wrist & glance down", null,
      { 2:[3,-6,0], 3:[18,16,-6], 4:[14,12,0], 8:[-46,-42,16], 10:[-104,48,0], 12:[-10,0,8], 9:[-4,10,-6], 11:[-14,0,0] }, 1.5, 0.8),
    mkAct("type_keyboard", "Type Keyboard", "daily", "upper", "", "Desk posture & typing hands", (t, ctx, out) => {
      const kL = Math.sin(t * 14), kR = Math.cos(t * 15.3);
      setTbl(out, null, { 1:[6,0,0], 2:[8,0,0], 3:[8,Math.sin(t*0.9)*5,0], 4:[4,0,0], 8:[-22,-16,12], 9:[-22,16,-12], 10:[-92+kL*3.5,-55,0], 11:[-92+kR*3.5,55,0], 12:[8+kL*8,0,0], 13:[8+kR*8,0,0] });
    }),
    mkAct("phone_call", "Phone Call", "daily", "upper", "", "Hold phone to ear & chat", (t, ctx, out) => {
      const nod = Math.sin(t * 3.2), talk = Math.max(0, Math.sin(t * 9.5) * Math.sin(t * 2.3));
      setTbl(out, null, { 3:[2+nod*4,-6,10], 4:[2+nod*3,-4,6], 5:[talk*11,0,0], 8:[-8,-12,8], 10:[-24,0,0], 9:[-76,16,-34], 11:[-134,0,0] });
    }),
    mkAct("duvet_cover", "Duvet Cover", "daily", "upper", "Shift+C", "Pull bed duvet up over torso", (t, ctx, out) => {
      const u = clamp(t / 1.05, 0, 1);
      const reach = smoothstep(0.0, 0.35, u) * (1 - smoothstep(0.45, 0.92, u));
      const pull = smoothstep(0.32, 0.85, u);
      setTbl(out, null, {
        2:[4*reach-2*pull,0,0], 3:[12*reach-4*pull,0,0], 4:[8*reach,0,0],
        8:[lerp(-18,-56,pull)-22*reach,-16-14*pull,14+10*pull], 9:[lerp(-18,-56,pull)-22*reach,16+14*pull,-14-10*pull],
        10:[lerp(-34,-108,pull)+18*reach,0,0], 11:[lerp(-34,-108,pull)+18*reach,0,0],
        12:[14*pull,0,0], 13:[14*pull,0,0],
      });
    }),
    mkAct("duvet_uncover", "Duvet Uncover", "daily", "upper", "Shift+V", "Fold bed duvet down / uncover", (t, ctx, out) => {
      const u = clamp(t / 0.95, 0, 1);
      const push = smoothstep(0.08, 0.68, u) * (1 - smoothstep(0.75, 1.0, u));
      setTbl(out, null, {
        2:[6*push,0,0], 3:[10*push,0,0],
        8:[lerp(-54,-16,push),-24*(1-push)-10,16+18*push], 9:[lerp(-54,-16,push),24*(1-push)+10,-16-18*push],
        10:[lerp(-104,-24,push),0,0], 11:[lerp(-104,-24,push),0,0],
      });
    }),
    mkAct("brush_teeth", "Brush Teeth", "daily", "upper", "", "Rhythmic toothbrush grooming", (t, ctx, out) => {
      const osc = Math.sin(t * 16.5);
      setTbl(out, null, {
        2:[2,4,0], 3:[6,4+osc*1.2,-4], 4:[4,2,0], 5:[7,0,0],
        8:[-12,-14,8], 10:[-28,0,0],
        9:[-72+osc*2.5,26+osc*3.5,-16], 11:[-122+osc*8.0,0,0], 13:[12+osc*10,0,-8],
      });
    }),
    mkAct("wash_hands", "Wash Hands", "daily", "upper", "", "Bilateral palm rubbing hand wash", (t, ctx, out) => {
      const rub = Math.sin(t * 11.0), c = Math.cos(t * 11.0);
      setTbl(out, null, {
        1:[6,0,0], 2:[10,0,0], 3:[16,0,0], 4:[12,0,0],
        8:[-40+rub*4,-28+c*5,14], 9:[-40-rub*4,28-c*5,-14],
        10:[-86+rub*6,28,0], 11:[-86-rub*6,-28,0], 12:[10+c*10,0,-8], 13:[10-c*10,0,8],
      });
    }),

    // --- 7. PHYSIOLOGY & REFLEXES - LAYERABLE (9) ---
    mkAct("deep_breath", "Deep Breath", "physiology", "upper", "Ctrl+1", "Slow diaphragmatic inhale", (t, ctx, out) => {
      const h = 0.5 - 0.5 * Math.cos(t * 1.25);
      setTbl(out, null, { 1:[-4*h,0,0], 2:[-10*h,0,0], 3:[-6*h,0,0], 4:[-4*h,0,0], 5:[4*h,0,0], 6:[-6*h,0,14*h], 7:[-6*h,0,-14*h], 8:[-6*h,8*h,10*h+4], 9:[-6*h,-8*h,-10*h-4], 10:[-16,0,0], 11:[-16,0,0] });
    }),
    mkAct("yawn_stretch", "Yawn Stretch", "physiology", "upper", "Ctrl+2", "Wide TMJ yawn & arm stretch", (t, ctx, out) => {
      const u = ((t * 0.28) % 1 + 1) % 1, y = smoothstep(0.08, 0.36, u) * (1 - smoothstep(0.66, 0.94, u));
      setTbl(out, null, { 1:[-6*y,0,0], 2:[-11*y,0,0], 3:[-14*y,0,0], 4:[-10*y,0,0], 5:[34*y,0,0], 6:[-12*y,0,20*y], 7:[-12*y,0,-20*y], 8:[-116*y,16*y,52*y+5], 9:[-116*y,-16*y,-52*y-5], 10:[-26-24*y,0,0], 11:[-26-24*y,0,0] });
    }),
    mkAct("cough", "Cough", "physiology", "upper", "Ctrl+3/X", "Double-cough spasm into elbow", (t, ctx, out) => {
      const u = ((t * 0.65) % 1 + 1) % 1, sp = Math.min(1, Math.exp(-Math.pow((u - 0.28) / 0.075, 2)) + Math.exp(-Math.pow((u - 0.5) / 0.075, 2))), ar = smoothstep(0.06, 0.2, u) * (1 - smoothstep(0.66, 0.9, u));
      setTbl(out, null, { 1:[8*sp,-6*ar,0], 2:[14*sp,-8*ar,0], 3:[16*sp,-14*ar,0], 4:[10*sp,-10*ar,0], 5:[20*sp,0,0], 8:[-10,-10,6], 10:[-22,0,0], 9:[lerp(-12,-82,ar),lerp(10,46,ar),-14], 11:[lerp(-18,-124,ar),0,0] });
    }),
    mkAct("sneeze", "Sneeze", "physiology", "upper", "Ctrl+4/Z", "Inhale build-up & explosive whip", (t, ctx, out) => {
      const u = ((t * 0.42) % 1 + 1) % 1, bu = smoothstep(0.05, 0.42, u) * (1 - smoothstep(0.45, 0.53, u)), bl = Math.exp(-Math.pow((u - 0.58) / 0.07, 2)), sh = smoothstep(0.46, 0.55, u) * (1 - smoothstep(0.75, 0.96, u));
      setTbl(out, null, { 1:[-6*bu+14*bl,0,0], 2:[-12*bu+22*bl,-6*sh,0], 3:[-24*bu+30*bl,-12*sh,0], 4:[-18*bu+20*bl,-8*sh,0], 5:[16*bu+26*bl,0,0], 6:[-6*bu,0,14*bu], 7:[-6*bu,0,-14*bu], 8:[-18*bu-28*sh,-14,14], 10:[-28-44*sh,0,0], 9:[-24*bu-84*sh,48*sh,-16], 11:[-30-96*sh,0,0] });
    }),
    mkAct("shiver_cold", "Shiver Cold", "physiology", "upper", "Ctrl+5/V", "High-freq cold tremor & hug", (t, ctx, out) => {
      const tr = Math.sin(t * 56), t2 = Math.cos(t * 48);
      setTbl(out, null, { 1:[6,tr*1.4,t2*1.2], 2:[10,tr*2.2,t2*1.6], 3:[8,tr*2.8,t2*2], 4:[4,tr*2,0], 5:[Math.max(0,tr)*6,0,0], 6:[4,8,16+tr*3], 7:[4,-8,-16-tr*3], 8:[-32+t2*2.5,-52,8], 9:[-38-t2*2.5,52,-8], 10:[-112+tr*4,0,0], 11:[-116-tr*4,0,0] });
    }),
    mkAct("laugh", "Laugh", "physiology", "upper", "Ctrl+6", "Joyful chest-bounce laughter", (t, ctx, out) => {
      const h = Math.sin(t * 25) * (0.55 + 0.45 * Math.sin(t * 2.2));
      setTbl(out, null, { 1:[-2+h*3,0,0], 2:[-5+h*5,0,0], 3:[-10+h*5,Math.sin(t*1.6)*8,0], 4:[-8+h*4,0,0], 5:[14+Math.max(0,h)*10,0,0], 6:[0,0,8+h*6], 7:[0,0,-8-h*6], 8:[-28+h*5,-34,14], 9:[-28+h*5,34,-14], 10:[-86,0,0], 11:[-86,0,0] });
    }),
    mkAct("swallow", "Saliva Swallow", "physiology", "head", "Ctrl+7", "Pharyngeal swallow reflex", (t, ctx, out) => {
      const u = ((t * 0.45) % 1 + 1) % 1, sw = Math.exp(-Math.pow((u - 0.35) / 0.12, 2));
      setTbl(out, null, { 2:[1.5*sw,0,0], 3:[7*sw,0,0], 4:[5.5*sw,0,0], 5:[4*Math.exp(-Math.pow((u-0.2)/0.08,2)),0,0] });
    }),
    mkAct("scratch_head", "Scratch Head", "physiology", "upper", "", "Puzzled head scratch", (t, ctx, out) => {
      const sc = Math.sin(t * 22);
      setTbl(out, null, { 3:[4,8,-10], 4:[2,6,-6], 7:[-8,0,-14], 8:[-6,-12,8], 10:[-18,0,0], 9:[-118+sc*3.5,14,-44+sc*2.5], 11:[-128+sc*7,0,0], 13:[18+sc*12,0,0] });
    }),
    mkAct("blow_nose", "Blow Nose", "physiology", "upper", "", "Tissue to nose & exhale dip", (t, ctx, out) => {
      const pf = Math.max(0, Math.sin(t * 5.2));
      setTbl(out, null, { 2:[6+pf*4,0,0], 3:[14+pf*8,0,0], 4:[10+pf*6,0,0], 8:[-22,-18,10], 10:[-56,0,0], 9:[-76,44,-14], 11:[-128,0,0] });
    }),
    mkAct("self_reg_neck", "Neck Roll Calm", "physiology", "head", "", "Slow calming self-regulation neck roll", (t, ctx, out) => {
      const ph = t * 1.45;
      setTbl(out, null, { 2:[-2*Math.sin(ph),0,0], 3:[8+10*Math.sin(ph),14*Math.cos(ph),12*Math.sin(ph*0.5)], 4:[5+6*Math.sin(ph),10*Math.cos(ph),8*Math.sin(ph*0.5)] });
    }),

    // --- 8. BATHROOM POSTURES (4) ---
    mkStatic("bathroom_seated", "Toilet Seated", "bathroom", "full", "Ctrl+Shift+1", "Seated toilet voiding posture", [6,0,0],
      { 1:[10,0,0], 2:[8,0,0], 3:[-4,0,0], 8:[-38,-22,10], 9:[-38,22,-10], 10:[-62,0,0], 11:[-62,0,0], 14:[-94,12,10], 15:[-94,-12,-10], 16:[94,0,0], 17:[94,0,0], 18:[2,0,0], 19:[2,0,0] }, 1.4, 1.0),
    mkStatic("bathroom_hover", "Toilet Hover", "bathroom", "full", "Ctrl+Shift+2", "Semi-squat hover above toilet seat", [18,0,0],
      { 1:[14,0,0], 2:[10,0,0], 3:[-14,0,0], 4:[-8,0,0], 8:[-46,-18,14], 9:[-46,18,-14], 10:[-58,0,0], 11:[-58,0,0], 14:[-84,18,18], 15:[-84,-18,-18], 16:[96,0,0], 17:[96,0,0], 18:[-16,0,0], 19:[-16,0,0] }, 1.5, 1.0),
    mkStatic("urination_squat", "Bathroom Squat", "bathroom", "full", "Ctrl+8", "Anatomical deep squat voiding", [22,0,0],
      { 1:[16,0,0], 2:[10,0,0], 3:[-14,0,0], 4:[-8,0,0], 8:[-44,-20,16], 9:[-44,20,-16], 10:[-56,0,0], 11:[-56,0,0], 14:[-104,24,26], 15:[-104,-24,-26], 16:[116,0,0], 17:[116,0,0], 18:[-22,0,0], 19:[-22,0,0] }, 1.4, 1.0),
    mkStatic("urination_stand", "Standing Aimed", "bathroom", "full", "Ctrl+0", "Anatomical standing aimed voiding", [-5,0,0],
      { 1:[6,0,0], 2:[5,0,0], 3:[12,0,0], 4:[10,0,0], 8:[-22,-32,8], 9:[-24,34,-8], 10:[-58,0,0], 11:[-62,0,0], 14:[-6,10,10], 15:[-6,-10,-10], 16:[8,0,0], 17:[8,0,0] }, 1.4, 0.9),

    // --- 9. DANCE, HAIR & CLINICAL EXPRESSIVE (5) ---
    mkAct("sway_dance", "Sway Dance", "expressive", "full", "Shift+8/M", "Flowing hip & arm groove", (t, ctx, out) => {
      const ph = t * 3.2, s = Math.sin(ph), c = Math.cos(ph), b = Math.abs(s);
      out.rootOffset[0] = s * 0.052;
      setTbl(out, [2+b*4,s*14,s*9], { 1:[2,-s*10,-s*8], 2:[-2+b*3,-s*14,-s*6], 3:[-2,s*10,s*8], 4:[0,s*6,c*5], 8:[-42-s*36,-16+c*18,28+Math.max(0,s)*32], 9:[-42+s*36,16+c*18,-28-Math.max(0,-s)*32], 10:[-56-c*24,0,0], 11:[-56+c*24,0,0], 12:[s*22,0,c*14], 13:[-s*22,0,-c*14], 14:[-14-b*14,10,8-s*7], 15:[-14-b*14,-10,-8-s*7], 16:[16+b*24+Math.max(0,-s)*14,0,0], 17:[16+b*24+Math.max(0,s)*14,0,0], 18:[-4+Math.max(0,-s)*16,0,0], 19:[-4+Math.max(0,s)*16,0,0] });
    }),
    mkAct("spin_pirouette", "Spin Pirouette", "expressive", "full", "Shift+9/R", "Continuous 360 passe spin", (t, ctx, out) => {
      const sp = Math.sin(t * 3.14);
      out.spinYawRate = 195.0;
      setTbl(out, [-1,0,0], { 1:[-2,0,0], 2:[-3,0,0], 3:[0,sp*18,0], 4:[0,sp*14,0], 6:[-8,0,12], 7:[-8,0,-12], 8:[-112,-26,28], 9:[-112,26,-28], 10:[-52,0,0], 11:[-52,0,0], 12:[14,0,-10], 13:[14,0,10], 14:[-2,10,2], 15:[-54,-40,-34], 16:[2,0,0], 17:[118,0,0], 18:[36,0,0], 19:[44,0,0] });
    }),
    mkAct("hair_flip_slow", "Hair Flip Slow", "expressive", "upper", "Shift+0/T", "Slow-motion hair toss", (t, ctx, out) => {
      const u = ((t * 0.35) % 1 + 1) % 1, dip = smoothstep(0.05, 0.34, u) * (1 - smoothstep(0.36, 0.6, u)), tos = smoothstep(0.36, 0.62, u) * (1 - smoothstep(0.76, 0.98, u));
      setTbl(out, null, { 1:[12*dip-8*tos,-10*dip+12*tos,8*dip-6*tos], 2:[16*dip-14*tos,-16*dip+20*tos,12*dip-10*tos], 3:[28*dip-30*tos,-24*dip+28*tos,16*dip-14*tos], 4:[18*dip-20*tos,-18*dip+22*tos,10*dip-8*tos], 6:[-4*tos,0,10*tos], 7:[-4*tos,0,-10*tos], 8:[-14-38*tos,-10,10+28*tos], 9:[-14-64*tos,12,-10-36*tos], 10:[-28-44*tos,0,0], 11:[-28-72*tos,0,0] });
    }),
    mkAct("inspect_forearm_wound", "Inspect Forearm Wound", "expressive", "upper", "Ctrl+9", "Clinical self-exam of forearm", (t, ctx, out) => {
      const r = Math.sin(t * 1.6);
      setTbl(out, null, { 2:[6,4,0], 3:[22,10,-6], 4:[16,8,0], 8:[-62,-28,12], 10:[-108,48+r*22,0], 12:[-12,0,6], 9:[-56,36,-14], 11:[-102+r*6,0,0], 13:[14,0,0] });
    }),
    mkAct("tamponade_press", "Tamponade Press", "expressive", "upper", "Ctrl+9x2", "Direct hemostatic pressure hold", (t, ctx, out) => {
      const p = 0.5 + 0.5 * Math.sin(t * 3);
      setTbl(out, null, { 2:[8+p*1.5,4,0], 3:[24,8,-4], 4:[16,6,0], 6:[4,6,0], 7:[4+p*2,-8,0], 8:[-54,-36,10], 10:[-98,44,0], 9:[-58-p*3,44,-12], 11:[-106-p*4,-32,0], 13:[22,0,0] });
    }),
  ];

  const ACTION_MAP = new Map(BS_HUMAN_ACTIONS.map(a => [a.id, a]));
  const PLAIN_DIGIT_MAP = { Digit1:"sit_chair", Digit2:"sit_cross_legged", Digit3:"kneel", Digit4:"deep_squat", Digit5:"lie_supine", Digit6:"lie_prone", Digit7:"lie_side", Digit8:"vertical_split", Digit9:"front_split", Digit0:"backbend_bridge" };
  const SHIFT_DIGIT_MAP = { Digit1:"overhead_stretch", Digit2:"forward_fold", Digit3:"pushups", Digit4:"lunge", Digit5:"yoga_tree", Digit6:"jumping_jacks", Digit7:"hip_sway", Digit8:"sway_dance", Digit9:"spin_pirouette", Digit0:"hair_flip_slow" };
  const ALT_DIGIT_MAP   = { Digit1:"undress_garment", Digit2:"pickup_garment", Digit3:"put_on_garment", Digit4:"drop_garment", Digit5:"inspect_garment", Digit6:"adjust_garment", Digit7:"drink_cup", Digit8:"eat_bite", Digit9:"brush_hair", Digit0:"cycle_outfit" };
  const CTRL_DIGIT_MAP  = { Digit1:"deep_breath", Digit2:"yawn_stretch", Digit3:"cough", Digit4:"sneeze", Digit5:"shiver_cold", Digit6:"laugh", Digit7:"swallow", Digit8:"urination_squat", Digit9:"inspect_forearm_wound", Digit0:"urination_stand" };
  const CTRL_SHIFT_DIGIT_MAP = { Digit1:"bathroom_seated", Digit2:"bathroom_hover", Digit3:"pullup_bar", Digit4:"balance_ball", Digit5:"deep_squat", Digit6:"vertical_split" };
  const LETTER_ACTION_MAP = { KeyB:"brush_hair", KeyF:"point_forward", KeyI:"hip_sway", KeyJ:"clap", KeyK:"shrug", KeyL:"cross_arms", KeyM:"sway_dance", KeyN:"shake_head_no", KeyO:"undress_garment", KeyR:"spin_pirouette", KeyT:"hair_flip_slow", KeyU:"pickup_or_drink", KeyV:"shiver_cold", KeyX:"cough", KeyY:"nod_yes", KeyZ:"sneeze" };
  const SHIFT_LETTER_ACTION_MAP = { KeyO:"put_on_garment", KeyU:"toggle_underwear", KeyC:"toggle_duvet", KeyV:"duvet_uncover", KeyH:"wave_hello", KeyG:"reach_grab" };

  const APT_ACTION_TO_BASE = {
    toilet_seated:    "bathroom_seated",
    toilet_hover:     "bathroom_hover",
    toilet_squat:     "urination_squat",
    toilet_stand:     "urination_stand",
    urinating:        "bathroom_seated",
    defecating:       "bathroom_seated",
    bidet_wash:       "bathroom_seated",
    sleeping:         "lie_supine",
    yoga_split:       "vertical_split",
    pullups:          "pullup_bar",
    gym_ball_stretch: "balance_ball",
    ballet_barre:     "idle_breathe",
    sitting_sofa:     "sit_chair",
    sitting_desk:     "sit_chair",
    drinking:         "idle_breathe",
    brushing_teeth:   "idle_breathe",
    drying:           "idle_breathe",
    eating:           "idle_breathe",
    washing:          "idle_breathe",
    showering:        "idle_breathe",
    refill_water:     "idle_breathe",
  };

  function evalActionPose(actionId, tSec, ctx) {
    const out = makeEmptyPose(), act = ACTION_MAP.get(actionId) || ACTION_MAP.get("idle_breathe");
    if (act) act.evalPose(finiteOr(tSec, 0), ctx || {}, out);
    return out;
  }

  const catalog = {
    NUM_JOINTS, DEG2RAD, UPPER_MASK, HEAD_MASK,
    BS_ACTION_CATEGORIES, BS_HUMAN_ACTIONS, ACTION_MAP,
    PLAIN_DIGIT_MAP, SHIFT_DIGIT_MAP, ALT_DIGIT_MAP, CTRL_DIGIT_MAP, CTRL_SHIFT_DIGIT_MAP,
    LETTER_ACTION_MAP, SHIFT_LETTER_ACTION_MAP, APT_ACTION_TO_BASE,
    clamp, lerp, finiteOr, smoothstep, wrapAngleRad, wrapAngleDeg, shortestAngleDeg,
    makeEmptyPose, clearPose, dampSpringStep, evalActionPose,
  };

  if (typeof window !== "undefined") window.bsRealtimeActionCatalog = catalog;
  if (typeof module !== "undefined" && module.exports) module.exports = catalog;
})();
