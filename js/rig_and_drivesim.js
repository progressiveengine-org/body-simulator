// SPDX-License-Identifier: AGPL-3.0-only
// Gait Kinematics, DriveSim 20-DOF Hand/Cockpit IK Solver, 3D Cockpit Props & Joint Matrix Evaluator
"use strict";

// Smooth periodic cubic Catmull-Rom interpolation over normative 0..100% gait cycle (Winter 2009 / Perry 2010)
function sampleGaitCurve(pts, u01) {
  const u = ((u01 % 1.0) + 1.0) % 1.0;
  const n = pts.length;
  let i1 = 0;
  for (let i = 0; i < n - 1; ++i) {
    if (u >= pts[i][0] && u <= pts[i + 1][0]) { i1 = i; break; }
  }
  const i0 = (i1 - 1 + (n - 1)) % (n - 1);
  const i2 = i1 + 1;
  const i3 = (i2 + 1) % (n - 1);
  const t0 = pts[i1][0], t1 = pts[i2][0];
  const s = (u - t0) / Math.max(1e-5, t1 - t0);
  const p0 = pts[i0][1], p1 = pts[i1][1], p2 = pts[i2][1], p3 = pts[i3][1];
  const s2 = s * s, s3 = s2 * s;
  return 0.5 * ((2*p1) + (-p0 + p2)*s + (2*p0 - 5*p1 + 4*p2 - p3)*s2 + (-p0 + 3*p1 - 3*p2 + p3)*s3);
}
// Clinical normative adult sagittal gait curves (degrees, negative Hip/Elbow = flexion forward, positive Knee = flexion back)
const GAIT_HIP = [[0.00,-28],[0.14,-21],[0.32,-3],[0.52,13],[0.64,-6],[0.82,-31],[0.94,-30],[1.00,-28]];
const GAIT_KNEE = [[0.00,4],[0.13,17],[0.38,4],[0.54,18],[0.64,45],[0.74,63],[0.88,22],[0.97,3],[1.00,4]];
const GAIT_ANKLE = [[0.00,0],[0.08,8],[0.26,-3],[0.47,-11],[0.63,18],[0.76,2],[0.86,-3],[1.00,0]];
const GAIT_ARM = [[0.00,15],[0.25,2],[0.50,-16],[0.75,-2],[1.00,15]];
const GAIT_ELBOW = [[0.00,-18],[0.25,-26],[0.50,-38],[0.75,-25],[1.00,-18]];

// ============================================================================
// DriveSim.org Parametric Multi-Vehicle Ergonomics, 2-Bone IK, Exact Wrist-to-Grip
// Basis Alignment, 38-Bone GPU 5-Finger Wrapping & Live 3D Cockpit Hardware Engine
// (100% parity with C++26 bs::physics::drivesim_cockpit_ik!)
// ============================================================================
const dsAdd = (a, b) => [a[0]+b[0], a[1]+b[1], a[2]+b[2]];
const dsSub = (a, b) => [a[0]-b[0], a[1]-b[1], a[2]-b[2]];
const dsMul = (a, s) => [a[0]*s, a[1]*s, a[2]*s];
const dsDot = (a, b) => a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
const dsCross = (a, b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
const dsLen = (a) => Math.hypot(a[0], a[1], a[2]);
const dsNorm = (a) => { const l = dsLen(a); return l > 1e-8 ? [a[0]/l, a[1]/l, a[2]/l] : [0, 1, 0]; };
const dsLerp = (a, b, t) => [a[0]+(b[0]-a[0])*t, a[1]+(b[1]-a[1])*t, a[2]+(b[2]-a[2])*t];
const dsClamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
function dsRotVecAxis(v, axU, rad) {
  const c = Math.cos(rad), s = Math.sin(rad);
  const cr = dsCross(axU, v), d = dsDot(axU, v) * (1.0 - c);
  return [v[0]*c + cr[0]*s + axU[0]*d, v[1]*c + cr[1]*s + axU[1]*d, v[2]*c + cr[2]*s + axU[2]*d];
}
function dsMat4RotAxis(axU, rad) {
  const c = Math.cos(rad), s = Math.sin(rad), t = 1.0 - c;
  const x = axU[0], y = axU[1], z = axU[2];
  return new Float32Array([
    t*x*x + c,   t*x*y + s*z, t*x*z - s*y, 0,
    t*x*y - s*z, t*y*y + c,   t*y*z + s*x, 0,
    t*x*z + s*y, t*y*z - s*x, t*z*z + c,   0,
    0,           0,           0,           1,
  ]);
}
function dsMat4RotAround(piv, axU, rad) {
  if (Math.abs(rad) < 1e-6) return mat4Id();
  return mat4Mul(mat4Trans(piv[0], piv[1], piv[2]), mat4Mul(dsMat4RotAxis(axU, rad), mat4Trans(-piv[0], -piv[1], -piv[2])));
}
function dsInvRigidPt(m, p) {
  const dx = p[0]-m[12], dy = p[1]-m[13], dz = p[2]-m[14];
  return [m[0]*dx + m[1]*dy + m[2]*dz, m[4]*dx + m[5]*dy + m[6]*dz, m[8]*dx + m[9]*dy + m[10]*dz];
}
function dsInvRigidDir(m, d) {
  return [m[0]*d[0] + m[1]*d[1] + m[2]*d[2], m[4]*d[0] + m[5]*d[1] + m[6]*d[2], m[8]*d[0] + m[9]*d[1] + m[10]*d[2]];
}
function dsBasisToEulerXYZDeg(c0, c1, c2) {
  const sy = dsClamp(-c0[2], -1.0, 1.0);
  const ry = Math.asin(sy);
  const cy = Math.cos(ry);
  let rx = 0, rz = 0;
  if (Math.abs(cy) > 1e-4) {
    rx = Math.atan2(c1[2], c2[2]);
    rz = Math.atan2(c0[1], c0[0]);
  } else {
    rx = Math.atan2(-c2[1], c1[1]);
    rz = 0;
  }
  return [rx / DEG2RAD, ry / DEG2RAD, rz / DEG2RAD];
}
function dsHandRestBasis(sgn) {
  const r1 = dsNorm([sgn * -0.115, 0.990, -0.080]);
  const r2 = dsNorm(dsSub([0, 0, 1], dsMul(r1, r1[2])));
  const r0 = dsNorm(dsCross(r1, r2));
  return { c0: r0, c1: r1, c2: r2 };
}
function dsBasisMulTranspose(a, b) {
  return {
    c0: [a.c0[0]*b.c0[0]+a.c1[0]*b.c1[0]+a.c2[0]*b.c2[0], a.c0[1]*b.c0[0]+a.c1[1]*b.c1[0]+a.c2[1]*b.c2[0], a.c0[2]*b.c0[0]+a.c1[2]*b.c1[0]+a.c2[2]*b.c2[0]],
    c1: [a.c0[0]*b.c0[1]+a.c1[0]*b.c1[1]+a.c2[0]*b.c2[1], a.c0[1]*b.c0[1]+a.c1[1]*b.c1[1]+a.c2[1]*b.c2[1], a.c0[2]*b.c0[1]+a.c1[2]*b.c1[1]+a.c2[2]*b.c2[1]],
    c2: [a.c0[0]*b.c0[2]+a.c1[0]*b.c1[2]+a.c2[0]*b.c2[2], a.c0[1]*b.c0[2]+a.c1[1]*b.c1[2]+a.c2[1]*b.c2[2], a.c0[2]*b.c0[2]+a.c1[2]*b.c1[2]+a.c2[2]*b.c2[2]],
  };
}
function dsSolveDls3x4(J, err, lambda = 2e-7) {
  let a00 = lambda, a01 = 0, a02 = 0, a11 = lambda, a12 = 0, a22 = lambda;
  for (let d = 0; d < 4; ++d) {
    const cx = J[d][0], cy = J[d][1], cz = J[d][2];
    a00 += cx*cx; a01 += cx*cy; a02 += cx*cz;
    a11 += cy*cy; a12 += cy*cz; a22 += cz*cz;
  }
  const c00 = a11*a22 - a12*a12, c01 = a02*a12 - a01*a22, c02 = a01*a12 - a02*a11;
  const c11 = a00*a22 - a02*a02, c12 = a01*a02 - a00*a12, c22 = a00*a11 - a01*a01;
  const det = a00*c00 + a01*c01 + a02*c02;
  if (Math.abs(det) < 1e-24) return [0, 0, 0, 0];
  const inv = 1.0 / det;
  const yx = (c00*err[0] + c01*err[1] + c02*err[2]) * inv;
  const yy = (c01*err[0] + c11*err[1] + c12*err[2]) * inv;
  const yz = (c02*err[0] + c12*err[1] + c22*err[2]) * inv;
  const stepD = (c) => dsClamp(0.80 * (c[0]*yx + c[1]*yy + c[2]*yz), -16, 16);
  return [stepD(J[0]), stepD(J[1]), stepD(J[2]), stepD(J[3])];
}
function dsKapandjiForearmAxis(pivots, side) {
  const sgn = side === 0 ? 1.0 : -1.0;
  const pEl = pivots[side === 0 ? 10 : 11];
  const pWr = pivots[side === 0 ? 12 : 13];
  const L = Math.max(0.16, dsLen(dsSub(pWr, pEl)));
  const pRh = [pEl[0] + sgn * 0.072 * L, pEl[1] - 0.096 * L, pEl[2] + 0.012 * L];
  const pUh = [pWr[0] - sgn * 0.098 * L, pWr[1] - 0.019 * L, pWr[2] - 0.002 * L];
  const pronAx = dsNorm(dsSub(pUh, pRh));
  return { pRh, pUh, pronAx };
}
function dsDecomposePronationDeg(c0, c1, c2, u, sgn) {
  const m00 = c0[0], m10 = c0[1], m20 = c0[2];
  const m01 = c1[0], m11 = c1[1], m21 = c1[2];
  const m02 = c2[0], m12 = c2[1], m22 = c2[2];
  const tr = m00 + m11 + m22;
  let qw = 1, qx = 0, qy = 0, qz = 0;
  if (tr > 0) {
    const s = Math.sqrt(tr + 1) * 2;
    qw = 0.25 * s; qx = (m21 - m12) / s; qy = (m02 - m20) / s; qz = (m10 - m01) / s;
  } else if (m00 > m11 && m00 > m22) {
    const s = Math.sqrt(Math.max(1e-8, 1 + m00 - m11 - m22)) * 2;
    qw = (m21 - m12) / s; qx = 0.25 * s; qy = (m01 + m10) / s; qz = (m02 + m20) / s;
  } else if (m11 > m22) {
    const s = Math.sqrt(Math.max(1e-8, 1 + m11 - m00 - m22)) * 2;
    qw = (m02 - m20) / s; qx = (m01 + m10) / s; qy = 0.25 * s; qz = (m12 + m21) / s;
  } else {
    const s = Math.sqrt(Math.max(1e-8, 1 + m22 - m00 - m11)) * 2;
    qw = (m10 - m01) / s; qx = (m02 + m20) / s; qy = (m12 + m21) / s; qz = 0.25 * s;
  }
  const ql = Math.sqrt(Math.max(1e-12, qw*qw + qx*qx + qy*qy + qz*qz));
  qw /= ql; qx /= ql; qy /= ql; qz /= ql;
  const proj = qx*u[0] + qy*u[1] + qz*u[2];
  let rawDeg = sgn * (2.0 * Math.atan2(proj, qw)) / DEG2RAD;
  while (rawDeg < -65.0) rawDeg += 360.0;
  while (rawDeg > 295.0) rawDeg -= 360.0;
  return dsClamp(rawDeg, -15.0, 168.0);
}
function dsAlignGripBasisToForearm(refB, gripPt, elbowPt, blendStrength, minPalmDot = 0.18, maxDevDeg = 16.0) {
  const fDir = dsNorm(dsSub(gripPt, elbowPt));
  let c0 = refB.c0;
  const sinDev = dsClamp(dsDot(fDir, c0), -0.98, 0.98);
  const devDeg = Math.abs(Math.asin(sinDev) / DEG2RAD);
  if (devDeg > maxDevDeg) {
    const c0Perp = dsNorm(dsSub(c0, dsMul(fDir, sinDev)));
    const tgtSin = (sinDev >= 0 ? 1 : -1) * Math.sin(maxDevDeg * DEG2RAD);
    const cosT = Math.sqrt(Math.max(0, 1 - tgtSin*tgtSin));
    const c0Lim = dsNorm(dsAdd(dsMul(c0Perp, cosT), dsMul(fDir, tgtSin)));
    c0 = dsNorm(dsLerp(c0, c0Lim, dsClamp(blendStrength, 0, 1)));
  }
  const dPerp = dsSub(fDir, dsMul(c0, dsDot(fDir, c0)));
  if (dsLen(dPerp) < 0.22) return refB;
  const c1Nat = dsMul(dsNorm(dPerp), -1);
  const c2Nat = dsNorm(dsCross(c0, c1Nat));
  const refC2 = dsNorm(dsSub(refB.c2, dsMul(c0, dsDot(refB.c2, c0))));
  const dPal = dsDot(c2Nat, refC2);
  if (dPal < -0.10) return refB;
  let eff = dsClamp(blendStrength, 0, 1);
  if (dPal < minPalmDot) eff *= dsClamp((dPal + 0.10) / Math.max(0.05, minPalmDot + 0.10), 0, 1);
  let c2 = dsNorm(dsLerp(refC2, c2Nat, eff));
  c2 = dsNorm(dsSub(c2, dsMul(c0, dsDot(c2, c0))));
  const c1 = dsNorm(dsCross(c2, c0));
  c2 = dsNorm(dsCross(c0, c1));
  return { c0, c1, c2 };
}
function dsBuildHandBasis(sgn, desThumb, desPalm) {
  const c0 = dsMul(dsNorm(desThumb), sgn);
  let c2 = dsSub(desPalm, dsMul(c0, dsDot(desPalm, c0)));
  if (dsLen(c2) < 1e-4) c2 = dsCross(c0, [0, 0, 1]);
  c2 = dsNorm(c2);
  const c1 = dsNorm(dsCross(c2, c0));
  c2 = dsNorm(dsCross(c0, c1));
  return { c0, c1, c2 };
}
function dsBlendHandBasis(a, b, t) {
  let c0 = dsLerp(a.c0, b.c0, t);
  let c2 = dsLerp(a.c2, b.c2, t);
  if (dsLen(c0) < 1e-4) c0 = a.c0;
  c0 = dsNorm(c0);
  c2 = dsSub(c2, dsMul(c0, dsDot(c2, c0)));
  if (dsLen(c2) < 1e-4) c2 = dsSub(a.c2, dsMul(c0, dsDot(a.c2, c0)));
  c2 = dsNorm(c2);
  const c1 = dsNorm(dsCross(c2, c0));
  c2 = dsNorm(dsCross(c0, c1));
  return { c0, c1, c2 };
}
function dsWristFromPalmGrip(gripCtr, basis, tubeR, isSphere = false) {
  const distalOff = isSphere ? 0.092 : 0.083;
  const palmOff = (isSphere ? 0.0128 : 0.0148) + dsClamp(tubeR, 0.010, 0.032);
  return dsSub(dsAdd(gripCtr, dsMul(basis.c1, distalOff)), dsMul(basis.c2, palmOff));
}

function makeDriveCockpitPresetJs(vehicleKey) {
  if (vehicleKey === "bus") {
    return {
      preset: "bus", steeringKind: "wheel", shifterKind: "bus_tall", pedalLayout: "bus_floor",
      rightHandDrive: false, backrestReclineDeg: 6.0, hipStraddleSplayDeg: 13.0,
      wheelRadiusM: 0.215, rimTubeRadiusM: 0.019, wheelTiltDeg: 52.0,
      wheelRelPelvis: [0.0, 0.37, 0.33], shifterRelPelvis: [-0.26, 0.24, 0.28], shifterStalkLenM: 0.44,
      pedalsRelPelvis: [0.0, -0.39, 0.56], pedalSpacingM: 0.145,
      handlebarHalfWidthM: 0.32, handlebarSweepDeg: 16.0, handlebarDropDeg: 6.0,
    };
  }
  if (vehicleKey === "motorcycle") {
    return {
      preset: "motorcycle", steeringKind: "handlebars", shifterKind: "foot_toe", pedalLayout: "moto_pegs",
      rightHandDrive: false, backrestReclineDeg: -22.0, hipStraddleSplayDeg: 25.0,
      wheelRadiusM: 0.16, rimTubeRadiusM: 0.017, wheelTiltDeg: 20.0,
      wheelRelPelvis: [0.0, 0.36, 0.44], shifterRelPelvis: [-0.24, 0.18, 0.32], shifterStalkLenM: 0.16,
      pedalsRelPelvis: [0.0, -0.36, 0.12], pedalSpacingM: 0.22,
      handlebarHalfWidthM: 0.32, handlebarSweepDeg: 16.0, handlebarDropDeg: 6.0,
    };
  }
  if (vehicleKey === "formula") {
    return {
      preset: "formula", steeringKind: "yoke", shifterKind: "paddles", pedalLayout: "two_pedal",
      rightHandDrive: false, backrestReclineDeg: 30.0, hipStraddleSplayDeg: 9.0,
      wheelRadiusM: 0.145, rimTubeRadiusM: 0.016, wheelTiltDeg: 14.0,
      wheelRelPelvis: [0.0, 0.39, 0.29], shifterRelPelvis: [-0.24, 0.19, 0.34], shifterStalkLenM: 0.16,
      pedalsRelPelvis: [0.0, -0.14, 0.70], pedalSpacingM: 0.120,
      handlebarHalfWidthM: 0.33, handlebarSweepDeg: 18.0, handlebarDropDeg: 8.0,
    };
  }
  if (vehicleKey === "rally") {
    return {
      preset: "rally", steeringKind: "wheel", shifterKind: "rally_seq", pedalLayout: "three_pedal",
      rightHandDrive: false, backrestReclineDeg: 12.0, hipStraddleSplayDeg: 12.0,
      wheelRadiusM: 0.165, rimTubeRadiusM: 0.017, wheelTiltDeg: 17.0,
      wheelRelPelvis: [0.0, 0.42, 0.35], shifterRelPelvis: [-0.23, 0.34, 0.35], shifterStalkLenM: 0.34,
      pedalsRelPelvis: [0.0, -0.30, 0.65], pedalSpacingM: 0.105,
      handlebarHalfWidthM: 0.33, handlebarSweepDeg: 18.0, handlebarDropDeg: 8.0,
    };
  }
  return {
    preset: "compact", steeringKind: "wheel", shifterKind: "h_pattern", pedalLayout: "three_pedal",
    rightHandDrive: false, backrestReclineDeg: 15.0, hipStraddleSplayDeg: 11.0,
    wheelRadiusM: 0.175, rimTubeRadiusM: 0.017, wheelTiltDeg: 22.0,
    wheelRelPelvis: [0.0, 0.42, 0.36], shifterRelPelvis: [-0.26, 0.19, 0.34], shifterStalkLenM: 0.16,
    pedalsRelPelvis: [0.0, -0.32, 0.64], pedalSpacingM: 0.115,
    handlebarHalfWidthM: 0.33, handlebarSweepDeg: 18.0, handlebarDropDeg: 8.0,
  };
}
state.driveSpec = makeDriveCockpitPresetJs("compact");

function evaluateDriveSimAnimInputsJs(presetKey, tSec) {
  const smooth01 = (a, b, x) => {
    const u = dsClamp((x - a) / Math.max(1e-4, b - a), 0, 1);
    return u * u * (3 - 2 * u);
  };
  const inp = { steerDeg: 0, gear: 3, seqPull: 0, shift01: 0, clutch01: 0, brake01: 0, throttle01: 0.35, signal: 0, leanDeg: 0 };
  if (presetKey === "bus") {
    const cyc = ((tSec % 14.0) + 14.0) % 14.0;
    inp.steerDeg = 290.0 * Math.sin(cyc * (2 * Math.PI / 14.0));
    inp.shift01 = smooth01(5.6, 6.4, cyc) * (1 - smooth01(7.8, 8.6, cyc));
    inp.gear = cyc < 7.0 ? 2 : 3;
    inp.clutch01 = dsClamp(inp.shift01 * 1.1, 0, 1);
    inp.brake01 = smooth01(10.5, 11.4, cyc) * (1 - smooth01(12.6, 13.5, cyc));
    inp.throttle01 = dsClamp((1 - inp.clutch01) * (1 - inp.brake01) * 0.55, 0, 0.85);
    inp.signal = (cyc > 1.0 && cyc < 3.4) ? -1 : 0;
  } else if (presetKey === "motorcycle") {
    const cyc = ((tSec % 10.0) + 10.0) % 10.0;
    const s = Math.sin(cyc * (2 * Math.PI / 10.0));
    inp.leanDeg = 16.0 * s;
    inp.steerDeg = 14.0 * s;
    inp.clutch01 = smooth01(3.8, 4.2, cyc) * (1 - smooth01(4.7, 5.1, cyc));
    inp.shift01 = inp.clutch01;
    inp.brake01 = smooth01(7.0, 7.6, cyc) * (1 - smooth01(8.5, 9.1, cyc));
    inp.throttle01 = dsClamp((1 - inp.brake01) * (1 - inp.clutch01) * (0.45 + 0.45 * Math.cos(cyc * 1.2)), 0, 0.95);
  } else if (presetKey === "formula") {
    const cyc = ((tSec % 8.0) + 8.0) % 8.0;
    inp.steerDeg = 95.0 * Math.sin(cyc * (2 * Math.PI / 8.0)) + 30.0 * Math.sin(cyc * (4 * Math.PI / 8.0));
    inp.shift01 = smooth01(2.2, 2.5, cyc) * (1 - smooth01(2.8, 3.1, cyc));
    inp.brake01 = smooth01(4.2, 4.7, cyc) * (1 - smooth01(5.6, 6.2, cyc));
    inp.throttle01 = dsClamp(1 - inp.brake01, 0, 1);
    inp.clutch01 = 0;
  } else if (presetKey === "rally") {
    const cyc = ((tSec % 9.0) + 9.0) % 9.0;
    inp.steerDeg = 190.0 * Math.sin(cyc * (2 * Math.PI / 9.0));
    const pullU = smooth01(2.4, 2.8, cyc) * (1 - smooth01(3.4, 3.8, cyc));
    const pushD = smooth01(6.2, 6.6, cyc) * (1 - smooth01(7.2, 7.6, cyc));
    inp.shift01 = Math.max(pullU, pushD);
    inp.seqPull = pullU > 0.25 ? 1 : (pushD > 0.25 ? -1 : 0);
    inp.clutch01 = pushD * 0.85;
    inp.brake01 = pushD * 0.70;
    inp.throttle01 = dsClamp((1 - inp.brake01) * 0.85, 0, 1);
  } else {
    const cyc = ((tSec % 12.0) + 12.0) % 12.0;
    inp.steerDeg = 165.0 * Math.sin(cyc * (2 * Math.PI / 12.0)) + 45.0 * Math.sin(cyc * (4 * Math.PI / 12.0));
    const sh1 = smooth01(2.6, 3.2, cyc) * (1 - smooth01(4.3, 4.9, cyc));
    const sh2 = smooth01(8.2, 8.8, cyc) * (1 - smooth01(9.7, 10.3, cyc));
    inp.shift01 = Math.max(sh1, sh2);
    inp.gear = cyc < 3.7 ? 2 : (cyc < 9.2 ? 3 : 4);
    inp.clutch01 = dsClamp(inp.shift01 * 1.15, 0, 1);
    inp.brake01 = smooth01(5.4, 6.0, cyc) * (1 - smooth01(6.8, 7.5, cyc));
    inp.throttle01 = dsClamp((1 - inp.clutch01) * (1 - inp.brake01) * (0.35 + 0.35 * Math.sin(cyc)), 0, 0.9);
    inp.signal = (cyc > 0.6 && cyc < 2.2) ? -1 : ((cyc > 6.8 && cyc < 8.0) ? 1 : 0);
  }
  return inp;
}

function evaluateHandGrip20DofJs(kind, closure01, stalkDir = 0) {
  const c = dsClamp(closure01, 0, 1);
  if (kind === "handlebar") {
    return {
      kind, closure: c, label: "Bar Grip", thumb: [52*c, 34*c, 42*c, 34*c],
      fingers: [[74*c, 86*c, 50*c, 1], [76*c, 88*c, 52*c, 0], [78*c, 88*c, 52*c, -1], [78*c, 86*c, 50*c, -3]],
    };
  }
  if (kind === "lever_pull") {
    return {
      kind, closure: c, label: "2-Finger Lever", thumb: [50, 34, 40, 32],
      fingers: [[24+14*c, 32+18*c, 22+12*c, 1.5], [26+14*c, 34+18*c, 24+12*c, 0.5], [76, 86, 44, -1], [78, 84, 42, -2]],
    };
  }
  if (kind === "gear_knob") {
    return {
      kind, closure: c, label: "Gear Knob", thumb: [50*c, 40*c, 32*c, 26*c],
      fingers: [[48*c, 54*c, 28*c, 3.5], [52*c, 56*c, 30*c, 1], [54*c, 56*c, 28*c, -1.5], [54*c, 52*c, 24*c, -3.5]],
    };
  }
  if (kind === "seq_stick") {
    return {
      kind, closure: c, label: "Seq Stick", thumb: [52*c, 36*c, 40*c, 32*c],
      fingers: [[72*c, 82*c, 46*c, 2], [74*c, 84*c, 48*c, 0], [76*c, 84*c, 48*c, -2], [78*c, 82*c, 48*c, -4]],
    };
  }
  if (kind === "stalk_flick") {
    const fl = stalkDir > 0 ? -12 : (stalkDir < 0 ? 16 : 0);
    return {
      kind, closure: c, label: "Signal Flick", thumb: [46, 34, 34, 26],
      fingers: [[14+fl, 20, 12, 5], [18+fl, 22, 14, 2], [72, 82, 48, -2], [76, 84, 50, -4]],
    };
  }
  if (kind === "paddle_pull") {
    return {
      kind, closure: c, label: "Paddle Pull", thumb: [46, 34, 34, 26],
      fingers: [[66, 76, 44, 2], [34+26*c, 44+24*c, 28, 0], [36+26*c, 46+24*c, 30, -2], [72, 80, 46, -4]],
    };
  }
  return {
    kind: "rim", closure: c, label: c < 0.4 ? "Crossover" : "Rim Wrap", thumb: [48*c, 36*c, 38*c, 32*c],
    fingers: [[68*c, 80*c, 46*c, 2], [72*c, 84*c, 48*c, 0], [74*c, 84*c, 50*c, -2], [76*c, 82*c, 50*c, -4]],
  };
}

function dsGearGateOffset(gear, shifterKind, seqPull) {
  if (shifterKind === "rally_seq") return [0, 0, -0.042 * dsClamp(seqPull, -1, 1)];
  const sc = shifterKind === "bus_tall" ? 1.38 : 1.0;
  const tz = 0.046 * sc, gx = 0.028 * sc;
  if (gear === 1) return [ gx, 0,  tz];
  if (gear === 2) return [ gx, 0, -tz];
  if (gear === 3) return [  0, 0,  tz];
  if (gear === 4) return [  0, 0, -tz];
  if (gear === 5) return [-gx, 0,  tz];
  if (gear === 6) return [-gx, 0, -tz];
  if (gear === 7) return [-gx*1.35, 0, -tz]; // Reverse
  return [0, 0, 0];
}

function dsEvalWheelFrame(p0, c, floorShiftY) {
  const hub = [p0[0] + c.wheelRelPelvis[0], p0[1] + c.wheelRelPelvis[1] + floorShiftY, p0[2] + c.wheelRelPelvis[2]];
  const tilt = c.wheelTiltDeg * DEG2RAD;
  return {
    hub, wRight: [1, 0, 0],
    wUp: [0, Math.cos(tilt), Math.sin(tilt)],
    wAxis: [0, -Math.sin(tilt), Math.cos(tilt)],
  };
}

function dsEvalMotorcycleBars(p0, c, inp, floorShiftY) {
  const stem = [p0[0] + c.wheelRelPelvis[0], p0[1] + c.wheelRelPelvis[1] + floorShiftY, p0[2] + c.wheelRelPelvis[2]];
  const rake = 24.0 * DEG2RAD;
  const forkAxis = dsNorm([0, Math.cos(rake), -Math.sin(rake)]);
  const yawRad = dsClamp(inp.steerDeg, -38, 38) * DEG2RAD;
  const sw = c.handlebarSweepDeg * DEG2RAD, dr = c.handlebarDropDeg * DEG2RAD;
  const rawL = dsNorm([ Math.cos(sw), -Math.sin(dr), -Math.sin(sw)]);
  const rawR = dsNorm([-Math.cos(sw), -Math.sin(dr), -Math.sin(sw)]);
  const barL = dsNorm(dsRotVecAxis(rawL, forkAxis, yawRad));
  const barR = dsNorm(dsRotVecAxis(rawR, forkAxis, yawRad));
  const hw = dsClamp(c.handlebarHalfWidthM, 0.22, 0.44);
  return { stem, barL, barR, forkAxis, gripL: dsAdd(stem, dsMul(barL, hw * 0.86)), gripR: dsAdd(stem, dsMul(barR, hw * 0.86)) };
}

function dsSolveTwoBoneLocal(pUp, pMid, pEnd, tgtLoc, poleLoc, bendSign, minDeg, maxDeg) {
  const uVec = dsSub(pMid, pUp), vVec = dsSub(pEnd, pMid);
  const L1 = Math.max(0.05, dsLen(uVec)), L2 = Math.max(0.05, dsLen(vVec));
  const uRest = dsMul(uVec, 1 / L1);
  const toT = dsSub(tgtLoc, pUp);
  let dist = dsLen(toT);
  dist = dsClamp(dist, Math.abs(L1 - L2) + 0.04, (L1 + L2) * 0.992);
  const tDir = dsNorm(toT);
  let bendN = dsSub(poleLoc, dsMul(tDir, dsDot(poleLoc, tDir)));
  if (dsLen(bendN) < 1e-4) bendN = dsCross(tDir, [1, 0, 0]);
  bendN = dsNorm(bendN);
  const cosA = dsClamp((L1*L1 + dist*dist - L2*L2) / (2 * L1 * dist), -1, 1);
  const sinA = Math.sqrt(Math.max(0, 1 - cosA*cosA));
  const uDes = dsNorm(dsAdd(dsMul(tDir, cosA), dsMul(bendN, sinA)));
  const midDes = dsAdd(pUp, dsMul(uDes, L1));
  const endDes = dsAdd(pUp, dsMul(tDir, dist));
  const vDes = dsNorm(dsSub(endDes, midDes));
  const betaDeg = dsClamp(Math.acos(dsClamp(dsDot(uDes, vDes), -1, 1)) / DEG2RAD, minDeg, maxDeg);
  let xDes = dsMul(dsCross(uDes, vDes), bendSign);
  if (dsLen(xDes) < 1e-4) xDes = dsMul(dsCross(uDes, bendN), bendSign);
  xDes = dsNorm(xDes);
  const yRest = dsMul(uRest, -1);
  const xRest = dsNorm(dsSub([1, 0, 0], dsMul(yRest, yRest[0])));
  const zRest = dsNorm(dsCross(xRest, yRest));
  const yDes = dsMul(uDes, -1);
  xDes = dsNorm(dsSub(xDes, dsMul(yDes, dsDot(xDes, yDes))));
  const zDes = dsNorm(dsCross(xDes, yDes));
  const rC0 = [xDes[0]*xRest[0]+yDes[0]*yRest[0]+zDes[0]*zRest[0], xDes[1]*xRest[0]+yDes[1]*yRest[0]+zDes[1]*zRest[0], xDes[2]*xRest[0]+yDes[2]*yRest[0]+zDes[2]*zRest[0]];
  const rC1 = [xDes[0]*xRest[1]+yDes[0]*yRest[1]+zDes[0]*zRest[1], xDes[1]*xRest[1]+yDes[1]*yRest[1]+zDes[1]*zRest[1], xDes[2]*xRest[1]+yDes[2]*yRest[1]+zDes[2]*zRest[1]];
  const rC2 = [xDes[0]*xRest[2]+yDes[0]*yRest[2]+zDes[0]*zRest[2], xDes[1]*xRest[2]+yDes[1]*yRest[2]+zDes[1]*zRest[2], xDes[2]*xRest[2]+yDes[2]*yRest[2]+zDes[2]*zRest[2]];
  return { upperEuler: dsBasisToEulerXYZDeg(rC0, rC1, rC2), lowerEuler: [bendSign * betaDeg, 0, 0] };
}

// Lazy precomputation of exact CT rest-pose CMC/MCP/PIP/DIP pivots for all 38 hand bones (F & M)!
function getHandRigPivots(m) {
  if (!m || m.key !== "FullSkeleton206") return null;
  if (m.handRigPivots) return m.handRigPivots;
  const byName = new Map();
  for (const pt of (m.parts || [])) byName.set(pt.name, pt);
  const centroid = (arr, pt) => {
    if (!pt || pt.vCount === 0) return [0, 0, 0];
    let sx = 0, sy = 0, sz = 0;
    for (let i = pt.vStart; i < pt.vStart + pt.vCount; ++i) {
      sx += arr[i*3]; sy += arr[i*3+1]; sz += arr[i*3+2];
    }
    return [sx/pt.vCount, sy/pt.vCount, sz/pt.vCount];
  };
  const extremal = (arr, pt, dir) => {
    if (!pt || pt.vCount === 0) return [0, 0, 0];
    let pmin = 1e9, pmax = -1e9;
    for (let i = pt.vStart; i < pt.vStart + pt.vCount; ++i) {
      const pr = arr[i*3]*dir[0] + arr[i*3+1]*dir[1] + arr[i*3+2]*dir[2];
      if (pr < pmin) pmin = pr;
      if (pr > pmax) pmax = pr;
    }
    const thr = pmax - 0.14 * Math.max(0.002, pmax - pmin);
    let sx = 0, sy = 0, sz = 0, cnt = 0;
    for (let i = pt.vStart; i < pt.vStart + pt.vCount; ++i) {
      const x = arr[i*3], y = arr[i*3+1], z = arr[i*3+2];
      if (x*dir[0] + y*dir[1] + z*dir[2] >= thr) { sx += x; sy += y; sz += z; ++cnt; }
    }
    return cnt > 0 ? [sx/cnt, sy/cnt, sz/cnt] : centroid(arr, pt);
  };
  const shared = (arr, pA, pB) => {
    const ca = centroid(arr, pA), cb = centroid(arr, pB);
    const dir = dsNorm(dsSub(cb, ca));
    return dsMul(dsAdd(extremal(arr, pA, dir), extremal(arr, pB, dsMul(dir, -1))), 0.5);
  };
  const samplePts = (arr, pt, maxN = 28) => {
    if (!pt || pt.vCount === 0) return [];
    const stride = Math.max(1, Math.floor(pt.vCount / maxN));
    const pts = [];
    for (let i = pt.vStart; i < pt.vStart + pt.vCount; i += stride) {
      pts.push([arr[i*3], arr[i*3+1], arr[i*3+2]]);
    }
    return pts;
  };
  const buildForArr = (arr) => {
    const sides = [];
    for (let side = 0; side < 2; ++side) {
      const suf = side === 0 ? "_L" : "_R";
      const fingers = [];
      for (let f = 0; f < 4; ++f) {
        const dig = String(2 + f);
        const meta = byName.get(`HandMeta${dig}${suf}`);
        const prox = byName.get(`HandProxP${dig}${suf}`);
        const mid  = byName.get(`HandMidP${dig}${suf}`);
        const dist = byName.get(`HandDistP${dig}${suf}`);
        if (!meta || !prox) { fingers.push(null); continue; }
        const pMcp = shared(arr, meta, prox);
        const pPip = mid ? shared(arr, prox, mid) : extremal(arr, prox, [0, -1, 0]);
        const pDip = (mid && dist) ? shared(arr, mid, dist) : pPip;
        fingers.push({
          proxName: prox.name, midName: mid ? mid.name : null, distName: dist ? dist.name : null,
          pMcp, pPip, pDip,
          ptsProx: samplePts(arr, prox, 26),
          ptsMid: mid ? samplePts(arr, mid, 22) : [],
          ptsDist: dist ? samplePts(arr, dist, 18) : [],
        });
      }
      const tm = byName.get(`HandMeta1${suf}`), tp = byName.get(`HandProxP1${suf}`), td = byName.get(`HandDistP1${suf}`);
      const tSes = byName.get(`HandThumbSesamoids${suf}`);
      let thumb = null;
      if (tm && tp) {
        thumb = {
          metaName: tm.name, proxName: tp.name, distName: td ? td.name : null, sesName: tSes ? tSes.name : null,
          pCmc: extremal(arr, tm, [0, 1, 0]),
          pTmcp: shared(arr, tm, tp),
          pTip: td ? shared(arr, tp, td) : extremal(arr, tp, [0, -1, 0]),
          ptsMeta: samplePts(arr, tm, 26),
          ptsProx: samplePts(arr, tp, 24),
          ptsDist: td ? samplePts(arr, td, 18) : [],
        };
      }
      sides.push({ fingers, thumb });
    }
    return sides;
  };
  m.handRigPivots = { F: buildForArr(m.posF), M: buildForArr(m.posM) };
  return m.handRigPivots;
}

// Exact Zero-Penetration 38-Bone 5-Finger Tangent-Wrap + Kapandji Radius Pronation GPU Skinning (60 FPS, 1:1 C++26!)
function buildDriveSimFingerMats(m, sexMorph, handMatL, handMatR, hdL, hdR, primL, primR, floorSnapY, radMatL = null, radMatR = null) {
  const hr = getHandRigPivots(m);
  if (!hr) return null;
  const out = new Map();
  if (radMatL) out.set("Radius_L", radMatL);
  if (radMatR) out.set("Radius_R", radMatR);
  const tS = dsClamp(sexMorph, 0, 1);
  const lp = (a, b) => dsLerp(a, b, tS);
  const rotPt = (p, piv, axU, rad) => dsAdd(piv, dsRotVecAxis(dsSub(p, piv), axU, rad));
  const primSdfLoc = (pl, pt, includeSec = false) => {
    if (!pl) return 1.0;
    const dx = pt[0]-pl.c[0], dy = pt[1]-pl.c[1], dz = pt[2]-pl.c[2];
    let dMain = 1.0;
    if (pl.kind === "sphere") {
      dMain = Math.hypot(dx, dy, dz) - pl.r;
    } else {
      const dot = dx*pl.a[0] + dy*pl.a[1] + dz*pl.a[2];
      const px = dx - pl.a[0]*dot, py = dy - pl.a[1]*dot, pz = dz - pl.a[2]*dot;
      const radL = Math.hypot(px, py, pz);
      if (pl.kind === "torus") {
        const qx = radL - (pl.majorR || 0.175);
        dMain = Math.hypot(qx, dot) - pl.r;
      } else {
        dMain = radL - pl.r;
      }
    }
    if (includeSec && pl.hasSec && pl.secA && pl.secB) {
      const abx = pl.secB[0] - pl.secA[0], aby = pl.secB[1] - pl.secA[1], abz = pl.secB[2] - pl.secA[2];
      const ab2 = abx*abx + aby*aby + abz*abz;
      const t = ab2 > 1e-8 ? dsClamp(((pt[0]-pl.secA[0])*abx + (pt[1]-pl.secA[1])*aby + (pt[2]-pl.secA[2])*abz) / ab2, 0, 1) : 0;
      const qx = pt[0] - (pl.secA[0] + abx*t), qy = pt[1] - (pl.secA[1] + aby*t), qz = pt[2] - (pl.secA[2] + abz*t);
      const dSec = Math.hypot(qx, qy, qz) - (pl.secR || 0.0052);
      return Math.min(dMain, dSec);
    }
    return dMain;
  };
  const corePtOnPrimLoc = (pl, pt) => {
    if (!pl || pl.kind === "sphere") return pl ? pl.c : pt;
    const dx = pt[0]-pl.c[0], dy = pt[1]-pl.c[1], dz = pt[2]-pl.c[2];
    const dot = dx*pl.a[0] + dy*pl.a[1] + dz*pl.a[2];
    const px = dx - pl.a[0]*dot, py = dy - pl.a[1]*dot, pz = dz - pl.a[2]*dot;
    if (pl.kind === "torus") {
      const pr = dsNorm([px, py, pz]);
      const mr = pl.majorR || 0.175;
      return [pl.c[0] + pr[0]*mr, pl.c[1] + pr[1]*mr, pl.c[2] + pr[2]*mr];
    }
    return [pl.c[0] + pl.a[0]*dot, pl.c[1] + pl.a[1]*dot, pl.c[2] + pl.a[2]*dot];
  };
  const ptsMinSdf = (ptsF, ptsM, pl, preMat, piv, axU, deg, skipBase = false, includeSec = false) => {
    if (!pl || !ptsF || ptsF.length === 0) return 1.0;
    const rad = -deg * DEG2RAD;
    const useRot = Math.abs(rad) > 1e-5;
    let mn = 1e9, anyFar = false;
    const n = Math.min(ptsF.length, ptsM.length);
    for (let i = 0; i < n; ++i) {
      const pf = ptsF[i], pm = ptsM[i];
      let p = [pf[0]+(pm[0]-pf[0])*tS, pf[1]+(pm[1]-pf[1])*tS, pf[2]+(pm[2]-pf[2])*tS];
      if (preMat) p = transformPt(preMat, p);
      if (skipBase && Math.hypot(p[0]-piv[0], p[1]-piv[1], p[2]-piv[2]) < 0.0075) continue;
      anyFar = true;
      if (useRot) p = rotPt(p, piv, axU, rad);
      const s = primSdfLoc(pl, p, includeSec);
      if (s < mn) mn = s;
    }
    if (!anyFar) {
      for (let i = 0; i < n; ++i) {
        const pf = ptsF[i], pm = ptsM[i];
        let p = [pf[0]+(pm[0]-pf[0])*tS, pf[1]+(pm[1]-pf[1])*tS, pf[2]+(pm[2]-pf[2])*tS];
        if (preMat) p = transformPt(preMat, p);
        if (useRot) p = rotPt(p, piv, axU, rad);
        const s = primSdfLoc(pl, p, includeSec);
        if (s < mn) mn = s;
      }
    }
    return mn;
  };
  const solveContactCurlDeg = (ptsF, ptsM, pl, preMat, piv, axU, degMin, degGoal, backoffMin = -35, skipBase = false, includeSec = false, stopAtClosest = false) => {
    if (!pl || !ptsF || ptsF.length === 0) return degGoal;
    const kClear = 0.0011;
    let lo = degMin;
    if (ptsMinSdf(ptsF, ptsM, pl, preMat, piv, axU, lo, skipBase, includeSec) < kClear) {
      let bestA = lo, bestS = ptsMinSdf(ptsF, ptsM, pl, preMat, piv, axU, lo, skipBase, includeSec);
      for (let a = degMin; a >= backoffMin; a -= 2.5) {
        const s = ptsMinSdf(ptsF, ptsM, pl, preMat, piv, axU, a, skipBase, includeSec);
        if (s > bestS) { bestS = s; bestA = a; }
        if (s >= kClear) { lo = a; break; }
      }
      if (ptsMinSdf(ptsF, ptsM, pl, preMat, piv, axU, lo, skipBase, includeSec) < kClear) lo = bestA;
    }
    if (degGoal <= lo) return lo;
    let prevA = lo, bestCloseA = lo, bestCloseS = ptsMinSdf(ptsF, ptsM, pl, preMat, piv, axU, lo, skipBase, includeSec);
    let hit = false, hitA = degGoal;
    for (let a = lo + 2.5; a <= degGoal + 0.01; a += 2.5) {
      const ca = Math.min(a, degGoal);
      const s = ptsMinSdf(ptsF, ptsM, pl, preMat, piv, axU, ca, skipBase, includeSec);
      if (s < kClear) { hit = true; hitA = ca; break; }
      if (s < bestCloseS) { bestCloseS = s; bestCloseA = ca; }
      prevA = ca;
    }
    if (!hit) return stopAtClosest ? bestCloseA : degGoal;
    let a0 = prevA, a1 = hitA;
    for (let it = 0; it < 8; ++it) {
      const mid = 0.5 * (a0 + a1);
      if (ptsMinSdf(ptsF, ptsM, pl, preMat, piv, axU, mid, skipBase, includeSec) >= kClear) a0 = mid; else a1 = mid;
    }
    return a0;
  };

  for (let side = 0; side < 2; ++side) {
    const sgn = side === 0 ? 1.0 : -1.0;
    const mHand = side === 0 ? handMatL : handMatR;
    const hd = side === 0 ? hdL : hdR;
    const prW = side === 0 ? primL : primR;
    const sF = hr.F[side], sM = hr.M[side];
    const rb = dsHandRestBasis(sgn);
    const hx = rb.c0, hz = rb.c2;

    // Transform posed grip primitive (Torus / Cylinder / Sphere + optional Lever Capsule) into local hand coordinates!
    const pl = prW ? {
      kind: prW.kind, r: prW.r, majorR: prW.majorR || 0.0,
      c: dsInvRigidPt(mHand, [prW.c[0], prW.c[1] + floorSnapY, prW.c[2]]),
      a: dsNorm(dsInvRigidDir(mHand, prW.a || [0, 1, 0])),
      hasSec: !!prW.hasSec,
      secA: prW.hasSec ? dsInvRigidPt(mHand, [prW.secA[0], prW.secA[1] + floorSnapY, prW.secA[2]]) : null,
      secB: prW.hasSec ? dsInvRigidPt(mHand, [prW.secB[0], prW.secB[1] + floorSnapY, prW.secB[2]]) : null,
      secR: prW.secR || 0.0052,
    } : null;

    const closure = dsClamp(hd.closure ?? 0.92, 0, 1);
    const isLever = hd.kind === "lever_pull";
    const isPaddle = hd.kind === "paddle_pull";
    const isStalk = hd.kind === "stalk_flick";
    const gripC = (isLever || isPaddle || isStalk) ? 1.0 : closure;

    // 1. Fingers 2..5: Exact Per-Phalanx Closest-Approach Contact Sweep (v56 1:1 C++26!)
    for (let f = 0; f < 4; ++f) {
      const fgF = sF.fingers[f], fgM = sM.fingers[f];
      if (!fgF || !fgM) continue;
      const pMcp = lp(fgF.pMcp, fgM.pMcp);
      const pPip0 = lp(fgF.pPip, fgM.pPip);
      const pDip0 = lp(fgF.pDip, fgM.pDip);
      const fd = hd.fingers[f];
      const maxSplay = (pl && pl.kind === "sphere") ? 3.5 : 1.5;
      const splayRad = sgn * dsClamp(fd[3], -maxSplay, maxSplay) * DEG2RAD;
      const mSplay = dsMat4RotAround(pMcp, hz, splayRad);
      const curHx = dsNorm(dsRotVecAxis(hx, hz, splayRad));

      const leverFinger = isLever && (f === 0 || f === 1);
      const extSec = (isPaddle && (f === 1 || f === 2)) || (isStalk && (f === 0 || f === 1));
      const isSph = (pl && pl.kind === "sphere");

      if (leverFinger && pl && pl.hasSec) {
        const mcpDeg = solveContactCurlDeg(fgF.ptsProx, fgM.ptsProx, pl, mSplay, pMcp, curHx, -8, 44.0 + 8.0 * closure, -14, true, true, false);
        const mProx = mat4Mul(dsMat4RotAround(pMcp, curHx, -mcpDeg * DEG2RAD), mSplay);
        out.set(fgF.proxName, mat4Mul(mHand, mProx));
        if (fgF.midName) {
          const pPipW = transformPt(mProx, pPip0);
          const pipDeg = solveContactCurlDeg(fgF.ptsMid, fgM.ptsMid, pl, mProx, pPipW, curHx, 0, 94.0, -10, false, true, true);
          const mMid = mat4Mul(dsMat4RotAround(pPipW, curHx, -pipDeg * DEG2RAD), mProx);
          out.set(fgF.midName, mat4Mul(mHand, mMid));
          if (fgF.distName) {
            const pDipW = transformPt(mMid, pDip0);
            const dipDeg = solveContactCurlDeg(fgF.ptsDist, fgM.ptsDist, pl, mMid, pDipW, curHx, 0, 82.0, -8, false, true, true);
            const mDist = mat4Mul(dsMat4RotAround(pDipW, curHx, -dipDeg * DEG2RAD), mMid);
            out.set(fgF.distName, mat4Mul(mHand, mDist));
          }
        }
      } else {
        const mcpGoal = extSec ? fd[0] : (isSph ? (62.0 * gripC) : (88.0 * gripC));
        const pipGoal = extSec ? fd[1] : (isSph ? (74.0 * gripC) : (106.0 * gripC));
        const dipGoal = extSec ? fd[2] : (isSph ? (52.0 * gripC) : (82.0 * gripC));
        const closeGuard = !extSec;

        const useSec = !!(pl && pl.hasSec);
        let mcpDeg = solveContactCurlDeg(fgF.ptsProx, fgM.ptsProx, pl, mSplay, pMcp, curHx, -4, mcpGoal, -16, true, useSec, closeGuard);
        if (pl && fgF.midName) {
          const pPipPre = transformPt(mSplay, pPip0);
          while (mcpDeg > -16 && primSdfLoc(pl, rotPt(pPipPre, pMcp, curHx, -mcpDeg * DEG2RAD), useSec) < 0.0055) {
            mcpDeg -= 2.0;
          }
        }
        const mProx = mat4Mul(dsMat4RotAround(pMcp, curHx, -mcpDeg * DEG2RAD), mSplay);
        out.set(fgF.proxName, mat4Mul(mHand, mProx));

        if (fgF.midName) {
          const pPipW = transformPt(mProx, pPip0);
          let pipDeg = solveContactCurlDeg(fgF.ptsMid, fgM.ptsMid, pl, mProx, pPipW, curHx, 0, pipGoal, -24, false, useSec, closeGuard);
          if (pl && fgF.distName) {
            const pDipPre = transformPt(mProx, pDip0);
            while (pipDeg > -24 && primSdfLoc(pl, rotPt(pDipPre, pPipW, curHx, -pipDeg * DEG2RAD), useSec) < 0.0068) {
              pipDeg -= 2.0;
            }
          }
          const mMid = mat4Mul(dsMat4RotAround(pPipW, curHx, -pipDeg * DEG2RAD), mProx);
          out.set(fgF.midName, mat4Mul(mHand, mMid));
          if (fgF.distName) {
            const pDipW = transformPt(mMid, pDip0);
            const dipDeg = solveContactCurlDeg(fgF.ptsDist, fgM.ptsDist, pl, mMid, pDipW, curHx, 0, dipGoal, -36, false, useSec, closeGuard);
            const mDist = mat4Mul(dsMat4RotAround(pDipW, curHx, -dipDeg * DEG2RAD), mMid);
            out.set(fgF.distName, mat4Mul(mHand, mDist));
          }
        }
      }
    }

    // 2. Opposable Thumb (`HandMeta1 -> HandProxP1 -> HandDistP1`): CMC web-opening + core-targeted closing IK!
    const thF = sF.thumb, thM = sM.thumb;
    if (thF && thM) {
      const pCmc  = lp(thF.pCmc,  thM.pCmc);
      const pTmcp0 = lp(thF.pTmcp, thM.pTmcp);
      const pTip0  = lp(thF.pTip,  thM.pTip);
      let abdDeg = (pl && pl.kind === "sphere") ? 24.0 : 28.0;
      if (pl) {
        for (let a = 18.0; a <= 56.0; a += 2.0) {
          if (ptsMinSdf(thF.ptsMeta, thM.ptsMeta, pl, null, pCmc, hx, a) >= 0.0012 &&
              primSdfLoc(pl, rotPt(pTmcp0, pCmc, hx, -a * DEG2RAD)) >= 0.0072) {
            abdDeg = a; break;
          }
          abdDeg = a;
        }
      }
      const mAbd = dsMat4RotAround(pCmc, hx, -abdDeg * DEG2RAD);
      const tHz = dsNorm(dsRotVecAxis(hz, hx, -abdDeg * DEG2RAD));
      const cmcOppAx = dsMul(tHz, sgn);
      const pTmcpAbd = transformPt(mAbd, pTmcp0);
      let oppDeg = 0.0;
      if (pl) {
        const oppMax = 36.0 * gripC;
        let bestS = primSdfLoc(pl, pTmcpAbd);
        for (let a = 0.0; a <= oppMax + 0.01; a += 2.0) {
          const ms = ptsMinSdf(thF.ptsMeta, thM.ptsMeta, pl, mAbd, pCmc, cmcOppAx, a);
          const ps = primSdfLoc(pl, rotPt(pTmcpAbd, pCmc, cmcOppAx, -a * DEG2RAD));
          if (ms < 0.0012 || ps < 0.0068) break;
          if (ps <= bestS + 0.0005) { bestS = ps; oppDeg = a; }
        }
      }
      const mTmeta = mat4Mul(dsMat4RotAround(pCmc, cmcOppAx, -oppDeg * DEG2RAD), mAbd);
      const tHx = dsNorm(dsRotVecAxis(hx, cmcOppAx, -oppDeg * DEG2RAD));

      const thumbClosingAxis = (piv, endPt) => {
        const fallback = dsNorm(dsAdd(dsMul(tHx, -0.35), dsMul(tHz, sgn * 0.94)));
        if (!pl) return fallback;
        const vB = dsNorm(dsSub(endPt, piv));
        const core = corePtOnPrimLoc(pl, endPt);
        const vTo = dsNorm(dsSub(core, piv));
        const cr = dsCross(vTo, vB);
        let ax = dsLen(cr) > 0.12 ? dsNorm(cr) : fallback;
        const d0 = dsLen(dsSub(endPt, core));
        const d1 = dsLen(dsSub(rotPt(endPt, piv, ax, -4.0 * DEG2RAD), core));
        if (d1 > d0) ax = dsMul(ax, -1.0);
        return ax;
      };

      const pTmcp1 = transformPt(mTmeta, pTmcp0);
      const pTipPre = transformPt(mTmeta, pTip0);
      const axTmcp = thumbClosingAxis(pTmcp1, pTipPre);
      const tmcpGoal = (pl && pl.kind === "sphere") ? (58.0 * gripC) : (74.0 * gripC);
      const tmcpBack = (pl && pl.kind === "sphere") ? -22 : -45;
      let tmcpDeg = solveContactCurlDeg(thF.ptsProx, thM.ptsProx, pl, mTmeta, pTmcp1, axTmcp, 0, tmcpGoal, tmcpBack, false, false, true);
      if (pl) {
        while (tmcpDeg > tmcpBack && primSdfLoc(pl, rotPt(pTipPre, pTmcp1, axTmcp, -tmcpDeg * DEG2RAD)) < 0.0048) {
          tmcpDeg -= 2.0;
        }
      }
      const mTprox = mat4Mul(dsMat4RotAround(pTmcp1, axTmcp, -tmcpDeg * DEG2RAD), mTmeta);

      const wMeta = mat4Mul(mHand, mTmeta);
      out.set(thF.metaName, wMeta);
      if (thF.sesName) out.set(thF.sesName, wMeta);
      out.set(thF.proxName, mat4Mul(mHand, mTprox));
      if (thF.distName) {
        const pTip1 = transformPt(mTprox, pTip0);
        let tipDir = dsNorm(dsSub(pTip1, pTmcp1));
        const tipEnd = dsAdd(pTip1, dsMul(tipDir, 0.024));
        const axTip = thumbClosingAxis(pTip1, tipEnd);
        const tipGoal = (pl && pl.kind === "sphere") ? (58.0 * gripC) : (82.0 * gripC);
        const tipDeg = solveContactCurlDeg(thF.ptsDist, thM.ptsDist, pl, mTprox, pTip1, axTip, 0, tipGoal, -55, false, false, true);
        const mTdist = mat4Mul(dsMat4RotAround(pTip1, axTip, -tipDeg * DEG2RAD), mTprox);
        out.set(thF.distName, mat4Mul(mHand, mTdist));
      }
    }
  }
  return out;
}

// Reusable Dynamic WebGL2 VAO for Live 3D Cockpit Hardware (Wheel, Yoke, Handlebars, Levers, Shifter, 2/3 Pedals)
const cockpitGpu = { vao: null, vbPos: null, vbNorm: null, vbMat: null, vbAo: null, vbJid: null, ibo: null, numIndices: 0 };
function ensureCockpitGpu() {
  if (cockpitGpu.vao) return cockpitGpu;
  const vao = gl.createVertexArray();
  gl.bindVertexArray(vao);
  const mk = () => gl.createBuffer();
  cockpitGpu.vbPos = mk(); cockpitGpu.vbNorm = mk();
  cockpitGpu.vbMat = mk(); cockpitGpu.vbAo = mk(); cockpitGpu.vbJid = mk();
  cockpitGpu.ibo = mk();
  const bindAttr = (locIdx, buf, sz) => {
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.enableVertexAttribArray(locIdx);
    gl.vertexAttribPointer(locIdx, sz, gl.FLOAT, false, 0, 0);
  };
  // Bind same pos/norm buffers to F/M/Age attribute slots so mix(aPosF, aPosM, uSex) === pos identically!
  bindAttr(0, cockpitGpu.vbPos, 3);  bindAttr(1, cockpitGpu.vbNorm, 3);
  bindAttr(2, cockpitGpu.vbPos, 3);  bindAttr(3, cockpitGpu.vbNorm, 3);
  bindAttr(4, cockpitGpu.vbPos, 3);
  bindAttr(5, cockpitGpu.vbMat, 1);  bindAttr(6, cockpitGpu.vbAo, 1);  bindAttr(7, cockpitGpu.vbJid, 1);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, cockpitGpu.ibo);
  gl.bindVertexArray(null);
  cockpitGpu.vao = vao;
  return cockpitGpu;
}

function updateDriveSimCockpitGpu(meta) {
  if (!meta || !state.driveShowProps) { cockpitGpu.numIndices = 0; return; }
  ensureCockpitGpu();
  const pos = [], norm = [], mat = [], ao = [], jid = [], idx = [];
  const addV = (p, n, mk, a = 0.90) => {
    const id = pos.length / 3;
    pos.push(p[0], p[1], p[2]);
    norm.push(n[0], n[1], n[2]);
    mat.push(mk); ao.push(a); jid.push(0);
    return id;
  };
  const addTriOut = (a, b, c, refN) => {
    const ux = pos[b*3]-pos[a*3], uy = pos[b*3+1]-pos[a*3+1], uz = pos[b*3+2]-pos[a*3+2];
    const vx = pos[c*3]-pos[a*3], vy = pos[c*3+1]-pos[a*3+1], vz = pos[c*3+2]-pos[a*3+2];
    const cx = uy*vz - uz*vy, cy = uz*vx - ux*vz, cz = ux*vy - uy*vx;
    if (cx*refN[0] + cy*refN[1] + cz*refN[2] >= 0) idx.push(a, b, c);
    else idx.push(a, c, b);
  };
  const addTube = (a, b, r0, r1, mk, segs = 12) => {
    const d = dsSub(b, a), l = dsLen(d);
    if (l < 1e-4) return;
    const tang = dsMul(d, 1 / l);
    const ref = Math.abs(tang[1]) < 0.85 ? [0, 1, 0] : [1, 0, 0];
    const u = dsNorm(dsCross(tang, ref)), v = dsNorm(dsCross(tang, u));
    const base = pos.length / 3;
    for (let ring = 0; ring < 2; ++ring) {
      const ctr = ring === 0 ? a : b, r = ring === 0 ? r0 : r1;
      for (let i = 0; i < segs; ++i) {
        const ang = (2 * Math.PI * i) / segs;
        const n = dsAdd(dsMul(u, Math.cos(ang)), dsMul(v, Math.sin(ang)));
        addV(dsAdd(ctr, dsMul(n, r)), n, mk, 0.90);
      }
    }
    for (let i = 0; i < segs; ++i) {
      const j = (i + 1) % segs;
      const i0 = base+i, i1 = base+j, i2 = base+segs+i, i3 = base+segs+j;
      const rn = [norm[i0*3], norm[i0*3+1], norm[i0*3+2]];
      addTriOut(i0, i1, i2, rn); addTriOut(i1, i3, i2, rn);
    }
    const nt = dsMul(tang, -1);
    const c0 = addV(a, nt, mk, 0.86), c1 = addV(b, tang, mk, 0.86);
    for (let i = 0; i < segs; ++i) {
      const j = (i + 1) % segs;
      addTriOut(c0, base+j, base+i, nt);
      addTriOut(c1, base+segs+i, base+segs+j, tang);
    }
  };
  const addSphere = (ctr, rad, mk) => {
    const lat = 8, lon = 12, base = pos.length / 3;
    for (let la = 0; la <= lat; ++la) {
      const phi = -0.5*Math.PI + Math.PI * la / lat;
      const cp = Math.cos(phi), sp = Math.sin(phi);
      for (let lo = 0; lo < lon; ++lo) {
        const th = 2*Math.PI * lo / lon;
        const n = [cp*Math.cos(th), sp, cp*Math.sin(th)];
        addV(dsAdd(ctr, dsMul(n, rad)), n, mk, 0.92);
      }
    }
    for (let la = 0; la < lat; ++la) for (let lo = 0; lo < lon; ++lo) {
      const ln = (lo + 1) % lon;
      const i0 = base+la*lon+lo, i1 = base+la*lon+ln, i2 = base+(la+1)*lon+lo, i3 = base+(la+1)*lon+ln;
      const rn = [norm[i0*3]+norm[i2*3], norm[i0*3+1]+norm[i2*3+1], norm[i0*3+2]+norm[i2*3+2]];
      addTriOut(i0, i2, i1, rn); addTriOut(i1, i2, i3, rn);
    }
  };
  const addTorus = (hub, wR, wU, wAx, R, r, mk) => {
    const maj = 36, min = 12, base = pos.length / 3;
    for (let i = 0; i < maj; ++i) {
      const th = 2*Math.PI * i / maj;
      const radD = dsAdd(dsMul(wR, Math.cos(th)), dsMul(wU, Math.sin(th)));
      const rc = dsAdd(hub, dsMul(radD, R));
      for (let j = 0; j < min; ++j) {
        const ph = 2*Math.PI * j / min;
        const n = dsAdd(dsMul(radD, Math.cos(ph)), dsMul(wAx, Math.sin(ph)));
        addV(dsAdd(rc, dsMul(n, r)), n, mk, 0.90);
      }
    }
    for (let i = 0; i < maj; ++i) {
      const inx = (i + 1) % maj;
      for (let j = 0; j < min; ++j) {
        const jnx = (j + 1) % min;
        const i0 = base+i*min+j, i1 = base+inx*min+j, i2 = base+i*min+jnx, i3 = base+inx*min+jnx;
        const rn = [norm[i0*3], norm[i0*3+1], norm[i0*3+2]];
        addTriOut(i0, i1, i2, rn); addTriOut(i1, i3, i2, rn);
      }
    }
  };
  const addBox = (ctr, ax, ay, az, hx, hy, hz, mk) => {
    const c = [
      dsSub(dsSub(dsSub(ctr, dsMul(ax, hx)), dsMul(ay, hy)), dsMul(az, hz)),
      dsSub(dsSub(dsAdd(ctr, dsMul(ax, hx)), dsMul(ay, hy)), dsMul(az, hz)),
      dsSub(dsAdd(dsAdd(ctr, dsMul(ax, hx)), dsMul(ay, hy)), dsMul(az, hz)),
      dsSub(dsAdd(dsSub(ctr, dsMul(ax, hx)), dsMul(ay, hy)), dsMul(az, hz)),
      dsAdd(dsSub(dsSub(ctr, dsMul(ax, hx)), dsMul(ay, hy)), dsMul(az, hz)),
      dsAdd(dsSub(dsAdd(ctr, dsMul(ax, hx)), dsMul(ay, hy)), dsMul(az, hz)),
      dsAdd(dsAdd(dsAdd(ctr, dsMul(ax, hx)), dsMul(ay, hy)), dsMul(az, hz)),
      dsAdd(dsAdd(dsSub(ctr, dsMul(ax, hx)), dsMul(ay, hy)), dsMul(az, hz)),
    ];
    const faces = [[4,5,6,7],[1,0,3,2],[5,1,2,6],[0,4,7,3],[7,6,2,3],[0,1,5,4]];
    const fns = [az, dsMul(az,-1), ax, dsMul(ax,-1), ay, dsMul(ay,-1)];
    for (let f = 0; f < 6; ++f) {
      const b = pos.length / 3;
      for (let k = 0; k < 4; ++k) addV(c[faces[f][k]], fns[f], mk, 0.90);
      addTriOut(b, b+1, b+2, fns[f]); addTriOut(b, b+2, b+3, fns[f]);
    }
  };

  const { cockpit: c, inputs: inp, floorSnapY, pivots } = meta;
  const p0 = pivots[0];
  const MAT_STEEL = 28.0, MAT_BLUE_TI = 29.0;
  const stRad = -dsClamp(inp.steerDeg, -540, 540) * DEG2RAD;

  // 1. Steering Hardware (Circular Wheel with Dished Spokes, F1 Butterfly Yoke, or Sleek Twin-Fork Handlebars)
  if (c.steeringKind === "handlebars") {
    const mb = dsEvalMotorcycleBars(p0, c, inp, floorSnapY);
    const hw = dsClamp(c.handlebarHalfWidthM, 0.22, 0.44);
    const endL = dsAdd(mb.stem, dsMul(mb.barL, hw)), endR = dsAdd(mb.stem, dsMul(mb.barR, hw));
    const inL = dsAdd(mb.stem, dsMul(mb.barL, hw*0.62)), inR = dsAdd(mb.stem, dsMul(mb.barR, hw*0.62));
    const forkLat = dsNorm(dsCross(mb.forkAxis, [0, 0, 1]));
    const lowCrown = dsSub(mb.stem, dsMul(mb.forkAxis, 0.115));
    addTube(dsAdd(mb.stem, dsMul(mb.forkAxis, 0.012)), lowCrown, 0.011, 0.011, MAT_STEEL, 10);
    addTube(dsAdd(mb.stem, dsMul(forkLat, 0.088)), dsSub(mb.stem, dsMul(forkLat, 0.088)), 0.012, 0.012, MAT_BLUE_TI, 10);
    addTube(dsAdd(lowCrown, dsMul(forkLat, 0.088)), dsSub(lowCrown, dsMul(forkLat, 0.088)), 0.011, 0.011, MAT_BLUE_TI, 10);
    addTube(dsAdd(dsAdd(mb.stem, dsMul(forkLat, 0.088)), dsMul(mb.forkAxis, 0.012)), dsSub(dsAdd(mb.stem, dsMul(forkLat, 0.088)), dsMul(mb.forkAxis, 0.28)), 0.0125, 0.0125, MAT_STEEL, 10);
    addTube(dsAdd(dsSub(mb.stem, dsMul(forkLat, 0.088)), dsMul(mb.forkAxis, 0.012)), dsSub(dsSub(mb.stem, dsMul(forkLat, 0.088)), dsMul(mb.forkAxis, 0.28)), 0.0125, 0.0125, MAT_STEEL, 10);
    addTube(mb.stem, inL, 0.010, 0.010, MAT_STEEL, 10);
    addTube(mb.stem, inR, 0.010, 0.010, MAT_STEEL, 10);
    addTube(inL, endL, c.rimTubeRadiusM, c.rimTubeRadiusM, MAT_BLUE_TI, 12);
    addTube(inR, endR, c.rimTubeRadiusM, c.rimTubeRadiusM, MAT_BLUE_TI, 12);
    addSphere(endL, c.rimTubeRadiusM * 0.92, MAT_STEEL);
    addSphere(endR, c.rimTubeRadiusM * 0.92, MAT_STEEL);
    const fwdL = dsNorm(dsCross(mb.barL, [0, 1, 0]));
    const fwdR = dsNorm(dsCross([0, 1, 0], mb.barR));
    const clPiv = dsAdd(dsAdd(inL, dsMul(fwdL, 0.036)), [0, -0.003, 0]);
    const clTip = dsAdd(dsAdd(dsAdd(mb.gripL, dsMul(fwdL, 0.060 - 0.020*inp.clutch01)), dsMul(mb.barL, 0.001)), [0, -0.004, 0]);
    addTube(clPiv, clTip, 0.0050, 0.0042, MAT_STEEL, 8); addSphere(clTip, 0.0056, MAT_STEEL);
    const brPiv = dsAdd(dsAdd(inR, dsMul(fwdR, 0.036)), [0, -0.003, 0]);
    const brTip = dsAdd(dsAdd(dsAdd(mb.gripR, dsMul(fwdR, 0.060 - 0.020*inp.brake01)), dsMul(mb.barR, 0.001)), [0, -0.004, 0]);
    addTube(brPiv, brTip, 0.0050, 0.0042, MAT_STEEL, 8); addSphere(brTip, 0.0056, MAT_STEEL);
  } else {
    const wf = dsEvalWheelFrame(p0, c, floorSnapY);
    const rRot = dsAdd(dsMul(wf.wRight, Math.cos(stRad)), dsMul(wf.wUp, Math.sin(stRad)));
    const uRot = dsAdd(dsMul(wf.wRight, -Math.sin(stRad)), dsMul(wf.wUp, Math.cos(stRad)));
    if (c.steeringKind === "yoke") {
      const R = c.wheelRadiusM, hg = R * 0.62;
      addTube(dsSub(dsAdd(wf.hub, dsMul(rRot, R)), dsMul(uRot, hg)), dsAdd(dsAdd(wf.hub, dsMul(rRot, R)), dsMul(uRot, hg)), c.rimTubeRadiusM, c.rimTubeRadiusM, MAT_BLUE_TI, 12);
      addTube(dsSub(dsSub(wf.hub, dsMul(rRot, R)), dsMul(uRot, hg)), dsAdd(dsSub(wf.hub, dsMul(rRot, R)), dsMul(uRot, hg)), c.rimTubeRadiusM, c.rimTubeRadiusM, MAT_BLUE_TI, 12);
      addTube(dsAdd(dsAdd(wf.hub, dsMul(rRot, R)), dsMul(uRot, hg*0.85)), dsAdd(dsSub(wf.hub, dsMul(rRot, R)), dsMul(uRot, hg*0.85)), 0.011, 0.011, MAT_STEEL, 8);
      addTube(dsSub(dsAdd(wf.hub, dsMul(rRot, R)), dsMul(uRot, hg*0.85)), dsSub(dsSub(wf.hub, dsMul(rRot, R)), dsMul(uRot, hg*0.85)), 0.011, 0.011, MAT_STEEL, 8);
      addBox(dsAdd(wf.hub, dsMul(wf.wAxis, 0.014)), rRot, uRot, wf.wAxis, R*0.56, hg*0.58, 0.012, MAT_STEEL);
      const padL = dsAdd(dsAdd(wf.hub, dsMul(rRot, R*0.72)), dsMul(wf.wAxis, 0.032));
      const padR = dsAdd(dsSub(wf.hub, dsMul(rRot, R*0.72)), dsMul(wf.wAxis, 0.032 - 0.010*inp.shift01));
      addBox(padL, rRot, uRot, wf.wAxis, 0.022, 0.036, 0.004, MAT_BLUE_TI);
      addBox(padR, rRot, uRot, wf.wAxis, 0.022, 0.036, 0.004, MAT_BLUE_TI);
    } else {
      addTorus(wf.hub, wf.wRight, wf.wUp, wf.wAxis, c.wheelRadiusM, c.rimTubeRadiusM, MAT_BLUE_TI);
      const dishHub = dsAdd(wf.hub, dsMul(wf.wAxis, 0.024));
      for (const a of [-0.14, Math.PI + 0.14, -0.5*Math.PI]) {
        const dir = dsAdd(dsMul(wf.wRight, Math.cos(a + stRad)), dsMul(wf.wUp, Math.sin(a + stRad)));
        addTube(dsAdd(dishHub, dsMul(dir, 0.028)), dsAdd(dsAdd(wf.hub, dsMul(dir, c.wheelRadiusM - 0.012)), dsMul(wf.wAxis, 0.006)), 0.011, 0.0085, MAT_STEEL, 10);
      }
      addSphere(dsAdd(wf.hub, dsMul(uRot, c.wheelRadiusM)), c.rimTubeRadiusM * 1.12, MAT_STEEL);
      addSphere(dishHub, 0.036, MAT_STEEL);
      const stalkBase = dsAdd(dishHub, dsMul(wf.wAxis, 0.068));
      const sigAng = dsClamp(inp.signal, -1, 1) * 16.0 * DEG2RAD;
      const sigDir = dsNorm(dsSub(dsAdd(dsMul(wf.wRight, Math.cos(sigAng)), dsMul(wf.wUp, Math.sin(sigAng))), dsMul(wf.wAxis, 0.12)));
      addTube(dsAdd(stalkBase, dsMul(wf.wRight, 0.026)), dsAdd(stalkBase, dsMul(sigDir, c.wheelRadiusM * 0.78)), 0.0055, 0.0075, MAT_STEEL, 8);
      addTube(dsSub(stalkBase, dsMul(wf.wRight, 0.026)), dsSub(dsSub(stalkBase, dsMul(wf.wRight, c.wheelRadiusM * 0.72)), dsMul(wf.wAxis, 0.02)), 0.0055, 0.0075, MAT_STEEL, 8);
    }
    addTube(dsAdd(wf.hub, dsMul(wf.wAxis, 0.038)), dsAdd(wf.hub, dsMul(wf.wAxis, 0.34)), 0.023, 0.027, MAT_STEEL, 10);
  }

  // 2. Shifter Hardware
  if (c.shifterKind === "h_pattern" || c.shifterKind === "bus_tall" || c.shifterKind === "rally_seq") {
    const shX = c.rightHandDrive ? -c.shifterRelPelvis[0] : c.shifterRelPelvis[0];
    const shBase = [p0[0] + shX, p0[1] + c.shifterRelPelvis[1] + floorSnapY - c.shifterStalkLenM, p0[2] + c.shifterRelPelvis[2]];
    const gOff = dsGearGateOffset(inp.gear, c.shifterKind, inp.seqPull);
    const shKnob = [p0[0] + shX + gOff[0], p0[1] + c.shifterRelPelvis[1] + floorSnapY + gOff[1], p0[2] + c.shifterRelPelvis[2] + gOff[2]];
    addTube(shBase, shKnob, 0.009, 0.007, MAT_STEEL, 8);
    if (c.shifterKind === "rally_seq") {
      addTube([shKnob[0], shKnob[1]-0.058, shKnob[2]], [shKnob[0], shKnob[1]+0.058, shKnob[2]], 0.017, 0.017, MAT_BLUE_TI, 12);
    } else {
      addSphere(shKnob, 0.024, MAT_BLUE_TI);
    }
  }

  // 3. Pedal / Motorcycle Footpeg Bank (Exact Parallel-to-Sole `\` Pedal Tilt!)
  const spPed = dsClamp(c.pedalSpacingM, 0.08, 0.28);
  const pyBase = p0[1] + c.pedalsRelPelvis[1] + floorSnapY;
  const pzBase = p0[2] + c.pedalsRelPelvis[2];
  if (c.pedalLayout === "moto_pegs") {
    const pegL = [p0[0] + spPed, pyBase, pzBase], pegR = [p0[0] - spPed, pyBase, pzBase];
    addTube([pegL[0]-0.048, pegL[1], pegL[2]], [pegL[0]+0.052, pegL[1], pegL[2]], 0.010, 0.010, MAT_STEEL, 8);
    addTube([pegR[0]+0.048, pegR[1], pegR[2]], [pegR[0]-0.052, pegR[1], pegR[2]], 0.010, 0.010, MAT_STEEL, 8);
    addTube(pegL, [pegL[0]+0.012, pegL[1]+0.016+0.020*inp.shift01, pegL[2]+0.095], 0.0055, 0.0055, MAT_BLUE_TI, 8);
    addTube(pegR, [pegR[0]-0.012, pegR[1]+0.012-0.022*inp.brake01, pegR[2]+0.095], 0.0055, 0.0055, MAT_BLUE_TI, 8);
  } else {
    const isTwo = c.pedalLayout === "two_pedal";
    const isBus = c.pedalLayout === "bus_floor";
    const addPedal = (px, dep, pw, ph) => {
      const tiltRad = ((isBus ? 40.0 : 36.0) + 16.0 * dep) * DEG2RAD;
      const padUp = [0, Math.cos(tiltRad), Math.sin(tiltRad)];
      const padFw = [0, -Math.sin(tiltRad), Math.cos(tiltRad)];
      const padC = [p0[0] + c.pedalsRelPelvis[0] + px, pyBase - 0.014*dep, pzBase + 0.062*dep];
      const armBack = dsAdd(padC, dsMul(padFw, 0.010));
      const armBend = isBus
        ? dsSub(dsAdd(padC, dsMul(padFw, 0.025)), dsMul(padUp, ph*0.55))
        : dsAdd(dsAdd(padC, dsMul(padFw, 0.055)), [0, 0.09, 0]);
      const piv = isBus ? [padC[0], pyBase - 0.095, pzBase - 0.015] : [padC[0], pyBase + 0.25, pzBase + 0.135];
      addTube(armBack, armBend, 0.0065, 0.0065, MAT_STEEL, 8);
      addTube(armBend, piv,     0.0065, 0.0075, MAT_STEEL, 8);
      addBox(padC, [1, 0, 0], padUp, padFw, pw*0.5, ph*0.5, 0.007, MAT_BLUE_TI);
    };
    if (isTwo) {
      addPedal( spPed*0.65, dsClamp(inp.brake01, 0, 1), 0.088, 0.072);
      addPedal(-spPed*1.10, dsClamp(inp.throttle01, 0, 1), 0.050, 0.125);
    } else {
      addPedal( spPed*1.15, dsClamp(inp.clutch01, 0, 1), isBus ? 0.072 : 0.058, 0.074);
      addPedal(-spPed*0.08, dsClamp(inp.brake01, 0, 1),  isBus ? 0.088 : 0.068, 0.076);
      addPedal(-spPed*1.10, dsClamp(inp.throttle01, 0, 1), 0.050, isBus ? 0.155 : 0.125);
    }
  }

  gl.bindBuffer(gl.ARRAY_BUFFER, cockpitGpu.vbPos);  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(pos),  gl.DYNAMIC_DRAW);
  gl.bindBuffer(gl.ARRAY_BUFFER, cockpitGpu.vbNorm); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(norm), gl.DYNAMIC_DRAW);
  gl.bindBuffer(gl.ARRAY_BUFFER, cockpitGpu.vbMat);  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(mat),  gl.DYNAMIC_DRAW);
  gl.bindBuffer(gl.ARRAY_BUFFER, cockpitGpu.vbAo);   gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(ao),   gl.DYNAMIC_DRAW);
  gl.bindBuffer(gl.ARRAY_BUFFER, cockpitGpu.vbJid);  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(jid),  gl.DYNAMIC_DRAW);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, cockpitGpu.ibo); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint32Array(idx), gl.DYNAMIC_DRAW);
  cockpitGpu.numIndices = idx.length;
}

function tickRealtimeRigPose(dt) {
  const safeDt = (typeof dt === "number" && Number.isFinite(dt)) ? dt : (1.0 / 60.0);
  if (typeof window !== "undefined" && typeof window.bsRealtimeActionTick === "function") {
    window.bsRealtimeActionTick(safeDt);
  }
  if (typeof window !== "undefined" && window.bsHandFingerController && typeof window.bsHandFingerController.tick === "function") {
    window.bsHandFingerController.tick(safeDt);
  }
}

// Forward kinematics for the 20-joint C++26 CT rig with interpolated Sex & Age joint pivots,
// continuous 12-station White & Panjabi spinal distribution, Codman 2:1 scapulo-humeral rhythm,
// parametric DriveSim multi-vehicle IK + 38-bone 5-finger wrapping, and physical floor contact grounding!
function computeJointMatrices(m, sexMorph, ageMorph, tSec) {
  const packed = new Float32Array(NUM_JOINTS * 16);
  const spinePacked = new Float32Array(12 * 16);
  const mats = [];
  const worldPivots = [];
  let spineBounds = [0.95, 1.15, 1.42, 1.56], spineZ = -0.02;
  if (!m.rigged || !m.rig) {
    for (let i = 0; i < NUM_JOINTS; ++i) {
      const id = mat4Id(); mats.push(id); packed.set(id, i * 16); worldPivots.push([0,0,0]);
    }
    for (let s = 0; s < 12; ++s) spinePacked.set(mat4Id(), s * 16);
    return { packed, spinePacked, spineBounds, spineZ, mats, worldPivots };
  }

  const rtActive = (typeof window !== "undefined" && typeof window.bsRealtimeActionActive === "function" && window.bsRealtimeActionActive());
  const aptWorld = (typeof window !== "undefined" && window.bsApartmentWorld && typeof window.bsApartmentWorld.isEnabled === "function" && window.bsApartmentWorld.isEnabled())
    ? window.bsApartmentWorld : null;
  const aptPoseOv = (!rtActive && aptWorld && typeof aptWorld.getPoseOverride === "function")
    ? aptWorld.getPoseOverride() : null;
  const aptOvActive = Boolean(aptPoseOv && aptPoseOv.active);
  const preset = POSE_PRESETS[state.poseName] || POSE_PRESETS.standing;
  const isDriveSim = (!rtActive && !aptOvActive && preset.anim === "drivesim" && m.key === "FullSkeleton206");
  const anim = (!rtActive && !aptOvActive && state.playing) ? preset.anim : "none";
  const effEuler = state.jointEuler.map(e => [e[0], e[1], e[2]]);
  const rtOff = (rtActive && typeof window.bsRealtimeActionRootOffset === "function") ? window.bsRealtimeActionRootOffset() : null;
  let rootTx = rtOff ? rtOff[0] : 0, rootTy = state.rootY, rootTz = rtOff ? rtOff[2] : 0;
  let rootRx = state.rootRot[0], rootRy = state.rootRot[1], rootRz = state.rootRot[2];
  let aptFallbackAirY = 0.0;
  if (aptOvActive) {
    if (Array.isArray(aptPoseOv.rootRot) && aptPoseOv.rootRot.length >= 3) {
      rootRx = aptPoseOv.rootRot[0] || 0; rootRy = aptPoseOv.rootRot[1] || 0; rootRz = aptPoseOv.rootRot[2] || 0;
    }
    const oj = aptPoseOv.jointEuler;
    if (oj) {
      for (const k in oj) {
        const ji = parseInt(k, 10), v = oj[k];
        if (ji >= 0 && ji < NUM_JOINTS && Array.isArray(v) && v.length >= 3) {
          effEuler[ji] = [v[0] || 0, v[1] || 0, v[2] || 0];
        }
      }
    }
    const sy = Number.isFinite(aptPoseOv.seatY) ? aptPoseOv.seatY : 0;
    if (sy > 0.001) {
      const ap = typeof aptWorld.getPhysiologyState === "function" ? aptWorld.getPhysiologyState() : null;
      const seated = ap ? ap.seatedObject : null;
      aptFallbackAirY = (seated === "bed" || seated === "pullup_bar" || seated === "yoga_mat") ? sy : Math.max(0.0, sy - 0.43);
    }
  }

  // Interpolate exact 3D anatomical pivots smoothly with sexMorph & ageMorph!
  const pivots = m.rig.map(j => [
    j.pf[0]*(1-sexMorph) + j.pm[0]*sexMorph + (j.pa[0]-j.pf[0])*ageMorph,
    j.pf[1]*(1-sexMorph) + j.pm[1]*sexMorph + (j.pa[1]-j.pf[1])*ageMorph,
    j.pf[2]*(1-sexMorph) + j.pm[2]*sexMorph + (j.pa[2]-j.pf[2])*ageMorph,
  ]);

  // Subtle physiological breathing on Thorax + Clavicles (damped by rigid Ankylosing Spondylitis!)
  const pathoImp = getPathologyImpact();
  const breathWave = (!rtActive && state.breathing && state.playing) ? (Math.sin(tSec * 1.65) * pathoImp.spinalRom) : 0.0;
  if (!isDriveSim && breathWave !== 0.0) {
    effEuler[2][0] += breathWave * 1.3;
    effEuler[6][2] += breathWave * 1.1;
    effEuler[7][2] -= breathWave * 1.1;
  }

  let driveInputs = null;
  if (isDriveSim) {
    const c = state.driveSpec || (state.driveSpec = makeDriveCockpitPresetJs(state.driveVehicle || "compact"));
    driveInputs = state.driveAutoAnim
      ? evaluateDriveSimAnimInputsJs(state.driveVehicle || c.preset, tSec)
      : { ...state.driveManual };
    const recline = dsClamp(c.backrestReclineDeg, -34, 38);
    const stCl = dsClamp(driveInputs.steerDeg, -540, 540);
    const gazeYaw = dsClamp(stCl * 0.065 + (driveInputs.leanDeg || 0) * 0.55, -22, 22);
    const leanRoll = dsClamp(driveInputs.leanDeg || 0, -28, 28);
    for (let i = 0; i < NUM_JOINTS; ++i) effEuler[i] = [0, 0, 0];
    rootTx = 0; rootTy = 0; rootTz = 0;
    if (recline < 0) {
      const tuck = -recline;
      rootRx = tuck * 0.55; rootRy = 0; rootRz = leanRoll * 0.40;
      effEuler[1] = [ tuck * 0.35, 0, leanRoll * 0.30];
      effEuler[2] = [ tuck * 0.35 + breathWave * 0.7, 0, leanRoll * 0.25];
      effEuler[3] = [-tuck * 0.55, gazeYaw * 0.6, -leanRoll * 0.35];
      effEuler[4] = [-tuck * 0.45, gazeYaw * 0.4, -leanRoll * 0.25];
      effEuler[6] = [-6,  10,  4];
      effEuler[7] = [-6, -10, -4];
    } else {
      const flatB = dsClamp((c.wheelTiltDeg - 32.0) / 30.0, 0, 1);
      rootRx = -recline * 0.44; rootRy = 0; rootRz = 0;
      effEuler[1] = [-recline * 0.24 + 4.0 * flatB, 0, 0];
      effEuler[2] = [ recline * 0.42 + 6.0 * flatB + breathWave * 0.7, 0, 0];
      effEuler[3] = [ recline * 0.22 - 4.0 * flatB, gazeYaw * 0.6, 0];
      effEuler[4] = [ 2.0, gazeYaw * 0.4, 0];
      effEuler[6] = [-4,  8 + 8 * flatB,  2];
      effEuler[7] = [-4, -8 - 8 * flatB, -2];
    }
  } else if (anim === "walk") {
    // Natural adult stride (~0.92 strides/sec = 110 steps/min) using 8-phase clinical Fourier/Catmull curves!
    const uL = (tSec * 0.92) % 1.0;
    const uR = (uL + 0.5) % 1.0;
    const ph = uL * Math.PI * 2.0;
    rootTx += Math.sin(ph) * 0.016;
    rootRx += 4.5 + Math.cos(ph * 2.0) * 1.5;
    rootRy += Math.cos(ph) * 4.8;
    rootRz += -Math.sin(ph) * 3.4;
    effEuler[1][1] += -Math.cos(ph) * 3.2;
    effEuler[2][1] += -Math.cos(ph) * 6.5;
    effEuler[3][1] +=  Math.cos(ph) * 3.2;
    effEuler[14][0] += sampleGaitCurve(GAIT_HIP, uL);
    effEuler[15][0] += sampleGaitCurve(GAIT_HIP, uR);
    effEuler[16][0] += sampleGaitCurve(GAIT_KNEE, uL);
    effEuler[17][0] += sampleGaitCurve(GAIT_KNEE, uR);
    effEuler[18][0] += sampleGaitCurve(GAIT_ANKLE, uL);
    effEuler[19][0] += sampleGaitCurve(GAIT_ANKLE, uR);
    effEuler[8][0]  += sampleGaitCurve(GAIT_ARM, uL);
    effEuler[8][1]  += -14.0;
    effEuler[8][2]  += 4.0;
    effEuler[9][0]  += sampleGaitCurve(GAIT_ARM, uR);
    effEuler[9][1]  += 14.0;
    effEuler[9][2]  += -4.0;
    effEuler[10][0] += sampleGaitCurve(GAIT_ELBOW, uL);
    effEuler[11][0] += sampleGaitCurve(GAIT_ELBOW, uR);
  } else if (anim === "float0g") {
    const b = Math.sin(tSec * 1.1);
    rootTy += b * 0.045;
    rootRx += Math.cos(tSec * 0.7) * 3.0;
    rootRz += Math.sin(tSec * 0.6) * 2.5;
    effEuler[8][0] += b * 4.0;
    effEuler[9][0] -= b * 4.0;
  }

  // Physiological Heavy-Load Muscle Strength / Gravity-Sag Compliance:
  // A human adult deltoid (~54 F / 78 M N*m) & biceps (~48 F / 72 M N*m) CANNOT hold a 35-50 kg bag
  // abducted horizontally out to the side! When payload torque exceeds adult isometric capacity (in 1-G),
  // gravity smoothly pulls the loaded arm down toward a straight vertical / inter-thigh hang!
  state.loadStrengthWarn = "";
  if (!isDriveSim && m.key === "FullSkeleton206" && state.poseName !== "microgravity" && state.loadPreset !== "none" && state.loadMassKg >= 12) {
    const isMale = sexMorph >= 0.5;
    const ageMusc = 1.0 - 0.34 * Math.max(0, Math.min(1, (state.ageYears - 35) / 55));
    const maxDeltoidNm = (isMale ? 78.0 : 54.0) * ageMusc;
    const maxBicepsNm  = (isMale ? 72.0 : 48.0) * ageMusc;
    const armLenM = 0.56 * (state.heightM / 1.72);
    const foreLenM = 0.27 * (state.heightM / 1.72);
    const applyArmSag = (jSh, jEl, sgn, handMassKg) => {
      if (handMassKg < 8) return;
      const wN = handMassKg * 9.80665;
      // Max shoulder abduction/flexion angle physiologically sustainable under `wN`
      const maxSinSh = Math.min(1.0, maxDeltoidNm / Math.max(1.0, wN * armLenM));
      const maxDegSh = Math.asin(maxSinSh) * (180 / Math.PI);
      const curAbdOut = sgn * effEuler[jSh][2];
      if (curAbdOut > maxDegSh) {
        effEuler[jSh][2] = sgn * maxDegSh;
        state.loadStrengthWarn = `Gravity sag (${handMassKg.toFixed(0)} kg > ${maxDeltoidNm.toFixed(0)} N·m deltoid cap)`;
      }
      const curFlexUp = Math.max(0, -effEuler[jSh][0]);
      if (curFlexUp > maxDegSh + 12) {
        effEuler[jSh][0] = -(maxDegSh + 12);
        state.loadStrengthWarn = `Gravity sag (${handMassKg.toFixed(0)} kg > ${maxDeltoidNm.toFixed(0)} N·m deltoid cap)`;
      }
      // Max elbow flexion sustainable against gravity by biceps
      const maxSinEl = Math.min(1.0, maxBicepsNm / Math.max(1.0, wN * foreLenM));
      const maxDegEl = Math.asin(maxSinEl) * (180 / Math.PI);
      const curElFlex = Math.max(0, -effEuler[jEl][0]);
      if (curElFlex > maxDegEl && handMassKg >= 22) {
        effEuler[jEl][0] = -maxDegEl;
        state.loadStrengthWarn = `Gravity sag (${handMassKg.toFixed(0)} kg > ${maxBicepsNm.toFixed(0)} N·m biceps/deltoid cap)`;
      }
    };
    if (state.loadPreset === "r_bag") applyArmSag(9, 11, -1, state.loadMassKg);
    else if (state.loadPreset === "l_bag") applyArmSag(8, 10, 1, state.loadMassKg);
    else if (state.loadPreset === "box2h") {
      applyArmSag(8, 10, 1, state.loadMassKg * 0.5);
      applyArmSag(9, 11, -1, state.loadMassKg * 0.5);
    }
  }

  // Codman / Inman 2:1 Scapulo-Humeral Rhythm (skipped when DriveSim exact cockpit IK controls shoulder chain!)
  if (!isDriveSim && m.key === "FullSkeleton206") {
    const abdL = Math.max(0, effEuler[8][2] - 18.0);
    const flxL = Math.max(0, -effEuler[8][0] - 28.0);
    effEuler[6][2] += Math.min(28.0, abdL * 0.26 + flxL * 0.14);
    effEuler[6][1] += Math.min(14.0, flxL * 0.10);
    const abdR = Math.max(0, -effEuler[9][2] - 18.0);
    const flxR = Math.max(0, -effEuler[9][0] - 28.0);
    effEuler[7][2] -= Math.min(28.0, abdR * 0.26 + flxR * 0.14);
    effEuler[7][1] -= Math.min(14.0, flxR * 0.10);
  }

  const useSpline = (m.key === "FullSkeleton206");
  const pL = pivots[1], pT = pivots[2], pC = pivots[3], pH = pivots[4];
  spineBounds = [pL[1], pT[1], pC[1], pH[1]];
  spineZ = pT[2];

  // 12 continuous anatomical spine station rest pivots: 0=S1/L5, 1..3=Lumbar, 4..8=Thoracic, 9..11=Cervical->C1
  const lerpP = (a, b, t) => [a[0]+(b[0]-a[0])*t, a[1]+(b[1]-a[1])*t, a[2]+(b[2]-a[2])*t];
  const spinePivots = [
    pL,
    lerpP(pL, pT, 1/3), lerpP(pL, pT, 2/3), pT,
    lerpP(pT, pC, 1/5), lerpP(pT, pC, 2/5), lerpP(pT, pC, 3/5), lerpP(pT, pC, 4/5), pC,
    lerpP(pC, pH, 1/3), lerpP(pC, pH, 2/3), pH,
  ];

  // Distribute spinal flex/twist/lateral bend continuously per White & Panjabi clinical segmental ROM!
  const totFlex = effEuler[1][0] + effEuler[2][0];
  const totTwist = effEuler[1][1] + effEuler[2][1];
  const totBend = effEuler[1][2] + effEuler[2][2];
  const neckFlex = effEuler[3][0] + effEuler[4][0];
  const neckTwist = effEuler[3][1] + effEuler[4][1];
  const neckBend = effEuler[3][2] + effEuler[4][2];

  // Segmental weights for stations 1..11 (sum to 1.0 within thoracolumbar 1..8 and cervical 9..11)
  const wFlex  = [0, 0.20, 0.18, 0.16, 0.11, 0.10, 0.09, 0.08, 0.08, 0.34, 0.33, 0.33];
  const wTwist = [0, 0.06, 0.07, 0.07, 0.14, 0.17, 0.18, 0.17, 0.14, 0.24, 0.28, 0.48]; // C1-C2 carries ~48% head turn!
  const wBend  = [0, 0.18, 0.18, 0.16, 0.10, 0.10, 0.10, 0.09, 0.09, 0.34, 0.33, 0.33];

  // Per-station incremental Euler angles including continuous 3D pathological curves (Scoliosis / Osteoporosis / AS)
  const stDeg = Array.from({ length: 12 }, () => [0, 0, 0]);
  for (let k = 1; k <= 8; ++k) {
    stDeg[k][0] = totFlex * wFlex[k];
    stDeg[k][1] = totTwist * wTwist[k];
    stDeg[k][2] = totBend * wBend[k];
  }
  for (let k = 9; k <= 11; ++k) {
    stDeg[k][0] = neckFlex * wFlex[k];
    stDeg[k][1] = neckTwist * wTwist[k];
    stDeg[k][2] = neckBend * wBend[k];
  }
  if (useSpline && pathoImp.activeCount > 0) {
    const sevScol = state.activePathos.has(5) ? state.activePathos.get(5).sev : 0;
    const sevOstp = state.activePathos.has(4) ? state.activePathos.get(4).sev : 0;
    const sevAS   = state.activePathos.has(6) ? state.activePathos.get(6).sev : 0;
    if (sevScol > 0.01) {
      const c = state.activePathos.get(5).cobb || state.pathoCobbDeg;
      const sBend = [0,  0.14, 0.16, 0.12, -0.18, -0.24, -0.22, -0.14, 0.10, 0.12, 0.08, 0.06];
      const sRot  = [0,  0.05, 0.07, 0.06, -0.09, -0.12, -0.11, -0.06, 0.04, 0.04, 0.03, 0.02];
      for (let k = 1; k <= 11; ++k) { stDeg[k][2] += c * sBend[k]; stDeg[k][1] += c * sRot[k]; }
    }
    if (sevOstp > 0.01) {
      const sK = [0, 0.5, 0.5, 1.0, 3.5, 5.5, 5.5, 4.0, 2.0, -3.5, -3.5, -3.0];
      for (let k = 1; k <= 11; ++k) stDeg[k][0] += sK[k] * sevOstp;
    }
    if (sevAS > 0.01) {
      const sA = [0, 3.5, 3.8, 3.8, 3.6, 3.6, 3.4, 3.0, 2.5, 2.2, 2.0, 1.8];
      for (let k = 1; k <= 11; ++k) stDeg[k][0] += sA[k] * sevAS;
    }
  }

  const evalHierarchy = (extraY) => {
    const outM = new Array(NUM_JOINTS);
    const outS = new Array(12);
    // 0: PelvisRoot
    const p0 = pivots[0];
    outM[0] = mat4Mul(
      mat4Trans(p0[0] + rootTx, p0[1] + rootTy + extraY, p0[2] + rootTz),
      mat4Mul(mat4EulerXYZ(rootRx + effEuler[0][0], rootRy + effEuler[0][1], rootRz + effEuler[0][2]),
              mat4Trans(-p0[0], -p0[1], -p0[2]))
    );
    if (useSpline) {
      // Build continuous 12-station spinal forward-kinematic chain bottom-up from PelvisRoot!
      outS[0] = outM[0];
      for (let k = 1; k < 12; ++k) {
        const pk = spinePivots[k];
        const rk = mat4EulerXYZ(stDeg[k][0], stDeg[k][1], stDeg[k][2]);
        const locK = mat4Mul(mat4Trans(pk[0], pk[1], pk[2]), mat4Mul(rk, mat4Trans(-pk[0], -pk[1], -pk[2])));
        outS[k] = mat4Mul(outS[k - 1], locK);
      }
      outM[1] = outS[2];  // Lumbar representative (L3)
      outM[2] = outS[6];  // Mid-thorax representative (T6)
      outM[3] = outS[10]; // Mid-cervical representative (C4)
      outM[4] = outS[11]; // Cranium attached cleanly at C1/Occiput!
    } else {
      for (let k = 0; k < 12; ++k) outS[k] = mat4Id();
    }

    for (let i = 1; i < NUM_JOINTS; ++i) {
      if (useSpline && i >= 1 && i <= 4) continue;
      const j = m.rig[i];
      const p = pivots[i];
      const e = effEuler[i];
      const r = (m.key === "CraniumMandible" && i !== 5) ? mat4Id() : mat4EulerXYZ(e[0], e[1], e[2]);
      const localR = mat4Mul(mat4Trans(p[0], p[1], p[2]), mat4Mul(r, mat4Trans(-p[0], -p[1], -p[2])));
      // Anchor Clavicles/Scapulae (6, 7) to upper-thoracic station outS[7] (T2/T3) so shoulders stay fused to ribcage!
      const parentM = (m.key === "CraniumMandible" || j.parent < 0)
        ? mat4Id()
        : ((useSpline && (i === 6 || i === 7)) ? outS[7] : outM[j.parent]);
      outM[i] = mat4Mul(parentM, localR);
    }
    return { outM, outS };
  };

  let hier = evalHierarchy(0.0);

  // Parametric DriveSim.org 2-Bone Arm/Leg IK + Post-FK Jacobian Refinement (handles ANY wheel, bus, moto, F1, rally!)
  let driveCtx = null;
  if (isDriveSim && driveInputs) {
    const c = state.driveSpec;
    const inp = driveInputs;
    const p0 = pivots[0];
    let gripL, gripR, basisL, basisR, hdL, hdR;
    let primL = null, primR = null;
    let rTubeL = c.rimTubeRadiusM, rTubeR = c.rimTubeRadiusM;
    let sphereL = false, sphereR = false;
    let xover = false;
    const isMoto = c.steeringKind === "handlebars";
    let flatBGlobal = 0.0;
    let motoBarR = [1, 0, 0];
    const stCl = dsClamp(inp.steerDeg, -540, 540);

    if (isMoto) {
      const mb = dsEvalMotorcycleBars(p0, c, inp, 0.0);
      gripL = mb.gripL; gripR = mb.gripR;
      motoBarR = mb.barR;
      const basePalm = dsNorm([0, -0.96, -0.28]);
      basisL = dsBuildHandBasis( 1, dsMul(mb.barL, -1), basePalm);
      basisR = dsBuildHandBasis(-1, dsMul(mb.barR, -1), basePalm);
      const fwdL = dsNorm(dsCross(mb.barL, [0, 1, 0]));
      const fwdR = dsNorm(dsCross([0, 1, 0], mb.barR));
      const clP = dsClamp(inp.clutch01, 0, 1), brP = dsClamp(inp.brake01, 0, 1);
      const hwM = dsClamp(c.handlebarHalfWidthM, 0.22, 0.44);
      const inL = dsAdd(mb.stem, dsMul(mb.barL, hwM * 0.62));
      const inR = dsAdd(mb.stem, dsMul(mb.barR, hwM * 0.62));
      const clPiv = dsAdd(dsAdd(inL, dsMul(fwdL, 0.036)), [0, -0.003, 0]);
      const clTip = dsAdd(dsAdd(dsAdd(gripL, dsMul(fwdL, 0.060 - 0.020 * clP)), dsMul(mb.barL, 0.001)), [0, -0.004, 0]);
      const brPiv = dsAdd(dsAdd(inR, dsMul(fwdR, 0.036)), [0, -0.003, 0]);
      const brTip = dsAdd(dsAdd(dsAdd(gripR, dsMul(fwdR, 0.060 - 0.020 * brP)), dsMul(mb.barR, 0.001)), [0, -0.004, 0]);
      primL = { kind: "cyl", c: gripL, a: mb.barL, r: rTubeL, majorR: 0, hasSec: true, secA: clPiv, secB: clTip, secR: 0.0048 };
      primR = { kind: "cyl", c: gripR, a: mb.barR, r: rTubeR, majorR: 0, hasSec: true, secA: brPiv, secB: brTip, secR: 0.0048 };
      hdL = inp.clutch01 > 0.12 ? evaluateHandGrip20DofJs("lever_pull", inp.clutch01) : evaluateHandGrip20DofJs("handlebar", 0.94);
      hdR = inp.brake01  > 0.12 ? evaluateHandGrip20DofJs("lever_pull", inp.brake01)  : evaluateHandGrip20DofJs("handlebar", 0.94);
    } else {
      const wf = dsEvalWheelFrame(p0, c, 0.0);
      const flatB = dsClamp((c.wheelTiltDeg - 32.0) / 30.0, 0, 1);
      flatBGlobal = flatB;
      const baseL = c.steeringKind === "yoke" ? 0.0 : (10.0 + 26.0 * flatB);
      const baseR = c.steeringKind === "yoke" ? 180.0 : (170.0 - 26.0 * flatB);
      const wrapHand = (rawDeg, restDeg, minOk, maxOk) => {
        if (c.steeringKind === "yoke") return { ang: dsClamp(rawDeg, restDeg - 115, restDeg + 115), lift: 0 };
        if (rawDeg < minOk || rawDeg > maxOk) {
          xover = true;
          const cyc = (Math.max(0, Math.abs(stCl) - 52.0) % 130.0) / 130.0;
          const lift = cyc > 0.65 ? (0.042 * Math.sin(Math.PI * (cyc - 0.65) / 0.35)) : 0;
          return { ang: restDeg + (rawDeg > maxOk ? 32 : -32) * (1 - cyc), lift };
        }
        return { ang: rawDeg, lift: 0 };
      };
      const spanOk = 80.0 - 34.0 * flatB;
      const wl = wrapHand(baseL - stCl, baseL, baseL - spanOk, baseL + spanOk);
      const wr = wrapHand(baseR - stCl, baseR, baseR - spanOk, baseR + spanOk);
      let angL = wl.ang, angR = wr.ang;
      if (Math.abs(angR - angL) < 68.0) {
        const midA = 0.5 * (angL + angR);
        angL = midA - 34.0; angR = midA + 34.0;
      }
      const wheelGrip = (sgn, deg, liftM) => {
        const rad = deg * DEG2RAD;
        const rOut = dsAdd(dsMul(wf.wRight, Math.cos(rad)), dsMul(wf.wUp, Math.sin(rad)));
        const pt = dsSub(dsAdd(wf.hub, dsMul(rOut, c.wheelRadiusM)), dsMul(wf.wAxis, liftM));
        const thumbD = dsNorm(dsMul(dsCross(wf.wAxis, rOut), sgn));
        const axW = 0.72 * flatB - 0.28 * (1.0 - flatB);
        const rW = -(0.90 - 0.18 * flatB);
        const palmD = dsNorm(dsAdd(dsMul(rOut, rW), dsMul(wf.wAxis, axW)));
        return { pt, ax: thumbD, b: dsBuildHandBasis(sgn, thumbD, palmD) };
      };
      const gL = wheelGrip( 1, angL, wl.lift);
      const gR = wheelGrip(-1, angR, wr.lift);
      gripL = gL.pt; basisL = gL.b;
      gripR = gR.pt; basisR = gR.b;
      const isYoke = (c.steeringKind === "yoke");
      primL = isYoke
        ? { kind: "cyl", c: gripL, a: gL.ax, r: rTubeL, majorR: 0 }
        : { kind: "torus", c: wf.hub, a: wf.wAxis, r: rTubeL, majorR: c.wheelRadiusM };
      primR = isYoke
        ? { kind: "cyl", c: gripR, a: gR.ax, r: rTubeR, majorR: 0 }
        : { kind: "torus", c: wf.hub, a: wf.wAxis, r: rTubeR, majorR: c.wheelRadiusM };
      hdL = evaluateHandGrip20DofJs("rim", wl.lift > 0.01 ? 0.22 : 0.94);
      hdR = evaluateHandGrip20DofJs("rim", wr.lift > 0.01 ? 0.22 : 0.94);
      if (inp.signal !== 0 && wl.lift < 0.005) {
        gripL = dsAdd(dsSub(gripL, dsMul(wf.wAxis, 0.006)), dsMul(wf.wUp, inp.signal > 0 ? 0.010 : -0.010));
        if (isYoke) primL.c = gripL;
        hdL = evaluateHandGrip20DofJs("stalk_flick", 0.88, inp.signal);
      }
      const shB = dsClamp(inp.shift01, 0, 1);
      if (c.shifterKind === "paddles" && shB > 0.10) {
        hdR = evaluateHandGrip20DofJs("paddle_pull", shB);
      } else if (shB > 0.01 && (c.shifterKind === "h_pattern" || c.shifterKind === "bus_tall" || c.shifterKind === "rally_seq")) {
        const shX = c.rightHandDrive ? -c.shifterRelPelvis[0] : c.shifterRelPelvis[0];
        const gOff = dsGearGateOffset(inp.gear, c.shifterKind, inp.seqPull);
        const knobW = [p0[0] + shX + gOff[0], p0[1] + c.shifterRelPelvis[1] + gOff[1], p0[2] + c.shifterRelPelvis[2] + gOff[2]];
        const shSgn = c.rightHandDrive ? 1.0 : -1.0;
        const isSeq = c.shifterKind === "rally_seq";
        const shB3 = isSeq
          ? dsBuildHandBasis(shSgn, [0, 0.99, 0.12], [-shSgn * 0.96, 0, -0.28])
          : dsBuildHandBasis(shSgn, [-shSgn * 0.92, 0, 0.38], [0, -0.96, -0.28]);
        const shR = isSeq ? 0.017 : 0.024;
        const gk = isSeq ? "seq_stick" : "gear_knob";
        if (!c.rightHandDrive) {
          gripR = dsLerp(gripR, knobW, shB); basisR = dsBlendHandBasis(basisR, shB3, shB);
          rTubeR = rTubeR * (1 - shB) + shR * shB;
          sphereR = (!isSeq && shB > 0.45);
          if (shB > 0.45) {
            hdR = evaluateHandGrip20DofJs(gk, 0.94);
            primR = { kind: isSeq ? "cyl" : "sphere", c: knobW, a: [0, 1, 0], r: shR, majorR: 0 };
          }
        } else {
          gripL = dsLerp(gripL, knobW, shB); basisL = dsBlendHandBasis(basisL, shB3, shB);
          rTubeL = rTubeL * (1 - shB) + shR * shB;
          sphereL = (!isSeq && shB > 0.45);
          if (shB > 0.45) {
            hdL = evaluateHandGrip20DofJs(gk, 0.94);
            primL = { kind: isSeq ? "cyl" : "sphere", c: knobW, a: [0, 1, 0], r: shR, majorR: 0 };
          }
        }
      }
    }

    let tgtL = dsWristFromPalmGrip(gripL, basisL, rTubeL, sphereL);
    let tgtR = dsWristFromPalmGrip(gripR, basisR, rTubeR, sphereR);

    const refineLimb = (jUp, jMid, jEnd, tgtW, midMin, midMax, maxIt = 10) => {
      const eps = 0.25;
      for (let it = 0; it < maxIt; ++it) {
        hier = evalHierarchy(0.0);
        const cur = transformPt(hier.outM[jEnd], pivots[jEnd]);
        const err = dsSub(tgtW, cur);
        if (dsLen(err) < 0.0005) break;
        const dofs = [[jUp, 0], [jUp, 1], [jUp, 2], [jMid, 0]];
        const J = [];
        for (let d = 0; d < 4; ++d) {
          const [jj, ax] = dofs[d];
          const orig = effEuler[jj][ax];
          effEuler[jj][ax] = orig + eps;
          const h2 = evalHierarchy(0.0);
          const p2 = transformPt(h2.outM[jEnd], pivots[jEnd]);
          effEuler[jj][ax] = orig;
          J.push(dsMul(dsSub(p2, cur), 1 / eps));
        }
        const dq = dsSolveDls3x4(J, err, 2e-7);
        for (let d = 0; d < 4; ++d) {
          const [jj, ax] = dofs[d];
          effEuler[jj][ax] += dq[d];
        }
        effEuler[jMid][0] = dsClamp(effEuler[jMid][0], midMin, midMax);
      }
    };

    // Pass 1: Analytical 2-Bone Arm IK -> Forearm-Aligned Neutral Wrist -> Coupled Kapandji Pronation DLS Polish!
    for (let side = 0; side < 2; ++side) {
      const jPar = side === 0 ? 6 : 7, jSh = side === 0 ? 8 : 9, jEl = side === 0 ? 10 : 11, jWr = side === 0 ? 12 : 13;
      const sgn = side === 0 ? 1.0 : -1.0;
      let tw = side === 0 ? tgtL : tgtR;
      let desB = side === 0 ? basisL : basisR;
      const gPt = side === 0 ? gripL : gripR;
      const rTb = side === 0 ? rTubeL : rTubeR;
      const isSph = side === 0 ? sphereL : sphereR;
      const poleW = isMoto
        ? [sgn * 0.28, -0.72, -0.64]
        : [sgn * (0.64 - 0.30 * flatBGlobal), -0.62 + 0.08 * flatBGlobal, -0.46 - 0.22 * flatBGlobal];
      const tLoc = dsInvRigidPt(hier.outM[jPar], tw);
      const poleLoc = dsInvRigidDir(hier.outM[jPar], poleW);
      const ik = dsSolveTwoBoneLocal(pivots[jSh], pivots[jEl], pivots[jWr], tLoc, poleLoc, -1, 8, 140);
      effEuler[jSh] = ik.upperEuler; effEuler[jEl] = ik.lowerEuler;
      refineLimb(jSh, jEl, jWr, tw, -142, -6, 8);

      hier = evalHierarchy(0.0);
      if (!isSph) {
        const elW = transformPt(hier.outM[jEl], pivots[jEl]);
        const alignW = isMoto ? 0.98 : (0.92 + 0.06 * flatBGlobal);
        desB = dsAlignGripBasisToForearm(desB, gPt, elW, alignW, 0.18, isMoto ? 12.0 : 16.0);
        if (isMoto && side === 1) {
          const twRad = -dsClamp(inp.throttle01, 0, 1) * 18.0 * DEG2RAD;
          const pRot = dsNorm(dsRotVecAxis(desB.c2, motoBarR, twRad));
          desB = dsBuildHandBasis(-1.0, dsMul(motoBarR, -1), pRot);
        }
        tw = dsWristFromPalmGrip(gPt, desB, rTb, false);
        if (side === 0) { basisL = desB; tgtL = tw; } else { basisR = desB; tgtR = tw; }
      }
      const kap = dsKapandjiForearmAxis(pivots, side);
      const wWorld = dsBasisMulTranspose(desB, dsHandRestBasis(sgn));
      const evalLivePronWrW = (hObj) => {
        const mf = hObj.outM[jEl];
        const lc0 = dsInvRigidDir(mf, wWorld.c0);
        const lc1 = dsInvRigidDir(mf, wWorld.c1);
        const lc2 = dsInvRigidDir(mf, wWorld.c2);
        const pd = dsDecomposePronationDeg(lc0, lc1, lc2, kap.pronAx, sgn);
        const pPr = dsAdd(kap.pRh, dsRotVecAxis(dsSub(pivots[jWr], kap.pRh), kap.pronAx, sgn * pd * DEG2RAD));
        return transformPt(mf, pPr);
      };
      const eps = 0.25;
      for (let it = 0; it < 14; ++it) {
        hier = evalHierarchy(0.0);
        const cur = evalLivePronWrW(hier);
        const err = dsSub(tw, cur);
        if (dsLen(err) < 0.0005) break;
        const dofs = [[jSh, 0], [jSh, 1], [jSh, 2], [jEl, 0]];
        const J = [];
        for (let d = 0; d < 4; ++d) {
          const [jj, ax] = dofs[d];
          const orig = effEuler[jj][ax];
          effEuler[jj][ax] = orig + eps;
          const h2 = evalHierarchy(0.0);
          const p2 = evalLivePronWrW(h2);
          effEuler[jj][ax] = orig;
          J.push(dsMul(dsSub(p2, cur), 1 / eps));
        }
        const dq = dsSolveDls3x4(J, err, 2e-7);
        for (let d = 0; d < 4; ++d) {
          const [jj, ax] = dofs[d];
          effEuler[jj][ax] += dq[d];
        }
        effEuler[jEl][0] = dsClamp(effEuler[jEl][0], -142, -6);
      }
    }

    // Exact Bilateral Parallel Ball-of-Foot Pedal / Motorcycle Footpeg IK (1:1 parity with C++26!)
    const spPed = dsClamp(c.pedalSpacingM, 0.08, 0.28);
    let ankL, ankR, desFpL = 0, desFpR = 0;
    const pedalPadState = (px, dep) => {
      const isBus = c.pedalLayout === "bus_floor";
      const tiltDeg = (isBus ? 40.0 : 36.0) + 16.0 * dep;
      const tiltRad = tiltDeg * DEG2RAD;
      const padC = [
        p0[0] + c.pedalsRelPelvis[0] + px,
        p0[1] + c.pedalsRelPelvis[1] - 0.014 * dep,
        p0[2] + c.pedalsRelPelvis[2] + 0.062 * dep,
      ];
      const padN = [0.0, Math.sin(tiltRad), -Math.cos(tiltRad)];
      const footPitchDeg = -(90.0 - tiltDeg);
      return { padC, padN, footPitchDeg };
    };
    if (c.pedalLayout === "moto_pegs") {
      const shToe = dsClamp(inp.shift01, 0, 1);
      const brkToe = dsClamp(inp.brake01, 0, 1);
      desFpL = -4.0 - 14.0 * shToe;
      desFpR = -4.0 + 16.0 * brkToe;
      const pegAnkle = (sgn, fpDeg) => {
        const r = fpDeg * DEG2RAD;
        const vx = sgn * 0.010, vy = -0.082, vz = 0.102;
        const vRot = [vx, vy * Math.cos(r) - vz * Math.sin(r), vy * Math.sin(r) + vz * Math.cos(r)];
        const pegTop = [p0[0] + sgn * spPed, p0[1] + c.pedalsRelPelvis[1] + 0.011, p0[2] + c.pedalsRelPelvis[2]];
        return dsSub(pegTop, vRot);
      };
      ankL = pegAnkle( 1.0, desFpL);
      ankR = pegAnkle(-1.0, desFpR);
    } else {
      const isTwo = c.pedalLayout === "two_pedal";
      const pxL = isTwo ? (spPed * 0.65) : (spPed * 1.15);
      const pxB = isTwo ? (spPed * 0.65) : (-spPed * 0.08);
      const pxG = -spPed * 1.10;
      const lDep = dsClamp(isTwo ? inp.brake01 : inp.clutch01, 0, 1);
      const rOnB = !isTwo && inp.brake01 > 0.05;
      const rDep = dsClamp(rOnB ? inp.brake01 : inp.throttle01, 0, 1);
      const rxP = rOnB ? pxB : pxG;
      const pedalAnkle = (sgn, px, dep) => {
        const st = pedalPadState(px, dep);
        const r = st.footPitchDeg * DEG2RAD;
        const vx = sgn * 0.010, vy = -0.081, vz = 0.126;
        const vRot = [vx, vy * Math.cos(r) - vz * Math.sin(r), vy * Math.sin(r) + vz * Math.cos(r)];
        const contactPt = dsAdd(st.padC, dsMul(st.padN, 0.011));
        return { ank: dsSub(contactPt, vRot), fpDeg: st.footPitchDeg };
      };
      const pL = pedalAnkle( 1.0, pxL, lDep);
      const pR = pedalAnkle(-1.0, rxP, rDep);
      ankL = pL.ank; desFpL = pL.fpDeg;
      ankR = pR.ank; desFpR = pR.fpDeg;
    }
    for (let side = 0; side < 2; ++side) {
      const jHip = side === 0 ? 14 : 15, jKn = side === 0 ? 16 : 17, jAn = side === 0 ? 18 : 19;
      const sgn = side === 0 ? 1 : -1;
      const tw = side === 0 ? ankL : ankR;
      const tLoc = dsInvRigidPt(hier.outM[0], tw);
      const kOut = 0.22 + dsClamp((c.hipStraddleSplayDeg - 10) * 0.030, 0, 0.65);
      const poleLoc = dsInvRigidDir(hier.outM[0], [sgn * kOut, 0.72, 0.68]);
      const ik = dsSolveTwoBoneLocal(pivots[jHip], pivots[jKn], pivots[jAn], tLoc, poleLoc, 1, 14, 132);
      effEuler[jHip] = ik.upperEuler; effEuler[jKn] = ik.lowerEuler;
      refineLimb(jHip, jKn, jAn, tw, 10, 135);
      hier = evalHierarchy(0.0);
      const mk = hier.outM[jKn];
      const shinPitchDeg = Math.atan2(mk[6], mk[5]) / DEG2RAD;
      const desFp = side === 0 ? desFpL : desFpR;
      effEuler[jAn] = [dsClamp(desFp - shinPitchDeg, -38.0, 48.0), 0, 0];
    }
    hier = evalHierarchy(0.0);
    driveCtx = { c, inp, gripL, gripR, basisL, basisR, hdL, hdR, primL, primR, rTubeL, rTubeR, sphereL, sphereR, xover };
  }

  // Dual-Hand 3D Reach IK & World-Space Pin/Hold Multitasking (yields to DriveSim when driving)
  const handCtrl = (!isDriveSim && m.key === "FullSkeleton206" && typeof window !== "undefined" && window.bsHandFingerController)
    ? window.bsHandFingerController : null;
  if (handCtrl && typeof handCtrl.applyArmIkToRig === "function") {
    const rtXf = (rtActive && typeof window.bsRealtimeActionTransform === "function")
      ? window.bsRealtimeActionTransform()
      : { x: 0.0, z: 0.0, yawDeg: 0.0 };
    hier = handCtrl.applyArmIkToRig(hier, evalHierarchy, pivots, effEuler, rtXf);
  }

  // Real-time 3D Anatomical Capsule Self-Collision & Jacobian-Transpose Kinematic Deflection Solver
  // (mirrors C++26 resolve_rig_self_collisions!). Smoothly parts arms around Cranium when lifting overhead,
  // and prevents arm-through-thigh/knee/thorax clipping in Ergonomic Squat, Sitting, and custom poses!
  if (m.key === "FullSkeleton206" && state.selfCollisionGuard) {
    const segSegDist = (p0, p1, q0, q1) => {
      const d1 = [p1[0]-p0[0], p1[1]-p0[1], p1[2]-p0[2]];
      const d2 = [q1[0]-q0[0], q1[1]-q0[1], q1[2]-q0[2]];
      const r = [p0[0]-q0[0], p0[1]-q0[1], p0[2]-q0[2]];
      const a = d1[0]*d1[0]+d1[1]*d1[1]+d1[2]*d1[2];
      const e = d2[0]*d2[0]+d2[1]*d2[1]+d2[2]*d2[2];
      const f = d2[0]*r[0]+d2[1]*r[1]+d2[2]*r[2];
      let s = 0, t = 0;
      if (a <= 1e-10 && e <= 1e-10) return { dist: Math.hypot(r[0], r[1], r[2]), pA: p0, pB: q0 };
      if (a <= 1e-10) t = Math.max(0, Math.min(1, f / e));
      else {
        const c = d1[0]*r[0]+d1[1]*r[1]+d1[2]*r[2];
        if (e <= 1e-10) s = Math.max(0, Math.min(1, -c / a));
        else {
          const b = d1[0]*d2[0]+d1[1]*d2[1]+d1[2]*d2[2];
          const denom = a*e - b*b;
          s = denom > 1e-10 ? Math.max(0, Math.min(1, (b*f - c*e)/denom)) : 0;
          t = (b*s + f) / e;
          if (t < 0) { t = 0; s = Math.max(0, Math.min(1, -c / a)); }
          else if (t > 1) { t = 1; s = Math.max(0, Math.min(1, (b - c) / a)); }
        }
      }
      const pA = [p0[0]+d1[0]*s, p0[1]+d1[1]*s, p0[2]+d1[2]*s];
      const pB = [q0[0]+d2[0]*t, q0[1]+d2[1]*t, q0[2]+d2[2]*t];
      return { dist: Math.hypot(pA[0]-pB[0], pA[1]-pB[1], pA[2]-pB[2]), pA, pB };
    };
    const rotV = (mat, v) => [mat[0]*v[0]+mat[4]*v[1]+mat[8]*v[2], mat[1]*v[0]+mat[5]*v[1]+mat[9]*v[2], mat[2]*v[0]+mat[6]*v[1]+mat[10]*v[2]];
    const addV = (a, b) => [a[0]+b[0], a[1]+b[1], a[2]+b[2]];
    const subV = (a, b) => [a[0]-b[0], a[1]-b[1], a[2]-b[2]];
    const crsV = (a, b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
    const dotV = (a, b) => a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
    const nrmV = (a) => { const l = Math.hypot(a[0],a[1],a[2]); return l > 1e-6 ? [a[0]/l,a[1]/l,a[2]/l] : [1,0,0]; };
    const hitTags = new Set();

    for (let it = 0; it < 20; ++it) {
      const pW = [];
      for (let i = 0; i < NUM_JOINTS; ++i) pW.push(transformPt(hier.outM[i], pivots[i]));
      let anyPen = false;
      const h0 = addV(pW[4], rotV(hier.outM[4], [0, 0.068, 0.010]));
      const h1 = addV(pW[4], rotV(hier.outM[4], [0, 0.128, 0.008]));
      const t0 = addV(pW[1], rotV(hier.outM[2], [0, 0.06, 0.024]));
      const t1 = addV(pW[3], rotV(hier.outM[2], [0, -0.05, 0.018]));
      const pl0 = addV(pW[0], rotV(hier.outM[0], [ 0.085, 0.02, 0.015]));
      const pl1 = addV(pW[0], rotV(hier.outM[0], [-0.085, 0.02, 0.015]));
      const kHeadR = 0.098, kThxR = 0.122 + 0.012*sexMorph, kPelR = 0.088, kThighR = 0.056, kShinR = 0.044;

      // Prevent thigh-vs-thigh crossover
      const dLegs = segSegDist(pW[14], pW[16], pW[15], pW[17]);
      if (2*kThighR - dLegs.dist > 0.001) {
        const push = Math.min(10, Math.max(0.5, (2*kThighR - dLegs.dist) * 180));
        effEuler[14][2] = Math.min(60, effEuler[14][2] + push * 0.5);
        effEuler[15][2] = Math.max(-60, effEuler[15][2] - push * 0.5);
        hitTags.add("Thighs"); anyPen = true;
      }

      const armPts = [];
      for (let side = 0; side < 2; ++side) {
        const jSh = side === 0 ? 8 : 9, jPar = side === 0 ? 6 : 7, jEl = side === 0 ? 10 : 11, jWr = side === 0 ? 12 : 13;
        const sgn = side === 0 ? 1.0 : -1.0;
        const pSh = pW[jSh], pEl = pW[jEl], pWr = pW[jWr];
        const pHt = addV(pWr, rotV(hier.outM[jWr], [0, -0.145, 0]));
        armPts.push([pSh, pEl, pWr, pHt]);
        const zAx = nrmV(rotV(hier.outM[jPar], [0, 0, 1]));
        const yAx = nrmV(rotV(hier.outM[jSh], [0, 1, 0]));
        const xAx = nrmV(rotV(hier.outM[jSh], [1, 0, 0]));
        const elX = nrmV(rotV(hier.outM[jEl], [1, 0, 0]));
        const armSegs = [
          [[pSh[0]+(pEl[0]-pSh[0])*0.22, pSh[1]+(pEl[1]-pSh[1])*0.22, pSh[2]+(pEl[2]-pSh[2])*0.22], pEl, 0.029, false],
          [pEl, pWr, 0.027, true],
          [pWr, pHt, 0.033, true],
        ];
        const resolveHit = (dRes, pen, gain, allowFlex, isDistal, biasOut) => {
          const rawN = subV(dRes.pA, dRes.pB);
          let nOut = Math.hypot(rawN[0], rawN[1], rawN[2]) > 1e-5 ? nrmV(rawN) : [sgn, 0, 0.25];
          if (biasOut && (dRes.dist < 0.045 || (nOut[0] * sgn < -0.25 && nOut[2] < 0.35))) {
            nOut = nrmV([sgn * 0.85, 0, 0.52]);
          }
          const rArm = subV(dRes.pA, pSh);
          const jz = dotV(crsV(zAx, rArm), nOut);
          const jx = allowFlex ? dotV(crsV(xAx, rArm), nOut) : 0.0;
          const jy = dotV(crsV(yAx, rArm), nOut) * 0.60;
          const je = isDistal ? dotV(crsV(elX, subV(dRes.pA, pEl)), nOut) * 0.60 : 0.0;
          const denom = Math.max(0.010, jz*jz + jx*jx + jy*jy + je*je);
          const step = (pen * gain / denom) * (180 / Math.PI);
          const rMin = m.rig[jSh].rmin, rMax = m.rig[jSh].rmax;
          const overhead = effEuler[jSh][0] < -90;
          const zLo = overhead ? Math.min(rMin[2], -55) : rMin[2];
          const zHi = overhead ? Math.max(rMax[2], 55) : rMax[2];
          effEuler[jSh][2] = Math.max(zLo, Math.min(zHi, effEuler[jSh][2] + Math.max(-14, Math.min(14, jz * step))));
          if (allowFlex) effEuler[jSh][0] = Math.max(rMin[0], Math.min(rMax[0], effEuler[jSh][0] + Math.max(-14, Math.min(14, jx * step))));
          effEuler[jSh][1] = Math.max(rMin[1], Math.min(rMax[1], effEuler[jSh][1] + Math.max(-12, Math.min(12, jy * step))));
          if (isDistal) {
            const eMin = m.rig[jEl].rmin[0], eMax = m.rig[jEl].rmax[0];
            effEuler[jEl][0] = Math.max(eMin, Math.min(eMax, effEuler[jEl][0] + Math.max(-12, Math.min(12, je * step))));
          }
        };
        for (const [sa, sb, sr, isDistal] of armSegs) {
          const dh = segSegDist(sa, sb, h0, h1);
          if (sr + kHeadR - dh.dist > 0.001) { resolveHit(dh, sr + kHeadR - dh.dist, 1.15, false, isDistal, true); hitTags.add("Cranium"); anyPen = true; }
          const dt = segSegDist(sa, sb, t0, t1);
          if (sr + kThxR - dt.dist > 0.001) { resolveHit(dt, sr + kThxR - dt.dist, 1.12, true, isDistal, true); hitTags.add("Thorax"); anyPen = true; }
          const dp = segSegDist(sa, sb, pl0, pl1);
          if (sr + kPelR - dp.dist > 0.001) { resolveHit(dp, sr + kPelR - dp.dist, 1.10, true, isDistal, true); hitTags.add("Pelvis"); anyPen = true; }
          for (const [la, lb, lr] of [[pW[14], pW[16], kThighR], [pW[15], pW[17], kThighR], [pW[16], pW[18], kShinR], [pW[17], pW[19], kShinR]]) {
            const dl = segSegDist(sa, sb, la, lb);
            if (sr + lr - dl.dist > 0.001) { resolveHit(dl, sr + lr - dl.dist, 1.18, true, isDistal, false); hitTags.add("Thigh/Knee"); anyPen = true; }
          }
        }
      }
      // Bilateral Arm-vs-Arm Crossover Self-Collision Guard (Phase 3.2 parity!)
      if (armPts.length === 2) {
        const pHH = 0.066 - segSegDist(armPts[0][2], armPts[0][3], armPts[1][2], armPts[1][3]).dist;
        const pFF = 0.054 - segSegDist(armPts[0][1], armPts[0][2], armPts[1][1], armPts[1][2]).dist;
        const pAA = Math.max(pHH, pFF);
        if (pAA > 0.001) {
          const sep = Math.min(12, Math.max(1.0, pAA * 165));
          const ovSgn = (effEuler[8][0] < -85 || effEuler[9][0] < -85) ? -1 : 1;
          effEuler[8][2] = Math.max(-55, Math.min(165, effEuler[8][2] + ovSgn * sep * 0.45));
          effEuler[9][2] = Math.min(55, Math.max(-165, effEuler[9][2] - ovSgn * sep * 0.45));
          effEuler[8][1] = Math.min(85, effEuler[8][1] + sep * 0.55);
          effEuler[9][1] = Math.max(-85, effEuler[9][1] - sep * 0.55);
          hitTags.add("Arm-Arm"); anyPen = true;
        }
      }
      if (!anyPen) break;
      hier = evalHierarchy(0.0);
    }
    state.lastCollisionLabel = hitTags.size > 0 ? `Deflected: ${Array.from(hitTags).join(", ")}` : "Clear (0 mm clip)";
  } else {
    state.lastCollisionLabel = "Guard Off";
  }
  const cLbl = document.getElementById("col-guard-lbl");
  if (cLbl && cLbl.textContent !== state.lastCollisionLabel) {
    cLbl.textContent = state.lastCollisionLabel;
    cLbl.style.color = state.lastCollisionLabel.startsWith("Deflected") ? "var(--amber)" : "var(--green)";
  }

  // Exact Post-Collision Kapandji Forearm Pronation + Wrist Alignment (`R_wrist = R_fore^T * R_hand_des * B_rest^T`)!
  let drivePronDeg = [0.0, 0.0];
  if (driveCtx) {
    for (let side = 0; side < 2; ++side) {
      const jEl = side === 0 ? 10 : 11, jWr = side === 0 ? 12 : 13;
      const sgn = side === 0 ? 1.0 : -1.0;
      const des = side === 0 ? driveCtx.basisL : driveCtx.basisR;
      const wWorld = dsBasisMulTranspose(des, dsHandRestBasis(sgn));
      const lc0 = dsInvRigidDir(hier.outM[jEl], wWorld.c0);
      const lc1 = dsInvRigidDir(hier.outM[jEl], wWorld.c1);
      const lc2 = dsInvRigidDir(hier.outM[jEl], wWorld.c2);
      effEuler[jWr] = dsBasisToEulerXYZDeg(lc0, lc1, lc2);
      const kap = dsKapandjiForearmAxis(pivots, side);
      drivePronDeg[side] = dsDecomposePronationDeg(lc0, lc1, lc2, kap.pronAx, sgn);
    }
    hier = evalHierarchy(0.0);
  }

  // Exact real-time physical floor grounding (pins lowest contact point strictly to floor Y == 0.000
  // in every gravity pose — Standing, Walking, Sitting, Squat, Supine, Prone, Lithotomy, DriveSim — across all Sex & Age!)
  let floorSnapY = 0.0, floorOffsetY = 0.0;
  if (m.key === "FullSkeleton206" && state.poseName !== "microgravity" && m.contactPts && m.contactPts.length > 0) {
    let minContactY = 1e9;
    for (const cp of m.contactPts) {
      const vi = cp.vi;
      const bx = m.posF[vi*3]*(1-sexMorph) + m.posM[vi*3]*sexMorph + (m.posAge[vi*3]-m.posF[vi*3])*ageMorph;
      const by = m.posF[vi*3+1]*(1-sexMorph) + m.posM[vi*3+1]*sexMorph + (m.posAge[vi*3+1]-m.posF[vi*3+1])*ageMorph;
      const bz = m.posF[vi*3+2]*(1-sexMorph) + m.posM[vi*3+2]*sexMorph + (m.posAge[vi*3+2]-m.posF[vi*3+2])*ageMorph;
      const jm = hier.outM[cp.j];
      const wy = jm[1]*bx + jm[5]*by + jm[9]*bz + jm[13];
      if (wy < minContactY) minContactY = wy;
    }
    if (minContactY < 1e8) floorSnapY = -minContactY;
    const rtAirY = (rtActive && typeof window.bsRealtimeActionAirY === "function") ? window.bsRealtimeActionAirY() : aptFallbackAirY;
    floorOffsetY = floorSnapY + rtAirY;
    hier = evalHierarchy(floorOffsetY);
  }

  // Apply True Anatomical Kapandji Pronation: Radius orbits anteriorly over Ulna around `(RadHead -> UlnHead)`
  // while Hand (Carpals + Metacarpals + Phalanges) translates rigidly onto the pronated Distal Radius face!
  const handPoseActive = Boolean(!driveCtx && handCtrl && typeof handCtrl.isPoseActive === "function" && handCtrl.isPoseActive());
  const handPoseLocked = Boolean(handPoseActive && typeof handCtrl.isPoseLocked === "function" && handCtrl.isPoseLocked());
  let radMatL = null, radMatR = null;
  if (driveCtx) {
    for (let side = 0; side < 2; ++side) {
      const pronDeg = drivePronDeg[side];
      const jEl = side === 0 ? 10 : 11, jWr = side === 0 ? 12 : 13;
      const sgn = side === 0 ? 1.0 : -1.0;
      const kap = dsKapandjiForearmAxis(pivots, side);
      const pronRad = sgn * pronDeg * DEG2RAD;
      const mPron = dsMat4RotAround(kap.pRh, kap.pronAx, pronRad);
      const rMat = mat4Mul(hier.outM[jEl], mPron);
      if (side === 0) radMatL = rMat; else radMatR = rMat;
      const pWrPr = dsAdd(kap.pRh, dsRotVecAxis(dsSub(pivots[jWr], kap.pRh), kap.pronAx, pronRad));
      const dHandW = dsSub(transformPt(hier.outM[jEl], pWrPr), transformPt(hier.outM[jEl], pivots[jWr]));
      const mh = hier.outM[jWr].slice();
      mh[12] += dHandW[0]; mh[13] += dHandW[1]; mh[14] += dHandW[2];
      hier.outM[jWr] = mh;
    }
  } else if (handPoseActive && typeof handCtrl.applyWristAndPronation === "function") {
    const mw = handCtrl.applyWristAndPronation(hier, pivots, effEuler, floorOffsetY);
    radMatL = mw.radMatL;
    radMatR = mw.radMatR;
  }

  for (let i = 0; i < NUM_JOINTS; ++i) {
    mats.push(hier.outM[i]);
    packed.set(hier.outM[i], i * 16);
    worldPivots.push(transformPt(hier.outM[i], pivots[i]));
  }
  for (let s = 0; s < 12; ++s) spinePacked.set(hier.outS[s], s * 16);

  // 38-Bone Zero-Penetration Tangent-Wrap + Kapandji Radius Pronation GPU Skinning & Live Telemetry!
  let fingerMats = null, driveMeta = null;
  if (driveCtx) {
    fingerMats = buildDriveSimFingerMats(
      m, sexMorph, hier.outM[12], hier.outM[13],
      driveCtx.hdL, driveCtx.hdR, driveCtx.primL, driveCtx.primR, floorSnapY, radMatL, radMatR
    );
    const evalPalmW = (jWr, sgn, tubeR, isSph) => {
      const wr = worldPivots[jWr], mw = hier.outM[jWr];
      const rb = dsHandRestBasis(sgn);
      const rotM = (v) => [
        mw[0]*v[0] + mw[4]*v[1] + mw[8]*v[2],
        mw[1]*v[0] + mw[5]*v[1] + mw[9]*v[2],
        mw[2]*v[0] + mw[6]*v[1] + mw[10]*v[2],
      ];
      const c1 = rotM(rb.c1), c2 = rotM(rb.c2);
      const dDist = isSph ? 0.072 : 0.088;
      return dsAdd(dsSub(wr, dsMul(c1, dDist)), dsMul(c2, 0.0155 + dsClamp(tubeR, 0.010, 0.032)));
    };
    const gLs = [driveCtx.gripL[0], driveCtx.gripL[1] + floorSnapY, driveCtx.gripL[2]];
    const gRs = [driveCtx.gripR[0], driveCtx.gripR[1] + floorSnapY, driveCtx.gripR[2]];
    const pErrL = dsLen(dsSub(evalPalmW(12,  1.0, driveCtx.rTubeL, driveCtx.sphereL), gLs)) * 1000.0;
    const pErrR = dsLen(dsSub(evalPalmW(13, -1.0, driveCtx.rTubeR, driveCtx.sphereR), gRs)) * 1000.0;
    driveMeta = {
      cockpit: driveCtx.c, inputs: driveCtx.inp, floorSnapY, pivots,
      gripL: gLs, gripR: gRs, palmErrL: pErrL, palmErrR: pErrR, xover: driveCtx.xover,
      gripLabelL: driveCtx.hdL.label, gripLabelR: driveCtx.hdR.label,
    };
    state.driveLiveInfo = {
      steerDeg: driveCtx.inp.steerDeg, gear: driveCtx.inp.gear, shift01: driveCtx.inp.shift01,
      clutch01: driveCtx.inp.clutch01, brake01: driveCtx.inp.brake01, throttle01: driveCtx.inp.throttle01,
      palmErrL: pErrL, palmErrR: pErrR, xover: driveCtx.xover,
      gripL: driveCtx.hdL.label, gripR: driveCtx.hdR.label,
    };
  } else if (handPoseActive && typeof handCtrl.buildFingerMats === "function") {
    fingerMats = handCtrl.buildFingerMats(m, sexMorph, hier.outM[12], hier.outM[13], radMatL, radMatR);
  }

  // Biomechanical Patellofemoral Tracking (PMID:42573721): during knee flexion (0..145 deg),
  // the patella glides ~62% of the tibial flexion arc around the distal femoral trochlear axis!
  const buildPatellaMat = (jThigh, jKnee) => {
    const flexDeg = effEuler[jKnee][0] || 0;
    if (Math.abs(flexDeg) < 0.25) return hier.outM[jThigh];
    const pk = pivots[jKnee];
    const rad = flexDeg * DEG2RAD;
    const clearZ = 0.0024 * Math.sin(Math.min(Math.PI, Math.max(0, rad)));
    const locP = mat4Mul(
      mat4Trans(pk[0], pk[1], pk[2] + clearZ),
      mat4Mul(mat4EulerXYZ(flexDeg * 0.62, 0, 0), mat4Trans(-pk[0], -pk[1], -pk[2]))
    );
    return mat4Mul(hier.outM[jThigh], locP);
  };
  const patMats = [buildPatellaMat(14, 16), buildPatellaMat(15, 17)];
  const patActive = (Math.abs(effEuler[16][0] || 0) >= 0.25) || (Math.abs(effEuler[17][0] || 0) >= 0.25);
  return { packed, spinePacked, spineMats: hier.outS, spineBounds, spineZ, mats, patMats, patActive, fingerMats, driveMeta, worldPivots, handPoseActive, handPoseLocked };
}

function focusDriveSimCamera(viewMode) {
  const m = state.activeMesh;
  const dm = state.lastDriveMeta;
  if (!m) return;
  if (state.camMode === "fly") setCamMode("orbit");
  const hScale = (m.key === "FullSkeleton206")
    ? (state.heightM / (1.624 * (1 - state.sexMorph) + 1.753 * state.sexMorph)) : 1.0;
  const sc = m.normScale * hScale;
  const toWorld = (p) => [(p[0]-m.center[0])*sc, (p[1]-m.center[1])*sc, (p[2]-m.center[2])*sc];
  if (viewMode === "hand_l" && dm && dm.gripL) {
    const w = toWorld(dm.gripL);
    state.targetPanX = w[0]; state.targetPanY = w[1]; state.targetPanZ = w[2];
    state.targetYaw = 0.68; state.targetPitch = 0.22; state.targetDist = 0.65;
  } else if (viewMode === "hand_r" && dm && dm.gripR) {
    const w = toWorld(dm.gripR);
    state.targetPanX = w[0]; state.targetPanY = w[1]; state.targetPanZ = w[2];
    state.targetYaw = -0.82; state.targetPitch = 0.28; state.targetDist = 0.72;
  } else if (viewMode === "pedals" && dm && dm.pivots) {
    const p0 = dm.pivots[0], c = dm.cockpit;
    const w = toWorld([p0[0], p0[1] + c.pedalsRelPelvis[1] + dm.floorSnapY + 0.04, p0[2] + c.pedalsRelPelvis[2] - 0.05]);
    state.targetPanX = w[0]; state.targetPanY = w[1]; state.targetPanZ = w[2];
    state.targetYaw = -1.22; state.targetPitch = 0.30; state.targetDist = 1.05;
  } else {
    state.targetPanX = 0.0; state.targetPanY = -0.06; state.targetPanZ = 0.14;
    state.targetYaw = -0.92; state.targetPitch = 0.24; state.targetDist = 2.22;
  }
}

function applyPosePreset(name) {
  const wasDrive = (POSE_PRESETS[state.poseName]?.anim === "drivesim");
  const p = POSE_PRESETS[name] || POSE_PRESETS.standing;
  state.poseName = name;
  state.rootRot = [...p.rootRot];
  state.rootY = p.rootY;
  for (let i = 0; i < NUM_JOINTS; ++i) {
    const v = p.j[i];
    state.jointEuler[i] = v ? [v[0], v[1], v[2]] : [0, 0, 0];
  }
  if (p.anim === "drivesim") {
    state.driveVehicle = p.vehicle || "compact";
    state.driveSpec = makeDriveCockpitPresetJs(state.driveVehicle);
    if (!wasDrive) focusDriveSimCamera("cockpit");
  }
  // Auto-switch to Full Skeleton if user picks a full-body pose while viewing an isolated bone!
  if (state.currentMeshKey !== "FullSkeleton206" && name !== "standing") {
    selectMeshKey("FullSkeleton206", { name: "Complete 206-Bone Rigged CT Skeleton" });
  }
  updateHudBanner(state.currentMeshKey === "FullSkeleton206" ? { name: "Complete 206-Bone Rigged CT Skeleton" } : findBone(state.selectedBoneId));
  renderPoseTab();
}

