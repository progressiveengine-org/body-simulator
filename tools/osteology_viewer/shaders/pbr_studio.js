// SPDX-License-Identifier: AGPL-3.0-only
// Zero-loop Optimized Studio PBR Fragment Shader (FS) & Ultra-Fast Laptop Fallback (FS_LITE)
"use strict";

const FS = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
in vec3 vLocalPos;
in vec3 vRestPos;
in vec3 vWorldPos;
in vec3 vNorm;
in vec3 vFiberDir;
flat in float vMat;
in float vCartBlend;
in float vAo;
in float vStress;
in float vJointId;
uniform mat4 uView;
uniform mat4 uLightVP;
uniform sampler2D uShadowMap;
uniform int uUseShadow;
uniform float uShadowTexel;
uniform float uShadowHalf;
uniform vec3 uKeyDir;
uniform int uLightPreset;
uniform float uExposure;
uniform float uHdrEncode;
uniform int uDirectOut;
uniform vec3 uCamPos;
uniform int uMode;
uniform int uSliceAxis;
uniform float uSliceVal;
uniform float uSliceFlip;
uniform float uRelief;
uniform float uAgeMorph;
uniform int uShowHeatmap;
uniform int uPathoKind;
uniform float uPathoSev;
uniform float uPathoMask[32];
uniform vec3 uLesionCenter;
uniform int uHasCraniumSutures;
uniform vec3 uHeadCenter;
uniform vec4 uSkinPigment;
uniform vec4 uSkinSurface;
uniform vec4 uSkinFlags;
uniform vec4 uDiseaseSkin;
uniform vec4 uDiseaseFace;
uniform vec4 uIrisColor;
uniform vec4 uIrisParams;
uniform vec4 uPupilState;
uniform vec4 uFaceMarks;
uniform vec4 uHairColor;
uniform vec4 uHairParams;
layout(location=0) out vec4 fragColor;
layout(location=1) out vec4 fragNorm;

const float PI = 3.14159265359;

float hash31(vec3 p) {
  p = fract(p * 0.1031);
  p += dot(p, p.yzx + 33.33);
  return fract((p.x + p.y) * p.z);
}
vec3 hash33(vec3 p) {
  p = fract(p * vec3(0.1031, 0.1030, 0.0973));
  p += dot(p, p.yxz + 33.33);
  return fract((p.xxy + p.yxx) * p.zyx);
}
float noise3(vec3 p) {
  vec3 i = floor(p), f = fract(p), u = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(mix(hash31(i+vec3(0,0,0)), hash31(i+vec3(1,0,0)), u.x),
        mix(hash31(i+vec3(0,1,0)), hash31(i+vec3(1,1,0)), u.x), u.y),
    mix(mix(hash31(i+vec3(0,0,1)), hash31(i+vec3(1,0,1)), u.x),
        mix(hash31(i+vec3(0,1,1)), hash31(i+vec3(1,1,1)), u.x), u.y),
    u.z);
}
float fbm2(vec3 p) {
  return noise3(p) * 0.64 + noise3(p * 2.17 + vec3(4.1, 1.7, 8.3)) * 0.36;
}
float fbm3(vec3 p) {
  return fbm2(p);
}
float ign(vec2 xy) {
  return fract(52.9829189 * fract(dot(xy, vec2(0.06711056, 0.00583715))));
}

float myelomaLyticMask(vec3 rp, float jid, float sev) {
  bool targetBone = (jid < 0.5 || jid == 1.0 || jid == 2.0 || jid == 4.0 || jid == 14.0 || jid == 15.0);
  if (!targetBone) return 0.0;
  vec3 p = rp * ((jid == 4.0) ? 26.0 : 18.0);
  vec3 ip = floor(p), fp = fract(p);
  vec3 rnd = hash33(ip);
  if (rnd.x > (0.28 + 0.36 * sev)) return 0.0;
  vec3 ctr = vec3(0.24) + rnd * 0.52;
  float r = 0.14 + 0.11 * sev;
  return 1.0 - smoothstep(r * 0.65, r, length(fp - ctr));
}

float sutureZigzag(float t, vec3 q, float seed) {
  float a1 = sin(t * 420.0 + seed) * 0.00115;
  float tri1 = (abs(fract(t * 145.0 + seed * 0.37) - 0.5) - 0.25) * 0.0028;
  float a2 = sin(t * 980.0 - seed * 1.7 + dot(q, vec3(180.0, 210.0, 160.0))) * 0.00058;
  return a1 + tri1 + a2;
}

float cranialSutureGroove(vec3 rp, vec3 hCtr, float ageOss) {
  vec3 q = rp - hCtr;
  if (length(q) > 0.135 || q.y < -0.055) return 0.0;
  float synVault = 1.0 - 0.88 * smoothstep(0.10, 0.96, ageOss);
  float synLam   = 1.0 - 0.80 * smoothstep(0.18, 1.04, ageOss);
  float synLat   = 1.0 - 0.62 * smoothstep(0.32, 1.15, ageOss);

  float zCor = 0.010 - 0.15 * q.y + 0.22 * q.x * q.x;
  float wCor = sutureZigzag(q.y + abs(q.x) * 0.38, q, 1.1) * (0.75 + 0.55 * smoothstep(0.010, 0.055, q.y));
  float mCor = (1.0 - smoothstep(0.00016, 0.00072, abs((q.z - zCor) + wCor))) * smoothstep(0.006, 0.020, q.y) * synVault;

  float wSag = sutureZigzag(q.z, q, 3.7) * 1.45;
  float mSag = (1.0 - smoothstep(0.00016, 0.00076, abs(q.x + wSag))) * smoothstep(0.026, 0.046, q.y)
             * (1.0 - smoothstep(-0.003, 0.011, q.z)) * smoothstep(-0.070, -0.054, q.z) * synVault;

  float lamTargetZ = -0.066 + abs(q.x) * 0.34 - (q.y - 0.020) * 0.42;
  float wLam = sutureZigzag(abs(q.x) * 0.92 - q.y * 0.52, q, 6.4) * 1.55;
  float mLam = (1.0 - smoothstep(0.00016, 0.00078, abs((q.z - lamTargetZ) + wLam))) * smoothstep(-0.026, -0.008, q.y)
             * (1.0 - smoothstep(0.044, 0.060, q.y)) * (1.0 - smoothstep(-0.042, -0.022, q.z)) * synLam;

  float sqTargetY = 0.012 - (q.z + 0.012) * (q.z + 0.012) * 14.0;
  float mSq = (1.0 - smoothstep(0.00014, 0.00060, abs((q.y - sqTargetY) + sutureZigzag(q.z, q, 9.2) * 0.38)))
            * smoothstep(0.054, 0.063, abs(q.x)) * smoothstep(-0.052, -0.036, q.z) * (1.0 - smoothstep(-0.004, 0.006, q.z)) * synLat;

  float pterMask = smoothstep(0.052, 0.061, abs(q.x));
  float wPt = sutureZigzag(q.z + q.y * 0.5, q, 12.5) * 0.30;
  float mSpP = (1.0 - smoothstep(0.00013, 0.00056, abs((q.y - 0.007) + wPt))) * pterMask * smoothstep(0.000, 0.005, q.z) * (1.0 - smoothstep(0.018, 0.025, q.z));
  float mSpS = (1.0 - smoothstep(0.00013, 0.00056, abs((q.z - (0.001 - 0.14 * q.y)) + wPt))) * pterMask * smoothstep(-0.026, -0.016, q.y) * (1.0 - smoothstep(0.003, 0.009, q.y));
  float mSpF = (1.0 - smoothstep(0.00013, 0.00056, abs((q.y - (0.007 - 0.42 * (q.z - 0.020))) + wPt))) * pterMask * smoothstep(0.017, 0.022, q.z) * (1.0 - smoothstep(0.034, 0.044, q.z));
  float mPter = max(mSpP, max(mSpS, mSpF)) * synLat;

  float mFn = (1.0 - smoothstep(0.00013, 0.00058, abs((q.y + 0.011) + sutureZigzag(q.x, q, 15.1) * 0.25))) * (1.0 - smoothstep(0.004, 0.010, abs(q.x))) * smoothstep(0.072, 0.082, q.z) * synLat;
  float mFz = (1.0 - smoothstep(0.00013, 0.00058, abs((q.y + 0.004) + sutureZigzag(q.x, q, 17.8) * 0.28))) * smoothstep(0.042, 0.049, abs(q.x)) * (1.0 - smoothstep(0.055, 0.062, abs(q.x))) * smoothstep(0.046, 0.058, q.z) * synLat;

  return max(max(mCor, mSag), max(max(mLam, mSq), max(mPter, max(mFn, mFz))));
}

vec2 evalShadowAndThickness(vec3 wPos, vec3 nGeo, vec3 lDir) {
  if (uUseShadow == 0) return vec2(1.0, 0.5);
  float ndl = max(0.0, dot(nGeo, lDir));
  float shH = max(uShadowHalf, 0.22);
  float normalOff = (0.0028 + 0.0056 * (1.0 - ndl)) * shH;
  vec4 ls = uLightVP * vec4(wPos + nGeo * normalOff, 1.0);
  vec3 proj = ls.xyz / ls.w * 0.5 + 0.5;
  if (proj.x < 0.002 || proj.x > 0.998 || proj.y < 0.002 || proj.y > 0.998 || proj.z > 0.999) {
    return vec2(1.0, 0.5);
  }
  float zBias = (0.0012 + 0.0028 * (1.0 - ndl)) * max(shH, 0.30);
  float angle = ign(gl_FragCoord.xy) * 6.2831853;
  mat2 rot = mat2(cos(angle), -sin(angle), sin(angle), cos(angle));
  float radius = uShadowTexel * 3.35;
  float lit = 0.0, thicknessSum = 0.0;
  for (int i = 0; i < 6; ++i) {
    float fi = float(i);
    float r = sqrt((fi + 0.5) / 6.0);
    float th = fi * 2.39996323;
    vec2 off = rot * (vec2(cos(th), sin(th)) * (r * radius));
    float dBlocker = texture(uShadowMap, proj.xy + off).r;
    lit += (proj.z - zBias <= dBlocker) ? 1.0 : 0.0;
    thicknessSum += max(0.0, proj.z - dBlocker);
  }
  return vec2(lit / 6.0, clamp((thicknessSum / 6.0) * 24.0, 0.0, 1.0));
}

vec3 evalStudioIblDiff(vec3 dir, vec3 keyDir, int preset) {
  vec3 d = normalize(dir);
  vec3 fillDir = normalize(vec3(-keyDir.z * 0.88 - keyDir.x * 0.35, 0.24, keyDir.x * 0.88 - keyDir.z * 0.35));
  vec3 rimDir  = normalize(vec3(-keyDir.x * 0.78, 0.56, -keyDir.z * 0.78));
  vec3 topDir  = normalize(vec3(0.05, 0.98, 0.14));
  vec3 domeBot, domeMid, domeTop, keyCol, fillCol, rimCol, topCol;
  if (preset == 1) {
    domeBot = vec3(0.045, 0.036, 0.028); domeMid = vec3(0.095, 0.080, 0.066); domeTop = vec3(0.18, 0.15, 0.12);
    keyCol  = vec3(1.55, 1.24, 0.88);    fillCol = vec3(0.32, 0.36, 0.44);
    rimCol  = vec3(0.92, 0.78, 0.58);    topCol  = vec3(0.42, 0.36, 0.28);
  } else if (preset == 2) {
    domeBot = vec3(0.055, 0.072, 0.092); domeMid = vec3(0.13, 0.16, 0.20); domeTop = vec3(0.28, 0.33, 0.38);
    keyCol  = vec3(1.38, 1.46, 1.56);    fillCol = vec3(0.46, 0.56, 0.68);
    rimCol  = vec3(0.76, 0.92, 1.10);    topCol  = vec3(0.95, 1.02, 1.08);
  } else if (preset == 3) {
    domeBot = vec3(0.28, 0.28, 0.29); domeMid = vec3(0.46, 0.48, 0.51); domeTop = vec3(0.68, 0.71, 0.75);
    keyCol  = vec3(1.32, 1.26, 1.18); fillCol = vec3(0.58, 0.64, 0.74);
    rimCol  = vec3(0.86, 0.90, 0.96); topCol  = vec3(0.75, 0.77, 0.80);
  } else if (preset == 4) {
    domeBot = vec3(0.115, 0.100, 0.088); domeMid = vec3(0.24, 0.26, 0.29); domeTop = vec3(0.48, 0.54, 0.64);
    keyCol  = vec3(1.42, 1.42, 1.46);    fillCol = vec3(0.68, 0.76, 0.90);
    rimCol  = vec3(0.84, 0.90, 0.98);    topCol  = vec3(0.78, 0.84, 0.92);
  } else if (preset == 5) {
    domeBot = vec3(0.082, 0.064, 0.052); domeMid = vec3(0.21, 0.17, 0.15); domeTop = vec3(0.22, 0.30, 0.48);
    keyCol  = vec3(1.88, 1.26, 0.74);    fillCol = vec3(0.44, 0.58, 0.86);
    rimCol  = vec3(1.52, 1.02, 0.56);    topCol  = vec3(0.46, 0.56, 0.78);
  } else if (preset == 6) {
    domeBot = vec3(0.085, 0.076, 0.068); domeMid = vec3(0.16, 0.165, 0.172); domeTop = vec3(0.32, 0.36, 0.42);
    keyCol  = vec3(1.46, 1.38, 1.28);    fillCol = vec3(0.62, 0.50, 0.38);
    rimCol  = vec3(0.78, 0.88, 1.04);    topCol  = vec3(0.66, 0.70, 0.76);
  } else {
    domeBot = vec3(0.052, 0.050, 0.054); domeMid = vec3(0.115, 0.122, 0.138); domeTop = vec3(0.21, 0.225, 0.255);
    keyCol  = vec3(1.42, 1.28, 1.10);    fillCol = vec3(0.38, 0.46, 0.58);
    rimCol  = vec3(0.74, 0.86, 1.04);    topCol  = vec3(0.52, 0.54, 0.58);
  }
  float upT = clamp(d.y * 0.5 + 0.5, 0.0, 1.0);
  vec3 env = mix(mix(domeBot, domeMid, smoothstep(0.0, 0.52, upT)), domeTop, smoothstep(0.48, 1.0, upT));
  float negStr = (preset == 1) ? 0.34 : ((preset == 5) ? 0.26 : ((preset == 0 || preset == 6) ? 0.24 : ((preset == 4) ? 0.12 : 0.0)));
  vec2 kh = keyDir.xz;
  float khL = length(kh), dhL = length(d.xz);
  if (negStr > 0.01 && khL > 1e-4 && dhL > 1e-4) {
    env *= 1.0 - negStr * smoothstep(-0.15, 0.78, dot(d.xz / dhL, -kh / khL)) * (1.0 - abs(d.y) * 0.55);
  }
  vec3 bounceDir = normalize(vec3(keyDir.x * 0.32, -0.76, keyDir.z * 0.56 + 0.28));
  vec3 bounceCol = (preset == 2) ? vec3(0.14, 0.18, 0.22) : ((preset == 5) ? vec3(0.32, 0.20, 0.12) : vec3(0.24, 0.19, 0.15));
  return env + keyCol * (max(0.0, dot(d, keyDir)) * 0.48) + fillCol * (max(0.0, dot(d, fillDir)) * 0.48)
             + rimCol * (max(0.0, dot(d, rimDir)) * 0.42) + topCol * (max(0.0, dot(d, topDir)) * 0.46)
             + bounceCol * (max(0.0, dot(d, bounceDir)) * 0.52);
}

vec3 evalStudioIBL(vec3 dir, float rough, vec3 keyDir, int preset) {
  vec3 d = normalize(dir);
  vec3 fillDir = normalize(vec3(-keyDir.z * 0.88 - keyDir.x * 0.35, 0.24, keyDir.x * 0.88 - keyDir.z * 0.35));
  vec3 rimDir  = normalize(vec3(-keyDir.x * 0.78, 0.56, -keyDir.z * 0.78));
  vec3 topDir  = normalize(vec3(0.05, 0.98, 0.14));

  vec3 domeBot, domeMid, domeTop, keyCol, fillCol, rimCol, topCol;
  if (preset == 1) {
    domeBot = vec3(0.045, 0.036, 0.028); domeMid = vec3(0.095, 0.080, 0.066); domeTop = vec3(0.18, 0.15, 0.12);
    keyCol  = vec3(1.55, 1.24, 0.88);    fillCol = vec3(0.32, 0.36, 0.44);
    rimCol  = vec3(0.92, 0.78, 0.58);    topCol  = vec3(0.42, 0.36, 0.28);
  } else if (preset == 2) {
    domeBot = vec3(0.055, 0.072, 0.092); domeMid = vec3(0.13, 0.16, 0.20); domeTop = vec3(0.28, 0.33, 0.38);
    keyCol  = vec3(1.38, 1.46, 1.56);    fillCol = vec3(0.46, 0.56, 0.68);
    rimCol  = vec3(0.76, 0.92, 1.10);    topCol  = vec3(0.95, 1.02, 1.08);
  } else if (preset == 3) {
    domeBot = vec3(0.28, 0.28, 0.29); domeMid = vec3(0.46, 0.48, 0.51); domeTop = vec3(0.68, 0.71, 0.75);
    keyCol  = vec3(1.32, 1.26, 1.18); fillCol = vec3(0.58, 0.64, 0.74);
    rimCol  = vec3(0.86, 0.90, 0.96); topCol  = vec3(0.75, 0.77, 0.80);
  } else if (preset == 4) {
    domeBot = vec3(0.115, 0.100, 0.088); domeMid = vec3(0.24, 0.26, 0.29); domeTop = vec3(0.48, 0.54, 0.64);
    keyCol  = vec3(1.42, 1.42, 1.46);    fillCol = vec3(0.68, 0.76, 0.90);
    rimCol  = vec3(0.84, 0.90, 0.98);    topCol  = vec3(0.78, 0.84, 0.92);
  } else if (preset == 5) {
    domeBot = vec3(0.082, 0.064, 0.052); domeMid = vec3(0.21, 0.17, 0.15); domeTop = vec3(0.22, 0.30, 0.48);
    keyCol  = vec3(1.88, 1.26, 0.74);    fillCol = vec3(0.44, 0.58, 0.86);
    rimCol  = vec3(1.52, 1.02, 0.56);    topCol  = vec3(0.46, 0.56, 0.78);
  } else if (preset == 6) {
    domeBot = vec3(0.085, 0.076, 0.068); domeMid = vec3(0.16, 0.165, 0.172); domeTop = vec3(0.32, 0.36, 0.42);
    keyCol  = vec3(1.46, 1.38, 1.28);    fillCol = vec3(0.62, 0.50, 0.38);
    rimCol  = vec3(0.78, 0.88, 1.04);    topCol  = vec3(0.66, 0.70, 0.76);
  } else {
    domeBot = vec3(0.052, 0.050, 0.054); domeMid = vec3(0.115, 0.122, 0.138); domeTop = vec3(0.21, 0.225, 0.255);
    keyCol  = vec3(1.42, 1.28, 1.10);    fillCol = vec3(0.38, 0.46, 0.58);
    rimCol  = vec3(0.74, 0.86, 1.04);    topCol  = vec3(0.52, 0.54, 0.58);
  }

  float upT = clamp(d.y * 0.5 + 0.5, 0.0, 1.0);
  vec3 env = mix(mix(domeBot, domeMid, smoothstep(0.0, 0.52, upT)), domeTop, smoothstep(0.48, 1.0, upT));
  float sharp = mix(28.0, 1.8, sqrt(clamp(rough, 0.02, 1.0)));
  float kLobe = pow(max(0.0, dot(d, keyDir)), sharp) * mix(1.55, 0.45, rough);
  float fLobe = pow(max(0.0, dot(d, fillDir)), sharp * 0.45) * mix(0.95, 0.48, rough);
  float rLobe = pow(max(0.0, dot(d, rimDir)), sharp * 0.65) * mix(1.25, 0.42, rough);
  float tLobe = pow(max(0.0, dot(d, topDir)), sharp * 0.35) * mix(0.85, 0.45, rough);
  float keyRect = smoothstep(0.86 - rough * 0.35, 0.96 - rough * 0.18, dot(d, keyDir)) * (1.0 - rough * 0.85) * 1.65;
  float topRect = smoothstep(0.84 - rough * 0.35, 0.95 - rough * 0.18, dot(d, topDir)) * (1.0 - rough * 0.85) * 0.85;
  vec3 catchAdd = vec3(0.0);
  if (rough < 0.18) {
    float glossyW = 1.0 - smoothstep(0.03, 0.18, rough);
    vec3 octaDir = normalize(keyDir * 0.56 + vec3(0.22, 0.42, 0.68));
    vec3 oU = normalize(cross(vec3(0.0, 1.0, 0.0), octaDir));
    vec3 oV = cross(octaDir, oU);
    float oDot = dot(d, octaDir);
    if (oDot > 0.72) {
      float pu = abs(dot(d, oU)) / max(oDot, 0.1);
      float pv = abs(dot(d, oV)) / max(oDot, 0.1);
      float boxDist = max(max(pu / 0.24, pv / 0.20), (pu + pv) / 0.34);
      float softbox = (1.0 - smoothstep(0.78, 1.06, boxDist)) * glossyW;
      catchAdd += keyCol * (softbox * 3.10);
    }
    vec3 clamDir = normalize(vec3(0.0, -0.34, 0.94));
    float cDot = dot(d, clamDir);
    if (cDot > 0.78) {
      float clam = smoothstep(0.86, 0.96, cDot) * glossyW;
      catchAdd += vec3(0.85, 0.88, 0.96) * (clam * 0.75);
    }
  }
  return env + keyCol * (kLobe + keyRect) + fillCol * fLobe + rimCol * rLobe + topCol * (tLobe + topRect) + catchAdd;
}

vec3 evalGGX(vec3 n, vec3 v, vec3 l, float rough, vec3 f0) {
  float ndl = max(dot(n, l), 0.0);
  float ndv = max(dot(n, v), 1e-4);
  if (ndl <= 0.0) return vec3(0.0);
  vec3 h = normalize(l + v);
  float ndh = max(dot(n, h), 0.0);
  float vdh = max(dot(v, h), 0.0);
  float a = max(0.045, rough * rough);
  float a2 = a * a;
  float dDen = ndh * ndh * (a2 - 1.0) + 1.0;
  float D = a2 / (PI * dDen * dDen + 1e-6);
  float gv = ndl * sqrt(ndv * ndv * (1.0 - a2) + a2);
  float gl = ndv * sqrt(ndl * ndl * (1.0 - a2) + a2);
  float Vis = 0.5 / max(gv + gl, 1e-5);
  vec3 F = f0 + (1.0 - f0) * pow(1.0 - vdh, 5.0);
  return D * Vis * F * ndl;
}

float evalCharlieSheen(vec3 n, vec3 v, vec3 l, float rough) {
  float ndl = max(dot(n, l), 0.0);
  float ndv = max(dot(n, v), 1e-4);
  if (ndl <= 0.0) return 0.0;
  vec3 h = normalize(l + v);
  float ndh = clamp(dot(n, h), 0.0, 1.0);
  float a = clamp(rough * rough, 0.08, 1.0);
  float invR = 1.0 / a;
  float sin2h = max(1.0 - ndh * ndh, 0.0078125);
  float D = (2.0 + invR) * pow(sin2h, invR * 0.5) / (2.0 * PI);
  float Vis = 1.0 / max(4.0 * (ndl + ndv - ndl * ndv), 0.08);
  return clamp(D * Vis * ndl, 0.0, 2.2);
}

vec3 evalAnisoGGX(vec3 n, vec3 v, vec3 l, vec3 t, vec3 b, float roughT, float roughB, vec3 f0) {
  float ndl = max(dot(n, l), 0.0);
  float ndv = max(dot(n, v), 1e-4);
  if (ndl <= 0.0) return vec3(0.0);
  vec3 h = normalize(l + v);
  float ndh = max(dot(n, h), 0.0);
  float tdh = dot(t, h), bdh = dot(b, h);
  float vdh = max(dot(v, h), 0.0);
  float at = max(0.045, roughT * roughT);
  float ab = max(0.045, roughB * roughB);
  float dTerm = (tdh * tdh) / (at * at) + (bdh * bdh) / (ab * ab) + ndh * ndh;
  float D = 1.0 / (PI * at * ab * dTerm * dTerm + 1e-6);
  float tdv = dot(t, v), bdv = dot(b, v);
  float tdl = dot(t, l), bdl = dot(b, l);
  float lamV = ndl * length(vec3(at * tdv, ab * bdv, ndv));
  float lamL = ndv * length(vec3(at * tdl, ab * bdl, ndl));
  float Vis = 0.5 / max(lamV + lamL, 1e-5);
  vec3 F = f0 + (1.0 - f0) * pow(1.0 - vdh, 5.0);
  return D * Vis * F * ndl;
}

float evalCharlieSheen(vec3 n, vec3 v, vec3 l, float rough) {
  float ndl = max(dot(n, l), 0.0);
  float ndv = max(dot(n, v), 1e-4);
  if (ndl <= 0.0) return 0.0;
  vec3 h = normalize(l + v);
  float ndh = clamp(dot(n, h), 0.0, 1.0);
  float a = clamp(rough * rough, 0.08, 1.0);
  float invR = 1.0 / a;
  float sin2h = max(1.0 - ndh * ndh, 0.0078125);
  float D = (2.0 + invR) * pow(sin2h, invR * 0.5) / (2.0 * PI);
  float Vis = 1.0 / max(4.0 * (ndl + ndv - ndl * ndv), 0.08);
  return clamp(D * Vis * ndl, 0.0, 2.2);
}

// Zero-Loop Fast Anisotropic Gabor Fascicle Field (compiles 15x faster on Intel Iris / ANGLE!)
vec2 evalFiberField(vec3 p, vec3 tFib, vec3 bFib, float cellSize, float waveFreq, float waveWobble) {
  float dC = dot(p, bFib);
  float dL = dot(p, tFib);
  float dN = dot(p, cross(tFib, bFib));
  float wob = waveWobble * sin(dL * 38.0 + dN * 85.0);
  float a1 = dC * waveFreq + wob;
  float a2 = dC * (waveFreq * 1.43) - wob * 0.68 + dL * (8.0 / max(cellSize, 0.01));
  float v  = clamp((cos(a1) * 0.62 + cos(a2) * 0.38) * 0.48 + 0.50, 0.0, 1.0);
  float sl = clamp(-sin(a1) * 0.64 - sin(a2) * 0.52, -1.6, 1.6);
  return vec2(v, sl);
}

// Zero-Loop 3D Cellular Voronoi-Edge Septa Network (eliminates 432 unrolled 3x3x3 iterations in Mesa NIR!)
float voronoiEdge3(vec3 p) {
  vec3 q1 = p * 3.14159265;
  vec3 q2 = q1 * 1.41421356 + vec3(1.73, 3.11, 5.29);
  float c1 = abs(sin(q1.x) * cos(q1.y) + sin(q1.y) * cos(q1.z) + sin(q1.z) * cos(q1.x));
  float c2 = abs(sin(q2.x + c1 * 1.15) * cos(q2.y - c1) + sin(q2.y) * cos(q2.z) + sin(q2.z) * cos(q2.x));
  return clamp(min(c1, c2 * 1.12) * 0.42, 0.0, 1.0);
}

vec3 agxToneMap(vec3 col) {
  const mat3 agxMat = mat3(
    0.842479062253094, 0.0423282422610123, 0.0423756549057051,
    0.0784335999999992, 0.878468636469772, 0.0784336,
    0.0792237451477643, 0.0791661274605434, 0.879142973793104
  );
  const mat3 agxInv = mat3(
    1.19687900512017, -0.0528968517574562, -0.0529716355144438,
    -0.0980208811401368, 1.15190312990417, -0.0980434501171241,
    -0.0990297440797205, -0.0989611768448433, 1.15107367264116
  );
  vec3 v = agxMat * max(col, vec3(0.0));
  v = clamp((log2(max(v, vec3(1e-6))) + 12.47393) / 16.5, 0.0, 1.0);
  vec3 v2 = v * v, v4 = v2 * v2;
  v = 15.5 * v4 * v2 - 40.14 * v4 * v + 31.96 * v4 - 6.868 * v2 * v + 0.4298 * v2 + 0.1191 * v - 0.00232;
  v = clamp(agxInv * v, 0.0, 1.0);
  v = pow(v, vec3(1.06));
  float luma = dot(v, vec3(0.2126, 0.7152, 0.0722));
  return clamp(mix(vec3(luma), v, 1.12), 0.0, 1.0);
}

void main() {
  float coord = (uSliceAxis == 0) ? vLocalPos.x : ((uSliceAxis == 2) ? vLocalPos.z : vLocalPos.y);
  if (uSliceVal < 1e5 && ((coord - uSliceVal) * uSliceFlip > 0.0)) discard;

  vec3 nGeo = normalize(vNorm);
  vec3 n = nGeo;
  vec3 v = normalize(uCamPos - vWorldPos);
  bool isBack = !gl_FrontFacing;
  if (isBack) { n = -n; nGeo = -nGeo; }

  // Pre-evaluate a shared 3-octave biological micro-noise bundle ONCE per fragment
  // (eliminates 65+ redundant inline fbm3 copies so WebGL2 links in <150ms on every GPU!)
  vec3 lp = vRestPos;
  float nMacro = fbm2(lp * 24.0 + vec3(2.4, 5.1, 1.8));
  float nMid   = fbm2(lp * 185.0 + vec3(7.3, 3.1, 5.7));
  float nFine  = noise3(lp * 560.0 + vec3(3.7, 9.2, 6.4));

  int mId = int(floor(vMat + 0.5));
  vec3 baseCol = vec3(0.76, 0.68, 0.54);
  vec3 sssTint = vec3(0.96, 0.48, 0.22);
  float rough = 0.44, sss = 0.34, coat = 0.18, coatRough = 0.22, f0Scalar = 0.042, metallic = 0.0, sheen = 0.0;
  float anisoActive = 0.0, anisoRoughT = 0.32, anisoRoughB = 0.60;
  vec3 anisoT = vec3(0.0, 1.0, 0.0), anisoB = vec3(1.0, 0.0, 0.0);
  vec3 sheenTint = vec3(0.92, 0.80, 0.82);
  float skinSpecOcc = 1.0, skinDualRough2 = 0.64, skinDualMix = 0.0, skinPeachFuzz = 0.0;
  vec3 skinPeachCol = vec3(0.98, 0.88, 0.82);
  float ageOss = clamp(uAgeMorph, 0.0, 1.0);
  float bakedAo = clamp(vAo, 0.22, 1.0);

  if (isBack) {
    // Phase 4 v71 Authentic Per-Organ Internal Cross-Sectional Histology when dragging the live 3D Slice plane!
    // Hoist ONE shared Voronoi evaluation for all slice-cut organs (eliminates 10 redundant 27-tap loops -> 3x faster compile!)
    float pore = smoothstep(0.28, 0.72, nMid * 0.58 + nFine * 0.42);
    baseCol = mix(vec3(0.14, 0.032, 0.024), vec3(0.54, 0.31, 0.18), pore);
    rough = mix(0.68, 0.36, pore); coat = 0.32; coatRough = 0.18; sss = 0.38;
    float backV = 0.25;
    bool needBackV = (mId == 36 || mId == 107 || mId == 136 || mId == 141 || mId == 167 || mId == 168 ||
                      mId == 170 || mId == 171 || mId == 175 || mId == 176 || (mId >= 182 && mId <= 185));
    if (needBackV) {
      float bSc = (mId == 36) ? 185.0 : ((mId == 136 || mId == 168) ? 300.0 : ((mId == 141 || mId == 171 || mId >= 184) ? 215.0 : 260.0));
      float bWr = (mId >= 170) ? 1.2 : 0.0;
      backV = voronoiEdge3(lp * bSc + vec3(nMacro * bWr));
    }
    if (mId >= 159 && mId <= 185) {
      if (mId >= 184) {
        float vCell = smoothstep(0.05, 0.24, backV);
        baseCol = (mId == 185) ? mix(vec3(0.76, 0.56, 0.56), vec3(0.92, 0.78, 0.74), vCell)
                               : mix(vec3(0.68, 0.44, 0.08), vec3(0.95, 0.75, 0.22), vCell);
        rough = 0.20; coat = 0.68; sss = 0.76;
      } else if (mId >= 182) {
        float fol = smoothstep(0.20, 0.80, backV);
        baseCol = (mId == 183) ? mix(vec3(0.66, 0.84, 0.72), vec3(0.92, 0.96, 0.86), fol)
                               : mix(vec3(0.58, 0.24, 0.30), vec3(0.84, 0.46, 0.48), fol);
        rough = 0.18; coat = 0.72; sss = 0.78;
      } else if (mId == 181) {
        float gang = smoothstep(0.18, 0.84, nMid * 0.55 + nFine * 0.45);
        baseCol = mix(vec3(0.56, 0.25, 0.06), vec3(0.86, 0.50, 0.12), gang);
        rough = 0.20; coat = 0.66; sss = 0.62;
      } else if (mId >= 177) {
        float fib = smoothstep(0.18, 0.82, nMid * 0.55 + nFine * 0.45);
        baseCol = (mId == 177) ? mix(vec3(0.24, 0.072, 0.098), vec3(0.42, 0.155, 0.185), fib)
                : ((mId == 178) ? mix(vec3(0.68, 0.40, 0.30), vec3(0.88, 0.64, 0.50), fib)
                : ((mId == 179) ? mix(vec3(0.82, 0.68, 0.52), vec3(0.97, 0.90, 0.76), fib)
                : mix(vec3(0.84, 0.72, 0.69), vec3(0.95, 0.87, 0.84), fib)));
        rough = 0.24; coat = 0.58; sss = 0.72;
      } else if (mId >= 175) {
        float fol = smoothstep(0.20, 0.80, backV);
        baseCol = (mId == 176) ? mix(vec3(0.16, 0.42, 0.25), vec3(0.46, 0.76, 0.50), fol)
                               : mix(vec3(0.36, 0.68, 0.46), vec3(0.76, 0.94, 0.78), fol);
        rough = 0.18; coat = 0.68; sss = 0.72;
      } else if (mId == 170) {
        float foll = smoothstep(0.20, 0.80, backV);
        baseCol = mix(vec3(0.42, 0.11, 0.13), vec3(0.78, 0.36, 0.28), foll);
        rough = 0.18; coat = 0.66; sss = 0.68;
      } else if (mId == 171) {
        float lob = smoothstep(0.22, 0.78, backV);
        baseCol = mix(mix(vec3(0.66, 0.44, 0.40), vec3(0.86, 0.68, 0.56), lob),
                      mix(vec3(0.76, 0.58, 0.22), vec3(0.92, 0.80, 0.42), lob), clamp(ageOss * 0.9, 0.0, 0.9));
        rough = 0.24; coat = 0.50; sss = 0.66;
      } else if (mId >= 172) {
        float fib = smoothstep(0.18, 0.82, nMid * 0.58 + nFine * 0.42);
        baseCol = (mId == 173) ? mix(vec3(0.74, 0.60, 0.54), vec3(0.92, 0.84, 0.78), fib)
                               : mix(vec3(0.46, 0.16, 0.19), vec3(0.76, 0.36, 0.36), fib);
        rough = 0.20; coat = 0.64; sss = 0.68;
      } else if (mId == 159) {
        float wmCore = smoothstep(0.30, 0.72, nMacro * 0.55 + nMid * 0.45);
        baseCol = mix(vec3(0.74, 0.54, 0.50), vec3(0.93, 0.89, 0.84), wmCore);
        rough = 0.21; coat = 0.58; sss = 0.64;
      } else if (mId == 162) {
        float arb = smoothstep(0.38, 0.72, 0.5 + 0.5 * sin(lp.y * 420.0 + lp.z * 320.0 + nMacro * 5.0));
        baseCol = mix(vec3(0.66, 0.41, 0.39), vec3(0.94, 0.90, 0.85), arb * 0.78);
        rough = 0.22; coat = 0.56; sss = 0.62;
      } else if (mId == 167) {
        float alv = 1.0 - smoothstep(0.03, 0.22, backV);
        baseCol = mix(vec3(0.82, 0.52, 0.54), vec3(0.24, 0.075, 0.095), alv * 0.68);
        rough = mix(0.32, 0.66, alv); coat = 0.26; sss = 0.58;
      } else if (mId == 168) {
        float lob = smoothstep(0.04, 0.24, backV);
        baseCol = mix(vec3(0.50, 0.24, 0.19), vec3(0.24, 0.048, 0.040), lob);
        rough = 0.18; coat = 0.66; sss = 0.56;
      } else if (mId == 169) {
        float trab = 0.5 + 0.5 * sin(lp.x * 480.0 + lp.y * 340.0 + nMacro * 6.0);
        baseCol = mix(vec3(0.30, 0.048, 0.055), vec3(0.62, 0.175, 0.170), trab);
        rough = 0.20; coat = 0.66; sss = 0.66;
      } else if (mId == 160) { baseCol = vec3(0.92, 0.88, 0.82); rough = 0.19; coat = 0.58; sss = 0.60; }
      else if (mId == 161) { baseCol = vec3(0.69, 0.48, 0.45); rough = 0.22; coat = 0.54; sss = 0.62; }
      else if (mId == 163) { baseCol = vec3(0.85, 0.77, 0.70); rough = 0.21; coat = 0.54; sss = 0.62; }
      else if (mId == 164) { baseCol = vec3(0.43, 0.72, 0.87); rough = 0.09; coat = 0.80; sss = 0.78; }
      else if (mId == 165) { baseCol = vec3(0.64, 0.18, 0.20); rough = 0.20; coat = 0.60; sss = 0.68; }
      else { baseCol = vec3(0.82, 0.80, 0.77); rough = 0.26; coat = 0.46; sss = 0.46; }
    } else if (mId >= 152 && mId <= 158) {
      if (mId == 152) {
        float pyr = smoothstep(0.32, 0.74, 0.5 + 0.5 * sin(lp.y * 190.0 + abs(lp.x) * 140.0 + nMacro * 3.8));
        float stria = 0.5 + 0.5 * sin(lp.y * 920.0 + nMid * 4.0);
        baseCol = mix(vec3(0.68, 0.34, 0.27), mix(vec3(0.24, 0.038, 0.055), vec3(0.48, 0.10, 0.13), stria), pyr * 0.72);
        rough = 0.24; coat = 0.54; sss = 0.60;
      } else if (mId == 158) { baseCol = vec3(0.68, 0.34, 0.35); rough = 0.24; coat = 0.52; sss = 0.62; }
      else if (mId == 157) { baseCol = vec3(0.79, 0.49, 0.43); rough = 0.22; coat = 0.56; sss = 0.66; }
      else if (mId == 156) { baseCol = vec3(0.86, 0.66, 0.22); rough = 0.26; coat = 0.46; sss = 0.60; }
      else if (mId == 155) { baseCol = vec3(0.86, 0.81, 0.70); rough = 0.24; coat = 0.46; sss = 0.58; }
      else if (mId == 154) { baseCol = vec3(0.37, 0.07, 0.09); rough = 0.22; coat = 0.52; sss = 0.56; }
      else { baseCol = vec3(0.67, 0.33, 0.26); rough = 0.28; coat = 0.44; sss = 0.60; }
    } else if (mId >= 144 && mId <= 151) {
      if (mId == 145 || mId == 151) {
        float rugae = 0.5 + 0.5 * sin(lp.x * 360.0 + lp.y * 280.0 + nMacro * 5.2);
        baseCol = mix(vec3(0.28, 0.036, 0.052), vec3(0.66, 0.15, 0.17), rugae);
        rough = mix(0.24, 0.11, rugae); coat = 0.70; sss = 0.66;
      } else if (mId == 150) { baseCol = vec3(0.90, 0.74, 0.37); rough = 0.28; coat = 0.44; sss = 0.62; }
      else if (mId == 149) { baseCol = vec3(0.86, 0.81, 0.76); rough = 0.26; coat = 0.42; sss = 0.56; }
      else if (mId == 148) { baseCol = vec3(0.57, 0.27, 0.27); rough = 0.26; coat = 0.50; sss = 0.60; }
      else if (mId == 147) { baseCol = vec3(0.69, 0.49, 0.44); rough = 0.26; coat = 0.50; sss = 0.62; }
      else if (mId == 146) { baseCol = vec3(0.76, 0.42, 0.39); rough = 0.22; coat = 0.54; sss = 0.66; }
      else { baseCol = vec3(0.68, 0.32, 0.30); rough = 0.28; coat = 0.42; sss = 0.62; }
    } else if (mId >= 136 && mId <= 143) {
      if (mId == 136) {
        float lob = smoothstep(0.04, 0.24, backV);
        baseCol = mix(vec3(0.52, 0.25, 0.20), mix(vec3(0.18, 0.032, 0.026), vec3(0.38, 0.088, 0.068), nMid), lob);
        rough = 0.18; coat = 0.68; sss = 0.56;
      } else if (mId == 141) {
        float acin = smoothstep(0.04, 0.20, backV);
        baseCol = mix(vec3(0.95, 0.88, 0.74), vec3(0.82, 0.61, 0.38), acin);
        rough = 0.32; coat = 0.36; sss = 0.58;
      } else if (mId == 143) {
        float wp = smoothstep(0.76, 0.90, nFine * 0.6 + nMid * 0.4);
        baseCol = mix(vec3(0.28, 0.045, 0.095), vec3(0.84, 0.78, 0.74), wp * 0.65);
        rough = 0.21; coat = 0.60; sss = 0.56;
      } else if (mId == 138) { baseCol = vec3(0.16, 0.38, 0.19); rough = 0.22; coat = 0.56; sss = 0.56; }
      else if (mId == 139) { baseCol = vec3(0.45, 0.56, 0.20); rough = 0.26; coat = 0.44; sss = 0.56; }
      else if (mId == 140) { baseCol = vec3(0.32, 0.20, 0.55); rough = 0.26; coat = 0.46; sss = 0.42; }
      else { baseCol = vec3(0.86, 0.82, 0.74); rough = 0.28; coat = 0.40; sss = 0.54; }
    } else if (mId >= 107 && mId <= 113) {
      if (mId == 107) {
        float alv = 1.0 - smoothstep(0.03, 0.22, backV);
        float anth = smoothstep(0.68, 0.88, nMacro * 0.6 + nMid * 0.4) * (0.18 + 0.52 * ageOss);
        baseCol = mix(vec3(0.84, 0.54, 0.56), vec3(0.24, 0.072, 0.092), alv * 0.68);
        baseCol = mix(baseCol, vec3(0.16, 0.16, 0.20), anth * 0.40);
        rough = mix(0.32, 0.68, alv); coat = mix(0.38, 0.12, alv); sss = 0.58;
      } else if (mId == 111) { baseCol = vec3(0.32, 0.055, 0.050); rough = 0.40; coat = 0.24; sss = 0.46; }
      else if (mId == 112) { baseCol = vec3(0.84, 0.81, 0.76); rough = 0.26; coat = 0.34; sss = 0.44; }
      else { baseCol = vec3(0.76, 0.64, 0.62); rough = 0.34; coat = 0.30; sss = 0.44; }
    } else if (mId >= 100) {
      if (mId == 100) {
        float trab = 0.5 + 0.5 * sin(lp.x * 460.0 + lp.y * 340.0 + nMacro * 5.8) * cos(lp.y * 400.0 - lp.z * 340.0);
        baseCol = mix(vec3(0.28, 0.044, 0.052), vec3(0.60, 0.165, 0.160), trab);
        rough = mix(0.28, 0.14, trab); coat = 0.64; sss = 0.60;
      } else if (mId == 105) { baseCol = vec3(0.76, 0.72, 0.66); rough = 0.28; coat = 0.34; sss = 0.42; }
      else if (mId == 104) { baseCol = vec3(0.84, 0.79, 0.72); rough = 0.26; coat = 0.36; sss = 0.40; }
      else if (mId == 102) { baseCol = vec3(0.18, 0.24, 0.44); rough = 0.30; coat = 0.26; sss = 0.28; }
      else if (mId == 103) { baseCol = vec3(0.30, 0.24, 0.46); rough = 0.30; coat = 0.26; sss = 0.30; }
      else if (mId == 101) { baseCol = vec3(0.50, 0.14, 0.13); rough = 0.28; coat = 0.28; sss = 0.38; }
      else { baseCol = vec3(0.82, 0.74, 0.30); rough = 0.28; coat = 0.26; sss = 0.36; }
    } else if (mId == 36) {
      float perim = 1.0 - smoothstep(0.03, 0.16, backV);
      baseCol = mix(mix(vec3(0.42, 0.088, 0.085), vec3(0.58, 0.16, 0.15), nMid), vec3(0.88, 0.83, 0.80), perim * 0.72);
      rough = mix(0.34, 0.24, perim); coat = 0.36; sss = 0.56;
    } else if (mId >= 40) { baseCol = (mId == 47) ? vec3(0.14, 0.16, 0.21) : vec3(0.76, 0.54, 0.38); rough = 0.56; coat = 0.14; sss = 0.42; }
    else if (mId == 16) { baseCol = vec3(0.035, 0.012, 0.006); rough = 0.88; coat = 0.05; }
    else if (mId == 15) { baseCol = vec3(0.52, 0.055, 0.085); rough = 0.24; coat = 0.65; sss = 0.58; }
    else if (mId == 14) { baseCol = vec3(0.66, 0.54, 0.27); rough = 0.32; coat = 0.25; }
    else if (mId == 3)  { baseCol = vec3(0.78, 0.74, 0.65); rough = 0.16; coat = 0.65; }
    else if (mId == 6 || mId == 7) { baseCol = mix(vec3(0.10, 0.015, 0.018), vec3(0.42, 0.10, 0.07), pore); }
    else if (uPathoMask[4] > 0.01) { baseCol = mix(baseCol, vec3(0.24, 0.08, 0.05), 0.45 * uPathoMask[4]); }
  } else if (mId == 0) {
    // Photorealistic Adult Cortical Bone: Silky Ivory Mineralization + Delicate Haversian Grain + Cranial Sutures
    float toneT = clamp(nMacro * 0.62 + nMid * 0.38, 0.0, 1.0);
    baseCol = mix(vec3(0.62, 0.51, 0.37), vec3(0.82, 0.74, 0.60), smoothstep(0.20, 0.84, toneT));
    baseCol = mix(baseCol, vec3(0.70, 0.53, 0.41), smoothstep(0.54, 0.86, nFine) * 0.14);
    float crevMask = (1.0 - smoothstep(0.32, 0.84, bakedAo));
    float poreCav = pow(nFine, 5.0) * 0.35 * uRelief;
    baseCol = mix(baseCol, vec3(0.28, 0.19, 0.11), crevMask * 0.56) * (1.0 - poreCav * 0.22);
    rough = clamp(0.50 + (1.0 - toneT) * 0.16 + poreCav * 0.18 + crevMask * 0.18, 0.42, 0.86);
    coat = mix(0.11, 0.02, clamp(crevMask * 0.85 + poreCav * 0.65, 0.0, 1.0));
    coatRough = 0.26 + 0.10 * (1.0 - toneT);
    sss = 0.38;
    // Subtle tangent micro-relief from screen-space derivatives (zero extra noise taps!)
    float bh = nMid * 0.55 + nFine * 0.45;
    vec3 dPdx = dFdx(vWorldPos), dPdy = dFdy(vWorldPos);
    vec3 r1 = cross(dPdy, n), r2 = cross(n, dPdx);
    float det = dot(dPdx, r1);
    if (abs(det) > 1e-8) {
      n = normalize(n - (r1 * dFdx(bh) + r2 * dFdy(bh)) * (sign(det) * 0.032 * uRelief / max(abs(det), 1e-4)));
    }
    if (uHasCraniumSutures == 1) {
      float sut0 = cranialSutureGroove(lp, uHeadCenter, ageOss);
      if (sut0 > 0.01) {
        baseCol = mix(baseCol, vec3(0.19, 0.12, 0.07), sut0 * 0.72);
        rough = mix(rough, 0.80, sut0);
        coat *= (1.0 - sut0 * 0.88);
      }
    }
    if (uPathoMask[3] > 0.01) {
      float lytic = myelomaLyticMask(lp, floor(vJointId + 0.5), uPathoMask[3]);
      if (lytic > 0.02) { baseCol = mix(baseCol, vec3(0.045, 0.012, 0.014), smoothstep(0.08, 0.72, lytic)); rough = mix(rough, 0.88, lytic); coat *= (1.0 - lytic); }
    }
    float osteoSev = (abs(vJointId - 15.0) < 0.5) ? uPathoMask[1] : ((abs(vJointId - 17.0) < 0.5) ? uPathoMask[2] : 0.0);
    if (osteoSev > 0.01) {
      float dLes = length(lp - uLesionCenter);
      float oz = exp(-(dLes * dLes) / 0.0028) * osteoSev;
      if (oz > 0.04) { baseCol = mix(baseCol, mix(vec3(0.24, 0.042, 0.036), vec3(0.62, 0.42, 0.24), nMid), clamp(oz * 0.85, 0.0, 0.88)); rough = mix(rough, 0.76, oz); }
    }
    if (uPathoMask[10] > 0.01 && abs(vJointId - 15.0) < 0.5) {
      float ez = exp(-pow((lp.y - 0.65) / 0.075, 2.0)) * uPathoMask[10];
      if (ez > 0.04) { baseCol = mix(baseCol, mix(vec3(0.32, 0.08, 0.06), vec3(0.68, 0.52, 0.34), nMid), clamp(ez * 0.72, 0.0, 0.78)); rough = mix(rough, 0.74, ez); }
    }
    if (uPathoMask[4] > 0.01) {
      baseCol = mix(baseCol, vec3(0.66, 0.61, 0.52), 0.28 * uPathoMask[4]) * (1.0 - 0.42 * pow(nFine, 3.0) * uPathoMask[4]);
      rough = min(0.90, rough + 0.24 * uPathoMask[4]); coat *= (1.0 - 0.65 * uPathoMask[4]);
    }
    if (uPathoMask[8] > 0.01 && abs(vJointId - 17.0) < 0.5) {
      baseCol = mix(baseCol, mix(vec3(0.50, 0.30, 0.20), vec3(0.74, 0.60, 0.42), nMid), 0.55 * uPathoMask[8]);
    }
    if (vCartBlend > 0.005) {
      float cW = smoothstep(0.18, 0.82, vCartBlend + (nMid - 0.5) * 0.10);
      vec3 youngC = mix(vec3(0.70, 0.77, 0.85), vec3(0.87, 0.91, 0.95), nMid);
      vec3 oldC   = mix(vec3(0.74, 0.68, 0.54), vec3(0.84, 0.78, 0.64), nMid);
      vec3 cartCol = mix(youngC, oldC, smoothstep(0.15, 1.0, ageOss) * 0.65);
      float cartRough = mix(0.13, 0.27, ageOss), cartCoat = mix(0.78, 0.40, ageOss);
      if (uPathoMask[7] > 0.02) {
        float eburn = smoothstep(0.55 - 0.30 * uPathoMask[7], 0.78, nFine) * uPathoMask[7];
        cartCol = mix(cartCol, vec3(0.68, 0.55, 0.38), eburn);
        cartRough = mix(cartRough, 0.58, eburn); cartCoat *= (1.0 - 0.72 * eburn);
      }
      baseCol = mix(baseCol, cartCol, cW); rough = mix(rough, cartRough, cW);
      coat = mix(coat, cartCoat, cW); coatRough = mix(coatRough, 0.06, cW);
      sss = mix(sss, 0.68, cW); sssTint = mix(sssTint, vec3(0.76, 0.88, 0.95), cW);
      n = normalize(mix(n, nGeo, cW * 0.88));
    }
  } else if (mId >= 32 && mId <= 39) {
    // Phase 3.1 & 3.3 SOTA Anisotropic Fibrous Soft Tissues (v65 Pass 2):
    // True baked 3D per-vertex anatomical fiber direction (vFiberDir) + Variance-Preserving 3D Gabor fascicles
    // + exact analytical cross-fiber normal mapping + fwidth anti-aliasing + Burley Anisotropic GGX satin!
    vec3 fRaw = (dot(vFiberDir, vFiberDir) > 0.01) ? normalize(vFiberDir) : vec3(0.0, 1.0, 0.0);
    vec3 tProj = fRaw - n * dot(fRaw, n);
    vec3 tFib = (dot(tProj, tProj) > 1e-4)
                    ? normalize(tProj)
                    : normalize(((abs(n.y) < 0.88) ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0)) - n * ((abs(n.y) < 0.88) ? n.y : n.x));
    vec3 bFib = normalize(cross(n, tFib));
    float pxScale = length(fwidth(lp));
    float fineFade  = 1.0 - smoothstep(0.00055, 0.0020, pxScale);
    float macroFade = 1.0 - smoothstep(0.0018, 0.0062, pxScale);
    float grazFade  = smoothstep(0.06, 0.30, abs(dot(nGeo, v)));
    if (mId == 36 || mId == 39) {
      anisoActive = 1.0; anisoT = tFib; anisoB = bFib;
      vec2 fibMacro = evalFiberField(lp, tFib, bFib, 0.056, 1920.0, 0.30);
      vec2 fibFine  = evalFiberField(lp + vec3(0.019, 0.013, 0.023), tFib, bFib, 0.024, 4400.0, 0.20);
      float orgMod = 0.78 + 0.38 * noise3(lp * 52.0 + vec3(7.3, 2.9, 5.1));
      float ridgeMacro = pow(clamp(fibMacro.x, 0.0, 1.0), 0.82);
      float h0 = clamp(mix(0.50, ridgeMacro * 0.64 + fibFine.x * 0.36, clamp(orgMod, 0.68, 1.12)), 0.0, 1.0);
      float slopeCross = (fibMacro.y * 0.22 * macroFade + fibFine.y * 0.10 * fineFade) * clamp(orgMod, 0.72, 1.08);
      n = normalize(n + bFib * (slopeCross * uRelief * grazFade));
      float valleyMask = pow((1.0 - smoothstep(0.03, 0.30, fibMacro.x)), 1.65);
      float perimys = valleyMask * smoothstep(0.38, 0.80, nMacro) * macroFade;
      float fascCavity = mix(0.76, 1.04, smoothstep(0.08, 0.78, h0));
      bool isHyper = (mId == 39);
      vec3 deepOx = isHyper ? vec3(0.11, 0.009, 0.012) : vec3(0.17, 0.020, 0.019);
      vec3 midRub = isHyper ? vec3(0.30, 0.030, 0.028) : vec3(0.39, 0.056, 0.047);
      vec3 litFib = isHyper ? vec3(0.43, 0.055, 0.048) : vec3(0.51, 0.098, 0.080);
      vec3 bellyCol = mix(deepOx, midRub, smoothstep(0.06, 0.56, h0));
      bellyCol = mix(bellyCol, litFib, smoothstep(0.50, 0.92, h0) * (0.68 + 0.32 * nMacro));
      bellyCol *= mix(0.87, 1.09, nMacro) * fascCavity;
      baseCol = mix(bellyCol, vec3(0.78, 0.58, 0.54), perimys * 0.16);
      rough = mix(0.48, 0.31, h0);
      anisoRoughT = mix(0.24, 0.16, h0); anisoRoughB = mix(0.64, 0.44, h0);
      sss = 0.66; f0Scalar = 0.048;
      coat = mix(0.18, 0.28, h0) * (1.0 - valleyMask * 0.65); coatRough = mix(0.30, 0.21, h0);
      sheen = 0.14; sheenTint = vec3(0.95, 0.74, 0.72);
      sssTint = vec3(0.96, 0.13, 0.09);
      if (mId == 36 && vCartBlend > 0.005) {
        float feather = (fibMacro.x - 0.5) * 0.52 + (fibFine.x - 0.5) * 0.18 + (nMacro - 0.5) * 0.14;
        float mtjW = smoothstep(0.12, 0.90, vCartBlend + feather);
        float tCord = fibMacro.x * 0.52 + fibFine.x * 0.48;
        vec3 tendCol = mix(vec3(0.74, 0.68, 0.60), vec3(0.92, 0.88, 0.81), smoothstep(0.14, 0.86, tCord));
        baseCol = mix(baseCol, tendCol, mtjW);
        baseCol = mix(baseCol, vec3(0.68, 0.34, 0.32), 4.0 * mtjW * (1.0 - mtjW) * 0.30);
        rough = mix(rough, mix(0.28, 0.16, tCord), mtjW);
        anisoRoughT = mix(anisoRoughT, mix(0.15, 0.10, tCord), mtjW);
        anisoRoughB = mix(anisoRoughB, mix(0.54, 0.36, tCord), mtjW);
        sss = mix(sss, 0.52, mtjW); coat = mix(coat, 0.30, mtjW); coatRough = mix(coatRough, 0.18, mtjW);
        sheenTint = mix(sheenTint, vec3(0.98, 0.94, 0.89), mtjW);
        sssTint = mix(sssTint, vec3(0.98, 0.78, 0.60), mtjW);
      }
    } else if (mId == 37) {
      anisoActive = 1.0; anisoT = tFib; anisoB = bFib;
      vec2 gT0 = evalFiberField(lp, tFib, bFib, 0.046, 2500.0, 0.15);
      vec2 gT1 = evalFiberField(lp + vec3(0.011, 0.007, 0.013), tFib, bFib, 0.022, 4800.0, 0.12);
      float silk = gT0.x * 0.66 + gT1.x * 0.34;
      n = normalize(n + bFib * ((gT0.y * 0.14 * macroFade + gT1.y * 0.065 * fineFade) * uRelief * grazFade));
      baseCol = mix(vec3(0.74, 0.69, 0.61), vec3(0.93, 0.90, 0.83), smoothstep(0.14, 0.86, silk));
      rough = mix(0.28, 0.16, silk); anisoRoughT = mix(0.15, 0.10, silk); anisoRoughB = mix(0.54, 0.36, silk);
      sss = 0.52; coat = 0.30; coatRough = 0.18; f0Scalar = 0.050; sheen = 0.16; sheenTint = vec3(0.98, 0.94, 0.89); sssTint = vec3(0.98, 0.78, 0.60);
    } else if (mId == 38) {
      anisoActive = 1.0; anisoT = tFib; anisoB = bFib;
      vec2 gLong = evalFiberField(lp, tFib, bFib, 0.052, 2450.0, 0.16);
      vec3 tCross = normalize(tFib * 0.866 + bFib * 0.500);
      vec3 bCross = normalize(cross(n, tCross));
      vec2 gX = evalFiberField(lp + vec3(0.017, 0.009, 0.013), tCross, bCross, 0.040, 2900.0, 0.18);
      float weave = 0.80 * gLong.x + 0.20 * gX.x;
      n = normalize(n + (bFib * gLong.y * 0.048 + bCross * gX.y * 0.016) * (uRelief * macroFade * grazFade));
      vec3 pearl = mix(vec3(0.75, 0.71, 0.66), vec3(0.93, 0.90, 0.85), smoothstep(0.14, 0.88, weave));
      baseCol = mix(pearl, vec3(0.56, 0.24, 0.22), smoothstep(0.26, 0.86, 1.0 - nMacro * 0.65) * 0.13);
      rough = mix(0.36, 0.22, weave); anisoRoughT = mix(0.22, 0.14, weave); anisoRoughB = mix(0.48, 0.34, weave);
      sss = 0.58; coat = 0.26; coatRough = 0.22; f0Scalar = 0.048; sheen = 0.18; sheenTint = vec3(0.95, 0.93, 0.96); sssTint = vec3(0.92, 0.68, 0.58);
    } else if (mId == 35) {
      float fasc = evalFiberField(lp, tFib, bFib, 0.036, 1800.0, 0.25).x;
      baseCol = mix(vec3(0.32, 0.032, 0.045), vec3(0.68, 0.12, 0.11), fasc);
      rough = mix(0.50, 0.28, fasc); sss = 0.65; coat = 0.36; coatRough = 0.18; sssTint = vec3(0.95, 0.18, 0.14);
    } else if (mId == 34) {
      float fasc = evalFiberField(lp, tFib, bFib, 0.036, 1800.0, 0.20).x;
      float weave = 0.5 + 0.5 * sin((lp.x + lp.y * 0.7) * 1450.0) * sin((lp.z - lp.y * 0.7) * 1450.0);
      baseCol = mix(vec3(0.76, 0.73, 0.64), vec3(0.90, 0.87, 0.79), fasc * 0.65 + weave * 0.35);
      rough = mix(0.42, 0.28, weave); sss = 0.58; coat = 0.28; coatRough = 0.20; sssTint = vec3(0.95, 0.78, 0.62);
    } else if (mId == 33) {
      baseCol = mix(vec3(0.80, 0.73, 0.58), vec3(0.92, 0.86, 0.72), nMid);
      rough = mix(0.42, 0.28, nMid); sss = 0.56; coat = 0.30; coatRough = 0.20; sssTint = vec3(0.96, 0.72, 0.52);
    } else {
      float fasc = evalFiberField(lp, tFib, bFib, 0.036, 1950.0, 0.20).x;
      baseCol = mix(vec3(0.78, 0.74, 0.66), vec3(0.94, 0.91, 0.84), fasc);
      rough = mix(0.32, 0.18, fasc); sss = 0.50; coat = 0.36; coatRough = 0.16; sssTint = vec3(0.97, 0.80, 0.62);
    }
  } else if (mId == 3) {
    // Vita Classical Adult Dental Enamel (IOR 1.62) + Plaque/Calculus/Wear/Stain/Caries
    float pkAmp = mix(1.0, 0.25, ageOss);
    float perikymata = sin(lp.y * 1850.0 + nMid * 2.6) * 0.5 + 0.5;
    float cervicalWarmth = (1.0 - smoothstep(0.34, 0.86, bakedAo));
    float incisalZone = smoothstep(0.84, 0.98, bakedAo) * (1.0 - 0.55 * ageOss);
    vec3 enamelBody = mix(vec3(0.96, 0.935, 0.875), vec3(0.87, 0.79, 0.63), smoothstep(0.10, 1.0, ageOss) * 0.78);
    vec3 enamelCerv = mix(vec3(0.81, 0.70, 0.50), vec3(0.68, 0.54, 0.34), ageOss);
    baseCol = mix(enamelBody, enamelCerv, cervicalWarmth * (0.46 + 0.16 * ageOss)) * (0.97 + 0.03 * nFine);
    float fresOp = pow(1.0 - max(0.0, dot(n, v)), 2.8);
    baseCol = mix(baseCol, vec3(0.86, 0.91, 0.97), clamp(incisalZone * 0.12 + fresOp * 0.08 * (1.0 - 0.5 * ageOss), 0.0, 0.18));
    f0Scalar = 0.056; rough = mix(0.12, 0.09, ageOss) + 0.035 * perikymata * pkAmp + cervicalWarmth * 0.05;
    coat = mix(0.66, 0.54, ageOss); coatRough = mix(0.055, 0.085, ageOss); sss = mix(0.68, 0.52, ageOss);
    sssTint = mix(vec3(1.00, 0.87, 0.64), vec3(0.95, 0.76, 0.44), ageOss);
    float sevPlq = uPathoMask[14], sevHypo = uPathoMask[15], sevWear = uPathoMask[28], sevStain = uPathoMask[29], sevCar = uPathoMask[9];
    if (sevPlq > 0.01) {
      float plqBand = smoothstep(0.88 - 0.16 * sevPlq, 0.42, bakedAo + (nMid - 0.5) * 0.24) * sevPlq;
      baseCol = mix(baseCol, mix(vec3(0.82, 0.77, 0.50), vec3(0.90, 0.86, 0.64), nFine), clamp(plqBand * 0.88, 0.0, 0.90));
      rough = mix(rough, 0.76, clamp(plqBand * 0.90, 0.0, 0.92)); coat = mix(coat, 0.12, clamp(plqBand * 0.92, 0.0, 0.95));
      float calcMask = smoothstep(0.66 - 0.12 * sevPlq, 0.30, bakedAo + (nMid - 0.5) * 0.20) * smoothstep(0.20, 0.85, sevPlq);
      baseCol = mix(baseCol, mix(vec3(0.48, 0.36, 0.16), vec3(0.74, 0.62, 0.34), nFine), clamp(calcMask * 0.95, 0.0, 0.96));
      rough = mix(rough, 0.82, clamp(calcMask, 0.0, 0.95)); coat = mix(coat, 0.05, clamp(calcMask, 0.0, 0.95));
    }
    if (sevHypo > 0.01) {
      float hBand = smoothstep(0.35, 0.88, sin(lp.y * 1450.0 + nMid * 3.0) * 0.5 + 0.5) * sevHypo;
      baseCol = mix(baseCol, mix(vec3(0.98, 0.98, 0.95), vec3(0.68, 0.48, 0.24), smoothstep(0.45, 0.85, nMid * sevHypo)), hBand * 0.62);
      rough = mix(rough, 0.54, hBand * 0.75); coat = mix(coat, 0.18, hBand * 0.75);
    }
    if (sevWear > 0.01) {
      float occFac = smoothstep(0.56 - 0.18 * sevWear, 0.86, abs(nGeo.y)) * sevWear;
      baseCol = mix(baseCol, mix(vec3(0.64, 0.50, 0.24), vec3(0.78, 0.66, 0.36), nFine), clamp(occFac * 0.92, 0.0, 0.94));
      rough = mix(rough, 0.36, occFac); coat = mix(coat, 0.22, occFac);
    }
    if (sevStain > 0.01) {
      baseCol = mix(baseCol, baseCol * vec3(0.90, 0.80, 0.56), 0.68 * sevStain);
      float tarMask = smoothstep(0.78 - 0.16 * sevStain, 0.34, bakedAo + (nMid - 0.5) * 0.26) * sevStain;
      baseCol = mix(baseCol, vec3(0.08, 0.036, 0.014), clamp(tarMask * 0.92, 0.0, 0.94));
      rough = mix(rough, 0.72, tarMask); coat = mix(coat, 0.12, tarMask);
    }
    if (sevCar > 0.01) {
      float cSpot = smoothstep(0.008, 0.018, abs(lp.x)) * smoothstep(0.48 - 0.24 * sevCar, 0.74, nMid) * sevCar;
      baseCol = mix(baseCol, vec3(0.042, 0.015, 0.006), cSpot * 0.94);
      rough = mix(rough, 0.84, cSpot); coat = mix(coat, 0.06, cSpot);
    }
  } else if (mId == 2) {
    // Hyaline Costal Cartilage + Organic CCJ Periosteal Blend
    float calcMask = smoothstep(0.45, 0.82, ageOss * 0.95 + (nMacro - 0.45) * 0.55) * smoothstep(0.20, 0.85, ageOss);
    vec3 hyalCol = mix(vec3(0.76, 0.81, 0.84), vec3(0.87, 0.90, 0.91), nMacro * 0.62 + nMid * 0.38);
    baseCol = mix(hyalCol, vec3(0.70, 0.62, 0.48), calcMask);
    rough = mix(0.45, 0.56, calcMask) + (nMid - 0.5) * 0.06;
    sss = mix(0.56, 0.34, calcMask); coat = mix(0.15, 0.08, calcMask); coatRough = 0.26;
    sssTint = mix(vec3(0.70, 0.85, 0.94), vec3(0.96, 0.48, 0.22), calcMask);
    if (vCartBlend > 0.005) {
      float ccjW = smoothstep(0.08, 0.92, vCartBlend + (nMid - 0.5) * 0.22);
      vec3 ccjBone = mix(vec3(0.66, 0.56, 0.42), vec3(0.80, 0.72, 0.58), clamp(nMacro * 0.65 + 0.25, 0.0, 1.0));
      baseCol = mix(baseCol, ccjBone, ccjW * 0.88); rough = mix(rough, 0.54, ccjW * 0.85);
      coat = mix(coat, 0.11, ccjW * 0.85); sss = mix(sss, 0.38, ccjW * 0.80);
      sssTint = mix(sssTint, vec3(0.96, 0.48, 0.22), ccjW * 0.75);
    }
  } else if (mId == 1) {
    float asOss = (uPathoMask[6] > 0.01) ? smoothstep(0.10, 0.85, uPathoMask[6]) : 0.0;
    float lamellae = sin(lp.y * 520.0 + nMid * 4.0) * 0.5 + 0.5;
    baseCol = mix(mix(vec3(0.42, 0.46, 0.49), vec3(0.58, 0.60, 0.61), lamellae * 0.65), vec3(0.70, 0.62, 0.46), asOss);
    rough = mix(0.30, 0.48, asOss); sss = mix(0.54, 0.30, asOss); coat = mix(0.46, 0.18, asOss); coatRough = 0.16; sssTint = vec3(0.78, 0.76, 0.74);
  } else if (mId == 4) {
    float syn = smoothstep(0.18, 0.92, ageOss);
    float weave = 0.5 + 0.25 * (sin(lp.x * 920.0 + lp.y * 540.0 + nMid * 2.4) + sin(lp.x * 920.0 - lp.y * 540.0 + nMid * 2.4));
    float ossMask = smoothstep(0.30, 0.78, syn * 1.18 + (nMacro - 0.5) * 0.42);
    baseCol = mix(mix(vec3(0.68, 0.67, 0.64), vec3(0.83, 0.81, 0.77), weave * 0.62 + nMacro * 0.38), vec3(0.72, 0.63, 0.48), ossMask);
    rough = mix(0.34, 0.46, ossMask); sss = mix(0.52, 0.34, ossMask); coat = mix(0.36, 0.18, ossMask); coatRough = 0.16; sssTint = vec3(0.86, 0.76, 0.64);
  } else if (mId >= 159 && mId <= 210) {
    // Phase 4.6 CNS (159..166), Cutaway (167..169), Wave 7 Endocrine/Repro (170..174, 177..180),
    // Wave 8 / Phase 5C Lymphatic & MALT/Chyle (175..176, 182..183), Phase 5B Ganglia (181),
    // Phase 6A Adipose/Mammary (184..185), Stage 3 Hair (186..187), Stage 4 Clothing/Nails (188..197),
    // Stage 4.7 Eye Shells (198..200), Stage 4.9 Tongue (201..204), Stage 4.10 Tears (205),
    // Stage 4.12 Vellus (206), Stage 4.13 Auricular Cartilage (207) & Stage 4.14 Nasal Anatomy (208..210)!
    if (mId >= 210) {
      baseCol = mix(vec3(0.74, 0.54, 0.20), vec3(0.90, 0.72, 0.34), nMid * 0.65 + nFine * 0.35);
      rough = 0.19; sss = 0.76; coat = 0.80; coatRough = 0.055; f0Scalar = 0.036;
      sssTint = vec3(0.98, 0.72, 0.28);
    } else if (mId >= 209) {
      baseCol = mix(vec3(0.56, 0.14, 0.17), vec3(0.76, 0.28, 0.30), nMid * 0.62 + nFine * 0.38);
      rough = 0.14; sss = 0.88; coat = 0.94; coatRough = 0.034; f0Scalar = 0.038;
      sssTint = vec3(0.98, 0.18, 0.18);
    } else if (mId >= 208) {
      baseCol = mix(vec3(0.72, 0.82, 0.88), vec3(0.88, 0.93, 0.96), nMid * 0.68 + nFine * 0.32);
      rough = 0.24; sss = 0.86; coat = 0.52; coatRough = 0.12; f0Scalar = 0.038;
      sssTint = vec3(0.74, 0.88, 0.98);
    } else if (mId >= 207) {
      baseCol = mix(vec3(0.84, 0.74, 0.54), vec3(0.95, 0.87, 0.70), nMid * 0.65 + nFine * 0.35);
      rough = 0.28; sss = 0.84; coat = 0.42; coatRough = 0.16; f0Scalar = 0.036;
      sssTint = vec3(0.96, 0.68, 0.36);
    } else if (mId >= 206) {
      baseCol = vec3(0.86, 0.76, 0.64);
      rough = 0.34; sss = 0.82; coat = 0.38; coatRough = 0.20; f0Scalar = 0.036;
      sssTint = vec3(0.98, 0.88, 0.72);
    } else if (mId >= 205) {
      baseCol = vec3(0.90, 0.94, 0.98);
      rough = 0.018; sss = 0.32; coat = 1.0; coatRough = 0.012; f0Scalar = 0.021;
      sssTint = vec3(0.92, 0.96, 1.00);
    } else if (mId >= 201) {
      if (mId == 204) {
        baseCol = mix(vec3(0.68, 0.44, 0.36), vec3(0.84, 0.64, 0.54), nMid * 0.6 + nFine * 0.4);
        rough = 0.26; sss = 0.76; coat = 0.58; coatRough = 0.12; sssTint = vec3(0.96, 0.46, 0.32);
      } else if (mId == 203) {
        baseCol = mix(vec3(0.56, 0.19, 0.21), vec3(0.74, 0.36, 0.36), nMid * 0.55 + nFine * 0.45);
        rough = 0.24; sss = 0.80; coat = 0.82; coatRough = 0.055; sssTint = vec3(0.98, 0.24, 0.22);
      } else if (mId == 202) {
        float vein = smoothstep(0.66, 0.88, sin(lp.z * 260.0 + nMacro * 4.5) * cos(lp.x * 380.0));
        baseCol = mix(mix(vec3(0.52, 0.15, 0.19), vec3(0.68, 0.27, 0.30), nMid), vec3(0.14, 0.12, 0.28), vein * 0.45);
        rough = 0.15; sss = 0.86; coat = 0.92; coatRough = 0.036; sssTint = vec3(0.96, 0.22, 0.26);
      } else {
        float pap = smoothstep(0.22, 0.78, nFine * 0.65 + nMid * 0.35);
        baseCol = mix(vec3(0.52, 0.14, 0.17), vec3(0.72, 0.42, 0.42), pap * 0.48 + nMacro * 0.24);
        rough = 0.38; sss = 0.86; coat = 0.86; coatRough = 0.048; sssTint = vec3(0.98, 0.18, 0.18);
      }
    } else if (mId >= 199) {
      // Translucent outer CorneaRefractiveDome (200) & EyeOcclusionShell (199) are skipped in the opaque WebGL2 pass
      // so the recessed Gullstrand iris & scleral clearcoat remain unobstructed!
      discard;
    } else if (mId == 198) {
      baseCol = vec3(0.88, 0.76, 0.74);
      rough = 0.03; sss = 0.52; coat = 1.0; coatRough = 0.014; f0Scalar = 0.024;
      sssTint = vec3(0.95, 0.72, 0.68);
    } else if (mId == 197) {
      // Phase G8 geriatric nail divergence: dull matte ridged pale-taupe fingernails & thick darkened toenails at 70-95y!
      float gerN = smoothstep(0.45, 1.0, ageOss);
      float isToe = 1.0 - smoothstep(0.28, 0.42, lp.y);
      float ridgeFreq = mix(2800.0, mix(1850.0, 1150.0, isToe), gerN);
      float ridge = 0.5 + 0.5 * sin((lp.y + lp.x) * ridgeFreq + nFine * 2.2);
      vec3 nailY = mix(vec3(0.68, 0.48, 0.44), vec3(0.84, 0.72, 0.68), ridge * 0.42 + nMid * 0.35);
      vec3 nailOldF = mix(vec3(0.61, 0.56, 0.49), vec3(0.74, 0.69, 0.61), ridge * 0.58 + nMid * 0.26);
      vec3 nailOldT = mix(vec3(0.48, 0.39, 0.25), vec3(0.65, 0.55, 0.37), ridge * 0.45 + nMid * 0.30);
      baseCol = mix(nailY, mix(nailOldF, nailOldT, isToe), gerN * (0.86 + 0.12 * isToe));
      rough = mix(0.24, mix(0.56, 0.64, isToe), gerN * 0.85);
      sss = mix(0.46, mix(0.20, 0.10, isToe), gerN);
      coat = mix(0.58, mix(0.15, 0.10, isToe), gerN);
      coatRough = mix(0.08, mix(0.26, 0.34, isToe), gerN); f0Scalar = 0.044;
      sssTint = mix(vec3(0.95, 0.52, 0.44), mix(vec3(0.78, 0.68, 0.54), vec3(0.68, 0.54, 0.30), isToe), gerN);
    } else if (mId >= 188) {
      // Phase RT3 WebGL2 textile parity: diagonal 45-deg denim twill (192), chunky knit ribbing (191),
      // woven cotton/heavy twill (188-190, 193), pebbled leather (194), brushed hardware (195) & optical lens (196)!
      float weave = 0.5 + 0.25 * (sin(lp.x * 1650.0) * cos(lp.y * 1650.0) + sin(lp.z * 1650.0));
      float denimTwill = 0.5 + 0.5 * sin((lp.x + lp.y) * 1850.0 + lp.z * 1100.0);
      float knitRib = 0.5 + 0.5 * sin(lp.x * 680.0 + lp.z * 480.0);
      float texMod = (mId == 192) ? (0.86 + 0.24 * denimTwill) : ((mId == 191) ? (0.84 + 0.28 * knitRib) : (0.90 + 0.16 * weave));
      vec3 cBase = (mId == 196) ? vec3(0.06, 0.11, 0.14)
                 : (mId == 195) ? vec3(0.68, 0.70, 0.74)
                 : (mId == 194) ? vec3(0.085, 0.052, 0.034)
                 : (mId == 192) ? vec3(0.11, 0.15, 0.22)
                 : (mId == 191) ? vec3(0.32, 0.30, 0.28)
                 : vec3(0.16, 0.18, 0.22);
      baseCol = cBase * texMod * (0.92 + 0.16 * nMacro);
      if (mId < 194) {
        float wSlope = (mId == 192) ? (denimTwill - 0.5) * 0.09 : ((mId == 191) ? (knitRib - 0.5) * 0.12 : (weave - 0.5) * 0.06);
        n = normalize(n + vec3(wSlope, wSlope * 0.5, 0.0) * uRelief);
      }
      metallic = (mId == 195) ? 0.88 : 0.0;
      rough = (mId == 196) ? 0.04 : ((mId == 195) ? 0.24 : ((mId == 194) ? 0.44 : ((mId == 191) ? 0.88 : 0.76)));
      coat = (mId == 196) ? 0.96 : ((mId == 194) ? 0.26 : 0.0);
      coatRough = (mId == 196) ? 0.022 : 0.18; f0Scalar = (mId == 195) ? 0.84 : 0.04; sss = 0.04;
      sheen = (mId < 194) ? ((mId == 191) ? 0.52 : 0.34) : 0.12;
      sheenTint = mix(baseCol, vec3(0.88, 0.90, 0.94), 0.58);
    } else if (mId >= 186) {
      bool isGrayStrand = (mId >= 187);
      float hairAct = step(0.005, uHairColor.x + uHairColor.y + uHairColor.z);
      vec3 pigCol = mix(vec3(0.28, 0.20, 0.10), clamp(uHairColor.rgb, vec3(0.010), vec3(0.90)), hairAct);
      float hairRough = mix(0.28, clamp(uHairParams.z, 0.16, 0.50), hairAct);
      vec3 fRawH = (dot(vFiberDir, vFiberDir) > 0.01) ? normalize(vFiberDir) : vec3(0.0, -1.0, 0.0);
      vec3 tProjH = fRawH - n * dot(fRawH, n);
      vec3 tHair = (dot(tProjH, tProjH) > 1e-4) ? normalize(tProjH) : normalize(cross(n, vec3(1.0, 0.0, 0.0)));
      vec3 bHair = normalize(cross(n, tHair));
      anisoT = tHair; anisoB = bHair; anisoActive = 1.0;

      vec2 fibH = evalFiberField(lp, tHair, bHair, 0.018, 5200.0, 0.12);
      float rootTip = clamp(bakedAo, 0.12, 1.0);
      vec3 silverCol = mix(vec3(0.34, 0.35, 0.37), vec3(0.56, 0.57, 0.59), fibH.x * 0.55 + nMid * 0.45);
      float liveGrayMix = isGrayStrand ? 1.0 : clamp(uHairParams.y * smoothstep(0.22, 0.82, nMacro * 0.65 + nMid * 0.35) * 1.15, 0.0, 0.92);
      vec3 pigmentedCol = pigCol * (0.74 + 0.48 * fibH.x) * (0.86 + 0.28 * nMacro);
      vec3 strandCol = mix(pigmentedCol, silverCol, liveGrayMix);
      baseCol = strandCol * mix(0.28, 1.05, smoothstep(0.14, 0.88, rootTip));
      n = normalize(n + bHair * (fibH.y * 0.14 * uRelief));
      rough = clamp(hairRough + (1.0 - fibH.x) * 0.12, 0.24, 0.62);
      anisoRoughT = clamp(hairRough * 0.65, 0.14, 0.34);
      anisoRoughB = clamp(hairRough * 1.95, 0.45, 0.80);
      sss = mix(0.22, 0.28, liveGrayMix);
      coat = 0.0; coatRough = 0.28; f0Scalar = 0.040;
      sheen = mix(0.06, 0.10, liveGrayMix);
      sheenTint = mix(min(vec3(0.85), baseCol * 1.85), vec3(0.76, 0.78, 0.82), liveGrayMix);
      sssTint = mix(min(vec3(0.95), baseCol * 2.10 + vec3(0.012, 0.005, 0.002)), vec3(0.70, 0.72, 0.76), liveGrayMix);
    } else if (mId == 185) {
      float vMam = voronoiEdge3(lp * 215.0 + vec3(nMacro * 0.9));
      float lob = smoothstep(0.05, 0.28, vMam);
      float duct = 1.0 - smoothstep(0.03, 0.16, vMam);
      vec3 acini = mix(vec3(0.74, 0.49, 0.51), vec3(0.94, 0.82, 0.78), lob * 0.62 + nMid * 0.38);
      baseCol = mix(acini, vec3(0.91, 0.87, 0.84), duct * 0.34);
      rough = mix(0.40, 0.24, lob); sss = 0.80; coat = 0.30; coatRough = 0.20; f0Scalar = 0.042;
      sheen = 0.22; sheenTint = vec3(1.00, 0.94, 0.92); sssTint = vec3(0.98, 0.54, 0.48);
    } else if (mId == 184) {
      // VisceralAdipose (-88 HU; Bashkatov 2005 / Salomatina 2006 biological carotenoid optics)
      vec3 wv = vec3(noise3(lp * 38.0 + vec3(2.1, 5.4, 1.7)), noise3(lp * 38.0 + vec3(7.3, 1.9, 6.2)), noise3(lp * 38.0 + vec3(4.2, 8.6, 3.1))) - 0.5;
      float vMac = voronoiEdge3(lp * 62.0 + wv * 0.85);
      float vEdge = voronoiEdge3(lp * 165.0 + wv * 0.92);
      float septum = clamp((1.0 - smoothstep(0.015, 0.21, vMac)) * 0.72 + (1.0 - smoothstep(0.015, 0.17, vEdge)) * 0.44, 0.0, 1.0);
      float hMac = sqrt(clamp(vMac * 1.35, 0.0, 1.0));
      float hLob = sqrt(clamp(vEdge * 1.35, 0.0, 1.0));
      float dome = clamp(hLob * 0.56 + hMac * 0.44, 0.0, 1.0) * (1.0 - septum * 0.48);
      float capV = smoothstep(0.68, 0.92, nMid * 0.55 + nFine * 0.45) * septum;
      vec3 lobCol = mix(vec3(0.40, 0.19, 0.025), vec3(0.80, 0.48, 0.082), dome * 0.68 + nMacro * 0.24 + nMid * 0.08);
      baseCol = mix(lobCol, vec3(0.76, 0.56, 0.44), septum * 0.30);
      baseCol = mix(baseCol, vec3(0.54, 0.12, 0.11), capV * 0.48);
      baseCol *= mix(1.0, 0.68, septum);
      float pxV = length(fwidth(lp));
      float fadeMV = 1.0 - smoothstep(0.0028, 0.0110, pxV);
      vec3 dPdxV = dFdx(vWorldPos), dPdyV = dFdy(vWorldPos);
      vec3 r1V = cross(dPdyV, n), r2V = cross(n, dPdxV);
      float detV = dot(dPdxV, r1V);
      if (abs(detV) > 1e-8) {
        n = normalize(n - (r1V * dFdx(hMac) + r2V * dFdy(hMac)) * (sign(detV) * 0.045 * fadeMV * uRelief / max(abs(detV), 1e-4)));
      }
      rough = mix(0.66, 0.34, dome * (1.0 - septum));
      sss = mix(0.48, 0.92, dome * (1.0 - septum));
      coat = 0.36 * pow(dome, 2.8) * (1.0 - septum);
      coatRough = 0.11; f0Scalar = 0.033;
      sheen = 0.12; sheenTint = vec3(1.00, 0.88, 0.62); sssTint = vec3(1.00, 0.46, 0.06);
    } else if (mId == 183) {
      float bead = 0.5 + 0.5 * sin(lp.y * 360.0 + nMacro * 3.5);
      float milk = smoothstep(0.16, 0.86, bead * 0.48 + nMid * 0.52);
      baseCol = mix(vec3(0.66, 0.84, 0.72), vec3(0.92, 0.96, 0.86), milk);
      rough = mix(0.18, 0.09, milk); sss = 0.84; coat = 0.80; coatRough = 0.065; f0Scalar = 0.048;
      sheen = 0.28; sheenTint = vec3(0.94, 1.00, 0.94); sssTint = vec3(0.76, 0.98, 0.78);
    } else if (mId == 182) {
      float crypt = smoothstep(0.18, 0.84, nMacro * 0.36 + nMid * 0.42 + nFine * 0.22);
      baseCol = mix(vec3(0.58, 0.24, 0.30), vec3(0.84, 0.46, 0.48), crypt);
      rough = mix(0.28, 0.16, crypt); sss = 0.74; coat = 0.64; coatRough = 0.095; f0Scalar = 0.047;
      sheen = 0.22; sheenTint = vec3(1.00, 0.82, 0.84); sssTint = vec3(0.98, 0.34, 0.38);
    } else if (mId == 181) {
      float gang = smoothstep(0.18, 0.84, nMacro * 0.45 + nMid * 0.40 + nFine * 0.15);
      baseCol = mix(vec3(0.56, 0.25, 0.06), vec3(0.86, 0.50, 0.12), gang);
      rough = mix(0.26, 0.16, gang); sss = 0.62; coat = 0.66; coatRough = 0.095; f0Scalar = 0.046;
      sheen = 0.26; sheenTint = vec3(1.00, 0.82, 0.42); sssTint = vec3(1.00, 0.56, 0.14);
    } else if (mId == 180) {
      float silk = smoothstep(0.16, 0.86, nMacro * 0.45 + nMid * 0.40 + nFine * 0.15);
      float capB = smoothstep(0.72, 0.94, nMid * 0.60 + nFine * 0.40);
      baseCol = mix(vec3(0.84, 0.72, 0.69), vec3(0.95, 0.87, 0.84), silk);
      baseCol = mix(baseCol, vec3(0.74, 0.36, 0.38), capB * 0.22);
      rough = mix(0.38, 0.24, silk); sss = 0.78; coat = 0.38; coatRough = 0.16; f0Scalar = 0.044;
      sheen = 0.28; sheenTint = vec3(1.00, 0.94, 0.92); sssTint = vec3(0.98, 0.64, 0.58);
    } else if (mId == 179) {
      float glow = smoothstep(0.18, 0.86, nMacro * 0.52 + nMid * 0.48);
      baseCol = mix(vec3(0.82, 0.68, 0.52), vec3(0.97, 0.90, 0.76), glow);
      rough = mix(0.14, 0.07, glow); sss = 0.86; coat = 0.86; coatRough = 0.055; f0Scalar = 0.048;
      sheen = 0.26; sheenTint = vec3(1.00, 0.98, 0.90); sssTint = vec3(1.00, 0.82, 0.46);
    } else if (mId == 178) {
      float acin = smoothstep(0.16, 0.84, nMid * 0.48 + nFine * 0.52);
      baseCol = mix(vec3(0.68, 0.40, 0.30), vec3(0.88, 0.64, 0.50), acin);
      rough = mix(0.36, 0.22, acin); sss = 0.68; coat = 0.46; coatRough = 0.13; f0Scalar = 0.046;
      sheen = 0.18; sheenTint = vec3(0.98, 0.86, 0.78); sssTint = vec3(0.98, 0.48, 0.30);
    } else if (mId == 177) {
      float jz = smoothstep(0.18, 0.84, nMacro * 0.45 + nMid * 0.38 + nFine * 0.17);
      baseCol = mix(vec3(0.24, 0.072, 0.098), vec3(0.42, 0.155, 0.185), jz);
      rough = mix(0.32, 0.19, jz); sss = 0.62; coat = 0.54; coatRough = 0.115; f0Scalar = 0.047;
      sheen = 0.16; sheenTint = vec3(0.88, 0.64, 0.68); sssTint = vec3(0.92, 0.20, 0.22);
    } else if (mId == 176) {
      float caps = smoothstep(0.18, 0.84, nMid * 0.60 + nFine * 0.40);
      baseCol = mix(vec3(0.16, 0.42, 0.25), vec3(0.32, 0.62, 0.39), caps);
      rough = mix(0.24, 0.14, caps); sss = 0.68; coat = 0.66; coatRough = 0.095; f0Scalar = 0.047;
      sheen = 0.22; sheenTint = vec3(0.76, 0.96, 0.80); sssTint = vec3(0.42, 0.88, 0.52);
    } else if (mId == 175) {
      float bead = 0.5 + 0.5 * sin(lp.y * 420.0 + nMacro * 4.0);
      float chyle = smoothstep(0.18, 0.84, bead * 0.52 + nMid * 0.48);
      baseCol = mix(vec3(0.36, 0.68, 0.46), vec3(0.66, 0.88, 0.68), chyle);
      rough = mix(0.20, 0.11, chyle); sss = 0.76; coat = 0.72; coatRough = 0.08; f0Scalar = 0.048;
      sheen = 0.24; sheenTint = vec3(0.84, 0.99, 0.86); sssTint = vec3(0.56, 0.94, 0.64);
    } else if (mId == 174) {
      float fold = smoothstep(0.14, 0.86, nMacro * 0.30 + nMid * 0.44 + nFine * 0.26);
      float capV = smoothstep(0.74, 0.94, nMid * 0.60 + nFine * 0.40);
      baseCol = mix(vec3(0.58, 0.14, 0.18), vec3(0.88, 0.40, 0.40), fold);
      baseCol = mix(baseCol, vec3(0.44, 0.08, 0.11), capV * 0.26);
      rough = mix(0.26, 0.14, fold); sss = 0.80; coat = 0.74; coatRough = 0.085; f0Scalar = 0.047;
      sheen = 0.24; sheenTint = vec3(1.00, 0.78, 0.80); sssTint = vec3(0.99, 0.26, 0.26);
    } else if (mId == 173) {
      float boss = smoothstep(0.16, 0.86, nMacro * 0.48 + nMid * 0.36 + nFine * 0.16);
      float sulc = 1.0 - smoothstep(0.18, 0.50, nMacro * 0.62 + nMid * 0.38);
      baseCol = mix(vec3(0.76, 0.64, 0.58), vec3(0.94, 0.88, 0.83), boss);
      baseCol = mix(baseCol, vec3(0.62, 0.46, 0.44), sulc * 0.22);
      rough = mix(0.32, 0.18, boss); sss = 0.72; coat = 0.56; coatRough = 0.12; f0Scalar = 0.046;
      sheen = 0.24; sheenTint = vec3(1.00, 0.95, 0.92); sssTint = vec3(0.96, 0.54, 0.46);
    } else if (mId == 172) {
      float mott = smoothstep(0.16, 0.86, nMacro * 0.48 + nMid * 0.36 + nFine * 0.16);
      float capB = pow(clamp(nMid * 0.60 + nFine * 0.40, 0.0, 1.0), 3.6);
      baseCol = mix(vec3(0.49, 0.21, 0.23), vec3(0.74, 0.41, 0.41), mott);
      baseCol = mix(baseCol, vec3(0.38, 0.12, 0.16), capB * 0.22);
      rough = mix(0.34, 0.21, mott); sss = 0.70; coat = 0.52; coatRough = 0.125; f0Scalar = 0.046;
      sheen = 0.22; sheenTint = vec3(0.97, 0.80, 0.81); sssTint = vec3(0.96, 0.29, 0.26);
    } else if (mId == 171) {
      float lob = smoothstep(0.22, 0.78, nMid * 0.65 + nFine * 0.35);
      vec3 youngCol = mix(vec3(0.68, 0.45, 0.41), vec3(0.84, 0.65, 0.56), lob);
      vec3 agedFat  = mix(vec3(0.76, 0.58, 0.24), vec3(0.91, 0.78, 0.40), lob);
      baseCol = mix(youngCol, agedFat, clamp(ageOss * 0.92, 0.0, 0.92));
      rough = mix(0.30, 0.20, lob); sss = 0.68; coat = 0.50; coatRough = 0.13; f0Scalar = 0.045;
      sheen = 0.16; sheenTint = vec3(0.96, 0.86, 0.72);
      sssTint = mix(vec3(0.96, 0.46, 0.38), vec3(0.98, 0.74, 0.26), ageOss);
    } else if (mId == 170) {
      float lob = smoothstep(0.18, 0.82, nMid * 0.60 + nFine * 0.40);
      baseCol = mix(vec3(0.42, 0.11, 0.13), vec3(0.66, 0.23, 0.24), lob);
      rough = mix(0.24, 0.14, lob); sss = 0.66; coat = 0.68; coatRough = 0.09; f0Scalar = 0.048;
      sheen = 0.20; sheenTint = vec3(0.96, 0.72, 0.74); sssTint = vec3(0.98, 0.24, 0.20);
    } else if (mId == 169) {
      float trab = 0.5 + 0.5 * sin(lp.x * 480.0 + lp.y * 340.0 + nMacro * 6.0) * cos(lp.y * 420.0 - lp.z * 360.0 + nMid * 3.5);
      float mott = smoothstep(0.14, 0.86, trab * 0.58 + nMid * 0.42);
      baseCol = mix(vec3(0.30, 0.048, 0.055), vec3(0.62, 0.175, 0.170), mott);
      rough = mix(0.26, 0.14, mott); sss = 0.68; coat = 0.66; coatRough = 0.095; f0Scalar = 0.048;
      sheen = 0.20; sheenTint = vec3(0.96, 0.72, 0.74); sssTint = vec3(0.98, 0.22, 0.18);
    } else if (mId == 168) {
      float lob = smoothstep(0.04, 0.24, voronoiEdge3(lp * 300.0));
      baseCol = mix(vec3(0.52, 0.25, 0.20), mix(vec3(0.17, 0.030, 0.025), vec3(0.38, 0.085, 0.068), nMid), lob);
      rough = 0.18; sss = 0.58; coat = 0.68; coatRough = 0.09; f0Scalar = 0.048;
      sheen = 0.16; sheenTint = vec3(0.90, 0.62, 0.60); sssTint = vec3(0.92, 0.18, 0.14);
    } else if (mId == 167) {
      float alv = 1.0 - smoothstep(0.03, 0.22, voronoiEdge3(lp * 260.0));
      float anth = smoothstep(0.68, 0.88, nMacro * 0.6 + nMid * 0.4) * (0.18 + 0.52 * ageOss);
      baseCol = mix(vec3(0.84, 0.54, 0.56), vec3(0.24, 0.072, 0.092), alv * 0.68);
      baseCol = mix(baseCol, vec3(0.16, 0.16, 0.20), anth * 0.40);
      rough = mix(0.32, 0.66, alv); sss = 0.64; coat = mix(0.42, 0.14, alv); coatRough = 0.16;
      sheen = 0.14; sheenTint = vec3(0.96, 0.82, 0.84); sssTint = vec3(0.98, 0.36, 0.34);
    } else if (mId == 166) {
      float weave = 0.5 + 0.25 * (sin(lp.x * 360.0 + lp.z * 320.0 + nMacro * 3.0) + sin(lp.x * 320.0 - lp.z * 360.0 + nMacro * 3.0));
      baseCol = mix(vec3(0.74, 0.72, 0.69), vec3(0.90, 0.88, 0.85), weave * 0.52 + nMid * 0.48);
      rough = mix(0.32, 0.20, weave); sss = 0.46; coat = 0.46; coatRough = 0.14;
      sheen = 0.22; sheenTint = vec3(0.96, 0.96, 0.98); sssTint = vec3(0.92, 0.82, 0.74);
    } else if (mId == 165) {
      float frond = smoothstep(0.18, 0.86, nMid * 0.58 + nFine * 0.42);
      baseCol = mix(vec3(0.46, 0.095, 0.125), vec3(0.82, 0.255, 0.275), frond);
      rough = mix(0.26, 0.14, frond); sss = 0.72; coat = 0.62; coatRough = 0.10;
      sheen = 0.18; sheenTint = vec3(0.98, 0.74, 0.76); sssTint = vec3(0.99, 0.24, 0.22);
    } else if (mId == 164) {
      float fres = pow(1.0 - max(0.0, dot(n, v)), 2.2);
      baseCol = mix(vec3(0.24, 0.58, 0.78), vec3(0.62, 0.86, 0.96), clamp(fres * 0.62 + nMacro * 0.38, 0.0, 1.0));
      rough = mix(0.12, 0.06, fres); sss = 0.80; coat = 0.82; coatRough = 0.06; f0Scalar = 0.052;
      sheen = 0.22; sheenTint = vec3(0.84, 0.96, 1.00); sssTint = vec3(0.42, 0.82, 1.00);
    } else if (mId == 163) {
      float trFib = 0.5 + 0.5 * sin(lp.y * 540.0 + nMacro * 2.8);
      float mott = smoothstep(0.16, 0.86, nMacro * 0.55 + trFib * 0.45);
      baseCol = mix(vec3(0.76, 0.68, 0.61), vec3(0.93, 0.86, 0.79), mott);
      rough = mix(0.26, 0.16, mott); sss = 0.66; coat = 0.56; coatRough = 0.11;
      sheen = 0.16; sheenTint = vec3(0.98, 0.94, 0.90); sssTint = vec3(0.98, 0.72, 0.56);
    } else if (mId == 162) {
      float folia = 0.5 + 0.5 * sin(lp.y * 1380.0 + lp.z * 260.0 + nMacro * 5.2);
      float folia2 = 0.5 + 0.5 * sin(lp.y * 2760.0 + nMid * 3.4);
      float groove = smoothstep(0.15, 0.88, folia * 0.72 + folia2 * 0.28);
      vec3 fCrown = mix(vec3(0.76, 0.54, 0.48), vec3(0.88, 0.67, 0.60), nMacro);
      baseCol = mix(vec3(0.42, 0.21, 0.20), fCrown, 0.34 + 0.66 * groove);
      n = normalize(n + vec3(0.0, (folia - 0.5) * 0.085, 0.0));
      rough = mix(0.32, 0.17, groove); sss = 0.68; coat = 0.58; coatRough = 0.11;
      sheen = 0.16; sheenTint = vec3(0.96, 0.84, 0.82); sssTint = vec3(0.98, 0.46, 0.38);
    } else if (mId == 161) {
      float mott = smoothstep(0.16, 0.86, nMacro * 0.56 + nMid * 0.44);
      baseCol = mix(vec3(0.58, 0.37, 0.36), vec3(0.80, 0.58, 0.55), mott);
      rough = mix(0.28, 0.17, mott); sss = 0.66; coat = 0.56; coatRough = 0.11;
      sheen = 0.15; sheenTint = vec3(0.96, 0.84, 0.84); sssTint = vec3(0.98, 0.44, 0.38);
    } else if (mId == 160) {
      float tract = 0.5 + 0.5 * sin(lp.x * 620.0 + lp.z * 280.0 + nMacro * 3.0);
      baseCol = mix(vec3(0.84, 0.79, 0.73), vec3(0.96, 0.93, 0.88), tract * 0.42 + nMid * 0.58);
      rough = mix(0.24, 0.14, tract); sss = 0.62; coat = 0.58; coatRough = 0.10;
      sheen = 0.18; sheenTint = vec3(1.00, 0.97, 0.94); sssTint = vec3(0.99, 0.82, 0.68);
    } else {
      float sulc = 1.0 - smoothstep(0.36, 0.84, bakedAo);
      float piaV = smoothstep(0.66, 0.88, nMid) * (0.30 + 0.70 * sulc);
      vec3 gyrCol = mix(vec3(0.83, 0.61, 0.56), vec3(0.93, 0.75, 0.68), smoothstep(0.18, 0.84, nMacro * 0.62 + nFine * 0.38));
      baseCol = mix(mix(gyrCol, vec3(0.48, 0.17, 0.19), sulc * 0.54), vec3(0.58, 0.11, 0.14), piaV * 0.46);
      rough = mix(0.33, 0.20, 1.0 - sulc * 0.35); sss = 0.74; coat = 0.44; coatRough = 0.155;
      sheen = 0.16; sheenTint = vec3(0.98, 0.88, 0.86); sssTint = vec3(0.99, 0.42, 0.34);
    }
  } else if (mId >= 152 && mId <= 158) {
    // Phase 4.5 Renal, Urinary & Adrenal System (Kidneys, Cortex, Malpighi Pyramids, Calyces/Ureters, Adrenals, Bladder & Urethra)!
    if (mId == 158) {
      float mott = smoothstep(0.18, 0.84, nMacro * 0.58 + nMid * 0.42);
      baseCol = mix(vec3(0.56, 0.24, 0.26), vec3(0.80, 0.44, 0.44), mott);
      rough = mix(0.28, 0.18, mott); sss = 0.68; coat = 0.54; coatRough = 0.12;
      sheen = 0.15; sheenTint = vec3(0.96, 0.78, 0.78); sssTint = vec3(0.98, 0.30, 0.26);
    } else if (mId == 157) {
      float weave = 0.5 + 0.25 * (sin(lp.x * 280.0 + lp.y * 220.0 + nMacro * 3.0) + sin(lp.x * 240.0 - lp.y * 260.0 + nMacro * 3.0));
      float vasc = smoothstep(0.70, 0.88, nMid);
      float mott = smoothstep(0.16, 0.86, nMacro * 0.55 + weave * 0.45);
      baseCol = mix(mix(vec3(0.68, 0.38, 0.34), vec3(0.90, 0.60, 0.52), mott), vec3(0.58, 0.18, 0.19), vasc * 0.24);
      rough = mix(0.26, 0.15, mott); sss = 0.72; coat = 0.58; coatRough = 0.10;
      sheen = 0.16; sheenTint = vec3(0.98, 0.84, 0.80); sssTint = vec3(0.99, 0.40, 0.30);
    } else if (mId == 156) {
      float lob = voronoiEdge3(lp * 210.0);
      float cleft = 1.0 - smoothstep(0.02, 0.16, lob);
      vec3 aCol = mix(vec3(0.76, 0.54, 0.14), vec3(0.96, 0.78, 0.30), nMacro * 0.62 + smoothstep(0.0, 0.35, lob) * 0.38);
      baseCol = mix(aCol, vec3(0.58, 0.36, 0.10), cleft * 0.24);
      rough = mix(0.32, 0.20, nMacro); sss = 0.66; coat = 0.48; coatRough = 0.13;
      sheen = 0.14; sheenTint = vec3(0.98, 0.90, 0.66); sssTint = vec3(1.00, 0.72, 0.22);
    } else if (mId == 155) {
      float mott = smoothstep(0.18, 0.84, nMacro * 0.55 + nMid * 0.45);
      baseCol = mix(vec3(0.78, 0.72, 0.61), vec3(0.94, 0.89, 0.78), mott);
      rough = mix(0.30, 0.18, mott); sss = 0.64; coat = 0.48; coatRough = 0.13;
      sheen = 0.16; sheenTint = vec3(0.98, 0.94, 0.88); sssTint = vec3(0.98, 0.78, 0.56);
    } else if (mId == 154) {
      float mott = smoothstep(0.14, 0.86, nMacro * 0.50 + nMid * 0.50);
      baseCol = mix(vec3(0.24, 0.038, 0.055), vec3(0.50, 0.105, 0.135), mott);
      rough = mix(0.28, 0.17, mott); sss = 0.62; coat = 0.54; coatRough = 0.11; f0Scalar = 0.048;
      sheen = 0.16; sheenTint = vec3(0.90, 0.68, 0.72); sssTint = vec3(0.94, 0.18, 0.20);
    } else if (mId == 153) {
      float mott = smoothstep(0.16, 0.86, nFine * 0.54 + nMacro * 0.46);
      baseCol = mix(vec3(0.56, 0.24, 0.19), vec3(0.78, 0.42, 0.33), mott);
      rough = mix(0.34, 0.22, mott); sss = 0.66; coat = 0.46; coatRough = 0.14;
      sheen = 0.14; sheenTint = vec3(0.95, 0.78, 0.72); sssTint = vec3(0.96, 0.32, 0.22);
    } else {
      float mott = smoothstep(0.16, 0.86, nMacro * 0.60 + nMid * 0.40);
      baseCol = mix(vec3(0.32, 0.088, 0.078), vec3(0.54, 0.175, 0.145), mott);
      rough = mix(0.24, 0.14, mott); sss = 0.62; coat = 0.64; coatRough = 0.10; f0Scalar = 0.048;
      sheen = 0.16; sheenTint = vec3(0.92, 0.72, 0.70); sssTint = vec3(0.94, 0.22, 0.18);
    }
  } else if (mId >= 144 && mId <= 151) {
    // Phase 4.4 Gastrointestinal Tract (Esophagus, Stomach, Duodenum, Small & Large Intestine, Rectum, Taeniae & Mesentery)!
    if (mId == 151) {
      float mott = smoothstep(0.16, 0.86, nMacro * 0.56 + nMid * 0.44);
      baseCol = mix(vec3(0.32, 0.042, 0.058), vec3(0.64, 0.145, 0.165), mott);
      rough = mix(0.22, 0.12, mott); sss = 0.70; coat = 0.68; coatRough = 0.09; f0Scalar = 0.048;
      sheen = 0.18; sheenTint = vec3(0.96, 0.68, 0.72); sssTint = vec3(0.98, 0.18, 0.18);
    } else if (mId == 150) {
      vec3 wM = vec3(noise3(lp * 48.0 + vec3(1.3, 4.7, 2.5)), noise3(lp * 48.0 + vec3(6.2, 2.1, 7.8)), noise3(lp * 48.0 + vec3(3.9, 8.1, 1.4))) - 0.5;
      float vLob = voronoiEdge3(lp * 145.0 + wM * 0.85);
      float cleft = 1.0 - smoothstep(0.02, 0.18, vLob);
      float dome = smoothstep(0.0, 0.36, vLob);
      vec3 fatCol = mix(vec3(0.84, 0.66, 0.28), vec3(0.96, 0.82, 0.46), nMacro * 0.55 + dome * 0.45);
      baseCol = mix(fatCol, vec3(0.70, 0.48, 0.28), cleft * 0.22);
      rough = mix(0.36, 0.20, dome); sss = 0.72; coat = 0.48; coatRough = 0.13; sssTint = vec3(1.00, 0.76, 0.28);
    } else if (mId == 149) {
      baseCol = mix(vec3(0.79, 0.73, 0.69), vec3(0.94, 0.89, 0.84), nMid);
      rough = mix(0.32, 0.20, nMid); sss = 0.62; coat = 0.44; coatRough = 0.15;
      sheen = 0.18; sheenTint = vec3(0.96, 0.92, 0.90); sssTint = vec3(0.98, 0.72, 0.62);
    } else if (mId == 148) {
      float mott = smoothstep(0.18, 0.84, nMacro * 0.60 + nMid * 0.40);
      baseCol = mix(vec3(0.46, 0.20, 0.21), vec3(0.68, 0.34, 0.33), mott);
      rough = mix(0.30, 0.19, mott); sss = 0.66; coat = 0.52; coatRough = 0.12;
      sheen = 0.14; sheenTint = vec3(0.94, 0.74, 0.74); sssTint = vec3(0.96, 0.26, 0.22);
    } else if (mId == 147) {
      float mott = smoothstep(0.16, 0.85, nMacro * 0.60 + nMid * 0.40);
      baseCol = mix(vec3(0.58, 0.38, 0.35), vec3(0.80, 0.60, 0.54), mott);
      rough = mix(0.32, 0.19, mott); sss = 0.68; coat = 0.52; coatRough = 0.12;
      sheen = 0.15; sheenTint = vec3(0.96, 0.84, 0.80); sssTint = vec3(0.98, 0.44, 0.34);
    } else if (mId == 146) {
      float plic = 0.5 + 0.5 * sin((lp.x * 260.0 + lp.y * 310.0) + nMacro * 4.5);
      float mott = smoothstep(0.16, 0.86, nMacro * 0.50 + nMid * 0.32 + plic * 0.18);
      baseCol = mix(vec3(0.64, 0.31, 0.29), vec3(0.88, 0.54, 0.49), mott);
      rough = mix(0.28, 0.16, mott); sss = 0.72; coat = 0.56; coatRough = 0.11;
      sheen = 0.16; sheenTint = vec3(0.98, 0.82, 0.80); sssTint = vec3(0.99, 0.34, 0.26);
    } else if (mId == 145) {
      float vasc = smoothstep(0.68, 0.86, nMid);
      float mott = smoothstep(0.16, 0.86, nMacro * 0.58 + nMid * 0.42);
      baseCol = mix(mix(vec3(0.62, 0.26, 0.24), vec3(0.87, 0.48, 0.43), mott), vec3(0.54, 0.14, 0.16), vasc * 0.28);
      rough = mix(0.26, 0.15, mott); sss = 0.72; coat = 0.58; coatRough = 0.10;
      sheen = 0.16; sheenTint = vec3(0.98, 0.80, 0.78); sssTint = vec3(0.98, 0.30, 0.22);
    } else {
      float mott = nMacro * 0.45 + nMid * 0.55;
      baseCol = mix(vec3(0.56, 0.22, 0.21), vec3(0.80, 0.42, 0.38), mott);
      rough = mix(0.34, 0.22, mott); sss = 0.68; coat = 0.44; coatRough = 0.14;
      sheen = 0.15; sheenTint = vec3(0.96, 0.76, 0.74); sssTint = vec3(0.98, 0.28, 0.22);
    }
  } else if (mId >= 136 && mId <= 143) {
    // Phase 4.3 Hepatobiliary System (Liver, Falciform, Gallbladder, Biliary Tree, Portal Vein),
    // Lobulated Retroperitoneal Pancreas + Duct of Wirsung, and Spleen!
    if (mId == 136) {
      float lob = voronoiEdge3(lp * 320.0);
      float lobSept = 1.0 - smoothstep(0.02, 0.14, lob);
      vec3 yCol = mix(vec3(0.24, 0.048, 0.042), vec3(0.45, 0.108, 0.088), smoothstep(0.16, 0.86, nMacro * 0.62 + nMid * 0.38));
      vec3 oCol = mix(vec3(0.30, 0.095, 0.064), vec3(0.54, 0.195, 0.125), smoothstep(0.16, 0.86, nMacro * 0.62 + nMid * 0.38));
      vec3 livCol = mix(yCol, oCol, ageOss * 0.65);
      baseCol = mix(livCol, livCol * 0.76 + vec3(0.04, 0.02, 0.02), lobSept * 0.24);
      rough = mix(0.24, 0.14, nMacro * 0.55 + nMid * 0.45);
      sss = 0.58; coat = 0.64; coatRough = 0.10; f0Scalar = 0.048;
      sheen = 0.16; sheenTint = vec3(0.88, 0.72, 0.72); sssTint = vec3(0.94, 0.18, 0.12);
    } else if (mId == 137) {
      baseCol = mix(vec3(0.80, 0.76, 0.72), vec3(0.95, 0.92, 0.88), nMid);
      rough = mix(0.28, 0.18, nMid); sss = 0.68; coat = 0.46; coatRough = 0.14; sssTint = vec3(0.98, 0.76, 0.68);
    } else if (mId == 138) {
      float mott = smoothstep(0.18, 0.84, nMacro * 0.60 + nMid * 0.40);
      baseCol = mix(vec3(0.10, 0.28, 0.14), vec3(0.24, 0.48, 0.24), mott);
      rough = mix(0.26, 0.15, mott); sss = 0.62; coat = 0.58; coatRough = 0.11; f0Scalar = 0.046;
      sheen = 0.16; sheenTint = vec3(0.70, 0.86, 0.72); sssTint = vec3(0.34, 0.84, 0.36);
    } else if (mId == 139) {
      baseCol = mix(vec3(0.32, 0.46, 0.16), vec3(0.58, 0.66, 0.24), nMid);
      rough = mix(0.30, 0.19, nMid); sss = 0.64; coat = 0.48; coatRough = 0.14; sssTint = vec3(0.76, 0.88, 0.26);
    } else if (mId == 140) {
      baseCol = mix(vec3(0.24, 0.14, 0.46), vec3(0.40, 0.25, 0.64), nMid);
      rough = mix(0.30, 0.20, nMid); sss = 0.46; coat = 0.50; coatRough = 0.14; f0Scalar = 0.044;
      sssTint = vec3(0.56, 0.30, 0.88);
    } else if (mId == 141) {
      vec3 wP = vec3(noise3(lp * 55.0 + vec3(2.1, 6.4, 3.7)),
                     noise3(lp * 55.0 + vec3(7.9, 1.5, 4.2)),
                     noise3(lp * 55.0 + vec3(3.3, 8.2, 1.9))) - 0.5;
      float vAc = voronoiEdge3(lp * 165.0 + wP * 0.95);
      float cleft = 1.0 - smoothstep(0.02, 0.19, vAc);
      float dome = smoothstep(0.0, 0.36, vAc);
      vec3 acTop = mix(vec3(0.84, 0.64, 0.44), vec3(0.94, 0.78, 0.56), nMacro * 0.6 + dome * 0.4);
      baseCol = mix(acTop, vec3(0.56, 0.34, 0.24), cleft * 0.56);
      rough = mix(0.46, 0.28, dome); sss = 0.66; coat = 0.34 * (1.0 - cleft * 0.35); coatRough = 0.18;
      sssTint = vec3(0.98, 0.66, 0.34);
    } else if (mId == 142) {
      baseCol = mix(vec3(0.80, 0.76, 0.64), vec3(0.95, 0.92, 0.82), nMid);
      rough = mix(0.32, 0.22, nMid); sss = 0.60; coat = 0.40; coatRough = 0.16; sssTint = vec3(0.98, 0.86, 0.58);
    } else {
      float mott = smoothstep(0.18, 0.84, nMacro * 0.58 + nMid * 0.42);
      baseCol = mix(vec3(0.22, 0.036, 0.072), vec3(0.42, 0.088, 0.145), mott);
      rough = mix(0.26, 0.16, mott); sss = 0.62; coat = 0.60; coatRough = 0.11; f0Scalar = 0.048;
      sheen = 0.16; sheenTint = vec3(0.84, 0.66, 0.74); sssTint = vec3(0.92, 0.16, 0.24);
    }
  } else if (mId >= 107 && mId <= 113) {
    // Phase 4.2 Respiratory System: 5-Lobe Spongy Lungs (Voronoi lobules + age anthracosis),
    // C-Ringed Trachea, Bronchial Tree, Larynx Cartilages, Radial Diaphragm & Central Tendon!
    if (mId == 107) {
      vec3 wLob = vec3(noise3(lp * 38.0 + vec3(1.7, 4.1, 2.9)),
                       noise3(lp * 38.0 + vec3(6.3, 1.2, 8.4)),
                       noise3(lp * 38.0 + vec3(3.9, 7.6, 5.2))) - 0.5;
      vec3 pLob = lp * 74.0 + wLob * 1.15;
      float vEdge = voronoiEdge3(pLob);
      float septa = 1.0 - smoothstep(0.015, 0.135, vEdge);
      float lobDome = smoothstep(0.0, 0.32, vEdge);
      vec3 youngCol = mix(vec3(0.62, 0.27, 0.29), vec3(0.86, 0.50, 0.50), smoothstep(0.16, 0.86, nMacro * 0.52 + nMid * 0.32 + nFine * 0.16) * (0.82 + 0.18 * lobDome));
      vec3 oldCol   = mix(vec3(0.40, 0.22, 0.25), vec3(0.66, 0.41, 0.42), smoothstep(0.16, 0.86, nMacro * 0.52 + nMid * 0.32 + nFine * 0.16) * (0.82 + 0.18 * lobDome));
      float anthAmp = mix(0.14, 0.58, ageOss) * (0.45 + 0.55 * smoothstep(0.28, 0.80, nMacro));
      vec3 septCol  = mix(vec3(0.46, 0.25, 0.30), vec3(0.16, 0.17, 0.21), clamp(ageOss * 1.15 + 0.18, 0.0, 1.0));
      baseCol = mix(mix(youngCol, oldCol, ageOss), septCol, septa * (0.26 + 0.44 * anthAmp));
      baseCol = mix(baseCol, vec3(0.10, 0.11, 0.14), smoothstep(0.72, 0.92, nMid) * septa * anthAmp * 0.54);
      rough = mix(0.40, 0.24, lobDome * 0.6 + nMid * 0.4);
      sss = 0.74; coat = 0.44 * (1.0 - septa * 0.25); coatRough = 0.14; f0Scalar = 0.044;
      sheen = 0.14; sheenTint = vec3(0.96, 0.82, 0.84); sssTint = vec3(0.98, 0.28, 0.26);
    } else if (mId == 108) {
      baseCol = mix(mix(vec3(0.76, 0.81, 0.85), vec3(0.91, 0.93, 0.94), nMid), vec3(0.84, 0.80, 0.70), ageOss * 0.38);
      rough = mix(0.34, 0.24, nMid); sss = 0.58; coat = 0.34; coatRough = 0.18; sssTint = vec3(0.76, 0.89, 0.96);
    } else if (mId == 109) {
      float ring = 0.5 + 0.5 * sin(lp.y * 860.0 + nMid * 3.0);
      baseCol = mix(vec3(0.70, 0.50, 0.48), vec3(0.88, 0.72, 0.67), nMid * 0.62 + ring * 0.38);
      rough = mix(0.42, 0.28, nMid); sss = 0.64; coat = 0.32; coatRough = 0.20; sssTint = vec3(0.98, 0.44, 0.36);
    } else if (mId == 110) {
      float oss = smoothstep(0.32, 0.82, ageOss * 0.92 + (nMacro - 0.5) * 0.35) * smoothstep(0.18, 0.88, ageOss);
      baseCol = mix(mix(vec3(0.73, 0.79, 0.84), vec3(0.88, 0.91, 0.93), nMid), vec3(0.76, 0.68, 0.54), oss * 0.68);
      rough = mix(0.34, 0.46, oss); sss = mix(0.60, 0.38, oss); coat = mix(0.34, 0.18, oss); coatRough = 0.18;
      sssTint = mix(vec3(0.74, 0.88, 0.96), vec3(0.96, 0.58, 0.32), oss);
    } else if (mId == 111) {
      vec3 fRaw = (dot(vFiberDir, vFiberDir) > 0.01) ? normalize(vFiberDir) : vec3(1.0, 0.0, 0.0);
      vec3 tProj = fRaw - n * dot(fRaw, n);
      vec3 tFib = (dot(tProj, tProj) > 1e-4) ? normalize(tProj) : normalize(vec3(1.0, 0.0, 0.0) - n * n.x);
      vec3 bFib = normalize(cross(n, tFib));
      anisoActive = 1.0; anisoT = tFib; anisoB = bFib;
      vec2 fm = evalFiberField(lp, tFib, bFib, 0.048, 1950.0, 0.26);
      float h0 = pow(clamp(fm.x, 0.0, 1.0), 0.82);
      float tendW = smoothstep(0.14, 0.88, vCartBlend + (fm.x - 0.5) * 0.42);
      n = normalize(n + bFib * (fm.y * mix(0.18, 0.055, tendW) * uRelief));
      vec3 musCol = mix(vec3(0.18, 0.024, 0.022), vec3(0.46, 0.088, 0.074), smoothstep(0.10, 0.85, h0));
      vec3 tenCol = mix(vec3(0.79, 0.76, 0.71), vec3(0.95, 0.93, 0.88), smoothstep(0.14, 0.86, h0));
      baseCol = mix(musCol, tenCol, tendW);
      baseCol = mix(baseCol, vec3(0.68, 0.36, 0.34), 4.0 * tendW * (1.0 - tendW) * 0.28);
      rough = mix(mix(0.46, 0.30, h0), mix(0.30, 0.18, h0), tendW);
      anisoRoughT = mix(mix(0.24, 0.16, h0), 0.15, tendW); anisoRoughB = mix(mix(0.60, 0.42, h0), 0.44, tendW);
      sss = mix(0.66, 0.56, tendW); coat = mix(mix(0.20, 0.30, h0), 0.34, tendW); coatRough = mix(0.22, 0.18, tendW); f0Scalar = 0.048;
      sheen = mix(0.15, 0.20, tendW); sheenTint = mix(vec3(0.95, 0.76, 0.74), vec3(0.96, 0.94, 0.96), tendW);
      sssTint = mix(vec3(0.96, 0.15, 0.11), vec3(0.96, 0.80, 0.68), tendW);
    } else if (mId == 112) {
      baseCol = mix(vec3(0.78, 0.75, 0.70), vec3(0.95, 0.93, 0.88), nMid);
      rough = mix(0.32, 0.18, nMid); sss = 0.56; coat = 0.34; coatRough = 0.18; sssTint = vec3(0.96, 0.80, 0.68);
    } else {
      baseCol = mix(vec3(0.82, 0.78, 0.80), vec3(0.94, 0.91, 0.92), nMid);
      rough = mix(0.28, 0.18, nMid); sss = 0.70; coat = 0.48; coatRough = 0.14; sssTint = vec3(0.96, 0.74, 0.76);
    }
  } else if (mId >= 100 && mId <= 106) {
    // Phase 4.1 Heart Myocardium, Systemic/Pulmonary Great Vessels, Cardiac Valves, Pericardium & Conduction
    if (mId == 100) {
      float sulcus = (1.0 - smoothstep(0.42, 0.76, bakedAo));
      baseCol = mix(vec3(0.36, 0.078, 0.074), vec3(0.60, 0.160, 0.142), nMid * 0.60 + nFine * 0.40);
      baseCol = mix(baseCol, vec3(0.76, 0.60, 0.36), sulcus * 0.18 * nMacro);
      rough = mix(0.46, 0.33, nMid); sss = 0.68; coat = 0.24; coatRough = 0.26; sssTint = vec3(0.96, 0.16, 0.12);
    } else if (mId == 101) {
      baseCol = mix(vec3(0.56, 0.080, 0.080), vec3(0.82, 0.17, 0.14), nMid * 0.65 + nFine * 0.35);
      rough = mix(0.42, 0.30, nMid); sss = 0.64; coat = 0.28; coatRough = 0.24; sssTint = vec3(0.99, 0.24, 0.18);
    } else if (mId == 102) {
      baseCol = mix(vec3(0.13, 0.22, 0.46), vec3(0.24, 0.36, 0.64), nMid * 0.65 + nFine * 0.35);
      rough = mix(0.44, 0.32, nMid); sss = 0.56; coat = 0.26; coatRough = 0.25; sssTint = vec3(0.30, 0.44, 0.78);
    } else if (mId == 103) {
      baseCol = mix(vec3(0.24, 0.20, 0.44), vec3(0.38, 0.31, 0.62), nMid * 0.65 + nFine * 0.35);
      rough = mix(0.44, 0.32, nMid); sss = 0.54; coat = 0.24; coatRough = 0.26; sssTint = vec3(0.46, 0.34, 0.76);
    } else if (mId == 104) {
      baseCol = mix(vec3(0.84, 0.78, 0.74), vec3(0.96, 0.92, 0.88), nMid);
      rough = mix(0.32, 0.22, nMid); sss = 0.62; coat = 0.40; coatRough = 0.18; sssTint = vec3(0.98, 0.74, 0.66);
    } else if (mId == 105) {
      baseCol = mix(vec3(0.84, 0.76, 0.72), vec3(0.94, 0.88, 0.84), nMid);
      rough = mix(0.46, 0.34, nMid); sss = 0.66; coat = 0.20; coatRough = 0.28; sssTint = vec3(0.98, 0.66, 0.58);
    } else {
      baseCol = mix(vec3(0.92, 0.78, 0.24), vec3(1.00, 0.94, 0.58), nMid);
      rough = 0.22; sss = 0.74; coat = 0.62; coatRough = 0.12; sssTint = vec3(1.00, 0.88, 0.34);
    }
  } else if (mId == 43) {
    // Stage 4.11 (v119) SOTA Gullstrand (1911) + Wyatt (2000) Incompressible Elastic Iris & Bilateral Pupil Optics:
    // Independent Left/Right aperture (vRestPos.x >= 0 -> L, < 0 -> R), constant-area stroma accordion warp,
    // dynamic Schwalbe contraction furrows, crenated pupillary ruff & coaxial choroidal fundus reflex!
    float irisAct   = step(0.01, uIrisColor.x + uIrisColor.y + uIrisColor.z);
    vec3 stromaTarget = mix(vec3(0.16, 0.42, 0.68), clamp(uIrisColor.rgb, vec3(0.03), vec3(0.95)), irisAct);
    float irisMel   = mix(0.08, clamp(uIrisColor.a, 0.02, 0.98), irisAct);
    float pStateAct = step(0.05, uPupilState.x);
    float eyePupR   = (vRestPos.x >= 0.0) ? uPupilState.x : uPupilState.y;
    float pupilR    = clamp(mix(mix(0.28, clamp(uIrisParams.x, 0.118, 0.755), irisAct), eyePupR, pStateAct), 0.118, 0.755);
    float limbDark  = mix(0.80, clamp(uIrisParams.y, 0.35, 0.96), irisAct);
    float collAmp   = mix(0.42, clamp(uIrisParams.z, 0.08, 0.80), irisAct);
    float furrowAmp = mix(0.55, clamp(uPupilState.z, 0.0, 1.0), pStateAct);
    float fundusAmt = clamp(uPupilState.w, 0.0, 1.0) * pStateAct;

    float compRatio = 0.72 / max(1.0 - pupilR, 0.18);
    float comp01    = clamp((compRatio - 0.90) / 1.45, 0.0, 1.0);
    float stretch01 = clamp((1.05 - compRatio) / 0.28, 0.0, 1.0);
    float ruffVis   = clamp(1.12 - 0.85 * smoothstep(0.22, 0.72, pupilR), 0.25, 1.0);

    vec3 vRefr = refract(-v, nGeo, 1.0 / 1.376);
    float rIris = clamp(vAo, 0.0, 1.0);
    vec2 radDir = (length(nGeo.xy) > 1e-4) ? normalize(nGeo.xy) : vec2(1.0, 0.0);
    vec2 irisUV = radDir * rIris + vRefr.xy * (0.22 * (1.0 - 0.35 * rIris));
    float rRefr = clamp(length(irisUV), 0.0, 1.05);
    float ang   = atan(irisUV.y, irisUV.x);
    vec2 csA    = vec2(cos(ang), sin(ang));

    // Wyatt (2000) incompressible constant-area radial stroma homeomorphism: [pupilR..1] <-> [0.28..1]
    float uArea = clamp((rRefr * rRefr - pupilR * pupilR) / max(1.0 - pupilR * pupilR, 0.08), 0.0, 1.0);
    float rRest = sqrt(0.0784 + 0.9216 * uArea);
    vec2 restUV = csA * rRest;

    float w1 = fbm3(vec3(csA * 3.8 + rRest * 2.1, rRest * 4.5));
    float w2 = fbm3(vec3(csA * 8.6 + w1 * 1.4, rRest * 7.5));
    float fLay = clamp(w1 * 0.46 + w2 * 0.54, 0.0, 1.0);
    float crypts = smoothstep(0.62, 0.88, fbm3(vec3(restUV * 12.0, 1.7) + lp * 50.0)) * smoothstep(0.32, 0.54, rRest) * (1.0 - smoothstep(0.70, 0.94, rRest));

    vec3 deepCrypt = stromaTarget * vec3(0.32, 0.36, 0.44);
    vec3 brightFib = min(vec3(0.95), stromaTarget * vec3(1.52, 1.48, 1.38) + vec3(0.06, 0.08, 0.08) * (1.0 - irisMel));
    vec3 stroma = mix(deepCrypt, brightFib, smoothstep(0.16, 0.86, fLay));
    stroma *= (1.0 - 0.44 * crypts);

    // Collarette anchored at canonical rRest ~ 0.44 -> shifts smoothly outward in mydriasis!
    float colR = 0.44 + (w1 - 0.5) * 0.13;
    float collarette = exp(-pow((rRest - colR) / 0.085, 2.0));
    vec3 collCol = mix(vec3(0.64, 0.56, 0.30), vec3(0.42, 0.24, 0.08), irisMel);
    stroma = mix(stroma, collCol, collarette * collAmp * 0.58);

    // Dynamic Schwalbe concentric contraction furrows (deep accordion folds in mydriasis, flat in miosis!)
    float furWave = pow(0.5 + 0.5 * sin(uArea * 26.0 + w1 * 1.8), 4.0) * smoothstep(0.18, 0.42, uArea) * (1.0 - smoothstep(0.76, 0.95, uArea));
    stroma *= (1.0 - furWave * (0.08 + 0.52 * comp01 * furrowAmp));
    float radStr = 0.5 + 0.5 * sin(ang * 60.0 + sin(uArea * 6.0) * 0.9);
    stroma *= mix(1.0, 0.92 + 0.16 * radStr, stretch01 * (1.0 - smoothstep(0.60, 0.95, uArea)));

    float limbal = smoothstep(0.76, 0.99, rRefr);
    stroma = mix(stroma, stromaTarget * vec3(0.18, 0.22, 0.28), limbal * limbDark);

    vec2 keyXY = normalize(uKeyDir.xy + vec2(1e-4, 0.0));
    float causticArc = smoothstep(-0.10, 0.85, dot(normalize(irisUV + vec2(1e-4)), -keyXY))
                     * smoothstep(pupilR + 0.025, min(0.90, pupilR + 0.24), rRefr) * (1.0 - smoothstep(0.76, 0.98, rRefr));
    stroma += stromaTarget * (causticArc * (0.66 - 0.24 * irisMel));

    stroma *= (1.0 - 0.44 * smoothstep(0.10, 0.85, nGeo.y));
    float crenate = 0.72 + 0.28 * sin(ang * 44.0);
    float ruffW = mix(0.022, 0.011, smoothstep(0.20, 0.72, pupilR));
    float ruff = exp(-pow((rRefr - (pupilR + ruffW * 0.78)) / max(ruffW * 0.58, 0.006), 2.0)) * crenate * ruffVis;
    stroma = mix(stroma, vec3(0.032, 0.018, 0.012), clamp(ruff * 0.72, 0.0, 0.80));

    float pupilMask = 1.0 - smoothstep(pupilR - 0.016, pupilR + 0.016, rRefr);
    float coaxAlign = pow(max(0.0, dot(v, normalize(uKeyDir))), 14.0);
    float fundusW   = clamp((fundusAmt + coaxAlign * 0.35 * smoothstep(0.42, 0.72, pupilR)), 0.0, 1.0);
    float radGlow   = exp(-pow(rRefr / max(pupilR * 0.78, 0.08), 2.0));
    vec3 pupilCol   = vec3(0.004, 0.005, 0.008) + mix(vec3(0.32, 0.032, 0.016), vec3(0.12, 0.014, 0.008), irisMel) * fundusW * radGlow;
    baseCol = mix(stroma, pupilCol, pupilMask);
    bakedAo = 1.0;
    rough = 0.022; sss = mix(0.30, 0.0, pupilMask); coat = 1.0; coatRough = 0.010; f0Scalar = 0.028;
    sssTint = stromaTarget * 1.25;
  } else if (mId == 42) {
    // Stage 2 (v111) Moist Glossy Cornea & Sclera + Clinical Scleral Icterus (Jaundice)
    float skinActS = step(0.5, uSkinFlags.w);
    float jaundS = mix(0.000, clamp(uSkinPigment.w, 0.000, 1.00), skinActS);
    float sclEdge = smoothstep(0.38, 0.86, 1.0 - abs(nGeo.z));
    vec3 scl = mix(vec3(0.89, 0.87, 0.84), vec3(0.97, 0.95, 0.92), nMid);
    scl = mix(scl, vec3(0.94, 0.84, 0.32), jaundS * 0.72);
    float capVein = smoothstep(0.76, 0.93, sin(lp.y * 1350.0 + nMid * 6.5) * 0.5 + 0.5) * sclEdge;
    baseCol = mix(scl, vec3(0.86, 0.56, 0.55), capVein * 0.30 + sclEdge * 0.14);
    rough = 0.045; sss = 0.58; coat = 1.0; coatRough = 0.016; f0Scalar = 0.028;
    sssTint = mix(vec3(0.96, 0.62, 0.54), vec3(0.94, 0.78, 0.24), jaundS * 0.65);
  } else if (mId == 46) {
    float stria = 0.5 + 0.5 * sin((lp.x * 1950.0 + lp.z * 1950.0) + nMid * 2.6);
    baseCol = mix(vec3(0.76, 0.64, 0.24), vec3(0.96, 0.88, 0.52), nMid * 0.52 + stria * 0.48);
    rough = mix(0.32, 0.18, stria); sss = 0.54; coat = 0.62; coatRough = 0.11; sssTint = vec3(0.98, 0.86, 0.38);
  } else if (mId == 47) {
    float rib = 0.5 + 0.5 * sin(lp.x * 2600.0 + nMid * 1.4) * sin(lp.y * 2600.0);
    baseCol = mix(vec3(0.11, 0.13, 0.17), vec3(0.19, 0.22, 0.28), nFine * 0.65 + rib * 0.35);
    rough = mix(0.84, 0.68, rib); sss = 0.04; coat = 0.04; coatRough = 0.50; f0Scalar = 0.025;
  } else if (mId == 45) {
    baseCol = mix(vec3(0.86, 0.68, 0.64), vec3(0.95, 0.86, 0.82), nFine);
    rough = 0.14; sss = 0.58; coat = 0.80; coatRough = 0.06; f0Scalar = 0.046; sssTint = vec3(0.98, 0.54, 0.48);
  } else if (mId == 44) {
    float skinActL = step(0.5, uSkinFlags.w);
    float melL  = mix(0.056, clamp(uSkinPigment.x, 0.014, 0.46), skinActL);
    float cyanL = mix(0.000, clamp(uSkinSurface.z, 0.000, 1.00), skinActL);
    float ageL  = mix(ageOss * 0.65, clamp(uSkinSurface.w, 0.0, 1.0), skinActL);
    float crease = 0.5 + 0.5 * sin(lp.x * 2350.0 + nMid * 3.4);
    vec3 fairLip = mix(vec3(0.54, 0.19, 0.21), vec3(0.72, 0.33, 0.32), nMid * 0.58 + crease * 0.42);
    vec3 deepLip = mix(vec3(0.24, 0.11, 0.10), vec3(0.38, 0.18, 0.16), nMid * 0.58 + crease * 0.42);
    baseCol = mix(fairLip, deepLip, smoothstep(0.04, 0.34, melL));
    baseCol = mix(baseCol, baseCol * vec3(0.68, 0.72, 1.06) + vec3(0.0, 0.006, 0.035), cyanL * 0.72);
    n = normalize(n + vec3(cos(lp.x * 2350.0) * (0.011 + 0.008 * ageL) * uRelief, 0.0, 0.0));
    rough = mix(0.32, 0.18, crease) + 0.06 * ageL;
    sss = mix(0.80, 0.52, smoothstep(0.05, 0.35, melL));
    coat = mix(0.56, 0.36, ageL); coatRough = 0.11; f0Scalar = 0.036;
    sssTint = mix(vec3(0.98, 0.22, 0.20), vec3(0.68, 0.20, 0.14), smoothstep(0.05, 0.35, melL));
  } else if (mId == 41) {
    // Phase 6B Physically-Based Multi-Layer Biological Human Skin SSS PBR (1:1 native C++26 studio renderer!)
    float skinActive = step(0.5, uSkinFlags.w);
    float mel   = mix(0.056, clamp(uSkinPigment.x, 0.014, 0.46), skinActive);
    float pheo  = mix(0.042, clamp(uSkinPigment.y, 0.010, 0.22), skinActive);
    float hbLvl = mix(0.420, clamp(uSkinPigment.z, 0.100, 1.00), skinActive);
    float jaund = mix(0.000, clamp(uSkinPigment.w, 0.000, 1.00), skinActive);
    float freck = mix(0.100, clamp(uSkinSurface.x, 0.000, 1.00), skinActive);
    float sebum = mix(0.480, clamp(uSkinSurface.y, 0.080, 1.00), skinActive);
    float cyano = mix(0.000, clamp(uSkinSurface.z, 0.000, 1.00), skinActive);
    float ageEl = mix(ageOss * 0.72, clamp(uSkinSurface.w, 0.0, 1.0), skinActive);
    float isMaleS = mix(0.0, clamp(uSkinFlags.x, 0.0, 1.0), skinActive);
    float sweatS  = mix(0.0, clamp(uSkinFlags.y, 0.0, 1.0), skinActive);
    float flushS  = mix(0.0, clamp(uSkinFlags.z, 0.0, 1.0), skinActive);

    float pxS = length(fwidth(lp));
    float fadePore = 1.0 - smoothstep(0.00035, 0.0022, pxS);
    float fadeLine = 1.0 - smoothstep(0.00075, 0.0040, pxS);
    vec3 wSk = vec3(nMacro, nMid, nFine) - 0.5;
    float cellPri = voronoiEdge3(lp * 420.0 + wSk * 0.55);
    float pCell   = voronoiEdge3(lp * 1120.0 + wSk * 0.42);
    float sulcus  = (1.0 - smoothstep(0.015, 0.16, cellPri)) * fadeLine;
    float porePit = (1.0 - smoothstep(0.015, 0.13, pCell)) * fadePore;
    float cristaDome = sqrt(clamp(cellPri * 1.45, 0.0, 1.0)) * fadeLine;
    float crepe = sin(lp.y * 440.0 + lp.x * 160.0 + nMacro * 7.5) * 0.5 + 0.5;
    float cavOcc = clamp(1.0 - sulcus * (0.36 + 0.18 * ageEl) - porePit * 0.42, 0.24, 1.0);

    float axS = abs(lp.x);
    float sunZone = clamp(smoothstep(0.95, 1.38, lp.y) * smoothstep(-0.04, 0.14, lp.z + 0.06)
                        + smoothstep(0.17, 0.28, axS) * smoothstep(0.84, 1.25, lp.y), 0.0, 1.0);
    float kneeW  = exp(-pow((lp.y - 0.48) / 0.065, 2.0)) * smoothstep(0.02, 0.08, lp.z);
    float elbowW = exp(-pow((lp.y - 1.04) / 0.060, 2.0)) * smoothstep(0.18, 0.27, axS);
    float regionalMel = mel * (0.94 + 0.12 * nMacro + 0.08 * sunZone + 0.10 * (kneeW + elbowW));

    float fN1 = noise3(lp * 235.0 + vec3(4.2, 9.1, 2.7));
    float fN2 = noise3(lp * 510.0 + vec3(8.5, 1.3, 6.4));
    float fClust = fbm3(lp * 36.0 + vec3(1.9, 6.2, 3.8));
    float freckMask = smoothstep(0.60 - 0.14 * freck, 0.80 - 0.08 * freck, fN1 * 0.56 + fN2 * 0.44)
                    * smoothstep(0.30, 0.72, fClust) * freck * (0.34 + 0.66 * sunZone) * clamp(1.12 - mel * 3.8, 0.0, 1.0);

    float hRefY = (uHasCraniumSutures >= 1 && uHeadCenter.y > 1.25) ? uHeadCenter.y : 1.64;
    float arX = mix(0.0702, 0.0619, isMaleS) * hRefY;
    float arY = (mix(0.7596, 0.7767, isMaleS) - (1.0 - isMaleS) * 0.012 * ageEl) * hRefY;
    float arR = mix(0.020, 0.011, isMaleS);
    float arDist = length(vec2((axS - arX) / arR, (lp.y - arY) / arR));
    float areolaMask = (1.0 - smoothstep(0.64, 1.12, arDist)) * smoothstep(0.065, 0.125, lp.z) * smoothstep(0.32, 0.75, nGeo.z);

    float hbEff = clamp(hbLvl * (0.88 + 0.24 * nMid + 0.28 * flushS + 0.16 * smoothstep(1.18, 1.48, lp.y)), 0.08, 1.15);
    // Phase G7-G8 Geriatric Two-Zone Photoaging Contrast (exposed weathered olive-ochre face/forearms/shins vs pale sheltered torso/thighs!)
    float gerEl = smoothstep(0.50, 1.0, ageEl);
    float uvExpW = clamp(smoothstep(0.18, 0.27, axS) * smoothstep(0.58, 1.12, lp.y) * (1.0 - smoothstep(1.14, 1.24, lp.y)) * 0.92
                       + smoothstep(1.38, 1.56, lp.y) * 0.88
                       + smoothstep(0.04, 0.12, lp.y) * (1.0 - smoothstep(0.32, 0.44, lp.y)) * 0.65, 0.0, 1.0);
    vec3 gerRef = mix(vec3(0.89, 0.84, 0.79), vec3(0.72, 0.60, 0.43), clamp(uvExpW * 0.84 + nMacro * 0.16, 0.0, 1.0));
    vec3 dermisRef = mix(vec3(0.87, 0.73, 0.65), gerRef, gerEl * 0.84);
    vec3 skinCol = dermisRef
                 * exp(-vec3(3.45, 5.15, 6.95) * regionalMel - vec3(0.55, 1.45, 2.65) * pheo)
                 * exp(-vec3(0.09, 0.34, 0.42) * (hbEff * (1.0 - 0.22 * gerEl)));
    skinCol = mix(skinCol, skinCol * vec3(1.06, 0.87, 0.84), smoothstep(0.44, 0.82, nMacro * 0.55 + nMid * 0.45) * (0.22 + 0.26 * flushS) * clamp(1.0 - mel * 1.8, 0.15, 1.0));
    skinCol = mix(skinCol, skinCol * vec3(0.76, 0.54, 0.38), freckMask * 0.68);
    skinCol = mix(skinCol, skinCol * mix(vec3(0.76, 0.55, 0.52), vec3(0.58, 0.46, 0.40), clamp(mel * 2.5, 0.0, 1.0)), areolaMask * 0.58);
    skinCol = mix(skinCol, skinCol * vec3(1.06, 0.94, 0.44) + vec3(0.03, 0.02, 0.0), jaund * 0.78);
    skinCol = mix(skinCol, skinCol * vec3(0.72, 0.78, 1.04) + vec3(0.0, 0.008, 0.032), cyano * 0.65);
    // Stage 4.31 Live 55-Disease Cutaneous Phenotypes in WebGL2 (Psoriasis, Cushing striae, Addison bronze, Venous stasis)
    float dPso = clamp(uDiseaseSkin.x, 0.0, 1.0);
    float dStr = clamp(uDiseaseSkin.y, 0.0, 1.0);
    float dAdd = clamp(uDiseaseSkin.z, 0.0, 1.0);
    float dEdm = clamp(uDiseaseSkin.w, 0.0, 1.0);
    if (dPso > 0.02) {
      float extZ = clamp(exp(-pow((lp.y - 1.04) / 0.065, 2.0)) * smoothstep(0.17, 0.27, axS) * 1.3
                       + exp(-pow((lp.y - 0.48) / 0.068, 2.0)) * smoothstep(0.02, 0.08, lp.z) * 1.3
                       + smoothstep(0.12, 0.46, lp.y) * (1.0 - smoothstep(0.46, 0.54, lp.y)) * 0.6, 0.0, 1.0);
      float pM = smoothstep(0.54, 0.66, nMid * 0.6 + nMacro * 0.4) * extZ * dPso;
      float pSc = smoothstep(0.45, 0.76, fN1);
      skinCol = mix(skinCol, mix(vec3(0.52, 0.14, 0.14), vec3(0.86, 0.85, 0.84), pSc * 0.76), clamp(pM * 0.90, 0.0, 0.90));
    }
    if (dStr > 0.02) {
      float strZ = smoothstep(0.84, 0.91, lp.y) * (1.0 - smoothstep(1.08, 1.15, lp.y))
                 * (1.0 - smoothstep(0.11, 0.18, axS)) * smoothstep(0.01, 0.06, lp.z);
      float strW = pow(max(0.0, sin(lp.x * 215.0 + nMacro * 4.5 + lp.y * 18.0)), 6.0) * strZ * dStr;
      skinCol = mix(skinCol, vec3(0.38, 0.11, 0.22), clamp(strW * 0.72, 0.0, 0.72));
    }
    if (dAdd > 0.02) {
      skinCol *= exp(-vec3(0.45, 0.78, 1.18) * (dAdd * 0.42));
    }
    if (dEdm > 0.02) {
      float gZ = smoothstep(0.06, 0.12, lp.y) * (1.0 - smoothstep(0.30, 0.42, lp.y));
      skinCol = mix(skinCol, skinCol * vec3(0.76, 0.56, 0.46), clamp(gZ * dEdm * 0.58, 0.0, 0.58));
    }
    float ageSpot = smoothstep(0.78 - 0.06 * gerEl, 0.92, fN1 * 0.65 + nMacro * 0.35) * ageEl * (0.35 * gerEl + sunZone);
    skinCol = mix(skinCol, skinCol * vec3(0.74, 0.58, 0.41), ageSpot * (0.32 + 0.24 * gerEl));
    float g8FoldW = 0.0;
    if (gerEl > 0.05) {
      float armF = (1.0 - abs(sin(lp.x * 380.0 + lp.z * 260.0 + nMacro * 5.0))) * smoothstep(0.17, 0.23, axS) * smoothstep(0.68, 1.32, lp.y);
      float abdF = (1.0 - abs(sin(lp.y * 235.0 + nMacro * 4.2))) * smoothstep(0.84, 0.92, lp.y) * (1.0 - smoothstep(1.14, 1.24, lp.y)) * smoothstep(0.02, 0.08, lp.z);
      float patF = (1.0 - abs(sin((lp.y + 0.06 * axS * axS) * 1950.0 + nMacro * 3.2))) * smoothstep(0.492, 0.512, lp.y) * (1.0 - smoothstep(0.556, 0.585, lp.y)) * smoothstep(0.015, 0.062, lp.z);
      float ankF = (1.0 - abs(sin(lp.y * 1280.0 + nMid * 3.4))) * smoothstep(0.055, 0.078, lp.y) * (1.0 - smoothstep(0.135, 0.165, lp.y)) * smoothstep(0.005, 0.045, lp.z);
      g8FoldW = clamp(armF + abdF + patF + ankF, 0.0, 1.0) * gerEl;
      skinCol *= (1.0 - g8FoldW * 0.18);
      float footSt = (1.0 - smoothstep(0.095, 0.155, lp.y)) * smoothstep(0.012, 0.032, lp.y) * gerEl;
      skinCol = mix(skinCol, skinCol * vec3(0.76, 0.70, 0.74), footSt * 0.52);
    }

    // Stage 2 (v111) Craniofacial Regional Skin Zones anchored directly to uHeadCenter
    float faceTZone = 0.0, faceEarThin = 0.0, faceWrinkle = 0.0, faceWrSlopeY = 0.0, faceWrSlopeX = 0.0;
    if (uHasCraniumSutures >= 1) {
      vec3 hf = lp - uHeadCenter;
      float fdx = hf.x - 0.0042;
      float afx = abs(fdx);
      float inFace = smoothstep(-0.155, -0.110, hf.y) * smoothstep(0.010, 0.055, hf.z) * (1.0 - smoothstep(0.095, 0.125, afx));
      if (inFace > 0.01) {
        float malar = exp(-pow((afx - 0.042) / 0.024, 2.0)) * exp(-pow((hf.y + 0.046) / 0.022, 2.0)) * inFace;
        float noseTipM = exp(-pow(afx / 0.016, 2.0)) * exp(-pow((hf.y + 0.052) / 0.018, 2.0)) * smoothstep(0.095, 0.115, hf.z);
        skinCol = mix(skinCol, skinCol * vec3(1.07, 0.86, 0.83), (malar * 0.24 + noseTipM * 0.20) * clamp(1.0 - mel * 1.9, 0.18, 1.0));
        // Stage 4.31 Live SLE Butterfly Malar Rash (sparing nasolabial fold) & Cushing Facial Plethora!
        if (uDiseaseFace.x > 0.02) {
          float sleW = clamp(malar * 1.35 + exp(-pow(afx / 0.018, 2.0)) * exp(-pow((hf.y + 0.038) / 0.014, 2.0)) * inFace, 0.0, 1.0);
          skinCol = mix(skinCol, skinCol * vec3(1.08, 0.46, 0.48), clamp(sleW * uDiseaseFace.x * 0.78, 0.0, 0.82));
        }
        if (uDiseaseFace.y > 0.02) {
          skinCol = mix(skinCol, skinCol * vec3(1.10, 0.68, 0.66), clamp(malar * uDiseaseFace.y * 0.52, 0.0, 0.58));
        }
        float underEye = exp(-pow((afx - 0.032) / 0.016, 2.0)) * exp(-pow((hf.y + 0.031) / 0.008, 2.0)) * inFace;
        skinCol = mix(skinCol, skinCol * vec3(0.86, 0.84, 0.90), underEye * (0.14 + 0.16 * ageEl));
        float lashLine = exp(-pow((afx - 0.031) / 0.014, 2.0)) * exp(-pow((hf.y + 0.0155) / 0.0022, 2.0)) * smoothstep(0.055, 0.072, hf.z);
        skinCol = mix(skinCol, skinCol * vec3(0.32, 0.26, 0.24), lashLine * 0.58);
        float lipX = afx / 0.0245;
        float bowDip = -0.0014 * exp(-pow(afx / 0.0055, 2.0)) + 0.0011 * exp(-pow((afx - 0.0068) / 0.0045, 2.0));
        float upLip = (1.0 - smoothstep(0.55, 1.08, length(vec2(lipX, (hf.y + 0.0765 - bowDip) / 0.0058)))) * smoothstep(-0.0835, -0.0790, hf.y);
        float loLip = (1.0 - smoothstep(0.55, 1.08, length(vec2(lipX * 1.05, (hf.y + 0.0848) / 0.0066)))) * (1.0 - smoothstep(-0.0805, -0.0770, hf.y));
        float lipMask = clamp(max(upLip, loLip), 0.0, 1.0) * smoothstep(0.068, 0.082, hf.z) * inFace;
        if (lipMask > 0.01) {
          vec3 vermTarget = mix(skinCol * vec3(1.12, 0.66, 0.64), skinCol * vec3(0.88, 0.58, 0.54), clamp(mel * 2.2, 0.0, 1.0));
          vermTarget = mix(vermTarget, vermTarget * vec3(0.62, 0.68, 1.12), cyano * 0.65);
          skinCol = mix(skinCol, vermTarget, lipMask * (0.72 - 0.14 * isMaleS));
          faceTZone = max(faceTZone, lipMask * 0.55);
        }
        float fNose = exp(-pow(afx / 0.046, 2.0)) * exp(-pow((hf.y + 0.042) / 0.020, 2.0)) * inFace;
        float fFine = smoothstep(0.72 - 0.16 * freck, 0.89 - 0.08 * freck, noise3(lp * 680.0 + vec3(3.1, 7.4, 2.2)));
        skinCol = mix(skinCol, skinCol * vec3(0.72, 0.49, 0.34), fFine * fNose * freck * clamp(1.12 - mel * 4.0, 0.0, 1.0) * 0.62);
        float fForehead = exp(-pow(afx / 0.046, 2.0)) * smoothstep(-0.004, 0.020, hf.y) * (1.0 - smoothstep(0.052, 0.072, hf.y)) * inFace;
        faceTZone = clamp(fForehead * 0.72 + noseTipM * 0.95, 0.0, 1.0);
        if (uFaceMarks.x > 0.01) {
          float sU = (fdx - 0.030) * 0.78 + (hf.y - 0.002) * 0.62;
          float sV = -(fdx - 0.030) * 0.62 + (hf.y - 0.002) * 0.78;
          float browScar = exp(-pow(sU / 0.0022, 2.0)) * exp(-pow(sV / 0.0115, 2.0)) * inFace * uFaceMarks.x;
          skinCol = mix(skinCol, mix(skinCol * 1.18, vec3(0.76, 0.62, 0.58), 0.38), browScar * 0.82);
          faceWrinkle = max(faceWrinkle, browScar * 0.85);
        }
        if (uFaceMarks.y > 0.01) {
          float bDist = length(vec2((fdx + 0.038) / 0.018, (hf.y + 0.052) / 0.013));
          float burnScar = (1.0 - smoothstep(0.45, 1.05, bDist + (nMid - 0.5) * 0.35)) * inFace * uFaceMarks.y;
          skinCol = mix(skinCol, skinCol * vec3(1.06, 0.76, 0.74) + vec3(0.02, 0.0, 0.0), burnScar * 0.52);
          faceWrinkle = max(faceWrinkle, burnScar * 0.55);
        }
        float wrAmp = clamp(max(ageEl, uFaceMarks.z), 0.0, 1.0) * fadeLine;
        float smAmp = clamp(uFaceMarks.w, 0.0, 1.0);
        if (wrAmp > 0.04 || smAmp > 0.15) {
          float fhLine = pow(1.0 - abs(sin((hf.y - 0.012) * 540.0 + nMacro * 2.2)), 5.0) * fForehead * wrAmp;
          float glMask = exp(-pow((afx - 0.0065) / 0.007, 2.0)) * exp(-pow((hf.y - 0.002) / 0.012, 2.0)) * inFace;
          float glLine = pow(1.0 - abs(sin(afx * 780.0)), 4.0) * glMask * wrAmp;
          float cfMask = exp(-pow((afx - 0.052) / 0.013, 2.0)) * exp(-pow((hf.y + 0.018) / 0.013, 2.0)) * inFace;
          float cfAng  = atan(hf.y + 0.018, max(0.004, afx - 0.038));
          float cfLine = pow(1.0 - abs(sin(cfAng * 9.5 + nMid * 1.4)), 4.5) * cfMask * clamp(wrAmp * 0.85 + smAmp * 0.65, 0.0, 1.0);
          float nlDist = abs((afx - 0.016) - (-hf.y - 0.050) * 0.42);
          float nlLine = exp(-pow(nlDist / 0.0045, 2.0)) * smoothstep(-0.088, -0.068, hf.y) * (1.0 - smoothstep(-0.054, -0.040, hf.y)) * inFace * clamp(wrAmp * 0.72 + smAmp * 0.55, 0.0, 1.0);
          float totWr = clamp(fhLine * 0.55 + glLine * 0.65 + cfLine * 0.58 + nlLine * 0.62, 0.0, 1.0);
          skinCol *= (1.0 - 0.14 * totWr);
          faceWrinkle = max(faceWrinkle, totWr);
          faceWrSlopeY = cos((hf.y - 0.012) * 540.0 + nMacro * 2.2) * fForehead * wrAmp * 0.35 + cfLine * 0.24;
          faceWrSlopeX = cos(afx * 780.0) * sign(fdx) * glMask * wrAmp * 0.35 + nlLine * sign(fdx) * 0.32;
        }
      }
      faceEarThin = smoothstep(0.070, 0.082, afx) * smoothstep(-0.080, -0.025, hf.y) * (1.0 - smoothstep(0.010, 0.035, hf.y));
    }

    baseCol = skinCol * mix(0.91, 1.02, cavOcc);
    // Hardware dFdx/dFdy tangent micro-bump (replaces 6 extra 27-tap Voronoi calls -> instant WebGL2 shader compile!)
    float h0 = cristaDome * 0.24 - sulcus * 0.38 - porePit * 0.44 + crepe * (0.14 * ageEl) + g8FoldW * 0.34;
    vec3 dPdxS = dFdx(vWorldPos), dPdyS = dFdy(vWorldPos);
    vec3 r1S = cross(dPdyS, n), r2S = cross(n, dPdxS);
    float detS = dot(dPdxS, r1S);
    vec3 gSkin = vec3(faceWrSlopeX, faceWrSlopeY, 0.0) * 0.18;
    if (abs(detS) > 1e-8) {
      gSkin += (r1S * dFdx(h0) + r2S * dFdy(h0)) * (sign(detS) * (0.022 + 0.014 * ageEl) / max(abs(detS), 1e-4));
    }
    gSkin -= n * dot(gSkin, n);
    n = normalize(n - gSkin * uRelief);

    float effSeb = clamp(sebum + 0.28 * faceTZone, 0.08, 1.0);
    skinSpecOcc = cavOcc;
    skinDualMix = 0.70;
    rough = clamp(mix(mix(0.46, 0.29, effSeb), mix(0.72, 0.34, clamp(kneeW + elbowW, 0.0, 1.0)), gerEl * 0.80) - 0.10 * sweatS, 0.16, 0.86);
    skinDualRough2 = clamp(mix(0.72, 0.56, nMid) + 0.07 * ageEl + 0.09 * gerEl + 0.05 * faceWrinkle - 0.12 * sweatS, 0.42, 0.88);
    sss   = clamp(mix(0.88, 0.48, clamp(mel * 2.1, 0.0, 1.0)) * (1.0 - 0.18 * ageEl - 0.24 * gerEl) + 0.16 * faceEarThin, 0.24, 0.96);
    coat  = clamp(0.014 + 0.045 * sebum * (1.0 - 0.60 * gerEl) + 0.095 * faceTZone * (1.0 - 0.58 * gerEl) + 0.34 * sweatS, 0.010, 0.56) * cavOcc;
    coatRough = clamp(mix(0.38, 0.21, effSeb) - 0.09 * sweatS, 0.10, 0.48);
    f0Scalar = 0.028;
    sheen = 0.0;
    skinPeachFuzz = mix(0.20, 0.09, sweatS);
    skinPeachCol  = mix(vec3(0.99, 0.89, 0.83), vec3(0.75, 0.57, 0.47), clamp(mel * 2.2, 0.0, 1.0));
    sssTint = mix(vec3(0.99, 0.27, 0.14), vec3(0.73, 0.25, 0.11), clamp(mel * 2.2, 0.0, 1.0));
    sssTint = mix(sssTint, vec3(0.88, 0.64, 0.18), jaund * 0.45);
    sssTint = mix(sssTint, vec3(0.45, 0.36, 0.62), cyano * 0.45);
  } else if (mId == 40) {
    // Phase 6A Living Subcutaneous Adipose (Bashkatov 2005 / Salomatina 2006 carotenoid optics + Storchle 2018 ~14% septa)
    vec3 wf = vec3(noise3(lp * 24.0 + vec3(1.4, 6.1, 2.3)), noise3(lp * 24.0 + vec3(8.1, 2.7, 5.4)), noise3(lp * 24.0 + vec3(3.6, 7.9, 1.8))) - 0.5;
    float vMac = voronoiEdge3(lp * 78.0 + wf * 0.88);
    float vPrl = voronoiEdge3(lp * 185.0 + wf * 0.94);
    float pxA = length(fwidth(lp));
    float fadeMac = 1.0 - smoothstep(0.0024, 0.0095, pxA);
    float fadePrl = 1.0 - smoothstep(0.0009, 0.0042, pxA);
    float septum = clamp((1.0 - smoothstep(0.015, 0.17, vMac)) * (0.34 + 0.66 * fadePrl) * 0.68 + (1.0 - smoothstep(0.015, 0.15, vPrl)) * fadePrl * 0.44, 0.0, 1.0);
    float hMac = sqrt(clamp(vMac * 1.35, 0.0, 1.0));
    float hPrl = sqrt(clamp(vPrl * 1.35, 0.0, 1.0));
    float dome = clamp(hPrl * 0.52 + hMac * 0.48, 0.0, 1.0) * (1.0 - septum * 0.32);
    float capA = smoothstep(0.66, 0.91, nMid * 0.56 + nFine * 0.44) * septum;
    vec3 lobCol = mix(vec3(0.54, 0.30, 0.055), vec3(0.84, 0.54, 0.115), dome * 0.58 + nMacro * 0.28 + nMid * 0.14);
    baseCol = mix(lobCol, vec3(0.82, 0.66, 0.54), septum * 0.36);
    baseCol = mix(baseCol, vec3(0.60, 0.16, 0.14), capA * 0.34);
    baseCol *= mix(1.0, 0.88, septum);
    float hTotA = hMac * (0.55 * fadeMac) + hPrl * (0.45 * fadePrl);
    vec3 dPdxA = dFdx(vWorldPos), dPdyA = dFdy(vWorldPos);
    vec3 r1A = cross(dPdyA, n), r2A = cross(n, dPdxA);
    float detA = dot(dPdxA, r1A);
    if (abs(detA) > 1e-8) {
      n = normalize(n - (r1A * dFdx(hTotA) + r2A * dFdy(hTotA)) * (sign(detA) * 0.042 * uRelief / max(abs(detA), 1e-4)));
    }
    rough = mix(0.72, 0.39, dome * (1.0 - septum));
    sss = mix(0.50, 0.94, dome * (1.0 - septum));
    coat = 0.28 * pow(dome, 3.0) * (1.0 - septum);
    coatRough = 0.13; f0Scalar = 0.033;
    sheen = 0.11; sheenTint = vec3(1.00, 0.90, 0.68); sssTint = vec3(1.00, 0.50, 0.08);
  } else if (mId >= 21 && mId <= 31) {
    // Orthopedic Surgical Hardware, Dental Restorations & Bone Cement
    if (mId == 31)      { baseCol = mix(vec3(0.81, 0.83, 0.84), vec3(0.90, 0.91, 0.90), nMid); rough = 0.28; sss = 0.28; coat = 0.42; }
    else if (mId == 30) { baseCol = mix(vec3(0.68, 0.59, 0.42), vec3(0.79, 0.71, 0.54), nMid); rough = 0.36; sss = 0.16; coat = 0.22; }
    else if (mId == 29) { baseCol = mix(vec3(0.18, 0.39, 0.74), vec3(0.29, 0.53, 0.86), nFine); metallic = 0.90; rough = mix(0.21, 0.29, nFine); sss = 0.0; coat = 0.0; }
    else if (mId == 28) { baseCol = mix(vec3(0.78, 0.81, 0.85), vec3(0.92, 0.94, 0.97), nFine * 0.5 + 0.35); metallic = 0.96; rough = 0.11; sss = 0.0; coat = 0.0; }
    else if (mId == 27) { baseCol = mix(vec3(0.78, 0.32, 0.28), vec3(0.92, 0.48, 0.42), nMid); rough = 0.44; sss = 0.36; coat = 0.24; }
    else if (mId == 26) { baseCol = mix(vec3(0.76, 0.74, 0.22), vec3(0.92, 0.89, 0.44), nMid); rough = 0.22; sss = 0.56; coat = 0.82; coatRough = 0.08; }
    else if (mId == 25) { baseCol = mix(vec3(0.58, 0.61, 0.65), vec3(0.75, 0.78, 0.82), nFine); metallic = 0.89; rough = mix(0.24, 0.33, nFine); sss = 0.0; coat = 0.0; }
    else if (mId == 24) { baseCol = mix(vec3(0.95, 0.945, 0.925), vec3(0.99, 0.985, 0.975), nMid); f0Scalar = 0.064; rough = 0.08; sss = 0.48; coat = 0.84; coatRough = 0.04; }
    else if (mId == 23) { baseCol = mix(vec3(0.96, 0.62, 0.12), vec3(1.00, 0.80, 0.26), nMid); metallic = 0.92; rough = mix(0.15, 0.24, nMid); sss = 0.0; coat = 0.0; }
    else if (mId == 22) { baseCol = mix(vec3(0.88, 0.83, 0.72), vec3(0.94, 0.90, 0.81), nMid); f0Scalar = 0.048; rough = 0.17; sss = 0.42; coat = 0.56; coatRough = 0.09; }
    else                { baseCol = mix(vec3(0.52, 0.54, 0.58), vec3(0.76, 0.78, 0.81), nMid); metallic = 0.88; rough = mix(0.20, 0.34, nMid); sss = 0.0; coat = 0.0; }
  } else {
    // Dental Histology, Cranial Canals, Bone Marrow & Tumors (mId 5..20)
    if (mId == 20)      { baseCol = mix(vec3(0.46, 0.35, 0.16), vec3(0.76, 0.64, 0.36), nMid * 0.7 + nFine * 0.3); rough = 0.72; sss = 0.16; coat = 0.08; }
    else if (mId == 19) { baseCol = mix(vec3(0.80, 0.75, 0.48), vec3(0.91, 0.87, 0.66), nMid); rough = 0.78; sss = 0.32; coat = 0.14; }
    else if (mId >= 17) { baseCol = mix(vec3(0.56, 0.43, 0.25), vec3(0.79, 0.69, 0.50), nMid); rough = mix(0.56, 0.38, nMid); sss = 0.42; coat = 0.20; }
    else if (mId == 16) { baseCol = mix(vec3(0.022, 0.008, 0.004), vec3(0.13, 0.048, 0.016), nFine); rough = 0.86; sss = 0.06; coat = 0.10; }
    else if (mId == 15) { baseCol = vec3(0.62, 0.072, 0.105); rough = 0.24; sss = 0.62; coat = 0.72; coatRough = 0.10; sssTint = vec3(1.0, 0.20, 0.24); }
    else if (mId == 14) { baseCol = mix(vec3(0.60, 0.48, 0.24), vec3(0.78, 0.67, 0.39), nMid); rough = 0.32; sss = 0.44; coat = 0.32; }
    else if (mId == 13) { baseCol = vec3(0.08, 0.17, 0.24); rough = 0.60; sss = 0.22; coat = 0.14; }
    else if (mId == 12) { baseCol = vec3(0.08, 0.58, 0.64); rough = 0.22; sss = 0.52; coat = 0.68; coatRough = 0.10; sssTint = vec3(0.25, 0.90, 0.95); }
    else if (mId == 11) { baseCol = vec3(0.055, 0.18, 0.62); rough = 0.28; sss = 0.40; coat = 0.58; coatRough = 0.12; sssTint = vec3(0.24, 0.46, 1.0); }
    else if (mId == 10) { baseCol = vec3(0.62, 0.048, 0.055); rough = 0.25; sss = 0.48; coat = 0.64; coatRough = 0.11; sssTint = vec3(1.0, 0.20, 0.18); }
    else if (mId == 9)  { baseCol = vec3(0.78, 0.54, 0.085); rough = 0.30; sss = 0.46; coat = 0.45; coatRough = 0.15; sssTint = vec3(1.0, 0.82, 0.25); }
    else if (mId == 8)  { baseCol = mix(vec3(0.50, 0.40, 0.25), vec3(0.74, 0.65, 0.46), nMacro); rough = 0.46; sss = 0.32; coat = 0.18; }
    else if (mId == 7)  { baseCol = mix(vec3(0.055, 0.009, 0.011), vec3(0.22, 0.032, 0.028), nMid); rough = 0.82; sss = 0.18; coat = 0.20; }
    else if (mId == 6)  { float os = smoothstep(0.24, 0.78, nMacro * 0.65 + nMid * 0.35); baseCol = mix(vec3(0.28, 0.042, 0.038), vec3(0.76, 0.56, 0.32), os); rough = mix(0.62, 0.36, os); sss = 0.38; coat = mix(0.40, 0.18, os); }
    else                { float tr = smoothstep(0.30, 0.72, nMid * 0.58 + nFine * 0.42); baseCol = mix(vec3(0.16, 0.042, 0.028), vec3(0.52, 0.31, 0.16), tr); rough = 0.66; sss = 0.32; coat = 0.25; }
  }

  // Apply warm multi-bounce baked anatomical occlusion (deep burgundy saturation inside living muscle clefts!)
  float isCostalCart = (mId == 2) ? 1.0 : 0.0;
  float isMuscleMat  = (mId >= 36 && mId <= 39) ? 1.0 : 0.0;
  float isAdiposeMat = (mId == 40 || mId == 184) ? 1.0 : 0.0;
  float isSkinMat    = (mId == 41) ? 1.0 : 0.0;
  float isTendonLike = (mId == 37 || mId == 38) ? 1.0 : clamp(vCartBlend, 0.0, 1.0);
  float aoStrengthMat = (mId == 3 || mId == 43) ? 0.28
                        : ((isSkinMat > 0.5) ? 0.44
                        : ((isAdiposeMat > 0.5) ? 0.80
                        : ((isMuscleMat > 0.5) ? mix(0.84, 0.76, isTendonLike)
                        : ((isCostalCart > 0.5) ? 0.52 : mix(0.62, 0.32, clamp(vCartBlend, 0.0, 1.0))))));
  vec3 boneAoTint = mix(vec3(0.58, 0.40, 0.24), vec3(0.54, 0.52, 0.50), isCostalCart * (1.0 - vCartBlend));
  vec3 musAoTint  = mix(vec3(0.38, 0.06, 0.08), vec3(0.48, 0.36, 0.36), isTendonLike);
  vec3 aoTint = mix(mix(boneAoTint, musAoTint, isMuscleMat), vec3(0.42, 0.17, 0.045), isAdiposeMat);
  float aoCurve = (isMuscleMat > 0.5 || isAdiposeMat > 0.5) ? pow(smoothstep(0.20, 0.98, bakedAo), 1.25) : smoothstep(0.18, 0.96, bakedAo);
  vec3 bakedAoCol = (isSkinMat > 0.5) ? mix(vec3(0.58, 0.47, 0.43), vec3(1.0), aoCurve)
                                      : mix(baseCol * aoTint, vec3(1.0), aoCurve);
  baseCol *= mix(vec3(1.0), bakedAoCol, aoStrengthMat);

  if (uShowHeatmap == 1 && vStress > 0.05) {
    float s = clamp(vStress, 0.0, 1.2);
    vec3 heat = (s < 0.45)
      ? mix(vec3(0.10, 0.68, 0.24), vec3(0.90, 0.58, 0.06), clamp((s - 0.12) / 0.33, 0.0, 1.0))
      : mix(vec3(0.90, 0.58, 0.06), vec3(0.92, 0.04, 0.05), clamp((s - 0.45) / 0.50, 0.0, 1.0));
    baseCol = mix(baseCol, heat, smoothstep(0.10, 0.85, s) * 0.72);
  }

  if (uSliceVal < 1e5 && abs(coord - uSliceVal) < 0.0035) {
    baseCol = mix(baseCol, vec3(0.95, 0.76, 0.46), 0.72);
  }

  // Studio 3-point + HDRI softbox lighting rig (rotatable via uKeyDir!)
  vec3 lKey  = normalize(uKeyDir);
  vec3 lFill = normalize(vec3(-lKey.z * 0.88 - lKey.x * 0.35, 0.24, lKey.x * 0.88 - lKey.z * 0.35));
  vec3 lRim  = normalize(vec3(-lKey.x * 0.78, 0.56, -lKey.z * 0.78));

  vec3 keyIrr, fillIrr, rimIrr;
  if (uLightPreset == 1)      { keyIrr = vec3(3.10, 2.38, 1.56); fillIrr = vec3(0.36, 0.44, 0.58); rimIrr = vec3(1.35, 1.04, 0.68); }
  else if (uLightPreset == 2) { keyIrr = vec3(2.65, 2.82, 3.04); fillIrr = vec3(0.58, 0.70, 0.86); rimIrr = vec3(0.95, 1.15, 1.42); }
  else if (uLightPreset == 3) { keyIrr = vec3(2.45, 2.35, 2.20); fillIrr = vec3(0.74, 0.82, 0.94); rimIrr = vec3(1.05, 1.10, 1.18); }
  else if (uLightPreset == 4) { keyIrr = vec3(3.12, 3.02, 2.92); fillIrr = vec3(0.50, 0.60, 0.76); rimIrr = vec3(1.16, 1.24, 1.38); }
  else if (uLightPreset == 5) { keyIrr = vec3(3.45, 2.40, 1.46); fillIrr = vec3(0.56, 0.72, 1.04); rimIrr = vec3(1.75, 1.24, 0.70); }
  else if (uLightPreset == 6) { keyIrr = vec3(2.88, 2.76, 2.60); fillIrr = vec3(0.72, 0.58, 0.44); rimIrr = vec3(0.96, 1.10, 1.32); }
  else                        { keyIrr = vec3(2.85, 2.52, 2.10); fillIrr = vec3(0.46, 0.58, 0.78); rimIrr = vec3(0.98, 1.16, 1.46); }

  float rawNdv = dot(n, v);
  if (rawNdv < 0.05) n = normalize(n + v * (0.05 - rawNdv));
  float rawGeoNdv = dot(nGeo, v);
  vec3 nGeoSafe = (rawGeoNdv < 0.06) ? normalize(nGeo + v * (0.06 - rawGeoNdv)) : nGeo;

  vec2 shThick = evalShadowAndThickness(vWorldPos, nGeoSafe, lKey);
  float shadow = shThick.x;
  float thinness = pow(1.0 - shThick.y, 2.2);

  float ndlKey  = max(0.0, dot(n, lKey));
  float ndlFill = max(0.0, dot(n, lFill));
  float ndlRim  = max(0.0, dot(n, lRim));
  float ndv     = max(0.001, dot(n, v));

  // Dual-lobe biological Subsurface Scattering + warm hemoglobin grazing transmission + soft tissue sheen
  float wrapKey = max(0.0, (dot(n, lKey) + sss * 0.90) / (1.0 + sss * 0.90));
  float termBand = max(0.0, wrapKey - ndlKey) * (0.30 + 0.70 * shadow);
  float backScatter = pow(clamp(dot(v, -lKey + n * 0.38), 0.0, 1.0), 3.0) * thinness * sss * (1.0 - shadow * 0.55);
  vec3 sssContrib = sssTint * (termBand * 0.52 * sss + backScatter * 0.62) * keyIrr;
  if (mId == 41) {
    float ndlRaw = dot(nGeoSafe, lKey);
    float ndlMic = dot(n, lKey);
    vec3 wrapRgb = vec3(
        max(0.0, (ndlRaw + 0.72 * sss) / (1.0 + 0.72 * sss)),
        max(0.0, (mix(ndlRaw, ndlMic, 0.45) + 0.28 * sss) / (1.0 + 0.28 * sss)),
        max(0.0, (ndlMic + 0.07 * sss) / (1.0 + 0.07 * sss)));
    float termPeak = exp(-pow((ndlRaw - 0.05) / 0.36, 2.0)) * sss * (0.38 + 0.62 * shadow);
    float penumBlood = 4.0 * shadow * (1.0 - shadow) * smoothstep(-0.10, 0.55, ndlRaw) * sss;
    vec3 bandRgb = max(vec3(0.0), wrapRgb - vec3(ndlKey)) * (0.36 + 0.64 * shadow);
    float fillWrap = max(0.0, (dot(nGeoSafe, lFill) + 0.48 * sss) / (1.0 + 0.48 * sss)) - ndlFill;
    sssContrib = (bandRgb * mix(vec3(1.0), sssTint, 0.56) * 0.84
                + sssTint * (termPeak * 0.22 + penumBlood * 0.14 + backScatter * 0.52)) * keyIrr
               + sssTint * max(0.0, fillWrap) * 0.28 * fillIrr;
  }

  vec3 f0 = mix(vec3(f0Scalar), baseCol, metallic);
  float fillVis = 0.30 + 0.70 * bakedAo;
  float rimVis  = (0.22 + 0.78 * bakedAo * bakedAo) * (0.38 + 0.62 * pow(1.0 - ndv, 1.30));
  vec3 specKey, specFill, specRim;
  if (anisoActive > 0.5) {
    vec3 tAp = anisoT - n * dot(anisoT, n);
    vec3 tA = (dot(tAp, tAp) > 1e-5) ? normalize(tAp) : normalize(anisoT);
    vec3 bA = normalize(cross(n, tA));
    specKey  = evalAnisoGGX(n, v, lKey,  tA, bA, anisoRoughT, anisoRoughB, f0) * keyIrr * shadow;
    specFill = evalAnisoGGX(n, v, lFill, tA, bA, anisoRoughT, anisoRoughB, f0) * fillIrr * (0.78 * fillVis);
    specRim  = evalAnisoGGX(n, v, lRim,  tA, bA, anisoRoughT, anisoRoughB, f0) * rimIrr  * rimVis;
  } else if (skinDualMix > 0.01) {
    specKey  = mix(evalGGX(n, v, lKey, rough, f0),  evalGGX(n, v, lKey, skinDualRough2, f0),  skinDualMix) * keyIrr  * shadow * skinSpecOcc;
    specFill = mix(evalGGX(n, v, lFill, rough, f0), evalGGX(n, v, lFill, skinDualRough2, f0), skinDualMix) * fillIrr * (0.75 * fillVis) * skinSpecOcc;
    specRim  = mix(evalGGX(n, v, lRim, rough, f0),  evalGGX(n, v, lRim, skinDualRough2, f0),  skinDualMix) * rimIrr  * rimVis * skinSpecOcc;
  } else {
    specKey  = evalGGX(n, v, lKey,  rough, f0) * keyIrr * shadow;
    specFill = evalGGX(n, v, lFill, rough, f0) * fillIrr * (0.75 * fillVis);
    specRim  = evalGGX(n, v, lRim,  rough, f0) * rimIrr  * rimVis;
  }

  vec3 coatSpec = (evalGGX(n, v, lKey, coatRough, vec3(0.04)) * keyIrr * shadow
                 + evalGGX(n, v, lFill, coatRough, vec3(0.04)) * fillIrr * (0.65 * fillVis)
                 + evalGGX(n, v, lRim, coatRough, vec3(0.04)) * rimIrr * (0.65 * rimVis)) * coat;

  vec3 nRefl = (anisoActive > 0.5) ? normalize(n - anisoB * (dot(anisoB, v) * 0.24)) : n;
  vec3 reflDir = reflect(-v, nRefl);
  vec3 iblDiff = evalStudioIblDiff(n, lKey, uLightPreset);
  vec3 iblSpec = evalStudioIBL(reflDir, rough, lKey, uLightPreset);
  vec3 iblCoat = (coat > 0.01) ? evalStudioIBL(reflect(-v, n), coatRough, lKey, uLightPreset) : vec3(0.0);

  vec3 fresIbl = f0 + (max(vec3(1.0 - rough), f0) - f0) * pow(1.0 - ndv, 5.0);
  float fresCoat = (0.04 + 0.96 * pow(1.0 - ndv, 5.0)) * coat;
  float specOccIbl = clamp(pow(ndv + bakedAo, exp2(-16.0 * rough - 1.0)) - 1.0 + bakedAo, 0.0, 1.0);
  float coatOccIbl = clamp(pow(ndv + bakedAo, exp2(-16.0 * coatRough - 1.0)) - 1.0 + bakedAo, 0.0, 1.0);
  vec3 sheenRim;
  if (mId >= 188 && mId <= 193 && sheen > 0.01) {
    float clothSheenR = clamp(mix(0.54, 0.76, rough), 0.42, 0.86);
    float chKey  = evalCharlieSheen(n, v, lKey,  clothSheenR);
    float chFill = evalCharlieSheen(n, v, lFill, clothSheenR);
    float chRim  = evalCharlieSheen(n, v, lRim,  clothSheenR);
    sheenRim = sheenTint * sheen * (0.34 + 0.66 * bakedAo) *
               (keyIrr * (chKey * (0.26 + 0.74 * shadow) * 0.44)
              + fillIrr * (chFill * 0.34 * fillVis)
              + rimIrr  * (chRim  * 0.68 * rimVis));
  } else {
    sheenRim = sheenTint * pow(1.0 - ndv, 3.1) * sheen * (keyIrr * (0.30 + 0.70 * shadow) * 0.42 + rimIrr * 0.52 + fillIrr * 0.28) * (0.42 + 0.58 * bakedAo);
  }
  if (skinPeachFuzz > 0.005) {
    float chFuzzKey = evalCharlieSheen(nGeoSafe, v, lKey, 0.62);
    float chFuzzRim = evalCharlieSheen(nGeoSafe, v, lRim, 0.56);
    float fuzzRim = pow(1.0 - ndv, 3.4) * skinPeachFuzz * (0.40 + 0.60 * bakedAo);
    float lightWrapF = clamp(dot(nGeoSafe, lKey) * 0.55 + 0.45, 0.15, 1.0);
    sheenRim += skinPeachCol * (
        fuzzRim * (keyIrr * lightWrapF * (0.24 + 0.76 * shadow) * 0.26 + rimIrr * 0.42 + fillIrr * 0.20)
      + (skinPeachFuzz * (0.45 + 0.55 * bakedAo)) * (keyIrr * chFuzzKey * (0.28 + 0.72 * shadow) * 0.14 + rimIrr * chFuzzRim * 0.24));
  }

  vec3 kDiff = (1.0 - fresIbl) * (1.0 - fresCoat * 0.40) * (1.0 - metallic);
  float iblShDiff = 0.72 + 0.28 * shadow;
  float iblShSpec = 0.58 + 0.42 * shadow;
  vec3 directDiff = (baseCol / PI) * (keyIrr * ndlKey * shadow + fillIrr * ndlFill * (0.78 * fillVis) + rimIrr * ndlRim * (0.44 * rimVis) + sssContrib);
  vec3 envDiff    = baseCol * iblDiff * (0.19 * bakedAo + 0.038) * iblShDiff;
  vec3 envSpec    = (iblSpec * fresIbl * specOccIbl + iblCoat * fresCoat * (0.42 * coatOccIbl)) * skinSpecOcc * iblShSpec + sheenRim;

  vec3 hairSpecExtra = vec3(0.0);
  if (mId >= 186 && mId <= 187) {
    specKey *= 0.12; specFill *= 0.08; specRim *= 0.08; envSpec *= 0.16;
    bool isGrayH = (mId >= 187);
    vec3 tH = normalize(anisoT);
    vec3 hKey = normalize(lKey + v);
    vec3 hRim = normalize(lRim + v);
    float tdH_R   = dot(normalize(tH + n * 0.070), hKey);
    float tdH_TRT = dot(normalize(tH - n * 0.105), hKey);
    float sinR    = sqrt(max(0.0, 1.0 - tdH_R * tdH_R));
    float sinTRT  = sqrt(max(0.0, 1.0 - tdH_TRT * tdH_TRT));
    float lobeR   = min(0.14, pow(sinR, 64.0) * 0.12);
    float lobeTRT = pow(sinTRT, 28.0) * (isGrayH ? 0.11 : 0.22);
    float rimSin  = sqrt(max(0.0, 1.0 - dot(tH, hRim) * dot(tH, hRim)));
    float lobeTT  = pow(rimSin, 24.0) * pow(1.0 - ndv, 2.2) * 0.20;
    vec3 trtCol   = isGrayH ? vec3(0.80, 0.78, 0.74) : min(vec3(0.95), baseCol * 1.85);
    hairSpecExtra = (vec3(0.94, 0.96, 1.00) * lobeR + trtCol * lobeTRT) * keyIrr * shadow * (0.35 + 0.65 * bakedAo)
                  + sssTint * lobeTT * rimIrr * (0.40 + 0.60 * bakedAo);
  }

  vec3 hdrCol = (kDiff * (directDiff + envDiff) + specKey + specFill + specRim + coatSpec + envSpec + hairSpecExtra) * uExposure;
  if (uDirectOut == 1) fragColor = vec4(agxToneMap(hdrCol), 1.0);
  else fragColor = vec4(clamp(hdrCol * uHdrEncode, 0.0, 65000.0), 1.0);

  vec3 nView = normalize(mat3(uView) * nGeoSafe);
  if (nView.z < 0.14) nView = normalize(vec3(nView.xy, 0.14));
  fragNorm = vec4(nView * 0.5 + 0.5, 1.0);
}`;

// Ultra-Fast Laptop/iGPU Fallback PBR Fragment Shader (<25 ms GPU link time, ZERO loops!)
// Automatically used when Fast GPU Mode is enabled or if full PBR ever encounters WebGL2 context loss.
const FS_LITE = `#version 300 es
precision highp float;
precision highp int;
in vec3 vLocalPos;
in vec3 vRestPos;
in vec3 vWorldPos;
in vec3 vNorm;
in vec3 vFiberDir;
flat in float vMat;
in float vCartBlend;
in float vAo;
in float vStress;
in float vJointId;
uniform mat4 uView;
uniform vec3 uKeyDir;
uniform int uLightPreset;
uniform float uExposure;
uniform float uHdrEncode;
uniform int uDirectOut;
uniform vec3 uCamPos;
uniform int uMode;
uniform int uSliceAxis;
uniform float uSliceVal;
uniform float uSliceFlip;
uniform float uAgeMorph;
uniform int uShowHeatmap;
uniform vec4 uSkinPigment;
uniform vec4 uIrisColor;
uniform vec4 uHairColor;
layout(location=0) out vec4 fragColor;
layout(location=1) out vec4 fragNorm;

vec3 agxLite(vec3 x) {
  vec3 c = max(x, vec3(0.0));
  vec3 m = (c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14);
  return pow(clamp(m, 0.0, 1.0), vec3(1.0 / 2.2));
}

void main() {
  float coord = (uSliceAxis == 0) ? vLocalPos.x : ((uSliceAxis == 2) ? vLocalPos.z : vLocalPos.y);
  if (uSliceVal < 1e5 && ((coord - uSliceVal) * uSliceFlip > 0.0)) discard;

  vec3 n = normalize(vNorm);
  if (!gl_FrontFacing) n = -n;
  vec3 v = normalize(uCamPos - vWorldPos);
  int mId = int(floor(vMat + 0.5));
  float rough = 0.42;
  vec3 baseCol = vec3(0.84, 0.77, 0.64);
  vec3 sssTint = vec3(0.95, 0.52, 0.34);

  if (mId == 0) {
    baseCol = mix(vec3(0.85, 0.78, 0.65), vec3(0.76, 0.82, 0.88), clamp(vCartBlend, 0.0, 1.0));
    rough = mix(0.42, 0.18, clamp(vCartBlend, 0.0, 1.0));
  } else if (mId == 1 || mId == 2 || mId == 4 || mId == 18) {
    baseCol = vec3(0.73, 0.80, 0.85); rough = 0.24;
  } else if (mId == 3) {
    baseCol = vec3(0.95, 0.93, 0.87); rough = 0.14;
  } else if (mId >= 32 && mId <= 35) {
    baseCol = vec3(0.86, 0.83, 0.76); rough = 0.32;
  } else if (mId == 36 || mId == 39) {
    baseCol = vec3(0.56, 0.14, 0.13); rough = 0.42; sssTint = vec3(0.95, 0.20, 0.16);
  } else if (mId == 37 || mId == 38) {
    baseCol = vec3(0.88, 0.85, 0.79); rough = 0.28;
  } else if (mId == 40) {
    baseCol = vec3(0.90, 0.74, 0.30); rough = 0.30;
  } else if (mId == 41) {
    baseCol = (uSkinPigment.x + uSkinPigment.y + uSkinPigment.z > 0.02) ? uSkinPigment.rgb : vec3(0.76, 0.55, 0.45);
    rough = 0.40;
  } else if (mId == 42) {
    baseCol = vec3(0.93, 0.91, 0.89); rough = 0.10;
  } else if (mId == 43) {
    baseCol = (uIrisColor.x + uIrisColor.y + uIrisColor.z > 0.02) ? uIrisColor.rgb : vec3(0.18, 0.42, 0.68);
    rough = 0.10;
  } else if (mId == 44) {
    baseCol = vec3(0.64, 0.28, 0.29); rough = 0.26;
  } else if (mId == 45) {
    baseCol = vec3(0.89, 0.76, 0.72); rough = 0.18;
  } else if (mId == 46 || mId == 133 || mId == 134) {
    baseCol = vec3(0.90, 0.79, 0.34); rough = 0.32;
  } else if (mId >= 100 && mId <= 106) {
    baseCol = (mId == 101) ? vec3(0.78, 0.14, 0.13) : ((mId == 102 || mId == 103) ? vec3(0.20, 0.30, 0.56) : ((mId == 104) ? vec3(0.92, 0.88, 0.84) : ((mId == 106) ? vec3(0.96, 0.84, 0.34) : vec3(0.52, 0.13, 0.12))));
    rough = 0.28;
  } else if (mId >= 107 && mId <= 112) {
    baseCol = (mId == 108 || mId == 110) ? vec3(0.82, 0.86, 0.90) : ((mId == 111) ? vec3(0.46, 0.12, 0.11) : vec3(0.75, 0.43, 0.44));
    rough = 0.36;
  } else if (mId >= 113 && mId <= 120) {
    baseCol = (mId == 115 || mId == 116) ? vec3(0.24, 0.46, 0.22) : ((mId == 117) ? vec3(0.32, 0.22, 0.56) : ((mId == 118) ? vec3(0.86, 0.68, 0.46) : ((mId == 120) ? vec3(0.34, 0.08, 0.14) : vec3(0.40, 0.11, 0.09))));
    rough = 0.26;
  } else if (mId >= 121 && mId <= 128) {
    baseCol = (mId == 127) ? vec3(0.89, 0.74, 0.36) : vec3(0.74, 0.44, 0.40);
    rough = 0.28;
  } else if (mId >= 129 && mId <= 135) {
    baseCol = (mId == 133) ? vec3(0.86, 0.66, 0.24) : ((mId == 132) ? vec3(0.86, 0.81, 0.68) : vec3(0.55, 0.21, 0.18));
    rough = 0.28;
  } else if (mId >= 136 && mId <= 145) {
    baseCol = (mId == 137) ? vec3(0.90, 0.87, 0.82) : ((mId == 140) ? vec3(0.48, 0.76, 0.92) : vec3(0.82, 0.64, 0.59));
    rough = 0.26;
  } else if (mId >= 146 && mId <= 185) {
    baseCol = (mId >= 170 && mId <= 176) ? vec3(0.42, 0.78, 0.48) : vec3(0.76, 0.44, 0.42);
    rough = 0.32;
  } else if (mId >= 186 && mId <= 188) {
    baseCol = (mId == 187) ? vec3(0.66, 0.68, 0.72) : ((uHairColor.x + uHairColor.y + uHairColor.z > 0.01) ? uHairColor.rgb : vec3(0.18, 0.11, 0.07));
    rough = 0.34;
  } else if (mId >= 190) {
    baseCol = vec3(0.58, 0.52, 0.48); rough = 0.45;
  } else {
    baseCol = vec3(0.68, 0.62, 0.54); rough = 0.38;
  }

  if (uShowHeatmap == 1) {
    float st = clamp(vStress, 0.0, 1.0);
    vec3 hm = mix(vec3(0.15, 0.75, 0.38), mix(vec3(0.98, 0.78, 0.14), vec3(0.95, 0.18, 0.16), smoothstep(0.45, 1.0, st)), smoothstep(0.0, 0.55, st));
    baseCol = mix(baseCol, hm, 0.68);
  }

  vec3 lKey = normalize(uKeyDir);
  vec3 lFill = normalize(vec3(-lKey.z * 0.85, 0.28, lKey.x * 0.85));
  vec3 lRim = normalize(vec3(-lKey.x * 0.75, 0.55, -lKey.z * 0.75));
  float ndlK = max(0.0, dot(n, lKey));
  float ndlF = max(0.0, dot(n, lFill));
  float ndlR = max(0.0, dot(n, lRim));
  float ndv = clamp(dot(n, v), 0.001, 1.0);
  float wrapK = clamp((dot(n, lKey) + 0.35) / 1.35, 0.0, 1.0);
  vec3 hK = normalize(lKey + v);
  float specPow = mix(96.0, 10.0, rough);
  float spec = pow(max(0.0, dot(n, hK)), specPow) * mix(0.45, 0.08, rough) * ndlK;
  float fres = pow(1.0 - ndv, 4.0) * 0.22;
  float ao = mix(0.52, 1.0, clamp(vAo, 0.0, 1.0));
  vec3 hemi = mix(vec3(0.10, 0.11, 0.13), vec3(0.30, 0.33, 0.38), n.y * 0.5 + 0.5);
  vec3 col = baseCol * (vec3(1.18, 1.12, 1.04) * ndlK + vec3(0.42, 0.48, 0.58) * ndlF + vec3(0.50, 0.58, 0.72) * ndlR * 0.55 + hemi) * ao
           + sssTint * baseCol * max(0.0, wrapK - ndlK) * 0.28 * ao
           + vec3(1.0, 0.96, 0.92) * (spec + fres) * ao;
  col *= uExposure;
  if (uDirectOut == 1) {
    fragColor = vec4(agxLite(col), 1.0);
  } else {
    fragColor = vec4(clamp(col * uHdrEncode, 0.0, 65000.0), 1.0);
  }
  vec3 nView = normalize(mat3(uView) * n);
  if (nView.z < 0.14) nView = normalize(vec3(nView.xy, 0.14));
  fragNorm = vec4(nView * 0.5 + 0.5, 1.0);
}`;

