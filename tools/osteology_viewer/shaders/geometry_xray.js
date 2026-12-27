// SPDX-License-Identifier: AGPL-3.0-only
// WebGL2 Shadow Map, 20-Joint GPU Skinning Vertex Shader & Beer-Lambert X-Ray Fragment Shader
"use strict";

// ============================================================================
// SOTA WebGL2 Photorealistic Osteology Pipeline (v14):
//   Pass 1: 2048x2048 Soft PCF Shadow Map + Subsurface Thickness Depth
//   Pass 2: Photographic Studio Cyclorama + Shadow-Receiving Floor + MRT PBR Bone/Enamel
//           (GGX Dual-Lobe Clearcoat + Procedural Studio HDRI Softbox IBL +
//            Multi-Scale Osteon/Periosteum Micro-Detail + Back-Lit Bone SSS)
//   Pass 3: Half-Res Dual-Scale Depth-Normal SSAO + Edge-Preserving Bilateral Blur
//   Pass 4: Quarter-Res Optical Bloom + Multi-Bounce Colored AO + AgX Filmic Tone Mapping + FXAA
// ============================================================================

const SHADOW_VS = `#version 300 es
layout(location=0) in vec3 aPosF;
layout(location=1) in vec3 aNormF;
layout(location=2) in vec3 aPosM;
layout(location=3) in vec3 aNormM;
layout(location=4) in vec3 aPosAge;
layout(location=5) in float aMat;
layout(location=6) in float aAo;
layout(location=7) in float aJointId;
uniform mat4 uLightVP;
uniform mat4 uModel;
uniform mat4 uJointMats[20];
uniform mat4 uSpineMats[12];
uniform vec4 uSpineBounds;
uniform float uSpineZ;
uniform int uUseRig;
uniform int uUseSpineSpline;
uniform float uSexMorph;
uniform float uAgeMorph;
uniform int uPathoKind;
uniform float uPathoSev;
uniform float uPathoMask[32];
uniform vec3 uLesionCenter;
uniform vec4 uHideToothPt;
out vec3 vLocalPos;

float spineStationParam(vec3 rp, int jid) {
  float yEff = rp.y;
  if (jid == 2 && rp.z > uSpineZ + 0.015) yEff += clamp((rp.z - uSpineZ) * 0.28, 0.0, 0.085);
  float y0 = uSpineBounds.x, yT = uSpineBounds.y, yC = uSpineBounds.z, yH = uSpineBounds.w;
  if (yEff <= yT) return clamp((yEff - y0) / max(0.02, yT - y0), 0.0, 1.0) * 3.0;
  if (yEff <= yC) return 3.0 + clamp((yEff - yT) / max(0.02, yC - yT), 0.0, 1.0) * 5.0;
  return 8.0 + clamp((yEff - yC) / max(0.02, yH - yC), 0.0, 1.0) * 3.0;
}

void main() {
  vec3 p = mix(aPosF, aPosM, uSexMorph) + (aPosAge - aPosF) * uAgeMorph;
  vec3 n = normalize(mix(aNormF, aNormM, clamp(uSexMorph, 0.0, 1.0)));
  int jid = clamp(int(aJointId + 0.5), 0, 19);
  if (uHideToothPt.w > 0.0005 && ((aMat > 2.5 && aMat < 3.5) || (aMat > 13.5 && aMat < 14.5))) {
    float dxT = p.x - uHideToothPt.x, dzT = p.z - uHideToothPt.z, dyT = p.y - uHideToothPt.y;
    if (length(vec2(dxT, dzT)) < uHideToothPt.w && abs(dyT) < 0.014) {
      p = uHideToothPt.xyz;
    }
  }
  if (uPathoMask[28] > 0.01 && aMat > 2.5 && aMat < 3.5) {
    float wearM = (0.0007 + 0.0020 * uPathoMask[28]);
    float occW = smoothstep(0.45, 0.92, abs(n.y));
    p.y -= sign(n.y) * wearM * occW;
  }
  if (uUseRig == 1) {
    float sevPag = uPathoMask[8];
    if (sevPag > 0.01 && jid == 17) {
      float u = clamp((p.y - 0.07) / 0.38, 0.0, 1.0);
      float bow = sin(u * 3.14159265);
      p.z += 0.024 * sevPag * bow;
      p.x -= 0.014 * sevPag * bow;
      p += n * (0.0045 * sevPag * bow);
    }
    float sevOst = (jid == 15) ? uPathoMask[1] : ((jid == 17) ? uPathoMask[2] : 0.0);
    if (sevOst > 0.01 && aMat < 0.5) {
      float dLes = length(p - uLesionCenter);
      float env = exp(-(dLes * dLes) / 0.0022);
      float mth = sin(p.x * 130.0 + p.y * 165.0) * cos(p.z * 140.0);
      p += n * (sevOst * env * (0.0065 + 0.0032 * mth));
    }
    float sevPec = uPathoMask[18] - uPathoMask[17];
    if (abs(sevPec) > 0.01 && jid == 2 && p.z > uSpineZ + 0.045) {
      float yMid = mix(uSpineBounds.y, uSpineBounds.z, 0.42);
      float wX = exp(-(p.x * p.x) / 0.0085);
      float wY = exp(-((p.y - yMid) * (p.y - yMid)) / 0.0095);
      float wZ = smoothstep(uSpineZ + 0.055, uSpineZ + 0.145, p.z);
      p.z += sevPec * 0.036 * wX * wY * wZ;
    }
    float sevRad = uPathoMask[21];
    if (sevRad > 0.01 && (jid == 11 || jid == 13)) {
      float uFore = clamp((1.06 - p.y) / 0.27, 0.0, 1.0);
      p.y += 0.042 * sevRad * uFore;
      p.x -= 0.026 * sevRad * uFore * uFore;
    }
    float sevDdh = uPathoMask[22];
    if (sevDdh > 0.01 && jid == 15) {
      float wProx = smoothstep(0.55, 0.88, p.y);
      p.y += 0.016 * sevDdh * wProx;
      p.x -= 0.014 * sevDdh * wProx;
    }
    float sevHv = uPathoMask[23];
    if (sevHv > 0.01 && jid == 19 && p.x > -0.14 && p.z > 0.035) {
      float wToe = smoothstep(0.055, 0.135, p.z) * smoothstep(-0.135, -0.055, p.x);
      p.x -= 0.020 * sevHv * wToe;
    }
  }
  if (uUseRig == 1) {
    mat4 jm;
    if (uUseSpineSpline == 1 && (jid == 1 || jid == 2 || jid == 3)) {
      float sf = spineStationParam(p, jid);
      int i0 = clamp(int(floor(sf)), 0, 10);
      float fr = clamp(sf - float(i0), 0.0, 1.0);
      jm = uSpineMats[i0] * (1.0 - fr) + uSpineMats[i0 + 1] * fr;
    } else {
      jm = uJointMats[jid];
    }
    p = (jm * vec4(p, 1.0)).xyz;
  }
  vLocalPos = p;
  if (aMat >= 197.5 && aMat <= 200.5) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
  } else {
    gl_Position = uLightVP * (uModel * vec4(p, 1.0));
  }
}`;

const SHADOW_FS = `#version 300 es
precision highp float;
in vec3 vLocalPos;
uniform int uSliceAxis;
uniform float uSliceVal;
uniform float uSliceFlip;
void main() {
  float coord = (uSliceAxis == 0) ? vLocalPos.x : ((uSliceAxis == 2) ? vLocalPos.z : vLocalPos.y);
  if (uSliceVal < 1e5 && ((coord - uSliceVal) * uSliceFlip > 0.0)) discard;
}`;

// GPU Skinned + Morphed Clinical CT Osteology Shader (20-Joint Rig + F/M + Age + PBR/IBL/SSS + Shadow Map)
const VS = `#version 300 es
layout(location=0) in vec3 aPosF;
layout(location=1) in vec3 aNormF;
layout(location=2) in vec3 aPosM;
layout(location=3) in vec3 aNormM;
layout(location=4) in vec3 aPosAge;
layout(location=5) in float aMat;
layout(location=6) in float aAo;
layout(location=7) in float aJointId;
layout(location=8) in vec2 aFiberOct;
uniform mat4 uMvp;
uniform mat4 uModel;
uniform mat4 uJointMats[20];
uniform mat4 uSpineMats[12];
uniform vec4 uSpineBounds; // [yLumbar, yThorax, yCervical, yCranium]
uniform float uSpineZ;
uniform float uJointStress[20];
uniform int uUseRig;
uniform int uUseSpineSpline;
uniform float uSexMorph;
uniform float uAgeMorph;
uniform int uPathoKind;
uniform float uPathoSev;
uniform float uPathoMask[32];
uniform vec3 uLesionCenter;
uniform vec4 uHideToothPt;
out vec3 vLocalPos;
out vec3 vRestPos;
out vec3 vWorldPos;
out vec3 vNorm;
out vec3 vFiberDir;
flat out float vMat;
out float vCartBlend;
out float vAo;
out float vStress;
out float vJointId;

float spineStationParam(vec3 rp, int jid) {
  float yEff = rp.y;
  if (jid == 2 && rp.z > uSpineZ + 0.015) {
    yEff += clamp((rp.z - uSpineZ) * 0.28, 0.0, 0.085);
  }
  float y0 = uSpineBounds.x, yT = uSpineBounds.y, yC = uSpineBounds.z, yH = uSpineBounds.w;
  if (yEff <= yT) {
    return clamp((yEff - y0) / max(0.02, yT - y0), 0.0, 1.0) * 3.0;
  } else if (yEff <= yC) {
    return 3.0 + clamp((yEff - yT) / max(0.02, yC - yT), 0.0, 1.0) * 5.0;
  } else {
    return 8.0 + clamp((yEff - yC) / max(0.02, yH - yC), 0.0, 1.0) * 3.0;
  }
}

vec3 decodeOctFiber(vec2 e) {
  vec3 v = vec3(e.xy, 1.0 - abs(e.x) - abs(e.y));
  if (v.z < 0.0) {
    v.xy = (1.0 - abs(v.yx)) * vec2(v.x >= 0.0 ? 1.0 : -1.0, v.y >= 0.0 ? 1.0 : -1.0);
  }
  return normalize(v);
}

void main() {
  vec3 p = mix(aPosF, aPosM, uSexMorph) + (aPosAge - aPosF) * uAgeMorph;
  vec3 n = normalize(mix(aNormF, aNormM, clamp(uSexMorph, 0.0, 1.0)));
  vec3 fDir = (dot(aFiberOct, aFiberOct) > 1e-4) ? decodeOctFiber(aFiberOct) : vec3(0.0, 1.0, 0.0);
  int jid = clamp(int(aJointId + 0.5), 0, 19);
  vRestPos = p;
  vJointId = float(jid);
  if (uHideToothPt.w > 0.0005 && ((aMat > 2.5 && aMat < 3.5) || (aMat > 13.5 && aMat < 14.5))) {
    float dxT = p.x - uHideToothPt.x, dzT = p.z - uHideToothPt.z, dyT = p.y - uHideToothPt.y;
    if (length(vec2(dxT, dzT)) < uHideToothPt.w && abs(dyT) < 0.014) {
      p = uHideToothPt.xyz;
    }
  }
  if (uPathoMask[28] > 0.01 && aMat > 2.5 && aMat < 3.5) {
    float wearM = (0.0007 + 0.0020 * uPathoMask[28]);
    float occW = smoothstep(0.45, 0.92, abs(n.y));
    p.y -= sign(n.y) * wearM * occW;
  }

  if (uUseRig == 1) {
    float sevPag = uPathoMask[8];
    if (sevPag > 0.01 && jid == 17) {
      float u = clamp((p.y - 0.07) / 0.38, 0.0, 1.0);
      float bow = sin(u * 3.14159265);
      p.z += 0.024 * sevPag * bow;
      p.x -= 0.014 * sevPag * bow;
      p += n * (0.0045 * sevPag * bow);
    }
    float sevOst = (jid == 15) ? uPathoMask[1] : ((jid == 17) ? uPathoMask[2] : 0.0);
    if (sevOst > 0.01 && aMat < 0.5) {
      float dLes = length(p - uLesionCenter);
      float env = exp(-(dLes * dLes) / 0.0022);
      float mth = sin(p.x * 130.0 + p.y * 165.0) * cos(p.z * 140.0);
      p += n * (sevOst * env * (0.0065 + 0.0032 * mth));
    }
    float sevPec = uPathoMask[18] - uPathoMask[17];
    if (abs(sevPec) > 0.01 && jid == 2 && p.z > uSpineZ + 0.045) {
      float yMid = mix(uSpineBounds.y, uSpineBounds.z, 0.42);
      float wX = exp(-(p.x * p.x) / 0.0085);
      float wY = exp(-((p.y - yMid) * (p.y - yMid)) / 0.0095);
      float wZ = smoothstep(uSpineZ + 0.055, uSpineZ + 0.145, p.z);
      p.z += sevPec * 0.036 * wX * wY * wZ;
    }
    float sevRad = uPathoMask[21];
    if (sevRad > 0.01 && (jid == 11 || jid == 13)) {
      float uFore = clamp((1.06 - p.y) / 0.27, 0.0, 1.0);
      p.y += 0.042 * sevRad * uFore;
      p.x -= 0.026 * sevRad * uFore * uFore;
    }
    float sevDdh = uPathoMask[22];
    if (sevDdh > 0.01 && jid == 15) {
      float wProx = smoothstep(0.55, 0.88, p.y);
      p.y += 0.016 * sevDdh * wProx;
      p.x -= 0.014 * sevDdh * wProx;
    }
    float sevHv = uPathoMask[23];
    if (sevHv > 0.01 && jid == 19 && p.x > -0.14 && p.z > 0.035) {
      float wToe = smoothstep(0.055, 0.135, p.z) * smoothstep(-0.135, -0.055, p.x);
      p.x -= 0.020 * sevHv * wToe;
    }
  }

  vStress = 0.0;
  if (uUseRig == 1) {
    mat4 jm;
    if (uUseSpineSpline == 1 && (jid == 1 || jid == 2 || jid == 3)) {
      float sf = spineStationParam(p, jid);
      int i0 = clamp(int(floor(sf)), 0, 10);
      float fr = clamp(sf - float(i0), 0.0, 1.0);
      jm = uSpineMats[i0] * (1.0 - fr) + uSpineMats[i0 + 1] * fr;
    } else {
      jm = uJointMats[jid];
    }
    p = (jm * vec4(p, 1.0)).xyz;
    n = normalize(mat3(jm) * n);
    fDir = normalize(mat3(jm) * fDir);
    vStress = uJointStress[jid];
  }
  vLocalPos = p;
  vec4 wp = uModel * vec4(p, 1.0);
  vWorldPos = wp.xyz;
  vNorm = normalize(mat3(uModel) * n);
  vFiberDir = normalize(mat3(uModel) * fDir);
  if (aMat >= 232.5) {
    vMat = 2.0;
    vCartBlend = clamp((aMat - 232.0) / 23.0, 0.0, 1.0);
  } else if (aMat >= 210.5) {
    vMat = 0.0;
    vCartBlend = clamp((aMat - 210.0) / 22.0, 0.0, 1.0);
  } else if (aMat >= 113.5 && aMat <= 134.5) {
    vMat = 111.0;
    vCartBlend = clamp((aMat - 114.0) / 20.0, 0.0, 1.0);
  } else if (aMat >= 99.5) {
    vMat = aMat;
    vCartBlend = 0.0;
  } else if (aMat >= 49.5) {
    vMat = 36.0;
    vCartBlend = clamp((aMat - 50.0) / 48.0, 0.0, 1.0);
  } else if (aMat > 17.5 && aMat < 18.5) {
    vMat = 0.0;
    vCartBlend = 1.0;
  } else {
    vMat = aMat;
    vCartBlend = 0.0;
  }
  vAo = aAo;
  gl_Position = uMvp * wp;
}`;

// Dedicated lightweight Hospital-Grade Digital Radiograph (X-Ray) Fragment Shader (split from PBR FS for instant <150ms link!)
const XRAY_FS = `#version 300 es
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
uniform vec3 uCamPos;
uniform int uSliceAxis;
uniform float uSliceVal;
uniform float uSliceFlip;
uniform float uAgeMorph;
uniform float uHdrEncode;
uniform int uDirectOut;
uniform float uPathoMask[32];
uniform vec3 uLesionCenter;
layout(location=0) out vec4 fragColor;
layout(location=1) out vec4 fragNorm;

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

void main() {
  float coord = (uSliceAxis == 0) ? vLocalPos.x : ((uSliceAxis == 2) ? vLocalPos.z : vLocalPos.y);
  if (uSliceVal < 1e5 && ((coord - uSliceVal) * uSliceFlip > 0.0)) discard;

  vec3 n = normalize(vNorm);
  if (!gl_FrontFacing) n = -n;
  vec3 v = normalize(uCamPos - vWorldPos);
  float ndv = abs(dot(n, v));
  float invCosCort = 1.0 / clamp(ndv, 0.15, 1.0);
  float corticalRim = clamp((pow(invCosCort, 0.94) - 1.0) * 0.38, 0.0, 2.20);
  float ageOss = clamp(uAgeMorph, 0.0, 1.0);
  float cloudN = noise3(vRestPos * 95.0) * 0.65 + noise3(vRestPos * 230.0) * 0.35;

  int mId = int(floor(vMat + 0.5));
  float matDensity = 1.0;
  vec3 xrayTint = vec3(0.88, 0.93, 0.98);
  if (mId >= 159 && mId <= 200) {
    if (mId >= 198) { matDensity = 0.015; xrayTint = vec3(0.84, 0.90, 0.96); }
    else if (mId == 197) { matDensity = 0.095; xrayTint = vec3(0.92, 0.90, 0.90); }
    else if (mId >= 195) { matDensity = 2.60; xrayTint = vec3(0.96, 0.98, 1.00); }
    else if (mId >= 188) { matDensity = 0.014; xrayTint = vec3(0.84, 0.88, 0.92); }
    else if (mId >= 186) { matDensity = 0.014; xrayTint = vec3(0.84, 0.88, 0.92); }
    else if (mId == 185) { matDensity = 0.068; xrayTint = vec3(0.92, 0.88, 0.90); }
    else if (mId == 184) { matDensity = 0.018; xrayTint = vec3(0.84, 0.88, 0.92); }
    else if (mId == 183) { matDensity = 0.085; xrayTint = vec3(0.84, 0.96, 0.88); }
    else if (mId == 182) { matDensity = 0.15; xrayTint = vec3(0.92, 0.84, 0.88); }
    else if (mId == 181) { matDensity = 0.14; xrayTint = vec3(0.94, 0.86, 0.68); }
    else if (mId >= 177) { matDensity = 0.16; xrayTint = vec3(0.86, 0.90, 0.96); }
    else if (mId >= 175) { matDensity = 0.10; xrayTint = vec3(0.80, 0.94, 0.86); }
    else if (mId == 171) { matDensity = 0.065; xrayTint = vec3(0.84, 0.88, 0.94); }
    else if (mId == 170) { matDensity = 0.34; xrayTint = vec3(0.90, 0.94, 0.99); }
    else if (mId >= 172) { matDensity = 0.18; xrayTint = vec3(0.86, 0.90, 0.96); }
    else if (mId == 167) { matDensity = 0.018; xrayTint = vec3(0.76, 0.84, 0.92); }
    else if (mId >= 168) { matDensity = 0.26; xrayTint = vec3(0.86, 0.90, 0.96); }
    else if (mId == 164) { matDensity = 0.036; xrayTint = vec3(0.76, 0.88, 0.96); }
    else { matDensity = 0.16; xrayTint = vec3(0.85, 0.90, 0.96); }
  } else if (mId >= 152 && mId <= 158) {
    if (mId <= 154) { matDensity = 0.24; xrayTint = vec3(0.86, 0.90, 0.96); }
    else if (mId <= 156) { matDensity = 0.085; xrayTint = vec3(0.84, 0.89, 0.94); }
    else { matDensity = 0.13; xrayTint = vec3(0.85, 0.90, 0.95); }
  } else if (mId >= 144 && mId <= 151) {
    if (mId == 150) { matDensity = 0.024; xrayTint = vec3(0.80, 0.85, 0.90); }
    else if (mId == 147) { matDensity = mix(0.022, 0.072, cloudN); xrayTint = vec3(0.82, 0.87, 0.92); }
    else if (mId == 145) { matDensity = mix(0.026, 0.092, cloudN); xrayTint = vec3(0.83, 0.88, 0.93); }
    else { matDensity = 0.078; xrayTint = vec3(0.84, 0.89, 0.94); }
  } else if (mId >= 136 && mId <= 143) {
    if (mId >= 137 && mId <= 139) { matDensity = 0.12; xrayTint = vec3(0.84, 0.89, 0.94); }
    else if (mId == 141 || mId == 142) { matDensity = 0.20; xrayTint = vec3(0.86, 0.90, 0.95); }
    else { matDensity = 0.30; xrayTint = vec3(0.86, 0.91, 0.96); }
  } else if (mId >= 107 && mId <= 135) {
    if (mId == 107) { matDensity = 0.015; xrayTint = vec3(0.76, 0.84, 0.92); }
    else if (mId == 111 || mId == 112 || mId >= 114) { matDensity = 0.28; xrayTint = vec3(0.86, 0.90, 0.96); }
    else if (mId == 113) { matDensity = 0.014; xrayTint = vec3(0.80, 0.86, 0.92); }
    else { matDensity = 0.056; xrayTint = vec3(0.84, 0.89, 0.95); }
  } else if (mId >= 100) {
    matDensity = (mId == 105) ? 0.032 : 0.28;
    xrayTint = vec3(0.86, 0.90, 0.96);
  } else if (mId >= 40) {
    matDensity = (mId == 46) ? 0.042 : 0.022;
    xrayTint = vec3(0.84, 0.88, 0.92);
  } else if (mId >= 36) {
    matDensity = (mId == 37 || mId == 38) ? 0.052 : 0.044;
    xrayTint = (mId == 39) ? vec3(0.95, 0.40, 0.38) : ((mId >= 37) ? vec3(0.86, 0.90, 0.94) : vec3(0.82, 0.86, 0.90));
  } else if (mId >= 32) {
    matDensity = 0.045;
    xrayTint = (mId == 35) ? vec3(1.00, 0.38, 0.36) : vec3(0.84, 0.88, 0.92);
  } else if (mId >= 20) {
    if (mId == 31) { matDensity = 1.32; xrayTint = vec3(0.92, 0.96, 1.00); }
    else if (mId == 30) { matDensity = 0.06; xrayTint = vec3(0.74, 0.80, 0.86); }
    else if (mId == 29) { matDensity = 3.25; xrayTint = vec3(1.00); }
    else if (mId == 28) { matDensity = 3.85; xrayTint = vec3(1.00); }
    else if (mId == 27) { matDensity = 2.15; xrayTint = vec3(0.98, 0.96, 0.98); }
    else if (mId == 26) { matDensity = 0.03; xrayTint = vec3(0.95, 0.90, 0.25); }
    else if (mId == 25) { matDensity = 3.15; xrayTint = vec3(1.00); }
    else if (mId == 24) { matDensity = 2.45; xrayTint = vec3(1.00); }
    else if (mId == 23) { matDensity = 3.95; xrayTint = vec3(1.00); }
    else if (mId == 22) { matDensity = 1.15; xrayTint = vec3(1.00); }
    else if (mId == 21) { matDensity = 3.45; xrayTint = vec3(1.00); }
    else { matDensity = 0.74; xrayTint = vec3(0.96, 0.94, 0.88); }
  } else if (mId >= 9) {
    if (mId == 19) { matDensity = 0.04; xrayTint = vec3(0.75, 0.80, 0.86); }
    else if (mId >= 17) { matDensity = 0.56; xrayTint = vec3(0.95, 0.93, 0.86); }
    else if (mId == 16) { matDensity = 0.24; xrayTint = vec3(1.00, 0.42, 0.18); }
    else if (mId == 15) { matDensity = 0.28; xrayTint = vec3(0.98, 0.42, 0.62); }
    else if (mId == 14) { matDensity = 1.18; xrayTint = vec3(0.88, 0.93, 0.99); }
    else if (mId == 13) { matDensity = 0.03; xrayTint = vec3(0.28, 0.54, 0.68); }
    else if (mId == 12) { matDensity = 0.55; xrayTint = vec3(0.30, 0.96, 0.98); }
    else if (mId == 11) { matDensity = 0.55; xrayTint = vec3(0.28, 0.60, 1.00); }
    else if (mId == 10) { matDensity = 0.55; xrayTint = vec3(1.00, 0.30, 0.32); }
    else { matDensity = 0.55; xrayTint = vec3(1.00, 0.86, 0.28); }
  } else if (mId == 8) { matDensity = 1.24; }
  else if (mId == 7) { matDensity = 0.18; xrayTint = vec3(1.00, 0.28, 0.32); }
  else if (mId == 6) { matDensity = 1.16 + 0.38 * cloudN; xrayTint = vec3(0.95, 0.92, 0.80); }
  else if (mId == 5) { matDensity = 0.05; }
  else if (mId == 4) { matDensity = mix(0.06, 0.72, smoothstep(0.22, 0.92, ageOss)); }
  else if (mId == 3) {
    matDensity = 1.98;
    if (uPathoMask[9] > 0.01) {
      float mZone = smoothstep(0.008, 0.018, abs(vRestPos.x)) * smoothstep(0.05, 0.90, noise3(vRestPos * 195.0));
      matDensity *= mix(1.0, 0.22, mZone * uPathoMask[9]);
    }
    if (uPathoMask[14] > 0.25) matDensity += (1.0 - smoothstep(0.38, 0.76, clamp(vAo, 0.24, 1.0))) * 0.34 * uPathoMask[14];
  } else if (mId == 2) {
    float overlapFade = 1.0 - smoothstep(0.04, 0.55, clamp(vCartBlend, 0.0, 1.0));
    float calc = smoothstep(0.32, 0.96, ageOss) * smoothstep(0.42, 0.84, cloudN);
    matDensity = mix(0.040, 0.42, calc) * overlapFade;
  } else if (mId == 1) {
    matDensity = (uPathoMask[6] > 0.01) ? mix(0.06, 1.10, uPathoMask[6]) : 0.06;
  } else {
    matDensity = mix(1.0, 0.74, clamp(vCartBlend, 0.0, 1.0) * 0.35) * mix(1.0, 0.72, ageOss);
    if (uPathoMask[4] > 0.01) matDensity *= mix(1.0, 0.44, uPathoMask[4]);
    if (uPathoMask[3] > 0.01) {
      float lyt = myelomaLyticMask(vRestPos, floor(vJointId + 0.5), uPathoMask[3]);
      if (lyt > 0.05) matDensity *= mix(1.0, 0.05, lyt);
    }
    float osteoSev = (abs(vJointId - 15.0) < 0.5) ? uPathoMask[1] : ((abs(vJointId - 17.0) < 0.5) ? uPathoMask[2] : 0.0);
    if (osteoSev > 0.01) {
      float dLes = length(vRestPos - uLesionCenter);
      float oz = exp(-(dLes * dLes) / 0.0028) * osteoSev;
      if (oz > 0.05) matDensity *= mix(1.0, 0.32 + 0.95 * cloudN, oz);
    }
    if (uPathoMask[10] > 0.01 && abs(vJointId - 15.0) < 0.5) {
      float ez = exp(-pow((vRestPos.y - 0.65) / 0.075, 2.0)) * uPathoMask[10];
      if (ez > 0.05) matDensity *= mix(1.0, 0.42 + 0.40 * cloudN, ez);
    }
    if (uPathoMask[7] > 0.01 && (abs(vJointId - 15.0) < 0.5 || abs(vJointId - 17.0) < 0.5)) matDensity *= (1.0 + 0.28 * uPathoMask[7]);
  }

  float trabWeb = smoothstep(0.24, 0.80, noise3(vec3(vRestPos.x * 420.0, vRestPos.y * 210.0, vRestPos.z * 420.0)) * 0.6 + noise3(vRestPos * 720.0) * 0.4);
  float dualRail = pow(corticalRim, 1.15) * 0.68 + pow(corticalRim, 2.2) * 0.26;
  float layerTau = (0.075 + dualRail + trabWeb * 0.145) * matDensity;
  if (uDirectOut == 0) {
    float enc = uHdrEncode * 0.22;
    fragColor = vec4(xrayTint * (layerTau * enc), 0.12 * enc);
  } else {
    float att = (1.0 - exp(-layerTau * 1.05)) * 0.92;
    float xrayAlpha = (mId >= 17) ? 0.42 : ((mId >= 15) ? 0.52 : ((mId == 14) ? 0.36 : ((mId >= 9 && mId <= 12) ? 0.55 : ((mId == 13) ? 0.12 : 0.30))));
    fragColor = vec4(xrayTint * clamp(att, 0.0, 1.10), xrayAlpha);
  }
  fragNorm = vec4(0.5, 0.5, 1.0, 0.0);
}`;

