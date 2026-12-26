// SPDX-License-Identifier: AGPL-3.0-only
#include "render/osteology_studio_pbr.h"

#include <algorithm>
#include <cmath>

namespace bs::render {

namespace {

constexpr float kPi = 3.14159265358979323846f;

constexpr const char* kShadowVs = R"GLSL(#version 300 es
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNorm;
layout(location=2) in float aMat;
layout(location=3) in float aAo;
uniform mat4 uLightVP;
uniform mat4 uModel;
void main() {
  gl_Position = uLightVP * (uModel * vec4(aPos, 1.0));
}
)GLSL";

constexpr const char* kShadowFs = R"GLSL(#version 300 es
precision highp float;
void main() {}
)GLSL";

constexpr const char* kBoneVs = R"GLSL(#version 300 es
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNorm;
layout(location=2) in float aMat;
layout(location=3) in float aAo;
layout(location=4) in vec2 aFiberOct;
layout(location=5) in vec2 aUv;
uniform mat4 uMvp;
uniform mat4 uModel;
out vec3 vRestPos;
out vec3 vWorldPos;
out vec3 vNorm;
out vec3 vFiberDir;
out vec2 vUv;
flat out float vMat;
out float vCartBlend;
out float vAo;
vec3 decodeOctFiber(vec2 e) {
  vec3 v = vec3(e.xy, 1.0 - abs(e.x) - abs(e.y));
  if (v.z < 0.0) {
    v.xy = (1.0 - abs(v.yx)) * vec2(v.x >= 0.0 ? 1.0 : -1.0, v.y >= 0.0 ? 1.0 : -1.0);
  }
  return normalize(v);
}
void main() {
  vRestPos = aPos;
  vec4 wp = uModel * vec4(aPos, 1.0);
  vWorldPos = wp.xyz;
  vNorm = normalize(mat3(uModel) * aNorm);
  vec3 fLoc = (dot(aFiberOct, aFiberOct) > 1e-4) ? decodeOctFiber(aFiberOct) : vec3(0.0, 1.0, 0.0);
  vFiberDir = normalize(mat3(uModel) * fLoc);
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
  vUv = aUv;
  gl_Position = uMvp * wp;
}
)GLSL";

constexpr const char* kBoneFs = R"GLSL(#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
in vec3 vRestPos;
in vec3 vWorldPos;
in vec3 vNorm;
in vec3 vFiberDir;
in vec2 vUv;
flat in float vMat;
in float vCartBlend;
in float vAo;
uniform mat4 uView;
uniform mat4 uLightVP;
uniform sampler2D uShadowMap;
uniform sampler2D uFaceChromoTex;  // unit 1: R=mel_mod, G=hb_mod, B=foll_ao, A=lip_mask
uniform sampler2D uFaceMicroTex;   // unit 2: R=dH/du, G=dH/dv, B=spec_occ, A=sebum
uniform sampler2D uEyeTex;         // unit 3: RGB=woven optical iris+sclera, A=upper_lid_shadow
uniform int uHasProcSkinMaps;
uniform int uUseShadow;
uniform float uShadowTexel;
uniform float uShadowHalf;
uniform vec3 uKeyDir;
uniform int uLightPreset;
uniform float uExposure;
uniform float uHdrEncode;
uniform int uDirectOut;
uniform int uSplitSss;
uniform vec3 uCamPos;
uniform float uRelief;
uniform float uAgeMorph;
uniform int uPathoKind;
uniform float uPathoSev;
uniform int uHasCraniumSutures;
uniform vec3 uHeadCenter;
uniform vec3 uHeadCenter2;
uniform vec4 uSkinPigment;  // (eumelanin_01, pheomelanin_01, hemoglobin_01, bilirubin_jaundice_01)
uniform vec4 uSkinSurface;  // (freckle_density_01, sebum_oil_01, cyanosis_01, age_elastosis_01)
uniform vec4 uSkinFlags;    // (sex_01 [0=F,1=M], sweat_wetness_01, erythema_flush_01, override_active)
uniform vec4 uDiseaseSkin;  // Stage 4.31 (psoriasis_plaque_01, cushing_striae_01, addison_bronze_01, lower_limb_edema_stasis_01)
uniform vec4 uIrisColor;    // (stroma_r, stroma_g, stroma_b, iris_melanin_01)
uniform vec4 uIrisParams;   // (pupil_radius_01, limbus_darkness, collarette_amber, tear_wetness_01)
uniform vec4 uPupilState;   // Stage 4.11: (pupil_r_left, pupil_r_right, furrow_relief_01, fundus_reflex_01)
uniform vec4 uFaceMarks;    // (eyebrow_scar_01, cheek_burn_scar_01, wrinkle_age_01, facial_smile_01)
uniform vec4 uHairColor;    // (pigment_r_lin, pigment_g_lin, pigment_b_lin, melanin_eum_01)
uniform vec4 uHairParams;   // (pheomelanin_01, graying_01, longitudinal_roughness, cuticle_tilt_deg)
uniform vec4 uClothColor0;  // Stage 4 outer coat/jacket/hoodie linear RGB + sheen/wax hint
uniform vec4 uClothColor1;  // Stage 4 mid shirt/scrub/knit linear RGB + rib scale
uniform vec4 uClothColor2;  // Stage 4 trousers/denim/cargo linear RGB + twill depth
uniform vec4 uClothColor3;  // Stage 4 accent vest/apron/fleece/stripe/gloves + leather warmth
uniform vec4 uClothPattern; // (plaid_01, quilted_01, oil_grime_01, tweed_stripe_01)
uniform vec4 uOralParams;   // Stage 4.9 tongue/oral: (coating_01, geographic_01, atrophic_01, hydration_01)
uniform vec4 uOralParams2;  // Stage 4.9 tongue/oral: (fissured_01, cyanosis_01, macroglossia_01, active_01)
layout(location=0) out vec4 fragColor;
layout(location=1) out vec4 fragNorm;
layout(location=2) out vec4 fragSpec;

const float PI = 3.14159265359;

float hash31(vec3 p) {
  p = fract(p * 0.1031);
  p += dot(p, p.yzx + 33.33);
  return fract((p.x + p.y) * p.z);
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
float fbm3(vec3 p) {
  return noise3(p) * 0.54 + noise3(p * 2.13 + vec3(4.1, 1.7, 8.3)) * 0.30
       + noise3(p * 4.41 + vec3(9.2, 5.4, 2.1)) * 0.16;
}
float ign(vec2 xy) {
  return fract(52.9829189 * fract(dot(xy, vec2(0.06711056, 0.00583715))));
}

// Fine multi-octave fractal sawtooth interdigitation wave along a cranial suture arc coordinate `t`
float sutureZigzag(float t, vec3 q, float seed) {
  float a1 = sin(t * 420.0 + seed) * 0.00115;
  float tri1 = (abs(fract(t * 145.0 + seed * 0.37) - 0.5) - 0.25) * 0.0028;
  float a2 = sin(t * 980.0 - seed * 1.7) * 0.00052;
  float n3 = (noise3(q * 520.0 + vec3(seed, seed * 1.9, -seed * 0.7)) - 0.5) * 0.0014;
  float n4 = (noise3(q * 1180.0 + vec3(-seed, seed * 0.6, seed * 2.1)) - 0.5) * 0.00065;
  return a1 + tri1 + a2 + n3 + n4;
}

// High-resolution anatomical interdigitating fractal cranial sutures (0.35-0.75 mm hairline width):
// Coronal, Sagittal, Lambdoid, Squamous, Pterion H-junction (Sphenoparietal/Sphenofrontal/Sphenosquamosal),
// Frontonasal & Frontozygomatic, with regional Meindl & Lovejoy (1985, PMID:4073235) adult synostosis (18-95y)!
float cranialSutureGroove(vec3 rp, vec3 hCtr, float ageOss) {
  vec3 q = rp - hCtr;
  if (length(q) > 0.135 || q.y < -0.055) return 0.0;

  // Regional Meindl & Lovejoy (1985) obliteration schedules: vault obliterates earlier than squamosal/facial!
  float synVault = 1.0 - 0.88 * smoothstep(0.10, 0.96, ageOss);
  float synLam   = 1.0 - 0.80 * smoothstep(0.18, 1.04, ageOss);
  float synLat   = 1.0 - 0.62 * smoothstep(0.32, 1.15, ageOss);

  // 1. Sutura coronalis (bregma superiorly down to pterion — crisp denticulate interdigitation)
  float zCor = 0.010 - 0.15 * q.y + 0.22 * q.x * q.x;
  float wCor = sutureZigzag(q.y + abs(q.x) * 0.38, q, 1.1) * (0.75 + 0.55 * smoothstep(0.010, 0.055, q.y));
  float dCor = abs((q.z - zCor) + wCor);
  float mCor = smoothstep(0.00072, 0.00016, dCor) * smoothstep(0.006, 0.020, q.y) * synVault;

  // 2. Sutura sagittalis (midline bregma -> lambda — richest fractal interdigitation!)
  float wSag = sutureZigzag(q.z, q, 3.7) * 1.45;
  float dSag = abs(q.x + wSag);
  float mSag = smoothstep(0.00076, 0.00016, dSag) * smoothstep(0.026, 0.046, q.y)
             * smoothstep(0.011, -0.003, q.z) * smoothstep(-0.070, -0.054, q.z) * synVault;

  // 3. Sutura lambdoidea (inverted-V lambda -> asterion — deepest wormian-style serration!)
  float lamTargetZ = -0.066 + abs(q.x) * 0.34 - (q.y - 0.020) * 0.42;
  float wLam = sutureZigzag(abs(q.x) * 0.92 - q.y * 0.52, q, 6.4) * 1.55;
  float dLam = abs((q.z - lamTargetZ) + wLam);
  float mLam = smoothstep(0.00078, 0.00016, dLam) * smoothstep(-0.026, -0.008, q.y)
             * smoothstep(0.060, 0.044, q.y) * smoothstep(-0.022, -0.042, q.z) * synLam;

  // 4. Sutura squamosa (smoothly beveled temporal squama arch — terminates cleanly at posterior Pterion!)
  float sqTargetY = 0.012 - (q.z + 0.012) * (q.z + 0.012) * 14.0;
  float wSq = sutureZigzag(q.z, q, 9.2) * 0.38;
  float dSq = abs((q.y - sqTargetY) + wSq);
  float mSq = smoothstep(0.00060, 0.00014, dSq) * smoothstep(0.054, 0.063, abs(q.x))
            * smoothstep(-0.052, -0.036, q.z) * smoothstep(0.006, -0.004, q.z) * synLat;

  // 5. Textbook H-Shaped Pterion (Sphenoparietal bar linking posterior Sphenosquamosal & anterior Coronal/Sphenofrontal!)
  float pterMask = smoothstep(0.052, 0.061, abs(q.x));
  float wPt = sutureZigzag(q.z + q.y * 0.5, q, 12.5) * 0.30;
  float dSpP = abs((q.y - 0.007) + wPt);
  float mSpP = smoothstep(0.00056, 0.00013, dSpP) * pterMask
             * smoothstep(0.000, 0.005, q.z) * smoothstep(0.025, 0.018, q.z);
  float dSpS = abs((q.z - (0.001 - 0.14 * q.y)) + wPt);
  float mSpS = smoothstep(0.00056, 0.00013, dSpS) * pterMask
             * smoothstep(-0.026, -0.016, q.y) * smoothstep(0.009, 0.003, q.y);
  float dSpF = abs((q.y - (0.007 - 0.42 * (q.z - 0.020))) + wPt);
  float mSpF = smoothstep(0.00056, 0.00013, dSpF) * pterMask
             * smoothstep(0.017, 0.022, q.z) * smoothstep(0.044, 0.034, q.z);
  float mPter = max(mSpP, max(mSpS, mSpF)) * synLat;

  // 6. Sutura frontonasalis (Nasion bridge) & Sutura frontozygomatica (lateral orbital pillar)
  float dFn = abs((q.y - (-0.011)) + sutureZigzag(q.x, q, 15.1) * 0.25);
  float mFn = smoothstep(0.00058, 0.00013, dFn) * smoothstep(0.010, 0.004, abs(q.x))
            * smoothstep(0.072, 0.082, q.z) * synLat;
  float dFz = abs((q.y - (-0.004)) + sutureZigzag(q.x, q, 17.8) * 0.28);
  float mFz = smoothstep(0.00058, 0.00013, dFz) * smoothstep(0.042, 0.049, abs(q.x))
            * smoothstep(0.062, 0.055, abs(q.x)) * smoothstep(0.046, 0.058, q.z) * synLat;

  return max(max(mCor, mSag), max(max(mLam, mSq), max(mPter, max(mFn, mFz))));
}

float boneHeight(vec3 lp) {
  float macro = noise3(lp * 22.0 + vec3(1.7, 3.1, 5.2)) * 0.22;
  float haversian = noise3(vec3(lp.x * 260.0, lp.y * 42.0, lp.z * 260.0)) * 0.26
                  + noise3(vec3(lp.x * 540.0, lp.y * 110.0, lp.z * 540.0)) * 0.14;
  float p1 = pow(noise3(lp * 420.0 + vec3(2.3, 6.1, 1.9)), 6.0);
  float p2 = pow(noise3(lp * 780.0 + vec3(8.4, 2.2, 4.7)), 6.5);
  return macro + haversian - p1 * 0.42 - p2 * 0.34;
}

vec2 evalShadowAndThickness(vec3 wPos, vec3 nGeo, vec3 lDir) {
  if (uUseShadow == 0) return vec2(1.0, 0.5);
  float ndl = max(0.0, dot(nGeo, lDir));
  float shH = max(uShadowHalf, 0.16);
  float normalOff = (0.0018 + 0.0038 * (1.0 - ndl)) * shH;
  vec4 ls = uLightVP * vec4(wPos + nGeo * normalOff, 1.0);
  vec3 proj = ls.xyz / ls.w * 0.5 + 0.5;
  if (proj.x < 0.002 || proj.x > 0.998 || proj.y < 0.002 || proj.y > 0.998 || proj.z > 0.999) {
    return vec2(1.0, 0.5);
  }
  // Stage 4.32 (v133) True Physical PCSS (Percentage-Closer Soft Shadows):
  // Scales bias cleanly with camera-fitted uShadowHalf (0.085 mm/texel portraits -> 0.57 mm/texel full-body!),
  // runs an 8-tap Vogel blocker search with early-out, then filters with distance-proportional area-light penumbra!
  float zBias = (0.00042 + 0.00110 * (1.0 - ndl)) * max(shH, 0.24);
  float angle = ign(gl_FragCoord.xy) * 6.2831853;
  mat2 rot = mat2(cos(angle), -sin(angle), sin(angle), cos(angle));
  float lightSoft = (uLightPreset == 4 || uLightPreset == 3) ? 1.42
                  : ((uLightPreset == 1 || uLightPreset == 5) ? 0.78
                  : ((uLightPreset == 2) ? 1.25 : 1.00));
  float searchTexels = clamp(8.5 * lightSoft / clamp(shH, 0.24, 1.16), 4.0, 22.0);
  float searchRad = uShadowTexel * searchTexels;
  float blockerSum = 0.0, blockerCnt = 0.0;
  for (int i = 0; i < 8; ++i) {
    float fi = float(i);
    float r = sqrt((fi + 0.5) / 8.0);
    float th = fi * 2.39996323;
    vec2 off = rot * (vec2(cos(th), sin(th)) * (r * searchRad));
    float dS = texture(uShadowMap, proj.xy + off).r;
    if (dS < proj.z - zBias) {
      blockerSum += dS;
      blockerCnt += 1.0;
    }
  }
  if (blockerCnt < 0.5) return vec2(1.0, 0.0);
  float avgBlocker = blockerSum / blockerCnt;
  float receiverDist = max(0.0, proj.z - avgBlocker) * 6.3;
  float penWorld = receiverDist * (0.145 * lightSoft);
  float penTexels = clamp(penWorld / max(2.0 * shH * uShadowTexel, 1e-6), 1.15, 16.5);
  float radius = uShadowTexel * penTexels;
  float lit = 0.0, thicknessSum = 0.0;
  for (int i = 0; i < 16; ++i) {
    float fi = float(i);
    float r = sqrt((fi + 0.5) / 16.0);
    float th = fi * 2.39996323;
    vec2 off = rot * (vec2(cos(th), sin(th)) * (r * radius));
    float dBlocker = texture(uShadowMap, proj.xy + off).r;
    lit += (proj.z - zBias <= dBlocker) ? 1.0 : 0.0;
    thicknessSum += max(0.0, proj.z - dBlocker);
  }
  return vec2(lit / 16.0, clamp((thicknessSum / 16.0) * 24.0, 0.0, 1.0));
}

vec3 evalStudioIBL(vec3 dir, float rough, vec3 keyDir, int preset) {
  vec3 d = normalize(dir);
  vec3 fillDir   = normalize(vec3(-keyDir.z * 0.88 - keyDir.x * 0.35, 0.24, keyDir.x * 0.88 - keyDir.z * 0.35));
  vec3 rimDir    = normalize(vec3(-keyDir.x * 0.78, 0.56, -keyDir.z * 0.78));
  vec3 topDir    = normalize(vec3(0.05, 0.98, 0.14));
  vec3 bounceDir = normalize(vec3(keyDir.x * 0.32, -0.76, keyDir.z * 0.56 + 0.28));

  vec3 domeBot, domeMid, domeTop, keyCol, fillCol, rimCol, topCol, bounceCol;
  float negStr = 0.26;
  if (preset == 1) {
    domeBot = vec3(0.052, 0.040, 0.030); domeMid = vec3(0.095, 0.080, 0.066); domeTop = vec3(0.18, 0.15, 0.12);
    keyCol  = vec3(1.55, 1.24, 0.88);    fillCol = vec3(0.32, 0.36, 0.44);
    rimCol  = vec3(0.92, 0.78, 0.58);    topCol  = vec3(0.42, 0.36, 0.28);
    bounceCol = vec3(0.24, 0.16, 0.11);  negStr = 0.36;
  } else if (preset == 2) {
    domeBot = vec3(0.055, 0.072, 0.092); domeMid = vec3(0.13, 0.16, 0.20); domeTop = vec3(0.28, 0.33, 0.38);
    keyCol  = vec3(1.38, 1.46, 1.56);    fillCol = vec3(0.46, 0.56, 0.68);
    rimCol  = vec3(0.76, 0.92, 1.10);    topCol  = vec3(0.95, 1.02, 1.08);
    bounceCol = vec3(0.14, 0.18, 0.22);  negStr = 0.0;
  } else if (preset == 3) {
    domeBot = vec3(0.28, 0.28, 0.29); domeMid = vec3(0.46, 0.48, 0.51); domeTop = vec3(0.68, 0.71, 0.75);
    keyCol  = vec3(1.32, 1.26, 1.18); fillCol = vec3(0.58, 0.64, 0.74);
    rimCol  = vec3(0.86, 0.90, 0.96); topCol  = vec3(0.75, 0.77, 0.80);
    bounceCol = vec3(0.32, 0.30, 0.28); negStr = 0.0;
  } else if (preset == 4) {
    // OvercastDaylight: soft north-window photographic daylight + warm wood/earth ground bounce
    domeBot = vec3(0.125, 0.106, 0.092); domeMid = vec3(0.24, 0.26, 0.29); domeTop = vec3(0.48, 0.54, 0.64);
    keyCol  = vec3(1.42, 1.42, 1.46);    fillCol = vec3(0.68, 0.76, 0.90);
    rimCol  = vec3(0.84, 0.90, 0.98);    topCol  = vec3(0.78, 0.84, 0.92);
    bounceCol = vec3(0.30, 0.24, 0.19);  negStr = 0.12;
  } else if (preset == 5) {
    // GoldenHour: low warm amber sunset key + cool twilight sky dome + warm atmospheric rim
    domeBot = vec3(0.092, 0.070, 0.054); domeMid = vec3(0.21, 0.17, 0.15); domeTop = vec3(0.22, 0.30, 0.48);
    keyCol  = vec3(1.88, 1.26, 0.74);    fillCol = vec3(0.44, 0.58, 0.86);
    rimCol  = vec3(1.52, 1.02, 0.56);    topCol  = vec3(0.46, 0.56, 0.78);
    bounceCol = vec3(0.34, 0.22, 0.13);  negStr = 0.28;
  } else if (preset == 6) {
    // IndustrialLoft: concrete/timber Baunatal workshop high clerestory skylight + warm tungsten practical fill
    domeBot = vec3(0.092, 0.080, 0.070); domeMid = vec3(0.16, 0.165, 0.172); domeTop = vec3(0.32, 0.36, 0.42);
    keyCol  = vec3(1.46, 1.38, 1.28);    fillCol = vec3(0.62, 0.50, 0.38);
    rimCol  = vec3(0.78, 0.88, 1.04);    topCol  = vec3(0.66, 0.70, 0.76);
    bounceCol = vec3(0.26, 0.20, 0.15);  negStr = 0.24;
  } else {
    domeBot = vec3(0.062, 0.055, 0.052); domeMid = vec3(0.115, 0.122, 0.138); domeTop = vec3(0.21, 0.225, 0.255);
    keyCol  = vec3(1.42, 1.28, 1.10);    fillCol = vec3(0.38, 0.46, 0.58);
    rimCol  = vec3(0.74, 0.86, 1.04);    topCol  = vec3(0.52, 0.54, 0.58);
    bounceCol = vec3(0.22, 0.17, 0.14);  negStr = 0.26;
  }

  float upT = clamp(d.y * 0.5 + 0.5, 0.0, 1.0);
  vec3 env = mix(domeBot, domeMid, smoothstep(0.0, 0.52, upT));
  env = mix(env, domeTop, smoothstep(0.48, 1.0, upT));
  // Photographic studio negative-fill V-flat on shadow azimuth opposite key light -> sculptural cheekbone & jaw modeling!
  vec2 kh = keyDir.xz;
  float khL = length(kh);
  if (negStr > 0.01 && khL > 1e-4) {
    vec2 dh = d.xz;
    float dhL = length(dh);
    float oppKey = (dhL > 1e-4) ? dot(dh / dhL, -kh / khL) : 0.0;
    float negFill = 1.0 - negStr * smoothstep(-0.15, 0.78, oppKey) * (1.0 - abs(d.y) * 0.55);
    env *= negFill;
  }

  float sharp = mix(28.0, 1.8, sqrt(clamp(rough, 0.02, 1.0)));
  float kLobe = pow(max(0.0, dot(d, keyDir)), sharp) * mix(1.55, 0.45, rough);
  float fLobe = pow(max(0.0, dot(d, fillDir)), sharp * 0.45) * mix(0.95, 0.48, rough);
  float rLobe = pow(max(0.0, dot(d, rimDir)), sharp * 0.65) * mix(1.25, 0.42, rough);
  float tLobe = pow(max(0.0, dot(d, topDir)), sharp * 0.35) * mix(0.85, 0.45, rough);
  float bLobe = pow(max(0.0, dot(d, bounceDir)), mix(4.0, 1.4, rough)) * mix(0.55, 0.85, rough);
  float keyRect = smoothstep(0.86 - rough * 0.35, 0.96 - rough * 0.18, dot(d, keyDir)) * (1.0 - rough * 0.85) * 1.65;
  float topRect = smoothstep(0.84 - rough * 0.35, 0.95 - rough * 0.18, dot(d, topDir)) * (1.0 - rough * 0.85) * 0.85;
  // Stage 4.28 + 4.32 Environment-Aware Catchlight (Octabox / Multi-Pane Window / Golden Sun / Clerestory Skylight):
  // Projects crisp reflections on optical corneas AND softer wet reflections on moist lips, tear meniscus & nasal sebum!
  vec3 catchAdd = vec3(0.0);
  if (rough < 0.34) {
    float glossyW = 1.0 - smoothstep(0.03, 0.34, rough);
    float wetSoft = 1.0 + rough * 1.35;
    vec3 octaDir = normalize(keyDir * 0.56 + vec3(0.22, 0.42, 0.68));
    vec3 oU = normalize(cross(vec3(0.0, 1.0, 0.0), octaDir));
    vec3 oV = cross(octaDir, oU);
    float oDot = dot(d, octaDir);
    if (oDot > 0.68) {
      float pu = dot(d, oU) / max(oDot, 0.1);
      float pv = dot(d, oV) / max(oDot, 0.1);
      float apu = abs(pu), apv = abs(pv);
      if (preset == 4 || preset == 6) {
        // Photographic tall multi-pane window / workshop clerestory with subtle dark cross-mullion bar!
        float wW = (preset == 4) ? 0.28 : 0.19;
        float wH = (preset == 4) ? 0.30 : 0.34;
        float winRect = (1.0 - smoothstep(wW * 0.80, wW * 1.08 * wetSoft, apu)) * (1.0 - smoothstep(wH * 0.82, wH * 1.08 * wetSoft, apv));
        float mullionV = smoothstep(0.012, 0.028 * wetSoft, abs(pu));
        float mullionH = smoothstep(0.014, 0.032 * wetSoft, abs(pv - 0.03));
        float pane = winRect * (0.28 + 0.72 * mullionV * mullionH) * glossyW;
        catchAdd += keyCol * (pane * 3.15);
      } else if (preset == 5) {
        // Warm low golden-hour sun disc + elongated horizon atmospheric bloom
        float sunDisc = exp(-((pu * pu) / (0.012 * wetSoft) + (pv * pv) / (0.010 * wetSoft))) * glossyW;
        float skyArc  = (1.0 - smoothstep(0.24, 0.38 * wetSoft, length(vec2(pu * 0.7, pv * 1.3)))) * glossyW;
        catchAdd += keyCol * (sunDisc * 3.60) + fillCol * (skyArc * 0.95);
      } else {
        float boxDist = max(max(apu / 0.24, apv / 0.20), (apu + apv) / 0.34);
        float softbox = (1.0 - smoothstep(0.76, 1.06 * wetSoft, boxDist)) * glossyW;
        catchAdd += keyCol * (softbox * 3.10);
      }
    }
    vec3 clamDir = normalize(vec3(0.0, -0.34, 0.94));
    float cDot = dot(d, clamDir);
    if (cDot > 0.78) {
      float clam = smoothstep(0.86, 0.96, cDot) * glossyW;
      vec3 bounceTint = (preset == 5) ? vec3(1.05, 0.84, 0.64) : ((preset == 4) ? vec3(0.92, 0.95, 1.02) : vec3(0.85, 0.88, 0.96));
      catchAdd += bounceTint * (clam * 0.78);
    }
  }
  return env + keyCol * (kLobe + keyRect) + fillCol * fLobe + rimCol * rLobe + topCol * (tLobe + topRect) + bounceCol * bLobe + catchAdd;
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
  // Turquin (2019) / Kulla-Conty Multi-Scatter GGX Energy Compensation (restores authentic grazing luster on metals/fabrics!)
  float ess = clamp(1.0 - rough * rough * (0.28 + 0.36 * (1.0 - ndv)), 0.34, 1.0);
  vec3 msComp = 1.0 + f0 * ((1.0 / ess) - 1.0);
  return D * Vis * F * msComp * ndl;
}

// Physically based Disney/Heitz Anisotropic GGX BRDF for striated myofibril bundles & collagen tendons:
// stretches specular bands perpendicular to `t` (along fiber axis) like real satin skeletal muscle & silk tendons!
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
  float roughAvg = 0.5 * (roughT + roughB);
  float ess = clamp(1.0 - roughAvg * roughAvg * (0.28 + 0.36 * (1.0 - ndv)), 0.34, 1.0);
  vec3 msComp = 1.0 + f0 * ((1.0 / ess) - 1.0);
  return D * Vis * F * msComp * ndl;
}

// Variance-Preserving 3D Local-Frame Anisotropic Gabor Fascicle Field (Lagae 2009 + Heitz & Neyret 2018):
// Evaluates continuous parallel longitudinal muscle/collagen bundles strictly perpendicular to bFib
// with ZERO |p|*grad(bFib) swirl on curved fan/oblique/concentric muscles, plus exact analytical slope!
vec2 evalFiberField(vec3 p, vec3 tFib, vec3 bFib, float cellSize, float waveFreq, float waveWobble) {
  vec3 q = p / cellSize;
  vec3 i0 = floor(q);
  vec3 f = fract(q);
  vec3 s = f * f * (3.0 - 2.0 * f);
  float sumV = 0.0, sumD = 0.0, sumW2 = 0.0;
  for (int ix = 0; ix < 2; ++ix) {
    float fx = float(ix);
    float wx = (ix == 0) ? (1.0 - s.x) : s.x;
    for (int iy = 0; iy < 2; ++iy) {
      float fy = float(iy);
      float wy = (iy == 0) ? (1.0 - s.y) : s.y;
      for (int iz = 0; iz < 2; ++iz) {
        float fz = float(iz);
        float wz = (iz == 0) ? (1.0 - s.z) : s.z;
        float w = wx * wy * wz;
        vec3 cid = i0 + vec3(fx, fy, fz);
        vec3 d = (f - vec3(fx, fy, fz)) * cellSize;
        float dC = dot(d, bFib);
        float dL = dot(d, tFib);
        float h1 = hash31(cid * 1.37 + vec3(3.1, 7.3, 11.9));
        float h2 = hash31(cid * 2.13 + vec3(9.7, 2.3, 5.1));
        float phase = h1 * 6.2831853;
        float k = waveFreq * (0.78 + 0.44 * h2);
        float arg = k * dC + phase + waveWobble * sin(dL * 38.0 + phase * 1.7);
        sumV += w * cos(arg);
        sumD += w * (-sin(arg));
        sumW2 += w * w;
      }
    }
  }
  float invStd = inversesqrt(max(sumW2, 0.08));
  float v = clamp(sumV * invStd * 0.48 + 0.50, 0.0, 1.0);
  float sl = clamp(sumD * invStd, -1.6, 1.6);
  return vec2(v, sl);
}

// True 27-cell 3D Voronoi F2-F1 edge metric for authentic irregular polygonal secondary pulmonary lobules (ZERO brick grid!)
float voronoiEdge3(vec3 p) {
  vec3 i0 = floor(p);
  vec3 f = fract(p);
  float f1 = 8.0, f2 = 8.0;
  for (int ix = -1; ix <= 1; ++ix)
    for (int iy = -1; iy <= 1; ++iy)
      for (int iz = -1; iz <= 1; ++iz) {
        vec3 o = vec3(float(ix), float(iy), float(iz));
        vec3 cid = i0 + o;
        vec3 jit = vec3(hash31(cid * 1.13 + vec3(1.1, 3.7, 7.3)),
                        hash31(cid * 1.29 + vec3(5.3, 2.1, 9.7)),
                        hash31(cid * 1.47 + vec3(8.9, 6.4, 4.2))) * 0.78 + 0.11;
        vec3 d = o + jit - f;
        float dist = dot(d, d);
        if (dist < f1) { f2 = f1; f1 = dist; }
        else if (dist < f2) { f2 = dist; }
      }
  return sqrt(max(0.0, f2)) - sqrt(max(0.0, f1));
}

// Exact screen-space cotangent frame normal perturbation from procedural UV height gradients (Schuler 2013):
// transforms 1536x1536 mipmapped facial micro-relief slopes (pores, cristae/sulci, lip fissures, wrinkles, scars)
// directly into artifact-free world-space micro-normals with zero tangent VBO overhead!
vec3 perturbNormalUv(vec3 N, vec3 pos, vec2 uv, vec2 gradUv, float strength) {
  vec3 dp1 = dFdx(pos);
  vec3 dp2 = dFdy(pos);
  vec2 duv1 = dFdx(uv);
  vec2 duv2 = dFdy(uv);
  vec3 dp2perp = cross(dp2, N);
  vec3 dp1perp = cross(N, dp1);
  vec3 T = dp2perp * duv1.x + dp1perp * duv2.x;
  vec3 B = dp2perp * duv1.y + dp1perp * duv2.y;
  float maxLen2 = max(dot(T, T), dot(B, B));
  if (maxLen2 < 1e-12) return N;
  float invmax = inversesqrt(maxLen2);
  return normalize(N - (T * (invmax * gradUv.x) + B * (invmax * gradUv.y)) * strength);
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
  vec3 nGeo = normalize(vNorm);
  vec3 n = nGeo;
  vec3 v = normalize(uCamPos - vWorldPos);
  if (!gl_FrontFacing) { n = -n; nGeo = -nGeo; }

  vec3 baseCol;
  vec3 sssTint = vec3(0.96, 0.48, 0.22);
  float rough = 0.36, sss = 0.40, coat = 0.24, coatRough = 0.18, f0Scalar = 0.042, metallic = 0.0;
  float anisoActive = 0.0, anisoRoughT = 0.32, anisoRoughB = 0.60;
  vec3 anisoT = vec3(0.0, 1.0, 0.0), anisoB = vec3(1.0, 0.0, 0.0);
  float epimysSheen = 0.0;
  vec3 epimysCol = vec3(0.92, 0.84, 0.86);
  // Stage 4.5 (v114) Biophysical Skin Micro-Cavity & Dual-Lobe PBR state
  float skinSpecOcc = 1.0;
  float skinDualRough2 = 0.64;
  float skinDualMix = 0.0;
  float skinPeachFuzz = 0.0;
  vec3  skinPeachCol = vec3(0.98, 0.88, 0.82);
  float ageOss = clamp(uAgeMorph, 0.0, 1.0);
  float bakedAo = clamp(vAo, 0.22, 1.0);

  if (vMat > 158.5) {
    // Phase 4.6 CNS (159..166), Cutaway Histology (167..169), Wave 7 Endocrine/Repro (170..174, 177..180),
    // Wave 8 / Phase 5C Lymphatic & MALT/Chyle (175..176, 182..183) & Phase 5B Autonomic Ganglia (181)!
    float nCnsMac = fbm3(vRestPos * 52.0 + vec3(3.1, 1.9, 6.7));
    float nCnsMid = fbm3(vRestPos * 215.0 + vec3(5.3, 2.7, 1.4));
    float nCnsFin = noise3(vRestPos * 520.0);
    if (vMat > 209.5) {
      // 210 NasalOlfactoryEpithelium (+30 HU): warm golden-ochre `Regio olfactoria` mucosa & sinus exudate!
      float olfN = fbm3(vRestPos * 260.0 + vec3(nCnsMac * 0.45));
      baseCol = mix(vec3(0.74, 0.54, 0.20), vec3(0.90, 0.72, 0.34), olfN * 0.65 + nCnsFin * 0.35);
      rough = 0.19; sss = 0.76; coat = 0.80; coatRough = 0.055; f0Scalar = 0.036;
      sssTint = vec3(0.98, 0.72, 0.28);
    } else if (vMat > 208.5) {
      // 209 NasalRespiratoryMucosa (+38 HU): glossy wet vascular erectile turbinate & septal respiratory mucosa!
      float capV = smoothstep(0.60, 0.88, fbm3(vRestPos * 195.0 + vec3(nCnsMac * 0.90)));
      float mucG = fbm3(vRestPos * 340.0);
      baseCol = mix(vec3(0.56, 0.14, 0.17), vec3(0.76, 0.28, 0.30), mucG * 0.62 + nCnsFin * 0.38);
      baseCol = mix(baseCol, vec3(0.38, 0.07, 0.11), capV * 0.42);
      rough = 0.14; sss = 0.88; coat = 0.94; coatRough = 0.034; f0Scalar = 0.038;
      sssTint = vec3(0.98, 0.18, 0.18);
    } else if (vMat > 207.5) {
      // 208 NasalHyalineCartilage (+65 HU): opalescent translucent blue-ivory nasal septal/lateral/alar hyaline cartilage!
      float hyN = fbm3(vRestPos * 190.0 + vec3(nCnsMac * 0.40));
      baseCol = mix(vec3(0.72, 0.82, 0.88), vec3(0.88, 0.93, 0.96), hyN * 0.68 + nCnsFin * 0.32);
      rough = 0.24; sss = 0.86; coat = 0.52; coatRough = 0.12; f0Scalar = 0.038;
      sssTint = vec3(0.74, 0.88, 0.98);
    } else if (vMat > 206.5) {
      // 207 AuricularElasticCartilage (+58 HU): warm pale-amber elastic fibrocartilage (`Cartilago auriculae`)!
      float fibE = fbm3(vRestPos * 185.0 + vec3(nCnsMac * 0.45));
      baseCol = mix(vec3(0.84, 0.74, 0.54), vec3(0.95, 0.87, 0.70), fibE * 0.65 + nCnsFin * 0.35);
      rough = 0.28; sss = 0.84; coat = 0.42; coatRough = 0.16; f0Scalar = 0.036;
      sssTint = vec3(0.96, 0.68, 0.36);
    } else if (vMat > 205.5) {
      // 206 HairVellusPeachFuzz: pale translucent 20-35 um facial downy peach-fuzz (normally Pass 2T!)
      baseCol = vec3(0.84, 0.74, 0.62);
      rough = 0.36; sss = 0.78; coat = 0.35; coatRough = 0.22; f0Scalar = 0.036;
    } else if (vMat > 204.5) {
      // 205 TearDropletRefractive: crystal-clear saline tear film & droplets (fallback opaque; normally Pass 2T!)
      baseCol = vec3(0.92, 0.95, 0.98);
      rough = 0.015; sss = 0.25; coat = 1.0; coatRough = 0.010; f0Scalar = 0.021;
    } else if (vMat > 203.5) {
      // 204 SalivaryGlandParenchyma (+34 HU): pale warm amber-rose lobulated sublingual/submandibular salivary acini!
      float lob = voronoiEdge3(vRestPos * 310.0 + vec3(nCnsMac * 0.55));
      float septa = 1.0 - smoothstep(0.04, 0.20, lob);
      float acin = smoothstep(0.14, 0.84, lob * 0.72 + nCnsMid * 0.28);
      baseCol = mix(vec3(0.68, 0.43, 0.36), vec3(0.84, 0.64, 0.54), acin);
      baseCol = mix(baseCol, vec3(0.88, 0.79, 0.72), septa * 0.36);
      n = normalize(n + vec3((acin - 0.5) * 0.042 * uRelief, (nCnsFin - 0.5) * 0.025 * uRelief, 0.0));
      rough = mix(0.32, 0.18, acin); sss = 0.78; coat = 0.62; coatRough = 0.12; f0Scalar = 0.036;
      sssTint = vec3(0.96, 0.46, 0.32);
    } else if (vMat > 202.5) {
      // 203 OralPalateGingiva (+44 HU): stippled coral-pink keratinized gingiva & palatal rugae -> velvety vascular soft palate/uvula!
      float oralAct = step(0.5, uOralParams2.w);
      float oralHyd = mix(0.86, clamp(uOralParams.w, 0.0, 1.0), oralAct);
      float oralCyan = clamp(uOralParams2.y, 0.0, 1.0) * oralAct;
      float postSoft = smoothstep(0.58, 0.84, vUv.y);
      // Orange-peel stippling on firm keratinized attached gingiva & anterior hard palate
      float stipple = noise3(vRestPos * 1450.0 + vec3(nCnsMid * 1.4));
      float capil = smoothstep(0.62, 0.86, abs(sin(vRestPos.x * 480.0 + nCnsMac * 6.5) * cos(vRestPos.z * 420.0 + nCnsMid * 4.0)));
      vec3 gingCol = mix(vec3(0.58, 0.22, 0.24), vec3(0.76, 0.38, 0.38), stipple * 0.45 + nCnsMac * 0.35 + 0.15);
      vec3 softCol = mix(vec3(0.46, 0.11, 0.14), vec3(0.62, 0.19, 0.22), nCnsMid * 0.55 + 0.25);
      baseCol = mix(gingCol, softCol, postSoft);
      baseCol = mix(baseCol, vec3(0.48, 0.09, 0.12), capil * (0.14 + 0.22 * postSoft));
      baseCol = mix(baseCol, baseCol * vec3(0.68, 0.72, 1.08), oralCyan * 0.52);
      n = normalize(n + vec3((stipple - 0.5) * (1.0 - 0.72 * postSoft) * 0.048 * uRelief, (nCnsFin - 0.5) * 0.022 * uRelief, 0.0));
      rough = mix(mix(0.36, 0.22, oralHyd), mix(0.24, 0.14, oralHyd), postSoft);
      sss = 0.82; coat = mix(0.42, 0.88, oralHyd); coatRough = mix(0.16, 0.042, oralHyd); f0Scalar = 0.032;
      sssTint = vec3(0.98, 0.24, 0.22);
    } else if (vMat > 201.5) {
      // 202 TongueVentralMucosa (+42 HU): thin translucent non-keratinized ventral mucosa, frenulum & blue-violet deep lingual veins!
      float oralAct = step(0.5, uOralParams2.w);
      float oralHyd = mix(0.86, clamp(uOralParams.w, 0.0, 1.0), oralAct);
      float oralCyan = clamp(uOralParams2.y, 0.0, 1.0) * oralAct;
      float latU = abs(vUv.x - 0.5) * 2.0;  // 0 midline frenulum -> 1 lateral border
      // Bilateral tortuous deep lingual veins (`v. profunda linguae`) shining through thin ventral epithelium!
      float veinCenter = 0.34 + 0.055 * sin(vUv.y * 26.0 + nCnsMac * 4.5);
      float veinDist = abs(latU - veinCenter);
      float veinMask = (1.0 - smoothstep(0.022, 0.088, veinDist)) * smoothstep(0.08, 0.20, vUv.y) * (1.0 - smoothstep(0.54, 0.66, vUv.y));
      float veinBranch = (1.0 - smoothstep(0.014, 0.055, abs(latU - (veinCenter + 0.14 * sin(vUv.y * 44.0 + 1.2))))) *
                         smoothstep(0.14, 0.28, vUv.y) * (1.0 - smoothstep(0.50, 0.62, vUv.y)) * 0.55;
      float vTot = clamp(veinMask + veinBranch, 0.0, 1.0);
      vec3 ventPink = mix(vec3(0.52, 0.14, 0.18), vec3(0.70, 0.28, 0.31), nCnsMac * 0.52 + nCnsMid * 0.48);
      vec3 veinCol  = mix(vec3(0.14, 0.11, 0.26), vec3(0.10, 0.12, 0.34), oralCyan);
      baseCol = mix(ventPink, veinCol, vTot * (0.58 + 0.28 * oralCyan));
      baseCol = mix(baseCol, baseCol * vec3(0.64, 0.68, 1.14), oralCyan * 0.55);
      n = normalize(n + vec3((vTot - 0.2) * 0.035 * uRelief, (nCnsFin - 0.5) * 0.018 * uRelief, 0.0));
      rough = mix(0.24, 0.12, oralHyd); sss = 0.88; coat = mix(0.58, 0.96, oralHyd); coatRough = mix(0.12, 0.028, oralHyd); f0Scalar = 0.028;
      sssTint = vec3(0.96, 0.22, 0.26);
    } else if (vMat > 200.5) {
      // 201 TongueDorsumMucosa (+45 HU): Stage 4.9 SOTA specialized papillary dorsal tongue mucosa!
      // Renders micro-velvet filiform papilla carpet, scattered ruby fungiform papillae, physiologic/dehydrated keratin coating,
      // geographic tongue serpentine rings, atrophic beefy-red glossitis & pooled salivary clearcoat glisten!
      float oralAct  = step(0.5, uOralParams2.w);
      float oralCoat = mix(0.14, clamp(uOralParams.x, 0.0, 1.0), oralAct);
      float oralGeo  = clamp(uOralParams.y, 0.0, 1.0) * oralAct;
      float oralAtro = clamp(uOralParams.z, 0.0, 1.0) * oralAct;
      float oralHyd  = mix(0.86, clamp(uOralParams.w, 0.0, 1.0), oralAct);
      float oralCyan = clamp(uOralParams2.y, 0.0, 1.0) * oralAct;
      float latU = abs(vUv.x - 0.5) * 2.0;  // 0 midline -> 1 lateral border
      float dorsZone = smoothstep(0.04, 0.18, vUv.y) * (1.0 - smoothstep(0.60, 0.72, vUv.y)) * (1.0 - smoothstep(0.66, 0.92, latU));

      // Micro-scale filiform papilla velvet (`~0.35 mm` keratinized bristle cells!)
      float filiCell = voronoiEdge3(vRestPos * 1280.0 + vec3(nCnsMid * 0.55));
      float filiFine = noise3(vRestPos * 2450.0);
      float filiTuft = smoothstep(0.08, 0.62, filiCell) * (0.65 + 0.35 * filiFine) * (1.0 - 0.86 * oralAtro);

      // Scattered ruby-coral fungiform papilla dots concentrated near anterior apex & lateral margins
      float fungiCell = voronoiEdge3(vRestPos * 460.0 + vec3(1.7, 3.1, 2.3));
      float fungiZone = (1.0 - smoothstep(0.32, 0.62, vUv.y)) * (0.45 + 0.55 * smoothstep(0.35, 0.85, latU));
      float fungiDot  = (1.0 - smoothstep(0.06, 0.22, fungiCell)) * fungiZone * (1.0 - 0.80 * oralAtro);

      // Geographic tongue (`benign migratory glossitis`): smooth erythematous islands bordered by crisp pale serpentine rims!
      float geoField = fbm3(vRestPos * 68.0 + vec3(2.4, 1.1, 4.7));
      float geoPatch = smoothstep(0.54, 0.60, geoField) * dorsZone * oralGeo;
      float geoRim   = smoothstep(0.49, 0.54, geoField) * (1.0 - smoothstep(0.55, 0.61, geoField)) * dorsZone * oralGeo;

      // Base healthy rosy-coral muscular dorsum modulated by capillary richness & keratin coating
      vec3 basePink  = mix(vec3(0.48, 0.13, 0.16), vec3(0.66, 0.25, 0.27), nCnsMac * 0.55 + nCnsMid * 0.45);
      vec3 tipRed    = vec3(0.56, 0.12, 0.16);
      vec3 coatCol   = mix(vec3(0.76, 0.65, 0.62), vec3(0.84, 0.78, 0.64), smoothstep(0.35, 0.88, oralCoat));
      vec3 beefyRed  = vec3(0.46, 0.065, 0.095);

      vec3 tCol = mix(tipRed, basePink, smoothstep(0.02, 0.16, vUv.y));
      // Physiologic / dehydrated keratin coating on central-posterior filiform tips
      float coatMask = clamp(dorsZone * (0.12 + 0.88 * oralCoat) * (0.38 + 0.62 * filiTuft) * (1.0 - geoPatch) * (1.0 - 0.90 * oralAtro), 0.0, 0.92);
      tCol = mix(tCol, coatCol, coatMask);
      // Vascular fungiform papilla spots
      tCol = mix(tCol, vec3(0.54, 0.095, 0.125), fungiDot * 0.62);
      // Geographic tongue erythematous depapillated centers + hyperkeratotic ivory rims
      tCol = mix(tCol, beefyRed, geoPatch * 0.78);
      tCol = mix(tCol, vec3(0.86, 0.82, 0.78), geoRim * 0.85);
      // Iron/B12 atrophic glossitis smooth beefy-red sheen
      tCol = mix(tCol, beefyRed * 1.12, oralAtro * 0.68);
      // Central hypoxemic cyanosis cast along borders & ventral transition
      tCol = mix(tCol, tCol * vec3(0.66, 0.68, 1.12), oralCyan * (0.38 + 0.42 * latU));

      baseCol = tCol;
      float bumpAmp = (0.092 * (1.0 - 0.82 * max(oralAtro, geoPatch)) + 0.045 * geoRim) * uRelief;
      n = normalize(n + vec3((filiTuft - 0.45) * bumpAmp, (filiFine - 0.5) * bumpAmp * 0.75, (fungiDot - 0.2) * 0.04 * uRelief));
      rough = mix(mix(0.56, 0.36, oralHyd), 0.18, max(oralAtro, geoPatch));
      sss = 0.88;
      // Wet pooled salivary clearcoat glistening on papilla tips & inside the median lingual sulcus!
      float salivaPool = clamp(oralHyd * (0.72 + 0.28 * (1.0 - smoothstep(0.0, 0.22, latU))), 0.18, 0.98);
      coat = mix(0.28, 0.94, salivaPool);
      coatRough = mix(0.20, 0.036, salivaPool);
      f0Scalar = 0.028;
      epimysSheen = (1.0 - 0.75 * oralAtro) * (0.14 + 0.18 * coatMask);
      epimysCol = mix(vec3(0.92, 0.76, 0.74), vec3(0.95, 0.90, 0.86), coatMask);
      sssTint = vec3(0.98, 0.18, 0.18);
    } else if (vMat > 196.5) {
      // 197 NailKeratinPlate (+120 HU): translucent biological alpha-keratin nail plate with pale basal lunula,
      // rosy vascular nail bed, ivory distal free edge, glossy cuticle coat + Stage 4.25 geriatric divergence:
      // brittle ridged fingernails (onychorrhexis) vs thickened opaque yellow-amber toenails (senile onychauxis)!
      float nailT = clamp(vUv.y, 0.0, 1.0);
      float nailX = abs(vUv.x - 0.5) * 2.0;
      float hasNailUv = step(0.002, vUv.x + vUv.y);
      float gerN = smoothstep(0.45, 1.0, ageOss);
      float isToe = 1.0 - smoothstep(0.28, 0.42, vRestPos.y);
      float gerToe = gerN * isToe;
      float ridgeFreq = mix(2800.0, mix(1850.0, 1150.0, isToe), gerN);
      float ridge = 0.5 + 0.5 * sin((vRestPos.y + vRestPos.x) * ridgeFreq + nCnsFin * 2.2);
      float transRidge = 0.5 + 0.5 * sin(nailT * 38.0 + nCnsMid * 2.8);
      float lunulaArc = (1.0 - smoothstep(0.14, 0.29, nailT + 0.10 * nailX * nailX)) * (1.0 - 0.68 * gerN - 0.30 * gerToe) * hasNailUv;
      float freeEdge = smoothstep(0.76, 0.90, nailT) * hasNailUv;
      float cuticleShadow = (1.0 - smoothstep(0.0, 0.09, nailT)) * hasNailUv;
      vec3 nailBedYoung = mix(vec3(0.68, 0.44, 0.41), vec3(0.80, 0.58, 0.54), ridge * 0.35 + nCnsMid * 0.35);
      vec3 nailBedOldF  = mix(vec3(0.64, 0.53, 0.37), vec3(0.76, 0.65, 0.46), ridge * 0.52 + nCnsMid * 0.30);
      vec3 nailBedOldT  = mix(vec3(0.56, 0.43, 0.20), vec3(0.74, 0.59, 0.31), ridge * 0.40 + transRidge * 0.35 + nCnsMid * 0.25);
      vec3 nailCol = mix(nailBedYoung, mix(nailBedOldF, nailBedOldT, isToe), gerN * (0.72 + 0.22 * isToe));
      // Stage 4.31 Acral nail-bed clinical perfusion: cyanosis (blue-violet nailbed) & anemia pallor (blanched bed)!
      float nailAct = step(0.5, uSkinFlags.w);
      float nailCy  = mix(0.0, clamp(uSkinSurface.z, 0.0, 1.0), nailAct);
      float nailPal = mix(0.0, clamp((0.36 - uSkinPigment.z) / 0.24, 0.0, 1.0), nailAct);
      nailCol = mix(nailCol, mix(nailCol * vec3(0.58, 0.62, 1.08), vec3(0.24, 0.25, 0.44), 0.45), nailCy * 0.78);
      nailCol = mix(nailCol, vec3(0.76, 0.68, 0.64), nailPal * 0.52);
      nailCol = mix(nailCol, vec3(0.88, 0.83, 0.78), clamp(lunulaArc, 0.0, 1.0) * 0.62);
      nailCol = mix(nailCol, mix(vec3(0.90, 0.86, 0.78), mix(vec3(0.82, 0.72, 0.48), vec3(0.68, 0.52, 0.24), isToe), gerN), freeEdge * 0.76);
      nailCol *= (1.0 - cuticleShadow * 0.22);
      baseCol = nailCol;
      n = normalize(n + vec3(cos((vRestPos.y + vRestPos.x) * ridgeFreq) * (0.012 + 0.038 * gerN) * uRelief,
                             cos(nailT * 38.0) * 0.024 * gerToe * uRelief, 0.0));
      rough = mix(0.18, mix(0.40, 0.54, isToe), gerN * 0.78 + freeEdge * 0.22);
      sss = mix(0.48, mix(0.28, 0.14, isToe), gerN);
      coat = mix(0.68, mix(0.28, 0.14, isToe), gerN);
      coatRough = mix(0.065, mix(0.17, 0.28, isToe), gerN);
      f0Scalar = 0.046;
      sssTint = mix(vec3(0.95, 0.48, 0.42), mix(vec3(0.86, 0.68, 0.40), vec3(0.76, 0.56, 0.22), isToe), gerN);
    } else if (vMat > 195.5) {
      // 196 GearOpticalLens: crystal anti-reflective dielectric glass/polycarbonate eyeglass & goggle lenses
      baseCol = vec3(0.06, 0.11, 0.14);
      rough = 0.045; sss = 0.0; coat = 0.96; coatRough = 0.025; f0Scalar = 0.058;
      epimysSheen = 0.36; epimysCol = vec3(0.45, 0.92, 0.85);
    } else if (vMat > 194.5) {
      // 195 GearMetalHardware: anisotropic brushed steel / brass / oxidized braided copper hardware & stethoscope
      float brush = 0.5 + 0.5 * sin(vRestPos.y * 1800.0 + nCnsMid * 4.0);
      float isCopper = smoothstep(0.82, 0.88, uClothPattern.w);
      vec3 steelBrass = mix(vec3(0.64, 0.67, 0.71), vec3(0.76, 0.58, 0.34), clamp(uClothPattern.w * 0.55, 0.0, 0.65));
      float braid = 0.5 + 0.5 * sin((vRestPos.x + vRestPos.y) * 950.0) * cos((vRestPos.x - vRestPos.y) * 950.0);
      vec3 copperCol = vec3(0.74, 0.40, 0.20) * (0.78 + 0.38 * braid);
      vec3 metCol = mix(steelBrass, copperCol, isCopper);
      baseCol = metCol * (0.86 + 0.22 * brush);
      metallic = mix(0.86, 0.78, isCopper); rough = mix(0.20, 0.38, nCnsMid * 0.6 + isCopper * 0.4); f0Scalar = 0.84; sss = 0.0; coat = 0.18; coatRough = 0.12;
    } else if (vMat > 193.5) {
      // 194 GearLeather: distressed pebbled saddle/charcoal leather boots, belts, straps, gloves & tortoiseshell frames
      float peb = voronoiEdge3(vRestPos * 520.0 + vec3(nCnsMac * 0.8));
      float worn = smoothstep(0.32, 0.82, nCnsMac * 0.60 + nCnsMid * 0.40);
      vec3 lDark = mix(vec3(0.032, 0.028, 0.026), vec3(0.115, 0.062, 0.030), clamp(uClothColor3.a, 0.0, 1.0));
      baseCol = mix(lDark * 0.78, lDark * 1.48, worn * 0.65 + smoothstep(0.08, 0.38, peb) * 0.35);
      n = normalize(n + vec3((peb - 0.35) * 0.045 * uRelief, (nCnsFin - 0.5) * 0.025 * uRelief, 0.0));
      rough = mix(0.56, 0.34, worn); coat = 0.24; coatRough = 0.18; f0Scalar = 0.042; sss = 0.04;
      epimysSheen = 0.14; epimysCol = vec3(0.65, 0.58, 0.50);
    } else if (vMat > 187.5) {
      // 188..193 Stage 4.17 Physical Woven Textiles (outer knit/hoodie cotton, heavy wool/waxed/quilted, plaid flannel, rib knit, denim/cargo, accents)
      vec3 cAct = (vMat > 192.5) ? uClothColor3.rgb :
                  (vMat > 191.5) ? uClothColor2.rgb :
                  (vMat > 189.5) ? uClothColor1.rgb : uClothColor0.rgb;
      float cHas = step(0.004, cAct.r + cAct.g + cAct.b);
      vec3 fabCol = mix(vec3(0.14, 0.16, 0.19), clamp(cAct, vec3(0.012), vec3(0.92)), cHas);

      // Stage 4.28 Analytical fwidth Gaussian MIP Band-Limiting for Procedural Textiles:
      // Keeps macro fabric weaves razor-sharp while eliminating 100% of full-body Nyquist wood-grain Moire!
      float pxCloth = max(length(dFdx(vRestPos)), length(dFdy(vRestPos)));
      float fWeave  = exp(-0.5 * pow(1650.0 * pxCloth * 0.52, 2.0));
      float fRib    = exp(-0.5 * pow(740.0  * pxCloth * 0.52, 2.0));
      float fYarn   = exp(-0.5 * pow(1420.0 * pxCloth * 0.52, 2.0));
      float fTwill  = exp(-0.5 * pow(1850.0 * pxCloth * 0.52, 2.0));
      float fHb     = exp(-0.5 * pow(1400.0 * pxCloth * 0.52, 2.0));

      float rawWeave = 0.5 + 0.25 * (sin(vRestPos.x * 1650.0) * cos(vRestPos.y * 1650.0) + sin(vRestPos.z * 1650.0));
      float weave = mix(0.5, rawWeave, fWeave);
      float clothBump = 0.0;
      float clothBumpScale = 0.020;
      // Organic multi-frequency drapery & joint micro-creases across woven garments
      float cFold = sin(vRestPos.y * 54.0 + vRestPos.x * 22.0 + nCnsMac * 5.2) * 0.55
                  + cos(vRestPos.y * 108.0 - vRestPos.z * 34.0 + nCnsMid * 3.8) * 0.45;
      // Subtle tailored double-needle outseam topstitching along lateral trouser & sleeve seams!
      float outseamLine = smoothstep(0.82, 0.98, abs(nGeo.x)) * (1.0 - smoothstep(0.0022, 0.0068, abs(vRestPos.z + 0.004)));
      float stitchDash  = 0.5 + 0.5 * sin(vRestPos.y * 1150.0);
      float topstitch   = outseamLine * mix(0.5, stitchDash, fYarn) * 0.35;

      if (vMat < 188.5) {
        // 188 ClothLayer0Cotton: outer chunky ribbed knit cardigan (uClothColor0.a > 0.55) OR soft brushed cotton hoodie!
        float isKnit = smoothstep(0.50, 0.62, uClothColor0.a);
        float rib = mix(0.5, 0.5 + 0.5 * cos(vRestPos.x * 680.0 + vRestPos.z * 680.0 + nCnsMac * 2.2), fRib);
        float cable = mix(0.5, 0.5 + 0.5 * sin(vRestPos.y * 1280.0 + rib * 3.14), fYarn);
        vec3 knitCol = fabCol * (0.72 + 0.42 * rib) * (0.88 + 0.22 * cable);
        vec3 cotCol = fabCol * (0.88 + 0.20 * weave) * (0.92 + 0.16 * nCnsMac);
        fabCol = mix(cotCol, knitCol, isKnit);
        clothBump = mix(weave * 0.34 + cFold * 0.46, rib * 0.76 + cable * 0.24 + cFold * 0.24, isKnit);
        clothBumpScale = mix(0.022, 0.042, isKnit);
        rough = mix(0.84, 0.90, isKnit); epimysSheen = mix(0.42, 0.64, isKnit);
      } else if (vMat > 190.5 && vMat < 191.5) {
        // 191 ClothLayer1Knit: chunky vertical ribbed wool knit sweater/gaiter (`uClothColor1.rgb`)!
        float rib = mix(0.5, 0.5 + 0.5 * cos(vRestPos.x * 740.0 + vRestPos.z * 740.0 + nCnsMac * 2.0), fRib);
        float yarn = mix(0.5, 0.5 + 0.5 * sin(vRestPos.y * 1420.0 + rib * 3.14), fYarn);
        fabCol *= (0.74 + 0.40 * rib) * (0.88 + 0.22 * yarn);
        clothBump = rib * 0.74 + yarn * 0.26 + cFold * 0.22;
        clothBumpScale = 0.040;
        rough = 0.89; epimysSheen = 0.62;
      } else if (vMat > 191.5 && vMat < 192.5) {
        // 192 ClothLayer2Trousers: band-limited indigo denim / rugged cargo twill / thermal knit weave + outseam topstitch!
        float twill = mix(0.5, 0.5 + 0.5 * sin((vRestPos.x + vRestPos.y + vRestPos.z) * 1850.0), fTwill);
        fabCol *= (0.86 + 0.24 * twill) * (0.91 + 0.18 * nCnsMac);
        fabCol = mix(fabCol, min(vec3(0.85), fabCol * 1.48 + vec3(0.06, 0.05, 0.03)), topstitch);
        clothBump = twill * 0.44 + cFold * 0.42 + outseamLine * 0.18;
        clothBumpScale = 0.022;
        rough = 0.83; epimysSheen = 0.34;
      } else if (vMat > 189.5 && vMat < 190.5) {
        // 190 ClothLayer1Shirt: crisp medical scrub / blouse OR multi-band workwear plaid flannel!
        if (uClothPattern.x > 0.20) {
          float ux = vRestPos.x * 36.0 + vRestPos.z * 36.0;
          float uy = vRestPos.y * 36.0;
          float bx = smoothstep(0.58, 0.72, abs(sin(ux * 3.14159)));
          float by = smoothstep(0.58, 0.72, abs(sin(uy * 3.14159)));
          float thinX = smoothstep(0.92, 0.98, abs(cos(ux * 3.14159)));
          float thinY = smoothstep(0.92, 0.98, abs(cos(uy * 3.14159)));
          vec3 darkCheck = vec3(0.045, 0.052, 0.042);
          vec3 rustAccent = vec3(0.32, 0.14, 0.06);
          vec3 creamLine = vec3(0.54, 0.46, 0.34);
          fabCol = mix(fabCol, darkCheck, clamp((bx + by) * 0.48 * uClothPattern.x, 0.0, 0.78));
          fabCol = mix(fabCol, rustAccent, bx * by * 0.65 * uClothPattern.x);
          fabCol = mix(fabCol, creamLine, clamp((thinX + thinY) * 0.55 * uClothPattern.x, 0.0, 0.65));
        }
        fabCol *= (0.91 + 0.16 * weave);
        clothBump = weave * 0.38 + cFold * 0.44;
        clothBumpScale = 0.020;
        rough = 0.79; epimysSheen = 0.30;
      } else {
        // 189/193 Outer coat/jacket/vest/apron/fleece (quilted diamond pillow relief, herringbone tweed, waxed sheen!)
        float puff = 0.0;
        if (vMat < 189.5 && uClothPattern.y > 0.20) {
          float q1 = abs(fract((vRestPos.x + vRestPos.y + vRestPos.z) * 16.5) - 0.5);
          float q2 = abs(fract((vRestPos.x - vRestPos.y + vRestPos.z) * 16.5) - 0.5);
          float qMin = min(q1, q2);
          float stitch = 1.0 - smoothstep(0.018, 0.068, qMin);
          puff = smoothstep(0.018, 0.34, qMin) * uClothPattern.y;
          fabCol *= (1.0 - 0.42 * stitch * uClothPattern.y) * (0.92 + 0.16 * puff);
        }
        if (uClothPattern.w > 0.20 && uClothPattern.w < 0.84 && vMat > 192.5) {
          float hb = mix(0.5, 0.5 + 0.5 * sin((vRestPos.x * 1400.0 + abs(fract(vRestPos.y * 85.0) - 0.5) * 40.0)), fHb);
          fabCol *= (0.78 + 0.40 * hb);
          puff += hb * 0.38;
        }
        fabCol *= (0.86 + 0.22 * weave) * (0.90 + 0.20 * nCnsMac);
        fabCol = mix(fabCol, min(vec3(0.88), fabCol * 1.38 + vec3(0.04)), topstitch * 0.65);
        clothBump = weave * 0.34 + cFold * 0.40 + puff * 0.72 + outseamLine * 0.16;
        clothBumpScale = (puff > 0.05) ? 0.036 : 0.022;
        float wax = (vMat < 189.5) ? clamp(uClothColor0.a, 0.0, 1.0) : 0.25;
        rough = mix(0.86, 0.52, wax * 0.68);
        epimysSheen = mix(0.54, 0.26, wax);
      }
      // Screen-space tangent normal perturbation for authentic woven textile thread & fold shading!
      {
        vec3 dPdxC = dFdx(vWorldPos), dPdyC = dFdy(vWorldPos);
        vec3 r1C = cross(dPdyC, n), r2C = cross(n, dPdxC);
        float detC = dot(dPdxC, r1C);
        if (abs(detC) > 1e-8) {
          n = normalize(n - (r1C * dFdx(clothBump) + r2C * dFdy(clothBump)) * (sign(detC) * clothBumpScale * uRelief / max(abs(detC), 1e-4)));
        }
      }
      // Authentic workshop oil grime patina (Kemal, Artjom, Nico!)
      if (uClothPattern.z > 0.10) {
        float grime = smoothstep(0.45, 0.88, nCnsMac * 0.70 + nCnsMid * 0.30) * uClothPattern.z;
        fabCol = mix(fabCol, fabCol * 0.42 + vec3(0.015, 0.014, 0.012), grime * 0.62);
        rough = mix(rough, 0.48, grime * 0.45);
      }
      baseCol = fabCol;
      coat = 0.0; f0Scalar = 0.036; sss = 0.04;
      epimysCol = min(vec3(1.0), fabCol * 1.45 + vec3(0.14));
    } else if (vMat > 185.5) {
      // Stage 3 (v112) Marschner (2003) / Chiang (2016) Physical Alpha-Keratin Hair Strands (186=Pigmented, 187=Silver-Gray):
      // Uses exact 3D strand tangent in `vFiberDir`, longitudinal micro-striations, and dual-lobe cuticle anisotropy!
      bool isGrayStrand = (vMat > 186.5);
      float hairAct = step(0.005, uHairColor.x + uHairColor.y + uHairColor.z);
      vec3 pigCol = mix(vec3(0.28, 0.20, 0.10), clamp(uHairColor.rgb, vec3(0.010), vec3(0.90)), hairAct);
      float hairRough = mix(0.28, clamp(uHairParams.z, 0.16, 0.50), hairAct);
      vec3 fRawH = (dot(vFiberDir, vFiberDir) > 0.01) ? normalize(vFiberDir) : vec3(0.0, -1.0, 0.0);
      vec3 tProjH = fRawH - n * dot(fRawH, n);
      vec3 tHair = (dot(tProjH, tProjH) > 1e-4) ? normalize(tProjH) : normalize(cross(n, vec3(1.0, 0.0, 0.0)));
      vec3 bHair = normalize(cross(n, tHair));
      anisoT = tHair; anisoB = bHair; anisoActive = 1.0;

      // Micro-fiber sub-strand grooves perpendicular to strand tangent (`bHair`) + natural per-strand melanin jitter!
      vec2 fibH = evalFiberField(vRestPos, tHair, bHair, 0.016, 6200.0, 0.14);
      float rootTip = clamp(bakedAo, 0.12, 1.0);
      // Natural per-strand sun-bleach / melanin shift across neighboring strands (no uniform painted wig color!)
      float strandMel = (fibH.x - 0.5) * 0.24 + (nCnsMid - 0.5) * 0.16;
      vec3 pigVaried = clamp(pigCol * vec3(1.0 + strandMel * 1.05, 1.0 + strandMel * 0.88, 1.0 + strandMel * 0.65),
                             vec3(0.008), vec3(0.92));
      vec3 silverCol = mix(vec3(0.36, 0.37, 0.40), vec3(0.64, 0.65, 0.68), fibH.x * 0.58 + nCnsMid * 0.42);
      vec3 strandCol = isGrayStrand ? silverCol : (pigVaried * (0.76 + 0.46 * fibH.x) * (0.86 + 0.28 * nCnsMac));
      baseCol = strandCol * mix(0.30, 1.08, smoothstep(0.14, 0.88, rootTip));
      n = normalize(n + bHair * (fibH.y * 0.16 * uRelief));
      rough = clamp(hairRough + (1.0 - fibH.x) * 0.12, 0.24, 0.62);
      anisoRoughT = clamp(hairRough * 0.65, 0.14, 0.34);
      anisoRoughB = clamp(hairRough * 1.95, 0.45, 0.80);
      sss = isGrayStrand ? 0.28 : 0.22;
      coat = 0.0; coatRough = 0.28; f0Scalar = 0.040;
      epimysSheen = isGrayStrand ? 0.10 : 0.06;
      epimysCol = isGrayStrand ? vec3(0.76, 0.78, 0.82) : min(vec3(0.85), baseCol * 1.85);
      sssTint = isGrayStrand ? vec3(0.70, 0.72, 0.76) : min(vec3(0.95), baseCol * 2.10 + vec3(0.012, 0.005, 0.002));
    } else if (vMat > 184.5) {
      // 185 MammaryParenchyma (+28 HU): soft blush-ivory compound tubuloalveolar mammary acini & fibrous septa
      vec3 wMp = vec3(nCnsMac, fbm3(vRestPos * 58.0 + vec3(4.1, 2.3, 1.7)), nCnsMid);
      float vAc = voronoiEdge3(vRestPos * 235.0 + wMp * 0.72);
      float septa = 1.0 - smoothstep(0.03, 0.18, vAc);
      float acin = smoothstep(0.12, 0.84, vAc * 0.72 + nCnsMid * 0.28);
      baseCol = mix(vec3(0.74, 0.49, 0.51), vec3(0.94, 0.82, 0.78), acin);
      baseCol = mix(baseCol, vec3(0.91, 0.87, 0.84), septa * 0.34);
      n = normalize(n + vec3((nCnsMid - 0.5) * 0.044 * uRelief, (acin - 0.5) * 0.042 * uRelief, (nCnsFin - 0.5) * 0.020 * uRelief));
      rough = mix(0.40, 0.24, acin); sss = 0.80; coat = 0.30; coatRough = 0.20; f0Scalar = 0.042;
      epimysSheen = 0.22; epimysCol = vec3(1.00, 0.94, 0.92);
      sssTint = vec3(0.98, 0.54, 0.48);
    } else if (vMat > 183.5) {
      // 184 VisceralAdipose (-88 HU; Bashkatov 2005 / Salomatina 2006 biological carotenoid optics):
      // Rich saffron-amber 3D convex omental/perirenal/epicardial/Hoffa fat lobules framed by
      // matte rose-ivory collagen septa & microvascular threads, zero broad vinyl clearcoat!
      vec3 wVa = vec3(nCnsMac, fbm3(vRestPos * 38.0 + vec3(2.9, 6.1, 3.4)), nCnsMid) - 0.5;
      float vMac = voronoiEdge3(vRestPos * 62.0 + wVa * 0.85);
      float vLob = voronoiEdge3(vRestPos * 165.0 + wVa * 0.92);
      float septMac = 1.0 - smoothstep(0.015, 0.21, vMac);
      float septLob = 1.0 - smoothstep(0.015, 0.17, vLob);
      float sept = clamp(septMac * 0.72 + septLob * 0.44, 0.0, 1.0);
      float hMac = sqrt(clamp(vMac * 1.35, 0.0, 1.0));
      float hLob = sqrt(clamp(vLob * 1.35, 0.0, 1.0));
      float dome = clamp(hLob * 0.56 + hMac * 0.44, 0.0, 1.0) * (1.0 - sept * 0.48);
      float cap = smoothstep(0.68, 0.92, nCnsMid * 0.55 + nCnsFin * 0.45) * sept;
      vec3 deepAmber = vec3(0.40, 0.19, 0.025);
      vec3 brightSaffron = vec3(0.80, 0.48, 0.082);
      baseCol = mix(deepAmber, brightSaffron, dome * 0.68 + nCnsMac * 0.24 + nCnsMid * 0.08);
      baseCol = mix(baseCol, vec3(0.76, 0.56, 0.44), sept * 0.30);
      baseCol = mix(baseCol, vec3(0.54, 0.12, 0.11), cap * 0.48);
      baseCol *= mix(1.0, 0.68, sept);
      float pxV = length(fwidth(vRestPos));
      float fadeMacV = 1.0 - smoothstep(0.0028, 0.0110, pxV);
      float fadeLobV = 1.0 - smoothstep(0.0010, 0.0046, pxV);
      float eVm = 0.0032;
      vec3 gVm = vec3(
          sqrt(clamp(voronoiEdge3((vRestPos + vec3(eVm, 0.0, 0.0)) * 62.0 + wVa * 0.85) * 1.35, 0.0, 1.0)) - hMac,
          sqrt(clamp(voronoiEdge3((vRestPos + vec3(0.0, eVm, 0.0)) * 62.0 + wVa * 0.85) * 1.35, 0.0, 1.0)) - hMac,
          sqrt(clamp(voronoiEdge3((vRestPos + vec3(0.0, 0.0, eVm)) * 62.0 + wVa * 0.85) * 1.35, 0.0, 1.0)) - hMac);
      float eVl = 0.0015;
      vec3 gVl = vec3(
          sqrt(clamp(voronoiEdge3((vRestPos + vec3(eVl, 0.0, 0.0)) * 165.0 + wVa * 0.92) * 1.35, 0.0, 1.0)) - hLob,
          sqrt(clamp(voronoiEdge3((vRestPos + vec3(0.0, eVl, 0.0)) * 165.0 + wVa * 0.92) * 1.35, 0.0, 1.0)) - hLob,
          sqrt(clamp(voronoiEdge3((vRestPos + vec3(0.0, 0.0, eVl)) * 165.0 + wVa * 0.92) * 1.35, 0.0, 1.0)) - hLob);
      vec3 gTotV = gVm * (0.20 * fadeMacV) + gVl * (0.14 * fadeLobV);
      gTotV -= n * dot(gTotV, n);
      n = normalize(n - gTotV * uRelief);
      rough = mix(0.66, 0.34, dome * (1.0 - sept));
      sss = mix(0.48, 0.92, dome * (1.0 - sept));
      coat = 0.36 * pow(dome, 2.8) * (1.0 - sept);
      coatRough = 0.11; f0Scalar = 0.033;
      epimysSheen = 0.12; epimysCol = vec3(1.00, 0.88, 0.62);
      sssTint = vec3(1.00, 0.46, 0.06);
    } else if (vMat > 182.5) {
      // 183 ChyleLacteal (~+12 HU): luminous opalescent milky-ivory-celadon Cisterna Chyli & mesenteric lacteals
      float bead = 0.5 + 0.5 * sin(vRestPos.y * 360.0 + nCnsMac * 3.5);
      float milk = smoothstep(0.16, 0.86, bead * 0.48 + nCnsMid * 0.52);
      baseCol = mix(vec3(0.66, 0.84, 0.72), vec3(0.92, 0.96, 0.86), milk);
      n = normalize(n + vec3((nCnsMid - 0.5) * 0.024 * uRelief, (nCnsFin - 0.5) * 0.020 * uRelief, 0.0));
      rough = mix(0.18, 0.09, milk); sss = 0.84; coat = 0.80; coatRough = 0.065; f0Scalar = 0.048;
      epimysSheen = 0.28; epimysCol = vec3(0.94, 1.00, 0.94);
      sssTint = vec3(0.76, 0.98, 0.78);
    } else if (vMat > 181.5) {
      // 182 LymphoidMalt (~+36 HU): crypt-textured warm rose-coral Waldeyer tonsils & Peyer/appendiceal MALT
      float crypt = smoothstep(0.18, 0.84, nCnsMac * 0.36 + nCnsMid * 0.42 + nCnsFin * 0.22);
      float foll  = smoothstep(0.28, 0.78, noise3(vRestPos * 760.0));
      baseCol = mix(vec3(0.58, 0.24, 0.30), vec3(0.84, 0.46, 0.48), crypt * 0.65 + foll * 0.35);
      n = normalize(n + vec3((nCnsMid - 0.5) * 0.060 * uRelief, (foll - 0.5) * 0.052 * uRelief, (nCnsFin - 0.5) * 0.032 * uRelief));
      rough = mix(0.28, 0.16, crypt); sss = 0.74; coat = 0.64; coatRough = 0.095; f0Scalar = 0.047;
      epimysSheen = 0.22; epimysCol = vec3(1.00, 0.82, 0.84);
      sssTint = vec3(0.98, 0.34, 0.38);
    } else if (vMat > 180.5) {
      // 181 AutonomicGanglion (~35 HU): rich warm amber-copper sympathetic, prevertebral & dorsal root ganglion capsule
      float gang = smoothstep(0.18, 0.84, nCnsMac * 0.45 + nCnsMid * 0.40 + nCnsFin * 0.15);
      baseCol = mix(vec3(0.56, 0.25, 0.06), vec3(0.86, 0.50, 0.12), gang);
      n = normalize(n + vec3((nCnsMid - 0.5) * 0.032 * uRelief, (nCnsFin - 0.5) * 0.028 * uRelief, 0.0));
      rough = mix(0.26, 0.16, gang); sss = 0.62; coat = 0.66; coatRough = 0.095; f0Scalar = 0.046;
      epimysSheen = 0.26; epimysCol = vec3(1.00, 0.82, 0.42);
      sssTint = vec3(1.00, 0.56, 0.14);
    } else if (vMat > 179.5) {
      // 180 ReproductivePeritonealFold (~28 HU): ultra-delicate silky translucent blush-ivory mesometrium/mesosalpinx
      float silk = smoothstep(0.16, 0.86, nCnsMac * 0.45 + nCnsMid * 0.40 + nCnsFin * 0.15);
      float capB = smoothstep(0.72, 0.94, nCnsMid * 0.60 + nCnsFin * 0.40);
      baseCol = mix(vec3(0.84, 0.72, 0.69), vec3(0.95, 0.87, 0.84), silk);
      baseCol = mix(baseCol, vec3(0.74, 0.36, 0.38), capB * 0.22);
      n = normalize(n + vec3((nCnsMid - 0.5) * 0.025 * uRelief, (nCnsFin - 0.5) * 0.020 * uRelief, 0.0));
      rough = mix(0.38, 0.24, silk); sss = 0.78; coat = 0.38; coatRough = 0.16; f0Scalar = 0.044;
      epimysSheen = 0.28; epimysCol = vec3(1.00, 0.94, 0.92);
      sssTint = vec3(0.98, 0.64, 0.58);
    } else if (vMat > 178.5) {
      // 179 ReproductiveFollicleFluid (~12 HU): luminous opalescent amber-pearl antral/Graafian follicle & SV chamber
      float glow = smoothstep(0.18, 0.86, nCnsMac * 0.52 + nCnsMid * 0.48);
      baseCol = mix(vec3(0.82, 0.68, 0.52), vec3(0.97, 0.90, 0.76), glow);
      rough = mix(0.14, 0.07, glow); sss = 0.86; coat = 0.86; coatRough = 0.055; f0Scalar = 0.048;
      epimysSheen = 0.26; epimysCol = vec3(1.00, 0.98, 0.90);
      sssTint = vec3(1.00, 0.82, 0.46);
    } else if (vMat > 177.5) {
      // 178 ReproductiveGlandularStroma (~38 HU): warm salmon-amber prostatic PZ/TZ acini & testicular seminiferous tubules
      float acin = smoothstep(0.16, 0.84, nCnsMid * 0.48 + nCnsFin * 0.52);
      float tub  = smoothstep(0.24, 0.78, noise3(vRestPos * 920.0));
      baseCol = mix(vec3(0.68, 0.40, 0.30), vec3(0.88, 0.64, 0.50), acin * 0.65 + tub * 0.35);
      n = normalize(n + vec3((nCnsFin - 0.5) * 0.065 * uRelief, (tub - 0.5) * 0.055 * uRelief, (nCnsMid - 0.5) * 0.035 * uRelief));
      rough = mix(0.36, 0.22, acin); sss = 0.68; coat = 0.46; coatRough = 0.13; f0Scalar = 0.046;
      epimysSheen = 0.18; epimysCol = vec3(0.98, 0.86, 0.78);
      sssTint = vec3(0.98, 0.48, 0.30);
    } else if (vMat > 176.5) {
      // 177 ReproductiveJunctionalZone (~44 HU): dense dark burgundy-plum uterine archimetra & prostatic central zone/capsule
      float jz = smoothstep(0.18, 0.84, nCnsMac * 0.45 + nCnsMid * 0.38 + nCnsFin * 0.17);
      baseCol = mix(vec3(0.24, 0.072, 0.098), vec3(0.42, 0.155, 0.185), jz);
      n = normalize(n + vec3((nCnsMid - 0.5) * 0.045 * uRelief, (nCnsFin - 0.5) * 0.038 * uRelief, 0.0));
      rough = mix(0.32, 0.19, jz); sss = 0.62; coat = 0.54; coatRough = 0.115; f0Scalar = 0.047;
      epimysSheen = 0.16; epimysCol = vec3(0.88, 0.64, 0.68);
      sssTint = vec3(0.92, 0.20, 0.22);
    } else if (vMat > 175.5) {
      // 176 LymphNode (+32 HU): encapsulated smooth jade-emerald/sage kidney-bean regional lymph node
      float caps = smoothstep(0.18, 0.84, nCnsMid * 0.60 + nCnsFin * 0.40);
      baseCol = mix(vec3(0.16, 0.42, 0.25), vec3(0.32, 0.62, 0.39), caps);
      n = normalize(n + vec3((nCnsMid - 0.5) * 0.04 * uRelief, (nCnsFin - 0.5) * 0.03 * uRelief, 0.0));
      rough = mix(0.24, 0.14, caps); sss = 0.68; coat = 0.66; coatRough = 0.095; f0Scalar = 0.047;
      epimysSheen = 0.22; epimysCol = vec3(0.76, 0.96, 0.80);
      sssTint = vec3(0.42, 0.88, 0.52);
    } else if (vMat > 174.5) {
      // 175 LymphaticVessel (+15 HU): luminous pearlescent celadon-jade beaded collecting ducts & Cisterna Chyli
      float bead = 0.5 + 0.5 * sin(vRestPos.y * 420.0 + nCnsMac * 4.0);
      float chyle = smoothstep(0.18, 0.84, bead * 0.52 + nCnsMid * 0.48);
      baseCol = mix(vec3(0.36, 0.68, 0.46), vec3(0.66, 0.88, 0.68), chyle);
      rough = mix(0.20, 0.11, chyle); sss = 0.76; coat = 0.72; coatRough = 0.08; f0Scalar = 0.048;
      epimysSheen = 0.24; epimysCol = vec3(0.84, 0.99, 0.86);
      sssTint = vec3(0.56, 0.94, 0.64);
    } else if (vMat > 173.5) {
      // 174 ReproductiveMucosa (~34 HU): lush velvety crimson-coral endometrium, tubal fimbriae, arbor vitae & vaginal rugae
      float fold = smoothstep(0.14, 0.86, nCnsMac * 0.30 + nCnsMid * 0.44 + nCnsFin * 0.26);
      float capV = smoothstep(0.74, 0.94, nCnsMid * 0.60 + nCnsFin * 0.40);
      baseCol = mix(vec3(0.58, 0.14, 0.18), vec3(0.88, 0.40, 0.40), fold);
      baseCol = mix(baseCol, vec3(0.44, 0.08, 0.11), capV * 0.26);
      n = normalize(n + vec3((nCnsMid - 0.5) * 0.052 * uRelief, (nCnsFin - 0.5) * 0.046 * uRelief, (nCnsMac - 0.5) * 0.032 * uRelief));
      rough = mix(0.26, 0.14, fold); sss = 0.80; coat = 0.74; coatRough = 0.085; f0Scalar = 0.047;
      epimysSheen = 0.24; epimysCol = vec3(1.00, 0.78, 0.80);
      sssTint = vec3(0.99, 0.26, 0.26);
    } else if (vMat > 172.5) {
      // 173 ReproductiveGonad (~35 HU): glistening pearly alabaster-ivory tunica albuginea (ovary/testis) & SV/epididymis capsule
      float boss = smoothstep(0.16, 0.86, nCnsMac * 0.48 + nCnsMid * 0.36 + nCnsFin * 0.16);
      float sulc = 1.0 - smoothstep(0.18, 0.50, nCnsMac * 0.62 + nCnsMid * 0.38);
      baseCol = mix(vec3(0.76, 0.64, 0.58), vec3(0.94, 0.88, 0.83), boss);
      baseCol = mix(baseCol, vec3(0.62, 0.46, 0.44), sulc * 0.22);
      n = normalize(n + vec3((nCnsMid - 0.5) * 0.048 * uRelief, (nCnsFin - 0.5) * 0.038 * uRelief, (nCnsMac - 0.5) * 0.025 * uRelief));
      rough = mix(0.32, 0.18, boss); sss = 0.72; coat = 0.56; coatRough = 0.12; f0Scalar = 0.046;
      epimysSheen = 0.24; epimysCol = vec3(1.00, 0.95, 0.92);
      sssTint = vec3(0.96, 0.54, 0.46);
    } else if (vMat > 171.5) {
      // 172 ReproductiveUterusProstate (~40 HU): silk-smooth glistening serosal myometrium / prostatic pseudocapsule (ZERO mud-crack tiles!)
      float mott = smoothstep(0.16, 0.86, nCnsMac * 0.48 + nCnsMid * 0.36 + nCnsFin * 0.16);
      float fasc = smoothstep(0.22, 0.82, noise3(vRestPos * 680.0 + vec3(nCnsMac * 3.5)));
      float capB = pow(clamp(nCnsMid * 0.60 + nCnsFin * 0.40, 0.0, 1.0), 3.6);
      baseCol = mix(vec3(0.49, 0.21, 0.23), vec3(0.74, 0.41, 0.41), mott * 0.72 + fasc * 0.28);
      baseCol = mix(baseCol, vec3(0.38, 0.12, 0.16), capB * 0.22);
      n = normalize(n + vec3((nCnsMid - 0.5) * 0.036 * uRelief, (fasc - 0.5) * 0.032 * uRelief, (nCnsFin - 0.5) * 0.024 * uRelief));
      rough = mix(0.34, 0.21, mott); sss = 0.70; coat = 0.52; coatRough = 0.125; f0Scalar = 0.046;
      epimysSheen = 0.22; epimysCol = vec3(0.97, 0.80, 0.81);
      sssTint = vec3(0.96, 0.29, 0.26);
    } else if (vMat > 170.5) {
      // 171 EndocrineThymus (+10 -> -55 HU): pinkish-peach lymphoid thymus -> golden adipose involution w/ uAgeMorph!
      float lob = smoothstep(0.22, 0.78, nCnsMid * 0.65 + nCnsFin * 0.35);
      vec3 youngCol = mix(vec3(0.68, 0.45, 0.41), vec3(0.84, 0.65, 0.56), lob);
      vec3 agedFat  = mix(vec3(0.76, 0.58, 0.24), vec3(0.91, 0.78, 0.40), lob);
      baseCol = mix(youngCol, agedFat, clamp(ageOss * 0.92, 0.0, 0.92));
      n = normalize(n + vec3((nCnsMid - 0.5) * 0.05 * uRelief, (nCnsFin - 0.5) * 0.04 * uRelief, 0.0));
      rough = mix(0.30, 0.20, lob); sss = 0.68; coat = 0.50; coatRough = 0.13; f0Scalar = 0.045;
      epimysSheen = 0.16; epimysCol = vec3(0.96, 0.86, 0.72);
      sssTint = mix(vec3(0.96, 0.46, 0.38), vec3(0.98, 0.74, 0.26), ageOss);
    } else if (vMat > 169.5) {
      // 170 EndocrineThyroid (+85 HU): vascular iodine-rich reddish-plum finely lobulated thyroid parenchyma
      float lob = smoothstep(0.18, 0.82, nCnsMid * 0.60 + nCnsFin * 0.40);
      float cap = smoothstep(0.74, 0.92, nCnsMac * 0.55 + nCnsMid * 0.45);
      baseCol = mix(vec3(0.42, 0.11, 0.13), vec3(0.66, 0.23, 0.24), lob);
      baseCol = mix(baseCol, vec3(0.54, 0.10, 0.12), cap * 0.32);
      n = normalize(n + vec3((nCnsMid - 0.5) * 0.055 * uRelief, (nCnsFin - 0.5) * 0.045 * uRelief, 0.0));
      rough = mix(0.24, 0.14, lob); sss = 0.66; coat = 0.68; coatRough = 0.09; f0Scalar = 0.048;
      epimysSheen = 0.20; epimysCol = vec3(0.96, 0.72, 0.74);
      sssTint = vec3(0.98, 0.24, 0.20);
    } else if (vMat > 168.5) {
      // 169 HeartEndocardiumWall (~46 HU): beveled thick myocardial cut rim + glistening trabeculae carneae ridges!
      float trab = 0.5 + 0.5 * sin(vRestPos.x * 480.0 + vRestPos.y * 340.0 + nCnsMac * 6.0)
                       * cos(vRestPos.y * 420.0 - vRestPos.z * 360.0 + nCnsMid * 3.5);
      float mott = smoothstep(0.14, 0.86, trab * 0.58 + nCnsMid * 0.42);
      baseCol = mix(vec3(0.30, 0.048, 0.055), vec3(0.62, 0.175, 0.170), mott);
      n = normalize(n + vec3(0.0, (trab - 0.5) * 0.055 * uRelief, 0.0));
      rough = mix(0.26, 0.14, mott); sss = 0.68; coat = 0.66; coatRough = 0.095; f0Scalar = 0.048;
      epimysSheen = 0.20; epimysCol = vec3(0.96, 0.72, 0.74);
      sssTint = vec3(0.98, 0.22, 0.18);
    } else if (vMat > 167.5) {
      // 168 LiverCutParenchyma (~58 HU): rich mahogany classic hexagonal lobular ("nutmeg") cut hepatic parenchyma!
      float lobA = abs(sin(vRestPos.x * 520.0 + nCnsMac * 5.0) * cos(vRestPos.y * 520.0 + nCnsMid * 3.2));
      float lobB = smoothstep(0.18, 0.78, nCnsFin * 0.55 + lobA * 0.45);
      float portalDot = smoothstep(0.76, 0.92, nCnsMid * 0.6 + nCnsFin * 0.4);
      vec3 sinCol = mix(vec3(0.17, 0.030, 0.025), vec3(0.38, 0.085, 0.068), lobB);
      baseCol = mix(sinCol, vec3(0.56, 0.30, 0.24), portalDot * 0.36);
      rough = mix(0.24, 0.13, lobB); sss = 0.58; coat = 0.68; coatRough = 0.09; f0Scalar = 0.048;
      epimysSheen = 0.16; epimysCol = vec3(0.90, 0.62, 0.60);
      sssTint = vec3(0.92, 0.18, 0.14);
    } else if (vMat > 166.5) {
      // 167 LungCutParenchyma (~-760 HU): spongy porous alveolar honeycombing cut lung face w/ septal micro-vessels!
      float alv1 = smoothstep(0.22, 0.74, nCnsFin * 0.56 + (0.5 + 0.5 * sin(vRestPos.x * 680.0 + nCnsMid * 5.0) * sin(vRestPos.y * 680.0 - nCnsMac * 4.0)) * 0.44);
      float alvPore = 1.0 - smoothstep(0.18, 0.46, nCnsFin);
      float anthrac = smoothstep(0.68, 0.88, nCnsMac * 0.55 + nCnsMid * 0.45) * (0.20 + 0.55 * ageOss);
      vec3 septCol = mix(vec3(0.78, 0.46, 0.48), vec3(0.92, 0.66, 0.66), alv1);
      vec3 poreCol = vec3(0.24, 0.075, 0.095);
      baseCol = mix(septCol, poreCol, alvPore * 0.64);
      baseCol = mix(baseCol, vec3(0.16, 0.16, 0.20), anthrac * 0.42);
      n = normalize(n + vec3((nCnsFin - 0.5) * 0.07 * uRelief, (nCnsMid - 0.5) * 0.07 * uRelief, 0.0));
      rough = mix(0.32, 0.64, alvPore); sss = 0.64; coat = mix(0.42, 0.14, alvPore); coatRough = 0.16; f0Scalar = 0.045;
      epimysSheen = 0.14; epimysCol = vec3(0.96, 0.82, 0.84);
      sssTint = vec3(0.98, 0.36, 0.34);
    } else if (vMat > 165.5) {
      // 166 MeningesDura (~38 HU): fibrous pearlescent silvery-ivory tentorium cerebelli, falx & dura mater
      float weave = 0.5 + 0.25 * (sin(vRestPos.x * 360.0 + vRestPos.z * 320.0 + nCnsMac * 3.0) +
                                  sin(vRestPos.x * 320.0 - vRestPos.z * 360.0 + nCnsMac * 3.0));
      baseCol = mix(vec3(0.74, 0.72, 0.69), vec3(0.90, 0.88, 0.85), weave * 0.52 + nCnsMid * 0.48);
      rough = mix(0.32, 0.20, weave); sss = 0.46; coat = 0.46; coatRough = 0.14; f0Scalar = 0.045;
      epimysSheen = 0.22; epimysCol = vec3(0.96, 0.96, 0.98);
      sssTint = vec3(0.92, 0.82, 0.74);
    } else if (vMat > 164.5) {
      // 165 ChoroidPlexus, Pituitary & Pineal (~42 HU): velvety vascular crimson-coral frond tissue
      float frond = smoothstep(0.18, 0.86, nCnsMid * 0.58 + nCnsFin * 0.42);
      baseCol = mix(vec3(0.46, 0.095, 0.125), vec3(0.82, 0.255, 0.275), frond);
      rough = mix(0.26, 0.14, frond); sss = 0.72; coat = 0.62; coatRough = 0.10; f0Scalar = 0.047;
      epimysSheen = 0.18; epimysCol = vec3(0.98, 0.74, 0.76);
      sssTint = vec3(0.99, 0.24, 0.22);
    } else if (vMat > 163.5) {
      // 164 VentricularCsf (~8 HU): crystalline translucent aqua-cerulean CSF ventricular cast
      float fres = pow(1.0 - max(0.0, dot(n, v)), 2.2);
      baseCol = mix(vec3(0.24, 0.58, 0.78), vec3(0.62, 0.86, 0.96), clamp(fres * 0.62 + nCnsMac * 0.38, 0.0, 1.0));
      rough = mix(0.12, 0.06, fres); sss = 0.80; coat = 0.82; coatRough = 0.06; f0Scalar = 0.052;
      epimysSheen = 0.22; epimysCol = vec3(0.84, 0.96, 1.00);
      sssTint = vec3(0.42, 0.82, 1.00);
    } else if (vMat > 162.5) {
      // 163 BrainstemSpinalCord (~32 HU): pearlescent warm cream-ivory midbrain, pons, medulla & spinal cord
      float trFib = 0.5 + 0.5 * sin(vRestPos.y * 540.0 + nCnsMac * 2.8);
      float mott = smoothstep(0.16, 0.86, nCnsMac * 0.55 + trFib * 0.45);
      baseCol = mix(vec3(0.76, 0.68, 0.61), vec3(0.93, 0.86, 0.79), mott);
      rough = mix(0.26, 0.16, mott); sss = 0.66; coat = 0.56; coatRough = 0.11; f0Scalar = 0.046;
      epimysSheen = 0.16; epimysCol = vec3(0.98, 0.94, 0.90);
      sssTint = vec3(0.98, 0.72, 0.56);
    } else if (vMat > 161.5) {
      // 162 CerebellumFolia (~36 HU): finely horizontally foliated rosy-tan cerebellar cortex!
      float folia = 0.5 + 0.5 * sin(vRestPos.y * 1380.0 + vRestPos.z * 260.0 + nCnsMac * 5.2);
      float folia2 = 0.5 + 0.5 * sin(vRestPos.y * 2760.0 + nCnsMid * 3.4);
      float groove = smoothstep(0.15, 0.88, folia * 0.72 + folia2 * 0.28);
      vec3 fCrown = mix(vec3(0.76, 0.54, 0.48), vec3(0.88, 0.67, 0.60), nCnsMac);
      vec3 fSulc  = vec3(0.42, 0.21, 0.20);
      baseCol = mix(fSulc, fCrown, 0.34 + 0.66 * groove);
      n = normalize(n + vec3(0.0, (folia - 0.5) * 0.085 * uRelief, 0.0));
      rough = mix(0.32, 0.17, groove); sss = 0.68; coat = 0.58; coatRough = 0.11; f0Scalar = 0.046;
      epimysSheen = 0.16; epimysCol = vec3(0.96, 0.84, 0.82);
      sssTint = vec3(0.98, 0.46, 0.38);
    } else if (vMat > 160.5) {
      // 161 DeepGrayNuclei (~37 HU): warm rosy-taupe thalamus, caudate, putamen, globus pallidus & limbic
      float mott = smoothstep(0.16, 0.86, nCnsMac * 0.56 + nCnsMid * 0.44);
      baseCol = mix(vec3(0.58, 0.37, 0.36), vec3(0.80, 0.58, 0.55), mott);
      rough = mix(0.28, 0.17, mott); sss = 0.66; coat = 0.56; coatRough = 0.11; f0Scalar = 0.046;
      epimysSheen = 0.15; epimysCol = vec3(0.96, 0.84, 0.84);
      sssTint = vec3(0.98, 0.44, 0.38);
    } else if (vMat > 159.5) {
      // 160 CerebralWhiteMatter (~30 HU): luminous pearly-ivory corpus callosum, internal capsule & arbor vitae
      float tract = 0.5 + 0.5 * sin(vRestPos.x * 620.0 + vRestPos.z * 280.0 + nCnsMac * 3.0);
      baseCol = mix(vec3(0.84, 0.79, 0.73), vec3(0.96, 0.93, 0.88), tract * 0.42 + nCnsMid * 0.58);
      rough = mix(0.24, 0.14, tract); sss = 0.62; coat = 0.58; coatRough = 0.10; f0Scalar = 0.046;
      epimysSheen = 0.18; epimysCol = vec3(1.00, 0.97, 0.94);
      sssTint = vec3(0.99, 0.82, 0.68);
    } else {
      // 159 CerebralCortex (~36 HU): warm living coral-ivory cortical gyri w/ deep crimson-plum sulcal pial micro-vessels!
      float sulc = 1.0 - smoothstep(0.36, 0.84, bakedAo);
      float piaV = smoothstep(0.66, 0.88, nCnsMid) * (0.30 + 0.70 * sulc);
      vec3 gyrCol = mix(vec3(0.83, 0.61, 0.56), vec3(0.93, 0.75, 0.68), smoothstep(0.18, 0.84, nCnsMac * 0.62 + nCnsFin * 0.38));
      vec3 sulcCol = vec3(0.48, 0.17, 0.19);
      baseCol = mix(gyrCol, sulcCol, sulc * 0.54);
      baseCol = mix(baseCol, vec3(0.58, 0.11, 0.14), piaV * 0.46);
      rough = mix(0.33, 0.20, 1.0 - sulc * 0.35); sss = 0.74; coat = 0.44; coatRough = 0.155; f0Scalar = 0.045;
      epimysSheen = 0.16; epimysCol = vec3(0.98, 0.88, 0.86);
      sssTint = vec3(0.99, 0.42, 0.34);
    }
  } else if (vMat > 143.5) {
    // Shared multi-scale 3D tissue noise for Phase 4.4 GI & Phase 4.5 Renal/Urinary (keeps Mesa NIR compact & fast!)
    float nVisMac = fbm3(vRestPos * 40.0 + vec3(2.9, 5.1, 1.8));
    float nVisMid = fbm3(vRestPos * 195.0 + vec3(4.1, 1.7, 6.3));
    float nVisFin = noise3(vRestPos * 420.0);
    if (vMat > 151.5) {
      // Phase 4.5 Renal, Urinary & Adrenal System (152..158)
      if (vMat > 157.5) {
        // Phase 4.5 Dimorphic Muscular Urethra Mucosa (~32 HU): soft moist coral-rose urethral conduit
        float mott = smoothstep(0.18, 0.84, nVisMac * 0.58 + nVisMid * 0.42);
        baseCol = mix(vec3(0.56, 0.24, 0.26), vec3(0.80, 0.44, 0.44), mott);
        rough = mix(0.28, 0.18, mott); sss = 0.68; coat = 0.54; coatRough = 0.12; f0Scalar = 0.046;
        epimysSheen = 0.15; epimysCol = vec3(0.96, 0.78, 0.78);
        sssTint = vec3(0.98, 0.30, 0.26);
      } else if (vMat > 156.5) {
        // Phase 4.5 Urinary Bladder Detrusor Wall (~20 HU): smooth rosy-apricot muscular bladder dome w/ subtle detrusor weave
        float weave = 0.5 + 0.25 * (sin(vRestPos.x * 280.0 + vRestPos.y * 220.0 + nVisMac * 3.0) +
                                    sin(vRestPos.x * 240.0 - vRestPos.y * 260.0 + nVisMac * 3.0));
        float vasc = smoothstep(0.70, 0.88, nVisMid);
        float mott = smoothstep(0.16, 0.86, nVisMac * 0.55 + weave * 0.45);
        vec3 bCol = mix(vec3(0.68, 0.38, 0.34), vec3(0.90, 0.60, 0.52), mott);
        baseCol = mix(bCol, vec3(0.58, 0.18, 0.19), vasc * 0.24);
        rough = mix(0.26, 0.15, mott); sss = 0.72; coat = 0.58; coatRough = 0.10; f0Scalar = 0.047;
        epimysSheen = 0.16; epimysCol = vec3(0.98, 0.84, 0.80);
        sssTint = vec3(0.99, 0.40, 0.30);
      } else if (vMat > 155.5) {
        // Phase 4.5 Suprarenal Adrenal Gland (~22 HU): unmistakable saffron/ochre-gold lipid-dense adrenal cortex
        float lob = smoothstep(0.22, 0.82, nVisMid * 0.62 + nVisFin * 0.38);
        float cleft = 1.0 - smoothstep(0.14, 0.36, nVisMid);
        vec3 aCol = mix(vec3(0.76, 0.54, 0.14), vec3(0.96, 0.78, 0.30), nVisMac * 0.55 + lob * 0.45);
        baseCol = mix(aCol, vec3(0.58, 0.36, 0.10), cleft * 0.24);
        rough = mix(0.32, 0.20, lob); sss = 0.66; coat = 0.48; coatRough = 0.13; f0Scalar = 0.046;
        epimysSheen = 0.14; epimysCol = vec3(0.98, 0.90, 0.66);
        sssTint = vec3(1.00, 0.72, 0.22);
      } else if (vMat > 154.5) {
        // Phase 4.5 Renal Calyces, Renal Pelvis & Ureters (~30 HU): pearlescent cream-ivory smooth muscular urinary conduit
        float mott = smoothstep(0.18, 0.84, nVisMac * 0.55 + nVisMid * 0.45);
        baseCol = mix(vec3(0.78, 0.72, 0.61), vec3(0.94, 0.89, 0.78), mott);
        rough = mix(0.30, 0.18, mott); sss = 0.64; coat = 0.48; coatRough = 0.13; f0Scalar = 0.046;
        epimysSheen = 0.16; epimysCol = vec3(0.98, 0.94, 0.88);
        sssTint = vec3(0.98, 0.78, 0.56);
      } else if (vMat > 153.5) {
        // Phase 4.5 Renal Medullary Pyramids of Malpighi (~42 HU): deep dusky striated crimson-plum collecting-duct pyramids!
        float radStr = 0.5 + 0.5 * sin(atan(vRestPos.y - 0.18, max(0.004, abs(vRestPos.x) - 0.025)) * 140.0 + nVisMid * 3.0);
        float mott = smoothstep(0.14, 0.86, radStr * 0.58 + nVisFin * 0.42);
        baseCol = mix(vec3(0.24, 0.038, 0.055), vec3(0.50, 0.105, 0.135), mott);
        rough = mix(0.28, 0.17, mott); sss = 0.62; coat = 0.54; coatRough = 0.11; f0Scalar = 0.048;
        epimysSheen = 0.16; epimysCol = vec3(0.90, 0.68, 0.72);
        sssTint = vec3(0.94, 0.18, 0.20);
      } else if (vMat > 152.5) {
        // Phase 4.5 Renal Cortex & Columns of Bertin (~45 HU): warm granular reddish-tan glomerular cortex
        float mott = smoothstep(0.16, 0.86, nVisFin * 0.54 + nVisMac * 0.46);
        baseCol = mix(vec3(0.56, 0.24, 0.19), vec3(0.78, 0.42, 0.33), mott);
        rough = mix(0.34, 0.22, mott); sss = 0.66; coat = 0.46; coatRough = 0.14; f0Scalar = 0.046;
        epimysSheen = 0.14; epimysCol = vec3(0.95, 0.78, 0.72);
        sssTint = vec3(0.96, 0.32, 0.22);
      } else {
        // Phase 4.5 Renal Fibrous Capsule (~48 HU): glossy reddish-mahogany/russet glistening kidney capsule
        float mott = smoothstep(0.16, 0.86, nVisMac * 0.60 + nVisMid * 0.40);
        baseCol = mix(vec3(0.32, 0.088, 0.078), vec3(0.54, 0.175, 0.145), mott);
        rough = mix(0.24, 0.14, mott); sss = 0.62; coat = 0.64; coatRough = 0.10; f0Scalar = 0.048;
        epimysSheen = 0.16; epimysCol = vec3(0.92, 0.72, 0.70);
        sssTint = vec3(0.94, 0.22, 0.18);
      }
    } else {
      // Phase 4.4 Gastrointestinal Tract (144..151)
      if (vMat > 150.5) {
        // Phase 4.4 Internal Gastric & Duodenal Rugae Mucosa (~40 HU): deep velvet-crimson moist corrugated folds
        float mott = smoothstep(0.16, 0.86, nVisMac * 0.56 + nVisMid * 0.44);
        baseCol = mix(vec3(0.32, 0.042, 0.058), vec3(0.64, 0.145, 0.165), mott);
        rough = mix(0.22, 0.12, mott); sss = 0.70; coat = 0.68; coatRough = 0.09; f0Scalar = 0.048;
        epimysSheen = 0.18; epimysCol = vec3(0.96, 0.68, 0.72);
        sssTint = vec3(0.98, 0.18, 0.18);
      } else if (vMat > 149.5) {
        // Phase 4.4 Mesentery & Transverse Mesocolon Adipose (~-75 HU): golden-amber lobular visceral fat w/ peritoneal glaze
        float dome = smoothstep(0.20, 0.82, nVisMid * 0.62 + nVisFin * 0.38);
        float cleft = 1.0 - smoothstep(0.14, 0.36, nVisMid);
        vec3 fatCol = mix(vec3(0.84, 0.66, 0.28), vec3(0.96, 0.82, 0.46), nVisMac * 0.55 + dome * 0.45);
        baseCol = mix(fatCol, vec3(0.70, 0.48, 0.28), cleft * 0.22);
        rough = mix(0.36, 0.20, dome); sss = 0.72; coat = 0.48; coatRough = 0.13; f0Scalar = 0.045;
        sssTint = vec3(1.00, 0.76, 0.28);
      } else if (vMat > 148.5) {
        // Phase 4.4 Taeniae Coli (Libera, Mesocolica, Omentalis, ~45 HU): pearlescent ivory-blush longitudinal smooth-muscle band
        baseCol = mix(vec3(0.79, 0.73, 0.69), vec3(0.94, 0.89, 0.84), nVisMid);
        rough = mix(0.32, 0.20, nVisMid); sss = 0.62; coat = 0.44; coatRough = 0.15; f0Scalar = 0.046;
        epimysSheen = 0.18; epimysCol = vec3(0.96, 0.92, 0.90);
        sssTint = vec3(0.98, 0.72, 0.62);
      } else if (vMat > 147.5) {
        // Phase 4.4 Presacral Rectum Muscularis (~36 HU): deeper dusky rose-plum smooth visceral wall
        float mott = smoothstep(0.18, 0.84, nVisMac * 0.60 + nVisMid * 0.40);
        baseCol = mix(vec3(0.46, 0.20, 0.21), vec3(0.68, 0.34, 0.33), mott);
        rough = mix(0.30, 0.19, mott); sss = 0.66; coat = 0.52; coatRough = 0.12; f0Scalar = 0.046;
        epimysSheen = 0.14; epimysCol = vec3(0.94, 0.74, 0.74);
        sssTint = vec3(0.96, 0.26, 0.22);
      } else if (vMat > 146.5) {
        // Phase 4.4 Haustrated Colon, Cecum & Vermiform Appendix (~15 HU): distinctive cool dusty rose-tan serosa
        float mott = smoothstep(0.16, 0.85, nVisMac * 0.60 + nVisMid * 0.40);
        baseCol = mix(vec3(0.58, 0.38, 0.35), vec3(0.80, 0.60, 0.54), mott);
        rough = mix(0.32, 0.19, mott); sss = 0.68; coat = 0.52; coatRough = 0.12; f0Scalar = 0.046;
        epimysSheen = 0.15; epimysCol = vec3(0.96, 0.84, 0.80);
        sssTint = vec3(0.98, 0.44, 0.34);
      } else if (vMat > 145.5) {
        // Phase 4.4 Small Intestine (Duodenum, Jejunum & Ileum, ~25 HU): warm vascular coral-pink serosal coils w/ subtle plicae ripple
        float plic = 0.5 + 0.5 * sin((vRestPos.x * 260.0 + vRestPos.y * 310.0) + nVisMac * 4.5);
        float mott = smoothstep(0.16, 0.86, nVisMac * 0.50 + nVisMid * 0.32 + plic * 0.18);
        baseCol = mix(vec3(0.64, 0.31, 0.29), vec3(0.88, 0.54, 0.49), mott);
        rough = mix(0.28, 0.16, mott); sss = 0.72; coat = 0.56; coatRough = 0.11; f0Scalar = 0.046;
        epimysSheen = 0.16; epimysCol = vec3(0.98, 0.82, 0.80);
        sssTint = vec3(0.99, 0.34, 0.26);
      } else if (vMat > 144.5) {
        // Phase 4.4 Stomach Serosa & Muscularis (~32 HU): rich rosy-salmon visceral wall w/ subserosal vascular mottling & wet glaze
        float vasc = smoothstep(0.68, 0.86, nVisMid);
        float mott = smoothstep(0.16, 0.86, nVisMac * 0.58 + nVisMid * 0.42);
        vec3 stCol = mix(vec3(0.62, 0.26, 0.24), vec3(0.87, 0.48, 0.43), mott);
        baseCol = mix(stCol, vec3(0.54, 0.14, 0.16), vasc * 0.28);
        rough = mix(0.26, 0.15, mott); sss = 0.72; coat = 0.58; coatRough = 0.10; f0Scalar = 0.047;
        epimysSheen = 0.16; epimysCol = vec3(0.98, 0.80, 0.78);
        sssTint = vec3(0.98, 0.30, 0.22);
      } else {
        // Phase 4.4 Esophagus Longitudinal Muscularis (~38 HU): warm terracotta-coral vertical muscular tube
        baseCol = mix(vec3(0.56, 0.22, 0.21), vec3(0.80, 0.42, 0.38), nVisMid * 0.55 + nVisMac * 0.45);
        rough = mix(0.34, 0.22, nVisMid); sss = 0.68; coat = 0.44; coatRough = 0.14; f0Scalar = 0.046;
        epimysSheen = 0.15; epimysCol = vec3(0.96, 0.76, 0.74);
        sssTint = vec3(0.98, 0.28, 0.22);
      }
    }
  } else if (vMat > 135.5) {
    // Phase 4.3 Hepatobiliary, Pancreas & Spleen (136..143)
    if (vMat > 142.5) {
    // Phase 4.3 Spleen Parenchyma & Fibrous Capsule (~52 HU): deep royal plum-burgundy glossy glistening visceral organ
    float mac = fbm3(vRestPos * 42.0 + vec3(4.1, 2.7, 6.3));
    float mic = fbm3(vRestPos * 260.0);
    float mott = smoothstep(0.18, 0.84, mac * 0.58 + mic * 0.42);
    baseCol = mix(vec3(0.22, 0.036, 0.072), vec3(0.42, 0.088, 0.145), mott);
    rough = mix(0.26, 0.16, mott); sss = 0.62; coat = 0.60; coatRough = 0.11; f0Scalar = 0.048;
    epimysSheen = 0.16; epimysCol = vec3(0.84, 0.66, 0.74);
    sssTint = vec3(0.92, 0.16, 0.24);
  } else if (vMat > 141.5) {
    // Phase 4.3 Main Pancreatic Duct of Wirsung & Santorini (~30 HU): luminous pale ivory-cream ductal wall
    float fib = fbm3(vRestPos * 240.0);
    baseCol = mix(vec3(0.80, 0.76, 0.64), vec3(0.95, 0.92, 0.82), fib);
    rough = mix(0.32, 0.22, fib); sss = 0.60; coat = 0.40; coatRough = 0.16;
    sssTint = vec3(0.98, 0.86, 0.58);
  } else if (vMat > 140.5) {
    // Phase 4.3 Retroperitoneal Pancreas Parenchyma (~45 HU): warm golden-tan lobulated exocrine acinar clusters!
    vec3 wP = vec3(fbm3(vRestPos * 55.0 + vec3(2.1, 6.4, 3.7)),
                   fbm3(vRestPos * 55.0 + vec3(7.9, 1.5, 4.2)),
                   fbm3(vRestPos * 55.0 + vec3(3.3, 8.2, 1.9))) - 0.5;
    vec3 pAc = vRestPos * 165.0 + wP * 0.95;
    float vAc = voronoiEdge3(pAc);
    float cleft = 1.0 - smoothstep(0.02, 0.19, vAc);
    float dome = smoothstep(0.0, 0.36, vAc);
    float eP = 0.0008;
    vec3 gAc = vec3(
      voronoiEdge3((vRestPos + vec3(eP, 0.0, 0.0)) * 165.0 + wP * 0.95) - vAc,
      voronoiEdge3((vRestPos + vec3(0.0, eP, 0.0)) * 165.0 + wP * 0.95) - vAc,
      voronoiEdge3((vRestPos + vec3(0.0, 0.0, eP)) * 165.0 + wP * 0.95) - vAc
    );
    n = normalize(n - (gAc - n * dot(gAc, n)) * (0.28 * uRelief));
    float mac = fbm3(vRestPos * 38.0);
    vec3 acTop = mix(vec3(0.84, 0.64, 0.44), vec3(0.94, 0.78, 0.56), mac * 0.6 + dome * 0.4);
    vec3 acCleft = vec3(0.56, 0.34, 0.24);
    baseCol = mix(acTop, acCleft, cleft * 0.56);
    rough = mix(0.46, 0.28, dome); sss = 0.66; coat = 0.34 * (1.0 - cleft * 0.35); coatRough = 0.18;
    sssTint = vec3(0.98, 0.66, 0.34);
  } else if (vMat > 139.5) {
    // Phase 4.3 Hepatic Portal Venous System (~42 HU): distinctive royal plum-indigo / violet-blue venous tree
    float mac = fbm3(vRestPos * 64.0 + vec3(1.4, 5.2, 3.8));
    baseCol = mix(vec3(0.24, 0.14, 0.46), vec3(0.40, 0.25, 0.64), mac);
    rough = mix(0.30, 0.20, mac); sss = 0.46; coat = 0.50; coatRough = 0.14; f0Scalar = 0.044;
    sssTint = vec3(0.56, 0.30, 0.88);
  } else if (vMat > 138.5) {
    // Phase 4.3 Extra- & Intrahepatic Biliary Tree (~28 HU): translucent warm amber-olive bile ducts
    float mac = fbm3(vRestPos * 120.0);
    baseCol = mix(vec3(0.32, 0.46, 0.16), vec3(0.58, 0.66, 0.24), mac);
    rough = mix(0.30, 0.19, mac); sss = 0.64; coat = 0.48; coatRough = 0.14;
    sssTint = vec3(0.76, 0.88, 0.26);
  } else if (vMat > 137.5) {
    // Phase 4.3 Gallbladder Wall (~22 HU): rich olive-emerald fibromuscular pear-shaped sac w/ moist serosal glaze
    float mac = fbm3(vRestPos * 52.0 + vec3(2.9, 1.3, 5.4));
    float mic = fbm3(vRestPos * 230.0);
    float mott = smoothstep(0.18, 0.84, mac * 0.60 + mic * 0.40);
    baseCol = mix(vec3(0.10, 0.28, 0.14), vec3(0.24, 0.48, 0.24), mott);
    rough = mix(0.26, 0.15, mott); sss = 0.62; coat = 0.58; coatRough = 0.11; f0Scalar = 0.046;
    epimysSheen = 0.16; epimysCol = vec3(0.70, 0.86, 0.72);
    sssTint = vec3(0.34, 0.84, 0.36);
  } else if (vMat > 136.5) {
    // Phase 4.3 Hepatic Falciform Ligament & Ligamentum Teres (~30 HU): glistening pearlescent peritoneal fold
    float fib = fbm3(vRestPos * 180.0);
    baseCol = mix(vec3(0.80, 0.76, 0.72), vec3(0.95, 0.92, 0.88), fib);
    rough = mix(0.28, 0.18, fib); sss = 0.68; coat = 0.46; coatRough = 0.14;
    sssTint = vec3(0.98, 0.76, 0.68);
  } else if (vMat > 135.5) {
    // Phase 4.3 Liver Parenchyma & Glisson's Capsule (~60 HU): deep glossy mahogany-burgundy solid organ
    // with subtle micro-polygonal classic hepatic lobule reticulation & age-progressive steatosis modulation!
    float mac = fbm3(vRestPos * 28.0 + vec3(1.8, 4.3, 6.1));
    float mic = fbm3(vRestPos * 240.0);
    float lob = voronoiEdge3(vRestPos * 320.0);
    float lobSept = 1.0 - smoothstep(0.02, 0.14, lob);
    vec3 youngDark = vec3(0.24, 0.048, 0.042);
    vec3 youngLit  = vec3(0.45, 0.108, 0.088);
    // Subtle authentic elder steatotic/fibrotic warm bronze-brown shift (23y -> 85y)
    vec3 oldDark   = vec3(0.30, 0.095, 0.064);
    vec3 oldLit    = vec3(0.54, 0.195, 0.125);
    vec3 livCol = mix(mix(youngDark, oldDark, ageOss * 0.65),
                      mix(youngLit, oldLit, ageOss * 0.65),
                      smoothstep(0.16, 0.86, mac * 0.62 + mic * 0.38));
    baseCol = mix(livCol, livCol * 0.76 + vec3(0.04, 0.02, 0.02), lobSept * 0.24);
    rough = mix(0.24, 0.14, mac * 0.55 + mic * 0.45);
    sss = 0.58; coat = 0.64; coatRough = 0.10; f0Scalar = 0.048;
    epimysSheen = 0.16; epimysCol = vec3(0.88, 0.72, 0.72);
    sssTint = vec3(0.94, 0.18, 0.12);
    }
  } else if (vMat > 106.5) {
    // Phase 4.2 Respiratory System (107..135)
    if (vMat > 112.5) {
    // Phase 4.2 Parietal Pleura (~20 HU): gossamer glistening serous pleural membrane
    float ser = fbm3(vRestPos * 260.0);
    baseCol = mix(vec3(0.82, 0.78, 0.80), vec3(0.94, 0.91, 0.92), ser);
    rough = mix(0.28, 0.18, ser); sss = 0.70; coat = 0.48; coatRough = 0.14;
    sssTint = vec3(0.96, 0.74, 0.76);
  } else if (vMat > 111.5) {
    // Phase 4.2 Thoracic Diaphragm Trefoil Central Tendon (~70 HU): mother-of-pearl collagen aponeurosis
    vec3 fRaw = (dot(vFiberDir, vFiberDir) > 0.01) ? normalize(vFiberDir) : vec3(1.0, 0.0, 0.0);
    vec3 tProj = fRaw - n * dot(fRaw, n);
    vec3 tFib = (dot(tProj, tProj) > 1e-4) ? normalize(tProj) : normalize(vec3(1.0, 0.0, 0.0) - n * n.x);
    vec3 bFib = normalize(cross(n, tFib));
    anisoT = tFib; anisoB = bFib; anisoActive = 1.0;
    vec2 gT = evalFiberField(vRestPos, tFib, bFib, 0.044, 2400.0, 0.18);
    n = normalize(n + bFib * (gT.y * 0.055 * uRelief));
    baseCol = mix(vec3(0.78, 0.75, 0.70), vec3(0.95, 0.93, 0.88), smoothstep(0.14, 0.86, gT.x));
    rough = mix(0.32, 0.18, gT.x); anisoRoughT = 0.16; anisoRoughB = 0.44;
    sss = 0.56; coat = 0.34; coatRough = 0.18; f0Scalar = 0.050;
    epimysSheen = 0.20; epimysCol = vec3(0.96, 0.94, 0.96);
    sssTint = vec3(0.96, 0.80, 0.68);
  } else if (vMat > 110.5) {
    // Phase 4.2 Thoracic Diaphragm Muscular Dome & Feathered Trefoil Central Tendon MTJ (~50-70 HU)!
    vec3 fRaw = (dot(vFiberDir, vFiberDir) > 0.01) ? normalize(vFiberDir) : vec3(1.0, 0.0, 0.0);
    vec3 tProj = fRaw - n * dot(fRaw, n);
    vec3 tFib = (dot(tProj, tProj) > 1e-4) ? normalize(tProj) : normalize(vec3(1.0, 0.0, 0.0) - n * n.x);
    vec3 bFib = normalize(cross(n, tFib));
    anisoT = tFib; anisoB = bFib; anisoActive = 1.0;
    vec2 fm = evalFiberField(vRestPos, tFib, bFib, 0.048, 1950.0, 0.26);
    vec2 ff = evalFiberField(vRestPos + vec3(0.015, 0.011, 0.017), tFib, bFib, 0.022, 4200.0, 0.18);
    float h0 = pow(clamp(fm.x, 0.0, 1.0), 0.82) * 0.65 + ff.x * 0.35;
    float tendW = smoothstep(0.14, 0.88, vCartBlend + (fm.x - 0.5) * 0.42 + (ff.x - 0.5) * 0.14);
    n = normalize(n + bFib * ((fm.y * mix(0.20, 0.06, tendW) + ff.y * mix(0.09, 0.03, tendW)) * uRelief));
    vec3 musCol = mix(vec3(0.18, 0.024, 0.022), vec3(0.46, 0.088, 0.074), smoothstep(0.10, 0.85, h0));
    vec3 tenCol = mix(vec3(0.79, 0.76, 0.71), vec3(0.95, 0.93, 0.88), smoothstep(0.14, 0.86, h0));
    baseCol = mix(musCol, tenCol, tendW);
    baseCol = mix(baseCol, vec3(0.68, 0.36, 0.34), 4.0 * tendW * (1.0 - tendW) * 0.28);
    rough = mix(mix(0.46, 0.30, h0), mix(0.30, 0.18, h0), tendW);
    anisoRoughT = mix(mix(0.24, 0.16, h0), 0.15, tendW);
    anisoRoughB = mix(mix(0.60, 0.42, h0), 0.44, tendW);
    sss = mix(0.66, 0.56, tendW); coat = mix(mix(0.20, 0.30, h0), 0.34, tendW); coatRough = mix(0.22, 0.18, tendW); f0Scalar = 0.048;
    epimysSheen = mix(0.15, 0.20, tendW); epimysCol = mix(vec3(0.95, 0.76, 0.74), vec3(0.96, 0.94, 0.96), tendW);
    sssTint = mix(vec3(0.96, 0.15, 0.11), vec3(0.96, 0.80, 0.68), tendW);
  } else if (vMat > 109.5) {
    // Phase 4.2 Laryngeal Cartilages (Thyroid, Cricoid, Epiglottis, Arytenoids, ~95 HU): opalescent hyaline w/ adult ossification
    float cn = fbm3(vRestPos * 95.0);
    float oss = smoothstep(0.32, 0.82, ageOss * 0.92 + (cn - 0.5) * 0.35) * smoothstep(0.18, 0.88, ageOss);
    vec3 hyal = mix(vec3(0.73, 0.79, 0.84), vec3(0.88, 0.91, 0.93), cn);
    baseCol = mix(hyal, vec3(0.76, 0.68, 0.54), oss * 0.68);
    rough = mix(0.34, 0.46, oss); sss = mix(0.60, 0.38, oss); coat = mix(0.34, 0.18, oss); coatRough = 0.18;
    sssTint = mix(vec3(0.74, 0.88, 0.96), vec3(0.96, 0.58, 0.32), oss);
  } else if (vMat > 108.5) {
    // Phase 4.2 Bronchial Tree & Tracheal Annular Ligaments (~35 HU): warm rose-ivory fibrocartilaginous airway wall
    float fib = fbm3(vRestPos * 310.0);
    float ring = 0.5 + 0.5 * sin(vRestPos.y * 860.0 + fib * 3.0);
    baseCol = mix(vec3(0.70, 0.50, 0.48), vec3(0.88, 0.72, 0.67), fib * 0.62 + ring * 0.38);
    rough = mix(0.42, 0.28, fib); sss = 0.64; coat = 0.32; coatRough = 0.20;
    sssTint = vec3(0.98, 0.44, 0.36);
  } else if (vMat > 107.5) {
    // Phase 4.2 Tracheal C-Shaped Hyaline Cartilage Rings (~70 HU): pearlescent cool ivory-blue rings
    float cn = fbm3(vRestPos * 140.0);
    vec3 hyal = mix(vec3(0.76, 0.81, 0.85), vec3(0.91, 0.93, 0.94), cn);
    baseCol = mix(hyal, vec3(0.84, 0.80, 0.70), ageOss * 0.38);
    rough = mix(0.34, 0.24, cn); sss = 0.58; coat = 0.34; coatRough = 0.18;
    sssTint = vec3(0.76, 0.89, 0.96);
  } else if (vMat > 106.5) {
    // Phase 4.2 Aerated Lung Parenchyma & Visceral Pleura (~-780 HU):
    // Living spongy coral-rose lobules outlined by Voronoi polygonal secondary interlobular septa
    // + authentic adult age-progressive urban anthracotic lymphatic reticulation + moist visceral pleura sheen!
    float mac = fbm3(vRestPos * 26.0 + vec3(2.3, 5.7, 1.9));
    float spg = fbm3(vRestPos * 195.0);
    float fineSp = noise3(vRestPos * 620.0);
    // ~13 mm organic irregular polygonal secondary pulmonary lobules (27-cell Voronoi F2-F1 + smooth domain warp!)
    vec3 wLob = vec3(fbm3(vRestPos * 38.0 + vec3(1.7, 4.1, 2.9)),
                     fbm3(vRestPos * 38.0 + vec3(6.3, 1.2, 8.4)),
                     fbm3(vRestPos * 38.0 + vec3(3.9, 7.6, 5.2))) - 0.5;
    vec3 pLob = vRestPos * 74.0 + wLob * 1.15;
    float vEdge = voronoiEdge3(pLob);
    float septa = 1.0 - smoothstep(0.015, 0.135, vEdge);
    float lobDome = smoothstep(0.0, 0.32, vEdge);
    // Subtle velvety pillowy visceral pleura micro-relief (never cobbled!)
    float eS = 0.0014;
    vec3 lobGrad = vec3(
      voronoiEdge3((vRestPos + vec3(eS, 0.0, 0.0)) * 74.0 + wLob * 1.15) - vEdge,
      voronoiEdge3((vRestPos + vec3(0.0, eS, 0.0)) * 74.0 + wLob * 1.15) - vEdge,
      voronoiEdge3((vRestPos + vec3(0.0, 0.0, eS)) * 74.0 + wLob * 1.15) - vEdge
    );
    n = normalize(n - (lobGrad - n * dot(lobGrad, n)) * (0.10 * uRelief));
    // Youthful oxygenated spongy coral-rose (23y) -> slightly muted dusty mauve + anthracotic septa (85y)!
    vec3 youngDark = vec3(0.62, 0.27, 0.29);
    vec3 youngLit  = vec3(0.86, 0.50, 0.50);
    vec3 oldDark   = vec3(0.40, 0.22, 0.25);
    vec3 oldLit    = vec3(0.66, 0.41, 0.42);
    vec3 lungCol = mix(mix(youngDark, oldDark, ageOss), mix(youngLit, oldLit, ageOss),
                       smoothstep(0.16, 0.86, mac * 0.52 + spg * 0.32 + fineSp * 0.16) * (0.82 + 0.18 * lobDome));
    // Interlobular septa: delicate dusky rose-violet in youth -> authentic charcoal-slate anthracosis with age!
    float anthAmp = mix(0.14, 0.58, ageOss) * (0.45 + 0.55 * smoothstep(0.28, 0.80, mac));
    vec3 septCol = mix(vec3(0.46, 0.25, 0.30), vec3(0.16, 0.17, 0.21), clamp(ageOss * 1.15 + 0.18, 0.0, 1.0));
    baseCol = mix(lungCol, septCol, septa * (0.26 + 0.44 * anthAmp));
    // Subtle dark anthracotic carbon specks clustered at septal triple junctions
    float speck = smoothstep(0.72, 0.92, fbm3(vRestPos * 165.0)) * septa * anthAmp;
    baseCol = mix(baseCol, vec3(0.10, 0.11, 0.14), speck * 0.58);
    rough = mix(0.40, 0.24, lobDome * 0.6 + spg * 0.4);
    sss = 0.74; coat = 0.44 * (1.0 - septa * 0.25); coatRough = 0.14; f0Scalar = 0.044;
    epimysSheen = 0.14; epimysCol = vec3(0.96, 0.82, 0.84);
    sssTint = vec3(0.98, 0.28, 0.26);
    }
  } else if (vMat > 99.5) {
    // Phase 4.1 Cardiac & Great Vessels (100..106)
    if (vMat > 105.5) {
    // Phase 4.1 Cardiac Conduction System (SA/AV nodes, Bundle of His & Purkinje fibers): luminous warm golden-ivory
    float fib = fbm3(vRestPos * 420.0);
    float pulse = 0.5 + 0.5 * sin(vRestPos.y * 920.0 + fib * 3.0);
    baseCol = mix(vec3(0.92, 0.78, 0.24), vec3(1.00, 0.94, 0.58), fib * 0.55 + pulse * 0.45);
    rough = 0.22; sss = 0.74; coat = 0.62; coatRough = 0.12; sssTint = vec3(1.00, 0.88, 0.34);
  } else if (vMat > 104.5) {
    // Phase 4.1 Fibrous & Serous Pericardial Sac (~36 HU): silky matte-satin pale ivory-blush fibrous collagen membrane
    float weave = fbm3(vRestPos * 340.0);
    float capil = smoothstep(0.66, 0.88, fbm3(vRestPos * 165.0));
    baseCol = mix(vec3(0.84, 0.76, 0.72), vec3(0.94, 0.88, 0.84), weave);
    baseCol = mix(baseCol, vec3(0.74, 0.42, 0.40), capil * 0.24);
    rough = mix(0.46, 0.34, weave); sss = 0.66; coat = 0.20; coatRough = 0.28; sssTint = vec3(0.98, 0.66, 0.58);
  } else if (vMat > 103.5) {
    // Phase 4.1 Cardiac Valve Leaflets, Semilunar Cusps & Chordae Tendineae (~58 HU): pearlescent fibrous endocardium
    float silk = fbm3(vRestPos * 520.0);
    baseCol = mix(vec3(0.84, 0.78, 0.74), vec3(0.96, 0.92, 0.88), silk);
    rough = mix(0.32, 0.22, silk); sss = 0.62; coat = 0.40; coatRough = 0.18; sssTint = vec3(0.98, 0.74, 0.66);
  } else if (vMat > 102.5) {
    // Phase 4.1 Pulmonary Trunk & Pulmonary Arteries (~40 HU, deoxygenated): satin dusky violet-slate arterial wall
    float ring = 0.5 + 0.5 * sin(vRestPos.y * 820.0 + fbm3(vRestPos * 220.0) * 3.2);
    float adv = fbm3(vRestPos * 310.0);
    baseCol = mix(vec3(0.24, 0.20, 0.44), vec3(0.38, 0.31, 0.62), adv * 0.65 + ring * 0.35);
    rough = mix(0.44, 0.32, adv); sss = 0.54; coat = 0.24; coatRough = 0.26; sssTint = vec3(0.46, 0.34, 0.76);
  } else if (vMat > 101.5) {
    // Phase 4.1 Systemic Veins, Venae Cavae & Coronary Sinus (~38 HU, deoxygenated): deep venous indigo-plum
    float adv = fbm3(vRestPos * 280.0);
    float fine = noise3(vRestPos * 680.0);
    baseCol = mix(vec3(0.13, 0.22, 0.46), vec3(0.24, 0.36, 0.64), adv * 0.65 + fine * 0.35);
    rough = mix(0.44, 0.32, adv); sss = 0.56; coat = 0.26; coatRough = 0.25; sssTint = vec3(0.30, 0.44, 0.78);
  } else if (vMat > 100.5) {
    // Phase 4.1 Systemic Arteries, Aorta, Pulmonary Veins & Coronary Arteries (~42 HU, oxygenated): arterial crimson-coral
    float ring = 0.5 + 0.5 * sin(vRestPos.y * 920.0 + fbm3(vRestPos * 240.0) * 3.0);
    float adv = fbm3(vRestPos * 320.0);
    baseCol = mix(vec3(0.56, 0.080, 0.080), vec3(0.82, 0.17, 0.14), adv * 0.62 + ring * 0.38);
    rough = mix(0.42, 0.30, adv); sss = 0.64; coat = 0.28; coatRough = 0.24; sssTint = vec3(0.99, 0.24, 0.18);
  } else if (vMat > 99.5) {
    // Phase 4.1 Cardiac Myocardium (~45 HU): helical striated cardiac myofibers + moist epicardial satin sheen
    vec3 refAxis = normalize(vec3(0.52, -0.68, 0.51));
    vec3 tFib = normalize(refAxis - n * dot(refAxis, n));
    vec3 bFib = normalize(cross(n, tFib));
    float uL = dot(vRestPos, tFib), uC = dot(vRestPos, bFib), uN = dot(vRestPos, n);
    float fasc = fbm3(vec3(uC * 540.0, uL * 82.0, uN * 160.0)) * 0.58 +
                 noise3(vec3(uC * 1280.0, uL * 145.0, uN * 280.0)) * 0.42;
    float epicard = fbm3(vRestPos * 140.0);
    baseCol = mix(vec3(0.36, 0.078, 0.074), vec3(0.60, 0.160, 0.142), fasc);
    float sulcus = smoothstep(0.76, 0.42, bakedAo);
    baseCol = mix(baseCol, vec3(0.76, 0.60, 0.36), sulcus * 0.18 * epicard);
    float dF = noise3(vec3((uC + 0.0005) * 1280.0, uL * 145.0, uN * 280.0)) - fasc;
    n = normalize(n + bFib * (dF * 0.036 * uRelief));
    rough = mix(0.46, 0.33, fasc); sss = 0.68; coat = 0.24; coatRough = 0.26; sssTint = vec3(0.96, 0.16, 0.12);
    }
  } else if (vMat > 46.5) {
    // Phase 3.4 CENSORED-Edition Technical Athletic Modesty Apparel: fine micro-ribbed charcoal jersey fabric
    float rib = 0.5 + 0.5 * sin(vRestPos.x * 2600.0 + noise3(vRestPos * 180.0) * 1.4)
                    * sin(vRestPos.y * 2600.0);
    float weave = fbm3(vRestPos * 520.0);
    baseCol = mix(vec3(0.11, 0.13, 0.17), vec3(0.19, 0.22, 0.28), weave * 0.65 + rib * 0.35);
    rough = mix(0.84, 0.68, rib); sss = 0.04; coat = 0.04; coatRough = 0.50; f0Scalar = 0.025;
  } else if (vMat > 45.5) {
    // Phase 3.5 Myelinated Peripheral Nerve Trunk / Plexus (~32 HU): glistening champagne-gold Schwann fascicles
    float stria = 0.5 + 0.5 * sin((vRestPos.x * 1950.0 + vRestPos.z * 1950.0) + fbm3(vRestPos * 240.0) * 2.6);
    float fib = fbm3(vec3(vRestPos.x * 480.0, vRestPos.y * 120.0, vRestPos.z * 480.0));
    baseCol = mix(vec3(0.76, 0.64, 0.24), vec3(0.96, 0.88, 0.52), fib * 0.52 + stria * 0.48);
    rough = mix(0.32, 0.18, stria); sss = 0.54; coat = 0.62; coatRough = 0.11; sssTint = vec3(0.98, 0.86, 0.38);
  } else if (vMat > 44.5) {
    // Phase 3.4 Translucent Hard Alpha-Keratin Fingernail / Toenail Plate (~120 HU)
    float ridg = 0.5 + 0.5 * sin(vRestPos.x * 2200.0 + vRestPos.z * 1200.0);
    float m = fbm3(vRestPos * 420.0);
    baseCol = mix(vec3(0.86, 0.68, 0.64), vec3(0.95, 0.86, 0.82), m * 0.55 + ridg * 0.45);
    rough = 0.14; sss = 0.58; coat = 0.80; coatRough = 0.06; f0Scalar = 0.046; sssTint = vec3(0.98, 0.54, 0.48);
  } else if (vMat > 43.5) {
    // Stage 2 (v111) Genotype-Calibrated Vermilion Lip Mucosa (~40 HU):
    // Melanin-adaptive lip tone (coral-rose in Fitz I-II -> warm plum-mahogany in Fitz V-VI),
    // cyanosis hypoxemia tint, subtle vertical labial micro-lines & moist satin specular!
    float skinActL = step(0.5, uSkinFlags.w);
    float melL  = mix(0.056, clamp(uSkinPigment.x, 0.014, 0.46), skinActL);
    float cyanL = mix(0.000, clamp(uSkinSurface.z, 0.000, 1.00), skinActL);
    float ageL  = mix(ageOss * 0.65, clamp(uSkinSurface.w, 0.0, 1.0), skinActL);
    float crease = 0.5 + 0.5 * sin(vRestPos.x * 2350.0 + fbm3(vRestPos * 380.0) * 3.4);
    float m = fbm3(vRestPos * 290.0);
    vec3 fairLip = mix(vec3(0.54, 0.19, 0.21), vec3(0.72, 0.33, 0.32), m * 0.58 + crease * 0.42);
    vec3 deepLip = mix(vec3(0.24, 0.11, 0.10), vec3(0.38, 0.18, 0.16), m * 0.58 + crease * 0.42);
    baseCol = mix(fairLip, deepLip, smoothstep(0.04, 0.34, melL));
    baseCol = mix(baseCol, baseCol * vec3(0.68, 0.72, 1.06) + vec3(0.0, 0.006, 0.035), cyanL * 0.72);
    n = normalize(n + vec3(cos(vRestPos.x * 2350.0) * (0.011 + 0.008 * ageL) * uRelief, 0.0, 0.0));
    rough = mix(0.32, 0.18, crease) + 0.06 * ageL;
    sss = mix(0.80, 0.52, smoothstep(0.05, 0.35, melL));
    coat = mix(0.56, 0.36, ageL); coatRough = 0.11; f0Scalar = 0.036;
    sssTint = mix(vec3(0.98, 0.22, 0.20), vec3(0.68, 0.20, 0.14), smoothstep(0.05, 0.35, melL));
  } else if (vMat > 42.5) {
    // Stage 4.11 (v119) SOTA Gullstrand (1911) + Wyatt (2000) Incompressible Elastic Iris & Bilateral Pupil Optics:
    //   - Independent Left vs Right pupil aperture (`vRestPos.x >= 0` -> L, `< 0` -> R) spanning 1.35..8.60 mm!
    //   - Constant-area radial iris stroma deformation: `uArea = (r^2 - r_p^2)/(1 - r_p^2)` -> `rRest = sqrt(0.0784 + 0.9216*uArea)`
    //     so collarette, 22 Fuchs crypts & collagen trabeculae accordion-compress toward the limbus in mydriasis and
    //     stretch smoothly in pinpoint miosis without losing stromal features!
    //   - Dynamic Schwalbe concentric contraction furrows scaling with radial compression ratio, scalloped crenated
    //     pigmented pupillary ruff (`ectropion uveae`), Gullstrand corneal caustics & coaxial choroidal fundus reflex!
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
    if (uHasProcSkinMaps == 1 && (vUv.x + vUv.y) > 0.002) {
      vec2 relUv  = vUv - vec2(0.5);
      float rBase = clamp(length(relUv) / 0.34, 0.0, 1.15);
      // Physical Snell anterior-chamber refraction parallax shifts iris plane inward behind convex cornea!
      vec2 eyeUv  = vUv + vRefr.xy * (0.056 * clamp(1.0 - rBase * 0.50, 0.0, 1.0));
      vec2 rRel   = eyeUv - vec2(0.5);
      float rNorm = clamp(length(rRel) / 0.34, 0.0, 1.15);
      vec2 dirUv  = (length(rRel) > 1e-4) ? normalize(rRel) : vec2(1.0, 0.0);
      float ang   = atan(dirUv.y, dirUv.x);

      // Wyatt (2000) incompressible constant-area radial iris warp: live [pupilR..1] <-> canonical [0.28..1]
      float uArea = clamp((rNorm * rNorm - pupilR * pupilR) / max(1.0 - pupilR * pupilR, 0.08), 0.0, 1.0);
      float rRest = sqrt(0.0784 + 0.9216 * uArea);
      float rSamp = mix(rRest, rNorm, smoothstep(0.95, 1.02, rNorm));
      vec2 warpUv = vec2(0.5) + dirUv * (rSamp * 0.34);
      vec4 eyeTex = texture(uEyeTex, clamp(warpUv, vec2(0.002), vec2(0.998)));
      vec3 stroma = eyeTex.rgb;

      // Dynamic Schwalbe concentric contraction furrows (deep accordion rings in mydriasis, flat in miosis!)
      float furAng = sin(ang * 3.0 + 0.7) * 0.35 + sin(ang * 7.0 - 1.1) * 0.18;
      float furWave = pow(0.5 + 0.5 * sin(uArea * 26.0 + furAng), 4.0);
      float furZone = smoothstep(0.18, 0.42, uArea) * (1.0 - smoothstep(0.76, 0.95, uArea));
      float furDepth = furWave * furZone * (0.08 + 0.54 * comp01 * furrowAmp);
      stroma *= (1.0 - furDepth);
      // Radial collagen bundle straightening micro-sheen during tight sphincter miosis!
      float radStr = 0.5 + 0.5 * sin(ang * 64.0 + sin(uArea * 6.0) * 0.9);
      stroma *= mix(1.0, 0.91 + 0.18 * radStr, stretch01 * (1.0 - smoothstep(0.60, 0.95, uArea)));

      // Stage 4.28 Enhanced Optical Corneal Refractive Caustic: key light focuses through convex cornea onto opposite iris crescent!
      vec2 keyXY = normalize(uKeyDir.xy + vec2(1e-4, 0.0));
      float caustIn = smoothstep(pupilR + 0.020, min(0.88, pupilR + 0.22), rNorm);
      float causticArc = pow(smoothstep(-0.18, 0.92, dot(dirUv, -keyXY)), 1.35) * caustIn * (1.0 - smoothstep(0.72, 0.97, rNorm));
      stroma += (stroma * 0.85 + stromaTarget * 0.58) * (causticArc * (0.92 - 0.26 * irisMel));

      // Scalloped crenated dark pigmented pupillary ruff (`ectropion uveae`) locked dynamically to live `pupilR`!
      float crenate = 0.72 + 0.28 * sin(ang * 44.0);
      float ruffW = mix(0.022, 0.011, smoothstep(0.20, 0.72, pupilR));
      float ruff = exp(-pow((rNorm - (pupilR + ruffW * 0.78)) / max(ruffW * 0.58, 0.006), 2.0)) * crenate * ruffVis;
      stroma = mix(stroma, vec3(0.032, 0.018, 0.012), clamp(ruff * 0.72, 0.0, 0.80));

      // Stage 4.28 Physical Upper-Eyelid Overhang AO + Directional Eyelash Comb Micro-Shadowing (warm dermal penumbra!)
      float lidArcI = (vUv.y - 0.5) - 0.045 * (1.0 - clamp(abs(vUv.x - 0.5) * 3.8, 0.0, 1.0));
      float lashPhaseI = (vUv.x - 0.5 - uKeyDir.x * 0.035) * 145.0;
      float lashCombI = 0.5 + 0.5 * sin(lashPhaseI + sin(lashPhaseI * 0.37) * 0.8);
      float lashBandI = smoothstep(0.04, 0.14, lidArcI) * (1.0 - smoothstep(0.22, 0.36, lidArcI));
      float lidShade = eyeTex.a * (1.0 - 0.24 * smoothstep(0.14, 0.80, nGeo.y)) * (1.0 - lashBandI * lashCombI * 0.16);
      stroma *= mix(vec3(0.84, 0.74, 0.72), vec3(1.0), clamp(lidShade, 0.18, 1.0));

      // Velvety posterior-chamber pupil aperture + subtle coaxial choroidal fundus ("red-eye") retroreflection!
      float pupilMask = 1.0 - smoothstep(pupilR - 0.015, pupilR + 0.015, rNorm);
      float coaxAlign = pow(max(0.0, dot(v, normalize(uKeyDir))), 14.0);
      float fundusW   = clamp((fundusAmt + coaxAlign * 0.35 * smoothstep(0.42, 0.72, pupilR)), 0.0, 1.0);
      float radGlow   = exp(-pow(rNorm / max(pupilR * 0.78, 0.08), 2.0));
      vec3 fundusCol  = mix(vec3(0.32, 0.032, 0.016), vec3(0.12, 0.014, 0.008), irisMel) * fundusW * radGlow;
      // Whisper-subtle senile nuclear lens scatter on 75y+ adults inside deep pupil core
      float senileLens = smoothstep(0.84, 1.00, uFaceMarks.z) * 0.018 * radGlow;
      vec3 pupilCol = vec3(0.004, 0.005, 0.008) + fundusCol + vec3(0.18, 0.17, 0.13) * senileLens;

      baseCol = mix(stroma, pupilCol, pupilMask);
      bakedAo = 1.0;
      rough = 0.020; sss = mix(0.32, 0.0, pupilMask); coat = 1.00; coatRough = 0.010; f0Scalar = 0.028;
      sssTint = stromaTarget * 1.25;
    } else {
      float rIris = clamp(vAo, 0.0, 1.0);
      vec2 radDir = (length(nGeo.xy) > 1e-4) ? normalize(nGeo.xy) : vec2(1.0, 0.0);
      vec2 irisUV = radDir * rIris + vRefr.xy * (0.22 * (1.0 - 0.35 * rIris));
      float rRefr = clamp(length(irisUV), 0.0, 1.05);
      float ang   = atan(irisUV.y, irisUV.x);
      vec2 csA    = vec2(cos(ang), sin(ang));

      // Wyatt (2000) constant-area elastic stroma mapping in pure procedural fallback too!
      float uArea = clamp((rRefr * rRefr - pupilR * pupilR) / max(1.0 - pupilR * pupilR, 0.08), 0.0, 1.0);
      float rRest = sqrt(0.0784 + 0.9216 * uArea);
      float w1 = fbm3(vec3(csA * 4.2, rRest * 4.5));
      float w2 = fbm3(vec3(csA * 9.5 + w1 * 1.4, rRest * 7.2));
      float fibW = clamp(w1 * 0.45 + w2 * 0.55, 0.0, 1.0);
      vec3 deepCrypt = stromaTarget * vec3(0.32, 0.36, 0.44);
      vec3 brightFib = min(vec3(0.95), stromaTarget * vec3(1.52, 1.48, 1.38) + vec3(0.06, 0.08, 0.08) * (1.0 - irisMel));
      vec3 stroma = mix(deepCrypt, brightFib, smoothstep(0.18, 0.84, fibW));
      float collarette = exp(-pow((rRest - (0.43 + (w1 - 0.5) * 0.12)) / 0.085, 2.0));
      vec3 collCol = mix(vec3(0.64, 0.56, 0.30), vec3(0.42, 0.24, 0.08), irisMel);
      stroma = mix(stroma, collCol, collarette * collAmp * 0.58);
      float furWave = pow(0.5 + 0.5 * sin(uArea * 26.0 + w1 * 1.8), 4.0) * smoothstep(0.18, 0.42, uArea) * (1.0 - smoothstep(0.78, 0.95, uArea));
      stroma *= (1.0 - furWave * (0.08 + 0.52 * comp01 * furrowAmp));
      float limbal = smoothstep(0.76, 0.99, rRefr);
      stroma = mix(stroma, stromaTarget * vec3(0.18, 0.22, 0.28), limbal * limbDark);
      vec2 keyXY = normalize(uKeyDir.xy + vec2(1e-4, 0.0));
      float causticArc = smoothstep(-0.10, 0.85, dot(normalize(irisUV + vec2(1e-4)), -keyXY))
                       * smoothstep(pupilR + 0.025, min(0.90, pupilR + 0.24), rRefr) * (1.0 - smoothstep(0.76, 0.98, rRefr));
      stroma += stromaTarget * (causticArc * (0.62 - 0.24 * irisMel));
      float lidShade = 1.0 - 0.38 * smoothstep(0.12, 0.85, nGeo.y);
      stroma *= lidShade;
      float ruffW = mix(0.022, 0.011, smoothstep(0.20, 0.72, pupilR));
      float ruff = exp(-pow((rRefr - (pupilR + ruffW * 0.78)) / max(ruffW * 0.58, 0.006), 2.0)) * ruffVis;
      stroma = mix(stroma, vec3(0.032, 0.018, 0.012), clamp(ruff * 0.68, 0.0, 0.78));
      float pupilMask = 1.0 - smoothstep(pupilR - 0.016, pupilR + 0.016, rRefr);
      float coaxAlign = pow(max(0.0, dot(v, normalize(uKeyDir))), 14.0);
      float fundusW   = clamp((fundusAmt + coaxAlign * 0.35 * smoothstep(0.42, 0.72, pupilR)), 0.0, 1.0);
      float radGlow   = exp(-pow(rRefr / max(pupilR * 0.78, 0.08), 2.0));
      vec3 pupilCol = vec3(0.004, 0.005, 0.008) + mix(vec3(0.32, 0.032, 0.016), vec3(0.12, 0.014, 0.008), irisMel) * fundusW * radGlow;
      baseCol = mix(stroma, pupilCol, pupilMask);
      bakedAo = 1.0;
      rough = 0.025; sss = mix(0.28, 0.0, pupilMask); coat = 1.00; coatRough = 0.012; f0Scalar = 0.026;
      sssTint = stromaTarget * 1.25;
    }
  } else if (vMat > 41.5) {
    // Stage 4.5 (v114) Moist Glossy Sclera & Corneal Tear Film (~35 HU):
    // Samples 512x512 branched episcleral capillary sclera + physical upper-lid shadow when UV mapped!
    float skinActS = step(0.5, uSkinFlags.w);
    float jaundS = mix(0.000, clamp(uSkinPigment.w, 0.000, 1.00), skinActS);
    if (uHasProcSkinMaps == 1 && (vUv.x + vUv.y) > 0.002) {
      vec4 sclTex = texture(uEyeTex, clamp(vUv, vec2(0.002), vec2(0.998)));
      // Stage 4.28 Upper-lid warm penumbra + directional eyelash comb micro-shadow + medial/lateral canthal corner AO!
      float lidArcS = (vUv.y - 0.5) - 0.040 * (1.0 - clamp(abs(vUv.x - 0.5) * 3.4, 0.0, 1.0));
      float lashPhaseS = (vUv.x - 0.5 - uKeyDir.x * 0.035) * 145.0;
      float lashCombS = 0.5 + 0.5 * sin(lashPhaseS + sin(lashPhaseS * 0.37) * 0.8);
      float lashBandS = smoothstep(0.05, 0.16, lidArcS) * (1.0 - smoothstep(0.26, 0.40, lidArcS));
      float canthusAo = 1.0 - 0.28 * smoothstep(0.32, 0.50, length(vUv - vec2(0.5)));
      float sclSh = sclTex.a * (1.0 - 0.20 * smoothstep(0.14, 0.82, nGeo.y)) * (1.0 - lashBandS * lashCombS * 0.18) * canthusAo;
      baseCol = sclTex.rgb * mix(vec3(0.86, 0.76, 0.75), vec3(1.0), clamp(sclSh, 0.20, 1.0));
      rough = 0.040; sss = 0.64; coat = 1.00; coatRough = 0.013; f0Scalar = 0.028;
      sssTint = mix(vec3(0.96, 0.62, 0.54), vec3(0.94, 0.78, 0.24), jaundS * 0.65);
    } else {
      float m = fbm3(vRestPos * 420.0);
      float episcl = smoothstep(0.38, 0.86, 1.0 - abs(nGeo.z));
      float capNet = smoothstep(0.76, 0.93, sin(vRestPos.y * 1350.0 + m * 6.5) * 0.5 + 0.5) * episcl;
      vec3 sclCol = mix(vec3(0.89, 0.87, 0.84), vec3(0.97, 0.95, 0.92), m);
      sclCol = mix(sclCol, vec3(0.94, 0.84, 0.32), jaundS * 0.72);
      baseCol = mix(sclCol, vec3(0.86, 0.56, 0.55), capNet * 0.30 + episcl * 0.14);
      rough = 0.045; sss = 0.58; coat = 1.00; coatRough = 0.016; f0Scalar = 0.028;
      sssTint = mix(vec3(0.96, 0.62, 0.54), vec3(0.94, 0.78, 0.24), jaundS * 0.65);
    }
  } else if (vMat > 40.5) {
    // Stage 4.5 (v114) SIGGRAPH-Grade 11-Layer Biophysical Procedural Human Skin PBR:
    //   Path A (`useFaceMap` on `Skin_HeadFace`): 1536x1536 mipmapped procedural chromophore + micro-relief maps
    //     locked 1:1 to BFAC0001 rest-pose UVs: Langer-line Cristae Cutis & Sulci Cutis, zonal sebaceous pores,
    //     recursive Murray's-Law alar/cheek capillaries, irregular MC1R/IRF4 freckles, natural nevi, 1536px
    //     Cupid's-bow lip + raised white-roll + radial fissures + wet-line, male 5-o'clock beard follicles,
    //     supratarsal eyelid crease, baby-hair hairline, age/FACS wrinkles, clinical scars, and micro-cavity SO!
    //   Path B (Body/Limbs/Hands/Feet): upgraded analytical convex Cristae Cutis domes, sharp Sulci Cutis furrows,
    //     micro-cavity specular occlusion, dorsal hand/forearm subdermal venous marbling, and height-invariant areola!
    //   Both paths share Penner-Borshukov Pre-Integrated RGB Skin SSS + Jimenez Dual-Lobe Specular + Vellus Peach-Fuzz!
    float skinActive = step(0.5, uSkinFlags.w);
    float mel     = mix(0.056, clamp(uSkinPigment.x, 0.014, 0.46), skinActive);
    float pheo    = mix(0.042, clamp(uSkinPigment.y, 0.010, 0.22), skinActive);
    float hbLvl   = mix(0.420, clamp(uSkinPigment.z, 0.100, 1.00), skinActive);
    float jaund   = mix(0.000, clamp(uSkinPigment.w, 0.000, 1.00), skinActive);
    float freck   = mix(0.100, clamp(uSkinSurface.x, 0.000, 1.00), skinActive);
    float sebum   = mix(0.480, clamp(uSkinSurface.y, 0.080, 1.00), skinActive);
    float cyano   = mix(0.000, clamp(uSkinSurface.z, 0.000, 1.00), skinActive);
    float ageEl   = mix(clamp(uAgeMorph, 0.0, 1.0) * 0.72, clamp(uSkinSurface.w, 0.0, 1.0), skinActive);
    float isMaleS = mix(0.0, clamp(uSkinFlags.x, 0.0, 1.0), skinActive);
    float sweatS  = mix(0.0, clamp(uSkinFlags.y, 0.0, 1.0), skinActive);
    float flushS  = mix(0.0, clamp(uSkinFlags.z, 0.0, 1.0), skinActive);

    bool useFaceMap = (uHasProcSkinMaps == 1 && (vUv.x + vUv.y) > 0.002);
    if (useFaceMap) {
      vec4 chM = texture(uFaceChromoTex, vUv);
      vec4 miM = texture(uFaceMicroTex, vUv);
      float melDelta = (chM.r - 0.5) * 2.0;    // [-1..+1]: <0 pale scar/white-roll, >0 freckles/nevi/sun-tan
      float hbMap    = chM.g;                  // [0..1]: papillary blush, nasal tip, alar capillaries, lip vascularity
      float follAo   = chM.b;                  // [0..1]: 5-o'clock beard follicles, brow bed, hairline, tear trough, pores
      float lipMask  = chM.a;                  // [0..1]: smooth anti-aliased 1536px Cupid's-bow vermilion lip mask
      vec2  gradUv   = (miM.rg - 0.5) * 2.0;   // Sobel tangent-space micro-relief slope
      float cavOcc   = clamp(miM.b, 0.14, 1.0);// Micro-cavity specular occlusion inside pores, sulci & wrinkles!
      float mapSeb   = miM.a;                  // Zonal T-zone oiliness + wet inner lip line + fibrotic scar sheen

      // Physically based Beer-Lambert spectral reflectance driven by localized 1536px chromophore maps!
      float localMel = clamp(mel * (1.0 + melDelta * 0.52) + max(0.0, melDelta) * 0.15 * clamp(1.10 - mel * 2.4, 0.18, 1.0)
                             + min(0.0, melDelta) * 0.055, 0.006, 0.54);
      float localPheo = clamp(pheo * (1.0 + max(0.0, melDelta) * 0.95), 0.004, 0.30);
      float hbEff = clamp(hbLvl * (0.48 + 1.24 * hbMap) + 0.24 * flushS, 0.08, 1.58);
      vec3 dermisRef = vec3(0.89, 0.75, 0.67);
      vec3 melAtten  = exp(-vec3(3.45, 5.15, 6.95) * localMel - vec3(0.55, 1.45, 2.65) * localPheo);
      vec3 hbAtten   = exp(-vec3(0.075, 0.36, 0.46) * hbEff);
      vec3 skinCol   = dermisRef * melAtten * hbAtten;

      // Subtle cool-slate follicular root tint (male 5-o'clock beard & dark hairline) + pore/eyelid crease cavity darkening
      vec3 follTint = mix(vec3(0.52, 0.44, 0.42), vec3(0.34, 0.36, 0.42), isMaleS * 0.65);
      skinCol = mix(skinCol, skinCol * follTint, clamp(follAo * 0.68, 0.0, 0.76));

      // Stage 4.19 Two-Zone Wet-Dry Vermilion Lip Optics (Klein's Line Saliva Film vs Matte-Satin Dry Vermilion!)
      // Naturally adapts from soft rose-coral in Fitz I-II to warm mahogany-plum in Fitz V-VI!
      float lipWet = lipMask * smoothstep(0.40, 0.84, mapSeb);
      float lipDry = lipMask * (1.0 - lipWet);
      if (lipMask > 0.005) {
        vec3 fairLip = skinCol * vec3(1.18, 0.56, 0.54) + vec3(0.025, 0.004, 0.005);
        vec3 deepLip = skinCol * vec3(0.92, 0.58, 0.54);
        vec3 vermCol = mix(fairLip, deepLip, smoothstep(0.04, 0.32, mel));
        // Inner wet stomion mucosa has slightly higher subepithelial capillary chroma & translucent depth
        vermCol = mix(vermCol, vermCol * vec3(0.97, 0.82, 0.84), lipWet * 0.58);
        vermCol = mix(vermCol, vermCol * vec3(0.60, 0.66, 1.14), cyano * 0.70);
        skinCol = mix(skinCol, vermCol, lipMask * (0.78 - 0.14 * isMaleS));
      }

      // Clinical cutaneous hyperbilirubinemia (jaundice) & arterial hypoxemia (cyanosis)
      skinCol = mix(skinCol, skinCol * vec3(1.06, 0.94, 0.44) + vec3(0.03, 0.02, 0.0), jaund * 0.78);
      skinCol = mix(skinCol, skinCol * vec3(0.72, 0.78, 1.04) + vec3(0.0, 0.008, 0.032), cyano * 0.65);

      // Subtle micro-cavity diffuse darkening inside deep pores & sulci (never dirty, physically crisp!)
      baseCol = skinCol * mix(0.88, 1.02, cavOcc);

      // Exact screen-space cotangent TBN micro-normal perturbation (zero UV swimming, mipmap anti-aliased!)
      // Crisp micro-normals shine cleanly in the unblurred Jimenez SSSSS specular channel while diffuse skin scatters smoothly!
      float normStr = (0.42 + 0.12 * ageEl + 0.14 * lipMask) * uRelief;
      n = perturbNormalUv(n, vWorldPos, vUv, gradUv, normStr);

      // Thin auricular & nasal-ala translucent SSS boost via BFAC0001 UV region!
      float aduF = abs(vUv.x - 0.50);
      float earThinUv = smoothstep(0.21, 0.25, aduF) * smoothstep(0.40, 0.46, vUv.y) * (1.0 - smoothstep(0.58, 0.64, vUv.y));
      float noseAlaUv = exp(-pow(aduF / 0.038, 2.0)) * exp(-pow((vUv.y - 0.470) / 0.035, 2.0));

      // Jimenez (2015) Dual-Lobe Skin Specular + Micro-Cavity Specular Occlusion + Klein's Line Wet-Dry Lip Clearcoat!
      skinSpecOcc    = cavOcc;
      skinDualMix    = 0.68;
      rough          = clamp(mix(0.38, 0.21, mapSeb) - 0.09 * sweatS + 0.04 * lipDry - 0.15 * lipWet, 0.075, 0.46);
      skinDualRough2 = clamp(mix(0.68, 0.50, mapSeb) + 0.06 * ageEl - 0.06 * lipDry - 0.24 * lipWet, 0.22, 0.78);
      sss            = clamp(mix(0.90, 0.48, clamp(mel * 2.1, 0.0, 1.0)) * (1.0 - 0.16 * ageEl) +
                             0.16 * earThinUv + 0.10 * noseAlaUv + 0.09 * lipMask, 0.34, 0.98);
      coat           = clamp(0.03 + 0.14 * mapSeb + 0.20 * lipDry + 0.84 * lipWet + 0.34 * sweatS, 0.02, 0.92) * cavOcc;
      coatRough      = clamp(mix(0.32, 0.15, mapSeb) - 0.05 * lipDry - 0.16 * lipWet - 0.08 * sweatS, 0.038, 0.38);
      f0Scalar       = 0.028;
      skinPeachFuzz  = mix(0.24, 0.11, isMaleS * 0.42 + sweatS * 0.58) * (1.0 - lipMask * 0.92);
      skinPeachCol   = mix(vec3(1.00, 0.91, 0.85), vec3(0.76, 0.58, 0.48), clamp(mel * 2.1, 0.0, 1.0));
      epimysSheen    = 0.0;
      sssTint        = mix(vec3(0.99, 0.26, 0.14), vec3(0.74, 0.24, 0.10), clamp(mel * 2.2, 0.0, 1.0));
      sssTint        = mix(sssTint, vec3(0.99, 0.18, 0.16), lipMask * 0.55);
      sssTint        = mix(sssTint, vec3(0.88, 0.64, 0.18), jaund * 0.45);
      sssTint        = mix(sssTint, vec3(0.45, 0.36, 0.62), cyano * 0.45);
    } else {
      // Path B: Upgraded Analytical 3D Body / Limb / Hand / Foot Skin PBR
      // Convex Voronoi `Cristae Cutis` micro-domes + sharp `Sulci Cutis` grooves + Micro-Cavity Specular Occlusion
      // + dorsal hand/forearm subdermal venous marbling + height-invariant areola + Jimenez Dual-Lobe Specular!
      float pxS      = length(fwidth(vRestPos));
      float fadePore = 1.0 - smoothstep(0.00035, 0.0022, pxS);
      float fadeLine = 1.0 - smoothstep(0.00075, 0.0040, pxS);

      float macS  = fbm3(vRestPos * 14.0 + vec3(2.1, 4.7, 1.3));
      float mesoS = fbm3(vRestPos * 58.0 + vec3(6.3, 1.9, 5.1));
      float fineS = fbm3(vRestPos * 195.0 + vec3(1.7, 8.2, 3.4));
      vec3 wSk = vec3(macS, mesoS, fineS) - 0.5;

      // Primary epidermal rhomboid cristae cutis domes & sharp sulci cutis (~1.2 mm) + fine secondary pores (~0.45 mm)
      float cellPri = voronoiEdge3(vRestPos * 420.0 + wSk * 0.55);
      float cellPor = voronoiEdge3(vRestPos * 1120.0 + wSk * 0.42);
      float sulcus  = (1.0 - smoothstep(0.015, 0.16, cellPri)) * fadeLine;
      float porePit = (1.0 - smoothstep(0.015, 0.13, cellPor)) * fadePore;
      float cristaDome = sqrt(clamp(cellPri * 1.45, 0.0, 1.0)) * fadeLine;
      float crepe = sin(vRestPos.y * 440.0 + vRestPos.x * 160.0 + macS * 7.5) * 0.5 + 0.5;
      // Geriatric 75-95y dermatoporosis: cross-hatched parchment crepe-paper micro-network (lambda ~ 1.8-4.0 mm)
      float gerEl = smoothstep(0.50, 1.0, ageEl);
      float crepeCross = sin(vRestPos.x * 620.0 - vRestPos.y * 290.0 + mesoS * 6.2) * 0.5 + 0.5;
      float crepeNet = (1.0 - abs(crepe * 2.0 - 1.0)) * 0.55 + (1.0 - abs(crepeCross * 2.0 - 1.0)) * 0.45;
      float cavOcc = clamp(1.0 - sulcus * (0.36 + 0.22 * ageEl) - porePit * 0.42 - crepeNet * (0.28 * gerEl) * fadeLine, 0.22, 1.0);

      // Regional anatomical pigmentation, dorsal hand/forearm/leg subdermal veins, bony parchment sheen & areola!
      float axS = abs(vRestPos.x);
      float sunZone = clamp(smoothstep(0.95, 1.38, vRestPos.y) * smoothstep(-0.04, 0.14, vRestPos.z + 0.06)
                          + smoothstep(0.17, 0.28, axS) * smoothstep(0.84, 1.25, vRestPos.y), 0.0, 1.0);
      float kneeW  = exp(-pow((vRestPos.y - 0.48) / 0.065, 2.0)) * smoothstep(0.02, 0.08, vRestPos.z);
      float elbowW = exp(-pow((vRestPos.y - 1.04) / 0.060, 2.0)) * smoothstep(0.18, 0.27, axS);
      float bonyTension = clamp(kneeW + elbowW + exp(-pow((vRestPos.y - 1.41) / 0.032, 2.0)) * smoothstep(0.03, 0.10, vRestPos.z)
                              + smoothstep(0.12, 0.46, vRestPos.y) * (1.0 - smoothstep(0.46, 0.52, vRestPos.y)) * smoothstep(0.03, 0.09, vRestPos.z) * 0.75, 0.0, 1.0);
      // Stage 4.25 Anatomically Localized Tortuous Branching Subdermal Veins (forearms, dorsal hands, upper chest,
      // thighs, popliteal fossae, calves & dorsal feet — sharpened under thinned dermatoporotic dermis!)
      float vField1 = abs(fbm3(vRestPos * 34.0 + wSk * 2.4 + vec3(1.4, 3.8, 2.2)) - 0.50);
      float vField2 = abs(fbm3(vRestPos * 76.0 - wSk * 1.8 + vec3(7.1, 1.9, 5.6)) - 0.50);
      float veinTrunk = 1.0 - smoothstep(0.008, 0.036 + 0.014 * gerEl, vField1);
      float veinTwig  = (1.0 - smoothstep(0.006, 0.024, vField2)) * (0.45 + 0.55 * gerEl);
      float armHandZ  = smoothstep(0.19, 0.30, axS) * smoothstep(0.62, 1.02, vRestPos.y) * (1.0 - smoothstep(1.10, 1.24, vRestPos.y));
      float legFootZ  = (1.0 - smoothstep(0.76, 0.90, vRestPos.y)) * (0.55 + 0.45 * smoothstep(0.40, 0.58, vRestPos.y));
      float chestZ    = smoothstep(1.14, 1.32, vRestPos.y) * smoothstep(0.04, 0.14, vRestPos.z) * 0.40;
      float veinZone  = clamp(armHandZ + chestZ + legFootZ * (0.22 + 0.78 * gerEl), 0.0, 1.0);
      float subVein   = clamp(veinTrunk * 0.85 + veinTwig * 0.45, 0.0, 1.0) * smoothstep(0.32, 0.78, mesoS) * veinZone * clamp(1.12 - mel * 3.2, 0.0, 1.0);

      float regionalMel = mel * (0.94 + 0.12 * macS + 0.08 * sunZone + 0.10 * (kneeW + elbowW));
      float fNoise1 = noise3(vRestPos * 235.0 + vec3(4.2, 9.1, 2.7));
      float fNoise2 = noise3(vRestPos * 510.0 + vec3(8.5, 1.3, 6.4));
      float fClust  = fbm3(vRestPos * 36.0 + vec3(1.9, 6.2, 3.8));
      float freckMask = smoothstep(0.60 - 0.14 * freck, 0.80 - 0.08 * freck, fNoise1 * 0.56 + fNoise2 * 0.44)
                      * smoothstep(0.30, 0.72, fClust) * freck * (0.34 + 0.66 * sunZone) * clamp(1.12 - mel * 3.8, 0.0, 1.0);

      float hRefY = (uHasCraniumSutures >= 1 && uHeadCenter.y > 1.25) ? uHeadCenter.y : 1.64;
      float arX = mix(0.0702 + 0.0055 * gerEl, 0.0619, isMaleS) * hRefY;
      float arY = (mix(0.7596, 0.7767, isMaleS) - (1.0 - isMaleS) * (0.014 * ageEl + 0.036 * gerEl)) * hRefY;
      float arR = mix(0.020 + 0.004 * gerEl, 0.011, isMaleS);
      float arDist = length(vec2((axS - arX) / arR, (vRestPos.y - arY) / arR));
      float areolaMask = (1.0 - smoothstep(0.64, 1.12, arDist)) * smoothstep(0.060, 0.120, vRestPos.z) * smoothstep(0.25, 0.72, nGeo.z);

      float hbEff = clamp(hbLvl * (0.88 + 0.24 * mesoS + 0.28 * flushS + 0.16 * smoothstep(1.18, 1.48, vRestPos.y)) * (1.0 - 0.22 * gerEl), 0.08, 1.15);
      // Bimodal 80-95y geriatric cutaneous palette (22-photo clinical CIELAB calibration):
      // Pale hypoperfused parchment-ivory in sheltered zones vs solar-elastotic ochre on sun-exposed décolleté/forearms/shins!
      vec3 paleIvory  = vec3(0.87, 0.80, 0.72);
      vec3 solarOchre = vec3(0.82, 0.69, 0.51);
      vec3 gerRef     = mix(paleIvory, solarOchre, clamp(sunZone * 0.72 + macS * 0.28, 0.0, 1.0));
      vec3 dermisRef  = mix(vec3(0.88, 0.74, 0.66), gerRef, gerEl * 0.78);
      vec3 melAtten   = exp(-vec3(3.45, 5.15, 6.95) * regionalMel - vec3(0.55, 1.45, 2.65) * pheo);
      vec3 hbAtten    = exp(-vec3(0.09, 0.34, 0.42) * hbEff);
      vec3 skinCol    = dermisRef * melAtten * hbAtten;
      // Retiform cutis-marmorata-like spatial mottling (std L* ~ 5-9 in geriatric skin)
      if (gerEl > 0.05) {
        float retMot = smoothstep(0.24, 0.78, fbm3(vRestPos * 32.0 + vec3(3.7, 9.1, 4.4)));
        skinCol *= mix(0.91, 1.07, retMot * gerEl);
      }
      // Anterior neck vertical platysmal cords (3-6 mm raised cords, 15-30 mm spacing) in geriatric 75-95y subjects!
      float platCord = 0.0;
      if (gerEl > 0.08 && vRestPos.y > 1.38 && vRestPos.y < 1.54 && vRestPos.z > 0.01 && axS < 0.055) {
        float neckW = smoothstep(1.38, 1.42, vRestPos.y) * (1.0 - smoothstep(1.50, 1.54, vRestPos.y))
                    * (1.0 - smoothstep(0.025, 0.055, axS));
        platCord = (exp(-pow((axS - 0.012) / 0.0042, 2.0)) + exp(-pow((axS - 0.027) / 0.0048, 2.0))) * neckW * gerEl;
        skinCol *= (1.0 - 0.10 * platCord);
      }

      vec3 blushTint = skinCol * vec3(1.06, 0.87, 0.84);
      skinCol = mix(skinCol, blushTint, smoothstep(0.44, 0.82, macS * 0.55 + mesoS * 0.45) * (0.22 + 0.26 * flushS) * clamp(1.0 - mel * 1.8, 0.15, 1.0));
      skinCol = mix(skinCol, mix(skinCol * vec3(0.84, 0.94, 0.98), vec3(0.14, 0.24, 0.28), gerEl * 0.38), subVein * (0.22 + 0.30 * gerEl));
      vec3 freckCol  = skinCol * vec3(0.76, 0.54, 0.38);
      skinCol = mix(skinCol, freckCol, freckMask * 0.68);
      vec3 areolaCol = skinCol * mix(mix(vec3(0.76, 0.55, 0.52), vec3(0.86, 0.76, 0.70), gerEl * 0.65),
                                     vec3(0.58, 0.46, 0.40), clamp(mel * 2.5, 0.0, 1.0));
      skinCol = mix(skinCol, areolaCol, areolaMask * (0.58 - 0.16 * gerEl));
      skinCol = mix(skinCol, skinCol * vec3(1.06, 0.94, 0.44) + vec3(0.03, 0.02, 0.0), jaund * 0.78);
      skinCol = mix(skinCol, skinCol * vec3(0.72, 0.78, 1.04) + vec3(0.0, 0.008, 0.032), cyano * 0.65);

      // Stage 4.31 Living-Body 55-Disease Cutaneous Phenotypes (Psoriasis plaques, Cushing striae, Addison bronze, Stasis/Edema!)
      float disPso  = clamp(uDiseaseSkin.x, 0.0, 1.0);
      float disStr  = clamp(uDiseaseSkin.y, 0.0, 1.0);
      float disAdd  = clamp(uDiseaseSkin.z, 0.0, 1.0);
      float disEdm  = clamp(uDiseaseSkin.w, 0.0, 1.0);
      float psoMaskOut = 0.0;
      float edmShineOut = 0.0;
      if (disPso > 0.02) {
        // Well-demarcated raised salmon-red plaques topped with silvery-white micaceous scale on extensor elbows/knees/shins/forearms
        float extZone = clamp(elbowW * 1.35 + kneeW * 1.35
                            + smoothstep(0.18, 0.26, axS) * smoothstep(0.82, 1.18, vRestPos.y) * 0.58
                            + smoothstep(0.12, 0.46, vRestPos.y) * (1.0 - smoothstep(0.46, 0.54, vRestPos.y)) * 0.65, 0.0, 1.0);
        float pBlob   = smoothstep(0.56 - 0.10 * disPso, 0.64 - 0.08 * disPso, fbm3(vRestPos * 26.0 + vec3(4.1, 7.2, 2.8)));
        float pScale  = smoothstep(0.42, 0.76, fbm3(vRestPos * 125.0 + vec3(9.3, 1.7, 5.4)));
        float pM      = pBlob * extZone * disPso;
        vec3 pBase    = mix(vec3(0.52, 0.14, 0.14), vec3(0.86, 0.85, 0.84), pScale * 0.78);
        skinCol       = mix(skinCol, pBase, clamp(pM * 0.92, 0.0, 0.92));
        psoMaskOut    = pM;
      }
      if (disStr > 0.02) {
        // Cushing violaceous vertical/oblique abdominal & flank striae rubrae (`y in [0.84..1.14], z > 0.01, ax < 0.18`)
        float strZone = smoothstep(0.84, 0.91, vRestPos.y) * (1.0 - smoothstep(1.08, 1.15, vRestPos.y))
                      * (1.0 - smoothstep(0.11, 0.18, axS)) * smoothstep(0.01, 0.06, vRestPos.z);
        float strWave = pow(max(0.0, sin(vRestPos.x * 215.0 + macS * 4.5 + vRestPos.y * 18.0)), 6.0);
        float strEnv  = smoothstep(0.32, 0.72, fbm3(vRestPos * 18.0 + vec3(2.2, 8.8, 1.4)));
        float strM    = strWave * strEnv * strZone * disStr;
        skinCol       = mix(skinCol, mix(skinCol * vec3(0.70, 0.34, 0.46), vec3(0.38, 0.11, 0.22), 0.58), clamp(strM * 0.78, 0.0, 0.78));
      }
      if (disAdd > 0.02) {
        // Addison diffuse bronze hyperpigmentation accentuated on joints, knuckles & neck creases
        float addAcc = 1.0 + 0.55 * clamp(kneeW + elbowW + smoothstep(1.38, 1.50, vRestPos.y) * 0.65, 0.0, 1.0);
        skinCol *= exp(-vec3(0.45, 0.78, 1.18) * (disAdd * 0.42 * addAcc));
      }
      if (disEdm > 0.02) {
        // Lower-limb venous stasis hemosiderin-ochre discoloration + dilated ankle/shin varicosities + tense shiny edema!
        float gaiterZ = smoothstep(0.06, 0.12, vRestPos.y) * (1.0 - smoothstep(0.30, 0.42, vRestPos.y));
        float stasis  = gaiterZ * (0.45 + 0.55 * macS) * disEdm;
        float varic   = (1.0 - smoothstep(0.008, 0.042, vField1)) * gaiterZ * disEdm;
        skinCol = mix(skinCol, skinCol * vec3(0.76, 0.56, 0.46), clamp(stasis * 0.65, 0.0, 0.65));
        skinCol = mix(skinCol, vec3(0.16, 0.14, 0.28), clamp(varic * 0.58, 0.0, 0.58));
        edmShineOut = gaiterZ * disEdm;
      }
      // Stage 4.25 Geriatric Dermatoporosis Dyschromia: solar lentigines + guttate hypomelanosis (IGH) +
      // Kaya-Saurat stellate pseudoscars + Bateman senile purpura (forearms/hands/shins) + ruby cherry angiomas!
      float ageSpot = smoothstep(0.76 - 0.08 * gerEl, 0.90, fNoise1 * 0.65 + macS * 0.35) * ageEl * (0.35 * gerEl + sunZone);
      skinCol = mix(skinCol, skinCol * vec3(0.72, 0.56, 0.40), ageSpot * (0.34 + 0.30 * gerEl));
      if (gerEl > 0.05) {
        float ighSpot = smoothstep(0.84, 0.94, noise3(vRestPos * 195.0 + vec3(11.4, 3.7, 8.2))) * gerEl;
        skinCol = mix(skinCol, min(vec3(0.92), skinCol * 1.18 + vec3(0.06)), ighSpot * 0.48);
        // Stellate porcelain-white pseudoscars on sun-damaged geriatric forearms & dorsal hands
        float fragZone = clamp(armHandZ + smoothstep(0.10, 0.44, vRestPos.y) * (1.0 - smoothstep(0.44, 0.52, vRestPos.y)) * smoothstep(0.02, 0.08, vRestPos.z), 0.0, 1.0);
        float starA = 1.0 - smoothstep(0.0, 0.045, abs(sin((vRestPos.y + vRestPos.x * 1.1) * 185.0 + mesoS * 4.5)));
        float starB = 1.0 - smoothstep(0.0, 0.045, abs(sin((vRestPos.y - vRestPos.x * 1.2) * 195.0 - mesoS * 4.0)));
        float stellate = (starA * starB) * smoothstep(0.78, 0.92, noise3(vRestPos * 68.0 + vec3(4.2, 12.1, 3.3))) * fragZone * gerEl;
        skinCol = mix(skinCol, vec3(0.93, 0.90, 0.87), stellate * 0.62);
        // Bateman senile purpura (violaceous-hemosiderin ecchymoses strictly on fragile forearms/hands/shins)
        float purpN = fbm3(vRestPos * 38.0 + vec3(8.3, 2.7, 11.9));
        float purpCore = smoothstep(0.79, 0.88, purpN) * fragZone * gerEl;
        float purpHalo = smoothstep(0.72, 0.81, purpN) * (1.0 - purpCore) * fragZone * gerEl;
        skinCol = mix(skinCol, mix(skinCol * vec3(0.76, 0.66, 0.42), vec3(0.28, 0.12, 0.18), 0.65), purpCore * 0.52);
        skinCol = mix(skinCol, skinCol * vec3(0.88, 0.78, 0.54), purpHalo * 0.28);
        float angioma = smoothstep(0.945, 0.985, noise3(vRestPos * 290.0 + vec3(2.9, 14.1, 6.3))) * gerEl * smoothstep(0.75, 1.42, vRestPos.y);
        skinCol = mix(skinCol, vec3(0.36, 0.025, 0.035), angioma * 0.75);
      }

      baseCol = skinCol * mix(0.92, 1.02, cavOcc);

      // Analytical 3D convex cristae + concave pore + geriatric cross-crepe + platysmal neck cord normal gradient
      float eSp = 0.0009;
      float h0 = cristaDome * 0.24 - sulcus * 0.38 - porePit * 0.44 + crepe * (0.14 * ageEl) + crepeNet * (0.28 * gerEl * fadeLine) + platCord * 0.32;
      float hx = sqrt(clamp(voronoiEdge3((vRestPos + vec3(eSp, 0.0, 0.0)) * 420.0 + wSk * 0.55) * 1.45, 0.0, 1.0)) * 0.24 * fadeLine
               - (1.0 - smoothstep(0.015, 0.13, voronoiEdge3((vRestPos + vec3(eSp, 0.0, 0.0)) * 1120.0 + wSk * 0.42))) * 0.44 * fadePore
               + (1.0 - abs(sin((vRestPos.x + eSp) * 620.0 - vRestPos.y * 290.0 + mesoS * 6.2))) * (0.14 * gerEl * fadeLine);
      float hy = sqrt(clamp(voronoiEdge3((vRestPos + vec3(0.0, eSp, 0.0)) * 420.0 + wSk * 0.55) * 1.45, 0.0, 1.0)) * 0.24 * fadeLine
               - (1.0 - smoothstep(0.015, 0.13, voronoiEdge3((vRestPos + vec3(0.0, eSp, 0.0)) * 1120.0 + wSk * 0.42))) * 0.44 * fadePore
               + (sin((vRestPos.y + eSp) * 440.0 + vRestPos.x * 160.0 + macS * 7.5) * 0.5 + 0.5) * (0.14 * ageEl + 0.18 * gerEl * fadeLine);
      float hz = sqrt(clamp(voronoiEdge3((vRestPos + vec3(0.0, 0.0, eSp)) * 420.0 + wSk * 0.55) * 1.45, 0.0, 1.0)) * 0.24 * fadeLine
               - (1.0 - smoothstep(0.015, 0.13, voronoiEdge3((vRestPos + vec3(0.0, 0.0, eSp)) * 1120.0 + wSk * 0.42))) * 0.44 * fadePore;
      vec3 gSkin = vec3(hx - h0, hy - h0, hz - h0) * (0.14 + 0.09 * ageEl + 0.12 * gerEl);
      gSkin -= n * dot(gSkin, n);
      n = normalize(n - gSkin * uRelief);

      skinSpecOcc    = cavOcc;
      skinDualMix    = 0.62;
      // Calibrated directly to Analyst A + B2 pixel forensics (5.8x sheen split: dry matte 0.68 vs tight bony-tension 0.35!)
      float dryBaseR = mix(mix(0.42, 0.28, sebum), mix(0.68, 0.35, bonyTension), gerEl);
      rough          = clamp(dryBaseR - 0.12 * sweatS + 0.26 * psoMaskOut - 0.14 * edmShineOut, 0.16, 0.94);
      skinDualRough2 = clamp(mix(0.70, 0.54, mesoS) + 0.07 * ageEl + 0.08 * gerEl - 0.12 * sweatS, 0.42, 0.86);
      sss            = clamp(mix(0.86, 0.46, clamp(mel * 2.1, 0.0, 1.0)) * (1.0 - 0.18 * ageEl - 0.28 * gerEl), 0.22, 0.94);
      coat           = clamp(0.025 + 0.055 * sebum * (1.0 - 0.68 * gerEl) + 0.14 * bonyTension * gerEl + 0.36 * sweatS, 0.015, 0.58) * cavOcc;
      coatRough      = clamp(mix(0.38, 0.22, sebum) + 0.08 * gerEl - 0.10 * sweatS, 0.10, 0.48);
      f0Scalar       = 0.028;
      skinPeachFuzz  = mix(0.18, 0.08, sweatS) + 0.08 * gerEl;
      skinPeachCol   = mix(vec3(0.98, 0.88, 0.82), vec3(0.74, 0.56, 0.46), clamp(mel * 2.2, 0.0, 1.0));
      epimysSheen    = 0.0;
      sssTint        = mix(vec3(0.99, 0.28, 0.15), vec3(0.72, 0.24, 0.11), clamp(mel * 2.2, 0.0, 1.0));
      sssTint        = mix(sssTint, vec3(0.88, 0.72, 0.56), gerEl * 0.42);
      sssTint        = mix(sssTint, vec3(0.88, 0.64, 0.18), jaund * 0.45);
      sssTint        = mix(sssTint, vec3(0.45, 0.36, 0.62), cyano * 0.45);
    }
  } else if (vMat > 39.5) {
    // Phase 6A Living Subcutaneous Adipose Hypodermis (Camper's + Scarpa's Fascia, ~-95 HU):
    // Grounded in Bashkatov (2005) & Salomatina (2006) human adipose optics (beta-carotene
    // 450-480 nm absorption, n=1.44 -> F0=0.033, Mie scattering mu_s'~13 cm^-1, delta~2.5 mm)
    // and Storchle (2018) ~14% fibrous collagen retinacula cutis septa fraction!
    // True two-scale 3D convex lobules (~18 mm macro clusters + ~6 mm adipocyte pearls) visible
    // cleanly at BOTH full-body and macro ranges, matte rose-ivory septa, warm amber Mie SSS,
    // and localized wet lipid glints strictly on convex lobule crests (ZERO vinyl plastic sheen!).
    float macA = fbm3(vRestPos * 20.0 + vec3(1.7, 5.2, 2.8));
    float midA = fbm3(vRestPos * 92.0 + vec3(3.3, 1.1, 6.4));
    float finA = noise3(vRestPos * 320.0);
    vec3 wAd = vec3(macA, fbm3(vRestPos * 24.0 + vec3(7.1, 2.3, 4.9)), midA) - 0.5;
    float vMac = voronoiEdge3(vRestPos * 78.0 + wAd * 0.88);
    float vPrl = voronoiEdge3(vRestPos * 185.0 + wAd * 0.94);
    float pxA = length(fwidth(vRestPos));
    float fadeMac = 1.0 - smoothstep(0.0024, 0.0095, pxA);
    float fadePrl = 1.0 - smoothstep(0.0009, 0.0042, pxA);
    float septMac = (1.0 - smoothstep(0.015, 0.17, vMac)) * (0.34 + 0.66 * fadePrl);
    float septPrl = (1.0 - smoothstep(0.015, 0.15, vPrl)) * fadePrl;
    float sept = clamp(septMac * 0.68 + septPrl * 0.44, 0.0, 1.0);
    float hMac = sqrt(clamp(vMac * 1.35, 0.0, 1.0));
    float hPrl = sqrt(clamp(vPrl * 1.35, 0.0, 1.0));
    float dome = clamp(hPrl * 0.52 + hMac * 0.48, 0.0, 1.0) * (1.0 - sept * 0.32);
    // Warm natural linear carotenoid butter-amber (rich living fat under ACES, zero dark giraffe grid!)
    vec3 shadowOchre = vec3(0.54, 0.30, 0.055);
    vec3 carotenoidGold = vec3(0.84, 0.54, 0.115);
    vec3 lobCol = mix(shadowOchre, carotenoidGold, dome * 0.58 + macA * 0.28 + midA * 0.14);
    // Matte pale-rose-ivory collagen retinacula septa + delicate septal micro-capillaries
    float capA = smoothstep(0.66, 0.91, midA * 0.56 + finA * 0.44) * sept;
    baseCol = mix(lobCol, vec3(0.82, 0.66, 0.54), sept * 0.36);
    baseCol = mix(baseCol, vec3(0.60, 0.16, 0.14), capA * 0.34);
    baseCol *= mix(1.0, 0.88, sept);
    float eAm = 0.0026;
    vec3 gAm = vec3(
        sqrt(clamp(voronoiEdge3((vRestPos + vec3(eAm, 0.0, 0.0)) * 78.0 + wAd * 0.88) * 1.35, 0.0, 1.0)) - hMac,
        sqrt(clamp(voronoiEdge3((vRestPos + vec3(0.0, eAm, 0.0)) * 78.0 + wAd * 0.88) * 1.35, 0.0, 1.0)) - hMac,
        sqrt(clamp(voronoiEdge3((vRestPos + vec3(0.0, 0.0, eAm)) * 78.0 + wAd * 0.88) * 1.35, 0.0, 1.0)) - hMac);
    float eAp = 0.0013;
    vec3 gAp = vec3(
        sqrt(clamp(voronoiEdge3((vRestPos + vec3(eAp, 0.0, 0.0)) * 185.0 + wAd * 0.94) * 1.35, 0.0, 1.0)) - hPrl,
        sqrt(clamp(voronoiEdge3((vRestPos + vec3(0.0, eAp, 0.0)) * 185.0 + wAd * 0.94) * 1.35, 0.0, 1.0)) - hPrl,
        sqrt(clamp(voronoiEdge3((vRestPos + vec3(0.0, 0.0, eAp)) * 185.0 + wAd * 0.94) * 1.35, 0.0, 1.0)) - hPrl);
    vec3 gTotA = gAm * (0.14 * fadeMac) + gAp * (0.14 * fadePrl);
    gTotA -= n * dot(gTotA, n);
    n = normalize(n - gTotA * uRelief);
    // Matte fibrous septa (rough=0.72, coat=0) vs velvety translucent lipid domes with localized crest glints!
    rough = mix(0.72, 0.39, dome * (1.0 - sept));
    sss = mix(0.50, 0.94, dome * (1.0 - sept));
    coat = 0.28 * pow(dome, 3.0) * (1.0 - sept);
    coatRough = 0.13; f0Scalar = 0.033;
    epimysSheen = 0.11; epimysCol = vec3(1.00, 0.90, 0.68);
    sssTint = vec3(1.00, 0.50, 0.08);
  } else if (vMat > 35.5 && vMat < 39.5) {
    // Phase 3.3 SOTA Anisotropic Striated Skeletal Muscle, Dense Tendon & Deep Fascia (v65 Pass 2):
    // True baked 3D per-vertex anatomical fiber direction (vFiberDir -> fan/oblique/bipennate/concentric!)
    // + Variance-Preserving 3D Local-Frame Anisotropic Gabor Fascicle Field (ZERO swirl, analytical normals!)
    // + screen-space fwidth anti-aliasing + deep oxblood-ruby myoglobin + Burley Anisotropic GGX satin!
    vec3 fRaw = (dot(vFiberDir, vFiberDir) > 0.01) ? normalize(vFiberDir) : vec3(0.0, 1.0, 0.0);
    vec3 tProj = fRaw - n * dot(fRaw, n);
    vec3 tFib = (dot(tProj, tProj) > 1e-4)
                    ? normalize(tProj)
                    : normalize(((abs(n.y) < 0.88) ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0)) - n * ((abs(n.y) < 0.88) ? n.y : n.x));
    vec3 bFib = normalize(cross(n, tFib));
    anisoT = tFib; anisoB = bFib; anisoActive = 1.0;

    float macroN = fbm3(vRestPos * 16.0 + vec3(4.1, 1.9, 6.3));
    float pxScale = length(fwidth(vRestPos));
    float fineFade  = 1.0 - smoothstep(0.00055, 0.0020, pxScale);
    float macroFade = 1.0 - smoothstep(0.0018, 0.0062, pxScale);
    float grazFade  = smoothstep(0.06, 0.30, abs(dot(nGeo, v)));

    if (vMat > 37.5 && vMat < 38.5) {
      // Deep Fascia & Aponeurosis Sheet (IT band, Rectus sheath, Thoracolumbar fascia, Galea):
      // Dominantly longitudinal tension-aligned pearlescent silk collagen sheet (ZERO burlap checkerboard!)
      vec2 gLong = evalFiberField(vRestPos, tFib, bFib, 0.052, 2450.0, 0.16);
      vec3 tCross = normalize(tFib * 0.866 + bFib * 0.500);
      vec3 bCross = normalize(cross(n, tCross));
      vec2 gX = evalFiberField(vRestPos + vec3(0.017, 0.009, 0.013), tCross, bCross, 0.040, 2900.0, 0.18);
      float weave = 0.80 * gLong.x + 0.20 * gX.x;
      n = normalize(n + (bFib * gLong.y * 0.048 + bCross * gX.y * 0.016) * (uRelief * macroFade * grazFade));
      vec3 pearl = mix(vec3(0.76, 0.73, 0.70), vec3(0.94, 0.92, 0.89), smoothstep(0.14, 0.88, weave));
      // Semi-translucent opalescent investing fascia: warm underlying myoglobin subtly shows through thin zones!
      float thinT = clamp(smoothstep(0.22, 0.84, 1.0 - macroN * 0.62) * 0.20 + (1.0 - bakedAo) * 0.26, 0.0, 0.38);
      baseCol = mix(pearl, vec3(0.56, 0.24, 0.23), thinT);
      rough = mix(0.34, 0.20, weave);
      anisoRoughT = mix(0.20, 0.13, weave);
      anisoRoughB = mix(0.46, 0.32, weave);
      sss = 0.62; coat = 0.28; coatRough = 0.20; f0Scalar = 0.048;
      epimysSheen = 0.24; epimysCol = vec3(0.95, 0.94, 0.98);
      sssTint = vec3(0.92, 0.64, 0.56);
    } else if (vMat > 36.5 && vMat < 37.5) {
      // Dense Type-I Collagen Tendon (~72 HU): shimmering champagne-ivory braided collagen cords!
      vec2 gT0 = evalFiberField(vRestPos, tFib, bFib, 0.046, 2500.0, 0.15);
      vec2 gT1 = evalFiberField(vRestPos + vec3(0.011, 0.007, 0.013), tFib, bFib, 0.022, 4800.0, 0.12);
      float silk = gT0.x * 0.66 + gT1.x * 0.34;
      n = normalize(n + bFib * ((gT0.y * 0.14 * macroFade + gT1.y * 0.065 * fineFade) * uRelief * grazFade));
      baseCol = mix(vec3(0.74, 0.69, 0.61), vec3(0.93, 0.90, 0.83), smoothstep(0.14, 0.86, silk));
      rough = mix(0.28, 0.16, silk);
      anisoRoughT = mix(0.15, 0.10, silk);
      anisoRoughB = mix(0.54, 0.36, silk);
      sss = 0.52; coat = 0.30; coatRough = 0.18; f0Scalar = 0.050;
      epimysSheen = 0.16; epimysCol = vec3(0.98, 0.94, 0.89);
      sssTint = vec3(0.98, 0.78, 0.60);
    } else {
      // Striated Skeletal Muscle Belly (36) or Hyperemic Strained Muscle (39):
      // True 3D local-frame Anisotropic Gabor fascicles: primary ~3.2mm sculpted bundles + secondary ~1.4mm myofibrils!
      vec2 fibMacro = evalFiberField(vRestPos, tFib, bFib, 0.056, 1920.0, 0.30);
      vec2 fibFine  = evalFiberField(vRestPos + vec3(0.019, 0.013, 0.023), tFib, bFib, 0.024, 4400.0, 0.20);
      // Organic fascicle bundle prominence variation so living muscle never looks machine-ribbed!
      float orgMod = 0.78 + 0.38 * fbm3(vRestPos * 52.0 + vec3(7.3, 2.9, 5.1));
      float ridgeMacro = pow(clamp(fibMacro.x, 0.0, 1.0), 0.82);
      float h0 = clamp(mix(0.50, ridgeMacro * 0.64 + fibFine.x * 0.36, clamp(orgMod, 0.68, 1.12)), 0.0, 1.0);
      float slopeCross = (fibMacro.y * 0.22 * macroFade + fibFine.y * 0.10 * fineFade) * clamp(orgMod, 0.72, 1.08);
      n = normalize(n + bFib * (slopeCross * uRelief * grazFade));

      // Delicate silvery-rose perimysial collagen filaments nestled tightly in macro fascicle valleys!
      float valleyMask = pow(smoothstep(0.30, 0.03, fibMacro.x), 1.65);
      float perimys = valleyMask * smoothstep(0.38, 0.80, macroN) * macroFade;
      float fascCavity = mix(0.76, 1.04, smoothstep(0.08, 0.78, h0));

      bool isHyper = (vMat > 38.5);
      vec3 deepOx = isHyper ? vec3(0.11, 0.009, 0.012) : vec3(0.17, 0.020, 0.019);
      vec3 midRub = isHyper ? vec3(0.30, 0.030, 0.028) : vec3(0.39, 0.056, 0.047);
      vec3 litFib = isHyper ? vec3(0.43, 0.055, 0.048) : vec3(0.51, 0.098, 0.080);
      vec3 bellyCol = mix(deepOx, midRub, smoothstep(0.06, 0.56, h0));
      bellyCol = mix(bellyCol, litFib, smoothstep(0.50, 0.92, h0) * (0.68 + 0.32 * macroN));
      bellyCol *= mix(0.87, 1.09, macroN) * fascCavity;
      bellyCol = mix(bellyCol, vec3(0.78, 0.58, 0.54), perimys * 0.16);

      baseCol = bellyCol;
      rough = mix(0.48, 0.31, h0);
      anisoRoughT = mix(0.24, 0.16, h0);
      anisoRoughB = mix(0.64, 0.44, h0);
      sss = 0.66; f0Scalar = 0.048;
      // Sleek moist living epimysium sheen on convex fascicle crowns (zero plastic gloss, zero corduroy!)
      coat = mix(0.18, 0.28, h0) * (1.0 - valleyMask * 0.65);
      coatRough = mix(0.30, 0.21, h0);
      epimysSheen = 0.14;
      epimysCol = vec3(0.95, 0.74, 0.72);
      sssTint = vec3(0.96, 0.13, 0.09);

      if (!isHyper && vCartBlend > 0.005) {
        // Feathered comb-interdigitated Myotendinous Junction (MTJ):
        // crimson fascicle tongues spear along fiber direction directly into warm champagne-ivory collagen cords!
        float feather = (fibMacro.x - 0.5) * 0.52 + (fibFine.x - 0.5) * 0.18 + (macroN - 0.5) * 0.14;
        float mtjW = smoothstep(0.12, 0.90, vCartBlend + feather);
        float tCord = fibMacro.x * 0.52 + fibFine.x * 0.48;
        vec3 tendCol = mix(vec3(0.74, 0.68, 0.60), vec3(0.92, 0.88, 0.81), smoothstep(0.14, 0.86, tCord));
        float apronBand = 4.0 * mtjW * (1.0 - mtjW);
        baseCol = mix(baseCol, tendCol, mtjW);
        baseCol = mix(baseCol, vec3(0.68, 0.34, 0.32), apronBand * 0.30);
        rough = mix(rough, mix(0.28, 0.16, tCord), mtjW);
        anisoRoughT = mix(anisoRoughT, mix(0.15, 0.10, tCord), mtjW);
        anisoRoughB = mix(anisoRoughB, mix(0.54, 0.36, tCord), mtjW);
        sss = mix(sss, 0.52, mtjW);
        coat = mix(coat, 0.30, mtjW);
        coatRough = mix(coatRough, 0.18, mtjW);
        epimysCol = mix(epimysCol, vec3(0.98, 0.94, 0.89), mtjW);
        sssTint = mix(sssTint, vec3(0.98, 0.78, 0.60), mtjW);
      }
    }
  } else if (vMat > 34.5) {
    // Phase 3.1 Acute Hemorrhagic Ligament Sprain / Tear (~48 HU): bruised venous-crimson frayed collagen fibers
    float fib = fbm3(vec3(vRestPos.x * 520.0, vRestPos.y * 160.0, vRestPos.z * 520.0));
    baseCol = mix(vec3(0.32, 0.032, 0.045), vec3(0.68, 0.12, 0.11), fib);
    rough = mix(0.50, 0.28, fib); sss = 0.65; coat = 0.56; coatRough = 0.12; sssTint = vec3(0.95, 0.18, 0.14);
  } else if (vMat > 33.5) {
    // Phase 3.1 Interosseous / Obturator Aponeurotic Membrane (~55 HU): silvery-ivory crisscrossed collagen sheet
    float weave = 0.5 + 0.5 * sin((vRestPos.x + vRestPos.y * 0.7) * 1450.0) * sin((vRestPos.z - vRestPos.y * 0.7) * 1450.0);
    float fib = fbm3(vec3(vRestPos.x * 380.0 + vRestPos.y * 240.0, vRestPos.y * 180.0, vRestPos.z * 380.0));
    baseCol = mix(vec3(0.76, 0.73, 0.64), vec3(0.90, 0.87, 0.79), fib * 0.65 + weave * 0.35);
    rough = mix(0.42, 0.28, weave); sss = 0.58; coat = 0.40; coatRough = 0.16; sssTint = vec3(0.95, 0.78, 0.62);
  } else if (vMat > 32.5) {
    // Phase 3.1 Fibrous Synovial Joint Capsule / Elastin Ligament (~60 HU): warm creamy-apricot woven collagen cuff
    float fib = fbm3(vRestPos * 340.0);
    baseCol = mix(vec3(0.80, 0.73, 0.58), vec3(0.92, 0.86, 0.72), fib);
    rough = mix(0.42, 0.28, fib); sss = 0.56; coat = 0.46; coatRough = 0.14; sssTint = vec3(0.96, 0.72, 0.52);
  } else if (vMat > 31.5) {
    // Phase 3.1 Dense Type-I Collagen Fibrous Ligament (~75 HU): warm pearly-ivory silk parallel fascicle bundles!
    float stria = 0.5 + 0.5 * sin((vRestPos.x * 1850.0 + vRestPos.z * 1850.0) + fbm3(vRestPos * 280.0) * 3.5);
    float fib = fbm3(vec3(vRestPos.x * 540.0, vRestPos.y * 120.0, vRestPos.z * 540.0));
    baseCol = mix(vec3(0.82, 0.79, 0.70), vec3(0.96, 0.94, 0.86), fib * 0.58 + stria * 0.42);
    rough = mix(0.32, 0.18, stria); sss = 0.50; coat = 0.64; coatRough = 0.10; sssTint = vec3(0.97, 0.80, 0.62);
  } else if (vMat > 30.5) {
    // Radiopaque BaSO4-loaded PMMA Orthopedic Bone Cement (~1600 HU): smooth cool satin ivory-slate acrylic mantle
    float m = fbm3(vRestPos * 260.0);
    baseCol = mix(vec3(0.81, 0.83, 0.84), vec3(0.90, 0.91, 0.90), m);
    rough = 0.28; sss = 0.28; coat = 0.42; coatRough = 0.14; sssTint = vec3(0.86, 0.88, 0.90);
  } else if (vMat > 29.5) {
    // Medical PEEK Polymer Spinal Interbody Cage (~110 HU, radiolucent!): warm machined beige-tan engineering polymer
    float m = fbm3(vRestPos * 320.0);
    baseCol = mix(vec3(0.68, 0.59, 0.42), vec3(0.79, 0.71, 0.54), m);
    rough = 0.36; sss = 0.16; coat = 0.22; coatRough = 0.18; sssTint = vec3(0.82, 0.72, 0.48);
  } else if (vMat > 28.5) {
    // Type-II Anodized Royal-Blue Grade-5 Titanium Orthopedic Plate / Pedicle Tulip (~4800 HU): satin bead-blasted metal
    float micro = fbm3(vRestPos * 680.0) * 0.65 + noise3(vRestPos * 1450.0) * 0.35;
    baseCol = mix(vec3(0.18, 0.39, 0.74), vec3(0.29, 0.53, 0.86), micro);
    metallic = 0.90; rough = mix(0.21, 0.29, micro); sss = 0.0; coat = 0.0;
  } else if (vMat > 27.5) {
    // Mirror-Polished Surgical Cobalt-Chrome Alloy (CoCrMo, ~10500 HU): spinal fusion rods & femoral arthroplasty head
    float m = fbm3(vRestPos * 520.0);
    baseCol = mix(vec3(0.78, 0.81, 0.85), vec3(0.92, 0.94, 0.97), m * 0.45 + 0.35);
    metallic = 0.96; rough = mix(0.08, 0.14, m); sss = 0.0; coat = 0.0;
  } else if (vMat > 26.5) {
    // Endodontic Gutta-Percha root canal obturation cone (~2600 HU): warm salmon-pink elastomeric cone
    float m = fbm3(vRestPos * 280.0);
    baseCol = mix(vec3(0.78, 0.32, 0.28), vec3(0.92, 0.48, 0.42), m);
    rough = 0.44; sss = 0.36; coat = 0.24; coatRough = 0.22; sssTint = vec3(0.98, 0.46, 0.38);
  } else if (vMat > 25.5) {
    // Purulent Abscess Pus (~22 HU): viscous wet creamy yellow-green exudate inside pulp/periapical pocket
    float m = fbm3(vRestPos * 320.0);
    baseCol = mix(vec3(0.76, 0.74, 0.22), vec3(0.92, 0.89, 0.44), m);
    rough = 0.22; sss = 0.56; coat = 0.82; coatRough = 0.08; sssTint = vec3(0.95, 0.88, 0.30);
  } else if (vMat > 24.5) {
    // Grade-5 Titanium (Ti-6Al-4V) orthopedic & dental implant (~4800 HU): silky bead-blasted satin metal!
    float micro = fbm3(vRestPos * 720.0) * 0.65 + noise3(vRestPos * 1550.0) * 0.35;
    baseCol = mix(vec3(0.58, 0.61, 0.65), vec3(0.75, 0.78, 0.82), micro);
    metallic = 0.89; rough = mix(0.24, 0.33, micro); sss = 0.0; coat = 0.0;
  } else if (vMat > 23.5) {
    // Monolithic Zirconia / Porcelain Ceramic Crown (~3200 HU): pristine opalescent bleached Vita BL1 glaze
    float m = fbm3(vRestPos * 300.0);
    baseCol = mix(vec3(0.95, 0.945, 0.925), vec3(0.99, 0.985, 0.975), m);
    f0Scalar = 0.064; rough = 0.08; sss = 0.48; coat = 0.84; coatRough = 0.04; sssTint = vec3(0.96, 0.94, 0.90);
  } else if (vMat > 22.5) {
    // High-Noble 18k-22k Dental Gold Alloy Crown/Inlay (~14000 HU): rich warm polished yellow dental gold!
    float m = fbm3(vRestPos * 420.0);
    baseCol = mix(vec3(0.96, 0.62, 0.12), vec3(1.00, 0.80, 0.26), m);
    metallic = 0.92; rough = mix(0.15, 0.24, m); sss = 0.0; coat = 0.0;
  } else if (vMat > 21.5) {
    // Nanoceramic Tooth-Colored Composite Resin Filling (~1450 HU): smooth slightly matte resin vs perikymata
    float m = fbm3(vRestPos * 360.0);
    baseCol = mix(vec3(0.88, 0.83, 0.72), vec3(0.94, 0.90, 0.81), m);
    f0Scalar = 0.048; rough = 0.17; sss = 0.42; coat = 0.56; coatRough = 0.09; sssTint = vec3(0.96, 0.84, 0.62);
  } else if (vMat > 20.5) {
    // Silver-Mercury Dental Amalgam Filling (~8500 HU): burnished metallic grey-silver alloy!
    float m = fbm3(vRestPos * 460.0);
    baseCol = mix(vec3(0.52, 0.54, 0.58), vec3(0.76, 0.78, 0.81), m);
    metallic = 0.88; rough = mix(0.20, 0.34, m); sss = 0.0; coat = 0.0;
  } else if (vMat > 19.5) {
    // Mineralized supragingival/subgingival Dental Calculus (Tartar): chalky ochre-amber/brownish granular crust
    float m = fbm3(vRestPos * 310.0);
    float gran = noise3(vRestPos * 680.0);
    baseCol = mix(vec3(0.46, 0.34, 0.14), vec3(0.76, 0.65, 0.34), m * 0.72 + gran * 0.28);
    rough = mix(0.64, 0.84, gran); sss = 0.14; coat = 0.06; coatRough = 0.36; sssTint = vec3(0.78, 0.56, 0.22);
  } else if (vMat > 18.5) {
    // Soft bacterial Dental Plaque biofilm: matte creamy-yellow mucopolysaccharide pellicle
    float m = fbm3(vRestPos * 260.0);
    baseCol = mix(vec3(0.80, 0.75, 0.44), vec3(0.92, 0.88, 0.62), m);
    rough = 0.76; sss = 0.36; coat = 0.14; coatRough = 0.28; sssTint = vec3(0.96, 0.86, 0.48);
  } else if (vMat > 16.5) {
    float m = fbm3(vRestPos * 120.0);
    baseCol = mix(vec3(0.56, 0.43, 0.25), vec3(0.79, 0.69, 0.50), m);
    rough = mix(0.56, 0.38, m); sss = 0.42; coat = 0.20;
  } else if (vMat > 15.5) {
    float m = fbm3(vRestPos * 380.0);
    baseCol = mix(vec3(0.022, 0.008, 0.004), vec3(0.13, 0.048, 0.016), m);
    rough = 0.86; sss = 0.06; coat = 0.10;
  } else if (vMat > 14.5) {
    baseCol = vec3(0.62, 0.072, 0.105); rough = 0.24; sss = 0.62; coat = 0.72; coatRough = 0.10; sssTint = vec3(1.0, 0.20, 0.24);
  } else if (vMat > 13.5) {
    float m = fbm3(vRestPos * 240.0);
    baseCol = mix(vec3(0.60, 0.48, 0.24), vec3(0.78, 0.67, 0.39), m);
    rough = 0.34; sss = 0.44; coat = 0.26; coatRough = 0.18;
  } else if (vMat > 12.5) {
    baseCol = vec3(0.08, 0.17, 0.24); rough = 0.60; sss = 0.22; coat = 0.14;
  } else if (vMat > 11.5) {
    baseCol = vec3(0.08, 0.58, 0.64); rough = 0.22; sss = 0.52; coat = 0.68; coatRough = 0.10;
  } else if (vMat > 10.5) {
    baseCol = vec3(0.055, 0.18, 0.62); rough = 0.28; sss = 0.40; coat = 0.58; coatRough = 0.12;
  } else if (vMat > 9.5) {
    baseCol = vec3(0.62, 0.048, 0.055); rough = 0.25; sss = 0.48; coat = 0.64; coatRough = 0.11;
  } else if (vMat > 8.5) {
    baseCol = vec3(0.78, 0.54, 0.085); rough = 0.30; sss = 0.46; coat = 0.45; coatRough = 0.15;
  } else if (vMat > 7.5) {
    float m = fbm3(vRestPos * 90.0);
    baseCol = mix(vec3(0.52, 0.46, 0.36), vec3(0.74, 0.66, 0.52), m);
    rough = 0.64; sss = 0.24; coat = 0.10;
  } else if (vMat > 6.5) {
    float m = fbm3(vRestPos * 160.0);
    baseCol = mix(vec3(0.18, 0.04, 0.03), vec3(0.36, 0.10, 0.07), m);
    rough = 0.76; sss = 0.18; coat = 0.12;
  } else if (vMat > 5.5) {
    float m = fbm3(vRestPos * 140.0);
    baseCol = mix(vec3(0.68, 0.52, 0.38), vec3(0.86, 0.72, 0.56), m);
    rough = 0.58; sss = 0.32; coat = 0.16;
  } else if (vMat > 4.5) {
    // Rich dark-crimson hematopoietic red marrow & spongy cancellous matrix (EndostealMarrow)
    float m = fbm3(vRestPos * 260.0);
    float pore = noise3(vRestPos * 520.0);
    baseCol = mix(vec3(0.22, 0.038, 0.032), vec3(0.42, 0.095, 0.072), m * 0.68 + pore * 0.32);
    rough = mix(0.68, 0.46, pore); sss = 0.48; coat = 0.22; coatRough = 0.22; sssTint = vec3(0.88, 0.16, 0.14);
  } else if (vMat > 3.5 && vMat < 4.5) {
    // Anatomical Pubic Symphysis fibrocartilage (Discus interpubicus): warm pearl-ivory crisscrossing collagen fibers -> age synostosis
    float syn = smoothstep(0.18, 0.92, ageOss);
    float fibA = sin((vRestPos.x * 920.0 + vRestPos.y * 540.0) + noise3(vRestPos * 220.0) * 2.4) * 0.5 + 0.5;
    float fibB = sin((vRestPos.x * 920.0 - vRestPos.y * 540.0) + noise3(vRestPos * 240.0) * 2.4) * 0.5 + 0.5;
    float weave = 0.5 * (fibA + fibB);
    float patchN = fbm3(vRestPos * 110.0);
    float ossMask = smoothstep(0.30, 0.78, syn * 1.18 + (patchN - 0.5) * 0.42);
    vec3 fibroCol = mix(vec3(0.68, 0.67, 0.64), vec3(0.83, 0.81, 0.77), weave * 0.62 + patchN * 0.38);
    vec3 boneCol  = vec3(0.72, 0.63, 0.48);
    baseCol = mix(fibroCol, boneCol, ossMask);
    n = normalize(n + vec3(0.0, (fibA - fibB) * 0.028 * uRelief, 0.0));
    rough = mix(0.34, 0.46, ossMask); sss = mix(0.52, 0.34, ossMask);
    coat = mix(0.36, 0.18, ossMask); coatRough = 0.16; sssTint = vec3(0.86, 0.76, 0.64);
  } else if (vMat > 2.5 && vMat < 3.5) {
    // Stage 4.19 Vita Classical Adult Dental Enamel 2.0 (Hydroxyapatite IOR 1.62 + Saliva Pellicle):
    // 3-zone optical gradient (warm cervical dentin -> natural arch shade [incisor A1 -> canine A3] ->
    // translucent opalescent blue-amber incisal halo), horizontal perikymata & hydrated saliva clearcoat!
    float pkAmp = mix(1.0, 0.25, ageOss);
    float perikymata = sin(vRestPos.y * 1850.0 + noise3(vRestPos * 280.0) * 2.6) * 0.5 + 0.5;
    float microEn = fbm3(vRestPos * 340.0);
    float cervicalWarmth = smoothstep(0.86, 0.34, bakedAo);
    float incisalZone = smoothstep(0.82, 0.98, bakedAo) * (1.0 - 0.50 * ageOss);
    // Prosthodontic arch shade progression: canines (`|x| ~ 18-26 mm`) carry slightly higher dentin chroma than central incisors!
    float toothAx = abs(vRestPos.x);
    float canineChroma = exp(-pow((toothAx - 0.021) / 0.0075, 2.0));
    float latIncSoft = exp(-pow((toothAx - 0.012) / 0.0045, 2.0));
    vec3 enamelBody = mix(vec3(0.96, 0.935, 0.875), vec3(0.87, 0.79, 0.63), smoothstep(0.10, 1.0, ageOss) * 0.78);
    enamelBody *= mix(vec3(1.0), vec3(0.98, 0.955, 0.91), latIncSoft * 0.35);
    enamelBody = mix(enamelBody, enamelBody * vec3(0.97, 0.91, 0.79), canineChroma * 0.42);
    vec3 enamelCerv = mix(vec3(0.81, 0.70, 0.50), vec3(0.68, 0.54, 0.34), ageOss);
    baseCol = mix(enamelBody, enamelCerv, cervicalWarmth * (0.48 + 0.16 * ageOss)) * (0.97 + 0.03 * microEn);
    // Opalescent incisal halo: cool blue backscatter at grazing angles + subtle warm amber dentin mamelon scatter!
    float ndvT = max(0.0, dot(n, v));
    float fresOp = pow(1.0 - ndvT, 2.6);
    vec3 opHalo = mix(vec3(0.80, 0.89, 0.98), vec3(0.98, 0.88, 0.72), smoothstep(0.35, 0.85, ndvT) * 0.45);
    baseCol = mix(baseCol, opHalo, clamp(incisalZone * 0.18 + fresOp * 0.10 * (1.0 - 0.45 * ageOss), 0.0, 0.26));
    float pkSlope = cos(vRestPos.y * 1850.0 + noise3(vRestPos * 280.0) * 2.6) * (0.0055 * pkAmp * uRelief);
    n = normalize(n + vec3(0.0, pkSlope, 0.0));
    f0Scalar = 0.056;
    rough = mix(0.10, 0.08, ageOss) + 0.032 * perikymata * pkAmp + cervicalWarmth * 0.045;
    coat = mix(0.82, 0.68, ageOss);
    coatRough = mix(0.040, 0.068, ageOss);
    sss = mix(0.72, 0.54, ageOss);
    sssTint = mix(vec3(1.00, 0.87, 0.64), vec3(0.95, 0.76, 0.44), ageOss);
  } else if (vMat > 1.5 && vMat < 2.5) {
    // Realistic fibrous satin opalescent hyaline Costal Cartilage + organic CCJ periosteal collar blend
    vec3 lp = vRestPos;
    float calcN = fbm3(lp * 58.0);
    float fiber = noise3(vec3(lp.x * 110.0, lp.y * 280.0, lp.z * 110.0));
    float microPerich = fbm3(lp * 210.0);
    float calcMask = smoothstep(0.45, 0.82, ageOss * 0.95 + (calcN - 0.45) * 0.55) * smoothstep(0.20, 0.85, ageOss);
    vec3 hyalCol = mix(vec3(0.76, 0.81, 0.84), vec3(0.87, 0.90, 0.91), calcN * 0.62 + fiber * 0.38);
    baseCol = mix(hyalCol, vec3(0.70, 0.62, 0.48), calcMask);
    rough = mix(0.45, 0.56, calcMask) + (fiber - 0.5) * 0.05 + (microPerich - 0.5) * 0.04;
    sss = mix(0.56, 0.34, calcMask); coat = mix(0.15, 0.08, calcMask); coatRough = 0.26;
    sssTint = mix(vec3(0.70, 0.85, 0.94), vec3(0.96, 0.48, 0.22), calcMask);
    // Subtle perichondrial collagen micro-bump (tactile satin perichondrium, never glossy PVC!)
    float pe = 0.0008;
    vec3 pg = vec3(
      fbm3((lp + vec3(pe, 0.0, 0.0)) * 185.0) - microPerich,
      fbm3((lp + vec3(0.0, pe, 0.0)) * 185.0) - microPerich,
      fbm3((lp + vec3(0.0, 0.0, pe)) * 185.0) - microPerich
    ) / pe;
    n = normalize(n - (pg - n * dot(pg, n)) * (0.00009 * uRelief));
    // Seamless organic CCJ periosteal-perichondrial collar transition (vCartBlend from aMat 201..255)
    if (vCartBlend > 0.005) {
      float edgeN = (fbm3(lp * 165.0) - 0.5) * 0.22;
      float ccjW = smoothstep(0.08, 0.92, vCartBlend + edgeN);
      float bh = boneHeight(lp);
      vec3 ccjBone = mix(vec3(0.66, 0.56, 0.42), vec3(0.80, 0.72, 0.58), clamp(calcN * 0.65 + 0.25, 0.0, 1.0));
      ccjBone *= (1.0 - clamp((-bh + 0.06) * 0.22 * uRelief, 0.0, 0.25));
      baseCol = mix(baseCol, ccjBone, ccjW * 0.88);
      rough = mix(rough, 0.54, ccjW * 0.85);
      coat = mix(coat, 0.11, ccjW * 0.85);
      coatRough = mix(coatRough, 0.28, ccjW * 0.85);
      sss = mix(sss, 0.38, ccjW * 0.80);
      sssTint = mix(sssTint, vec3(0.96, 0.48, 0.22), ccjW * 0.75);
    }
  } else if (vMat > 0.5 && vMat < 1.5) {
    // Organic concentric fibrocartilage Annulus fibrosus (warm pearlescent pale-ivory lamellar collagen!)
    float lam = sin(vRestPos.y * 540.0 + noise3(vRestPos * 160.0) * 3.6) * 0.5 + 0.5;
    float fib = fbm3(vRestPos * 190.0);
    baseCol = mix(vec3(0.58, 0.60, 0.62), vec3(0.76, 0.77, 0.76), lam * 0.55 + fib * 0.45);
    rough = 0.40; sss = 0.52; coat = 0.22; coatRough = 0.22; sssTint = vec3(0.82, 0.86, 0.90);
  } else {
    vec3 lp = vRestPos;
    float macroVar = fbm3(lp * 12.0 + vec3(2.4, 5.1, 1.8));
    float midVar   = fbm3(lp * 38.0 + vec3(11.3, 7.1, 3.7));
    float fineVar  = noise3(lp * 145.0 + vec3(3.7, 9.2, 6.4));
    float toneT = clamp(macroVar * 0.62 + midVar * 0.38, 0.0, 1.0);
    baseCol = mix(vec3(0.62, 0.51, 0.37), vec3(0.82, 0.74, 0.60), smoothstep(0.20, 0.84, toneT));
    baseCol = mix(baseCol, vec3(0.70, 0.53, 0.41), smoothstep(0.54, 0.86, fineVar) * 0.14);

    float h0 = boneHeight(lp);
    float eps = 0.00065;
    vec3 g = vec3(
      boneHeight(lp + vec3(eps, 0.0, 0.0)) - h0,
      boneHeight(lp + vec3(0.0, eps, 0.0)) - h0,
      boneHeight(lp + vec3(0.0, 0.0, eps)) - h0
    ) / eps;
    n = normalize(n - (g - n * dot(g, n)) * (0.00024 * uRelief));

    if (uHasCraniumSutures >= 1) {
      vec3 hc = (uHasCraniumSutures >= 2 && length(lp - uHeadCenter2) < length(lp - uHeadCenter))
                    ? uHeadCenter2 : uHeadCenter;
      float sut0 = cranialSutureGroove(lp, hc, ageOss);
      if (sut0 > 0.01) {
        float se = 0.00022;
        vec3 sg = vec3(
          cranialSutureGroove(lp + vec3(se, 0.0, 0.0), hc, ageOss) - sut0,
          cranialSutureGroove(lp + vec3(0.0, se, 0.0), hc, ageOss) - sut0,
          cranialSutureGroove(lp + vec3(0.0, 0.0, se), hc, ageOss) - sut0
        ) / se;
        n = normalize(n + (sg - n * dot(sg, n)) * (0.00026 * uRelief));
        baseCol = mix(baseCol, vec3(0.19, 0.12, 0.07), sut0 * 0.72);
        rough = mix(rough, 0.80, sut0);
        coat *= (1.0 - sut0 * 0.88);
      }
    }

    float poreCav = clamp((-h0 + 0.06) * 0.28 * uRelief, 0.0, 0.42);
    float crevMask = smoothstep(0.84, 0.32, bakedAo);
    baseCol = mix(baseCol, vec3(0.28, 0.19, 0.11), crevMask * 0.56);
    baseCol *= (1.0 - poreCav * 0.22);
    rough = clamp(0.50 + (1.0 - toneT) * 0.16 + poreCav * 0.18 + crevMask * 0.18, 0.42, 0.86);
    coat = mix(0.11, 0.02, clamp(crevMask * 0.85 + poreCav * 0.65, 0.0, 1.0));
    coatRough = 0.26 + 0.10 * (1.0 - toneT);
    sss = 0.36;

    // Smooth sub-pixel hyaline Articular Cartilage blend (ZERO sawtooth triangles, organic anatomical margin!)
    if (vCartBlend > 0.005) {
      float edgeN = (fbm3(lp * 165.0) - 0.5) * 0.10;
      float cW = smoothstep(0.18, 0.82, vCartBlend + edgeN);
      float microC = fbm3(lp * 140.0);
      vec3 youngCart = mix(vec3(0.70, 0.77, 0.85), vec3(0.87, 0.91, 0.95), microC);
      vec3 oldCart   = mix(vec3(0.74, 0.68, 0.54), vec3(0.84, 0.78, 0.64), microC);
      vec3 cartCol = mix(youngCart, oldCart, smoothstep(0.15, 1.0, ageOss) * 0.65);
      float cartRough = mix(0.13, 0.27, ageOss);
      float cartCoat = mix(0.78, 0.40, ageOss);
      if (uPathoKind == 7 && uPathoSev > 0.02) {
        float fib = fbm3(lp * 260.0);
        float eburn = smoothstep(0.55 - 0.30 * uPathoSev, 0.78, fib);
        cartCol = mix(cartCol, vec3(0.68, 0.55, 0.38), eburn * uPathoSev);
        cartRough = mix(cartRough, 0.58, eburn * uPathoSev);
        cartCoat *= (1.0 - 0.72 * eburn * uPathoSev);
      }
      baseCol = mix(baseCol, cartCol, cW);
      rough = mix(rough, cartRough, cW);
      coat = mix(coat, cartCoat, cW);
      coatRough = mix(coatRough, 0.06, cW);
      sss = mix(sss, 0.68, cW);
      sssTint = mix(sssTint, vec3(0.76, 0.88, 0.95), cW);
      n = normalize(mix(n, nGeo, cW * 0.88));
    }
  }

  float isCostalCart = (vMat > 1.5 && vMat < 2.5) ? 1.0 : 0.0;
  float isMuscleMat  = (vMat > 35.5 && vMat < 39.5) ? 1.0 : 0.0;
  float isAdiposeMat = ((vMat > 39.5 && vMat < 40.5) || (vMat > 183.5 && vMat < 184.5)) ? 1.0 : 0.0;
  float isSkinMat    = (vMat > 40.5 && vMat < 41.5) ? 1.0 : 0.0;
  float isTendonLike = (vMat > 36.5 && vMat < 38.5) ? 1.0 : clamp(vCartBlend, 0.0, 1.0);
  float aoStrengthMat = (vMat > 2.5 && vMat < 3.5) ? 0.30
                        : ((isSkinMat > 0.5) ? 0.44
                        : ((isAdiposeMat > 0.5) ? 0.80
                        : ((isMuscleMat > 0.5) ? mix(0.84, 0.76, isTendonLike)
                        : ((isCostalCart > 0.5) ? 0.52 : mix(0.62, 0.32, clamp(vCartBlend, 0.0, 1.0))))));
  vec3 boneAoTint = mix(vec3(0.58, 0.40, 0.24), vec3(0.54, 0.52, 0.50), isCostalCart * (1.0 - vCartBlend));
  // Living muscle intermuscular clefts saturate toward deep burgundy; adipose toward honey-ochre;
  // skin uses direct gentle neutral-warm cavity attenuation (NEVER baseCol^2 * orange!) so eyelids & alae stay lifelike!
  vec3 musAoTint  = mix(vec3(0.38, 0.06, 0.08), vec3(0.48, 0.36, 0.36), isTendonLike);
  vec3 aoTint = mix(mix(boneAoTint, musAoTint, isMuscleMat), vec3(0.42, 0.17, 0.045), isAdiposeMat);
  float aoCurve = (isMuscleMat > 0.5 || isAdiposeMat > 0.5) ? pow(smoothstep(0.20, 0.98, bakedAo), 1.25) : smoothstep(0.18, 0.96, bakedAo);
  vec3 bakedAoCol = (isSkinMat > 0.5)
                        ? mix(vec3(0.58, 0.47, 0.43), vec3(1.0), aoCurve)
                        : mix(baseCol * aoTint, vec3(1.0), aoCurve);
  baseCol *= mix(vec3(1.0), bakedAoCol, aoStrengthMat);

  vec3 lKey  = normalize(uKeyDir);
  vec3 lFill = normalize(vec3(-lKey.z * 0.88 - lKey.x * 0.35, 0.24, lKey.x * 0.88 - lKey.z * 0.35));
  vec3 lRim  = normalize(vec3(-lKey.x * 0.78, 0.56, -lKey.z * 0.78));
  vec3 keyIrr, fillIrr, rimIrr;
  if (uLightPreset == 1) {
    keyIrr = vec3(3.10, 2.38, 1.56); fillIrr = vec3(0.36, 0.44, 0.58); rimIrr = vec3(1.35, 1.04, 0.68);
  } else if (uLightPreset == 2) {
    keyIrr = vec3(2.65, 2.82, 3.04); fillIrr = vec3(0.58, 0.70, 0.86); rimIrr = vec3(0.95, 1.15, 1.42);
  } else if (uLightPreset == 3) {
    keyIrr = vec3(2.45, 2.35, 2.20); fillIrr = vec3(0.74, 0.82, 0.94); rimIrr = vec3(1.05, 1.10, 1.18);
  } else if (uLightPreset == 4) {
    keyIrr = vec3(2.74, 2.72, 2.78); fillIrr = vec3(0.84, 0.92, 1.08); rimIrr = vec3(1.12, 1.18, 1.28);
  } else if (uLightPreset == 5) {
    keyIrr = vec3(3.45, 2.40, 1.46); fillIrr = vec3(0.56, 0.72, 1.04); rimIrr = vec3(1.75, 1.24, 0.70);
  } else if (uLightPreset == 6) {
    keyIrr = vec3(2.88, 2.76, 2.60); fillIrr = vec3(0.72, 0.58, 0.44); rimIrr = vec3(0.96, 1.10, 1.32);
  } else {
    keyIrr = vec3(3.04, 2.66, 2.20); fillIrr = vec3(0.42, 0.54, 0.74); rimIrr = vec3(1.12, 1.30, 1.62);
  }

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

  float wrapKey = max(0.0, (dot(n, lKey) + sss * 0.85) / (1.0 + sss * 0.85));
  float termBand = max(0.0, wrapKey - ndlKey) * (0.28 + 0.72 * shadow);
  float backScatter = pow(clamp(dot(v, -lKey + n * 0.38), 0.0, 1.0), 3.0) * thinness * sss * (1.0 - shadow * 0.55);
  vec3 sssContrib = sssTint * (termBand * 0.48 * sss + backScatter * 0.58) * keyIrr;
  // Penner & Borshukov (2011) Pre-Integrated RGB Skin Subsurface Scattering (v117 AO-modulated):
  // Balanced RGB wrap coupled with Jimenez SSSSS & cavity `bakedAo` attenuation so deep concave eyelid sockets
  // and nostril alae NEVER glow salmon-orange while lit cheek/ear terminators stay warm and lifelike!
  if (vMat > 40.5 && vMat < 41.5) {
    float ndlRaw = dot(nGeoSafe, lKey);  // Geometric normal drives macro dermal scatter (blurs micro-pores in red!)
    float ndlMic = dot(n, lKey);
    float aoSss  = 0.16 + 0.84 * smoothstep(0.18, 0.92, bakedAo);
    vec3 wrapRgb = vec3(
        max(0.0, (ndlRaw + 0.40 * sss) / (1.0 + 0.40 * sss)),
        max(0.0, (mix(ndlRaw, ndlMic, 0.45) + 0.24 * sss) / (1.0 + 0.24 * sss)),
        max(0.0, (ndlMic + 0.13 * sss) / (1.0 + 0.13 * sss)));
    float termPeak = exp(-pow((ndlRaw - 0.06) / 0.34, 2.0)) * sss * (0.25 + 0.75 * shadow);
    vec3 bandRgb = max(vec3(0.0), wrapRgb - vec3(ndlKey)) * (0.28 + 0.72 * shadow);
    float fillWrap = max(0.0, (dot(nGeoSafe, lFill) + 0.34 * sss) / (1.0 + 0.34 * sss)) - ndlFill;
    vec3 softSssTint = mix(vec3(0.88, 0.56, 0.44), sssTint, 0.55);
    // Stage 4.13 Thin-Cartilage Auricular Backlit SSS Translucency (`BFAC0001` ear UV band -> ruby-crimson rim glow!)
    float earAdu = abs(vUv.x - 0.5);
    float earThin = (uHasProcSkinMaps == 1 && (vUv.x + vUv.y) > 0.002)
        ? (smoothstep(0.220, 0.232, earAdu) * smoothstep(0.405, 0.450, vUv.y) * (1.0 - smoothstep(0.640, 0.685, vUv.y)))
        : 0.0;
    float earTransKey = pow(clamp(dot(v, -lKey + nGeoSafe * 0.42), 0.0, 1.0), 2.2) * earThin;
    float earTransRim = pow(clamp(dot(v, -lRim + nGeoSafe * 0.42), 0.0, 1.0), 2.0) * earThin;
    vec3 earRubyCol   = mix(vec3(0.96, 0.22, 0.08), vec3(0.42, 0.10, 0.04), clamp(uSkinPigment.x * 2.2, 0.0, 1.0));
    sssContrib = ((bandRgb * mix(vec3(1.0), softSssTint, 0.44) * 0.44
                + softSssTint * (termPeak * 0.08 + backScatter * 0.48)) * keyIrr
                + softSssTint * max(0.0, fillWrap) * 0.16 * fillIrr
                + earRubyCol * (earTransKey * keyIrr * 0.55 + earTransRim * rimIrr * 0.72)) * aoSss;
  }

  vec3 f0 = mix(vec3(f0Scalar), baseCol, metallic);
  // Stage 4.32 (v133) Physical Cavity-Gated Fill, Grazing-Gated Rim & Lagarde (2014) Specular Micro-Occlusion:
  // Eliminates flat fill/rim wash and milky IBL reflection bleed inside nostrils, eyelids, lips, ears & hair roots!
  float fillVis = 0.30 + 0.70 * bakedAo;
  float rimVis  = (0.22 + 0.78 * bakedAo * bakedAo) * (0.38 + 0.62 * pow(1.0 - ndv, 1.30));
  vec3 specKey, specFill, specRim;
  if (anisoActive > 0.5) {
    // Re-orthogonalize fiber tangent after normal-map perturbation for exact energy-conserving Anisotropic GGX!
    vec3 tAp = anisoT - n * dot(anisoT, n);
    vec3 tA = (dot(tAp, tAp) > 1e-5) ? normalize(tAp) : normalize(anisoT);
    vec3 bA = normalize(cross(n, tA));
    specKey  = evalAnisoGGX(n, v, lKey,  tA, bA, anisoRoughT, anisoRoughB, f0) * keyIrr * shadow;
    specFill = evalAnisoGGX(n, v, lFill, tA, bA, anisoRoughT, anisoRoughB, f0) * fillIrr * (0.78 * fillVis);
    specRim  = evalAnisoGGX(n, v, lRim,  tA, bA, anisoRoughT, anisoRoughB, f0) * rimIrr  * rimVis;
  } else if (skinDualMix > 0.01) {
    // Jimenez (2015) Energy-Conserving Dual-Lobe Skin Specular (sharp oily sebum + broad velvety keratin)
    // modulated by physical micro-cavity specular occlusion (`skinSpecOcc`) so pores & sulci NEVER shine!
    vec3 kL1 = evalGGX(n, v, lKey, rough, f0);
    vec3 kL2 = evalGGX(n, v, lKey, skinDualRough2, f0);
    vec3 fL1 = evalGGX(n, v, lFill, rough, f0);
    vec3 fL2 = evalGGX(n, v, lFill, skinDualRough2, f0);
    vec3 rL1 = evalGGX(n, v, lRim, rough, f0);
    vec3 rL2 = evalGGX(n, v, lRim, skinDualRough2, f0);
    specKey  = mix(kL1, kL2, skinDualMix) * keyIrr * shadow * skinSpecOcc;
    specFill = mix(fL1, fL2, skinDualMix) * fillIrr * (0.75 * fillVis) * skinSpecOcc;
    specRim  = mix(rL1, rL2, skinDualMix) * rimIrr * rimVis * skinSpecOcc;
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
  vec3 iblDiff = evalStudioIBL(n, 0.96, lKey, uLightPreset);
  vec3 iblSpec = evalStudioIBL(reflDir, rough, lKey, uLightPreset);
  vec3 iblCoat = evalStudioIBL(reflect(-v, n), coatRough, lKey, uLightPreset);
  vec3 fresIbl = f0 + (max(vec3(1.0 - rough), f0) - f0) * pow(1.0 - ndv, 5.0);
  float fresCoat = (0.04 + 0.96 * pow(1.0 - ndv, 5.0)) * coat;
  float specOccIbl = clamp(pow(ndv + bakedAo, exp2(-16.0 * rough - 1.0)) - 1.0 + bakedAo, 0.0, 1.0);
  float coatOccIbl = clamp(pow(ndv + bakedAo, exp2(-16.0 * coatRough - 1.0)) - 1.0 + bakedAo, 0.0, 1.0);

  vec3 kDiff = (1.0 - fresIbl) * (1.0 - fresCoat * 0.40) * (1.0 - metallic);
  // Translucent pearlescent epimysial velvet sheen on grazing angles (replaces harsh plastic clearcoat!)
  float isSoftTissue = step(35.5, vMat) * (1.0 - step(41.5, vMat));
  float sheenAmt = max(epimysSheen, 0.12 * isSoftTissue);
  vec3 sheenTint = (epimysSheen > 0.01) ? epimysCol : mix(vec3(0.94, 0.82, 0.78), sssTint, 0.35);
  vec3 sheenCol = sheenTint * pow(1.0 - ndv, 3.1) * sheenAmt *
                  (keyIrr * (0.30 + 0.70 * shadow) * 0.42 + rimIrr * 0.52 + fillIrr * 0.28) * (0.42 + 0.58 * bakedAo);
  vec3 directDiff = (baseCol / PI) * (keyIrr * ndlKey * shadow + fillIrr * ndlFill * (0.92 * fillVis) + rimIrr * ndlRim * (0.46 * rimVis) + sssContrib);
  vec3 envDiff    = baseCol * iblDiff * (0.24 * bakedAo + 0.06);
  vec3 envSpec    = (iblSpec * fresIbl * specOccIbl + iblCoat * fresCoat * (0.42 * coatOccIbl)) * skinSpecOcc;
  // Vellus Peach-Fuzz micro-hair retro-reflective grazing halo along cheeks, jawline & nasal ridge!
  if (skinPeachFuzz > 0.005) {
    float fuzzRim = pow(1.0 - ndv, 3.6) * skinPeachFuzz * (0.40 + 0.60 * bakedAo);
    float lightWrapF = clamp(dot(nGeoSafe, lKey) * 0.55 + 0.45, 0.15, 1.0);
    sheenCol += skinPeachCol * fuzzRim * (keyIrr * lightWrapF * (0.28 + 0.72 * shadow) * 0.38 + rimIrr * 0.58 + fillIrr * 0.24);
  }

  // Stage 4.8 (v117) Full Chiang (2016) R/TT/TRT + Zinke (2008) Dual Scattering Multi-Bounce Hair BRDF (> HairWorks!):
  // Evaluates longitudinal cuticle-shifted Gaussians M_p(theta_h), azimuthal Fresnel/transmission/caustic N_p(phi),
  // Beer-Lambert cortex absorption, and warm multi-bounce Dual Scattering across ALL 3 studio lights (Key, Fill, Rim)!
  vec3 hairSpecExtra = vec3(0.0);
  if (vMat > 185.5 && vMat < 187.5) {
    // Suppress isotropic GGX + flat Lambertian diffuse so physical fiber scattering governs energy cleanly
    specKey *= 0.06; specFill *= 0.05; specRim *= 0.05; envSpec *= 0.18; sheenCol *= 0.12;
    directDiff *= 0.24; envDiff *= 0.72;
    bool isGrayH = (vMat > 186.5);
    vec3 tH = normalize(anisoT);
    float hairBeta = clamp(mix(0.28, uHairParams.z, step(0.005, uHairColor.x + uHairColor.y + uHairColor.z)), 0.16, 0.48);
    float alphaRad = radians(clamp(mix(3.6, uHairParams.w, step(0.005, uHairColor.x + uHairColor.y + uHairColor.z)), 2.0, 6.0));
    float sinThO = clamp(dot(tH, v), -0.995, 0.995);
    float thO    = asin(sinThO);
    vec3 vPerp   = v - tH * sinThO;
    float vPerpL = max(1e-4, length(vPerp));
    vec3 hairAlb = isGrayH ? vec3(0.68, 0.70, 0.74) : clamp(baseCol * 1.35 + vec3(0.012), vec3(0.015), vec3(0.88));
    // Zinke (2008) Dual Scattering optical depth proxy (`nDepth` higher inside shadowed roots -> warm rich multi-bounce!)
    float nDepth = mix(2.1, 0.15, clamp(bakedAo, 0.0, 1.0));
    vec3 aF      = clamp(sqrt(hairAlb) * 0.85 + vec3(0.05), vec3(0.05), vec3(0.92));
    vec3 tGlobal = pow(aF, vec3(nDepth * 0.62));
    float vR     = max(0.012, hairBeta * hairBeta * 0.30);
    float vTT    = max(0.010, hairBeta * hairBeta * 0.20);
    float vTRT   = max(0.032, hairBeta * hairBeta * 1.25);

    vec3 lDirs[3]; lDirs[0] = lKey; lDirs[1] = lFill; lDirs[2] = lRim;
    vec3 lIrrs[3]; lIrrs[0] = keyIrr * (0.28 + 0.72 * shadow); lIrrs[1] = fillIrr * 0.82; lIrrs[2] = rimIrr * 0.95;
    for (int li = 0; li < 3; ++li) {
      vec3 lD = lDirs[li];
      float sinThI = clamp(dot(tH, lD), -0.995, 0.995);
      float thI    = asin(sinThI);
      float thH    = 0.5 * (thI + thO);
      float thD    = 0.5 * (thO - thI);
      float cosThD = max(0.10, cos(thD));
      vec3 lPerp   = lD - tH * sinThI;
      float cosPhi = clamp(dot(lPerp, vPerp) / max(1e-4, length(lPerp) * vPerpL), -1.0, 1.0);
      float cosHPhi = sqrt(clamp(0.5 + 0.5 * cosPhi, 0.0, 1.0));
      float fR      = 0.0465 + 0.9535 * pow(1.0 - clamp(cosThD * cosHPhi, 0.0, 1.0), 5.0);
      // Longitudinal Marschner/Chiang Gaussians shifted by cuticle scale tilt `alpha`
      float mR   = exp(-((thH - alphaRad) * (thH - alphaRad)) / (2.0 * vR))   / max(0.22, sqrt(6.283185 * vR));
      float mTT  = exp(-((thH + 0.5 * alphaRad) * (thH + 0.5 * alphaRad)) / (2.0 * vTT)) / max(0.20, sqrt(6.283185 * vTT));
      float mTRT = exp(-((thH + 1.5 * alphaRad) * (thH + 1.5 * alphaRad)) / (2.0 * vTRT)) / max(0.28, sqrt(6.283185 * vTRT));
      // Azimuthal scattering + Marschner caustic glint peak near phi ~ 50 deg
      float nR   = 0.25 * cosHPhi;
      float nTT  = exp(-3.65 * cosPhi - 3.98) * 1.45;
      float nTRT = 0.14 + 0.26 * exp(-6.5 * (cosPhi - 0.62) * (cosPhi - 0.62));
      // Beer-Lambert cortex transmission
      vec3 attTT  = pow(hairAlb, vec3(0.78 / cosThD));
      vec3 attTRT = attTT * attTT;
      // Single-scattering fiber lobes (R crisp cuticle specular + TT warm backlit translucent halo + TRT tinted caustic)
      vec3 fSingle = vec3(0.95, 0.97, 1.00) * (fR * mR * nR * 0.34)
                   + attTT  * ((1.0 - fR) * (1.0 - fR) * mTT * nTT * 0.56)
                   + attTRT * ((1.0 - fR) * (1.0 - fR) * fR * mTRT * nTRT * 2.55);
      // Zinke (2008) Dual Scattering multi-bounce local scatter (keeps blonde/auburn/silver luminous & rich!)
      float wrapL = clamp(dot(n, lD) * 0.55 + 0.45, 0.08, 1.0);
      vec3 fDual  = (hairAlb * tGlobal * wrapL * 0.46) / PI;
      hairSpecExtra += (fSingle * (0.36 + 0.64 * bakedAo) + fDual * (0.45 + 0.55 * bakedAo)) * lIrrs[li];
    }
  }

  vec3 diffHdr = kDiff * (directDiff + envDiff) * uExposure;
  vec3 specHdr = (specKey + specFill + specRim + coatSpec + envSpec + sheenCol + hairSpecExtra) * uExposure;
  vec3 hdrCol = diffHdr + specHdr;
  // Encode Jimenez (2015) SSSSS diffusion strength in fragColor.a strictly for HumanSkin, LipMucosa & Oral/Tongue Mucosa
  // so eyes, hair, lashes, fabrics & hardware stay 100% razor-sharp!
  float sssMask = (vMat > 40.5 && vMat < 41.5) ? clamp(sss, 0.22, 1.0)
                : ((vMat > 43.5 && vMat < 44.5) ? 0.85
                : ((vMat > 200.5 && vMat < 204.5) ? 0.88 : 0.0));
  if (uDirectOut == 1) {
    fragColor = vec4(agxToneMap(hdrCol), 1.0);
    fragSpec  = vec4(0.0, 0.0, 0.0, 1.0);
  } else if (uSplitSss == 1) {
    fragColor = vec4(clamp(diffHdr * uHdrEncode, 0.0, 65000.0), sssMask);
    fragSpec  = vec4(clamp(specHdr * uHdrEncode, 0.0, 65000.0), 1.0);
  } else {
    fragColor = vec4(clamp(hdrCol * uHdrEncode, 0.0, 65000.0), 0.0);
    fragSpec  = vec4(0.0, 0.0, 0.0, 1.0);
  }
  vec3 nView = normalize(mat3(uView) * nGeoSafe);
  if (nView.z < 0.14) nView = normalize(vec3(nView.xy, 0.14));
  fragNorm = vec4(nView * 0.5 + 0.5, 1.0);
}
)GLSL";

constexpr const char* kQuadVs = R"GLSL(#version 300 es
const vec2 P[3] = vec2[3](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
out vec2 vUv;
void main() {
  vUv = P[gl_VertexID] * 0.5 + 0.5;
  gl_Position = vec4(P[gl_VertexID], 0.9999, 1.0);
}
)GLSL";

constexpr const char* kBgFs = R"GLSL(#version 300 es
precision highp float;
in vec2 vUv;
uniform int uLightPreset;
uniform float uExposure;
uniform float uHdrEncode;
layout(location=0) out vec4 fragColor;
layout(location=1) out vec4 fragNorm;
layout(location=2) out vec4 fragSpec;
void main() {
  vec2 ctr = vUv - vec2(0.50, 0.56);
  float r = length(ctr * vec2(1.15, 0.92));
  float spot = exp(-r * r * 2.45);
  float vGrad = smoothstep(0.0, 1.0, vUv.y);
  vec3 bgEdge, bgCenter, bgTop;
  if (uLightPreset == 1) {
    bgEdge = vec3(0.005, 0.004, 0.003); bgCenter = vec3(0.036, 0.026, 0.017); bgTop = vec3(0.010, 0.008, 0.006);
  } else if (uLightPreset == 2) {
    bgEdge = vec3(0.007, 0.012, 0.020); bgCenter = vec3(0.042, 0.062, 0.088); bgTop = vec3(0.014, 0.022, 0.034);
  } else if (uLightPreset == 3) {
    bgEdge = vec3(0.54, 0.56, 0.60); bgCenter = vec3(1.18, 1.20, 1.24); bgTop = vec3(0.84, 0.87, 0.91);
  } else if (uLightPreset == 4) {
    bgEdge = vec3(0.055, 0.068, 0.078); bgCenter = vec3(0.185, 0.210, 0.232); bgTop = vec3(0.125, 0.148, 0.172);
  } else if (uLightPreset == 5) {
    bgEdge = vec3(0.024, 0.026, 0.038); bgCenter = vec3(0.148, 0.106, 0.076); bgTop = vec3(0.045, 0.062, 0.098);
  } else if (uLightPreset == 6) {
    bgEdge = vec3(0.026, 0.028, 0.030); bgCenter = vec3(0.105, 0.108, 0.104); bgTop = vec3(0.060, 0.068, 0.078);
  } else {
    bgEdge = vec3(0.006, 0.008, 0.012); bgCenter = vec3(0.038, 0.044, 0.056); bgTop = vec3(0.012, 0.015, 0.022);
  }
  vec3 col = mix(mix(bgEdge, bgTop, vGrad * 0.55), bgCenter, spot * 0.92) * uExposure;
  fragColor = vec4(col * uHdrEncode, 0.0);
  fragNorm = vec4(0.5, 0.5, 1.0, 0.0);
  fragSpec = vec4(0.0, 0.0, 0.0, 1.0);
}
)GLSL";

constexpr const char* kFloorVs = R"GLSL(#version 300 es
layout(location=0) in vec2 aXZ;
uniform mat4 uMvp;
uniform float uFloorY;
out vec3 vWorldPos;
void main() {
  vWorldPos = vec3(aXZ.x, uFloorY, aXZ.y);
  gl_Position = uMvp * vec4(vWorldPos, 1.0);
}
)GLSL";

constexpr const char* kFloorFs = R"GLSL(#version 300 es
precision highp float;
precision highp sampler2D;
in vec3 vWorldPos;
uniform mat4 uView;
uniform mat4 uLightVP;
uniform sampler2D uShadowMap;
uniform int uUseShadow;
uniform float uShadowTexel;
uniform float uShadowHalf;
uniform vec3 uCamPos;
uniform vec3 uKeyDir;
uniform int uLightPreset;
uniform int uShowGrid;
uniform float uExposure;
uniform float uHdrEncode;
layout(location=0) out vec4 fragColor;
layout(location=1) out vec4 fragNorm;
layout(location=2) out vec4 fragSpec;
float ign(vec2 xy) { return fract(52.9829189 * fract(dot(xy, vec2(0.06711056, 0.00583715)))); }
float evalFloorShadow(vec3 wPos) {
  if (uUseShadow == 0) return 1.0;
  float shH = (uShadowHalf > 0.05) ? uShadowHalf : 1.16;
  vec4 ls = uLightVP * vec4(wPos + vec3(0.0, 0.0022 * shH, 0.0), 1.0);
  vec3 proj = ls.xyz / ls.w * 0.5 + 0.5;
  if (proj.x < 0.002 || proj.x > 0.998 || proj.y < 0.002 || proj.y > 0.998 || proj.z > 0.999) return 1.0;
  float angle = ign(gl_FragCoord.xy) * 6.2831853;
  mat2 rot = mat2(cos(angle), -sin(angle), sin(angle), cos(angle));
  float lightSoft = (uLightPreset == 4 || uLightPreset == 3) ? 1.42 : ((uLightPreset == 1 || uLightPreset == 5) ? 0.78 : 1.00);
  float searchRad = uShadowTexel * clamp(10.0 * lightSoft / clamp(shH, 0.24, 1.16), 4.0, 24.0);
  float bSum = 0.0, bCnt = 0.0;
  for (int i = 0; i < 8; ++i) {
    float fi = float(i);
    vec2 off = rot * (vec2(cos(fi * 2.39996323), sin(fi * 2.39996323)) * (sqrt((fi + 0.5) / 8.0) * searchRad));
    float dS = texture(uShadowMap, proj.xy + off).r;
    if (dS < proj.z - 0.00055) { bSum += dS; bCnt += 1.0; }
  }
  if (bCnt < 0.5) return 1.0;
  float receiverDist = max(0.0, proj.z - (bSum / bCnt)) * 6.3;
  float penTex = clamp((receiverDist * 0.16 * lightSoft) / max(2.0 * shH * uShadowTexel, 1e-6), 1.25, 18.0);
  float rad = uShadowTexel * penTex, lit = 0.0;
  for (int i = 0; i < 16; ++i) {
    float fi = float(i);
    vec2 off = rot * (vec2(cos(fi * 2.39996323), sin(fi * 2.39996323)) * (sqrt((fi + 0.5) / 16.0) * rad));
    lit += (proj.z - 0.00055 <= texture(uShadowMap, proj.xy + off).r) ? 1.0 : 0.0;
  }
  return lit / 16.0;
}
void main() {
  float r = length(vWorldPos.xz);
  float fade = 1.0 - smoothstep(1.35, 3.85, r);
  if (fade < 0.003) discard;
  vec3 lKey = normalize(uKeyDir), v = normalize(uCamPos - vWorldPos), n = vec3(0.0, 1.0, 0.0);
  float sh = evalFloorShadow(vWorldPos);
  vec3 flBase, gridCol, majorCol, keyCol;
  if (uLightPreset == 1) {
    flBase = vec3(0.026, 0.020, 0.014); gridCol = vec3(0.07, 0.055, 0.04); majorCol = vec3(0.18, 0.13, 0.08); keyCol = vec3(1.4, 1.12, 0.80);
  } else if (uLightPreset == 2) {
    flBase = vec3(0.028, 0.042, 0.060); gridCol = vec3(0.08, 0.12, 0.18); majorCol = vec3(0.18, 0.30, 0.44); keyCol = vec3(1.25, 1.35, 1.48);
  } else if (uLightPreset == 3) {
    flBase = vec3(0.96, 0.98, 1.01); gridCol = vec3(0.62, 0.66, 0.72); majorCol = vec3(0.38, 0.46, 0.56); keyCol = vec3(1.15, 1.12, 1.08);
  } else if (uLightPreset == 4) {
    flBase = vec3(0.115, 0.118, 0.114); gridCol = vec3(0.22, 0.24, 0.26); majorCol = vec3(0.34, 0.40, 0.48); keyCol = vec3(1.26, 1.26, 1.30);
  } else if (uLightPreset == 5) {
    flBase = vec3(0.064, 0.052, 0.044); gridCol = vec3(0.16, 0.12, 0.09); majorCol = vec3(0.38, 0.25, 0.14); keyCol = vec3(1.65, 1.16, 0.70);
  } else if (uLightPreset == 6) {
    flBase = vec3(0.068, 0.066, 0.062); gridCol = vec3(0.15, 0.15, 0.14); majorCol = vec3(0.30, 0.28, 0.24); keyCol = vec3(1.36, 1.28, 1.18);
  } else {
    flBase = vec3(0.024, 0.028, 0.038); gridCol = vec3(0.068, 0.086, 0.12); majorCol = vec3(0.15, 0.24, 0.36); keyCol = vec3(1.32, 1.22, 1.08);
  }
  float spec = pow(max(0.0, dot(n, normalize(lKey + v))), 32.0) * 0.075 * sh;
  vec3 col = flBase * (0.36 + 0.74 * exp(-r * r * 0.52) * (0.20 + 0.80 * sh)) + keyCol * spec;
  if (uShowGrid == 1) {
    vec2 g = vWorldPos.xz / 0.25;
    vec2 line = abs(fract(g - 0.5) - 0.5) / max(fwidth(g), vec2(1e-4));
    float minorMask = 1.0 - min(min(line.x, line.y), 1.0);
    vec2 maj = abs(vWorldPos.xz) / max(fwidth(vWorldPos.xz), vec2(1e-4));
    float majorMask = 1.0 - min(min(maj.x, maj.y), 1.0);
    float gFade = 1.0 - smoothstep(0.85, 2.75, r);
    col = mix(col, gridCol, minorMask * 0.36 * gFade * (0.45 + 0.55 * sh));
    col = mix(col, majorCol, majorMask * 0.55 * gFade);
  }
  fragColor = vec4(col * uExposure * uHdrEncode, fade);
  fragNorm = vec4(normalize(mat3(uView) * n) * 0.5 + 0.5, 0.55 * fade);
  fragSpec = vec4(0.0, 0.0, 0.0, fade);
}
)GLSL";

constexpr const char* kSsaoFs = R"GLSL(#version 300 es
precision highp float;
precision highp sampler2D;
in vec2 vUv;
uniform sampler2D uDepthTex;
uniform sampler2D uNormTex;
uniform sampler2D uColorTex;
uniform mat4 uProj;
uniform mat4 uInvProj;
uniform float uRadiusMicro;
uniform float uRadiusMacro;
uniform float uStrength;
uniform vec3 uKeyDirView;
uniform int uUseSsgi;
uniform float uHdrDecode;
layout(location=0) out vec4 fragColor;
layout(location=1) out vec4 fragGi;
float ign(vec2 xy) { return fract(52.9829189 * fract(dot(xy, vec2(0.06711056, 0.00583715)))); }
vec3 viewPosFromDepth(vec2 uv, float d) {
  vec4 vp = uInvProj * vec4(uv * 2.0 - 1.0, d * 2.0 - 1.0, 1.0);
  return vp.xyz / vp.w;
}
void main() {
  float d0 = texture(uDepthTex, vUv).r;
  if (d0 >= 0.99992) { fragColor = vec4(1.0); fragGi = vec4(0.0); return; }
  vec4 nData = texture(uNormTex, vUv);
  if (nData.a < 0.05) { fragColor = vec4(1.0); fragGi = vec4(0.0); return; }
  vec3 p0 = viewPosFromDepth(vUv, d0);
  vec3 n0 = normalize(nData.xyz * 2.0 - 1.0);
  vec3 up = abs(n0.z) < 0.92 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
  vec3 t1 = normalize(cross(up, n0)), t2 = cross(n0, t1);
  float jitter = ign(gl_FragCoord.xy);
  float rotA = jitter * 6.2831853, occ = 0.0;
  vec3 giSum = vec3(0.0);
  float dec = max(uHdrDecode, 1e-4);
  for (int i = 0; i < 16; ++i) {
    float fi = float(i);
    bool isMacro = (i >= 8);
    float rad = isMacro ? uRadiusMacro : uRadiusMicro;
    float th = fi * 2.39996323 + rotA;
    float rH = sqrt((fi + 0.5) / 16.0) * (isMacro ? 1.0 : 0.85);
    float zH = 0.14 + 0.84 * fract(fi * 0.61803399 + rotA * 0.15915);
    vec3 dir = normalize(t1 * (cos(th) * rH) + t2 * (sin(th) * rH) + n0 * zH);
    vec3 sp = p0 + dir * (rad * (0.28 + 0.72 * fract(fi * 0.381966 + rotA * 0.11)));
    vec4 sc = uProj * vec4(sp, 1.0);
    vec2 suv = (sc.xy / sc.w) * 0.5 + 0.5;
    if (suv.x <= 0.002 || suv.x >= 0.998 || suv.y <= 0.002 || suv.y >= 0.998) continue;
    float sd = texture(uDepthTex, suv).r;
    if (sd >= 0.99992) continue;
    vec3 diff = viewPosFromDepth(suv, sd) - p0;
    float dist = length(diff);
    float rangeW = 1.0 - smoothstep(rad * 0.55, rad * 1.45, dist);
    float grazing = 1.0 - clamp(n0.z, 0.0, 1.0);
    float bias = (isMacro ? 0.09 : 0.06) + 0.16 * grazing;
    vec3 diffN = diff / max(dist, 1e-4);
    float cosN = dot(n0, diffN);
    occ += smoothstep(bias, 0.44, cosN) * rangeW * (isMacro ? 0.85 : 1.15);
    // Stage 4.32 (v133) Half-Res Hemisphere-Integrated Multi-Bounce SSGI (real-scene warm skin & garment color bleed!)
    if (uUseSsgi == 1 && rangeW > 0.01 && cosN > 0.04) {
      vec3 nsRaw = texture(uNormTex, suv).xyz * 2.0 - 1.0;
      float nsL = length(nsRaw);
      vec3 ns = (nsL > 1e-4) ? (nsRaw / nsL) : -diffN;
      float faceBack = smoothstep(-0.12, 0.48, dot(ns, -diffN));
      vec3 sRad = min(texture(uColorTex, suv).rgb * dec, vec3(2.4));
      giSum += sRad * (cosN * rangeW * (0.30 + 0.70 * faceBack) * (isMacro ? 1.18 : 0.82));
    }
  }
  float grazeFade = smoothstep(0.12, 0.34, clamp(n0.z, 0.0, 1.0));
  float linDepth = clamp(-p0.z * 0.125, 0.0, 1.0);

  // Stage 4.20 (v125) Screen-Space Directional Contact Shadows (2..36 mm micro-raymarch along key light):
  // Casts crisp photographic contact shadows under eyelashes, hair bangs, eyeglass rims, collars, lapels & nose wings!
  float contactVis = 1.0;
  float kLen2 = dot(uKeyDirView, uKeyDirView);
  if (kLen2 > 0.25) {
    vec3 kDir = uKeyDirView * inversesqrt(kLen2);
    float ndl = dot(n0, kDir);
    if (ndl > 0.02) {
      float rayScale = clamp(-p0.z * 0.28, 0.38, 1.35);
      float maxLen = 0.036 * rayScale;
      float csOcc = 0.0;
      vec3 rOrig = p0 + n0 * (0.0010 * rayScale);
      for (int s = 0; s < 12; ++s) {
        float frac = (float(s) + 0.35 + 0.60 * jitter) / 12.0;
        float tLen = maxLen * (frac * frac * 0.55 + frac * 0.45);
        vec3 rp = rOrig + kDir * tLen;
        vec4 rc = uProj * vec4(rp, 1.0);
        vec2 ruv = (rc.xy / rc.w) * 0.5 + 0.5;
        if (ruv.x <= 0.003 || ruv.x >= 0.997 || ruv.y <= 0.003 || ruv.y >= 0.997) break;
        float sd = texture(uDepthTex, ruv).r;
        if (sd >= 0.99992) continue;
        vec3 sp = viewPosFromDepth(ruv, sd);
        // Right-handed OpenGL view space (-Z forward): closer occluder has larger sp.z -> dz > 0!
        float dz = sp.z - rp.z;
        float tMin = max(0.00075 * rayScale, tLen * 0.065);
        float tMax = max(0.015 * rayScale, tLen * 0.62);
        if (dz > tMin && dz < tMax) {
          float depthFade = 1.0 - smoothstep(tMax * 0.52, tMax, dz);
          float distFade  = 1.0 - smoothstep(0.62, 1.0, frac);
          csOcc = max(csOcc, depthFade * distFade);
        }
      }
      contactVis = clamp(1.0 - csOcc * 0.56 * smoothstep(0.02, 0.18, ndl) * nData.a * grazeFade, 0.38, 1.0);
    }
  }

  fragColor = vec4(clamp(1.0 - (occ / 16.0) * 1.90 * uStrength * nData.a * grazeFade, 0.16, 1.0), linDepth, contactVis, 1.0);
  fragGi = vec4(clamp((giSum / 16.0) * nData.a * grazeFade, vec3(0.0), vec3(4.0)) / dec, 1.0);
}
)GLSL";

constexpr const char* kSsaoBlurFs = R"GLSL(#version 300 es
precision highp float;
precision highp sampler2D;
in vec2 vUv;
uniform sampler2D uAoTex;
uniform sampler2D uGiTex;
uniform int uUseSsgi;
uniform vec2 uDir;
layout(location=0) out vec4 fragColor;
layout(location=1) out vec4 fragGi;
void main() {
  vec3 c = texture(uAoTex, vUv).rgb;
  float sum = c.r * 0.227027, wSum = 0.227027;
  float sumC = c.b * 0.42, wSumC = 0.42;
  vec3 gC = (uUseSsgi == 1) ? texture(uGiTex, vUv).rgb : vec3(0.0);
  vec3 giSum = gC * 0.227027;
  const float W[4] = float[4](0.1945946, 0.1216216, 0.054054, 0.016216);
  const float WC[2] = float[2](0.21, 0.08);
  for (int i = 1; i <= 4; ++i) {
    vec2 off = uDir * float(i);
    vec3 s1 = texture(uAoTex, vUv + off).rgb, s2 = texture(uAoTex, vUv - off).rgb;
    float e1 = exp(-abs(s1.g - c.g) * 140.0) * W[i - 1];
    float e2 = exp(-abs(s2.g - c.g) * 140.0) * W[i - 1];
    sum += s1.r * e1 + s2.r * e2; wSum += e1 + e2;
    if (uUseSsgi == 1) {
      giSum += texture(uGiTex, vUv + off).rgb * e1 + texture(uGiTex, vUv - off).rgb * e2;
    }
    if (i <= 2) {
      float ec1 = exp(-abs(s1.g - c.g) * 260.0) * WC[i - 1];
      float ec2 = exp(-abs(s2.g - c.g) * 260.0) * WC[i - 1];
      sumC += s1.b * ec1 + s2.b * ec2; wSumC += ec1 + ec2;
    }
  }
  fragColor = vec4(sum / max(wSum, 1e-4), c.g, sumC / max(wSumC, 1e-4), 1.0);
  fragGi = vec4(giSum / max(wSum, 1e-4), 1.0);
}
)GLSL";

constexpr const char* kBloomExtractFs = R"GLSL(#version 300 es
precision highp float;
precision highp sampler2D;
in vec2 vUv;
uniform sampler2D uColorTex;
uniform float uHdrDecode;
out vec4 fragColor;
void main() {
  vec3 c = texture(uColorTex, vUv).rgb * uHdrDecode;
  float br = max(c.r, max(c.g, c.b));
  fragColor = vec4(c * smoothstep(0.82, 1.65, br) * 0.65 / uHdrDecode, 1.0);
}
)GLSL";

constexpr const char* kBloomBlurFs = R"GLSL(#version 300 es
precision highp float;
precision highp sampler2D;
in vec2 vUv;
uniform sampler2D uTex;
uniform vec2 uDir;
out vec4 fragColor;
void main() {
  vec3 sum = texture(uTex, vUv).rgb * 0.227027;
  const float W[4] = float[4](0.1945946, 0.1216216, 0.054054, 0.016216);
  for (int i = 1; i <= 4; ++i) {
    vec2 off = uDir * (float(i) * 1.45);
    sum += (texture(uTex, vUv + off).rgb + texture(uTex, vUv - off).rgb) * W[i - 1];
  }
  fragColor = vec4(sum, 1.0);
}
)GLSL";

constexpr const char* kPostFs = R"GLSL(#version 300 es
precision highp float;
precision highp sampler2D;
in vec2 vUv;
uniform sampler2D uColorTex;
uniform sampler2D uAoTex;
uniform sampler2D uBloomTex;
uniform sampler2D uDepthTex;
uniform sampler2D uGiTex;
uniform vec2 uInvRes;
uniform float uHdrDecode;
uniform int uUseSsao;
uniform int uUseSsgi;
uniform float uSsgiStrength;
uniform float uBloomStrength;
uniform int uLightPreset;
uniform mat4 uInvProj;
uniform float uDofStrength;
uniform float uFocusDepth;
uniform float uFilmGrain;
out vec4 fragColor;
float hash12(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}
float linDepthFromNdc(vec2 uv) {
  float d = texture(uDepthTex, uv).r;
  if (d >= 0.99992) return 18.0;
  vec4 vp = uInvProj * vec4(uv * 2.0 - 1.0, d * 2.0 - 1.0, 1.0);
  return max(0.04, -vp.z / max(abs(vp.w), 1e-5));
}
vec3 multiBounceAO(float vis, vec3 albedo) {
  vec3 a =  2.0404 * albedo - 0.3324;
  vec3 b = -4.7951 * albedo + 0.6417;
  vec3 c =  2.7552 * albedo + 0.6903;
  return max(vec3(vis), ((vis * a + b) * vis + c) * vis);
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
vec3 sampleHdrLit(vec2 uv) {
  vec3 hdr = texture(uColorTex, uv).rgb * uHdrDecode;
  if (uUseSsao == 1 && texture(uDepthTex, uv).r < 0.9999) {
    vec3 aoData = texture(uAoTex, uv).rgb;
    float ao = aoData.r;
    float cs = clamp(aoData.b, 0.36, 1.0);
    vec3 approxAlb = clamp(hdr / max(0.35, max(hdr.r, max(hdr.g, hdr.b))) * 0.78, vec3(0.18), vec3(0.92));
    // Multi-bounce ambient occlusion + Stage 4.20 warm subsurface-tinted directional contact shadow!
    vec3 csTint = mix(clamp(vec3(0.38, 0.24, 0.19) + approxAlb * 0.34, vec3(0.28), vec3(0.78)), vec3(1.0), cs);
    hdr *= multiBounceAO(ao, approxAlb) * csTint;
    // Stage 4.32 (v133) Multi-Bounce Screen-Space Global Illumination (warm skin/collar/chin bounce into shadow cavities!)
    if (uUseSsgi == 1 && uSsgiStrength > 0.001) {
      vec3 giIrr = texture(uGiTex, uv).rgb * uHdrDecode;
      vec3 bounceAlb = clamp(hdr / max(0.18, max(hdr.r, max(hdr.g, hdr.b))) * 0.72, vec3(0.16), vec3(0.86));
      float giCav = smoothstep(0.14, 0.42, ao);
      hdr += bounceAlb * giIrr * (uSsgiStrength * giCav);
    }
  }
  if (uBloomStrength > 0.001) hdr += texture(uBloomTex, uv).rgb * uHdrDecode * uBloomStrength;
  return hdr;
}
vec3 sampleComposite(vec2 uv) {
  vec3 hdr = sampleHdrLit(uv);
  // Stage 4.7 (v116) Optional Depth-Aware 12-Tap Vogel-Disk Thin-Lens Optical Bokeh (85mm f/2.0 portrait optics!)
  if (uDofStrength > 0.005) {
    float zC = linDepthFromNdc(uv);
    float coc = clamp(abs(zC - uFocusDepth) / max(0.08, uFocusDepth) * uDofStrength * 14.0, 0.0, 7.5);
    if (coc > 0.35) {
      float rot = hash12(uv / max(uInvRes, vec2(1e-5))) * 6.2831853;
      vec3 acc = hdr;
      float wSum = 1.0;
      for (int i = 0; i < 12; ++i) {
        float fi = float(i);
        float r = sqrt((fi + 0.5) / 12.0) * coc;
        float th = fi * 2.39996323 + rot;
        vec2 suv = clamp(uv + vec2(cos(th), sin(th)) * r * uInvRes, vec2(0.001), vec2(0.999));
        float zS = linDepthFromNdc(suv);
        // Prevent sharp foreground face from leaking onto blurry background (and vice versa!)
        float cocS = clamp(abs(zS - uFocusDepth) / max(0.08, uFocusDepth) * uDofStrength * 14.0, 0.0, 7.5);
        float w = (zS >= zC - 0.025) ? 1.0 : smoothstep(0.25, 1.5, cocS);
        acc += sampleHdrLit(suv) * w;
        wSum += w;
      }
      hdr = acc / max(wSum, 1e-4);
    }
  }
  return agxToneMap(hdr);
}
void main() {
  vec3 cM = sampleComposite(vUv);
  vec3 cNW = sampleComposite(vUv + vec2(-uInvRes.x, -uInvRes.y));
  vec3 cNE = sampleComposite(vUv + vec2( uInvRes.x, -uInvRes.y));
  vec3 cSW = sampleComposite(vUv + vec2(-uInvRes.x,  uInvRes.y));
  vec3 cSE = sampleComposite(vUv + vec2( uInvRes.x,  uInvRes.y));
  const vec3 LUMA = vec3(0.299, 0.587, 0.114);
  float lM = dot(cM, LUMA), lNW = dot(cNW, LUMA), lNE = dot(cNE, LUMA), lSW = dot(cSW, LUMA), lSE = dot(cSE, LUMA);
  float lMin = min(lM, min(min(lNW, lNE), min(lSW, lSE)));
  float lMax = max(lM, max(max(lNW, lNE), max(lSW, lSE)));
  vec3 outCol = cM;
  if (lMax - lMin > max(0.035, lMax * 0.11)) {
    vec2 dir = vec2(-((lNW + lNE) - (lSW + lSE)), (lNW + lSW) - (lNE + lSE));
    float dRed = max((lNW + lNE + lSW + lSE) * 0.03125, 0.0078125);
    dir = clamp(dir / (min(abs(dir.x), abs(dir.y)) + dRed), vec2(-4.0), vec2(4.0)) * uInvRes;
    vec3 rA = 0.5 * (sampleComposite(vUv + dir * (1.0/3.0 - 0.5)) + sampleComposite(vUv + dir * (2.0/3.0 - 0.5)));
    vec3 rB = rA * 0.5 + 0.25 * (sampleComposite(vUv + dir * -0.5) + sampleComposite(vUv + dir * 0.5));
    float lB = dot(rB, LUMA);
    outCol = (lB < lMin || lB > lMax) ? rA : rB;
  }
  vec2 vig = vUv - 0.5;
  float r2Vig = dot(vig, vig);
  // Subtle depth-guarded real-lens corner lateral chromatic aberration (ZERO green fringe on cheek/shoulder silhouettes!)
  if (uFilmGrain > 0.001 && r2Vig > 0.06) {
    float zBase = linDepthFromNdc(vUv);
    vec2 caOff = vig * (r2Vig * 0.55) * uInvRes;
    vec2 uvR = clamp(vUv + caOff, vec2(0.001), vec2(0.999));
    vec2 uvB = clamp(vUv - caOff, vec2(0.001), vec2(0.999));
    float wR = (abs(linDepthFromNdc(uvR) - zBase) < 0.035) ? 0.22 : 0.0;
    float wB = (abs(linDepthFromNdc(uvB) - zBase) < 0.035) ? 0.22 : 0.0;
    if (wR > 0.01) outCol.r = mix(outCol.r, agxToneMap(sampleHdrLit(uvR)).r, wR);
    if (wB > 0.01) outCol.b = mix(outCol.b, agxToneMap(sampleHdrLit(uvB)).b, wB);
  }
  outCol *= clamp(1.0 - r2Vig * ((uLightPreset == 3 || uLightPreset == 4) ? 0.14 : 0.26), 0.72, 1.0);
  // Subtle organic full-frame CMOS sensor film grain weighted toward photographic midtones!
  if (uFilmGrain > 0.001) {
    float g = (hash12(gl_FragCoord.xy * 0.87) + hash12(gl_FragCoord.xy * 1.31 + 17.3) - 1.0) * uFilmGrain;
    float midW = 4.0 * dot(outCol, LUMA) * (1.0 - dot(outCol, LUMA));
    outCol += vec3(g * (0.45 + 0.55 * midW));
  }
  fragColor = vec4(clamp(outCol, 0.0, 1.0), 1.0);
}
)GLSL";

// Physically-based 2-Pass Beer-Lambert Digital X-Ray Radiograph Shaders:
// Pass 1 (Additive RGBA16F): accumulates exact signed geometric volume path length (back - front)
// weighted by per-tissue Hounsfield Unit linear attenuation + inverse-cosine cortical shell wall thickness!
// Pass 2 (Clinical DICOM Film Tone-Map): computes transmittance T = exp(-tau * k_kVp), subtle diagnostic
// unsharp mask for cortical/trabecular crispness, phosphor bone-window curve, and realistic quantum mottle.
constexpr const char* kXrayAccVs = R"GLSL(#version 300 es
precision highp float;
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNorm;
layout(location=2) in float aMat;
layout(location=3) in float aAo;
uniform mat4 uMvp;
uniform mat4 uModel;
uniform mat4 uView;
out vec3 vViewPos;
out vec3 vViewNorm;
out vec3 vRestPos;
out float vMat;
out float vCartBlend;
void main() {
  vRestPos = aPos;
  if (aMat > 232.5) {
    vMat = 2.0;
    vCartBlend = clamp((aMat - 232.0) / 23.0, 0.0, 1.0);
  } else if (aMat > 210.5) {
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
  } else {
    vMat = aMat;
    vCartBlend = 0.0;
  }
  vec4 wp = uModel * vec4(aPos, 1.0);
  vec4 vp = uView * wp;
  vViewPos = vp.xyz;
  vViewNorm = normalize(mat3(uView) * normalize(aNorm));
  gl_Position = uMvp * wp;
}
)GLSL";

constexpr const char* kXrayAccFs = R"GLSL(#version 300 es
precision highp float;
in vec3 vViewPos;
in vec3 vViewNorm;
in vec3 vRestPos;
in float vMat;
in float vCartBlend;
uniform float uAgeMorph;
uniform float uInvModelScale;
out vec4 fragAcc;

float hash31(vec3 p) {
  p = fract(p * 0.1031);
  p += dot(p, p.yzx + 33.33);
  return fract((p.x + p.y) * p.z);
}
float noise3(vec3 p) {
  vec3 i = floor(p), f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(mix(hash31(i), hash31(i + vec3(1,0,0)), f.x), mix(hash31(i + vec3(0,1,0)), hash31(i + vec3(1,1,0)), f.x), f.y),
    mix(mix(hash31(i + vec3(0,0,1)), hash31(i + vec3(1,0,1)), f.x), mix(hash31(i + vec3(0,1,1)), hash31(i + vec3(1,1,1)), f.x), f.y),
    f.z);
}
float fbm3(vec3 p) {
  return noise3(p) * 0.62 + noise3(p * 2.13 + vec3(5.2, 1.7, 3.1)) * 0.38;
}

void main() {
  vec3 vDir = normalize(-vViewPos);
  vec3 nV = normalize(vViewNorm);
  float ndv = abs(dot(nV, vDir));
  float ageOss = clamp(uAgeMorph, 0.0, 1.0);
  // Multi-scale anisotropic cancellous trabecular architecture (vertical compressive + oblique tensile webbing!)
  float trabV = noise3(vec3(vRestPos.x * 430.0, vRestPos.y * 210.0, vRestPos.z * 430.0));
  float trabO = noise3(vec3(vRestPos.x * 265.0 + vRestPos.y * 175.0, vRestPos.y * 440.0, vRestPos.z * 310.0));
  float trabF = noise3(vRestPos * 740.0 + vec3(3.1, 7.4, 1.9));
  float trabTex = smoothstep(0.24, 0.80, trabV * 0.44 + trabO * 0.34 + trabF * 0.22);

  // Physically calibrated relative X-ray linear attenuation (radiolucent medullary core vs dense cortical shell)
  float muBulk = 0.115;
  float muCort = 1.18;
  float wallM  = 0.0023;

  if (vMat > 158.5) {
    // Phase 4.6 CNS, Phase 4 Internal Cutaway, Wave 7 Endocrine/Repro & Phase 5-6 Lymph/Adipose attenuation
    if (vMat > 209.5) {
      muBulk = 0.044; muCort = 0.040; wallM = 0.0005;   // 210 NasalOlfactoryEpithelium / sinus exudate (+30 HU)
    } else if (vMat > 208.5) {
      muBulk = 0.052; muCort = 0.046; wallM = 0.0006;   // 209 NasalRespiratoryMucosa erectile turbinate (+38 HU)
    } else if (vMat > 207.5) {
      muBulk = 0.068; muCort = 0.062; wallM = 0.0006;   // 208 NasalHyalineCartilage septal/alar (+65 HU)
    } else if (vMat > 206.5) {
      muBulk = 0.062; muCort = 0.056; wallM = 0.0005;   // 207 AuricularElasticCartilage (+58 HU elastic pinna cartilage)
    } else if (vMat > 205.5) {
      muBulk = 0.018; muCort = 0.014; wallM = 0.0001;   // 206 HairVellusPeachFuzz (~+25 HU downy keratin)
    } else if (vMat > 204.5) {
      muBulk = 0.014; muCort = 0.012; wallM = 0.0002;   // 205 TearDropletRefractive saline tear film (~+10 HU)
    } else if (vMat > 200.5) {
      muBulk = 0.054; muCort = 0.048; wallM = 0.0006;   // Stage 4.9 Tongue & Oral Mucosa / Salivary Gland (+34..45 HU)
    } else if (vMat > 197.5) {
      muBulk = 0.015; muCort = 0.012; wallM = 0.0002;   // EyeTearMeniscus / EyeOcclusionShell / CorneaRefractiveDome (~+15..35 HU)
    } else if (vMat > 196.5) {
      muBulk = 0.095; muCort = 0.090; wallM = 0.0006;   // NailKeratinPlate (+120 HU)
    } else if (vMat > 194.5) {
      muBulk = 2.60; muCort = 2.40; wallM = 0.0018;     // GearMetalHardware / OpticalLens radiopaque hardware!
    } else if (vMat > 187.5) {
      muBulk = 0.014; muCort = 0.012; wallM = 0.0005;   // Clothing / Leather radiolucent (-400 HU)
    } else if (vMat > 185.5) {
      muBulk = 0.055; muCort = 0.050; wallM = 0.0004;   // HairStrand soft alpha-keratin (+65 HU, radiolucent!)
    } else if (vMat > 184.5) {
      muBulk = 0.13; muCort = 0.12; wallM = 0.0009;     // MammaryParenchyma dense fibroglandular (+28 HU)
    } else if (vMat > 183.5) {
      muBulk = 0.022; muCort = 0.020; wallM = 0.0004;  // VisceralAdipose radiolucent fat (-88 HU)
    } else if (vMat > 182.5) {
      muBulk = 0.085; muCort = 0.080; wallM = 0.0007;  // ChyleLacteal Cisterna Chyli & lacteals (+12 HU)
    } else if (vMat > 181.5) {
      muBulk = 0.15; muCort = 0.14; wallM = 0.0010;    // LymphoidMalt Waldeyer tonsils & Peyer GALT (+36 HU)
    } else if (vMat > 176.5) {
      muBulk = 0.16; muCort = 0.15; wallM = 0.0010;    // Sub-mm reproductive JZ / stroma / follicles / peritoneal folds (+12..+44 HU)
    } else if (vMat > 174.5) {
      muBulk = 0.10; muCort = 0.095; wallM = 0.0008;  // Lymphatic vessels (+15 HU) & nodes (+32 HU)
    } else if (vMat > 170.5 && vMat < 171.5) {
      muBulk = 0.065; muCort = 0.060; wallM = 0.0006;  // Thymus (+10 -> -55 HU fatty involution)
    } else if (vMat > 169.5 && vMat < 170.5) {
      muBulk = 0.34; muCort = 0.32; wallM = 0.0014;    // Iodine-rich Thyroid (+85 HU, subtly denser!)
    } else if (vMat > 171.5) {
      muBulk = 0.18; muCort = 0.16; wallM = 0.0011;    // Reproductive fibromuscular / gonads (+34..+40 HU)
    } else if (vMat > 166.5 && vMat < 167.5) {
      muBulk = 0.018; muCort = 0.016; wallM = 0.00035; // Spongy cut Lung parenchyma (-760 HU)
    } else if (vMat > 167.5) {
      muBulk = 0.26; muCort = 0.24; wallM = 0.0014;    // Solid cut Liver (+58 HU) & Heart endocardium (+46 HU)
    } else if (vMat > 163.5 && vMat < 164.5) {
      muBulk = 0.036; muCort = 0.032; wallM = 0.0005;  // CSF Ventricles (+8 HU, subtly radiolucent)
    } else {
      muBulk = 0.16; muCort = 0.15; wallM = 0.0010;    // Brain parenchyma, cerebellum, brainstem, spinal cord (+30..+38 HU)
    }
  } else if (vMat > 151.5) {
    // Phase 4.5 Renal, Urinary & Adrenal radiographic attenuation (clinical KUB / IVP silhouettes):
    //   152..154 Kidneys (+48 HU): bilateral retroperitoneal soft-tissue outlines flanking T12-L3
    //   155 Ureters & Renal Pelvis (+30 HU): delicate faint retroperitoneal outline
    //   156 Adrenal Glands (+22 HU): faint suprarenal soft-tissue cap
    //   157..158 Urinary Bladder & Urethra (+20..+32 HU): retropubic fluid-filled dome shadow
    if (vMat < 154.5) {
      muBulk = 0.24; muCort = 0.22; wallM = 0.0014;
    } else if (vMat < 156.5) {
      muBulk = 0.085; muCort = 0.078; wallM = 0.0007;
    } else {
      muBulk = 0.13; muCort = 0.12; wallM = 0.0009;
    }
  } else if (vMat > 143.5) {
    // Phase 4.4 Gastrointestinal Tract radiographic attenuation:
    // Authentic clinical abdominal X-ray (KUB): hollow gas-containing Stomach & Haustrated Colon show
    // faint mottled gas/fluid silhouettes (+15..+32 HU) without washing out the lumbar spine or pelvis!
    float gasN = smoothstep(0.28, 0.78, fbm3(vRestPos * 38.0));
    if (vMat > 149.5 && vMat < 150.5) {
      muBulk = 0.024; muCort = 0.022; wallM = 0.0004;  // Mesenteric adipose (-75 HU, radiolucent fat plane)
    } else if (vMat > 146.5 && vMat < 147.5) {
      muBulk = mix(0.022, 0.072, gasN); muCort = 0.068; wallM = 0.0008;  // Haustrated colon (mixed gas/soft tissue)
    } else if (vMat > 144.5 && vMat < 145.5) {
      muBulk = mix(0.026, 0.092, gasN); muCort = 0.082; wallM = 0.0009;  // Stomach w/ upright fundus air bubble (Magenblase)
    } else {
      muBulk = 0.078; muCort = 0.084; wallM = 0.0009;  // Esophagus, small bowel, rectum & taeniae (+25..+45 HU)
    }
  } else if (vMat > 135.5) {
    // Phase 4.3 Hepatobiliary, Pancreas & Spleen radiographic attenuation:
    // Solid right-upper-quadrant Liver (+60 HU) & left-upper-quadrant Spleen (+52 HU) produce authentic
    // radiopaque sub-diaphragmatic shadows beneath both hemidiaphragms on clinical Chest/Abdominal X-Rays!
    if (vMat > 136.5 && vMat < 139.5) {
      muBulk = 0.12; muCort = 0.11; wallM = 0.0008;  // Gallbladder/biliary/falciform (+22..+30 HU)
    } else if (vMat > 140.5 && vMat < 142.5) {
      muBulk = 0.20; muCort = 0.18; wallM = 0.0012;  // Pancreas (+45 HU)
    } else {
      muBulk = 0.30; muCort = 0.28; wallM = 0.0018;  // Solid Liver (+60 HU) & Spleen (+52 HU)
    }
  } else if (vMat > 106.5) {
    // Phase 4.2 Respiratory System radiographic attenuation:
    //   107 LungParenchyma (-780 HU): RADIOLUCENT aerated lung fields (delicate faint vascular/alveolar haze!)
    //   108/110 Tracheal/Laryngeal Cartilage (+70..+95 HU): subtle midline airway cartilage silhouette
    //   109 BronchialWall (+35 HU): faint hilar bronchovascular markings
    //   111/112 Diaphragm (+52..+70 HU): crisp dense hemidiaphragm dome silhouette!
    //   113 ParietalPleura (+20 HU): ultra-faint pleural line
    if (vMat < 107.5) {
      muBulk = 0.015; muCort = 0.012; wallM = 0.00030;
    } else if (vMat > 110.5 && vMat < 135.0) {
      muBulk = 0.28; muCort = 0.26; wallM = 0.0016;
    } else if (vMat > 112.5) {
      muBulk = 0.014; muCort = 0.014; wallM = 0.0002;
    } else {
      muBulk = 0.056; muCort = 0.068; wallM = 0.0006;
    }
  } else if (vMat > 99.5) {
    // Phase 4.1 Heart, Pericardium & Great Vessels (~45 HU solid 10-cm blood-filled mediastinal mass -> authentic PA Chest X-Ray CTR!)
    float isPericard = (vMat > 104.5 && vMat < 105.5) ? 1.0 : 0.0;
    float isValve    = (vMat > 103.5 && vMat < 104.5) ? 1.0 : 0.0;
    muBulk = mix(0.29, 0.032, isPericard) * (1.0 - 0.45 * isValve);
    muCort = mix(0.24, 0.030, isPericard) * (1.0 - 0.45 * isValve);
    wallM  = mix(0.0017, 0.0003, isPericard);
  } else if (vMat > 35.5) {
    // Phase 3.3 Volumetric Skeletal Muscle Bellies, Tendons & Fasciae (~50-72 HU): authentic clinical soft-tissue radiographic shadow!
    float isTendon = (vMat > 36.5 && vMat < 38.5) ? 1.0 : 0.0;
    muBulk = mix(0.044, 0.052, isTendon);
    muCort = mix(0.050, 0.064, isTendon);
    wallM  = 0.0005;
  } else if (vMat > 31.5) {
    // Phase 3.1 Dense Fibrous Ligaments / Capsules / Membranes (~50-75 HU): subtle soft-tissue radiographic shadow!
    muBulk = 0.042; muCort = 0.055; wallM = 0.0005;
  } else if (vMat > 30.5) {
    // Radiopaque BaSO4-loaded PMMA Bone Cement (~1600 HU): distinct moderately bright acrylic mantle around prosthesis stems
    muBulk = 0.88; muCort = 1.28; wallM = 0.0020;
  } else if (vMat > 29.5) {
    // Medical PEEK Polymer Interbody Cage (~110 HU): clinically radiolucent polymer body (tracked via Ti marker pins!)
    muBulk = 0.055; muCort = 0.070; wallM = 0.0006;
  } else if (vMat > 28.5) {
    // Type-II Anodized Grade-5 Titanium Plates & Polyaxial Tulips (~4800 HU): crisp blazing-white radiographic plates!
    muBulk = 3.00; muCort = 3.90; wallM = 0.0032;
  } else if (vMat > 27.5) {
    // Surgical Cobalt-Chrome Alloy CoCrMo (~10500 HU): peak orthopedic radiopacity (spinal rods, hip femoral head/stem)
    muBulk = 3.60; muCort = 4.45; wallM = 0.0036;
  } else if (vMat > 26.5) {
    // Gutta-Percha Root Canal Obturation (~2600 HU): crisp white endodontic cones inside tooth roots!
    muBulk = 1.85; muCort = 2.45; wallM = 0.0022;
  } else if (vMat > 25.5) {
    // Purulent Abscess Pus (~22 HU): dark radiolucent fluid-filled periapical/coronal abscess void
    muBulk = 0.02; muCort = 0.02; wallM = 0.0002;
  } else if (vMat > 24.5) {
    // Grade-5 Titanium Threaded Dental Implant (~4800 HU): blazing-white machined screw inside jawbone!
    muBulk = 2.95; muCort = 3.85; wallM = 0.0032;
  } else if (vMat > 23.5) {
    // Monolithic Zirconia Ceramic Crown (~3200 HU): bright radiopaque prosthetic crown shell!
    muBulk = 2.15; muCort = 2.85; wallM = 0.0026;
  } else if (vMat > 22.5) {
    // High-Noble Dental Gold Alloy Crown (~14000 HU): peak metallic X-Ray attenuation!
    muBulk = 3.85; muCort = 4.65; wallM = 0.0036;
  } else if (vMat > 21.5) {
    // Nanoceramic Composite Resin Filling (~1450 HU): moderate radiopacity distinct from enamel & metal
    muBulk = 0.92; muCort = 1.24; wallM = 0.0018;
  } else if (vMat > 20.5) {
    // Silver-Mercury Dental Amalgam Filling (~8500 HU): classic brilliant-white metallic restoration!
    muBulk = 3.30; muCort = 4.10; wallM = 0.0034;
  } else if (vMat > 19.5) {
    // Mineralized Dental Calculus (~960 HU): visibly radiopaque tartar spurs along gingival/interproximal necks!
    muBulk = 0.42; muCort = 0.86; wallM = 0.0014;
  } else if (vMat > 18.5) {
    // Soft Dental Plaque biofilm (~18 HU): radiolucent organic film
    muBulk = 0.02; muCort = 0.02; wallM = 0.0002;
  } else if (vMat > 16.5) {
    // Open-cell load-bearing trabecular bone struts (Substantia spongiosa): crisp delicate arches without blowout
    muBulk = 0.20; muCort = 0.46; wallM = 0.0010;
  } else if (vMat > 15.5) {
    // Dental caries (demineralized radiolucent cavity)
    muBulk = 0.04; muCort = 0.03; wallM = 0.0004;
  } else if (vMat > 14.5) {
    // Dental pulp chamber (radiolucent soft neurovascular core)
    muBulk = 0.03; muCort = 0.03; wallM = 0.0003;
  } else if (vMat > 13.5) {
    // Dental dentin / tooth roots (~1750 HU): solid radiopaque roots clearly legible inside alveolar bone
    muBulk = 0.62; muCort = 0.88; wallM = 0.0018;
  } else if (vMat > 12.5) {
    // Air-filled paranasal sinuses / acoustic cavities (radiolucent)
    muBulk = 0.01; muCort = 0.01; wallM = 0.0002;
  } else if (vMat > 8.5) {
    // Neural canals & micro-vasculature (radiolucent soft tissue)
    muBulk = 0.05; muCort = 0.08; wallM = 0.0005;
  } else if (vMat > 7.5) {
    // Osteophyte / syndesmophyte sclerotic bone spur
    muBulk = 0.42; muCort = 1.15; wallM = 0.0022;
  } else if (vMat > 6.5) {
    // Osteolytic marrow lesion (punched-out radiolucent defect)
    muBulk = 0.03; muCort = 0.02; wallM = 0.0003;
  } else if (vMat > 5.5) {
    // Osteosarcoma mineralizing sunburst spicules
    muBulk = 0.56; muCort = 1.24; wallM = 0.0026;
  } else if (vMat > 4.5) {
    // Knee menisci fibrocartilage (radiolucent -> crisp dark knee joint space!)
    muBulk = 0.05; muCort = 0.04; wallM = 0.0004;
  } else if (vMat > 3.5) {
    // Pubic symphysis: radiolucent cleft in young adults -> progressive senescent chondral ossification
    float syn = smoothstep(0.22, 0.92, ageOss);
    muBulk = mix(0.05, 0.28, syn); muCort = mix(0.05, 0.65, syn); wallM = mix(0.0006, 0.0014, syn);
  } else if (vMat > 2.5) {
    // Dental enamel (~2650 HU): densest biological tissue -> crisp bright tooth crowns
    muBulk = 1.48; muCort = 1.98; wallM = 0.0025;
  } else if (vMat > 1.5) {
    // Hyaline costal cartilage: radiolucent in young adults! Suppress attenuation inside the 6-8 mm
    // endosteal rib-cup overlap (`vCartBlend`) to eliminate false radiopaque CCJ overlap blobs, and
    // synthesize realistic fine granular/marginal senescent costal calcification for older adults (45-85y).
    float overlapFade = 1.0 - smoothstep(0.04, 0.55, vCartBlend);
    float fineGran = smoothstep(0.46, 0.84, fbm3(vRestPos * 155.0)) *
                     smoothstep(0.38, 0.82, noise3(vRestPos * 290.0 + vec3(2.1, 4.7, 1.3)));
    float margCalc = pow(1.0 - clamp(ndv, 0.0, 1.0), 1.65) * smoothstep(0.36, 0.78, fbm3(vRestPos * 115.0));
    float calc = smoothstep(0.32, 0.96, ageOss) * clamp(fineGran * 0.85 + margCalc * 0.55, 0.0, 1.0);
    muBulk = mix(0.038, 0.16, calc) * overlapFade;
    muCort = mix(0.045, 0.42, calc) * overlapFade;
    wallM  = mix(0.00042, 0.0012, calc) * overlapFade;
  } else if (vMat > 0.5) {
    // Intervertebral fibrocartilage discs (radiolucent -> clean vertebral endplate separation!)
    muBulk = 0.052; muCort = 0.045; wallM = 0.00048;
  } else {
    // Cortical bone with hollow radiolucent fatty medullary canal & age-dependent osteopenic cortical thinning
    float ageScale = mix(1.0, 0.70, ageOss);
    muBulk = 0.105 * ageScale * mix(1.0, 0.72, vCartBlend * 0.35);
    muCort = 1.24 * ageScale * mix(1.0, 0.84, vCartBlend * 0.25);
    wallM  = mix(0.0024, 0.0015, ageOss);
  }

  float depthMeters = max(0.0, -vViewPos.z) * uInvModelScale;
  float signedBulk  = (gl_FrontFacing ? -1.0 : 1.0) * depthMeters * muBulk;
  // Physical hollow-tube grazing chord amplification: razor-crisp bright parallel cortical rails
  // enclosing a visibly darker radiolucent medullary canal + crisp cancellous trabecular webbing!
  // Soft-tissue visceral organs (vMat > 99.5) cast velvety homogeneous water-density shadows without hollow bone rails or trabecular grain!
  float isOrganTissue = step(99.5, vMat);
  float invCos      = 1.0 / clamp(ndv, mix(0.15, 0.55, isOrganTissue), 1.0);
  float rimBand     = pow(1.0 - clamp(ndv, 0.0, 1.0), 1.85) * (1.0 - isOrganTissue * 0.85);
  float cortPath    = muCort * wallM * (0.44 + 0.56 * invCos + 1.38 * rimBand);
  float trabSignal  = muCort * wallM * (0.18 + 0.82 * trabTex) * 0.56 * (0.55 + 0.45 * ndv) * (1.0 - isOrganTissue);

  fragAcc = vec4(signedBulk, cortPath, trabSignal, 1.0);
}
)GLSL";

constexpr const char* kXrayPostFs = R"GLSL(#version 300 es
precision highp float;
in vec2 vUv;
uniform sampler2D uAccTex;
uniform vec2 uInvRes;
uniform float uKvp;
uniform float uDose;
uniform float uScaleComp;
out vec4 fragColor;

float hash12(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

float evalTau(vec2 uv) {
  vec4 acc = texture(uAccTex, uv);
  if (acc.a < 0.5) return 0.0;
  float bulk = max(0.0, acc.r);
  float cort = max(0.0, acc.g);
  float trab = max(0.0, acc.b);
  // Hollow-core attenuation saturation: thin solid bone scales linearly, while thick hollow cavities
  // (145 mm cranial cavity, long-bone medullary canals, vertebral marrow) softly saturate bulk density
  // so cranial vault diploe, sinuses, pedicles, individual tarsals, and dental roots stay legible!
  float effBulk = 0.0135 * log(1.0 + bulk / 0.0135);
  float kvpFactor = pow(75.0 / clamp(uKvp, 35.0, 140.0), 1.18);
  return (effBulk * 21.0 + cort * 50.0 + trab * 28.0) * kvpFactor * uDose * uScaleComp;
}

void main() {
  float tauC = evalTau(vUv);
  if (tauC < 1e-4) {
    float mottleBg = (hash12(gl_FragCoord.xy * 0.73) - 0.5) * 0.007;
    vec2 vigBg = vUv - 0.5;
    float colliBg = clamp(1.0 - dot(vigBg, vigBg) * 0.28, 0.76, 1.0);
    fragColor = vec4(clamp(vec3(0.010, 0.013, 0.018) * colliBg + vec3(mottleBg), 0.0, 1.0), 1.0);
    return;
  }

  // Hospital DR log-optical-density domain (MUSICA / UNIQUE multi-scale detail processing):
  float dC = log(1.0 + tauC * 1.40);

  // Fine scale (1.4 px): sharpens cortical walls, trabecular arches, sutures, joint margins & dental roots
  float dF1 = log(1.0 + evalTau(vUv + vec2( uInvRes.x * 1.4, 0.0)) * 1.40);
  float dF2 = log(1.0 + evalTau(vUv + vec2(-uInvRes.x * 1.4, 0.0)) * 1.40);
  float dF3 = log(1.0 + evalTau(vUv + vec2(0.0,  uInvRes.y * 1.4)) * 1.40);
  float dF4 = log(1.0 + evalTau(vUv + vec2(0.0, -uInvRes.y * 1.4)) * 1.40);
  float dFine = 0.25 * (dF1 + dF2 + dF3 + dF4);

  // Broad scale (5.5 px, foreground-masked local contrast): separates overlapping bones (spine through
  // sternum, tarsals, skull base/sinuses) without dark/bright ringing halos along external silhouettes!
  float bSum = 0.0;
  float bW = 0.0;
  vec2 offsets[8] = vec2[8](
    vec2( 5.5,  0.0), vec2(-5.5,  0.0), vec2( 0.0,  5.5), vec2( 0.0, -5.5),
    vec2( 3.9,  3.9), vec2(-3.9,  3.9), vec2( 3.9, -3.9), vec2(-3.9, -3.9)
  );
  for (int i = 0; i < 8; ++i) {
    float ts = evalTau(vUv + offsets[i] * uInvRes);
    if (ts > 0.02) {
      bSum += log(1.0 + ts * 1.40);
      bW += 1.0;
    }
  }
  float dBroad = (bW > 0.5) ? (bSum / bW) : dC;
  float interiorMask = clamp((bW - 2.0) / 6.0, 0.0, 1.0);

  float hf = dC - dFine;
  float mf = (dC - dBroad) * interiorMask;
  float dEnh = max(0.0, dC + 0.46 * hf + 0.36 * mf);

  // Dual-regime Beer-Lambert + Wide-Latitude DICOM GSDF film response:
  // Exact Beer-Lambert transmittance (`1 - exp(-tau)`) at low/mid density, transitioning smoothly into
  // a wide-dynamic-range logarithmic shoulder so dense overlaps NEVER blow out to flat #FFFFFF!
  float tau = max(0.0, (exp(dEnh) - 1.0) / 1.40);
  float att = 1.0 - exp(-tau);
  float logLat = dEnh / log(1.0 + 7.2 * 1.40);
  float hiBlend = smoothstep(0.45, 2.60, tau);
  float film = mix(att * 0.86, clamp(logLat * 1.02, 0.0, 0.985), hiBlend);
  film = clamp(pow(clamp(film, 0.0, 1.0), 0.94), 0.0, 0.99);

  // Clinical PACS neutral silver-halide DR monochrome palette (subtle 2% phosphor cool cast)
  vec3 bgAir   = vec3(0.010, 0.012, 0.015);
  vec3 lowBone = vec3(0.28, 0.31, 0.35);
  vec3 midTone = vec3(0.69, 0.73, 0.77);
  vec3 hiBone  = vec3(0.96, 0.97, 0.99);
  vec3 col = mix(bgAir, lowBone, smoothstep(0.0, 0.30, film));
  col = mix(col, midTone, smoothstep(0.24, 0.68, film));
  col = mix(col, hiBone,  smoothstep(0.62, 0.98, film));

  // Subtle realistic radiographic quantum mottle + collimator edge falloff
  float mottle = (hash12(gl_FragCoord.xy * 0.73) - 0.5) * (0.008 + 0.010 * film);
  vec2 vig = vUv - 0.5;
  float colli = clamp(1.0 - dot(vig, vig) * 0.28, 0.76, 1.0);
  col = clamp(col * colli + vec3(mottle), 0.0, 1.0);
  fragColor = vec4(col, 1.0);
}
)GLSL";

// Stage 4.6 (v115) Jimenez (2015) 2-Pass Separable Screen-Space Subsurface Scattering (SSSSS):
// Blurs ONLY diffuse human skin & lip radiance with an energy-conserving 11-tap RGB sum-of-Gaussians
// scaled in real physical millimeters (R~3.4mm, G~1.1mm, B~0.35mm) with depth/mask edge-stopping and
// center-fallback, then recombines with razor-sharp unblurred specular pores, tear line & eye catchlights!
constexpr const char* kSssssFs = R"GLSL(#version 300 es
precision highp float;
precision highp sampler2D;
in vec2 vUv;
uniform sampler2D uDiffTex;
uniform sampler2D uSpecTex;
uniform sampler2D uDepthTex;
uniform sampler2D uNormTex;
uniform mat4 uInvProj;
uniform vec2 uDir;
uniform float uModelScale;
uniform int uRecombine;
out vec4 fragColor;

float viewDepthFromNdc(vec2 uv, float d) {
  vec4 vp = uInvProj * vec4(uv * 2.0 - 1.0, d * 2.0 - 1.0, 1.0);
  return max(0.04, -vp.z / max(abs(vp.w), 1e-5));
}

void main() {
  vec4 c0 = texture(uDiffTex, vUv);
  vec3 spec0 = (uRecombine == 1) ? texture(uSpecTex, vUv).rgb : vec3(0.0);
  float mask0 = c0.a;
  float d0 = texture(uDepthTex, vUv).r;
  vec4 nData = texture(uNormTex, vUv);
  if (d0 >= 0.99992 || nData.a < 0.75 || mask0 < 0.05) {
    fragColor = vec4(c0.rgb + spec0, (uRecombine == 1) ? 1.0 : mask0);
    return;
  }

  float z0 = viewDepthFromNdc(vUv, d0);
  vec3 n0 = normalize(nData.xyz * 2.0 - 1.0);
  float graze = 0.52 + 0.48 * clamp(n0.z, 0.0, 1.0);
  float worldRadM = 0.0034 * (0.45 + 0.55 * mask0) * graze;
  vec2 stepUv = uDir * (worldRadM / z0);
  float stepLen = length(stepUv);
  if (stepLen > 0.026) stepUv *= (0.026 / stepLen);
  if (stepLen < 0.00025) {
    fragColor = vec4(c0.rgb + spec0, (uRecombine == 1) ? 1.0 : mask0);
    return;
  }

  const float OFF[5] = float[5](0.16, 0.36, 0.64, 1.02, 1.52);
  const vec3 W[5] = vec3[5](
    vec3(0.118, 0.128, 0.098),
    vec3(0.098, 0.072, 0.032),
    vec3(0.074, 0.036, 0.008),
    vec3(0.048, 0.014, 0.002),
    vec3(0.026, 0.004, 0.000)
  );
  const vec3 W0 = vec3(0.272, 0.492, 0.720);

  float invDepthTol = 1.0 / max(0.0045 * uModelScale, 1e-4);
  vec3 acc = c0.rgb * W0;
  for (int i = 0; i < 5; ++i) {
    vec2 dUv = stepUv * OFF[i];
    for (int s = -1; s <= 1; s += 2) {
      vec2 suv = clamp(vUv + dUv * float(s), vec2(0.001), vec2(0.999));
      vec4 cs = texture(uDiffTex, suv);
      float ds = texture(uDepthTex, suv).r;
      float zs = viewDepthFromNdc(suv, ds);
      float zDiff = abs(zs - z0) * invDepthTol;
      float edgeOk = exp(-zDiff * zDiff) * smoothstep(0.05, 0.35, cs.a);
      vec3 tapCol = mix(c0.rgb, cs.rgb, edgeOk);
      acc += tapCol * W[i];
    }
  }
  fragColor = vec4(acc + spec0, (uRecombine == 1) ? 1.0 : mask0);
}
)GLSL";

// Stage 4.7 (v116) Pass 2T: True Physical Translucent / Transmission / Fresnel Over-Pass!
// Renders transparent curved eyeglass lenses (196, emerald-cyan AR Fresnel), wet lacrimal tear menisci (198),
// MetaHuman-style soft eyelid contact-shadow occlusion shells (199), and separate outer convex Gullstrand
// corneal refractive domes (200) with GL_BLEND & glDepthMask(GL_FALSE) AFTER Jimenez SSSSS!
constexpr const char* kTransFs = R"GLSL(#version 300 es
precision highp float;
in vec3 vRestPos;
in vec3 vWorldPos;
in vec3 vNorm;
in vec3 vFiberDir;
in vec2 vUv;
flat in float vMat;
in float vCartBlend;
in float vAo;
uniform vec3 uCamPos;
uniform vec3 uKeyDir;
uniform int uLightPreset;
uniform float uExposure;
uniform float uHdrEncode;
out vec4 fragColor;

const float PI = 3.14159265359;

float evalGgxSpec(vec3 n, vec3 v, vec3 l, float rough, float f0) {
  vec3 h = normalize(l + v);
  float ndl = max(0.0, dot(n, l));
  float ndv = max(0.001, dot(n, v));
  float ndh = max(0.0, dot(n, h));
  float vdh = max(0.0, dot(v, h));
  float a = max(0.008, rough * rough);
  float a2 = a * a;
  float d = (ndh * ndh) * (a2 - 1.0) + 1.0;
  float D = a2 / (PI * d * d + 1e-6);
  float k = (rough + 1.0) * (rough + 1.0) * 0.125;
  float G = (ndv / (ndv * (1.0 - k) + k)) * (ndl / (ndl * (1.0 - k) + k));
  float F = f0 + (1.0 - f0) * pow(1.0 - vdh, 5.0);
  return (D * G * F) / (4.0 * ndv * ndl + 1e-4) * ndl;
}

vec3 evalOctaboxCatchlight(vec3 reflD, vec3 keyDir, float rough, int preset) {
  float glossyW = 1.0 - smoothstep(0.015, 0.14, rough);
  vec3 octaDir = normalize(keyDir * 0.58 + vec3(0.24, 0.44, 0.66));
  vec3 oU = normalize(cross(vec3(0.0, 1.0, 0.0), octaDir));
  vec3 oV = cross(octaDir, oU);
  float oDot = dot(reflD, octaDir);
  vec3 c = vec3(0.0);
  if (oDot > 0.78) {
    float pu = dot(reflD, oU) / max(oDot, 0.1);
    float pv = dot(reflD, oV) / max(oDot, 0.1);
    float apu = abs(pu), apv = abs(pv);
    if (preset == 4 || preset == 6) {
      // Photographic north-window / workshop clerestory multi-pane corneal reflection!
      float wW = (preset == 4) ? 0.155 : 0.115;
      float wH = (preset == 4) ? 0.175 : 0.195;
      float winR = (1.0 - smoothstep(wW * 0.80, wW * 1.05, apu)) * (1.0 - smoothstep(wH * 0.82, wH * 1.05, apv));
      float mulV = smoothstep(0.008, 0.018, abs(pu));
      float mulH = smoothstep(0.009, 0.020, abs(pv - 0.018));
      vec3 winCol = (preset == 4) ? vec3(3.45, 3.55, 3.72) : vec3(3.55, 3.38, 3.12);
      c += winCol * (winR * (0.24 + 0.76 * mulV * mulH) * glossyW);
    } else if (preset == 5) {
      // Warm low sunset sun disc + cool upper-sky reflection
      float sunD = exp(-((pu * pu) / 0.0045 + (pv * pv) / 0.0040)) * glossyW;
      c += vec3(4.20, 2.95, 1.80) * sunD + vec3(0.55, 0.72, 1.05) * (smoothstep(0.84, 0.96, oDot) * glossyW * 0.35);
    } else if (oDot > 0.84) {
      float boxDist = max(max(apu / 0.125, apv / 0.105), (apu + apv) / 0.185);
      float softbox = (1.0 - smoothstep(0.74, 1.02, boxDist)) * glossyW;
      c += vec3(3.60, 3.30, 2.95) * softbox;
    }
  }
  vec3 clamDir = normalize(vec3(0.0, -0.38, 0.92));
  float cDot = dot(reflD, clamDir);
  if (cDot > 0.90) {
    float clam = smoothstep(0.92, 0.98, cDot) * glossyW;
    vec3 bCol = (preset == 5) ? vec3(0.95, 0.78, 0.58) : vec3(0.78, 0.84, 0.92);
    c += bCol * (clam * 0.22);
  }
  return c;
}

void main() {
  vec3 n = normalize(vNorm);
  vec3 v = normalize(uCamPos - vWorldPos);
  if (!gl_FrontFacing) n = -n;
  float ndv = clamp(dot(n, v), 0.001, 1.0);
  vec3 lKey = normalize(uKeyDir);
  vec3 lRim = normalize(vec3(-lKey.x * 0.78, 0.56, -lKey.z * 0.78));
  vec3 reflD = reflect(-v, n);

  if (vMat > 205.5) {
    // 206 HairVellusPeachFuzz (Stage 4.12): translucent 20-35 um facial downy peach-fuzz (Pass 2T Chiang TT rim halo)!
    // `n` carries the parent face skin outward normal so grazing gate is STRICTLY ZERO front-on (0 white confetti!)
    // and blooms ONLY into a delicate gossamer backlit golden halo right on 3/4 cheek/jaw/ear silhouette rims!
    vec3 tV = normalize(vFiberDir);
    float tipW  = smoothstep(0.28, 0.96, clamp(vAo, 0.0, 1.0));
    float sinTk = clamp(dot(tV, lKey), -0.99, 0.99);
    float sinTr = clamp(dot(tV, lRim), -0.99, 0.99);
    float rimGate = smoothstep(0.56, 0.16, ndv);
    float graze = rimGate * rimGate;
    if (graze < 0.01) discard;
    float ttKey = pow(clamp(dot(v, -lKey) * 0.5 + 0.5, 0.0, 1.0), 2.2) * sqrt(max(0.05, 1.0 - sinTk * sinTk));
    float ttRim = pow(clamp(dot(v, -lRim) * 0.5 + 0.5, 0.0, 1.0), 1.6) * sqrt(max(0.05, 1.0 - sinTr * sinTr));
    vec3 fuzzRgb = vec3(1.06, 0.92, 0.78) * (0.45 + 0.55 * tipW)
                 * (vec3(1.55, 1.38, 1.18) * ttKey * 0.55 + vec3(1.25, 1.30, 1.42) * ttRim * 0.85) * uExposure;
    float alpha = clamp(graze * (0.12 + ttKey * 0.09 + ttRim * 0.14) * (0.35 + 0.65 * tipW), 0.0, 0.22);
    // Keep non-divided radiance under GL_SRC_ALPHA so sub-pixel grazing vellus ribbons glow softly with ZERO 1px white confetti!
    fragColor = vec4(clamp(fuzzRgb * uHdrEncode * 0.72, 0.0, 65000.0), alpha);
  } else if (vMat > 204.5) {
    // 205 TearDropletRefractive (Stage 4.10): physical refractive saline tear lake, sessile cheek droplets & wet capillary trails (IOR 1.337)!
    // `vAo` = optical droplet thickness (1.0 apex -> 0.12 feathered rim); `vUv.y` = 1.0 sessile drop vs 0.25 thin capillary wake!
    float thick  = clamp(vAo, 0.0, 1.0);
    float isDrop = smoothstep(0.45, 0.85, vUv.y);
    float fres   = 0.021 + 0.979 * pow(1.0 - ndv, 3.8);
    float spKey  = evalGgxSpec(n, v, lKey, mix(0.016, 0.009, isDrop), 0.024);
    float spRim  = evalGgxSpec(n, v, lRim, 0.024, 0.024);
    vec3 catchL  = evalOctaboxCatchlight(reflD, lKey, 0.011, uLightPreset);
    // Subtle lower-belly refractive contact-shadow / internal caustic darkening on bulging teardrops so clear drops POP on skin!
    float bellyW    = smoothstep(0.18, 0.78, clamp(vUv.x, 0.0, 1.0));
    float shadowRim = pow(1.0 - ndv, 2.0) * isDrop * smoothstep(0.22, 0.75, thick) * (0.28 + 0.72 * bellyW);
    vec3 hiCol = (vec3(3.6, 3.3, 2.9) * spKey * 1.10 + vec3(1.2, 1.35, 1.65) * spRim * 0.65
                + catchL * (0.72 + 0.48 * isDrop) + vec3(0.48, 0.56, 0.66) * fres * (0.24 + 0.28 * isDrop)) * uExposure;
    vec3 darkCol = vec3(0.035, 0.018, 0.014) * uExposure;
    float edgeFade = smoothstep(0.08, 0.36, thick);
    float hiLum = dot(hiCol, vec3(0.3, 0.5, 0.2));
    float alphaHi = clamp((fres * (0.14 + 0.22 * isDrop) + clamp(hiLum * 0.38, 0.0, 0.78)) * edgeFade, 0.0, 0.86);
    float alphaSh = clamp(shadowRim * 0.42 * edgeFade, 0.0, 0.38);
    float alpha   = clamp(max(alphaHi, alphaSh), 0.0, 0.88);
    // Blend glossy highlight over subtle darkened contact-shadow belly for authentic photographic water-on-skin optics!
    vec3 outPre = hiCol * edgeFade + darkCol * alphaSh;
    fragColor = vec4(clamp(outPre * uHdrEncode / max(alpha, 0.05), 0.0, 65000.0), alpha);
  } else if (vMat > 199.5) {
    // 200 CorneaRefractiveDome: crystal-clear outer Gullstrand convex corneal shell (IOR 1.376, F0 = 0.025)!
    // 97% optically transparent over recessed iris so dark brown/blue/green irises stay vivid at ALL camera distances,
    // adding ONLY crisp localized studio octabox catchlight & whisper-thin grazing Fresnel sheen!
    float fres = 0.024 + 0.976 * pow(1.0 - ndv, 5.2);
    float spKey = evalGgxSpec(n, v, lKey, 0.011, 0.025);
    float spRim = evalGgxSpec(n, v, lRim, 0.022, 0.025);
    vec3 catchL = evalOctaboxCatchlight(reflD, lKey, 0.012, uLightPreset);
    vec3 reflCol = (vec3(3.1, 2.8, 2.4) * spKey * 0.75 + vec3(0.9, 1.05, 1.3) * spRim * 0.45 + catchL * 0.95 + vec3(0.28, 0.34, 0.44) * fres * 0.14) * uExposure;
    float edgeFade = smoothstep(0.06, 0.28, clamp(vAo, 0.0, 1.0));
    float hiLum = dot(reflCol, vec3(0.3, 0.5, 0.2));
    float alpha = clamp((fres * 0.09 + clamp(hiLum * 0.26, 0.0, 0.58)) * edgeFade, 0.0, 0.62);
    fragColor = vec4(clamp(reflCol * uHdrEncode / max(alpha, 0.04), 0.0, 65000.0), alpha);
  } else if (vMat > 198.5) {
    // 199 EyeOcclusionShell: MetaHuman soft upper-eyelid & medial/lateral canthal contact shadow (smooth feathered perimeter!)
    float shMask = clamp(vAo, 0.0, 1.0);
    float shSoft = smoothstep(0.18, 0.94, shMask);
    float alpha = clamp(shSoft * shSoft * 0.34, 0.0, 0.36);
    vec3 shadowCol = vec3(0.022, 0.014, 0.012) * uExposure * uHdrEncode;
    fragColor = vec4(shadowCol, alpha);
  } else if (vMat > 197.5) {
    // 198 EyeTearMeniscus: wet translucent lacrimal meniscus strip bridging lids & sclera (IOR 1.337)
    float fres = 0.021 + 0.979 * pow(1.0 - ndv, 4.2);
    float spKey = evalGgxSpec(n, v, lKey, 0.018, 0.025);
    vec3 catchL = evalOctaboxCatchlight(reflD, lKey, 0.018, uLightPreset);
    vec3 wetCol = (vec3(0.38, 0.28, 0.26) * 0.10 + vec3(3.1, 2.8, 2.4) * spKey * 0.85 + catchL * 0.48 + vec3(0.45, 0.52, 0.60) * fres * 0.22) * uExposure;
    float alpha = clamp(0.08 + fres * 0.24 + clamp(spKey * 0.48, 0.0, 0.42), 0.0, 0.62);
    fragColor = vec4(clamp(wetCol * uHdrEncode / max(alpha, 0.08), 0.0, 65000.0), alpha);
  } else {
    // 196 GearOpticalLens: curved optical eyeglass / goggle glass lens (IOR 1.52) with subtle emerald-cyan AR coating!
    float fres = 0.040 + 0.960 * pow(1.0 - ndv, 4.6);
    float spKey = evalGgxSpec(n, v, lKey, 0.020, 0.042);
    float spRim = evalGgxSpec(n, v, lRim, 0.036, 0.042);
    vec3 catchL = evalOctaboxCatchlight(reflD, lKey, 0.024, uLightPreset);
    vec3 arTint = vec3(0.28, 0.88, 0.72);
    vec3 glassRefl = (vec3(2.8, 2.65, 2.5) * spKey * 0.55 + vec3(1.0, 1.2, 1.4) * spRim * 0.42
                    + catchL * 0.20 + arTint * (fres * 0.24 + spKey * 0.16)) * uExposure;
    float alpha = clamp(0.045 + fres * 0.26 + clamp(dot(glassRefl, vec3(0.25, 0.50, 0.25)) * 0.18, 0.0, 0.34), 0.04, 0.48);
    fragColor = vec4(clamp(glassRefl * uHdrEncode / max(alpha, 0.06), 0.0, 65000.0), alpha);
  }
}
)GLSL";

}  // namespace

float fresnel_f0_from_ior(float ior) noexcept {
  const float r = (ior - 1.0f) / std::max(ior + 1.0f, 1e-4f);
  return r * r;
}

float cranial_suture_visibility_for_age(double age_years) noexcept {
  // Meindl & Lovejoy (1985, PMID:4073235): open serrate sutures in young adults (18-28y)
  // progressively synostose/obliterate through middle and late adulthood (35-95y).
  const float age_morph = static_cast<float>((age_years - 28.0) / (82.0 - 28.0));
  const float t = std::clamp((age_morph - 0.12f) / (1.08f - 0.12f), 0.0f, 1.0f);
  const float smooth = t * t * (3.0f - 2.0f * t);
  return 1.0f - 0.84f * smooth;
}

TissueOpticalProfile tissue_optical_profile(anatomy::BoneMaterialKind kind) noexcept {
  using K = anatomy::BoneMaterialKind;
  switch (kind) {
    case K::CorticalBone:
      return {"cortical_bone", {0.72f, 0.63f, 0.49f}, {0.96f, 0.48f, 0.22f}, 0.34f, 1.52f, fresnel_f0_from_ior(1.52f), 0.26f, 0.18f, 0.40f, 1350.0f};
    case K::IntervertebralDisc:
      return {"intervertebral_disc", {0.50f, 0.53f, 0.55f}, {0.78f, 0.76f, 0.74f}, 0.30f, 1.44f, fresnel_f0_from_ior(1.44f), 0.46f, 0.16f, 0.54f, 85.0f};
    case K::CostalCartilage:
      return {"costal_cartilage", {0.59f, 0.65f, 0.66f}, {0.76f, 0.82f, 0.86f}, 0.28f, 1.42f, fresnel_f0_from_ior(1.42f), 0.36f, 0.22f, 0.64f, 120.0f};
    case K::DentalEnamel:
      return {"dental_enamel", {0.95f, 0.92f, 0.85f}, {1.00f, 0.86f, 0.62f}, 0.14f, 1.62f, fresnel_f0_from_ior(1.62f), 0.52f, 0.07f, 0.62f, 2650.0f};
    case K::PubicSymphysis:
      return {"pubic_symphysis", {0.48f, 0.53f, 0.56f}, {0.78f, 0.76f, 0.74f}, 0.28f, 1.44f, fresnel_f0_from_ior(1.44f), 0.48f, 0.14f, 0.52f, 95.0f};
    case K::EndostealMarrow:
      return {"endosteal_marrow", {0.34f, 0.17f, 0.09f}, {0.88f, 0.28f, 0.16f}, 0.64f, 1.40f, fresnel_f0_from_ior(1.40f), 0.28f, 0.18f, 0.35f, 45.0f};
    case K::NeoplasticOsteoid:
      return {"neoplastic_osteoid", {0.54f, 0.30f, 0.18f}, {0.92f, 0.24f, 0.18f}, 0.50f, 1.48f, fresnel_f0_from_ior(1.48f), 0.28f, 0.20f, 0.38f, 680.0f};
    case K::OsteolyticLesion:
      return {"osteolytic_lesion", {0.14f, 0.024f, 0.022f}, {0.72f, 0.14f, 0.14f}, 0.82f, 1.38f, fresnel_f0_from_ior(1.38f), 0.18f, 0.24f, 0.18f, 40.0f};
    case K::SyndesmophyteOssification:
      return {"syndesmophyte_ossification", {0.62f, 0.52f, 0.36f}, {0.92f, 0.52f, 0.26f}, 0.46f, 1.52f, fresnel_f0_from_ior(1.52f), 0.18f, 0.22f, 0.32f, 1180.0f};
    case K::NeuralCanal:
      return {"neural_canal", {0.78f, 0.54f, 0.085f}, {1.00f, 0.82f, 0.25f}, 0.30f, 1.42f, fresnel_f0_from_ior(1.42f), 0.45f, 0.15f, 0.46f, 40.0f};
    case K::ArterialCanal:
      return {"arterial_canal", {0.62f, 0.048f, 0.055f}, {1.00f, 0.20f, 0.18f}, 0.25f, 1.40f, fresnel_f0_from_ior(1.40f), 0.64f, 0.11f, 0.48f, 55.0f};
    case K::VenousSinusGroove:
      return {"venous_sinus_groove", {0.055f, 0.18f, 0.62f}, {0.24f, 0.46f, 1.00f}, 0.28f, 1.40f, fresnel_f0_from_ior(1.40f), 0.58f, 0.12f, 0.40f, 52.0f};
    case K::LabyrinthMembrane:
      return {"labyrinth_membrane", {0.08f, 0.58f, 0.64f}, {0.25f, 0.90f, 0.95f}, 0.22f, 1.38f, fresnel_f0_from_ior(1.38f), 0.68f, 0.10f, 0.52f, 35.0f};
    case K::AirCellCavity:
      return {"air_cell_cavity", {0.08f, 0.17f, 0.24f}, {0.24f, 0.45f, 0.60f}, 0.60f, 1.00f, 0.02f, 0.14f, 0.28f, 0.20f, -950.0f};
    case K::DentalDentin:
      return {"dental_dentin", {0.69f, 0.58f, 0.32f}, {0.96f, 0.68f, 0.32f}, 0.34f, 1.54f, fresnel_f0_from_ior(1.54f), 0.26f, 0.18f, 0.44f, 1750.0f};
    case K::DentalPulp:
      return {"dental_pulp", {0.62f, 0.072f, 0.105f}, {1.00f, 0.20f, 0.24f}, 0.24f, 1.38f, fresnel_f0_from_ior(1.38f), 0.72f, 0.10f, 0.62f, 35.0f};
    case K::CariesLesion:
      return {"caries_lesion", {0.07f, 0.026f, 0.010f}, {0.35f, 0.14f, 0.05f}, 0.86f, 1.45f, fresnel_f0_from_ior(1.45f), 0.08f, 0.30f, 0.06f, 65.0f};
    case K::TrabecularArch:
      return {"trabecular_arch", {0.68f, 0.56f, 0.38f}, {0.94f, 0.56f, 0.28f}, 0.44f, 1.50f, fresnel_f0_from_ior(1.50f), 0.20f, 0.20f, 0.42f, 780.0f};
    case K::ArticularCartilage:
      return {"articular_cartilage", {0.76f, 0.81f, 0.84f}, {0.76f, 0.88f, 0.95f}, 0.13f, 1.41f, fresnel_f0_from_ior(1.41f), 0.88f, 0.06f, 0.68f, 95.0f};
    case K::DentalPlaque:
      return {"dental_plaque", {0.86f, 0.81f, 0.52f}, {0.96f, 0.86f, 0.48f}, 0.76f, 1.37f, fresnel_f0_from_ior(1.37f), 0.14f, 0.28f, 0.36f, 18.0f};
    case K::DentalCalculus:
      return {"dental_calculus", {0.62f, 0.50f, 0.24f}, {0.78f, 0.56f, 0.22f}, 0.74f, 1.50f, fresnel_f0_from_ior(1.50f), 0.06f, 0.36f, 0.14f, 960.0f};
    case K::DentalAmalgam:
      return {"dental_amalgam", {0.66f, 0.68f, 0.71f}, {0.0f, 0.0f, 0.0f}, 0.26f, 2.40f, 0.68f, 0.0f, 0.12f, 0.0f, 8500.0f};
    case K::DentalCompositeResin:
      return {"dental_composite_resin", {0.91f, 0.87f, 0.77f}, {0.96f, 0.84f, 0.62f}, 0.17f, 1.54f, fresnel_f0_from_ior(1.54f), 0.56f, 0.09f, 0.42f, 1450.0f};
    case K::DentalGoldAlloy:
      return {"dental_gold_alloy", {0.94f, 0.73f, 0.26f}, {0.0f, 0.0f, 0.0f}, 0.20f, 2.80f, 0.90f, 0.0f, 0.10f, 0.0f, 14000.0f};
    case K::DentalCeramicCrown:
      return {"dental_ceramic_crown", {0.97f, 0.965f, 0.95f}, {0.96f, 0.94f, 0.90f}, 0.08f, 1.68f, fresnel_f0_from_ior(1.68f), 0.84f, 0.04f, 0.48f, 3200.0f};
    case K::TitaniumImplant:
      return {"titanium_implant", {0.64f, 0.67f, 0.71f}, {0.0f, 0.0f, 0.0f}, 0.28f, 2.50f, 0.64f, 0.0f, 0.12f, 0.0f, 4800.0f};
    case K::PurulentAbscessPus:
      return {"purulent_abscess_pus", {0.84f, 0.82f, 0.34f}, {0.95f, 0.88f, 0.30f}, 0.22f, 1.37f, fresnel_f0_from_ior(1.37f), 0.82f, 0.08f, 0.56f, 22.0f};
    case K::GuttaPerchaEndo:
      return {"gutta_percha_endo", {0.86f, 0.40f, 0.35f}, {0.98f, 0.46f, 0.38f}, 0.44f, 1.52f, fresnel_f0_from_ior(1.52f), 0.24f, 0.22f, 0.36f, 2600.0f};
    case K::CobaltChromeAlloy:
      return {"cobalt_chrome_alloy", {0.85f, 0.88f, 0.91f}, {0.0f, 0.0f, 0.0f}, 0.11f, 2.75f, 0.84f, 0.0f, 0.08f, 0.0f, 10500.0f};
    case K::AnodizedTitaniumBlue:
      return {"anodized_titanium_blue", {0.25f, 0.48f, 0.82f}, {0.0f, 0.0f, 0.0f}, 0.24f, 2.50f, 0.66f, 0.0f, 0.10f, 0.0f, 4800.0f};
    case K::PeekPolymerCage:
      return {"peek_polymer_cage", {0.74f, 0.65f, 0.48f}, {0.82f, 0.72f, 0.48f}, 0.36f, 1.65f, fresnel_f0_from_ior(1.65f), 0.22f, 0.18f, 0.16f, 110.0f};
    case K::PmmaBoneCement:
      return {"pmma_bone_cement", {0.85f, 0.87f, 0.87f}, {0.86f, 0.88f, 0.90f}, 0.28f, 1.49f, fresnel_f0_from_ior(1.49f), 0.42f, 0.14f, 0.28f, 1600.0f};
    case K::FibrousLigament:
      return {"fibrous_ligament", {0.87f, 0.85f, 0.79f}, {0.96f, 0.82f, 0.68f}, 0.26f, 1.44f, fresnel_f0_from_ior(1.44f), 0.58f, 0.11f, 0.48f, 75.0f};
    case K::JointCapsule:
      return {"joint_capsule", {0.83f, 0.79f, 0.70f}, {0.95f, 0.74f, 0.58f}, 0.34f, 1.42f, fresnel_f0_from_ior(1.42f), 0.44f, 0.15f, 0.54f, 60.0f};
    case K::InterosseousMembrane:
      return {"interosseous_membrane", {0.80f, 0.78f, 0.73f}, {0.92f, 0.80f, 0.68f}, 0.36f, 1.42f, fresnel_f0_from_ior(1.42f), 0.36f, 0.18f, 0.56f, 55.0f};
    case K::InjuredLigamentTear:
      return {"injured_ligament_tear", {0.56f, 0.12f, 0.11f}, {0.95f, 0.22f, 0.18f}, 0.44f, 1.40f, fresnel_f0_from_ior(1.40f), 0.45f, 0.14f, 0.62f, 48.0f};
    case K::SkeletalMuscleBelly:
      return {"skeletal_muscle_belly", {0.55f, 0.14f, 0.12f}, {0.98f, 0.18f, 0.13f}, 0.46f, 1.41f, fresnel_f0_from_ior(1.41f), 0.20f, 0.34f, 0.64f, 55.0f};
    case K::DenseTendon:
      return {"dense_tendon", {0.90f, 0.87f, 0.80f}, {0.98f, 0.82f, 0.66f}, 0.23f, 1.45f, fresnel_f0_from_ior(1.45f), 0.70f, 0.09f, 0.48f, 72.0f};
    case K::DeepFasciaAponeurosis:
      return {"deep_fascia_aponeurosis", {0.85f, 0.84f, 0.80f}, {0.92f, 0.82f, 0.74f}, 0.29f, 1.43f, fresnel_f0_from_ior(1.43f), 0.54f, 0.14f, 0.52f, 58.0f};
    case K::FatiguedStrainedMuscle:
      return {"fatigued_strained_muscle", {0.38f, 0.045f, 0.044f}, {0.96f, 0.14f, 0.10f}, 0.37f, 1.40f, fresnel_f0_from_ior(1.40f), 0.62f, 0.13f, 0.68f, 50.0f};
    case K::SubcutaneousAdipose:
      return {"subcutaneous_adipose", {0.90f, 0.72f, 0.26f}, {0.99f, 0.76f, 0.24f}, 0.24f, 1.46f, fresnel_f0_from_ior(1.46f), 0.66f, 0.10f, 0.72f, -95.0f};
    case K::HumanSkin:
      return {"human_skin", {0.86f, 0.66f, 0.57f}, {0.98f, 0.36f, 0.22f}, 0.42f, 1.40f, fresnel_f0_from_ior(1.40f), 0.22f, 0.20f, 0.76f, 42.0f};
    case K::ScleraCornea:
      return {"sclera_cornea", {0.92f, 0.90f, 0.88f}, {0.96f, 0.64f, 0.56f}, 0.07f, 1.38f, fresnel_f0_from_ior(1.38f), 0.96f, 0.03f, 0.54f, 35.0f};
    case K::IrisBlue:
      return {"iris_blue", {0.22f, 0.46f, 0.74f}, {0.28f, 0.62f, 0.92f}, 0.05f, 1.38f, fresnel_f0_from_ior(1.38f), 0.98f, 0.02f, 0.20f, 38.0f};
    case K::LipMucosa:
      return {"lip_mucosa", {0.66f, 0.27f, 0.28f}, {0.98f, 0.22f, 0.20f}, 0.26f, 1.39f, fresnel_f0_from_ior(1.39f), 0.48f, 0.13f, 0.78f, 40.0f};
    case K::KeratinNail:
      return {"keratin_nail", {0.91f, 0.77f, 0.73f}, {0.98f, 0.54f, 0.48f}, 0.14f, 1.51f, fresnel_f0_from_ior(1.51f), 0.80f, 0.06f, 0.58f, 120.0f};
    case K::PeripheralNerve:
      return {"peripheral_nerve", {0.88f, 0.78f, 0.38f}, {0.98f, 0.86f, 0.38f}, 0.24f, 1.42f, fresnel_f0_from_ior(1.42f), 0.62f, 0.11f, 0.54f, 32.0f};
    case K::ModestyGarment:
      return {"modesty_garment", {0.15f, 0.17f, 0.22f}, {0.20f, 0.22f, 0.26f}, 0.76f, 1.35f, 0.025f, 0.04f, 0.50f, 0.04f, -350.0f};
    case K::CardiacMyocardium:
      return {"cardiac_myocardium", {0.48f, 0.12f, 0.11f}, {0.96f, 0.16f, 0.12f}, 0.30f, 1.41f, fresnel_f0_from_ior(1.41f), 0.48f, 0.16f, 0.68f, 45.0f};
    case K::SystemicArtery:
      return {"systemic_artery", {0.74f, 0.14f, 0.12f}, {0.99f, 0.24f, 0.18f}, 0.24f, 1.40f, fresnel_f0_from_ior(1.40f), 0.58f, 0.12f, 0.66f, 42.0f};
    case K::SystemicVein:
      return {"systemic_vein", {0.20f, 0.28f, 0.48f}, {0.30f, 0.44f, 0.78f}, 0.27f, 1.39f, fresnel_f0_from_ior(1.39f), 0.54f, 0.13f, 0.58f, 38.0f};
    case K::PulmonaryArtery:
      return {"pulmonary_artery", {0.31f, 0.26f, 0.50f}, {0.46f, 0.34f, 0.76f}, 0.28f, 1.40f, fresnel_f0_from_ior(1.40f), 0.52f, 0.14f, 0.56f, 40.0f};
    case K::CardiacValveLeaflet:
      return {"cardiac_valve_leaflet", {0.91f, 0.87f, 0.83f}, {0.98f, 0.74f, 0.66f}, 0.19f, 1.44f, fresnel_f0_from_ior(1.44f), 0.72f, 0.08f, 0.64f, 58.0f};
    case K::PericardialMembrane:
      return {"pericardial_membrane", {0.90f, 0.82f, 0.78f}, {0.98f, 0.66f, 0.58f}, 0.26f, 1.41f, fresnel_f0_from_ior(1.41f), 0.46f, 0.16f, 0.68f, 36.0f};
    case K::CardiacConductionFiber:
      return {"cardiac_conduction_fiber", {0.96f, 0.86f, 0.40f}, {1.00f, 0.88f, 0.34f}, 0.22f, 1.42f, fresnel_f0_from_ior(1.42f), 0.62f, 0.12f, 0.74f, 40.0f};
    case K::LungParenchyma:
      return {"lung_parenchyma", {0.72f, 0.38f, 0.39f}, {0.98f, 0.28f, 0.26f}, 0.36f, 1.40f, fresnel_f0_from_ior(1.40f), 0.42f, 0.15f, 0.72f, -780.0f};
    case K::TrachealCartilage:
      return {"tracheal_cartilage", {0.84f, 0.87f, 0.90f}, {0.76f, 0.89f, 0.96f}, 0.29f, 1.43f, fresnel_f0_from_ior(1.43f), 0.34f, 0.18f, 0.58f, 70.0f};
    case K::BronchialWall:
      return {"bronchial_wall", {0.79f, 0.61f, 0.58f}, {0.98f, 0.44f, 0.36f}, 0.35f, 1.41f, fresnel_f0_from_ior(1.41f), 0.32f, 0.20f, 0.64f, 35.0f};
    case K::LaryngealCartilage:
      return {"laryngeal_cartilage", {0.81f, 0.85f, 0.88f}, {0.74f, 0.88f, 0.96f}, 0.34f, 1.44f, fresnel_f0_from_ior(1.44f), 0.34f, 0.18f, 0.60f, 95.0f};
    case K::DiaphragmMuscle:
      return {"diaphragm_muscle", {0.34f, 0.06f, 0.05f}, {0.96f, 0.15f, 0.11f}, 0.38f, 1.41f, fresnel_f0_from_ior(1.41f), 0.25f, 0.22f, 0.66f, 50.0f};
    case K::DiaphragmCentralTendon:
      return {"diaphragm_central_tendon", {0.87f, 0.84f, 0.79f}, {0.96f, 0.80f, 0.68f}, 0.24f, 1.44f, fresnel_f0_from_ior(1.44f), 0.34f, 0.18f, 0.56f, 70.0f};
    case K::ParietalPleura:
      return {"parietal_pleura", {0.88f, 0.85f, 0.86f}, {0.96f, 0.74f, 0.76f}, 0.23f, 1.40f, fresnel_f0_from_ior(1.40f), 0.48f, 0.14f, 0.70f, 20.0f};
    case K::HepaticParenchyma:
      return {"hepatic_parenchyma", {0.35f, 0.08f, 0.065f}, {0.94f, 0.18f, 0.12f}, 0.19f, 1.42f, fresnel_f0_from_ior(1.42f), 0.64f, 0.10f, 0.58f, 60.0f};
    case K::HepaticFalciformLigament:
      return {"hepatic_falciform_ligament", {0.88f, 0.84f, 0.80f}, {0.98f, 0.76f, 0.68f}, 0.23f, 1.41f, fresnel_f0_from_ior(1.41f), 0.46f, 0.14f, 0.68f, 30.0f};
    case K::GallbladderWall:
      return {"gallbladder_wall", {0.17f, 0.38f, 0.19f}, {0.34f, 0.84f, 0.36f}, 0.20f, 1.41f, fresnel_f0_from_ior(1.41f), 0.58f, 0.11f, 0.62f, 22.0f};
    case K::BiliaryDuct:
      return {"biliary_duct", {0.45f, 0.56f, 0.20f}, {0.76f, 0.88f, 0.26f}, 0.24f, 1.41f, fresnel_f0_from_ior(1.41f), 0.48f, 0.14f, 0.64f, 28.0f};
    case K::PortalVein:
      return {"portal_vein", {0.32f, 0.20f, 0.55f}, {0.56f, 0.30f, 0.88f}, 0.25f, 1.40f, fresnel_f0_from_ior(1.40f), 0.50f, 0.14f, 0.46f, 42.0f};
    case K::PancreaticParenchyma:
      return {"pancreatic_parenchyma", {0.86f, 0.68f, 0.48f}, {0.98f, 0.66f, 0.34f}, 0.36f, 1.40f, fresnel_f0_from_ior(1.40f), 0.34f, 0.18f, 0.66f, 45.0f};
    case K::PancreaticDuct:
      return {"pancreatic_duct", {0.88f, 0.84f, 0.73f}, {0.98f, 0.86f, 0.58f}, 0.27f, 1.41f, fresnel_f0_from_ior(1.41f), 0.40f, 0.16f, 0.60f, 30.0f};
    case K::SplenicParenchyma:
      return {"splenic_parenchyma", {0.32f, 0.06f, 0.11f}, {0.92f, 0.16f, 0.24f}, 0.21f, 1.42f, fresnel_f0_from_ior(1.42f), 0.60f, 0.11f, 0.62f, 52.0f};
    case K::GiEsophagusMucosa:
      return {"gi_esophagus_mucosa", {0.68f, 0.32f, 0.30f}, {0.98f, 0.28f, 0.22f}, 0.28f, 1.41f, fresnel_f0_from_ior(1.41f), 0.44f, 0.14f, 0.68f, 38.0f};
    case K::GiStomachWall:
      return {"gi_stomach_wall", {0.75f, 0.37f, 0.34f}, {0.98f, 0.30f, 0.22f}, 0.20f, 1.41f, fresnel_f0_from_ior(1.41f), 0.58f, 0.10f, 0.72f, 32.0f};
    case K::GiSmallIntestine:
      return {"gi_small_intestine", {0.76f, 0.42f, 0.39f}, {0.99f, 0.34f, 0.26f}, 0.22f, 1.41f, fresnel_f0_from_ior(1.41f), 0.56f, 0.11f, 0.72f, 25.0f};
    case K::GiColonWall:
      return {"gi_colon_wall", {0.69f, 0.49f, 0.44f}, {0.98f, 0.44f, 0.34f}, 0.25f, 1.41f, fresnel_f0_from_ior(1.41f), 0.52f, 0.12f, 0.68f, 15.0f};
    case K::GiRectumWall:
      return {"gi_rectum_wall", {0.57f, 0.27f, 0.27f}, {0.96f, 0.26f, 0.22f}, 0.24f, 1.41f, fresnel_f0_from_ior(1.41f), 0.52f, 0.12f, 0.66f, 36.0f};
    case K::GiTaeniaColi:
      return {"gi_taenia_coli", {0.86f, 0.81f, 0.76f}, {0.98f, 0.72f, 0.62f}, 0.26f, 1.42f, fresnel_f0_from_ior(1.42f), 0.44f, 0.15f, 0.62f, 45.0f};
    case K::GiMesenteryAdipose:
      return {"gi_mesentery_adipose", {0.90f, 0.74f, 0.37f}, {1.00f, 0.76f, 0.28f}, 0.28f, 1.40f, fresnel_f0_from_ior(1.40f), 0.48f, 0.13f, 0.72f, -75.0f};
    case K::GiGastricMucosa:
      return {"gi_gastric_mucosa", {0.48f, 0.09f, 0.11f}, {0.98f, 0.18f, 0.18f}, 0.17f, 1.42f, fresnel_f0_from_ior(1.42f), 0.68f, 0.09f, 0.70f, 40.0f};
    case K::RenalCapsule:
      return {"renal_capsule", {0.43f, 0.13f, 0.11f}, {0.94f, 0.22f, 0.18f}, 0.19f, 1.42f, fresnel_f0_from_ior(1.42f), 0.64f, 0.10f, 0.62f, 48.0f};
    case K::RenalCortex:
      return {"renal_cortex", {0.67f, 0.33f, 0.26f}, {0.96f, 0.32f, 0.22f}, 0.28f, 1.41f, fresnel_f0_from_ior(1.41f), 0.46f, 0.14f, 0.66f, 45.0f};
    case K::RenalMedullaPyramid:
      return {"renal_medulla_pyramid", {0.37f, 0.07f, 0.09f}, {0.94f, 0.18f, 0.20f}, 0.22f, 1.42f, fresnel_f0_from_ior(1.42f), 0.54f, 0.11f, 0.62f, 42.0f};
    case K::RenalPelvisUreter:
      return {"renal_pelvis_ureter", {0.86f, 0.81f, 0.70f}, {0.98f, 0.78f, 0.56f}, 0.24f, 1.41f, fresnel_f0_from_ior(1.41f), 0.48f, 0.13f, 0.64f, 30.0f};
    case K::AdrenalGland:
      return {"adrenal_gland", {0.86f, 0.66f, 0.22f}, {1.00f, 0.72f, 0.22f}, 0.26f, 1.41f, fresnel_f0_from_ior(1.41f), 0.48f, 0.13f, 0.66f, 22.0f};
    case K::UrinaryBladderWall:
      return {"urinary_bladder_wall", {0.79f, 0.49f, 0.43f}, {0.99f, 0.40f, 0.30f}, 0.20f, 1.41f, fresnel_f0_from_ior(1.41f), 0.58f, 0.10f, 0.72f, 20.0f};
    case K::UrethraMucosa:
      return {"urethra_mucosa", {0.68f, 0.34f, 0.35f}, {0.98f, 0.30f, 0.26f}, 0.23f, 1.41f, fresnel_f0_from_ior(1.41f), 0.54f, 0.12f, 0.68f, 32.0f};
    case K::CerebralCortex:
      return {"cerebral_cortex", {0.83f, 0.64f, 0.59f}, {0.99f, 0.44f, 0.36f}, 0.19f, 1.41f, fresnel_f0_from_ior(1.41f), 0.64f, 0.095f, 0.72f, 36.0f};
    case K::CerebralWhiteMatter:
      return {"cerebral_white_matter", {0.90f, 0.86f, 0.81f}, {0.99f, 0.82f, 0.68f}, 0.19f, 1.41f, fresnel_f0_from_ior(1.41f), 0.58f, 0.10f, 0.62f, 30.0f};
    case K::DeepGrayNuclei:
      return {"deep_gray_nuclei", {0.69f, 0.48f, 0.45f}, {0.98f, 0.44f, 0.38f}, 0.22f, 1.41f, fresnel_f0_from_ior(1.41f), 0.56f, 0.11f, 0.66f, 37.0f};
    case K::CerebellumFolia:
      return {"cerebellum_folia", {0.75f, 0.54f, 0.48f}, {0.98f, 0.46f, 0.38f}, 0.24f, 1.41f, fresnel_f0_from_ior(1.41f), 0.58f, 0.11f, 0.68f, 36.0f};
    case K::BrainstemSpinalCord:
      return {"brainstem_spinal_cord", {0.85f, 0.77f, 0.70f}, {0.98f, 0.72f, 0.56f}, 0.21f, 1.41f, fresnel_f0_from_ior(1.41f), 0.56f, 0.11f, 0.66f, 32.0f};
    case K::VentricularCsf:
      return {"ventricular_csf", {0.43f, 0.72f, 0.87f}, {0.42f, 0.82f, 1.00f}, 0.09f, 1.34f, fresnel_f0_from_ior(1.34f), 0.82f, 0.06f, 0.80f, 8.0f};
    case K::ChoroidPlexus:
      return {"choroid_plexus", {0.64f, 0.18f, 0.20f}, {0.99f, 0.24f, 0.22f}, 0.20f, 1.41f, fresnel_f0_from_ior(1.41f), 0.62f, 0.10f, 0.72f, 42.0f};
    case K::MeningesDura:
      return {"meninges_dura", {0.82f, 0.80f, 0.77f}, {0.92f, 0.82f, 0.74f}, 0.26f, 1.42f, fresnel_f0_from_ior(1.42f), 0.46f, 0.14f, 0.46f, 38.0f};
    case K::LungCutParenchyma:
      return {"lung_cut_parenchyma", {0.66f, 0.34f, 0.36f}, {0.98f, 0.36f, 0.34f}, 0.46f, 1.38f, fresnel_f0_from_ior(1.38f), 0.28f, 0.16f, 0.64f, -760.0f};
    case K::LiverCutParenchyma:
      return {"liver_cut_parenchyma", {0.31f, 0.07f, 0.055f}, {0.92f, 0.18f, 0.14f}, 0.19f, 1.42f, fresnel_f0_from_ior(1.42f), 0.68f, 0.09f, 0.58f, 58.0f};
    case K::HeartEndocardiumWall:
      return {"heart_endocardium_wall", {0.46f, 0.11f, 0.11f}, {0.98f, 0.22f, 0.18f}, 0.20f, 1.42f, fresnel_f0_from_ior(1.42f), 0.66f, 0.095f, 0.68f, 46.0f};
    case K::EndocrineThyroid:
      return {"endocrine_thyroid", {0.54f, 0.17f, 0.18f}, {0.98f, 0.24f, 0.20f}, 0.19f, 1.42f, fresnel_f0_from_ior(1.42f), 0.68f, 0.09f, 0.66f, 85.0f};
    case K::EndocrineThymus:
      return {"endocrine_thymus", {0.76f, 0.56f, 0.48f}, {0.96f, 0.56f, 0.34f}, 0.25f, 1.40f, fresnel_f0_from_ior(1.40f), 0.50f, 0.13f, 0.68f, 10.0f};
    case K::ReproductiveUterusProstate:
      return {"reproductive_uterus_prostate", {0.57f, 0.26f, 0.27f}, {0.96f, 0.28f, 0.24f}, 0.21f, 1.42f, fresnel_f0_from_ior(1.42f), 0.62f, 0.10f, 0.64f, 40.0f};
    case K::ReproductiveGonad:
      return {"reproductive_gonad", {0.84f, 0.74f, 0.68f}, {0.95f, 0.52f, 0.44f}, 0.22f, 1.41f, fresnel_f0_from_ior(1.41f), 0.58f, 0.12f, 0.66f, 35.0f};
    case K::ReproductiveMucosa:
      return {"reproductive_mucosa", {0.74f, 0.34f, 0.35f}, {0.98f, 0.32f, 0.30f}, 0.19f, 1.42f, fresnel_f0_from_ior(1.42f), 0.72f, 0.085f, 0.72f, 34.0f};
    case K::LymphaticVessel:
      return {"lymphatic_vessel", {0.51f, 0.78f, 0.57f}, {0.56f, 0.94f, 0.64f}, 0.16f, 1.41f, fresnel_f0_from_ior(1.41f), 0.72f, 0.08f, 0.76f, 15.0f};
    case K::LymphNode:
      return {"lymph_node", {0.24f, 0.52f, 0.32f}, {0.42f, 0.88f, 0.52f}, 0.19f, 1.41f, fresnel_f0_from_ior(1.41f), 0.66f, 0.095f, 0.68f, 32.0f};
    case K::ReproductiveJunctionalZone:
      return {"reproductive_junctional_zone", {0.33f, 0.11f, 0.14f}, {0.92f, 0.20f, 0.22f}, 0.25f, 1.42f, fresnel_f0_from_ior(1.42f), 0.54f, 0.115f, 0.62f, 44.0f};
    case K::ReproductiveGlandularStroma:
      return {"reproductive_glandular_stroma", {0.78f, 0.52f, 0.40f}, {0.98f, 0.48f, 0.30f}, 0.29f, 1.41f, fresnel_f0_from_ior(1.41f), 0.46f, 0.13f, 0.68f, 38.0f};
    case K::ReproductiveFollicleFluid:
      return {"reproductive_follicle_fluid", {0.90f, 0.79f, 0.64f}, {1.00f, 0.82f, 0.46f}, 0.10f, 1.36f, fresnel_f0_from_ior(1.36f), 0.86f, 0.055f, 0.86f, 12.0f};
    case K::ReproductivePeritonealFold:
      return {"reproductive_peritoneal_fold", {0.90f, 0.80f, 0.77f}, {0.98f, 0.64f, 0.58f}, 0.31f, 1.40f, fresnel_f0_from_ior(1.40f), 0.38f, 0.16f, 0.78f, 28.0f};
    case K::AutonomicGanglion:
      return {"autonomic_ganglion", {0.74f, 0.40f, 0.10f}, {1.00f, 0.56f, 0.14f}, 0.20f, 1.42f, fresnel_f0_from_ior(1.42f), 0.66f, 0.095f, 0.62f, 35.0f};
    case K::LymphoidMalt:
      return {"lymphoid_malt", {0.72f, 0.35f, 0.39f}, {0.98f, 0.34f, 0.38f}, 0.22f, 1.41f, fresnel_f0_from_ior(1.41f), 0.64f, 0.095f, 0.74f, 36.0f};
    case K::ChyleLacteal:
      return {"chyle_lacteal", {0.80f, 0.90f, 0.79f}, {0.76f, 0.98f, 0.78f}, 0.13f, 1.38f, fresnel_f0_from_ior(1.38f), 0.80f, 0.065f, 0.84f, 12.0f};
    case K::VisceralAdipose:
      return {"visceral_adipose", {0.86f, 0.60f, 0.15f}, {0.99f, 0.66f, 0.16f}, 0.19f, 1.44f, fresnel_f0_from_ior(1.44f), 0.72f, 0.085f, 0.76f, -88.0f};
    case K::MammaryParenchyma:
      return {"mammary_parenchyma", {0.86f, 0.71f, 0.69f}, {0.98f, 0.58f, 0.54f}, 0.22f, 1.41f, fresnel_f0_from_ior(1.41f), 0.64f, 0.095f, 0.78f, 28.0f};
    case K::HairStrand:
      return {"hair_strand", {0.28f, 0.20f, 0.10f}, {0.62f, 0.42f, 0.22f}, 0.28f, 1.55f, fresnel_f0_from_ior(1.55f), 0.0f, 0.24f, 0.48f, 65.0f};
    case K::HairStrandGray:
      return {"hair_strand_gray", {0.72f, 0.73f, 0.75f}, {0.90f, 0.92f, 0.96f}, 0.26f, 1.55f, fresnel_f0_from_ior(1.55f), 0.0f, 0.22f, 0.55f, 65.0f};
    case K::ClothLayer0Cotton:
    case K::ClothLayer0Heavy:
      return {"cloth_outer", {0.10f, 0.12f, 0.16f}, {0.18f, 0.20f, 0.24f}, 0.80f, 1.50f, fresnel_f0_from_ior(1.50f), 0.0f, 0.40f, 0.04f, -380.0f};
    case K::ClothLayer1Shirt:
    case K::ClothLayer1Knit:
      return {"cloth_mid", {0.42f, 0.44f, 0.46f}, {0.50f, 0.52f, 0.54f}, 0.82f, 1.50f, fresnel_f0_from_ior(1.50f), 0.0f, 0.42f, 0.04f, -420.0f};
    case K::ClothLayer2Trousers:
      return {"cloth_lower", {0.07f, 0.09f, 0.13f}, {0.12f, 0.14f, 0.18f}, 0.82f, 1.50f, fresnel_f0_from_ior(1.50f), 0.0f, 0.42f, 0.04f, -380.0f};
    case K::ClothLayer3Accent:
      return {"cloth_accent", {0.22f, 0.26f, 0.30f}, {0.32f, 0.36f, 0.40f}, 0.78f, 1.50f, fresnel_f0_from_ior(1.50f), 0.0f, 0.38f, 0.04f, -360.0f};
    case K::GearLeather:
      return {"gear_leather", {0.07f, 0.045f, 0.03f}, {0.14f, 0.09f, 0.06f}, 0.46f, 1.52f, fresnel_f0_from_ior(1.52f), 0.24f, 0.18f, 0.04f, -180.0f};
    case K::GearMetalHardware:
      return {"gear_metal", {0.68f, 0.70f, 0.74f}, {0.68f, 0.70f, 0.74f}, 0.26f, 2.40f, 0.84f, 0.18f, 0.12f, 0.0f, 2800.0f};
    case K::GearOpticalLens:
      return {"gear_optical_lens", {0.06f, 0.11f, 0.14f}, {0.45f, 0.92f, 0.85f}, 0.05f, 1.52f, fresnel_f0_from_ior(1.52f), 0.96f, 0.025f, 0.0f, 450.0f};
    case K::NailKeratinPlate:
      return {"nail_keratin_plate", {0.76f, 0.60f, 0.56f}, {0.95f, 0.52f, 0.44f}, 0.24f, 1.54f, fresnel_f0_from_ior(1.54f), 0.58f, 0.08f, 0.46f, 120.0f};
    case K::EyeTearMeniscus:
      return {"eye_tear_meniscus", {0.92f, 0.94f, 0.96f}, {0.95f, 0.82f, 0.78f}, 0.025f, 1.337f, fresnel_f0_from_ior(1.337f), 0.98f, 0.015f, 0.30f, 15.0f};
    case K::EyeOcclusionShell:
      return {"eye_occlusion_shell", {0.06f, 0.03f, 0.03f}, {0.10f, 0.04f, 0.04f}, 0.90f, 1.34f, fresnel_f0_from_ior(1.34f), 0.0f, 0.50f, 0.0f, 10.0f};
    case K::CorneaRefractiveDome:
      return {"cornea_refractive_dome", {0.96f, 0.98f, 1.00f}, {0.92f, 0.96f, 1.00f}, 0.014f, 1.376f, fresnel_f0_from_ior(1.376f), 1.00f, 0.010f, 0.15f, 35.0f};
    case K::TongueDorsumMucosa:
      return {"tongue_dorsum_mucosa", {0.62f, 0.24f, 0.26f}, {0.98f, 0.18f, 0.18f}, 0.42f, 1.35f, fresnel_f0_from_ior(1.35f), 0.88f, 0.045f, 0.88f, 45.0f};
    case K::TongueVentralMucosa:
      return {"tongue_ventral_mucosa", {0.58f, 0.19f, 0.23f}, {0.96f, 0.22f, 0.26f}, 0.16f, 1.34f, fresnel_f0_from_ior(1.34f), 0.94f, 0.032f, 0.88f, 42.0f};
    case K::OralPalateGingiva:
      return {"oral_palate_gingiva", {0.66f, 0.28f, 0.29f}, {0.98f, 0.24f, 0.22f}, 0.26f, 1.35f, fresnel_f0_from_ior(1.35f), 0.84f, 0.055f, 0.82f, 44.0f};
    case K::SalivaryGlandParenchyma:
      return {"salivary_gland_parenchyma", {0.76f, 0.54f, 0.46f}, {0.96f, 0.46f, 0.32f}, 0.24f, 1.38f, fresnel_f0_from_ior(1.38f), 0.62f, 0.12f, 0.78f, 34.0f};
    case K::TearDropletRefractive:
      return {"tear_droplet_refractive", {0.94f, 0.96f, 0.99f}, {0.92f, 0.96f, 1.00f}, 0.012f, 1.337f, fresnel_f0_from_ior(1.337f), 1.00f, 0.010f, 0.22f, 10.0f};
    case K::HairVellusPeachFuzz:
      return {"hair_vellus_peach_fuzz", {0.86f, 0.76f, 0.64f}, {0.98f, 0.88f, 0.72f}, 0.34f, 1.54f, fresnel_f0_from_ior(1.54f), 0.38f, 0.20f, 0.82f, 25.0f};
    case K::AuricularElasticCartilage:
      return {"auricular_elastic_cartilage", {0.89f, 0.80f, 0.62f}, {0.96f, 0.68f, 0.36f}, 0.28f, 1.40f, fresnel_f0_from_ior(1.40f), 0.42f, 0.16f, 0.84f, 58.0f};
    case K::NasalHyalineCartilage:
      return {"nasal_hyaline_cartilage", {0.80f, 0.88f, 0.92f}, {0.74f, 0.88f, 0.98f}, 0.24f, 1.41f, fresnel_f0_from_ior(1.41f), 0.52f, 0.12f, 0.86f, 65.0f};
    case K::NasalRespiratoryMucosa:
      return {"nasal_respiratory_mucosa", {0.66f, 0.20f, 0.23f}, {0.98f, 0.18f, 0.18f}, 0.14f, 1.35f, fresnel_f0_from_ior(1.35f), 0.94f, 0.034f, 0.88f, 38.0f};
    case K::NasalOlfactoryEpithelium:
      return {"nasal_olfactory_epithelium", {0.82f, 0.63f, 0.27f}, {0.98f, 0.72f, 0.28f}, 0.19f, 1.36f, fresnel_f0_from_ior(1.36f), 0.80f, 0.055f, 0.76f, 30.0f};
  }
  return tissue_optical_profile(K::CorticalBone);
}

std::array<float, 3> agx_tonemap_srgb(std::array<float, 3> linear_hdr) noexcept {
  const float r0 = std::max(linear_hdr[0], 0.0f);
  const float g0 = std::max(linear_hdr[1], 0.0f);
  const float b0 = std::max(linear_hdr[2], 0.0f);

  // Column-major equivalent of Blender 4 / Wrensch AgX inset matrix
  float vx = 0.842479062253094f * r0 + 0.0784335999999992f * g0 + 0.0792237451477643f * b0;
  float vy = 0.0423282422610123f * r0 + 0.878468636469772f * g0 + 0.0791661274605434f * b0;
  float vz = 0.0423756549057051f * r0 + 0.0784336f * g0 + 0.879142973793104f * b0;

  auto curve = [](float x) -> float {
    float v = std::clamp((std::log2(std::max(x, 1e-6f)) + 12.47393f) / 16.5f, 0.0f, 1.0f);
    const float v2 = v * v, v4 = v2 * v2;
    return 15.5f * v4 * v2 - 40.14f * v4 * v + 31.96f * v4 - 6.868f * v2 * v +
           0.4298f * v2 + 0.1191f * v - 0.00232f;
  };
  vx = curve(vx);
  vy = curve(vy);
  vz = curve(vz);

  float ox = std::clamp(1.19687900512017f * vx - 0.0980208811401368f * vy - 0.0990297440797205f * vz, 0.0f, 1.0f);
  float oy = std::clamp(-0.0528968517574562f * vx + 1.15190312990417f * vy - 0.0989611768448433f * vz, 0.0f, 1.0f);
  float oz = std::clamp(-0.0529716355144438f * vx - 0.0980434501171241f * vy + 1.15107367264116f * vz, 0.0f, 1.0f);

  ox = std::pow(ox, 1.06f);
  oy = std::pow(oy, 1.06f);
  oz = std::pow(oz, 1.06f);
  const float luma = 0.2126f * ox + 0.7152f * oy + 0.0722f * oz;
  return {
      std::clamp(luma + (ox - luma) * 1.12f, 0.0f, 1.0f),
      std::clamp(luma + (oy - luma) * 1.12f, 0.0f, 1.0f),
      std::clamp(luma + (oz - luma) * 1.12f, 0.0f, 1.0f),
  };
}

std::array<float, 3> studio_key_light_dir(StudioLightPreset preset, float light_yaw_deg) noexcept {
  const float rad = light_yaw_deg * (kPi / 180.0f);
  const float bx = (preset == StudioLightPreset::OvercastDaylight) ? 0.62f
                   : ((preset == StudioLightPreset::GoldenHour) ? 0.72f : 0.52f);
  const float by = (preset == StudioLightPreset::SurgicalOR) ? 0.88f
                   : ((preset == StudioLightPreset::GoldenHour) ? 0.40f
                   : ((preset == StudioLightPreset::OvercastDaylight) ? 0.62f
                   : ((preset == StudioLightPreset::IndustrialLoft) ? 0.78f : 0.72f)));
  const float bz = (preset == StudioLightPreset::GoldenHour) ? 0.56f : 0.54f;
  const float rx = bx * std::cos(rad) + bz * std::sin(rad);
  const float rz = -bx * std::sin(rad) + bz * std::cos(rad);
  const float l = std::sqrt(rx * rx + by * by + rz * rz);
  return (l > 1e-6f) ? std::array<float, 3>{rx / l, by / l, rz / l} : std::array<float, 3>{0.5f, 0.7f, 0.5f};
}

StudioShaderSources studio_gles3_shaders() noexcept {
  return {
      kShadowVs, kShadowFs, kBoneVs, kBoneFs, kQuadVs, kBgFs,
      kFloorVs, kFloorFs, kSsaoFs, kSsaoBlurFs, kBloomExtractFs, kBloomBlurFs, kPostFs,
      kXrayAccVs, kXrayAccFs, kXrayPostFs, kSssssFs, kTransFs,
  };
}

}  // namespace bs::render
