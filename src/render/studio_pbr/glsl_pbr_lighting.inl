// SPDX-License-Identifier: AGPL-3.0-only
// Studio PBR fragment shader part 1/6: uniforms, procedural noise, cranial sutures, PCSS shadows, IBL, Multi-Scatter GGX & Chiang helpers.
R"GLSL(#version 300 es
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
  float mCor = (1.0 - smoothstep(0.00016, 0.00072, dCor)) * smoothstep(0.006, 0.020, q.y) * synVault;

  // 2. Sutura sagittalis (midline bregma -> lambda — richest fractal interdigitation!)
  float wSag = sutureZigzag(q.z, q, 3.7) * 1.45;
  float dSag = abs(q.x + wSag);
  float mSag = (1.0 - smoothstep(0.00016, 0.00076, dSag)) * smoothstep(0.026, 0.046, q.y)
             * (1.0 - smoothstep(-0.003, 0.011, q.z)) * smoothstep(-0.070, -0.054, q.z) * synVault;

  // 3. Sutura lambdoidea (inverted-V lambda -> asterion — deepest wormian-style serration!)
  float lamTargetZ = -0.066 + abs(q.x) * 0.34 - (q.y - 0.020) * 0.42;
  float wLam = sutureZigzag(abs(q.x) * 0.92 - q.y * 0.52, q, 6.4) * 1.55;
  float dLam = abs((q.z - lamTargetZ) + wLam);
  float mLam = (1.0 - smoothstep(0.00016, 0.00078, dLam)) * smoothstep(-0.026, -0.008, q.y)
             * (1.0 - smoothstep(0.044, 0.060, q.y)) * (1.0 - smoothstep(-0.042, -0.022, q.z)) * synLam;

  // 4. Sutura squamosa (smoothly beveled temporal squama arch — terminates cleanly at posterior Pterion!)
  float sqTargetY = 0.012 - (q.z + 0.012) * (q.z + 0.012) * 14.0;
  float wSq = sutureZigzag(q.z, q, 9.2) * 0.38;
  float dSq = abs((q.y - sqTargetY) + wSq);
  float mSq = (1.0 - smoothstep(0.00014, 0.00060, dSq)) * smoothstep(0.054, 0.063, abs(q.x))
            * smoothstep(-0.052, -0.036, q.z) * (1.0 - smoothstep(-0.004, 0.006, q.z)) * synLat;

  // 5. Textbook H-Shaped Pterion (Sphenoparietal bar linking posterior Sphenosquamosal & anterior Coronal/Sphenofrontal!)
  float pterMask = smoothstep(0.052, 0.061, abs(q.x));
  float wPt = sutureZigzag(q.z + q.y * 0.5, q, 12.5) * 0.30;
  float dSpP = abs((q.y - 0.007) + wPt);
  float mSpP = (1.0 - smoothstep(0.00013, 0.00056, dSpP)) * pterMask
             * smoothstep(0.000, 0.005, q.z) * (1.0 - smoothstep(0.018, 0.025, q.z));
  float dSpS = abs((q.z - (0.001 - 0.14 * q.y)) + wPt);
  float mSpS = (1.0 - smoothstep(0.00013, 0.00056, dSpS)) * pterMask
             * smoothstep(-0.026, -0.016, q.y) * (1.0 - smoothstep(0.003, 0.009, q.y));
  float dSpF = abs((q.y - (0.007 - 0.42 * (q.z - 0.020))) + wPt);
  float mSpF = (1.0 - smoothstep(0.00013, 0.00056, dSpF)) * pterMask
             * smoothstep(0.017, 0.022, q.z) * (1.0 - smoothstep(0.034, 0.044, q.z));
  float mPter = max(mSpP, max(mSpS, mSpF)) * synLat;

  // 6. Sutura frontonasalis (Nasion bridge) & Sutura frontozygomatica (lateral orbital pillar)
  float dFn = abs((q.y - (-0.011)) + sutureZigzag(q.x, q, 15.1) * 0.25);
  float mFn = (1.0 - smoothstep(0.00013, 0.00058, dFn)) * (1.0 - smoothstep(0.004, 0.010, abs(q.x)))
            * smoothstep(0.072, 0.082, q.z) * synLat;
  float dFz = abs((q.y - (-0.004)) + sutureZigzag(q.x, q, 17.8) * 0.28);
  float mFz = (1.0 - smoothstep(0.00013, 0.00058, dFz)) * smoothstep(0.042, 0.049, abs(q.x))
            * (1.0 - smoothstep(0.055, 0.062, abs(q.x))) * smoothstep(0.046, 0.058, q.z) * synLat;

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
  // Stage 4.39 Procedural 360-deg HDRI Horizon & Sky/Architecture Reflection Structure (breaks smooth CG gradients!)
  if (rough < 0.55) {
    float envDetailW = (1.0 - smoothstep(0.08, 0.55, rough));
    float az = atan(d.z, d.x);
    float skyClouds = 0.5 + 0.5 * sin(az * 3.0 + d.y * 4.5) * cos(az * 7.0 - d.y * 6.0);
    float roomBays  = 0.5 + 0.5 * cos(az * 4.0 + 0.8) * smoothstep(-0.22, 0.35, d.y);
    float horizonBand = exp(-pow((d.y - 0.02) / 0.14, 2.0));
    float upperSky = smoothstep(0.04, 0.38, d.y);
    float lowerGnd = 1.0 - smoothstep(-0.18, 0.05, d.y);
    if (preset == 4 || preset == 6) {
      env *= mix(1.0, 0.78 + 0.38 * upperSky * (0.72 + 0.28 * skyClouds) + 0.22 * roomBays - 0.22 * lowerGnd, envDetailW * 0.65);
      env += mix(vec3(0.08, 0.09, 0.11), vec3(0.11, 0.095, 0.08), float(preset == 6)) * (horizonBand * envDetailW * 0.45);
    } else if (preset == 5) {
      env *= mix(1.0, 0.74 + 0.44 * upperSky * (0.70 + 0.30 * skyClouds) - 0.24 * lowerGnd, envDetailW * 0.65);
      env += vec3(0.24, 0.13, 0.055) * (horizonBand * envDetailW * 0.65);
    }
  }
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

// Estevez & Kulla (2017) Sony Imageworks Charlie Microfiber Sheen BRDF with Neubelt-Pettineo visibility:
// gives woven cotton, knit wool, flannel, denim, and facial vellus peach-fuzz authentic grazing fiber halos!
float evalCharlieSheen(vec3 n, vec3 v, vec3 l, float rough) {
  float ndl = max(dot(n, l), 0.0);
  float ndv = max(dot(n, v), 1e-4);
  if (ndl <= 0.0) return 0.0;
  vec3 h = normalize(l + v);
  float ndh = clamp(dot(n, h), 0.0, 1.0);
  float a = clamp(rough * rough, 0.08, 1.0);
  float invR = 1.0 / a;
  float cos2h = ndh * ndh;
  float sin2h = max(1.0 - cos2h, 0.0078125);
  float D = (2.0 + invR) * pow(sin2h, invR * 0.5) / (2.0 * PI);
  float Vis = 1.0 / max(4.0 * (ndl + ndv - ndl * ndv), 0.08);
  return clamp(D * Vis * ndl, 0.0, 2.2);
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

)GLSL"
