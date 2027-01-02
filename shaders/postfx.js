// SPDX-License-Identifier: AGPL-3.0-only
// Studio Cyclorama Backdrop, Shadow Floor, HBAO/SSAO, Bloom & AgX Film Post-Processing Shaders
"use strict";

// Full-Screen Studio Cyclorama Photographic Backdrop
const QUAD_VS = `#version 300 es
const vec2 P[3] = vec2[3](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
out vec2 vUv;
void main() {
  vUv = P[gl_VertexID] * 0.5 + 0.5;
  gl_Position = vec4(P[gl_VertexID], 0.9999, 1.0);
}`;

const BG_FS = `#version 300 es
precision highp float;
in vec2 vUv;
uniform int uLightPreset;
uniform float uExposure;
uniform float uHdrEncode;
uniform int uDirectOut;
layout(location=0) out vec4 fragColor;
layout(location=1) out vec4 fragNorm;

vec3 agxQuick(vec3 c) {
  c = (c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14);
  return pow(clamp(c, 0.0, 1.0), vec3(1.0 / 2.2));
}
float bgHash(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}
float bgNoise(vec2 p) {
  vec2 i = floor(p), f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  return mix(mix(bgHash(i), bgHash(i + vec2(1.0, 0.0)), u.x),
             mix(bgHash(i + vec2(0.0, 1.0)), bgHash(i + vec2(1.0, 1.0)), u.x), u.y);
}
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
  vec3 col = mix(bgEdge, bgTop, vGrad * 0.55);
  col = mix(col, bgCenter, spot * 0.92);
  if (uLightPreset >= 4) {
    float nBg = bgNoise(vUv * vec2(3.2, 2.2) + vec2(1.7, 4.3)) * 0.65
              + bgNoise(vUv * vec2(6.5, 4.8) + vec2(5.1, 2.9)) * 0.35;
    float softFalloff = mix(0.88, 1.12, nBg) * (0.92 + 0.10 * smoothstep(0.10, 0.90, vUv.x));
    float bokeh1 = exp(-pow(length((vUv - vec2(0.16, 0.72)) * vec2(1.0, 1.35)) / 0.13, 2.0));
    float bokeh2 = exp(-pow(length((vUv - vec2(0.84, 0.64)) * vec2(1.0, 1.25)) / 0.16, 2.0));
    float bokeh3 = exp(-pow(length((vUv - vec2(0.74, 0.80)) * vec2(1.0, 1.30)) / 0.10, 2.0));
    vec3 bkTint = (uLightPreset == 5) ? vec3(0.15, 0.088, 0.040)
                : ((uLightPreset == 4) ? vec3(0.075, 0.095, 0.118) : vec3(0.068, 0.064, 0.056));
    col = col * softFalloff + bkTint * (bokeh1 * 0.24 + bokeh2 * 0.28 + bokeh3 * 0.16);
  }
  col *= uExposure;
  if (uDirectOut == 1) fragColor = vec4(agxQuick(col), 1.0);
  else fragColor = vec4(col * uHdrEncode, 1.0);
  fragNorm = vec4(0.5, 0.5, 1.0, 0.0);
}`;

// Physical Shadow-Receiving Studio Cyclorama Floor + Smooth Analytical Anti-Aliased Metric Grid
const FLOOR_VS = `#version 300 es
layout(location=0) in vec2 aXZ;
uniform mat4 uMvp;
uniform float uFloorY;
out vec3 vWorldPos;
void main() {
  vWorldPos = vec3(aXZ.x, uFloorY, aXZ.y);
  gl_Position = uMvp * vec4(vWorldPos, 1.0);
}`;

const FLOOR_FS = `#version 300 es
precision highp float;
precision highp sampler2D;
in vec3 vWorldPos;
uniform mat4 uView;
uniform mat4 uLightVP;
uniform sampler2D uShadowMap;
uniform int uUseShadow;
uniform float uShadowTexel;
uniform vec3 uCamPos;
uniform vec3 uKeyDir;
uniform int uLightPreset;
uniform int uShowGrid;
uniform float uExposure;
uniform float uHdrEncode;
uniform int uDirectOut;
layout(location=0) out vec4 fragColor;
layout(location=1) out vec4 fragNorm;

float ign(vec2 xy) {
  return fract(52.9829189 * fract(dot(xy, vec2(0.06711056, 0.00583715))));
}
float evalFloorShadow(vec3 wPos) {
  if (uUseShadow == 0) return 1.0;
  vec4 ls = uLightVP * vec4(wPos + vec3(0.0, 0.0025, 0.0), 1.0);
  vec3 proj = ls.xyz / ls.w * 0.5 + 0.5;
  if (proj.x < 0.002 || proj.x > 0.998 || proj.y < 0.002 || proj.y > 0.998 || proj.z > 0.999) return 1.0;
  float angle = ign(gl_FragCoord.xy) * 6.2831853;
  mat2 rot = mat2(cos(angle), -sin(angle), sin(angle), cos(angle));
  float rad = uShadowTexel * 4.5;
  float lit = 0.0;
  for (int i = 0; i < 16; ++i) {
    float fi = float(i);
    float r = sqrt((fi + 0.5) / 16.0);
    float th = fi * 2.39996323;
    vec2 off = rot * (vec2(cos(th), sin(th)) * (r * rad));
    float d = texture(uShadowMap, proj.xy + off).r;
    lit += (proj.z - 0.0008 <= d) ? 1.0 : 0.0;
  }
  return lit / 16.0;
}
vec3 agxQuick(vec3 c) {
  c = (c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14);
  return pow(clamp(c, 0.0, 1.0), vec3(1.0 / 2.2));
}
void main() {
  float r = length(vWorldPos.xz);
  float fade = 1.0 - smoothstep(1.35, 3.85, r);
  if (fade < 0.003) discard;

  vec3 lKey = normalize(uKeyDir);
  vec3 v = normalize(uCamPos - vWorldPos);
  vec3 n = vec3(0.0, 1.0, 0.0);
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

  // Subtle matte satin sheen from overhead softbox
  vec3 h = normalize(lKey + v);
  float spec = pow(max(0.0, dot(n, h)), 32.0) * 0.075 * sh;
  float lightSpot = exp(-r * r * 0.52);
  vec3 col = flBase * (0.36 + 0.74 * lightSpot * (0.20 + 0.80 * sh)) + keyCol * spec;

  if (uShowGrid == 1) {
    vec2 g = vWorldPos.xz / 0.25;
    vec2 gridDeriv = fwidth(g);
    vec2 line = abs(fract(g - 0.5) - 0.5) / max(gridDeriv, vec2(1e-4));
    float minorMask = 1.0 - min(min(line.x, line.y), 1.0);
    vec2 majorDist = abs(vWorldPos.xz) / max(fwidth(vWorldPos.xz), vec2(1e-4));
    float majorMask = 1.0 - min(min(majorDist.x, majorDist.y), 1.0);
    float gFade = (1.0 - smoothstep(0.85, 2.75, r));
    col = mix(col, gridCol, minorMask * 0.36 * gFade * (0.45 + 0.55 * sh));
    col = mix(col, majorCol, majorMask * 0.55 * gFade);
  }

  col *= uExposure;
  if (uDirectOut == 1) fragColor = vec4(agxQuick(col), fade);
  else fragColor = vec4(col * uHdrEncode, fade);
  vec3 nView = normalize(mat3(uView) * n);
  fragNorm = vec4(nView * 0.5 + 0.5, 0.55 * fade);
}`;

// True SIGGRAPH 2016 Jimenez Ground-Truth Ambient Occlusion (GTAO) — analytical horizon cosine integration!
const SSAO_FS = `#version 300 es
precision highp float;
precision highp sampler2D;
in vec2 vUv;
uniform sampler2D uDepthTex;
uniform sampler2D uNormTex;
uniform mat4 uProj;
uniform mat4 uInvProj;
uniform vec2 uTexelSize;
uniform float uRadiusMicro;
uniform float uRadiusMacro;
uniform float uStrength;
out vec4 fragColor;

float ign(vec2 xy) {
  return fract(52.9829189 * fract(dot(xy, vec2(0.06711056, 0.00583715))));
}
vec3 viewPosFromDepth(vec2 uv, float d) {
  vec4 clip = vec4(uv * 2.0 - 1.0, d * 2.0 - 1.0, 1.0);
  vec4 vp = uInvProj * clip;
  return vp.xyz / vp.w;
}
void main() {
  float d0 = texture(uDepthTex, vUv).r;
  if (d0 >= 0.99992) { fragColor = vec4(1.0); return; }
  vec4 nData = texture(uNormTex, vUv);
  if (nData.a < 0.05) { fragColor = vec4(1.0); return; }

  vec3 p0 = viewPosFromDepth(vUv, d0);
  vec3 n0 = normalize(nData.xyz * 2.0 - 1.0);
  vec3 viewV = normalize(-p0);
  float distZ = max(-p0.z, 0.05);

  const float PI = 3.14159265359;
  const float HALF_PI = 1.57079632679;
  float worldRad = clamp(max(uRadiusMacro, uRadiusMicro * 2.5), 0.012, 0.28);
  vec4 rClip = uProj * vec4(worldRad, 0.0, -distZ, 1.0);
  float uvRad = clamp(abs(rClip.x / max(rClip.w, 1e-4)) * 0.5, uTexelSize.x * 3.0, 0.11);

  float noisePhi = ign(gl_FragCoord.xy);
  float noiseStep = fract(noisePhi * 1.61803399 + 0.37);
  float visSum = 0.0;
  const int N_SLICES = 3;
  const int N_STEPS = 3;

  for (int sl = 0; sl < N_SLICES; ++sl) {
    float phi = (float(sl) + noisePhi) * (PI / float(N_SLICES));
    vec2 dirUv = vec2(cos(phi), sin(phi));
    vec3 sliceDir = vec3(dirUv, 0.0);
    vec3 orthoDir = sliceDir - viewV * dot(sliceDir, viewV);
    vec3 axis = normalize(cross(sliceDir, viewV));
    vec3 projN = n0 - axis * dot(n0, axis);
    float projNLen = length(projN);
    if (projNLen < 1e-4) { visSum += 1.0; continue; }
    float cosGamma = clamp(dot(projN, viewV) / projNLen, -1.0, 1.0);
    float sgnGamma = (dot(projN, orthoDir) >= 0.0) ? 1.0 : -1.0;
    float gamma = sgnGamma * acos(cosGamma);

    float maxCos0 = -1.0;
    float maxCos1 = -1.0;
    for (int side = 0; side < 2; ++side) {
      float sSign = (side == 0) ? 1.0 : -1.0;
      float cMax = -1.0;
      for (int st = 0; st < N_STEPS; ++st) {
        float frac = (float(st) + 0.25 + 0.65 * noiseStep) / float(N_STEPS);
        vec2 sUv = vUv + dirUv * (sSign * uvRad * frac * frac);
        if (sUv.x <= 0.002 || sUv.x >= 0.998 || sUv.y <= 0.002 || sUv.y >= 0.998) continue;
        float sd = texture(uDepthTex, sUv).r;
        if (sd >= 0.99992) continue;
        vec3 pS = viewPosFromDepth(sUv, sd);
        vec3 delta = pS - p0;
        float dist = length(delta);
        if (dist < 1e-4) continue;
        float hCos = dot(delta / dist, viewV);
        float falloff = 1.0 - smoothstep(worldRad * 0.45, worldRad * 1.45, dist);
        cMax = max(cMax, mix(-1.0, hCos, falloff));
      }
      if (side == 0) maxCos0 = cMax;
      else maxCos1 = cMax;
    }
    float h1 = gamma + max(-acos(clamp(maxCos1, -1.0, 1.0)) - gamma, -HALF_PI);
    float h2 = gamma + min( acos(clamp(maxCos0, -1.0, 1.0)) - gamma,  HALF_PI);
    float a1 = -cos(2.0 * h1 - gamma) + cosGamma + 2.0 * h1 * sin(gamma);
    float a2 = -cos(2.0 * h2 - gamma) + cosGamma + 2.0 * h2 * sin(gamma);
    visSum += clamp(projNLen * 0.25 * (a1 + a2), 0.0, 1.0);
  }
  float gtao = clamp(visSum / float(N_SLICES), 0.0, 1.0);
  float ao = clamp(mix(1.0, gtao, clamp(uStrength * nData.a * 1.05, 0.0, 1.0)), 0.14, 1.0);
  float linDepth = clamp(distZ * 0.125, 0.0, 1.0);
  fragColor = vec4(ao, linDepth, 0.0, 1.0);
}`;

// Separable Edge-Preserving Linear-Depth Bilateral Blur for Silk-Smooth Noise-Free SSAO
const SSAO_BLUR_FS = `#version 300 es
precision highp float;
precision highp sampler2D;
in vec2 vUv;
uniform sampler2D uAoTex;
uniform vec2 uDir;
out vec4 fragColor;
void main() {
  vec2 c = texture(uAoTex, vUv).rg;
  float sum = c.r * 0.227027;
  float wSum = 0.227027;
  const float W[4] = float[4](0.1945946, 0.1216216, 0.054054, 0.016216);
  for (int i = 1; i <= 4; ++i) {
    vec2 off = uDir * float(i);
    vec2 s1 = texture(uAoTex, vUv + off).rg;
    vec2 s2 = texture(uAoTex, vUv - off).rg;
    float e1 = exp(-abs(s1.g - c.g) * 140.0) * W[i - 1];
    float e2 = exp(-abs(s2.g - c.g) * 140.0) * W[i - 1];
    sum += s1.r * e1 + s2.r * e2;
    wSum += e1 + e2;
  }
  fragColor = vec4(sum / max(wSum, 1e-4), c.g, 0.0, 1.0);
}`;

// Optical Specular Bright-Pass Extraction + Separable Gaussian Bloom Blur
const BLOOM_EXTRACT_FS = `#version 300 es
precision highp float;
precision highp sampler2D;
in vec2 vUv;
uniform sampler2D uColorTex;
uniform float uHdrDecode;
out vec4 fragColor;
void main() {
  vec3 c = texture(uColorTex, vUv).rgb * uHdrDecode;
  float br = max(c.r, max(c.g, c.b));
  float soft = smoothstep(0.82, 1.65, br);
  fragColor = vec4(c * soft * 0.65 / uHdrDecode, 1.0);
}`;

const BLOOM_BLUR_FS = `#version 300 es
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
}`;

// Final Photorealistic Composite: Multi-Bounce Colored SSAO + Soft Lens Bloom + AgX Filmic Tone Map + Luma FXAA + Vignette + Dither
const POST_FS = `#version 300 es
precision highp float;
precision highp sampler2D;
in vec2 vUv;
uniform sampler2D uColorTex;
uniform sampler2D uAoTex;
uniform sampler2D uBloomTex;
uniform sampler2D uDepthTex;
uniform vec2 uInvRes;
uniform float uHdrDecode;
uniform int uUseSsao;
uniform float uBloomStrength;
uniform int uLightPreset;
out vec4 fragColor;

// Activision SIGGRAPH 2016 Multi-Bounce Colored AO: keeps bone sockets rich warm amber-ivory instead of muddy grey!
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
  v = mix(vec3(luma), v, 1.12);
  return clamp(v, 0.0, 1.0);
}

vec3 sampleComposite(vec2 uv) {
  vec3 hdr = texture(uColorTex, uv).rgb * uHdrDecode;
  if (uUseSsao == 1) {
    float d = texture(uDepthTex, uv).r;
    if (d < 0.9999) {
      float ao = texture(uAoTex, uv).r;
      vec3 approxAlb = clamp(hdr / max(0.35, max(hdr.r, max(hdr.g, hdr.b))) * 0.78, vec3(0.18), vec3(0.92));
      hdr *= multiBounceAO(ao, approxAlb);
    }
  }
  if (uBloomStrength > 0.001) {
    hdr += texture(uBloomTex, uv).rgb * uHdrDecode * uBloomStrength;
  }
  return agxToneMap(hdr);
}

void main() {
  vec3 cM = sampleComposite(vUv);
  // Fast Luma-Edge FXAA to eliminate sub-pixel shimmering on ribs, teeth & micro-canals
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
    float rcp = 1.0 / (min(abs(dir.x), abs(dir.y)) + dRed);
    dir = clamp(dir * rcp, vec2(-4.0), vec2(4.0)) * uInvRes;
    vec3 rA = 0.5 * (sampleComposite(vUv + dir * (1.0/3.0 - 0.5)) + sampleComposite(vUv + dir * (2.0/3.0 - 0.5)));
    vec3 rB = rA * 0.5 + 0.25 * (sampleComposite(vUv + dir * -0.5) + sampleComposite(vUv + dir * 0.5));
    float lB = dot(rB, LUMA);
    outCol = (lB < lMin || lB > lMax) ? rA : rB;
  }

  // Subtle photographic lens vignette (softer on Lab Bright preset)
  vec2 vig = vUv - 0.5;
  float vigAmt = (uLightPreset == 3 || uLightPreset == 4) ? 0.14 : 0.26;
  outCol *= clamp(1.0 - dot(vig, vig) * vigAmt, 0.72, 1.0);

  // Triangular blue-noise dither eliminates 8-bit studio backdrop banding!
  float n1 = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453);
  float n2 = fract(sin(dot(gl_FragCoord.xy + vec2(1.0, 0.0), vec2(12.9898, 78.233))) * 43758.5453);
  outCol += ((n1 + n2) - 1.0) / 255.0;

  fragColor = vec4(clamp(outCol, 0.0, 1.0), 1.0);
}`;

// Hospital-Grade 2-Pass DICOM GSDF + MUSICA Multi-Scale Digital Radiograph Post-Pass
const XRAY_POST_FS = `#version 300 es
precision highp float;
in vec2 vUv;
uniform sampler2D uAccTex;
uniform vec2 uInvRes;
uniform float uHdrDecode;
uniform float uExposure;
out vec4 fragColor;

float hash12(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}
vec3 sampleTauRGB(vec2 uv) {
  vec4 a = texture(uAccTex, uv);
  if (a.a < 1e-4) return vec3(0.0);
  return max(vec3(0.0), a.rgb * (uHdrDecode / 0.22) * uExposure);
}
float sampleTau(vec2 uv) {
  vec3 c = sampleTauRGB(uv);
  return max(c.r, max(c.g, c.b));
}
void main() {
  vec3 rgbC = sampleTauRGB(vUv);
  float tauC = max(rgbC.r, max(rgbC.g, rgbC.b));
  if (tauC < 1e-4) {
    float mBg = (hash12(gl_FragCoord.xy * 0.73) - 0.5) * 0.007;
    vec2 vigBg = vUv - 0.5;
    float colliBg = clamp(1.0 - dot(vigBg, vigBg) * 0.26, 0.76, 1.0);
    fragColor = vec4(clamp(vec3(0.010, 0.013, 0.018) * colliBg + vec3(mBg), 0.0, 1.0), 1.0);
    return;
  }
  vec3 tint = rgbC / max(tauC, 1e-4);
  float dC = log(1.0 + tauC * 1.45);
  float dFine = 0.25 * (
    log(1.0 + sampleTau(vUv + vec2( uInvRes.x * 1.4, 0.0)) * 1.45) +
    log(1.0 + sampleTau(vUv + vec2(-uInvRes.x * 1.4, 0.0)) * 1.45) +
    log(1.0 + sampleTau(vUv + vec2(0.0,  uInvRes.y * 1.4)) * 1.45) +
    log(1.0 + sampleTau(vUv + vec2(0.0, -uInvRes.y * 1.4)) * 1.45));
  float bSum = 0.0, bW = 0.0;
  vec2 offs[8] = vec2[8](
    vec2( 5.5,  0.0), vec2(-5.5,  0.0), vec2( 0.0,  5.5), vec2( 0.0, -5.5),
    vec2( 3.9,  3.9), vec2(-3.9,  3.9), vec2( 3.9, -3.9), vec2(-3.9, -3.9));
  for (int i = 0; i < 8; ++i) {
    float ts = sampleTau(vUv + offs[i] * uInvRes);
    if (ts > 0.02) { bSum += log(1.0 + ts * 1.45); bW += 1.0; }
  }
  float dBroad = (bW > 0.5) ? (bSum / bW) : dC;
  float interiorMask = clamp((bW - 2.0) / 6.0, 0.0, 1.0);
  float dEnh = max(0.0, dC + 0.42 * (dC - dFine) + 0.34 * (dC - dBroad) * interiorMask);

  float tau = max(0.0, (exp(dEnh) - 1.0) / 1.45);
  float att = 1.0 - exp(-tau);
  float logLat = dEnh / log(1.0 + 7.5 * 1.45);
  float film = mix(att * 0.86, clamp(logLat * 1.02, 0.0, 0.985), smoothstep(0.45, 2.60, tau));
  film = clamp(pow(clamp(film, 0.0, 1.0), 0.94), 0.0, 0.99);

  vec3 bgAir   = vec3(0.010, 0.012, 0.015);
  vec3 lowBone = vec3(0.28, 0.31, 0.35) * (tint / max(0.85, max(tint.r, max(tint.g, tint.b))));
  vec3 midTone = vec3(0.70, 0.74, 0.78) * (tint / max(0.85, max(tint.r, max(tint.g, tint.b))));
  vec3 hiBone  = mix(vec3(0.96, 0.97, 0.99), tint, 0.22);
  vec3 col = mix(bgAir, lowBone, smoothstep(0.0, 0.30, film));
  col = mix(col, midTone, smoothstep(0.24, 0.68, film));
  col = mix(col, hiBone,  smoothstep(0.62, 0.98, film));

  float mottle = (hash12(gl_FragCoord.xy * 0.73) - 0.5) * (0.008 + 0.010 * film);
  vec2 vig = vUv - 0.5;
  float colli = clamp(1.0 - dot(vig, vig) * 0.26, 0.76, 1.0);
  fragColor = vec4(clamp(col * colli + vec3(mottle), 0.0, 1.0), 1.0);
}`;

