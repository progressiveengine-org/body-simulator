// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Studio backdrop, cyclorama floor, half-res SSAO+SSGI, Jimenez SSSSS, translucent optics,
 * optical bloom, and AgX + FXAA post-processing shaders.
 */
#include "render/studio_pbr/studio_pbr_internal.h"

namespace bs::render::detail {

namespace {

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
  vec3 col = mix(mix(bgEdge, bgTop, vGrad * 0.55), bgCenter, spot * 0.92);
  // Stage 4.38 + 4.41 Shallow-DOF 85mm f/1.8 Photographic Location Bokeh Backdrop (ZERO sine-grid stripes!):
  if (uLightPreset == 4 || uLightPreset == 5 || uLightPreset == 6) {
    // Organic smooth value-noise architectural wall falloff + asymmetric window light + natural aperture bokeh orbs
    vec2 bp = vUv * vec2(3.4, 2.6);
    vec2 bi = floor(bp), bf = fract(bp);
    bf = bf * bf * (3.0 - 2.0 * bf);
    float n00 = fract(sin(dot(bi + vec2(0.0, 0.0), vec2(127.1, 311.7))) * 43758.5453);
    float n10 = fract(sin(dot(bi + vec2(1.0, 0.0), vec2(127.1, 311.7))) * 43758.5453);
    float n01 = fract(sin(dot(bi + vec2(0.0, 1.0), vec2(127.1, 311.7))) * 43758.5453);
    float n11 = fract(sin(dot(bi + vec2(1.0, 1.0), vec2(127.1, 311.7))) * 43758.5453);
    float wallN = mix(mix(n00, n10, bf.x), mix(n01, n11, bf.x), bf.y);
    // Soft out-of-focus architectural depth gradient (brighter on key-light left/top, calmer shadow right)
    float sideGrad = smoothstep(0.05, 0.92, 1.0 - vUv.x * 0.65 + vUv.y * 0.35);
    float skyBand = smoothstep(0.54, 0.98, vUv.y);
    // Soft lens-aperture bokeh orbs with subtle cat's-eye corner soft edge
    float b1 = 1.0 - smoothstep(0.02, 0.18, length((vUv - vec2(0.15, 0.80)) * vec2(1.0, 1.15)));
    float b2 = 1.0 - smoothstep(0.02, 0.21, length((vUv - vec2(0.86, 0.72)) * vec2(1.0, 1.15)));
    float b3 = 1.0 - smoothstep(0.02, 0.13, length((vUv - vec2(0.75, 0.85)) * vec2(1.0, 1.15)));
    float b4 = 1.0 - smoothstep(0.02, 0.16, length((vUv - vec2(0.24, 0.64)) * vec2(1.0, 1.15)));
    if (uLightPreset == 4) {
      // Overcast outdoor / north-window concrete courtyard bokeh (35mm Portra muted neutral-slate!)
      col *= (0.84 + 0.24 * sideGrad) * (0.90 + 0.18 * wallN);
      col += vec3(0.058, 0.070, 0.084) * skyBand * (0.50 + 0.50 * sideGrad);
      col += vec3(0.036, 0.042, 0.048) * (b1 * 0.72 + b2 * 0.52 + b3 * 0.45 + b4 * 0.35);
    } else if (uLightPreset == 5) {
      // Golden Hour warm sun-dappled foliage/horizon bokeh + cool cobalt zenith
      col *= (0.80 + 0.28 * sideGrad) * (0.90 + 0.18 * wallN);
      col += vec3(0.19, 0.112, 0.050) * (b1 * 0.88 + b2 * 0.60 + b3 * 0.72 + b4 * 0.48);
      col += vec3(0.038, 0.058, 0.098) * skyBand * 0.68;
    } else {
      // Baunatal Industrial Loft: soft clerestory daylight window falloff + warm practical tungsten bokeh orb!
      col *= (0.76 + 0.32 * sideGrad) * (0.88 + 0.22 * wallN);
      col += vec3(0.072, 0.082, 0.096) * skyBand * (0.45 + 0.55 * b1);
      col += vec3(0.150, 0.090, 0.044) * (b2 * 0.78 + b3 * 0.42);
    }
  }
  col *= uExposure;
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
  vec3 vDir = normalize(-p0);
  float jitter = ign(gl_FragCoord.xy);
  float jitter2 = ign(gl_FragCoord.xy + vec2(37.0, 17.0));
  float dec = max(uHdrDecode, 1e-4);

  // Stage 4.41 Ground-Truth Horizon-Based Ambient Occlusion (GTAO — Jimenez et al., SIGGRAPH 2016) +
  // Horizon-Integrated Multi-Bounce Colored SSGI:
  // Evaluates exact analytical cosine-weighted horizon visibility across 4 rotated azimuth slices x 2 sides x 4 steps
  // (32 fast depth taps, spanning both micro facial cavities & macro collar/chin/fold overhangs with ZERO silhouette halo!).
  const float PI = 3.14159265359;
  const float HALF_PI = 1.57079632679;
  float projX = abs(uProj[0][0]) * 0.5;
  float projY = abs(uProj[1][1]) * 0.5;
  float depthZ = max(0.08, -p0.z);
  float worldRad = clamp(mix(uRadiusMicro, uRadiusMacro, 0.68), 0.014, 0.14);
  vec2 radUv = clamp(vec2(worldRad * projX / depthZ, worldRad * projY / depthZ), vec2(0.004), vec2(0.095));
  float falloffStart = worldRad * 0.42;
  float invFalloffSpan = 1.0 / max(worldRad * 0.92, 1e-4);

  float visSum = 0.0;
  vec3 giSum = vec3(0.0);
  float giWsum = 0.0;
  for (int sl = 0; sl < 4; ++sl) {
    float phi = (float(sl) + jitter) * (PI * 0.25);
    vec2 dir2 = vec2(cos(phi), sin(phi));
    // Project surface normal n0 onto slice plane spanned by (vDir, sliceOrtho)
    vec3 dirV = vec3(dir2.x, dir2.y, 0.0);
    vec3 orthoDir = dirV - vDir * dot(dirV, vDir);
    float oLen = length(orthoDir);
    orthoDir = (oLen > 1e-4) ? (orthoDir / oLen) : vec3(1.0, 0.0, 0.0);
    vec3 sliceN = normalize(cross(dirV, vDir));
    vec3 projN = n0 - sliceN * dot(n0, sliceN);
    float projNLen = max(length(projN), 1e-4);
    float cosGamma = clamp(dot(projN / projNLen, vDir), -1.0, 1.0);
    float sgnN = (dot(projN, orthoDir) >= 0.0) ? 1.0 : -1.0;
    float gamma = sgnN * acos(cosGamma);

    float maxCos[2];
    maxCos[0] = -1.0;
    maxCos[1] = -1.0;
    for (int side = 0; side < 2; ++side) {
      float sgn = (side == 0) ? 1.0 : -1.0;
      float bestH = -1.0;
      for (int st = 0; st < 4; ++st) {
        // Quadratic radial clustering resolves BOTH 1.5 mm eyelid/nostril cavities AND 60 mm collar/jaw shadows!
        float f = (float(st) + 0.28 + 0.65 * jitter2) / 4.0;
        float rFrac = f * f * 0.72 + f * 0.28;
        vec2 suv = vUv + dir2 * (sgn * rFrac) * radUv;
        if (suv.x <= 0.002 || suv.x >= 0.998 || suv.y <= 0.002 || suv.y >= 0.998) break;
        float sd = texture(uDepthTex, suv).r;
        if (sd >= 0.99992) continue;
        vec3 sp = viewPosFromDepth(suv, sd);
        vec3 diff = sp - p0;
        float dist = length(diff);
        if (dist < 1e-4) continue;
        float falloff = clamp((dist - falloffStart) * invFalloffSpan, 0.0, 1.0);
        float cosH = dot(diff / dist, vDir) - 0.015;
        float effCos = mix(cosH, -1.0, falloff * falloff);
        bestH = max(bestH, effCos);
        // Harvest physical colored multi-bounce SSGI along active hemisphere rays (warm skin & fabric bleed!)
        if (uUseSsgi == 1 && falloff < 0.95) {
          vec3 diffN = diff / dist;
          float cosN = dot(n0, diffN);
          if (cosN > 0.05) {
            vec3 nsRaw = texture(uNormTex, suv).xyz * 2.0 - 1.0;
            float nsL = length(nsRaw);
            vec3 ns = (nsL > 1e-4) ? (nsRaw / nsL) : -diffN;
            float faceBack = smoothstep(-0.10, 0.48, dot(ns, -diffN));
            float wGi = cosN * (1.0 - falloff) * (0.30 + 0.70 * faceBack);
            vec3 sRad = min(texture(uColorTex, suv).rgb * dec, vec3(2.4));
            giSum += sRad * wGi;
            giWsum += 1.0;
          }
        }
      }
      maxCos[side] = clamp(bestH, -1.0, 1.0);
    }
    // Clamp horizon angles strictly inside surface tangent hemisphere [gamma - pi/2, gamma + pi/2]
    float h1 = gamma + max(-acos(maxCos[1]) - gamma, -HALF_PI);
    float h2 = gamma + min( acos(maxCos[0]) - gamma,  HALF_PI);
    float a1 = -cos(2.0 * h1 - gamma) + cosGamma + 2.0 * h1 * sin(gamma);
    float a2 = -cos(2.0 * h2 - gamma) + cosGamma + 2.0 * h2 * sin(gamma);
    visSum += projNLen * 0.25 * (a1 + a2);
  }
  float gtaoVis = clamp(visSum * 0.25, 0.0, 1.0);
  float occ = clamp(1.0 - gtaoVis, 0.0, 1.0);
  float grazeFade = smoothstep(0.10, 0.32, clamp(n0.z, 0.0, 1.0));
  float linDepth = clamp(-p0.z * 0.125, 0.0, 1.0);

  // Stage 4.20 + Phase G8 Dual-Scale Screen-Space Directional Contact Shadows (0.38..44 mm 16-tap raymarch):
  // Cubic-clustered sampling resolves both 1-3 mm facial creases/eyelids/nostril rims AND 15-44 mm jaw/collar overhangs!
  float contactVis = 1.0;
  float kLen2 = dot(uKeyDirView, uKeyDirView);
  if (kLen2 > 0.25) {
    vec3 kDir = uKeyDirView * inversesqrt(kLen2);
    float ndl = dot(n0, kDir);
    if (ndl > 0.02) {
      float rayScale = clamp(-p0.z * 0.28, 0.36, 1.35);
      float maxLen = 0.044 * rayScale;
      float csOcc = 0.0;
      vec3 rOrig = p0 + n0 * (0.00075 * rayScale);
      for (int s = 0; s < 16; ++s) {
        float frac = (float(s) + 0.30 + 0.65 * jitter) / 16.0;
        float tLen = maxLen * (frac * frac * frac * 0.44 + frac * frac * 0.34 + frac * 0.22);
        vec3 rp = rOrig + kDir * tLen;
        vec4 rc = uProj * vec4(rp, 1.0);
        vec2 ruv = (rc.xy / rc.w) * 0.5 + 0.5;
        if (ruv.x <= 0.003 || ruv.x >= 0.997 || ruv.y <= 0.003 || ruv.y >= 0.997) break;
        float sd = texture(uDepthTex, ruv).r;
        if (sd >= 0.99992) continue;
        vec3 sp = viewPosFromDepth(ruv, sd);
        // Right-handed OpenGL view space (-Z forward): closer occluder has larger sp.z -> dz > 0!
        float dz = sp.z - rp.z;
        float tMin = max(0.00038 * rayScale, tLen * 0.048);
        float tMax = max(0.014 * rayScale, tLen * 0.58);
        if (dz > tMin && dz < tMax) {
          float depthFade = 1.0 - smoothstep(tMax * 0.50, tMax, dz);
          float distFade  = 1.0 - smoothstep(0.60, 1.0, frac);
          csOcc = max(csOcc, depthFade * distFade);
        }
      }
      contactVis = clamp(1.0 - csOcc * 0.78 * smoothstep(0.02, 0.16, ndl) * nData.a * grazeFade, 0.20, 1.0);
    }
  }

  fragColor = vec4(clamp(1.0 - occ * 1.18 * uStrength * nData.a * grazeFade, 0.12, 1.0), linDepth, contactVis, 1.0);
  fragGi = vec4(clamp((giSum / max(giWsum, 12.0)) * 1.35 * nData.a * grazeFade, vec3(0.0), vec3(4.0)) / dec, 1.0);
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
      float ec1 = exp(-abs(s1.g - c.g) * 390.0) * WC[i - 1];
      float ec2 = exp(-abs(s2.g - c.g) * 390.0) * WC[i - 1];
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
  // Stage 4.38 Kodak Portra 400 35mm Film Look: rich shadow toe + cool slate deep shadows + creamy golden-neutral highlights!
  v = pow(v, vec3(1.085));
  float luma = dot(v, vec3(0.2126, 0.7152, 0.0722));
  float shToe = (1.0 - smoothstep(0.02, 0.30, luma)) * smoothstep(0.0, 0.06, luma);
  float hiRoll = smoothstep(0.58, 0.96, luma);
  v *= mix(vec3(1.0), vec3(0.955, 0.985, 1.035), shToe * 0.45);
  v *= mix(vec3(1.0), vec3(1.018, 1.004, 0.978), hiRoll * 0.40);
  return clamp(mix(vec3(luma), v, 1.13), 0.0, 1.0);
}
vec3 sampleHdrLit(vec2 uv) {
  vec3 hdr = texture(uColorTex, uv).rgb * uHdrDecode;
  if (uUseSsao == 1 && texture(uDepthTex, uv).r < 0.9999) {
    vec3 aoData = texture(uAoTex, uv).rgb;
    float ao = aoData.r;
    float cs = clamp(aoData.b, 0.24, 1.0);
    vec3 approxAlb = clamp(hdr / max(0.35, max(hdr.r, max(hdr.g, hdr.b))) * 0.78, vec3(0.18), vec3(0.92));
    // Multi-bounce ambient occlusion + warm subsurface-tinted dual-scale directional contact shadow!
    vec3 csTint = mix(clamp(vec3(0.30, 0.19, 0.15) + approxAlb * 0.32, vec3(0.22), vec3(0.76)), vec3(1.0), cs);
    hdr *= multiBounceAO(ao, approxAlb) * csTint;
    // Stage 4.32 (v133) Multi-Bounce Screen-Space Global Illumination (warm skin/collar/chin bounce into shadow cavities!)
    if (uUseSsgi == 1 && uSsgiStrength > 0.001) {
      vec3 giIrr = texture(uGiTex, uv).rgb * uHdrDecode;
      vec3 bounceAlb = clamp(hdr / max(0.18, max(hdr.r, max(hdr.g, hdr.b))) * 0.72, vec3(0.16), vec3(0.86));
      float giCav = smoothstep(0.14, 0.42, ao);
      hdr += bounceAlb * giIrr * (uSsgiStrength * giCav);
    }
  }
  if (uBloomStrength > 0.001) {
    vec3 bl = texture(uBloomTex, uv).rgb * uHdrDecode;
    // Stage 4.39 35mm Kodak Optical Film Halation: subtle warm red-amber scatter halo on natural/cinematic presets!
    vec3 halTint = (uLightPreset == 1 || uLightPreset >= 4) ? vec3(1.16, 0.95, 0.82) : vec3(1.0);
    hdr += bl * halTint * uBloomStrength;
  }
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
  if (lMax - lMin > max(0.062, lMax * 0.16)) {
    vec2 dir = vec2(-((lNW + lNE) - (lSW + lSE)), (lNW + lSW) - (lNE + lSE));
    float dRed = max((lNW + lNE + lSW + lSE) * 0.03125, 0.0078125);
    dir = clamp(dir / (min(abs(dir.x), abs(dir.y)) + dRed), vec2(-2.2), vec2(2.2)) * uInvRes;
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
  outCol *= clamp(1.0 - r2Vig * ((uLightPreset == 3) ? 0.14 : ((uLightPreset == 4) ? 0.22 : 0.28)), 0.70, 1.0);
  // Subtle organic full-frame CMOS dye-cloud film grain (76% luminance + 24% RGB chroma) weighted toward photographic midtones!
  if (uFilmGrain > 0.001) {
    float gL = (hash12(gl_FragCoord.xy * 0.87) + hash12(gl_FragCoord.xy * 1.31 + 17.3) - 1.0);
    vec3 gC = vec3(
      hash12(gl_FragCoord.xy * 1.13 + 31.7) - 0.5,
      hash12(gl_FragCoord.xy * 1.09 + 53.1) - 0.5,
      hash12(gl_FragCoord.xy * 1.17 + 79.3) - 0.5
    );
    float midW = 4.0 * dot(outCol, LUMA) * (1.0 - dot(outCol, LUMA));
    outCol += (vec3(gL) * 0.76 + gC * 0.34) * (uFilmGrain * (0.42 + 0.58 * midW));
  }
  fragColor = vec4(clamp(outCol, 0.0, 1.0), 1.0);
}
)GLSL";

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
  // True biological Jensen (2001) / Jimenez (2015) ~6.6 mm dermal red-scatter radius (sharp blue/green pores, lush red flesh!)
  float worldRadM = 0.0066 * (0.45 + 0.55 * mask0) * graze;
  vec2 stepUv = uDir * (worldRadM / z0);
  float stepLen = length(stepUv);
  if (stepLen > 0.038) stepUv *= (0.038 / stepLen);
  if (stepLen < 0.00025) {
    fragColor = vec4(c0.rgb + spec0, (uRecombine == 1) ? 1.0 : mask0);
    return;
  }

  const float OFF[5] = float[5](0.14, 0.34, 0.62, 1.00, 1.48);
  const vec3 W[5] = vec3[5](
    vec3(0.112, 0.118, 0.088),
    vec3(0.104, 0.068, 0.026),
    vec3(0.084, 0.034, 0.006),
    vec3(0.056, 0.012, 0.001),
    vec3(0.032, 0.003, 0.000)
  );
  const vec3 W0 = vec3(0.224, 0.530, 0.758);

  float invDepthTol = 1.0 / max(0.0042 * uModelScale, 1e-4);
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
  // Stage 4.39 Living Corneal 360-deg HDRI Horizon + Upper-Eyelash Occlusion Mask:
  // Real human eyes reflect the bright upper sky/room horizon contrasted against dark ground & overhanging upper lashes!
  float lashOccl = 1.0 - 0.82 * smoothstep(0.54, 0.82, reflD.y);
  float azR = atan(reflD.z, reflD.x);
  float skyHemi = smoothstep(-0.04, 0.24, reflD.y) * (1.0 - smoothstep(0.58, 0.86, reflD.y));
  float skyline = 0.62 + 0.38 * sin(azR * 5.0 + 0.9) * cos(azR * 3.0 - 0.4);
  vec3 hemiCol = (preset == 5) ? vec3(0.56, 0.44, 0.36)
               : ((preset == 4) ? vec3(0.46, 0.52, 0.62)
               : ((preset == 6) ? vec3(0.38, 0.41, 0.46) : vec3(0.30, 0.34, 0.40)));
  vec3 c = hemiCol * (skyHemi * skyline * glossyW * 0.42);
  if (oDot > 0.78) {
    float pu = dot(reflD, oU) / max(oDot, 0.1);
    float pv = dot(reflD, oV) / max(oDot, 0.1);
    float apu = abs(pu), apv = abs(pv);
    if (preset == 4 || preset == 6) {
      // Photographic north-window / workshop clerestory multi-pane corneal reflection!
      float wW = (preset == 4) ? 0.165 : 0.120;
      float wH = (preset == 4) ? 0.185 : 0.205;
      float winR = (1.0 - smoothstep(wW * 0.80, wW * 1.05, apu)) * (1.0 - smoothstep(wH * 0.82, wH * 1.05, apv));
      float mulV = smoothstep(0.008, 0.018, abs(pu));
      float mulH = smoothstep(0.009, 0.020, abs(pv - 0.018));
      vec3 winCol = (preset == 4) ? vec3(3.65, 3.75, 3.92) : vec3(3.75, 3.55, 3.25);
      c += winCol * (winR * (0.24 + 0.76 * mulV * mulH) * glossyW);
    } else if (preset == 5) {
      // Warm low sunset sun disc + cool upper-sky reflection
      float sunD = exp(-((pu * pu) / 0.0045 + (pv * pv) / 0.0040)) * glossyW;
      c += vec3(4.40, 3.05, 1.85) * sunD + vec3(0.58, 0.75, 1.08) * (smoothstep(0.84, 0.96, oDot) * glossyW * 0.38);
    } else if (oDot > 0.84) {
      float boxDist = max(max(apu / 0.125, apv / 0.105), (apu + apv) / 0.185);
      float softbox = (1.0 - smoothstep(0.74, 1.02, boxDist)) * glossyW;
      c += vec3(3.80, 3.45, 3.08) * softbox;
    }
  }
  vec3 clamDir = normalize(vec3(0.0, -0.38, 0.92));
  float cDot = dot(reflD, clamDir);
  if (cDot > 0.88) {
    float clam = smoothstep(0.915, 0.985, cDot) * glossyW;
    vec3 bCol = (preset == 5) ? vec3(0.98, 0.80, 0.60) : vec3(0.84, 0.90, 0.98);
    c += bCol * (clam * 0.38);
  }
  return c * lashOccl;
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
    float rimGate = 1.0 - smoothstep(0.16, 0.56, ndv);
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
    // Physical Fresnel transmission (`alpha <= 0.22`) keeps 96%+ of the recessed braided iris crystal-clear
    // while gleaming crisp studio octabox/window catchlights purely additively on top!
    float fres = 0.025 + 0.975 * pow(1.0 - ndv, 5.2);
    float spKey = evalGgxSpec(n, v, lKey, 0.009, 0.025);
    float spRim = evalGgxSpec(n, v, lRim, 0.020, 0.025);
    vec3 catchL = evalOctaboxCatchlight(reflD, lKey, 0.010, uLightPreset);
    vec3 reflCol = (vec3(3.2, 2.9, 2.5) * spKey * 0.80 + vec3(0.9, 1.05, 1.3) * spRim * 0.45 + catchL * 0.92 + vec3(0.28, 0.34, 0.44) * fres * 0.14) * uExposure;
    float edgeFade = smoothstep(0.06, 0.28, clamp(vAo, 0.0, 1.0));
    float alpha = clamp((0.018 + fres * 0.26) * edgeFade, 0.012, 0.24);
    fragColor = vec4(clamp((reflCol * edgeFade) * uHdrEncode / max(alpha, 0.012), 0.0, 65000.0), alpha);
  } else if (vMat > 198.5) {
    // 199 EyeOcclusionShell: MetaHuman soft upper-eyelid & medial/lateral canthal contact shadow (smooth feathered perimeter!)
    float shMask = clamp(vAo, 0.0, 1.0);
    float shSoft = smoothstep(0.14, 0.92, shMask);
    float alpha = clamp(shSoft * shSoft * 0.54, 0.0, 0.56);
    vec3 shadowCol = vec3(0.022, 0.012, 0.010) * uExposure * uHdrEncode;
    fragColor = vec4(shadowCol, alpha);
  } else if (vMat > 197.5) {
    // 198 EyeTearMeniscus: wet translucent lacrimal meniscus strip bridging lids & sclera (IOR 1.337)
    float fres = 0.021 + 0.979 * pow(1.0 - ndv, 4.2);
    float spKey = evalGgxSpec(n, v, lKey, 0.016, 0.025);
    vec3 catchL = evalOctaboxCatchlight(reflD, lKey, 0.016, uLightPreset);
    vec3 wetCol = (vec3(0.38, 0.28, 0.26) * 0.08 + vec3(3.2, 2.9, 2.5) * spKey * 0.92 + catchL * 0.52 + vec3(0.45, 0.52, 0.60) * fres * 0.22) * uExposure;
    float alpha = clamp(0.05 + fres * 0.22, 0.04, 0.30);
    fragColor = vec4(clamp(wetCol * uHdrEncode / max(alpha, 0.04), 0.0, 65000.0), alpha);
  } else {
    // 196 GearOpticalLens: curved optical eyeglass / goggle glass lens (IOR 1.52) with 98% AR transmission & subtle emerald-cyan AR reflection!
    float fres = 0.040 + 0.960 * pow(1.0 - ndv, 4.6);
    float spKey = evalGgxSpec(n, v, lKey, 0.018, 0.042);
    float spRim = evalGgxSpec(n, v, lRim, 0.034, 0.042);
    vec3 catchL = evalOctaboxCatchlight(reflD, lKey, 0.022, uLightPreset);
    vec3 arTint = vec3(0.24, 0.88, 0.72);
    vec3 glassRefl = (vec3(2.8, 2.65, 2.5) * spKey * 0.52 + vec3(1.0, 1.2, 1.4) * spRim * 0.38
                    + catchL * 0.18 + arTint * (fres * 0.26 + spKey * 0.18)) * uExposure;
    float alpha = clamp(0.024 + fres * 0.22, 0.024, 0.26);
    fragColor = vec4(clamp(glassRefl * uHdrEncode / max(alpha, 0.024), 0.0, 65000.0), alpha);
  }
}
)GLSL";

}  // namespace

const char* quad_vs_source() noexcept { return kQuadVs; }
const char* bg_fs_source() noexcept { return kBgFs; }
const char* floor_vs_source() noexcept { return kFloorVs; }
const char* floor_fs_source() noexcept { return kFloorFs; }
const char* ssao_fs_source() noexcept { return kSsaoFs; }
const char* ssao_blur_fs_source() noexcept { return kSsaoBlurFs; }
const char* bloom_extract_fs_source() noexcept { return kBloomExtractFs; }
const char* bloom_blur_fs_source() noexcept { return kBloomBlurFs; }
const char* post_fs_source() noexcept { return kPostFs; }
const char* sssss_fs_source() noexcept { return kSssssFs; }
const char* trans_fs_source() noexcept { return kTransFs; }

}  // namespace bs::render::detail
