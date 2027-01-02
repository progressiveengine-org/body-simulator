// SPDX-License-Identifier: AGPL-3.0-only
// Staggered WebGL2 Shader Compiler, Context-Lost Auto-Recovery, FBO Manager, Mat4 Math & Mesh Decoder
"use strict";

// Non-blocking parallel WebGL2 shader pipeline (KHR_parallel_shader_compile):
// Launching compileShader + linkProgram WITHOUT querying COMPILE_STATUS/LINK_STATUS lets Chrome/ANGLE
// compile the 91 KB PBR fragment shader on background CPU threads IN PARALLEL with the 27 MB BSZ download,
// eliminating the 22-second frozen "0% / Elapsed 00:00 / Pending" startup stall!
const parallelCompileExt = gl.getExtension("KHR_parallel_shader_compile");
let prog = null, xrayProg = null, shadowProg = null, bgProg = null, floorProg = null;
let ssaoProg = null, ssaoBlurProg = null, bloomExtProg = null, bloomBlurProg = null, postProg = null, xrayPostProg = null;
let loc = null, xLoc = null, sLoc = null, bgLoc = null, flLoc = null;
let aoLoc = null, aoBLoc = null, bmExtLoc = null, bmBLoc = null, pLoc = null, xpLoc = null;
let _shaderHandles = null;
let _shadersReady = false;

function startProg(vsSrc, fsSrc, label) {
  const vs = gl.createShader(gl.VERTEX_SHADER);
  gl.shaderSource(vs, vsSrc);
  gl.compileShader(vs);
  const fs = gl.createShader(gl.FRAGMENT_SHADER);
  gl.shaderSource(fs, fsSrc);
  gl.compileShader(fs);
  const p = gl.createProgram();
  gl.attachShader(p, vs);
  gl.attachShader(p, fs);
  gl.linkProgram(p);
  return { p, vs, fs, label };
}

let _contextLost = false;
canvas.addEventListener("webglcontextlost", (ev) => {
  ev.preventDefault();
  _contextLost = true;
  _shaderHandles = null;
  _shadersReady = false;
  // Automatically remember Fast GPU Mode for next retry/recovery so integrated laptop GPUs never loop-crash!
  if (!state.fastGpuMode) {
    state.fastGpuMode = true;
    try { localStorage.setItem("bs_fast_gpu", "1"); } catch (_) {}
  }
}, false);
canvas.addEventListener("webglcontextrestored", () => {
  _contextLost = false;
  _shaderHandles = null;
  _shadersReady = false;
  const fgBtn = document.getElementById("btn-fast-gpu");
  if (fgBtn) fgBtn.classList.toggle("active", state.fastGpuMode);
  if (typeof init === "function") init();
}, false);

function finishProg(h) {
  if (_contextLost || gl.isContextLost()) {
    _shaderHandles = null;
    _shadersReady = false;
    throw new Error(`[${h.label || "shader"}] WebGL2 context lost during GPU shader compile (Fast GPU Mode armed -- click Retry)`);
  }
  if (!gl.getProgramParameter(h.p, gl.LINK_STATUS)) {
    let detail = gl.getProgramInfoLog(h.p) || "Unknown link error";
    if (!gl.getShaderParameter(h.vs, gl.COMPILE_STATUS)) {
      detail = `[VS] ${gl.getShaderInfoLog(h.vs) || "compile failed"}`;
    } else if (!gl.getShaderParameter(h.fs, gl.COMPILE_STATUS)) {
      detail = `[FS] ${gl.getShaderInfoLog(h.fs) || "compile failed"}`;
    }
    _shaderHandles = null;
    _shadersReady = false;
    const err = new Error(`[${h.label || "shader"}] ${detail}`);
    const hud = document.getElementById("hud-info");
    if (hud) hud.textContent = err.message;
    throw err;
  }
  return h.p;
}

// Wave-8 Real-Time Visual Parity Shaders: True ACES Filmic RRT+ODT + IEC sRGB OETF,
// Dual-Lobe Pre-Integrated Skin Wrap SSS + Micro-Specular Sheen, Rosy Lip/Eyelid Fresnel,
// and Crisp Kajiya-Kay Anisotropic Dual-Highlight Hair Sheen.
const POST_ACES_FS = `#version 300 es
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

vec3 multiBounceAO(float vis, vec3 albedo) {
  vec3 a =  2.0404 * albedo - 0.3324;
  vec3 b = -4.7951 * albedo + 0.6417;
  vec3 c =  2.7552 * albedo + 0.6903;
  return max(vec3(vis), ((vis * a + b) * vis + c) * vis);
}

vec3 linearToSrgb(vec3 lin) {
  vec3 c = clamp(lin, 0.0, 1.0);
  vec3 lo = c * 12.92;
  vec3 hi = 1.055 * pow(max(c, vec3(1e-6)), vec3(1.0 / 2.4)) - 0.055;
  return mix(lo, hi, step(vec3(0.0031308), c));
}

// True Stephen Hill ACES Filmic RRT+ODT curve (sRGB -> AP1 -> RRT/ODT -> sRGB -> IEC sRGB OETF)
vec3 acesFilmicToneMap(vec3 col) {
  const mat3 acesIn = mat3(
    0.59719, 0.07600, 0.02840,
    0.35458, 0.90834, 0.13383,
    0.04823, 0.01566, 0.83777
  );
  const mat3 acesOut = mat3(
     1.60475, -0.10208, -0.00327,
    -0.53108,  1.10813, -0.07276,
    -0.07367, -0.00605,  1.07602
  );
  vec3 x = max(col, vec3(0.0)) * 1.06;
  vec3 v = acesIn * x;
  vec3 a = v * (v + 0.0245786) - 0.000090537;
  vec3 b = v * (0.983729 * v + 0.4329510) + 0.238081;
  vec3 mapped = clamp(acesOut * (a / max(b, vec3(1e-5))), 0.0, 1.0);
  // Subtle filmic midtone micro-contrast preserving natural skin hues
  float luma = dot(mapped, vec3(0.2126, 0.7152, 0.0722));
  mapped = clamp(mix(vec3(luma), mapped, 1.04), 0.0, 1.0);
  return linearToSrgb(mapped);
}

// Subtle screen-space depth-crease contact AO for eyelid, lip & apartment seam grounding
float evalContactCrease(vec2 uv, float d0) {
  float dL = texture(uDepthTex, uv + vec2(-uInvRes.x * 1.5, 0.0)).r;
  float dR = texture(uDepthTex, uv + vec2( uInvRes.x * 1.5, 0.0)).r;
  float dD = texture(uDepthTex, uv + vec2(0.0, -uInvRes.y * 1.5)).r;
  float dU = texture(uDepthTex, uv + vec2(0.0,  uInvRes.y * 1.5)).r;
  float avgD = 0.25 * (dL + dR + dD + dU);
  float pocket = clamp((d0 - avgD) * 420.0, 0.0, 1.0);
  return 1.0 - 0.14 * smoothstep(0.08, 0.75, pocket);
}

vec3 sampleComposite(vec2 uv) {
  vec3 hdr = texture(uColorTex, uv).rgb * uHdrDecode;
  float d = texture(uDepthTex, uv).r;
  if (d < 0.9999) {
    float cAo = evalContactCrease(uv, d);
    if (uUseSsao == 1) {
      float ao = clamp(texture(uAoTex, uv).r * cAo, 0.14, 1.0);
      vec3 approxAlb = clamp(hdr / max(0.35, max(hdr.r, max(hdr.g, hdr.b))) * 0.78, vec3(0.18), vec3(0.92));
      hdr *= multiBounceAO(ao, approxAlb);
    } else {
      hdr *= mix(0.88, 1.0, cAo);
    }
  }
  if (uBloomStrength > 0.001) {
    hdr += texture(uBloomTex, uv).rgb * uHdrDecode * uBloomStrength;
  }
  return acesFilmicToneMap(hdr);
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
    float rcp = 1.0 / (min(abs(dir.x), abs(dir.y)) + dRed);
    dir = clamp(dir * rcp, vec2(-4.0), vec2(4.0)) * uInvRes;
    vec3 rA = 0.5 * (sampleComposite(vUv + dir * (1.0 / 3.0 - 0.5)) + sampleComposite(vUv + dir * (2.0 / 3.0 - 0.5)));
    vec3 rB = rA * 0.5 + 0.25 * (sampleComposite(vUv + dir * -0.5) + sampleComposite(vUv + dir * 0.5));
    float lB = dot(rB, LUMA);
    outCol = (lB < lMin || lB > lMax) ? rA : rB;
  }
  vec2 vig = vUv - 0.5;
  float vigAmt = (uLightPreset == 3 || uLightPreset == 4) ? 0.13 : 0.24;
  outCol *= clamp(1.0 - dot(vig, vig) * vigAmt, 0.74, 1.0);
  float n1 = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453);
  float n2 = fract(sin(dot(gl_FragCoord.xy + vec2(1.0, 0.0), vec2(12.9898, 78.233))) * 43758.5453);
  outCol += ((n1 + n2) - 1.0) / 255.0;
  fragColor = vec4(clamp(outCol, 0.0, 1.0), 1.0);
}`;

// Fast GPU Parity PBR Fragment Shader (zero loops, ACES Filmic, Dual-Lobe Skin Wrap SSS +
// Micro-Specular Sheen, Rosy Lip/Eyelid Fresnel & Crisp Kajiya-Kay Dual-Highlight Hair Sheen)
const FS_LITE_PARITY = `#version 300 es
precision highp float;
precision highp int;
in vec3 vLocalPos, vRestPos, vWorldPos, vNorm, vFiberDir;
flat in float vMat;
in float vCartBlend, vAo, vStress, vJointId;
uniform mat4 uView;
uniform vec3 uKeyDir, uCamPos, uHeadCenter;
uniform int uLightPreset, uDirectOut, uMode, uSliceAxis, uShowHeatmap, uHasCraniumSutures;
uniform float uExposure, uHdrEncode, uSliceVal, uSliceFlip, uAgeMorph, uRelief;
uniform vec4 uSkinPigment, uSkinSurface, uSkinFlags, uIrisColor, uHairColor, uHairParams;
layout(location=0) out vec4 fragColor;
layout(location=1) out vec4 fragNorm;

vec3 linearToSrgbLite(vec3 lin) {
  vec3 c = clamp(lin, 0.0, 1.0);
  vec3 lo = c * 12.92;
  vec3 hi = 1.055 * pow(max(c, vec3(1e-6)), vec3(1.0 / 2.4)) - 0.055;
  return mix(lo, hi, step(vec3(0.0031308), c));
}

vec3 acesLite(vec3 col) {
  const mat3 acesIn = mat3(
    0.59719, 0.07600, 0.02840,
    0.35458, 0.90834, 0.13383,
    0.04823, 0.01566, 0.83777
  );
  const mat3 acesOut = mat3(
     1.60475, -0.10208, -0.00327,
    -0.53108,  1.10813, -0.07276,
    -0.07367, -0.00605,  1.07602
  );
  vec3 v = acesIn * (max(col, vec3(0.0)) * 1.06);
  vec3 a = v * (v + 0.0245786) - 0.000090537;
  vec3 b = v * (0.983729 * v + 0.4329510) + 0.238081;
  return linearToSrgbLite(clamp(acesOut * (a / max(b, vec3(1e-5))), 0.0, 1.0));
}

void main() {
  float coord = (uSliceAxis == 0) ? vLocalPos.x : ((uSliceAxis == 2) ? vLocalPos.z : vLocalPos.y);
  if (uSliceVal < 1e5 && ((coord - uSliceVal) * uSliceFlip > 0.0)) discard;

  vec3 n = normalize(vNorm);
  if (!gl_FrontFacing) n = -n;
  vec3 v = normalize(uCamPos - vWorldPos);
  int mId = int(floor(vMat + 0.5));
  float rough = 0.42, sssAmt = 0.28, rosyFresW = 0.0;
  vec3 baseCol = vec3(0.84, 0.77, 0.64), sssTint = vec3(0.95, 0.52, 0.34);

  if (mId == 0) { baseCol = mix(vec3(0.85, 0.78, 0.65), vec3(0.76, 0.82, 0.88), clamp(vCartBlend, 0.0, 1.0)); rough = mix(0.42, 0.18, clamp(vCartBlend, 0.0, 1.0)); }
  else if (mId == 1 || mId == 2 || mId == 4 || mId == 18) { baseCol = vec3(0.73, 0.80, 0.85); rough = 0.24; }
  else if (mId == 3) { baseCol = vec3(0.95, 0.93, 0.87); rough = 0.14; }
  else if (mId >= 32 && mId <= 35) { baseCol = vec3(0.86, 0.83, 0.76); rough = 0.32; }
  else if (mId == 36 || mId == 39) { baseCol = vec3(0.56, 0.14, 0.13); rough = 0.42; sssTint = vec3(0.95, 0.20, 0.16); }
  else if (mId == 37 || mId == 38) { baseCol = vec3(0.88, 0.85, 0.79); rough = 0.28; }
  else if (mId == 40) { baseCol = vec3(0.90, 0.74, 0.30); rough = 0.30; }
  else if (mId == 41) {
    float skinActL = step(0.02, uSkinPigment.x + uSkinPigment.y + uSkinPigment.z);
    float eumL = mix(0.056, clamp(uSkinPigment.x, 0.014, 0.46), skinActL);
    float pheL = mix(0.042, clamp(uSkinPigment.y, 0.010, 0.22), skinActL);
    float hbL  = mix(0.400, clamp(uSkinPigment.z, 0.100, 1.00), skinActL);
    float cyL  = mix(0.0, clamp(uSkinSurface.z, 0.0, 1.0), skinActL);
    float flL  = mix(0.0, clamp(uSkinFlags.z, 0.0, 1.0), skinActL);
    float ageL = mix(clamp(uAgeMorph, 0.0, 1.0) * 0.72, clamp(uSkinSurface.w, 0.0, 1.0), skinActL);
    vec3 w11LP = vRestPos;
    float w11Px = length(fwidth(w11LP));
    float w11FadeP = 1.0 - smoothstep(0.00038, 0.0024, w11Px);
    float w11FadeL = 1.0 - smoothstep(0.00085, 0.0048, w11Px);
    float w11LangAng = 0.52 * sin(w11LP.y * 6.2 + w11LP.x * 3.1) + 0.34 * cos(w11LP.z * 5.4 - w11LP.y * 3.8);
    vec3 w11LFlow = vec3(cos(w11LangAng), sin(w11LangAng) * 0.62 + 0.22, sin(w11LangAng * 1.31 + 0.85));
    vec3 w11LT = normalize(w11LFlow - n * dot(w11LFlow, n) + vec3(1e-4, 0.0, 0.0));
    vec3 w11LB = normalize(cross(n, w11LT));
    float w11S1 = sin(w11LP.x * 1080.0 + sin(w11LP.y * 920.0));
    float w11S2 = sin(w11LP.y * 1080.0 + cos(w11LP.z * 940.0));
    vec3 w11GPore = vec3(
      cos(w11LP.x * 1080.0 + sin(w11LP.y * 920.0)) * w11S2,
      w11S1 * cos(w11LP.y * 1080.0 + cos(w11LP.z * 940.0)) * 0.92,
      -w11S1 * sin(w11LP.z * 940.0) * 0.78);
    w11GPore -= n * dot(w11GPore, n);
    float w11LPh = dot(w11LP, w11LB) * 520.0 + sin(dot(w11LP, w11LT) * 165.0) * 2.4;
    vec3 w11GNorm = w11LB * (cos(w11LPh) * 0.095 * w11FadeL)
                  + w11LT * (sin(w11LP.y * 38.0 + w11LP.x * 27.0) * 0.032 * w11FadeP);
    n = normalize(n - (w11GNorm * 0.65 + w11GPore * 0.16) * uRelief);
    float w11MVel = (sin(w11LP.z * 39.0 + w11LP.x * 71.0 + 2.3) * 0.5 + cos(w11LP.y * 96.0 + w11LP.x * 53.0) * 0.5) * 0.5;
    float w11MVar = (sin(w11LP.x * 48.0 + w11LP.y * 29.0 + w11LP.z * 37.0) * 0.5 + sin(w11LP.y * 84.0 - w11LP.z * 61.0 + 1.7) * 0.5) * 0.5;
    float hbMott = clamp(hbL * (0.90 + 0.24 * w11MVel + 0.18 * w11MVar + 0.24 * flL), 0.08, 1.30);
    float melMott = clamp(eumL * (1.0 + 0.07 * w11MVar), 0.010, 0.48);
    baseCol = vec3(0.91 * exp(-3.45 * melMott - 0.55 * pheL - 0.10 * hbMott),
                   0.76 * exp(-5.15 * melMott - 1.45 * pheL - 0.34 * hbMott),
                   0.65 * exp(-6.95 * melMott - 2.65 * pheL - 0.42 * hbMott));
    baseCol = mix(baseCol, baseCol * vec3(0.74, 0.80, 1.03) + vec3(0.0, 0.006, 0.026), cyL * 0.55);
    baseCol = mix(baseCol, baseCol * vec3(1.04, 0.93, 0.91), smoothstep(0.45, 0.85, w11MVar * 0.5 + 0.5) * 0.24 * clamp(1.0 - eumL * 2.4, 0.15, 1.0));
    rough = mix(0.36, 0.28, w11FadeP * 0.45) + 0.07 * ageL; sssAmt = mix(0.58, 0.44, clamp(eumL * 2.1, 0.0, 1.0));
    sssTint = mix(vec3(1.00, 0.38, 0.24), vec3(0.76, 0.28, 0.14), clamp(eumL * 2.2, 0.0, 1.0));
    if (uHasCraniumSutures >= 1) {
      vec3 hf = vRestPos - uHeadCenter;
      float afx = abs(hf.x - 0.0042);
      float inFace = smoothstep(-0.145, -0.105, hf.y) * smoothstep(0.020, 0.060, hf.z) * (1.0 - smoothstep(0.088, 0.118, afx));
      float lidBand = exp(-pow((afx - 0.031) / 0.017, 2.0)) * exp(-pow((hf.y + 0.018) / 0.012, 2.0)) * inFace;
      float lipBand = exp(-pow(afx / 0.024, 2.0)) * exp(-pow((hf.y + 0.080) / 0.010, 2.0)) * smoothstep(0.066, 0.082, hf.z) * inFace;
      rosyFresW = clamp(lidBand * 0.72 + lipBand * 0.95, 0.0, 1.0);
      baseCol = mix(baseCol, baseCol * vec3(1.06, 0.88, 0.87), lidBand * 0.24);
      baseCol = mix(baseCol, baseCol * vec3(1.12, 0.68, 0.66), lipBand * 0.58);
      rough = mix(rough, 0.22, lipBand * 0.60 + lidBand * 0.22);
    }
  } else if (mId == 42) {
    float upL = smoothstep(0.10, 0.72, n.y);
    float edgeW = smoothstep(0.42, 0.88, 1.0 - abs(n.z));
    vec3 scl = mix(vec3(0.91, 0.89, 0.86), vec3(0.84, 0.68, 0.66), edgeW * 0.34);
    baseCol = scl * mix(vec3(1.0), vec3(0.56, 0.54, 0.60), upL * 0.82); rough = 0.05;
  } else if (mId == 43) {
    vec3 ic = (uIrisColor.x + uIrisColor.y + uIrisColor.z > 0.02) ? uIrisColor.rgb : vec3(0.14, 0.26, 0.38);
    float blueW = smoothstep(0.05, 0.26, ic.b - ic.r);
    ic = mix(ic, mix(ic * vec3(0.76, 0.76, 0.74), vec3(0.15, 0.24, 0.33), 0.44), blueW);
    float rI = clamp(vAo, 0.0, 1.0);
    float colRing = exp(-pow((rI - 0.43) / 0.11, 2.0));
    ic = mix(ic, vec3(0.32, 0.24, 0.12), colRing * blueW * 0.34);
    ic = mix(ic, ic * 0.16, smoothstep(0.74, 0.98, rI) * 0.86);
    float upI = smoothstep(0.14, 0.76, n.y);
    baseCol = mix(vec3(0.004, 0.005, 0.009), ic * (1.0 - 0.54 * upI), smoothstep(0.24, 0.32, rI));
    rough = 0.035;
  } else if (mId == 44) {
    baseCol = vec3(0.68, 0.31, 0.31); rough = 0.20; sssAmt = 0.58; sssTint = vec3(1.00, 0.30, 0.26); rosyFresW = 1.0;
  } else if (mId == 45) { baseCol = vec3(0.89, 0.76, 0.72); rough = 0.18; }
  else if (mId == 46 || mId == 133 || mId == 134) { baseCol = vec3(0.90, 0.79, 0.34); rough = 0.32; }
  else if (mId >= 100 && mId <= 106) { baseCol = (mId == 101) ? vec3(0.78, 0.14, 0.13) : ((mId == 102 || mId == 103) ? vec3(0.20, 0.30, 0.56) : ((mId == 104) ? vec3(0.92, 0.88, 0.84) : ((mId == 106) ? vec3(0.96, 0.84, 0.34) : vec3(0.52, 0.13, 0.12)))); rough = 0.28; }
  else if (mId >= 107 && mId <= 112) { baseCol = (mId == 108 || mId == 110) ? vec3(0.82, 0.86, 0.90) : ((mId == 111) ? vec3(0.46, 0.12, 0.11) : vec3(0.75, 0.43, 0.44)); rough = 0.36; }
  else if (mId >= 113 && mId <= 120) { baseCol = (mId == 115 || mId == 116) ? vec3(0.24, 0.46, 0.22) : ((mId == 117) ? vec3(0.32, 0.22, 0.56) : ((mId == 118) ? vec3(0.86, 0.68, 0.46) : ((mId == 120) ? vec3(0.34, 0.08, 0.14) : vec3(0.40, 0.11, 0.09)))); rough = 0.26; }
  else if (mId >= 121 && mId <= 128) { baseCol = (mId == 127) ? vec3(0.89, 0.74, 0.36) : vec3(0.74, 0.44, 0.40); rough = 0.28; }
  else if (mId >= 129 && mId <= 135) { baseCol = (mId == 133) ? vec3(0.86, 0.66, 0.24) : ((mId == 132) ? vec3(0.86, 0.81, 0.68) : vec3(0.55, 0.21, 0.18)); rough = 0.28; }
  else if (mId >= 136 && mId <= 145) { baseCol = (mId == 137) ? vec3(0.90, 0.87, 0.82) : ((mId == 140) ? vec3(0.48, 0.76, 0.92) : vec3(0.82, 0.64, 0.59)); rough = 0.26; }
  else if (mId >= 146 && mId <= 185) { baseCol = (mId >= 170 && mId <= 176) ? vec3(0.42, 0.78, 0.48) : vec3(0.76, 0.44, 0.42); rough = 0.32; }
  else if (mId == 186 || mId == 187) {
    float hAct = step(0.01, uHairColor.x + uHairColor.y + uHairColor.z);
    vec3 hc = (mId == 187) ? vec3(0.66, 0.68, 0.72) : mix(vec3(0.36, 0.29, 0.19), uHairColor.rgb, hAct);
    float bW = (1.0 - smoothstep(0.08, 0.36, uHairColor.a)) * hAct * (mId == 187 ? 0.0 : 1.0);
    hc = mix(hc, vec3(hc.r * 0.96, mix(hc.g, hc.r * 0.79, 0.54), mix(hc.b, hc.r * 0.50, 0.64)), bW * 0.72);
    float hSilk = 0.5 + 0.5 * sin(dot(vRestPos, vec3(680.0, 240.0, 680.0)) + sin(vRestPos.z * 520.0) * 1.4);
    baseCol = hc * mix(0.50, 1.18, smoothstep(0.16, 0.92, clamp(vAo, 0.12, 1.0))) * mix(0.94, 1.06, hSilk); rough = mix(0.28, 0.22, hSilk);
  } else if (mId == 199 || mId == 200) { discard; }
  else if (mId == 198) { baseCol = vec3(0.92, 0.86, 0.84); rough = 0.03; }
  else if (mId == 197) {
    float gerN = smoothstep(0.45, 1.0, clamp(uAgeMorph, 0.0, 1.0));
    float isToe = 1.0 - smoothstep(0.28, 0.42, vRestPos.y);
    bool w11IsThumb = (vRestPos.y > 0.718 && vRestPos.y < 0.82);
    float w11NailV = (isToe > 0.5)
      ? clamp((n.z - 0.12) / 0.50, 0.0, 1.0)
      : (w11IsThumb ? clamp((-n.y + 0.18) / 0.68, 0.0, 1.0)
                    : clamp((-n.y - 0.44) / 0.50, 0.0, 1.0));
    float w11LatCurve = (isToe > 0.5) ? clamp(abs(n.x) / 0.78, 0.0, 1.0)
      : clamp(mix(abs(n.z) / 0.85, abs(n.x) / 0.85, w11IsThumb ? 1.0 : 0.0), 0.0, 1.0);
    float w11LatSulcus = smoothstep(0.55, 0.92, w11LatCurve) * smoothstep(0.12, 0.42, w11NailV);
    float w11CutFold = clamp((0.97 - vAo) / 0.145, 0.0, 1.0) * (1.0 - smoothstep(0.10, 0.38, w11NailV));
    float w11CuticleAO = clamp(w11CutFold * 0.92 + w11LatSulcus * 0.58 + clamp((0.97 - vAo) / 0.115, 0.0, 1.0) * (1.0 - w11LatSulcus) * 0.34, 0.0, 1.0);
    float w11RidgeFreq = mix(2800.0, mix(1850.0, 1150.0, isToe), gerN);
    float w11Ridge = 0.5 + 0.5 * sin((vRestPos.y + vRestPos.x) * w11RidgeFreq + nMid * 2.2);
    float w11LunArc = 0.24 + 0.14 * (1.0 - pow(1.0 - clamp(1.0 - w11LatCurve, 0.0, 1.0), 1.65));
    float w11Lunula = (1.0 - smoothstep(w11LunArc - 0.045, w11LunArc + 0.045, w11NailV)) * smoothstep(0.02, 0.10, w11NailV) * (1.0 - smoothstep(0.68, 0.95, w11LatCurve)) * (1.0 - 0.72 * gerN);
    float w11TipCurve = 0.76 - 0.05 * w11LatCurve;
    float w11FreeEdge = smoothstep(w11TipCurve - 0.04, w11TipCurve + 0.06, w11NailV);
    float w11NailBed = exp(-pow((w11NailV - 0.46) / 0.28, 2.0)) * (0.72 + 0.28 * (1.0 - w11LatCurve));
    vec3 w11BedY = mix(vec3(0.73, 0.48, 0.45), vec3(0.84, 0.63, 0.59), w11Ridge * 0.34 + nMid * 0.30 + w11NailBed * 0.22);
    vec3 w11BedOldF = mix(vec3(0.61, 0.56, 0.49), vec3(0.74, 0.69, 0.61), w11Ridge * 0.58 + nMid * 0.26);
    vec3 w11BedOldT = mix(vec3(0.48, 0.39, 0.25), vec3(0.65, 0.55, 0.37), w11Ridge * 0.45 + nMid * 0.30);
    baseCol = mix(w11BedY, mix(w11BedOldF, w11BedOldT, isToe), gerN * (0.86 + 0.12 * isToe));
    baseCol = mix(baseCol, vec3(0.92, 0.87, 0.81), w11Lunula * 0.64);
    baseCol = mix(baseCol, mix(vec3(0.93, 0.89, 0.82), vec3(0.76, 0.71, 0.61), gerN), w11FreeEdge * 0.76);
    baseCol = mix(baseCol, baseCol * vec3(0.86, 0.66, 0.62), w11CuticleAO * 0.56);
    baseCol *= (1.0 - w11CuticleAO * 0.22);
    n = normalize(n + vec3(cos((vRestPos.y + vRestPos.x) * w11RidgeFreq) * (0.015 + 0.048 * gerN) * uRelief, 0.0, 0.0));
    rough = mix(0.20, mix(0.56, 0.64, isToe), gerN * 0.85) + w11FreeEdge * 0.14 + w11CuticleAO * 0.16;
    sssAmt = mix(0.54, mix(0.20, 0.10, isToe), gerN);
    sssTint = mix(vec3(0.96, 0.50, 0.44), mix(vec3(0.78, 0.68, 0.54), vec3(0.68, 0.54, 0.30), isToe), gerN);
    rosyFresW = (1.0 - gerN) * (0.35 + 0.45 * w11NailBed);
  } else if (mId == 206) { baseCol = vec3(0.86, 0.76, 0.64); rough = 0.38; }
  else if (mId == 190 || mId == 193) { baseCol = (mId == 193) ? vec3(0.80, 0.82, 0.855) : vec3(0.765, 0.79, 0.83); rough = 0.44; }
  else if (mId >= 188) { baseCol = vec3(0.22, 0.25, 0.30); rough = 0.76; }
  else { baseCol = vec3(0.68, 0.62, 0.54); rough = 0.38; }

  if (uShowHeatmap == 1) {
    float st = clamp(vStress, 0.0, 1.0);
    baseCol = mix(baseCol, mix(vec3(0.15, 0.75, 0.38), mix(vec3(0.98, 0.78, 0.14), vec3(0.95, 0.18, 0.16), smoothstep(0.45, 1.0, st)), smoothstep(0.0, 0.55, st)), 0.68);
  }

  vec3 lKey = normalize(uKeyDir);
  vec3 lFill = normalize(vec3(-lKey.z * 0.85, 0.28, lKey.x * 0.85));
  vec3 lRim = normalize(vec3(-lKey.x * 0.75, 0.55, -lKey.z * 0.75));
  float rawNdl = dot(n, lKey);
  float ndlK = max(0.0, rawNdl), ndlF = max(0.0, dot(n, lFill)), ndlR = max(0.0, dot(n, lRim)), ndv = clamp(dot(n, v), 0.001, 1.0);
  float ao = (mId == 43) ? 1.0 : mix(0.56, 1.0, clamp(vAo, 0.0, 1.0));
  vec3 hKey = normalize(lKey + v), hFill = normalize(lFill + v), hRim = normalize(lRim + v);

  // Dual-lobe pre-integrated wrap SSS on skin/lips (tight rosy hemoglobin lobe + broad deep scatter lobe)
  vec3 sssLit = vec3(0.0);
  if (mId == 41 || mId == 44) {
    float wTight = max(0.0, (rawNdl + 0.36) / 1.36) - ndlK;
    float wBroad = max(0.0, (rawNdl + 0.88) / 1.88) - ndlK;
    float wFill  = max(0.0, (dot(n, lFill) + 0.52) / 1.52) - ndlF;
    vec3 dermalLobe = vec3(1.00, 0.56, 0.44) * max(0.0, wTight) * 0.56;
    vec3 deepLobe   = sssTint * max(0.0, wBroad) * 0.46;
    float w11Graz = pow(1.0 - ndv, 2.6) * smoothstep(0.05, 0.85, 1.0 - ndv) * (0.45 + 0.55 * ao);
    vec3 w11GrazCol = mix(vec3(1.00, 0.44, 0.32), sssTint, 0.42);
    sssLit = baseCol * (dermalLobe + deepLobe + sssTint * max(0.0, wFill) * 0.24) * sssAmt * ao
           + w11GrazCol * (w11Graz * 0.22 * sssAmt * (0.35 + 0.65 * ndlK + 0.45 * ndlF + 0.50 * ndlR));
  } else {
    float wrapK = clamp((rawNdl + 0.42) / 1.42, 0.0, 1.0);
    sssLit = sssTint * baseCol * max(0.0, wrapK - ndlK) * sssAmt * ao;
  }

  // Dual-lobe skin micro-specular + crisp Kajiya-Kay hair dual-highlight sheen + rosy lip/eyelid Fresnel
  vec3 specLit = vec3(0.0);
  float fres = pow(1.0 - ndv, 4.0);
  if (mId == 186 || mId == 187) {
    vec3 fRaw = (dot(vFiberDir, vFiberDir) > 0.01) ? normalize(vFiberDir) : vec3(0.0, -1.0, 0.0);
    vec3 tProj = fRaw - n * dot(fRaw, n);
    vec3 tH = (dot(tProj, tProj) > 1e-4) ? normalize(tProj) : normalize(cross(n, vec3(1.0, 0.0, 0.0)));
    float shiftJit = sin(dot(vRestPos, vec3(240.0, 110.0, 240.0))) * 0.032;
    float silkJit  = sin(dot(vRestPos, vec3(520.0, 210.0, 480.0))) * 0.016;
    vec3 tR   = normalize(tH + n * (0.085 + shiftJit + silkJit));
    vec3 tTRT = normalize(tH - n * (0.125 - shiftJit * 0.7));
    float sinR   = sqrt(max(0.0, 1.0 - dot(tR, hKey) * dot(tR, hKey)));
    float sinTRT = sqrt(max(0.0, 1.0 - dot(tTRT, hKey) * dot(tTRT, hKey)));
    float sinRf  = sqrt(max(0.0, 1.0 - dot(tR, hFill) * dot(tR, hFill)));
    float sinTT  = sqrt(max(0.0, 1.0 - dot(tH, hRim) * dot(tH, hRim)));
    float lobeR   = min(0.32, pow(sinR, 68.0) * 0.30 + pow(sinR, 28.0) * 0.035);
    float lobeTRT = min(0.42, pow(sinTRT, 24.0) * 0.34 + pow(sinR, 16.0) * 0.045);
    float lobeRf  = min(0.16, pow(sinRf, 42.0) * 0.14);
    float lobeTT  = pow(sinTT, 18.0) * pow(1.0 - ndv, 1.9) * 0.28;
    vec3 trtCol = (mId == 187) ? vec3(0.84, 0.85, 0.88) : min(vec3(0.98), baseCol * vec3(1.98, 1.84, 1.56));
    specLit = (vec3(0.96, 0.97, 1.00) * lobeR + trtCol * lobeTRT) * (0.35 + 0.65 * ndlK) * ao
            + vec3(0.90, 0.94, 0.99) * lobeRf * ao + trtCol * lobeTT * ao
            + trtCol * (pow(sinTRT, 12.0) * pow(1.0 - ndv, 1.7) * 0.055 * (0.55 + 0.45 * ndlK) * ao);
  } else {
    float ndh = max(0.0, dot(n, hKey));
    float spec1 = pow(ndh, mix(108.0, 12.0, rough)) * mix(0.46, 0.08, rough) * ndlK;
    float specMicro = (mId == 41 || mId == 44) ? (pow(ndh, 24.0) * 0.095 * ndlK + pow(1.0 - ndv, 3.6) * 0.095) : ((mId == 197) ? (pow(ndh, 46.0) * 0.18 * ndlK) : 0.0);
    vec3 fresTint = mix(vec3(1.0, 0.96, 0.92), vec3(1.00, 0.56, 0.54), rosyFresW * 0.65);
    specLit = vec3(1.0, 0.97, 0.94) * (spec1 + specMicro) * ao + fresTint * (fres * (0.20 + 0.14 * rosyFresW)) * ao;
  }

  vec3 hemi = (mId == 41) ? mix(vec3(0.19, 0.14, 0.10), vec3(0.35, 0.36, 0.38), n.y * 0.5 + 0.5)
                          : mix(vec3(0.11, 0.12, 0.14), vec3(0.30, 0.34, 0.40), n.y * 0.5 + 0.5);
  vec3 col = baseCol * (vec3(1.16, 1.11, 1.04) * ndlK + vec3(0.46, 0.52, 0.60) * ndlF + vec3(0.52, 0.58, 0.68) * ndlR * 0.52 + hemi) * ao
           + sssLit + specLit;
  col *= uExposure;
  fragColor = (uDirectOut == 1) ? vec4(acesLite(col), 1.0) : vec4(clamp(col * uHdrEncode, 0.0, 65000.0), 1.0);
  vec3 nView = normalize(mat3(uView) * n);
  if (nView.z < 0.14) nView = normalize(vec3(nView.xy, 0.14));
  fragNorm = vec4(nView * 0.5 + 0.5, 1.0);
}`;

const ACES_TONEMAP_BODY = `
  const mat3 acesIn = mat3(
    0.59719, 0.07600, 0.02840,
    0.35458, 0.90834, 0.13383,
    0.04823, 0.01566, 0.83777
  );
  const mat3 acesOut = mat3(
     1.60475, -0.10208, -0.00327,
    -0.53108,  1.10813, -0.07276,
    -0.07367, -0.00605,  1.07602
  );
  vec3 x = max(col, vec3(0.0)) * 1.06;
  vec3 v = acesIn * x;
  vec3 a = v * (v + 0.0245786) - 0.000090537;
  vec3 b = v * (0.983729 * v + 0.4329510) + 0.238081;
  vec3 mapped = clamp(acesOut * (a / max(b, vec3(1e-5))), 0.0, 1.0);
  float luma = dot(mapped, vec3(0.2126, 0.7152, 0.0722));
  vec3 lin = clamp(mix(vec3(luma), mapped, 1.04), 0.0, 1.0);
  vec3 lo = lin * 12.92;
  vec3 hi = 1.055 * pow(max(lin, vec3(1e-6)), vec3(1.0 / 2.4)) - 0.055;
  return mix(lo, hi, step(vec3(0.0031308), lin));
`;

function upgradeDirectToneMapShader(src) {
  if (typeof src !== "string") return src;
  return src.replace(
    /vec3\s+agxQuick\s*\(\s*vec3\s+c\s*\)\s*\{[\s\S]*?\}/,
    "vec3 agxQuick(vec3 col) {" + ACES_TONEMAP_BODY + "}"
  );
}

function upgradeStudioPbrShader(src) {
  if (typeof src !== "string") return src;
  let out = src;
  // 1. Upgrade direct-output agxToneMap to True ACES Filmic RRT+ODT + IEC 61966-2-1 sRGB OETF
  out = out.replace(
    /vec3\s+agxToneMap\s*\(\s*vec3\s+col\s*\)\s*\{[\s\S]*?return clamp\(mix\(vec3\(luma\), v, 1\.12\), 0\.0, 1\.0\);\s*\}/,
    "vec3 agxToneMap(vec3 col) {" + ACES_TONEMAP_BODY + "}"
  );

  // 2b. Multi-scale body skin Langer-line normal micro-relief + pore micro-bump + vascular chromophore mottling
  const skinBaseAnchor = "    baseCol = skinCol * mix(0.93, 1.02, cavOcc);";
  const skinH0Anchor = "    float h0 = cristaDome * 0.24 - sulcus * 0.36 - porePit * 0.40 + crepe * (0.14 * ageEl) + g8FoldW * 0.34;";
  if (out.includes(skinBaseAnchor) && out.includes(skinH0Anchor)) {
    const langerSkinBlock = [
      "    float w11PxS = length(fwidth(lp));",
      "    float w11FdP = 1.0 - smoothstep(0.00042, 0.0026, w11PxS);",
      "    float w11FdL = 1.0 - smoothstep(0.00090, 0.0052, w11PxS);",
      "    float w11LAn = 0.56 * sin(lp.y * 6.4 + lp.x * 3.2) + 0.32 * cos(lp.z * 5.6 - lp.y * 4.1);",
      "    vec3 w11LFl = vec3(cos(w11LAn), sin(w11LAn) * 0.58 + 0.24, sin(w11LAn * 1.27 + 0.7));",
      "    vec3 w11LT = normalize(w11LFl - n * dot(w11LFl, n) + vec3(1e-4, 0.0, 0.0));",
      "    vec3 w11LB = normalize(cross(n, w11LT));",
      "    float w11Ph = dot(lp, w11LB) * 480.0 + sin(dot(lp, w11LT) * 172.0 + nMacro * 3.1) * 2.3;",
      "    float w11PoreA = sin(lp.x * 1180.0 + cos(lp.y * 980.0)) * sin(lp.y * 1180.0 + sin(lp.z * 1020.0));",
      "    float w11VelM = (sin(lp.z * 41.0 + lp.x * 73.0 + 2.1) * 0.5 + cos(lp.y * 89.0 + lp.x * 57.0) * 0.5) * 0.5;",
      "    float w11VarM = (sin(lp.x * 52.0 + lp.y * 31.0 + lp.z * 43.0) * 0.5 + sin(lp.y * 91.0 - lp.z * 64.0 + 1.3) * 0.5) * 0.5;",
      "    float w11SulciM = (1.0 - abs(sin(w11Ph * 0.5))) * w11FdL;",
      "    skinCol *= vec3(1.028, 0.976, 0.970) * (1.0 + 0.055 * w11VelM + 0.022 * w11VarM) + vec3(0.014, 0.004, 0.001) * w11SulciM;",
      "    baseCol = skinCol * mix(0.92, 1.02, cavOcc);",
    ].join("\n");
    const langerH0 = [
      "    float h0 = cristaDome * 0.24 - sulcus * 0.36 - porePit * 0.40 + crepe * (0.14 * ageEl) + g8FoldW * 0.34",
      "             + cos(w11Ph) * 0.085 * w11FdL + w11PoreA * 0.040 * w11FdP;",
    ].join("\n");
    out = out.replace(skinBaseAnchor, langerSkinBlock);
    out = out.replace(skinH0Anchor, langerH0);
  }

  // 2c. Natural organic skin-to-nail shading on NailKeratinPlate (197) matching GPU pathtracer
  const nailStartAnchor = "    } else if (mId == 197) {";
  const nailEndAnchor = "    } else if (mId == 190 || mId == 193) {";
  const idxN0 = out.indexOf(nailStartAnchor);
  const idxN1 = out.indexOf(nailEndAnchor);
  if (idxN0 >= 0 && idxN1 > idxN0) {
    const nailOrgBlock = [
      "    } else if (mId == 197) {",
      "      float gerN = smoothstep(0.45, 1.0, ageOss), isToe = 1.0 - smoothstep(0.28, 0.42, lp.y);",
      "      bool w11IsThumb = (lp.y > 0.718 && lp.y < 0.82);",
      "      float w11NailV = (isToe > 0.5)",
      "        ? clamp((nGeo.z - 0.12) / 0.50, 0.0, 1.0)",
      "        : (w11IsThumb ? clamp((-nGeo.y + 0.18) / 0.68, 0.0, 1.0)",
      "                      : clamp((-nGeo.y - 0.44) / 0.50, 0.0, 1.0));",
      "      float w11LatCurve = (isToe > 0.5) ? clamp(abs(nGeo.x) / 0.78, 0.0, 1.0)",
      "        : clamp(mix(abs(nGeo.z) / 0.85, abs(nGeo.x) / 0.85, w11IsThumb ? 1.0 : 0.0), 0.0, 1.0);",
      "      float w11LatSulcus = smoothstep(0.55, 0.92, w11LatCurve) * smoothstep(0.12, 0.42, w11NailV);",
      "      float w11CutFold = clamp((0.97 - vAo) / 0.145, 0.0, 1.0) * (1.0 - smoothstep(0.10, 0.38, w11NailV));",
      "      float w11CutAO = clamp(w11CutFold * 0.92 + w11LatSulcus * 0.58 + clamp((0.97 - vAo) / 0.115, 0.0, 1.0) * (1.0 - w11LatSulcus) * 0.34, 0.0, 1.0);",
      "      float w11RidgeFreq = mix(2800.0, mix(1850.0, 1150.0, isToe), gerN);",
      "      float w11Ridge = 0.5 + 0.5 * sin((lp.y + lp.x) * w11RidgeFreq + nFine * 2.2);",
      "      float w11LunArc = 0.24 + 0.14 * (1.0 - pow(1.0 - clamp(1.0 - w11LatCurve, 0.0, 1.0), 1.65));",
      "      float w11Lunula = (1.0 - smoothstep(w11LunArc - 0.045, w11LunArc + 0.045, w11NailV)) * smoothstep(0.02, 0.10, w11NailV) * (1.0 - smoothstep(0.68, 0.95, w11LatCurve)) * (1.0 - 0.72 * gerN);",
      "      float w11TipCurve = 0.76 - 0.05 * w11LatCurve;",
      "      float w11FreeEdge = smoothstep(w11TipCurve - 0.04, w11TipCurve + 0.06, w11NailV);",
      "      float w11NailBed = exp(-pow((w11NailV - 0.46) / 0.28, 2.0)) * (0.72 + 0.28 * (1.0 - w11LatCurve));",
      "      vec3 w11BedY = mix(vec3(0.73, 0.48, 0.45), vec3(0.84, 0.63, 0.59), w11Ridge * 0.34 + nMid * 0.30 + w11NailBed * 0.22);",
      "      vec3 w11BedOldF = mix(vec3(0.61, 0.56, 0.49), vec3(0.74, 0.69, 0.61), w11Ridge * 0.58 + nMid * 0.26);",
      "      vec3 w11BedOldT = mix(vec3(0.48, 0.39, 0.25), vec3(0.65, 0.55, 0.37), w11Ridge * 0.45 + nMid * 0.30);",
      "      baseCol = mix(w11BedY, mix(w11BedOldF, w11BedOldT, isToe), gerN * (0.86 + 0.12 * isToe));",
      "      baseCol = mix(baseCol, vec3(0.92, 0.87, 0.81), w11Lunula * 0.64);",
      "      baseCol = mix(baseCol, mix(vec3(0.93, 0.89, 0.82), vec3(0.76, 0.71, 0.61), gerN), w11FreeEdge * 0.76);",
      "      baseCol = mix(baseCol, baseCol * vec3(0.86, 0.66, 0.62), w11CutAO * 0.56);",
      "      baseCol *= (1.0 - w11CutAO * 0.22);",
      "      n = normalize(n + vec3(cos((lp.y + lp.x) * w11RidgeFreq) * (0.014 + 0.048 * gerN) * uRelief, 0.0, 0.0));",
      "      rough = mix(0.20, mix(0.56, 0.64, isToe), gerN * 0.85) + w11FreeEdge * 0.14 + w11CutAO * 0.16;",
      "      sss = mix(0.54, mix(0.20, 0.10, isToe), gerN);",
      "      coat = mix(0.66, mix(0.15, 0.10, isToe), gerN); coatRough = mix(0.065, mix(0.26, 0.34, isToe), gerN); f0Scalar = 0.044;",
      "      sssTint = mix(vec3(0.95, 0.50, 0.44), mix(vec3(0.78, 0.68, 0.54), vec3(0.68, 0.54, 0.30), isToe), gerN);",
      "\n",
    ].join("\n");
    out = out.slice(0, idxN0) + nailOrgBlock + out.slice(idxN1);
  }

  // 2. Dual-lobe pre-integrated wrap SSS + epidermal micro-specular sheen on HumanSkin (41)
  //    and warm rosy vascular Fresnel tint on Lips (44) & thin periocular eyelid skin!
  const skinSssAnchor = "  if (mId == 41) {";
  const skinSssEndAnchor = "  vec3 f0 = mix(vec3(f0Scalar), baseCol, metallic);";
  const idxS0 = out.indexOf(skinSssAnchor);
  const idxS1 = out.indexOf(skinSssEndAnchor);
  if (idxS0 >= 0 && idxS1 > idxS0) {
    const dualSssBlock = [
      "  if (mId == 41 || mId == 44) {",
      "    float ndlRaw = dot(nGeoSafe, lKey), ndlMic = dot(n, lKey);",
      "    // Dual-lobe Penner-Jimenez pre-integrated RGB wrap SSS (tight dermal oxyhemoglobin + broad deep scatter)",
      "    vec3 wrapTight = vec3(",
      "      max(0.0, (ndlRaw + 0.48 * sss) / (1.0 + 0.48 * sss)),",
      "      max(0.0, (mix(ndlRaw, ndlMic, 0.42) + 0.24 * sss) / (1.0 + 0.24 * sss)),",
      "      max(0.0, (ndlMic + 0.06 * sss) / (1.0 + 0.06 * sss)));",
      "    vec3 wrapBroad = vec3(",
      "      max(0.0, (ndlRaw + 0.94 * sss) / (1.0 + 0.94 * sss)),",
      "      max(0.0, (mix(ndlRaw, ndlMic, 0.48) + 0.42 * sss) / (1.0 + 0.42 * sss)),",
      "      max(0.0, (ndlMic + 0.12 * sss) / (1.0 + 0.12 * sss)));",
      "    float termPeak = exp(-pow((ndlRaw - 0.04) / 0.36, 2.0)) * sss * (0.42 + 0.58 * shadow);",
      "    float penumBlood = 4.0 * shadow * (1.0 - shadow) * smoothstep(-0.10, 0.55, ndlRaw) * sss;",
      "    vec3 bandTight = max(vec3(0.0), wrapTight - vec3(ndlKey)) * (0.40 + 0.60 * shadow);",
      "    vec3 bandBroad = max(vec3(0.0), wrapBroad - vec3(ndlKey)) * (0.34 + 0.66 * shadow);",
      "    float fillWrap = max(0.0, (dot(nGeoSafe, lFill) + 0.58 * sss) / (1.0 + 0.58 * sss)) - ndlFill;",
      "    float rimWrap  = max(0.0, (dot(nGeoSafe, lRim)  + 0.54 * sss) / (1.0 + 0.54 * sss)) - ndlRim;",
      "    vec3 dermalTint = mix(vec3(1.00, 0.62, 0.52), sssTint, 0.45);",
      "    sssContrib = (bandTight * dermalTint * 0.62 + bandBroad * mix(vec3(1.0), sssTint, 0.58) * 0.54",
      "                + sssTint * (termPeak * 0.30 + penumBlood * 0.22 + backScatter * 0.70)) * keyIrr",
      "               + sssTint * max(0.0, fillWrap) * 0.40 * fillIrr",
      "               + sssTint * max(0.0, rimWrap) * 0.26 * rimIrr;",
      "  }\n\n",
    ].join("\n");
    out = out.slice(0, idxS0) + dualSssBlock + out.slice(idxS1);
  }

  const sheenAnchor = "  vec3 kDiff = (1.0 - fresIbl) * (1.0 - fresCoat * 0.40) * (1.0 - metallic);";
  if (out.includes(sheenAnchor)) {
    const rosySheenInject = [
      "  // Wave-8 Grazing micro-specular epidermal sheen & warm rosy vascular Fresnel on lips & thin eyelids",
      "  if (mId == 41 || mId == 44) {",
      "    float rosyMask = (mId == 44) ? 1.0 : 0.0;",
      "    if (mId == 41 && uHasCraniumSutures >= 1) {",
      "      vec3 hfR = lp - uHeadCenter;",
      "      float afxR = abs(hfR.x - 0.0042);",
      "      float faceR = smoothstep(-0.145, -0.105, hfR.y) * smoothstep(0.020, 0.062, hfR.z) * (1.0 - smoothstep(0.088, 0.118, afxR));",
      "      float lidR = exp(-pow((afxR - 0.031) / 0.017, 2.0)) * exp(-pow((hfR.y + 0.018) / 0.012, 2.0)) * faceR;",
      "      float lipR = exp(-pow(afxR / 0.024, 2.0)) * exp(-pow((hfR.y + 0.080) / 0.010, 2.0)) * smoothstep(0.066, 0.082, hfR.z) * faceR;",
      "      rosyMask = clamp(lidR * 0.78 + lipR * 0.96, 0.0, 1.0);",
      "    }",
      "    float microF = pow(1.0 - ndv, 3.8) * (0.42 + 0.58 * bakedAo) * skinSpecOcc;",
      "    vec3 microIrr = keyIrr * (0.28 + 0.72 * shadow) * 0.14 + fillIrr * (0.12 * fillVis) + rimIrr * 0.22;",
      "    sheenRim += vec3(0.98, 0.93, 0.89) * (microF * 0.26) * microIrr;",
      "    if (mId == 41) {",
      "      float w11SubGraz = pow(1.0 - ndv, 2.75) * smoothstep(0.04, 0.86, 1.0 - ndv) * (0.46 + 0.54 * bakedAo) * skinSpecOcc;",
      "      vec3 w11SubTint = mix(vec3(1.00, 0.44, 0.34), sssTint, 0.45) * (0.88 + 0.24 * nMacro);",
      "      sheenRim += w11SubTint * (w11SubGraz * 0.20) * (keyIrr * (0.26 + 0.74 * shadow) * 0.52 + fillIrr * (0.32 * fillVis) + rimIrr * 0.62);",
      "    }",
      "    if (rosyMask > 0.01) {",
      "      float rosyF = pow(1.0 - ndv, 3.0) * rosyMask * (0.45 + 0.55 * bakedAo);",
      "      sheenRim += vec3(1.00, 0.46, 0.44) * (rosyF * 0.34) * (keyIrr * (0.34 + 0.66 * shadow) * 0.36 + fillIrr * (0.26 * fillVis) + rimIrr * 0.44);",
      "    }",
      "  }\n\n",
    ].join("\n");
    out = out.replace(sheenAnchor, rosySheenInject + sheenAnchor);
  }

  // 3. Upgrade Hair Kajiya-Kay Anisotropic Dual-Highlight Sheen (shifted primary R + warm TRT + jittered strand breakup)
  const hairAnchor = "  if (mId >= 186 && mId <= 187) {";
  const hairEndAnchor = "  vec3 hdrCol = (kDiff * (directDiff + envDiff)";
  const idxH0 = out.indexOf(hairAnchor);
  const idxH1 = out.indexOf(hairEndAnchor);
  if (idxH0 >= 0 && idxH1 > idxH0) {
    const kkHairBlock = [
      "  if (mId >= 186 && mId <= 187) {",
      "    specKey *= 0.08; specFill *= 0.06; specRim *= 0.06; envSpec *= 0.16;",
      "    bool isGrayH = (mId >= 187);",
      "    vec3 tH = normalize(anisoT), hKey = normalize(lKey + v), hFill = normalize(lFill + v), hRim = normalize(lRim + v);",
      "    float strandShift = (nMid - 0.5) * 0.070 + (nFine - 0.5) * 0.032;",
      "    vec3 tR   = normalize(tH + n * (0.085 + strandShift));",
      "    vec3 tTRT = normalize(tH - n * (0.125 - strandShift * 0.65));",
      "    float sinR   = sqrt(max(0.0, 1.0 - dot(tR, hKey) * dot(tR, hKey)));",
      "    float sinTRT = sqrt(max(0.0, 1.0 - dot(tTRT, hKey) * dot(tTRT, hKey)));",
      "    float sinRf  = sqrt(max(0.0, 1.0 - dot(tR, hFill) * dot(tR, hFill)));",
      "    float sinTT  = sqrt(max(0.0, 1.0 - dot(tH, hRim) * dot(tH, hRim)));",
      "    float silkW  = pow(sinTRT, 16.0) * pow(1.0 - ndv, 1.6);",
      "    float lobeR   = min(0.28, pow(sinR, 68.0) * 0.28 + pow(sinR, 26.0) * 0.03);",
      "    float lobeTRT = pow(sinTRT, 24.0) * (isGrayH ? 0.18 : 0.38) + silkW * (isGrayH ? 0.03 : 0.06);",
      "    float lobeRf  = min(0.14, pow(sinRf, 42.0) * 0.16);",
      "    float lobeTT  = pow(sinTT, 18.0) * pow(1.0 - ndv, 1.80) * 0.34;",
      "    vec3 trtCol   = isGrayH ? vec3(0.84, 0.83, 0.80) : min(vec3(0.98), baseCol * vec3(1.98, 1.84, 1.56));",
      "    hairSpecExtra = (vec3(0.97, 0.98, 1.00) * lobeR + trtCol * lobeTRT) * keyIrr * (0.30 + 0.70 * shadow) * (0.38 + 0.62 * bakedAo)",
      "                  + vec3(0.92, 0.95, 1.00) * lobeRf * fillIrr * (0.68 * fillVis)",
      "                  + sssTint * lobeTT * rimIrr * (0.44 + 0.56 * bakedAo);",
      "  }\n\n",
    ].join("\n");
    out = out.slice(0, idxH0) + kkHairBlock + out.slice(idxH1);
  }
  return out;
}

function kickoffShadersAsync() {
  // Staggered launch: compile ONLY core PBR + backdrop + post first so low-power/integrated GPUs
  // never stall their driver compiler queue with 11 simultaneous programs!
  if (_shaderHandles) return;
  _shaderHandles = {
    prog: startProg(
      VS,
      state.fastGpuMode ? FS_LITE_PARITY : upgradeStudioPbrShader(FS),
      state.fastGpuMode ? "PBR_LITE_PARITY" : "PBR_PARITY"
    ),
    bgProg: startProg(QUAD_VS, upgradeDirectToneMapShader(BG_FS), "BG_ACES"),
    postProg: startProg(QUAD_VS, POST_ACES_FS, "POST_ACES"),
  };
}

const getMainLocs = (p) => ({
  uMvp: gl.getUniformLocation(p, "uMvp"),
  uModel: gl.getUniformLocation(p, "uModel"),
  uView: gl.getUniformLocation(p, "uView"),
  uLightVP: gl.getUniformLocation(p, "uLightVP"),
  uShadowMap: gl.getUniformLocation(p, "uShadowMap"),
  uUseShadow: gl.getUniformLocation(p, "uUseShadow"),
  uShadowTexel: gl.getUniformLocation(p, "uShadowTexel"),
  uShadowHalf: gl.getUniformLocation(p, "uShadowHalf"),
  uKeyDir: gl.getUniformLocation(p, "uKeyDir"),
  uLightPreset: gl.getUniformLocation(p, "uLightPreset"),
  uExposure: gl.getUniformLocation(p, "uExposure"),
  uHdrEncode: gl.getUniformLocation(p, "uHdrEncode"),
  uDirectOut: gl.getUniformLocation(p, "uDirectOut"),
  uJointMats: gl.getUniformLocation(p, "uJointMats"),
  uSpineMats: gl.getUniformLocation(p, "uSpineMats"),
  uSpineBounds: gl.getUniformLocation(p, "uSpineBounds"),
  uSpineZ: gl.getUniformLocation(p, "uSpineZ"),
  uUseSpineSpline: gl.getUniformLocation(p, "uUseSpineSpline"),
  uJointStress: gl.getUniformLocation(p, "uJointStress"),
  uShowHeatmap: gl.getUniformLocation(p, "uShowHeatmap"),
  uUseRig: gl.getUniformLocation(p, "uUseRig"),
  uCamPos: gl.getUniformLocation(p, "uCamPos"),
  uSexMorph: gl.getUniformLocation(p, "uSexMorph"),
  uAgeMorph: gl.getUniformLocation(p, "uAgeMorph"),
  uMode: gl.getUniformLocation(p, "uMode"),
  uSliceAxis: gl.getUniformLocation(p, "uSliceAxis"),
  uSliceVal: gl.getUniformLocation(p, "uSliceVal"),
  uSliceFlip: gl.getUniformLocation(p, "uSliceFlip"),
  uRelief: gl.getUniformLocation(p, "uRelief"),
  uPathoKind: gl.getUniformLocation(p, "uPathoKind"),
  uPathoSev: gl.getUniformLocation(p, "uPathoSev"),
  uPathoMask: gl.getUniformLocation(p, "uPathoMask"),
  uLesionCenter: gl.getUniformLocation(p, "uLesionCenter"),
  uHideToothPt: gl.getUniformLocation(p, "uHideToothPt"),
  uHasCraniumSutures: gl.getUniformLocation(p, "uHasCraniumSutures"),
  uHeadCenter: gl.getUniformLocation(p, "uHeadCenter"),
  uSkinPigment: gl.getUniformLocation(p, "uSkinPigment"),
  uSkinSurface: gl.getUniformLocation(p, "uSkinSurface"),
  uSkinFlags: gl.getUniformLocation(p, "uSkinFlags"),
  uDiseaseSkin: gl.getUniformLocation(p, "uDiseaseSkin"),
  uDiseaseFace: gl.getUniformLocation(p, "uDiseaseFace"),
  uIrisColor: gl.getUniformLocation(p, "uIrisColor"),
  uIrisParams: gl.getUniformLocation(p, "uIrisParams"),
  uPupilState: gl.getUniformLocation(p, "uPupilState"),
  uFaceMarks: gl.getUniformLocation(p, "uFaceMarks"),
  uHairColor: gl.getUniformLocation(p, "uHairColor"),
  uHairParams: gl.getUniformLocation(p, "uHairParams"),
});

async function waitForShadersReady() {
  if (_shadersReady) return;
  const waitWave = async (handles, waveLabel, pctBase, pctSpan) => {
    const list = Object.values(handles);
    if (parallelCompileExt) {
      const kComp = parallelCompileExt.COMPLETION_STATUS_KHR;
      while (true) {
        if (_contextLost || gl.isContextLost()) {
          throw new Error(`[${waveLabel}] WebGL2 context lost during GPU shader compile (Fast GPU Mode armed -- click Retry)`);
        }
        let ready = 0;
        for (const h of list) {
          if (gl.getProgramParameter(h.p, kComp)) ++ready;
        }
        if (ready >= list.length) break;
        setLoaderStep(3, "active", `${waveLabel} ${ready}/${list.length}`);
        updateLoaderProgress(
          pctBase + (ready / list.length) * pctSpan,
          `Compiling WebGL2 shaders (${waveLabel}: ${ready}/${list.length})...`,
          `Elapsed ${fmtDuration((performance.now() - loaderStartedAt) / 1000)}`,
          state.fastGpuMode ? "Fast GPU shader pipeline active (<50ms)..." : "Staggered non-blocking GPU shader compiler...",
          false
        );
        await nextFrame();
      }
    } else {
      setLoaderStep(3, "active", `Linking ${waveLabel}...`);
      await nextFrame();
    }
  };

  kickoffShadersAsync();
  // Wave 1: Core PBR + Backdrop + Post-FX
  await waitWave(_shaderHandles, state.fastGpuMode ? "Fast PBR" : "Core PBR", 94, 1.5);
  prog = finishProg(_shaderHandles.prog);
  bgProg = finishProg(_shaderHandles.bgProg);
  postProg = finishProg(_shaderHandles.postProg);
  await nextFrame();

  // Wave 2: Shadows, Floor, X-Ray & Post-FX Passes (small fast shaders, never stall Mesa NIR!)
  const wave2 = {
    xrayProg: startProg(VS, XRAY_FS, "XRAY"),
    shadowProg: startProg(SHADOW_VS, SHADOW_FS, "SHADOW"),
    floorProg: startProg(FLOOR_VS, upgradeDirectToneMapShader(FLOOR_FS), "FLOOR_ACES"),
    ssaoProg: startProg(QUAD_VS, SSAO_FS, "SSAO"),
    ssaoBlurProg: startProg(QUAD_VS, SSAO_BLUR_FS, "SSAO_BLUR"),
    bloomExtProg: startProg(QUAD_VS, BLOOM_EXTRACT_FS, "BLOOM_EXT"),
    bloomBlurProg: startProg(QUAD_VS, BLOOM_BLUR_FS, "BLOOM_BLUR"),
    xrayPostProg: startProg(QUAD_VS, XRAY_POST_FS, "XRAY_POST"),
  };
  await waitWave(wave2, "FX Passes", 95.5, 2.0);
  xrayProg = finishProg(wave2.xrayProg);
  shadowProg = finishProg(wave2.shadowProg);
  floorProg = finishProg(wave2.floorProg);
  ssaoProg = finishProg(wave2.ssaoProg);
  ssaoBlurProg = finishProg(wave2.ssaoBlurProg);
  bloomExtProg = finishProg(wave2.bloomExtProg);
  bloomBlurProg = finishProg(wave2.bloomBlurProg);
  xrayPostProg = finishProg(wave2.xrayPostProg);
  const fgBtn = document.getElementById("btn-fast-gpu");
  if (fgBtn) fgBtn.classList.toggle("active", state.fastGpuMode);

  loc = getMainLocs(prog);
  xLoc = getMainLocs(xrayProg);
  sLoc = {
    uLightVP: gl.getUniformLocation(shadowProg, "uLightVP"),
    uModel: gl.getUniformLocation(shadowProg, "uModel"),
    uJointMats: gl.getUniformLocation(shadowProg, "uJointMats"),
    uSpineMats: gl.getUniformLocation(shadowProg, "uSpineMats"),
    uSpineBounds: gl.getUniformLocation(shadowProg, "uSpineBounds"),
    uSpineZ: gl.getUniformLocation(shadowProg, "uSpineZ"),
    uUseRig: gl.getUniformLocation(shadowProg, "uUseRig"),
    uUseSpineSpline: gl.getUniformLocation(shadowProg, "uUseSpineSpline"),
    uSexMorph: gl.getUniformLocation(shadowProg, "uSexMorph"),
    uAgeMorph: gl.getUniformLocation(shadowProg, "uAgeMorph"),
    uPathoKind: gl.getUniformLocation(shadowProg, "uPathoKind"),
    uPathoSev: gl.getUniformLocation(shadowProg, "uPathoSev"),
    uPathoMask: gl.getUniformLocation(shadowProg, "uPathoMask"),
    uLesionCenter: gl.getUniformLocation(shadowProg, "uLesionCenter"),
    uHideToothPt: gl.getUniformLocation(shadowProg, "uHideToothPt"),
    uSliceAxis: gl.getUniformLocation(shadowProg, "uSliceAxis"),
    uSliceVal: gl.getUniformLocation(shadowProg, "uSliceVal"),
    uSliceFlip: gl.getUniformLocation(shadowProg, "uSliceFlip"),
  };
  bgLoc = {
    uLightPreset: gl.getUniformLocation(bgProg, "uLightPreset"),
    uExposure: gl.getUniformLocation(bgProg, "uExposure"),
    uHdrEncode: gl.getUniformLocation(bgProg, "uHdrEncode"),
    uDirectOut: gl.getUniformLocation(bgProg, "uDirectOut"),
  };
  flLoc = {
    uMvp: gl.getUniformLocation(floorProg, "uMvp"),
    uFloorY: gl.getUniformLocation(floorProg, "uFloorY"),
    uView: gl.getUniformLocation(floorProg, "uView"),
    uLightVP: gl.getUniformLocation(floorProg, "uLightVP"),
    uShadowMap: gl.getUniformLocation(floorProg, "uShadowMap"),
    uUseShadow: gl.getUniformLocation(floorProg, "uUseShadow"),
    uShadowTexel: gl.getUniformLocation(floorProg, "uShadowTexel"),
    uCamPos: gl.getUniformLocation(floorProg, "uCamPos"),
    uKeyDir: gl.getUniformLocation(floorProg, "uKeyDir"),
    uLightPreset: gl.getUniformLocation(floorProg, "uLightPreset"),
    uShowGrid: gl.getUniformLocation(floorProg, "uShowGrid"),
    uExposure: gl.getUniformLocation(floorProg, "uExposure"),
    uHdrEncode: gl.getUniformLocation(floorProg, "uHdrEncode"),
    uDirectOut: gl.getUniformLocation(floorProg, "uDirectOut"),
  };
  aoLoc = {
    uDepthTex: gl.getUniformLocation(ssaoProg, "uDepthTex"),
    uNormTex: gl.getUniformLocation(ssaoProg, "uNormTex"),
    uProj: gl.getUniformLocation(ssaoProg, "uProj"),
    uInvProj: gl.getUniformLocation(ssaoProg, "uInvProj"),
    uTexelSize: gl.getUniformLocation(ssaoProg, "uTexelSize"),
    uRadiusMicro: gl.getUniformLocation(ssaoProg, "uRadiusMicro"),
    uRadiusMacro: gl.getUniformLocation(ssaoProg, "uRadiusMacro"),
    uStrength: gl.getUniformLocation(ssaoProg, "uStrength"),
  };
  aoBLoc = {
    uAoTex: gl.getUniformLocation(ssaoBlurProg, "uAoTex"),
    uDir: gl.getUniformLocation(ssaoBlurProg, "uDir"),
  };
  bmExtLoc = {
    uColorTex: gl.getUniformLocation(bloomExtProg, "uColorTex"),
    uHdrDecode: gl.getUniformLocation(bloomExtProg, "uHdrDecode"),
  };
  bmBLoc = {
    uTex: gl.getUniformLocation(bloomBlurProg, "uTex"),
    uDir: gl.getUniformLocation(bloomBlurProg, "uDir"),
  };
  pLoc = {
    uColorTex: gl.getUniformLocation(postProg, "uColorTex"),
    uAoTex: gl.getUniformLocation(postProg, "uAoTex"),
    uBloomTex: gl.getUniformLocation(postProg, "uBloomTex"),
    uDepthTex: gl.getUniformLocation(postProg, "uDepthTex"),
    uInvRes: gl.getUniformLocation(postProg, "uInvRes"),
    uHdrDecode: gl.getUniformLocation(postProg, "uHdrDecode"),
    uUseSsao: gl.getUniformLocation(postProg, "uUseSsao"),
    uBloomStrength: gl.getUniformLocation(postProg, "uBloomStrength"),
    uLightPreset: gl.getUniformLocation(postProg, "uLightPreset"),
  };
  xpLoc = {
    uAccTex: gl.getUniformLocation(xrayPostProg, "uAccTex"),
    uInvRes: gl.getUniformLocation(xrayPostProg, "uInvRes"),
    uHdrDecode: gl.getUniformLocation(xrayPostProg, "uHdrDecode"),
    uExposure: gl.getUniformLocation(xrayPostProg, "uExposure"),
  };
  _shadersReady = true;
}

// Empty VAO for full-screen triangle passes + Studio Floor Quad VAO
const quadVao = gl.createVertexArray();
const floorVao = gl.createVertexArray();
{
  const F = 5.5;
  const verts = new Float32Array([-F, -F, F, -F, -F, F, F, -F, F, F, -F, F]);
  gl.bindVertexArray(floorVao);
  const vb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, vb);
  gl.bufferData(gl.ARRAY_BUFFER, verts, gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
  gl.bindVertexArray(null);
}

// Managed Offscreen Render Targets (Shadow Map + MRT HDR Scene + Half-Res SSAO + Quarter-Res Bloom)
const rts = {
  ready: false, w: 0, h: 0, shSize: 0,
  shFbo: null, shDepth: null,
  scFbo: null, scCol: null, scNorm: null, scDepth: null,
  aoFboA: null, aoTexA: null, aoFboB: null, aoTexB: null, aoW: 0, aoH: 0,
  bmFboA: null, bmTexA: null, bmFboB: null, bmTexB: null, bmW: 0, bmH: 0,
};
function makeTex2D(w, h, internalFmt, fmt, type, filter) {
  const t = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, t);
  gl.texImage2D(gl.TEXTURE_2D, 0, internalFmt, w, h, 0, fmt, type, null);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.bindTexture(gl.TEXTURE_2D, null);
  return t;
}
function rebuildRenderTargets(w, h, shSize) {
  if (rts.w === w && rts.h === h && rts.shSize === shSize && rts.ready) return;
  const delF = f => { if (f) gl.deleteFramebuffer(f); };
  const delT = t => { if (t) gl.deleteTexture(t); };
  [rts.shFbo, rts.scFbo, rts.aoFboA, rts.aoFboB, rts.bmFboA, rts.bmFboB].forEach(delF);
  [rts.shDepth, rts.scCol, rts.scNorm, rts.scDepth, rts.aoTexA, rts.aoTexB, rts.bmTexA, rts.bmTexB].forEach(delT);
  rts.ready = false;

  // 1. Shadow Map FBO (DEPTH_COMPONENT24)
  rts.shFbo = gl.createFramebuffer();
  rts.shDepth = makeTex2D(shSize, shSize, gl.DEPTH_COMPONENT24, gl.DEPTH_COMPONENT, gl.UNSIGNED_INT, gl.NEAREST);
  gl.bindFramebuffer(gl.FRAMEBUFFER, rts.shFbo);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, rts.shDepth, 0);
  gl.drawBuffers([gl.NONE]);
  gl.readBuffer(gl.NONE);
  const shOk = (gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE);

  // 2. MRT HDR Scene FBO (Color + View Normal + Depth24)
  rts.scFbo = gl.createFramebuffer();
  rts.scCol = makeTex2D(w, h, HDR_INTERNAL, gl.RGBA, HDR_TYPE, gl.LINEAR);
  rts.scNorm = makeTex2D(w, h, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, gl.NEAREST);
  rts.scDepth = makeTex2D(w, h, gl.DEPTH_COMPONENT24, gl.DEPTH_COMPONENT, gl.UNSIGNED_INT, gl.NEAREST);
  gl.bindFramebuffer(gl.FRAMEBUFFER, rts.scFbo);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, rts.scCol, 0);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, rts.scNorm, 0);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, rts.scDepth, 0);
  gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
  const scOk = (gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE);

  // 3. Half-Res SSAO Ping-Pong FBOs
  const aoW = Math.max(1, w >> 1), aoH = Math.max(1, h >> 1);
  rts.aoW = aoW; rts.aoH = aoH;
  rts.aoFboA = gl.createFramebuffer();
  rts.aoTexA = makeTex2D(aoW, aoH, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, gl.LINEAR);
  gl.bindFramebuffer(gl.FRAMEBUFFER, rts.aoFboA);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, rts.aoTexA, 0);
  const aoAOk = (gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE);

  rts.aoFboB = gl.createFramebuffer();
  rts.aoTexB = makeTex2D(aoW, aoH, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, gl.LINEAR);
  gl.bindFramebuffer(gl.FRAMEBUFFER, rts.aoFboB);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, rts.aoTexB, 0);
  const aoBOk = (gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE);

  // 4. Quarter-Res Optical Bloom Ping-Pong FBOs
  const bmW = Math.max(1, w >> 2), bmH = Math.max(1, h >> 2);
  rts.bmW = bmW; rts.bmH = bmH;
  rts.bmFboA = gl.createFramebuffer();
  rts.bmTexA = makeTex2D(bmW, bmH, HDR_INTERNAL, gl.RGBA, HDR_TYPE, gl.LINEAR);
  gl.bindFramebuffer(gl.FRAMEBUFFER, rts.bmFboA);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, rts.bmTexA, 0);
  const bmAOk = (gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE);

  rts.bmFboB = gl.createFramebuffer();
  rts.bmTexB = makeTex2D(bmW, bmH, HDR_INTERNAL, gl.RGBA, HDR_TYPE, gl.LINEAR);
  gl.bindFramebuffer(gl.FRAMEBUFFER, rts.bmFboB);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, rts.bmTexB, 0);
  const bmBOk = (gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE);

  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  rts.w = w; rts.h = h; rts.shSize = shSize;
  rts.ready = shOk && scOk && aoAOk && aoBOk && bmAOk && bmBOk;
}

// Math helpers (column-major 4x4)
function mat4Id() { return new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]); }
function mat4Mul(a, b) {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; ++c) for (let r = 0; r < 4; ++r)
    o[c*4+r] = a[r]*b[c*4] + a[4+r]*b[c*4+1] + a[8+r]*b[c*4+2] + a[12+r]*b[c*4+3];
  return o;
}
function mat4Trans(x, y, z) { return new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, x,y,z,1]); }
function mat4ScaleTrans(s, tx, ty, tz) { return new Float32Array([s,0,0,0, 0,s,0,0, 0,0,s,0, tx,ty,tz,1]); }
function mat4EulerXYZ(rxDeg, ryDeg, rzDeg) {
  const x = rxDeg * DEG2RAD, y = ryDeg * DEG2RAD, z = rzDeg * DEG2RAD;
  const cx = Math.cos(x), sx = Math.sin(x), cy = Math.cos(y), sy = Math.sin(y), cz = Math.cos(z), sz = Math.sin(z);
  // R = Rz * Ry * Rx
  return new Float32Array([
    cy*cz, cy*sz, -sy, 0,
    sx*sy*cz - cx*sz, sx*sy*sz + cx*cz, sx*cy, 0,
    cx*sy*cz + sx*sz, cx*sy*sz - sx*cz, cx*cy, 0,
    0, 0, 0, 1,
  ]);
}
function mat4Persp(fovy, aspect, near, far) {
  const f = 1.0 / Math.tan(fovy * 0.5), nf = 1.0 / (near - far);
  return new Float32Array([f/aspect,0,0,0, 0,f,0,0, 0,0,(far+near)*nf,-1, 0,0,2*far*near*nf,0]);
}
function mat4Ortho(halfH, aspect, near, far) {
  const halfW = halfH * aspect, nf = 1.0 / (near - far);
  return new Float32Array([1/halfW,0,0,0, 0,1/halfH,0,0, 0,0,2*nf,0, 0,0,(far+near)*nf,1]);
}
function mat4LookAt(eye, ctr, up) {
  const zx = eye[0]-ctr[0], zy = eye[1]-ctr[1], zz = eye[2]-ctr[2];
  let l = Math.hypot(zx, zy, zz) || 1;
  const z0 = zx/l, z1 = zy/l, z2 = zz/l;
  let xx = up[1]*z2 - up[2]*z1, xy = up[2]*z0 - up[0]*z2, xz = up[0]*z1 - up[1]*z0;
  l = Math.hypot(xx, xy, xz) || 1;
  const x0 = xx/l, x1 = xy/l, x2 = xz/l;
  const y0 = z1*x2 - z2*x1, y1 = z2*x0 - z0*x2, y2 = z0*x1 - z1*x0;
  return new Float32Array([
    x0,y0,z0,0, x1,y1,z1,0, x2,y2,z2,0,
    -(x0*eye[0]+x1*eye[1]+x2*eye[2]), -(y0*eye[0]+y1*eye[1]+y2*eye[2]), -(z0*eye[0]+z1*eye[1]+z2*eye[2]), 1,
  ]);
}
function mat4Invert(m) {
  const o = new Float32Array(16);
  const a00=m[0],a01=m[1],a02=m[2],a03=m[3], a10=m[4],a11=m[5],a12=m[6],a13=m[7];
  const a20=m[8],a21=m[9],a22=m[10],a23=m[11], a30=m[12],a31=m[13],a32=m[14],a33=m[15];
  const b00=a00*a11-a01*a10, b01=a00*a12-a02*a10, b02=a00*a13-a03*a10, b03=a01*a12-a02*a11;
  const b04=a01*a13-a03*a11, b05=a02*a13-a03*a12, b06=a20*a31-a21*a30, b07=a20*a32-a22*a30;
  const b08=a20*a33-a23*a30, b09=a21*a32-a22*a31, b10=a21*a33-a23*a31, b11=a22*a33-a23*a32;
  let det = b00*b11 - b01*b10 + b02*b09 + b03*b08 - b04*b07 + b05*b06;
  if (Math.abs(det) < 1e-12) return mat4Id();
  det = 1.0 / det;
  o[0]=(a11*b11-a12*b10+a13*b09)*det; o[1]=(a02*b10-a01*b11-a03*b09)*det;
  o[2]=(a31*b05-a32*b04+a33*b03)*det; o[3]=(a22*b04-a21*b05-a23*b03)*det;
  o[4]=(a12*b08-a10*b11-a13*b07)*det; o[5]=(a00*b11-a02*b08+a03*b07)*det;
  o[6]=(a32*b02-a30*b05-a33*b01)*det; o[7]=(a20*b05-a22*b02+a23*b01)*det;
  o[8]=(a10*b10-a11*b08+a13*b06)*det; o[9]=(a01*b08-a00*b10-a03*b06)*det;
  o[10]=(a30*b04-a31*b02+a33*b00)*det; o[11]=(a21*b02-a20*b04-a23*b00)*det;
  o[12]=(a11*b07-a10*b09-a12*b06)*det; o[13]=(a00*b09-a01*b07+a02*b06)*det;
  o[14]=(a31*b01-a30*b03-a32*b00)*det; o[15]=(a20*b03-a21*b01+a22*b00)*det;
  return o;
}
function transformPt(m, p) {
  return [
    m[0]*p[0] + m[4]*p[1] + m[8]*p[2] + m[12],
    m[1]*p[0] + m[5]*p[1] + m[9]*p[2] + m[13],
    m[2]*p[0] + m[6]*p[1] + m[10]*p[2] + m[14],
  ];
}
function projectPt(mvp, p, w, h) {
  const x = mvp[0]*p[0] + mvp[4]*p[1] + mvp[8]*p[2] + mvp[12];
  const y = mvp[1]*p[0] + mvp[5]*p[1] + mvp[9]*p[2] + mvp[13];
  const z = mvp[2]*p[0] + mvp[6]*p[1] + mvp[10]*p[2] + mvp[14];
  const cw = mvp[3]*p[0] + mvp[7]*p[1] + mvp[11]*p[2] + mvp[15];
  if (cw <= 1e-5) return null;
  return [(x / cw * 0.5 + 0.5) * w, (1.0 - (y / cw * 0.5 + 0.5)) * h, z / cw];
}

function readU16Slice(buf, byteOff, count) {
  if ((byteOff & 1) === 0) return new Uint16Array(buf, byteOff, count);
  return new Uint16Array(buf.slice(byteOff, byteOff + count * 2));
}
function unpackPos(qpos, bmin, bmax, nv) {
  const sx = bmax[0]-bmin[0], sy = bmax[1]-bmin[1], sz = bmax[2]-bmin[2];
  const out = new Float32Array(nv * 3);
  for (let i = 0; i < nv; ++i) {
    out[i*3+0] = bmin[0] + (qpos[i*3+0] / 65535.0) * sx;
    out[i*3+1] = bmin[1] + (qpos[i*3+1] / 65535.0) * sy;
    out[i*3+2] = bmin[2] + (qpos[i*3+2] / 65535.0) * sz;
  }
  return out;
}
function unpackNorm(qn, nv) {
  const out = new Float32Array(nv * 3);
  for (let i = 0; i < nv * 3; ++i) out[i] = qn[i] / 127.0;
  return out;
}

function decodeGpuMesh(rec) {
  if (state.meshCache.has(rec.key)) return state.meshCache.get(rec.key);
  const binName = rec.bin_file || (state.meshIndex && state.meshIndex.binary_file) || "osteology_full.bin";
  const dv = state.meshBins.get(binName) || state.meshBin;
  if (!dv) throw new Error(`Mesh bundle ${binName} is not loaded yet.`);
  const nv = rec.num_verts, ni = rec.num_indices;
  const isV3 = (state.meshIndex.format_version || 2) >= 3;
  const isV4 = (state.meshIndex.format_version || 2) >= 4;
  let off = rec.byte_offset;

  const qposF = readU16Slice(dv, off, nv * 3); off += nv * 6;
  const qnormF = new Int8Array(dv, off, nv * 3); off += nv * 3;
  const posF = unpackPos(qposF, rec.bmin_f, rec.bmax_f, nv);
  const normF = unpackNorm(qnormF, nv);

  let posM = posF, normM = normF, posAge = posF;
  if (rec.morphable) {
    const qposM = readU16Slice(dv, off, nv * 3); off += nv * 6;
    const qnormM = new Int8Array(dv, off, nv * 3); off += nv * 3;
    const qposA = readU16Slice(dv, off, nv * 3); off += nv * 6;
    posM = unpackPos(qposM, rec.bmin_m, rec.bmax_m, nv);
    normM = unpackNorm(qnormM, nv);
    posAge = unpackPos(qposA, rec.bmin_age, rec.bmax_age, nv);
  }

  const qmat = new Uint8Array(dv, off, nv); off += nv;
  const qao = new Uint8Array(dv, off, nv); off += nv;
  let qjid = null, qfiber = null;
  if (isV3) { qjid = new Uint8Array(dv, off, nv); off += nv; }
  if (isV4) { qfiber = new Int8Array(dv, off, nv * 2); off += nv * 2; }
  off = (off + 3) & ~3;
  const idxs = new Uint32Array(dv, off, ni);

  const mat = new Float32Array(nv), ao = new Float32Array(nv), jid = new Float32Array(nv);
  for (let i = 0; i < nv; ++i) {
    mat[i] = qmat[i]; ao[i] = qao[i] / 255.0; jid[i] = qjid ? qjid[i] : 0.0;
  }
  const fibBytes = qfiber ? qfiber : (() => {
    const a = new Int8Array(nv * 2);
    for (let i = 0; i < nv; ++i) a[i * 2 + 1] = 127;
    return a;
  })();

  const vao = gl.createVertexArray();
  gl.bindVertexArray(vao);
  const up = (idx, arr, sz) => {
    const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b);
    gl.bufferData(gl.ARRAY_BUFFER, arr, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(idx); gl.vertexAttribPointer(idx, sz, gl.FLOAT, false, 0, 0);
  };
  up(0, posF, 3); up(1, normF, 3); up(2, posM, 3); up(3, normM, 3); up(4, posAge, 3);
  up(5, mat, 1); up(6, ao, 1); up(7, jid, 1);
  {
    const bf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, bf);
    gl.bufferData(gl.ARRAY_BUFFER, fibBytes, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(8); gl.vertexAttribPointer(8, 2, gl.BYTE, true, 0, 0);
  }
  const ibo = gl.createBuffer(); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idxs, gl.STATIC_DRAW);
  gl.bindVertexArray(null);

  const sxf = rec.bmax_f[0]-rec.bmin_f[0], syf = rec.bmax_f[1]-rec.bmin_f[1], szf = rec.bmax_f[2]-rec.bmin_f[2];
  const sxm = rec.bmax_m[0]-rec.bmin_m[0], sym = rec.bmax_m[1]-rec.bmin_m[1], szm = rec.bmax_m[2]-rec.bmin_m[2];
  const maxDim = Math.max(sxf, syf, szf, sxm, sym, szm, 1e-4);
  // Sample lightweight per-joint anatomical contact envelope (min/max Y & Z per joint in rest pose)
  // so every pose & live walking stride automatically pins flush to the physical floor Y == 0!
  const contactPts = [];
  if (rec.rigged && rec.key === "FullSkeleton206") {
    const minY = new Float32Array(NUM_JOINTS).fill(1e9);
    const minP = Array.from({ length: NUM_JOINTS }, () => null);
    const antZ = new Float32Array(NUM_JOINTS).fill(-1e9);
    const antP = Array.from({ length: NUM_JOINTS }, () => null);
    const postZ = new Float32Array(NUM_JOINTS).fill(1e9);
    const postP = Array.from({ length: NUM_JOINTS }, () => null);
    for (let i = 0; i < nv; i += 4) {
      const j = Math.round(jid[i]);
      const x = posF[i*3], y = posF[i*3+1], z = posF[i*3+2];
      if (y < minY[j]) { minY[j] = y; minP[j] = i; }
      if (z > antZ[j]) { antZ[j] = z; antP[j] = i; }
      if (z < postZ[j]) { postZ[j] = z; postP[j] = i; }
    }
    for (let j = 0; j < NUM_JOINTS; ++j) {
      for (const vi of [minP[j], antP[j], postP[j]]) {
        if (vi !== null) contactPts.push({ j, vi });
      }
    }
  }

  const parts = Array.isArray(rec.parts)
    ? rec.parts.map(p => ({ name: p[0], vStart: p[1], vCount: p[2], iStart: p[3], iCount: p[4] }))
    : [{ name: rec.key, vStart: 0, vCount: nv, iStart: 0, iCount: ni }];

  // Compute exact Female/Male cranial vault center directly from the "Head" part for anatomical 3D sutures!
  let hasHeadPart = false;
  let headCtrF = [0, 0, 0], headCtrM = [0, 0, 0];
  const headPt = parts.find(p => p.name === "Head");
  if (headPt && headPt.vCount > 0) {
    hasHeadPart = true;
    const calcC = (arr) => {
      let mnx=1e9,mny=1e9,mnz=1e9, mxx=-1e9,mxy=-1e9,mxz=-1e9;
      for (let i = headPt.vStart; i < headPt.vStart + headPt.vCount; ++i) {
        const x = arr[i*3], y = arr[i*3+1], z = arr[i*3+2];
        if (x < mnx) mnx = x; if (x > mxx) mxx = x;
        if (y < mny) mny = y; if (y > mxy) mxy = y;
        if (z < mnz) mnz = z; if (z > mxz) mxz = z;
      }
      return [0.5*(mnx+mxx), 0.5*(mny+mxy), 0.5*(mnz+mxz)];
    };
    headCtrF = calcC(posF);
    headCtrM = calcC(posM);
  }

  const obj = {
    vao, numIndices: ni, numVerts: nv, posF, posM, posAge, jid, idxs, contactPts, parts,
    hasHeadPart, headCtrF, headCtrM,
    morphable: rec.morphable, rigged: !!rec.rigged, rig: rec.rig || null, source: rec.source, key: rec.key,
    bminF: rec.bmin_f, bmaxF: rec.bmax_f, bminM: rec.bmin_m, bmaxM: rec.bmax_m,
    center: [
      0.25*(rec.bmin_f[0]+rec.bmax_f[0]+rec.bmin_m[0]+rec.bmax_m[0]),
      0.25*(rec.bmin_f[1]+rec.bmax_f[1]+rec.bmin_m[1]+rec.bmax_m[1]),
      0.25*(rec.bmin_f[2]+rec.bmax_f[2]+rec.bmin_m[2]+rec.bmax_m[2]),
    ],
    sizeMmF: [sxf*1000, syf*1000, szf*1000],
    sizeMmM: [sxm*1000, sym*1000, szm*1000],
    normScale: 1.62 / maxDim,
  };
  state.meshCache.set(rec.key, obj);
  return obj;
}

