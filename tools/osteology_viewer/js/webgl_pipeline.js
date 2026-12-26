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
    throw new Error(`[${h.label || "shader"}] WebGL2 context lost during GPU shader compile (Fast GPU Mode armed — click Retry)`);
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

function kickoffShadersAsync() {
  // Staggered launch: compile ONLY core PBR + backdrop + post first so low-power/integrated GPUs
  // never stall their driver compiler queue with 11 simultaneous programs!
  if (_shaderHandles) return;
  _shaderHandles = {
    prog: startProg(VS, state.fastGpuMode ? FS_LITE : FS, state.fastGpuMode ? "PBR_LITE" : "PBR"),
    bgProg: startProg(QUAD_VS, BG_FS, "BG"),
    postProg: startProg(QUAD_VS, POST_FS, "POST"),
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
          throw new Error(`[${waveLabel}] WebGL2 context lost during GPU shader compile (Fast GPU Mode armed — click Retry)`);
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
    floorProg: startProg(FLOOR_VS, FLOOR_FS, "FLOOR"),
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

