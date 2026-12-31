// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Shadow-depth pass and main Studio PBR geometry shaders (vertex + 6-part modular fragment shader).
 */
#include "render/studio_pbr/studio_pbr_internal.h"

namespace bs::render::detail {

namespace {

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

constexpr const char* kBoneFs =
#include "render/studio_pbr/glsl_pbr_lighting.inl"
#include "render/studio_pbr/glsl_pbr_materials_cns_hair_gear.inl"
#include "render/studio_pbr/glsl_pbr_materials_organs.inl"
#include "render/studio_pbr/glsl_pbr_materials_skin_eye.inl"
#include "render/studio_pbr/glsl_pbr_materials_musculoskeletal.inl"
#include "render/studio_pbr/glsl_pbr_compose.inl"
;

constexpr const char* kExteriorBoneFs =
#include "render/studio_pbr/glsl_pbr_lighting.inl"
#include "render/studio_pbr/glsl_pbr_materials_exterior_fast.inl"
#include "render/studio_pbr/glsl_pbr_materials_skin_eye.inl"
R"GLSL(  } else {
    // Teeth enamel / cortical bone fallback for exterior human rendering
    float nBone = fbm3(vRestPos * 64.0);
    baseCol = mix(vec3(0.84, 0.80, 0.72), vec3(0.94, 0.91, 0.85), nBone);
    rough = 0.24; sss = 0.36; coat = 0.42; coatRough = 0.14; f0Scalar = 0.048;
  }
  float isCostalCart = 0.0;
  float isMuscleMat  = 0.0;
  float isAdiposeMat = 0.0;
  float isSkinMat    = (vMat > 40.5 && vMat < 41.5) ? 1.0 : 0.0;
  float isTendonLike = 0.0;
  float aoStrengthMat = (isSkinMat > 0.5) ? 0.44 : 0.34;
  vec3 boneAoTint = vec3(0.58, 0.40, 0.24);
)GLSL"
#include "render/studio_pbr/glsl_pbr_compose.inl"
;

}  // namespace

const char* shadow_vs_source() noexcept { return kShadowVs; }
const char* shadow_fs_source() noexcept { return kShadowFs; }
const char* bone_vs_source() noexcept { return kBoneVs; }
const char* bone_fs_source() noexcept { return kBoneFs; }
const char* exterior_bone_fs_source() noexcept { return kExteriorBoneFs; }

}  // namespace bs::render::detail
