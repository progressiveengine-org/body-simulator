// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Hardware-Accelerated OpenGL ES 3.2 GPU Compute Path Tracer over Headless EGL 1.5.
 *
 * Traces `PtScene`'s exact SAH BVH (triangles + native cylindrical hair curves) in chunked
 * Intel-TDR-safe compute batches, caches `ProceduralSkinMapPack` textures across frames,
 * and hands linear HDR AOVs to shared `finalize_pathtraced_aovs(...)` (A-Trous + AgX).
 */
#include "render/pathtracer/pt_gpu_compute.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#if defined(BS_HAS_EGL_GLES3) && (BS_HAS_EGL_GLES3 == 1)
#include "render/biofluid_optics.h"
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl32.h>
#endif

namespace bs::render {

#if defined(BS_HAS_EGL_GLES3) && (BS_HAS_EGL_GLES3 == 1)

namespace {

constexpr float kPi = 3.14159265358979323846f;
#ifndef EGL_PLATFORM_DEVICE_EXT
#define EGL_PLATFORM_DEVICE_EXT 0x313F
#endif
#ifndef EGL_PLATFORM_SURFACELESS_MESA
#define EGL_PLATFORM_SURFACELESS_MESA 0x31DD
#endif

static_assert(sizeof(PtBvhNode) == 32u && offsetof(PtBvhNode, left_first) == 12u && offsetof(PtBvhNode, tri_count) == 28u);

struct alignas(16) GpuTri {
  float p0[3], u0, p1[3], v0, p2[3], u1, n0[3], v1, n1[3], u2, n2[3], v2, fn[3], ao0, f0[3], ao1, ao2;
  uint32_t mat_id;
  float pad0, pad1;
};
struct alignas(16) GpuHairSeg { float p0[3], r0, p1[3], r1, ao0, ao1; uint32_t mat_id; float pad0; };
struct alignas(16) GpuAov { float rad_hit[4], spec_prot[4], alb_det[4], nrm_dep[4]; };
struct alignas(16) GpuUniforms {
  float cam_eye_fov[4], cam_fwd_focus[4], cam_right_halfw[4], cam_up_halfh[4], cam_lens_floor[4];
  int32_t dims_bounces[4];
  uint32_t flags_seed[4];
  float skin_pigment[4], skin_surface[4], skin_flags[4], face_iris_color[4], face_iris_params[4], face_pupil_state[4];
  float hair_color[4], hair_params[4], cloth_color0[4], cloth_color1[4], cloth_color2[4], cloth_color3[4], cloth_pattern[4], tex_info[4];
};
static_assert(sizeof(GpuTri) == 144u && sizeof(GpuHairSeg) == 48u && sizeof(GpuAov) == 64u && sizeof(GpuUniforms) == 336u);

struct Vec3f { float x = 0.0f, y = 0.0f, z = 0.0f; };
inline Vec3f vsub(Vec3f a, Vec3f b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3f vcross(Vec3f a, Vec3f b) noexcept { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline float vlen(Vec3f a) noexcept { return std::sqrt(std::max(0.0f, a.x * a.x + a.y * a.y + a.z * a.z)); }
inline Vec3f vnorm(Vec3f a, Vec3f fb = {0.0f, 1.0f, 0.0f}) noexcept {
  const float l = vlen(a); return (l > 1e-8f) ? Vec3f{a.x / l, a.y / l, a.z / l} : fb;
}
bool is_sw_renderer(std::string_view r) {
  std::string low; low.reserve(r.size());
  for (char c : r) low.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  return low.find("llvmpipe") != std::string::npos || low.find("softpipe") != std::string::npos ||
         low.find("swrast") != std::string::npos || low.find("swiftshader") != std::string::npos || low.find("lavapipe") != std::string::npos;
}
uint64_t quick_bytes_fp(const std::vector<uint8_t>& buf) noexcept {
  uint64_t h = static_cast<uint64_t>(buf.size()) * 1469598103934665603ULL;
  if (!buf.empty()) {
    const size_t n = buf.size(), idx[4] = {0u, n / 3u, (2u * n) / 3u, n - 1u};
    for (size_t k : idx) h = (h ^ static_cast<uint64_t>(buf[k])) * 1099511628211ULL;
  }
  return h;
}

// ---------------------------------------------------------------------------
// GLSL ES 3.20 Compute Path Tracer Shader (6 modular chunks)
// ---------------------------------------------------------------------------
constexpr const char* kGlslPart0 = R"GLSL(#version 320 es
precision highp float;
precision highp int;
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

struct GpuBvhNode { float bmin_x, bmin_y, bmin_z; uint left_first; float bmax_x, bmax_y, bmax_z; uint tri_count; };
struct GpuTri { vec4 p0_u0, p1_v0, p2_u1, n0_v1, n1_u2, n2_v2, fn_ao0, f0_ao1; float ao2; uint mat_id; float pad0, pad1; };
struct GpuHairSeg { vec4 p0_r0, p1_r1; float ao0, ao1; uint mat_id; float pad0; };
struct GpuAov { vec4 rad_hit, spec_prot, alb_det, nrm_dep; };

layout(std430, binding = 0) readonly buffer BvhBuf { GpuBvhNode bvhNodes[]; };
layout(std430, binding = 1) readonly buffer TriIdxBuf { uint triIndices[]; };
layout(std430, binding = 2) readonly buffer TriBuf { GpuTri tris[]; };
layout(std430, binding = 3) readonly buffer HairBuf { GpuHairSeg hairSegs[]; };
layout(std430, binding = 4) buffer AovBuf { GpuAov aovBuf[]; };
layout(std430, binding = 5) buffer StatsBuf { uint gTotalRays; };
layout(std140, binding = 0) uniform PtUniforms {
  vec4 uCamEyeFov, uCamFwdFocus, uCamRightHalfW, uCamUpHalfH, uCamLensFloor;
  ivec4 uDimsBounces; uvec4 uFlagsSeed;
  vec4 uSkinPigment, uSkinSurface, uSkinFlags, uFaceIrisColor, uFaceIrisParams, uFacePupilState;
  vec4 uHairColor, uHairParams, uClothColor0, uClothColor1, uClothColor2, uClothColor3, uClothPattern, uTexInfo;
};
uniform int uSampleStart; uniform int uSampleCount; uniform int uPassReset;
uniform ivec2 uTileOrigin; uniform ivec2 uTileEnd;
layout(binding = 0) uniform highp sampler2D uFaceChromo;
layout(binding = 1) uniform highp sampler2D uFaceMicro;
layout(binding = 2) uniform highp sampler2D uEyeMap;
layout(binding = 3) uniform highp sampler2D uFacePheo;

const float kPi = 3.14159265359, kInvPi = 0.31830988618, kTwoPi = 6.28318530718;
const uint kHairSegFlag = 0x80000000u;
shared uint wgRays;

uint pcg_next(inout uint s) { s = s * 747796405u + 2891336453u; uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u; return (w >> 22u) ^ w; }
float rng_f(inout uint s) { return min(0.9999999, float(pcg_next(s) >> 8u) * (1.0 / 16777216.0)); }
vec3 safe_norm(vec3 v) { float l2 = dot(v, v); return (l2 > 1e-16) ? (v * inversesqrt(l2)) : vec3(0.0, 1.0, 0.0); }
float luma3(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }
float clamp01(float v) { return clamp(v, 0.0, 1.0); }
float sq(float x) { return x * x; }
float ss01(float e0, float e1, float x) { float d = e1 - e0, t = (abs(d) < 1e-6) ? ((x >= e1) ? 1.0 : 0.0) : clamp01((x - e0) / d); return t * t * (3.0 - 2.0 * t); }
float schlick(float c, float f0) { float m = clamp01(1.0 - c), m2 = m * m; return f0 + (1.0 - f0) * (m2 * m2 * m); }
void build_onb(vec3 n, out vec3 t, out vec3 b) {
  float s = (n.z >= 0.0) ? 1.0 : -1.0, a = -1.0 / (s + n.z), bb = n.x * n.y * a;
  t = vec3(1.0 + s * n.x * n.x * a, s * bb, -s * n.x); b = vec3(bb, s + n.y * n.y * a, -n.y);
}
vec3 sample_cosine_hemi(vec3 n, float u1, float u2) {
  float r = sqrt(max(0.0, u1)), phi = kTwoPi * u2; vec3 t, b; build_onb(n, t, b);
  return safe_norm(t * (r * cos(phi)) + b * (r * sin(phi)) + n * sqrt(max(0.0, 1.0 - u1)));
}
vec3 sample_ggx_vndf(vec3 n, vec3 wo, float rough, float u1, float u2) {
  float a = max(0.0015, rough * rough); vec3 t, b; build_onb(n, t, b);
  vec3 vh = safe_norm(vec3(a * dot(wo, t), a * dot(wo, b), max(1e-4, dot(wo, n))));
  float lsq = vh.x * vh.x + vh.y * vh.y;
  vec3 t1 = (lsq > 1e-8) ? (vec3(-vh.y, vh.x, 0.0) * inversesqrt(lsq)) : vec3(1, 0, 0), t2 = cross(vh, t1);
  float r = sqrt(clamp01(u1)), phi = kTwoPi * u2, p1 = r * cos(phi), s = 0.5 * (1.0 + vh.z);
  float p2 = (1.0 - s) * sqrt(max(0.0, 1.0 - p1 * p1)) + s * (r * sin(phi));
  vec3 nh = t1 * p1 + t2 * p2 + vh * sqrt(max(0.0, 1.0 - p1 * p1 - p2 * p2));
  vec3 ne = safe_norm(vec3(a * nh.x, a * nh.y, max(0.0, nh.z)));
  return safe_norm(t * ne.x + b * ne.y + n * ne.z);
}
vec3 sample_hg(vec3 d_in, float g, float u1, float u2) {
  float cth = clamp((abs(g) < 1e-3) ? (1.0 - 2.0 * u1) : ((1.0 + g * g - sq((1.0 - g * g) / (1.0 - g + 2.0 * g * u1))) / (2.0 * g)), -1.0, 1.0);
  float sth = sqrt(max(0.0, 1.0 - cth * cth)), phi = kTwoPi * u2; vec3 t, b; build_onb(d_in, t, b);
  return safe_norm(t * (sth * cos(phi)) + b * (sth * sin(phi)) + d_in * cth);
}
float ggx_d(float ndh, float a) { float a2 = a * a, d = ndh * ndh * (a2 - 1.0) + 1.0; return a2 / max(1e-7, kPi * d * d); }
float smith_g(float ndv, float ndl, float a) { float a2 = a * a; return 0.5 / max(1e-6, ndl * sqrt(a2 + (1.0 - a2) * ndv * ndv) + ndv * sqrt(a2 + (1.0 - a2) * ndl * ndl)); }
float smith_g1(float ndv, float a) { float ndv2 = max(1e-6, ndv * ndv); return 2.0 / (1.0 + sqrt(1.0 + a * a * (1.0 - ndv2) / ndv2)); }
float ggx_ms_gain(float ndv, float rough, float f0) {
  float r = clamp01(rough), om = 1.0 - clamp01(ndv);
  return 1.0 + f0 * ((1.0 / clamp(1.0 - r * r * (0.28 + 0.32 * om * om) * (1.0 - 0.35 * r), 0.52, 1.0)) - 1.0);
}
float charlie_d(float ndh, float rough) { float ir = 1.0 / max(0.08, rough); return (2.0 + ir) * pow(max(1e-6, 1.0 - ndh * ndh), ir * 0.5) / kTwoPi; }
float hash31(vec3 p) { return fract(sin(dot(p, vec3(127.1, 311.7, 74.7))) * 43758.5453); }
float vnoise3(vec3 p) {
  vec3 i = floor(p), f = p - i; f = f * f * (3.0 - 2.0 * f);
  return mix(mix(mix(hash31(i), hash31(i + vec3(1, 0, 0)), f.x), mix(hash31(i + vec3(0, 1, 0)), hash31(i + vec3(1, 1, 0)), f.x), f.y),
             mix(mix(hash31(i + vec3(0, 0, 1)), hash31(i + vec3(1, 0, 1)), f.x), mix(hash31(i + vec3(0, 1, 1)), hash31(i + vec3(1, 1, 1)), f.x), f.y), f.z);
}
float fbm3(vec3 p) { return 0.56 * vnoise3(p) + 0.28 * vnoise3(p * 2.03 + vec3(3.1, 5.7, 1.9)) + 0.16 * vnoise3(p * 4.11 + vec3(7.3, 2.4, 6.1)); }
vec2 texel_uv(vec2 uv, float res, float inv_res) { return (clamp(uv, 0.0, 1.0) * (res - 1.0) + 0.5) * inv_res; }
)GLSL";

constexpr const char* kGlslPart1 = R"GLSL(
struct Ray { vec3 o, d, inv_d; float tmin, tmax; };
struct HitInfo { bool hit, front_face; float t, ao; vec3 pos, n_geom, n_shade, fiber; vec2 uv; uint mat_id; };

Ray make_ray(vec3 o, vec3 d, float t0, float t1) {
  Ray r; r.o = o; r.d = safe_norm(d);
  r.inv_d = vec3((abs(r.d.x) > 1e-12) ? (1.0 / r.d.x) : ((r.d.x >= 0.0) ? 1e12 : -1e12),
                 (abs(r.d.y) > 1e-12) ? (1.0 / r.d.y) : ((r.d.y >= 0.0) ? 1e12 : -1e12),
                 (abs(r.d.z) > 1e-12) ? (1.0 / r.d.z) : ((r.d.z >= 0.0) ? 1e12 : -1e12));
  r.tmin = t0; r.tmax = t1; return r;
}
float intersect_aabb(GpuBvhNode n, Ray r, float max_t) {
  vec3 t0 = (vec3(n.bmin_x, n.bmin_y, n.bmin_z) - r.o) * r.inv_d, t1 = (vec3(n.bmax_x, n.bmax_y, n.bmax_z) - r.o) * r.inv_d;
  vec3 mn = min(t0, t1), mx = max(t0, t1);
  float tmin = max(max(mn.x, mn.y), mn.z), tmax = min(min(mx.x, mx.y), mx.z);
  return (tmax >= max(tmin, r.tmin) && tmin < max_t) ? max(tmin, r.tmin) : 1e30;
}
bool intersect_tri_mt(GpuTri tr, Ray r, float max_t, out float ot, out float ou, out float ov) {
  vec3 p0 = tr.p0_u0.xyz, e1 = tr.p1_v0.xyz - p0, e2 = tr.p2_u1.xyz - p0, h = cross(r.d, e2);
  float a = dot(e1, h); if (abs(a) < 1e-10) return false;
  float f = 1.0 / a; vec3 s = r.o - p0; float u = f * dot(s, h); if (u < 0.0 || u > 1.0) return false;
  vec3 q = cross(s, e1); float v = f * dot(r.d, q); if (v < 0.0 || u + v > 1.0) return false;
  float t = f * dot(e2, q); if (t <= r.tmin || t >= max_t) return false;
  ot = t; ou = u; ov = v; return true;
}
bool intersect_hair_seg(GpuHairSeg seg, Ray r, float max_t, out float ot, out float os, out float oh, out vec3 on_cyl, out vec3 otang) {
  vec3 p0 = seg.p0_r0.xyz, a = seg.p1_r1.xyz - p0; float lsq = dot(a, a); if (lsq < 1e-12) return false;
  float ilen = inversesqrt(lsq); vec3 tang = a * ilen;
  float dd = dot(r.d, tang), aq = 1.0 - dd * dd; if (aq < 1e-6) return false;
  vec3 w0 = r.o - p0; float wdt = dot(w0, tang); vec3 dp = r.d - tang * dd, wp = w0 - tang * wdt;
  float tmid = -dot(wp, dp) / aq, isin = inversesqrt(aq), rmax = max(seg.p0_r0.w, seg.p1_r1.w);
  if (tmid + rmax * isin <= r.tmin || tmid - rmax * isin >= max_t) return false;
  float smid = (wdt + tmid * dd) * ilen; if (smid < -0.025 || smid > 1.025) return false;
  float rs = mix(seg.p0_r0.w, seg.p1_r1.w, clamp01(smid));
  vec3 qp = wp + dp * tmid; float d2 = dot(qp, qp); if (d2 >= rs * rs) return false;
  float dt = sqrt(max(0.0, rs * rs - d2)) * isin, thit = tmid - dt; if (thit <= r.tmin) thit = tmid + dt;
  if (thit <= r.tmin || thit >= max_t) return false;
  float shit = clamp01((wdt + thit * dd) * ilen), rhit = max(1e-6, mix(seg.p0_r0.w, seg.p1_r1.w, shit));
  vec3 rv = (r.o + r.d * thit) - (p0 + a * shit); rv -= tang * dot(rv, tang);
  vec3 nc = (dot(rv, rv) > 1e-16) ? safe_norm(rv) : safe_norm(-dp); if (dot(nc, r.d) > 0.0) nc = -nc;
  ot = thit; os = shit; oh = clamp(dot(qp, cross(tang, r.d) * isin) / rhit, -1.0, 1.0); on_cyl = nc; otang = tang; return true;
}
bool intersect_bvh(Ray ray, uint sss_mat, out HitInfo oh, inout uint rays) {
  rays += 1u; oh.hit = false;
  if ((uFlagsSeed.w & 32u) == 0u || intersect_aabb(bvhNodes[0], ray, ray.tmax) >= 1e29) return false;
  uint stack[64]; int sp = 0; uint cur = 0u, bi = 0u;
  float bt = ray.tmax, bu = 0.0, bv = 0.0; bool bh = false, any = false, sss = (sss_mat != 0xFFFFFFFFu);
  vec3 bhn = vec3(0, 1, 0), bht = vec3(0, 1, 0);
  for (int g = 0; g < 16384; ++g) {
    GpuBvhNode n = bvhNodes[cur];
    if (n.tri_count > 0u) {
      for (uint i = 0u; i < n.tri_count; ++i) {
        uint ri = triIndices[n.left_first + i];
        if ((ri & kHairSegFlag) != 0u) {
          if (sss) continue;
          uint hi = ri & (~kHairSegFlag); float th, sh, hh; vec3 hn, ht;
          GpuHairSeg hseg = hairSegs[hi];
          if ((uFlagsSeed.z == 4u || uFlagsSeed.y == 8u) && hseg.mat_id == 206u) continue;
          if (intersect_hair_seg(hseg, ray, bt, th, sh, hh, hn, ht)) { bt = th; bu = hh; bv = sh; bi = hi; bh = true; bhn = hn; bht = ht; any = true; }
        } else {
          GpuTri tr = tris[ri];
          if (sss && ((tr.mat_id != sss_mat && tr.mat_id != 41u && tr.mat_id != 44u) || dot(ray.d, tr.fn_ao0.xyz) <= 0.0)) continue;
          float th, u, v;
          if (intersect_tri_mt(tr, ray, bt, th, u, v)) { bt = th; bu = u; bv = v; bi = ri; bh = false; any = true; }
        }
      }
      if (sp == 0) break; cur = stack[--sp];
    } else {
      uint c0 = n.left_first, c1 = c0 + 1u;
      float d0 = intersect_aabb(bvhNodes[c0], ray, bt), d1 = intersect_aabb(bvhNodes[c1], ray, bt);
      if (d0 < 1e29 && d1 < 1e29) { if (d0 <= d1) { if (sp < 64) stack[sp++] = c1; cur = c0; } else { if (sp < 64) stack[sp++] = c0; cur = c1; } }
      else if (d0 < 1e29) cur = c0; else if (d1 < 1e29) cur = c1; else { if (sp == 0) break; cur = stack[--sp]; }
    }
  }
  if (!any) return false;
  if (bh) {
    GpuHairSeg hs = hairSegs[bi]; oh.hit = true; oh.front_face = true; oh.t = bt; oh.pos = ray.o + ray.d * bt;
    oh.n_geom = bhn; oh.n_shade = bhn; oh.fiber = bht; oh.uv = vec2(bu, 2.0 + bv); oh.ao = mix(hs.ao0, hs.ao1, bv); oh.mat_id = hs.mat_id; return true;
  }
  GpuTri tr = tris[bi]; float w = 1.0 - bu - bv;
  oh.hit = true; oh.t = bt; oh.pos = ray.o + ray.d * bt;
  vec3 ng = tr.fn_ao0.xyz; oh.front_face = (dot(ray.d, ng) < 0.0); oh.n_geom = oh.front_face ? ng : -ng;
  vec3 ns = safe_norm(tr.n0_v1.xyz * w + tr.n1_u2.xyz * bu + tr.n2_v2.xyz * bv); if (dot(ns, oh.n_geom) < 0.0) ns = -ns;
  oh.n_shade = ns; oh.fiber = safe_norm(tr.f0_ao1.xyz);
  oh.uv = vec2(tr.p0_u0.w * w + tr.p2_u1.w * bu + tr.n1_u2.w * bv, tr.p1_v0.w * w + tr.n0_v1.w * bu + tr.n2_v2.w * bv);
  oh.ao = tr.fn_ao0.w * w + tr.f0_ao1.w * bu + tr.ao2 * bv; oh.mat_id = tr.mat_id; return true;
}
vec3 eval_shadow_trans(Ray ray, vec3 htint, inout uint rays) {
  rays += 1u;
  if ((uFlagsSeed.w & 32u) == 0u || intersect_aabb(bvhNodes[0], ray, ray.tmax) >= 1e29) return vec3(1.0);
  vec3 sc_t = clamp(vec3(0.24, 0.20, 0.16) + vec3(0.56, 0.54, 0.50) * sqrt(max(vec3(0.01), htint)), vec3(0.24, 0.20, 0.16), vec3(0.80, 0.76, 0.68));
  vec3 trs = vec3(1.0); int cn = 0, sp = 0; uint stack[64]; uint cur = 0u;
  for (int g = 0; g < 8192; ++g) {
    GpuBvhNode n = bvhNodes[cur];
    if (n.tri_count > 0u) {
      for (uint i = 0u; i < n.tri_count; ++i) {
        uint ri = triIndices[n.left_first + i];
        if ((ri & kHairSegFlag) != 0u) {
          GpuHairSeg hs = hairSegs[ri & (~kHairSegFlag)]; if (hs.mat_id == 206u) continue;
          float th, sh, hh; vec3 hn, ht;
          if (intersect_hair_seg(hs, ray, ray.tmax, th, sh, hh, hn, ht)) {
            float aom = 0.5 * (hs.ao0 + hs.ao1);
            vec3 ft = (aom <= 0.168) ? vec3(0.28, 0.26, 0.24) : ((aom <= 0.320) ? vec3(0.46, 0.39, 0.33) : sc_t);
            trs *= min(vec3(0.95), ft + vec3(0.18 * hh * hh));
            if (++cn >= 4 || max(trs.x, max(trs.y, trs.z)) < 0.05) return vec3(0.0);
          }
          continue;
        }
        GpuTri tr = tris[ri]; uint m = tr.mat_id;
        if (m == 200u || m == 198u || m == 205u || m == 196u || m == 206u || m == 164u || m == 179u || m == 244u) continue;
        float th, u, v;
        if (intersect_tri_mt(tr, ray, ray.tmax, th, u, v)) {
          if (m == 183u || m == 139u) {
            trs *= (m == 183u) ? vec3(0.62, 0.68, 0.60) : vec3(0.58, 0.48, 0.14);
            if (++cn >= 4 || max(trs.x, max(trs.y, trs.z)) < 0.05) return vec3(0.0);
            continue;
          }
          if (m == 186u || m == 187u) {
            float aot = (tr.fn_ao0.w + tr.f0_ao1.w + tr.ao2) * (1.0 / 3.0);
            trs *= (aot <= 0.168) ? vec3(0.28, 0.26, 0.24) : ((aot <= 0.320) ? vec3(0.46, 0.39, 0.33) : sc_t);
            if (++cn >= 4 || max(trs.x, max(trs.y, trs.z)) < 0.05) return vec3(0.0);
            continue;
          }
          return vec3(0.0);
        }
      }
      if (sp == 0) break; cur = stack[--sp];
    } else {
      uint c0 = n.left_first, c1 = c0 + 1u;
      float d0 = intersect_aabb(bvhNodes[c0], ray, ray.tmax), d1 = intersect_aabb(bvhNodes[c1], ray, ray.tmax);
      if (d0 < 1e29 && d1 < 1e29) { if (sp < 64) stack[sp++] = c1; cur = c0; }
      else if (d0 < 1e29) cur = c0; else if (d1 < 1e29) cur = c1; else { if (sp == 0) break; cur = stack[--sp]; }
    }
  }
  return trs;
}
bool intersect_floor_plane(Ray r, float fy, float max_t, out HitInfo fh) {
  fh.hit = false; if (r.d.y >= -1e-5) return false;
  float t = (fy - r.o.y) / r.d.y; if (t <= r.tmin || t >= max_t) return false;
  vec3 p = r.o + r.d * t; if (dot(p.xz, p.xz) > 25.0) return false;
  fh.hit = true; fh.front_face = true; fh.t = t; fh.pos = p; fh.n_geom = vec3(0, 1, 0);
  fh.n_shade = vec3(0, 1, 0); fh.fiber = vec3(1, 0, 0); fh.uv = vec2(0); fh.ao = 1.0; fh.mat_id = 255u; return true;
}
)GLSL";

constexpr const char* kGlslPart2 = R"GLSL(
vec3 rot_yaw(vec3 d, float deg) { float r = deg * (kPi / 180.0), c = cos(r), s = sin(r); return vec3(d.x * c + d.z * s, d.y, -d.x * s + d.z * c); }
bool is_photo_studio_hdri() { return (uFlagsSeed.z == 0u) && (uFlagsSeed.y == 6u || uFlagsSeed.y == 0u); }
vec3 eval_studio_photo_env(vec3 dir_w) {
  vec3 d = safe_norm(rot_yaw(dir_w, -(uCamLensFloor.z - 28.0))); bool cl = (uFlagsSeed.y == 6u);
  float dl = (cl ? ((d.y >= 0.0) ? 0.43 : 0.25) : ((d.y >= 0.0) ? 0.325 : 0.18)) * (0.84 + 0.16 * clamp01(d.y * 0.5 + 0.5));
  float sm = 1.0 - (cl ? 0.30 : 0.28) * max(0.0, d.x) + 0.08 * max(0.0, -d.x);
  vec3 kt = cl ? vec3(0.96, 1.00, 1.05) : vec3(1.03, 1.00, 0.96), rt = cl ? vec3(0.98, 1.00, 1.04) : vec3(1.02, 1.00, 0.98);
  float kd = max(0.0, dot(d, safe_norm(vec3(-0.515, 0.525, 0.678)))), rd = max(0.0, dot(d, safe_norm(vec3(-0.520, 0.510, -0.685)))), fd = max(0.0, dot(d, safe_norm(vec3(0.820, 0.050, 0.570))));
  return mix(kt, vec3(1.06, 1.00, 0.92), clamp01(d.x * 0.85)) * (dl * sm) + kt * ((cl ? 3.40 : 1.90) * pow(max(1e-6, kd), 10.0) + (cl ? 0.22 : 0.13) * pow(max(1e-6, kd), 3.0)) +
         rt * ((cl ? 1.40 : 0.88) * pow(max(1e-6, rd), 12.0)) + vec3(1.06, 1.00, 0.91) * ((cl ? 0.18 : 0.12) * pow(max(1e-6, fd), 4.0));
}
vec3 eval_hdri_env(vec3 dir_w) {
  vec3 d = safe_norm(rot_yaw(dir_w, -uCamLensFloor.z)); float y = d.y; uint hdri = uFlagsSeed.y;
  if (hdri == 2u) {
    vec3 env = mix(vec3(0.13, 0.14, 0.17), vec3(0.30, 0.33, 0.40), clamp01(y * 0.5 + 0.5)), kdir = safe_norm(vec3(0.46, 0.48, 0.74)), kt, kb; build_onb(kdir, kt, kb);
    float kd = dot(d, kdir);
    if (kd > 0.65) {
      float lx = abs(dot(d, kt)) / max(0.1, kd), ly = abs(dot(d, kb)) / max(0.1, kd);
      if (lx < 0.36 && ly < 0.28) env += vec3(4.6, 4.35, 4.00) * (1.0 - ss01(0.26, 0.36, lx)) * (1.0 - ss01(0.20, 0.28, ly));
    }
    return env + vec3(0.95, 1.12, 1.38) * pow(max(1e-6, max(0.0, dot(d, safe_norm(vec3(-0.78, 0.25, 0.56))))), 6.0) +
                 vec3(2.5, 1.90, 1.30) * pow(max(1e-6, max(0.0, dot(d, safe_norm(vec3(-0.55, 0.44, -0.71))))), 12.0);
  }
  if (hdri == 8u) {
    if (y < 0.0) return mix(vec3(0.52, 0.46, 0.39), vec3(0.34, 0.25, 0.15), clamp01(-y * 2.2));
    vec3 c = mix(vec3(0.96, 1.06, 1.24), vec3(0.50, 0.72, 1.12), pow(max(1e-6, clamp01(y)), 0.52)) * 1.02;
    c *= (0.92 + 0.16 * vnoise3(vec3(d.x * 2.4 / (y + 0.26), y * 1.8, d.z * 2.4 / (y + 0.26))));
    float pd = max(0.0, dot(d, safe_norm(vec3(-0.55, 0.34, -0.76)))), sd = max(0.0, dot(d, safe_norm(vec3(0.46, 0.62, 0.63))));
    return c + vec3(0.58, 0.76, 1.06) * pow(max(1e-6, pd), 2.5) +
           vec3(28.0, 23.2, 16.6) * pow(max(1e-6, sd), 160.0) + vec3(1.95, 1.60, 1.15) * pow(max(1e-6, sd), 6.0);
  }
  vec3 sdir = safe_norm(vec3(0.44, 0.58, 0.68)), zen = vec3(0.66, 0.78, 0.96), hor = vec3(0.95, 0.94, 0.90), grd = vec3(0.24, 0.22, 0.19), scol = vec3(3.6, 3.45, 3.15);
  float ssh = 14.0, sgn = 1.06;
  if (hdri == 1u) { sdir = safe_norm(vec3(0.58, 0.30, 0.75)); zen = vec3(0.22, 0.44, 0.92); hor = vec3(1.15, 0.78, 0.50); grd = vec3(0.20, 0.16, 0.12); scol = vec3(6.8, 4.1, 2.0); ssh = 52.0; sgn = 1.15; }
  else if (hdri == 3u) { sdir = safe_norm(vec3(0.42, 0.62, 0.66)); zen = vec3(0.42, 0.64, 0.88); hor = vec3(0.58, 0.70, 0.52); grd = vec3(0.14, 0.20, 0.11); scol = vec3(4.8, 4.4, 3.2); ssh = 26.0; sgn = 1.0; }
  else if (hdri == 4u) { sdir = safe_norm(vec3(0.38, 0.68, 0.62)); zen = vec3(0.72, 0.80, 0.94); hor = vec3(0.82, 0.84, 0.88); grd = vec3(0.22, 0.23, 0.25); scol = vec3(2.9, 2.95, 3.05); ssh = 10.0; sgn = 1.08; }
  else if (hdri == 5u) { sdir = safe_norm(vec3(0.64, 0.38, 0.66)); zen = vec3(0.58, 0.76, 1.06); hor = vec3(1.14, 1.14, 1.16); grd = vec3(0.24, 0.23, 0.22); scol = vec3(13.6, 11.2, 8.4); ssh = 84.0; sgn = 0.76; }
  else if (hdri == 6u) { sdir = safe_norm(vec3(-0.86, 0.34, 0.38)); zen = vec3(0.78, 0.86, 0.98); hor = vec3(1.05, 1.06, 1.08); grd = vec3(0.32, 0.30, 0.26); scol = vec3(3.8, 4.05, 4.40); ssh = 8.0; sgn = 1.12; }
  else if (hdri == 7u) { sdir = safe_norm(vec3(-0.28, 0.36, 0.89)); zen = vec3(0.48, 0.66, 0.95); hor = vec3(0.88, 0.91, 0.95); grd = vec3(0.64, 0.60, 0.56); scol = vec3(7.2, 7.0, 6.8); ssh = 24.0; sgn = 1.18; }
  if (y < 0.0) return mix(hor * 0.42, grd, clamp01(-y * 2.4));
  vec3 col = mix(hor, zen, pow(max(1e-6, clamp01(y)), 0.55)) * sgn * (0.84 + 0.34 * vnoise3(vec3(d.x * 2.8 / (y + 0.22), y * 2.0, d.z * 2.8 / (y + 0.22))));
  float sd = max(0.0, dot(d, sdir)); col += scol * (pow(max(1e-6, sd), ssh) + 0.16 * pow(max(1e-6, sd), 4.0));
  if (y < 0.14) { float az = (abs(d.x) + abs(d.z) > 1e-6) ? atan(d.x, d.z) : 0.0; float sh = 0.045 + 0.035 * sin(az * 5.0 + 0.6) + 0.022 * cos(az * 13.0); col = mix(col, grd * 0.68, (1.0 - ss01(sh - 0.015, sh + 0.015, y)) * 0.58); }
  return col;
}
struct KeySample { vec3 dir, rad; float pdf, max_t; };
KeySample sample_key_light(vec3 hit_pos, inout uint rng) {
  KeySample ks; ks.max_t = 1e20;
  if (uFlagsSeed.z == 2u) {
    float u1 = rng_f(rng), u2 = rng_f(rng), pk = rng_f(rng);
    if (pk < 0.92) {
      float wy = uCamLensFloor.y + 1.04 + u2 * 1.48;
      vec3 tw = vec3(-0.88, wy, (pk < 0.62) ? (-1.10 + u1 * 1.78) : (-3.15 + u1 * 1.95)) - hit_pos;
      float d2 = max(0.04, dot(tw, tw)), d = sqrt(d2); ks.dir = tw / d;
      ks.pdf = clamp(0.92 * d2 / (5.99 * max(0.06, -ks.dir.x)), 0.12, 40.0);
      ks.rad = vec3(6.45, 6.08, 5.96) * (0.30 + 1.42 * ss01(uCamLensFloor.y + 1.15, uCamLensFloor.y + 2.05, wy)); ks.max_t = max(0.05, d - 0.10); return ks;
    }
    vec3 tl = vec3((pk < 0.965) ? (0.05 + u1 * 0.95) : (0.15 + u1 * 0.67), uCamLensFloor.y + 2.715, (pk < 0.965) ? (0.25 + u2 * 1.25) : (-2.10 + u2 * 1.50)) - hit_pos;
    float d2 = max(0.04, dot(tl, tl)), d = sqrt(d2); ks.dir = tl / d; ks.pdf = clamp(0.08 * d2 / (2.32 * max(0.08, ks.dir.y)), 0.10, 40.0);
    ks.rad = vec3(0.118, 0.112, 0.102); ks.max_t = max(0.05, d - 0.08); return ks;
  }
  vec3 kw; float cmax, wp = 1.0;
  if (is_photo_studio_hdri()) {
    bool cl = (uFlagsSeed.y == 6u), pk = (rng_f(rng) < 0.76);
    kw = safe_norm(rot_yaw(pk ? safe_norm(vec3(-0.515, 0.525, 0.678)) : safe_norm(vec3(-0.520, 0.510, -0.685)), uCamLensFloor.z - 28.0));
    cmax = cos(pk ? 0.29 : 0.34); wp = pk ? 0.76 : 0.24;
    ks.rad = pk ? (cl ? vec3(0.96, 1.00, 1.05) * 14.2 : vec3(1.03, 1.00, 0.96) * 6.25) : (cl ? vec3(0.98, 1.00, 1.04) * 3.60 : vec3(1.02, 1.00, 0.98) * 1.95);
  } else if (uFlagsSeed.y == 8u) {
    float pk = rng_f(rng); vec3 dl;
    if (pk < 0.55) { dl = safe_norm(vec3(0.46, 0.62, 0.63)); cmax = cos(0.050); wp = 0.55; ks.rad = vec3(1040.0, 865.0, 620.0); }
    else if (pk < 0.70) { dl = safe_norm(vec3(-0.52, 0.34, -0.78)); cmax = cos(0.42); wp = 0.15; ks.rad = vec3(1.65, 1.92, 2.38); }
    else if (pk < 0.85) { dl = safe_norm(vec3(-0.88, 0.36, 0.30)); cmax = cos(0.42); wp = 0.15; ks.rad = vec3(1.72, 1.94, 2.30); }
    else { dl = safe_norm(vec3(0.86, 0.42, 0.28)); cmax = cos(0.42); wp = 0.15; ks.rad = vec3(1.80, 1.96, 2.24); }
    kw = safe_norm(rot_yaw(dl, uCamLensFloor.z));
  } else {
    vec3 kl = safe_norm(vec3(0.44, 0.58, 0.68)); float cone = 0.22; ks.rad = vec3(3.2, 3.05, 2.85); uint h = uFlagsSeed.y;
    if (h == 1u) { kl = safe_norm(vec3(0.58, 0.30, 0.75)); cone = 0.11; ks.rad = vec3(5.4, 3.25, 1.60); }
    else if (h == 2u) { kl = safe_norm(vec3(0.46, 0.48, 0.74)); cone = 0.26; ks.rad = vec3(3.8, 3.60, 3.35); }
    else if (h == 3u) { kl = safe_norm(vec3(0.42, 0.62, 0.66)); cone = 0.18; ks.rad = vec3(4.1, 3.75, 2.80); }
    else if (h == 4u) { kl = safe_norm(vec3(0.38, 0.68, 0.62)); cone = 0.32; ks.rad = vec3(2.55, 2.60, 2.70); }
    else if (h == 5u) { kl = safe_norm(vec3(0.64, 0.38, 0.66)); cone = 0.092; ks.rad = vec3(228.0, 176.0, 116.0); }
    else if (h == 6u) { kl = safe_norm(vec3(-0.86, 0.34, 0.38)); cone = 0.36; ks.rad = vec3(4.15, 4.35, 4.65); }
    else if (h == 7u) { kl = safe_norm(vec3(-0.28, 0.36, 0.89)); cone = 0.24; ks.rad = vec3(53.0, 51.5, 50.0); }
    kw = safe_norm(rot_yaw(kl, uCamLensFloor.z)); cmax = cos(cone);
  }
  float cth = 1.0 - rng_f(rng) * (1.0 - cmax), sth = sqrt(max(0.0, 1.0 - cth * cth)), phi = kTwoPi * rng_f(rng);
  vec3 kt, kb; build_onb(kw, kt, kb); ks.dir = safe_norm(kt * (sth * cos(phi)) + kb * (sth * sin(phi)) + kw * cth);
  ks.pdf = wp / max(1e-5, kTwoPi * (1.0 - cmax)); return ks;
}
)GLSL";

constexpr const char* kGlslPart3 = R"GLSL(
struct SurfProps {
  int cls; vec3 albedo, emissive, sss_mfp, sheen_tint, bump_n, scatter_tint;
  float roughness, ior, spec_weight, sheen_weight, cc_weight, cc_rough, turbidity, g_hg;
};
void eval_apartment_mat(HitInfo hit, vec3 wo, inout SurfProps sp);
void eval_skin_mat_gpu(HitInfo hit, vec3 wo, inout SurfProps sp);
float voronoi_cell3(vec3 p) {
  float c1 = abs(vnoise3(p) * 2.0 - 1.0);
  float c2 = abs(vnoise3(p * 1.85 + vec3(3.7, 1.9, 5.3)) * 2.0 - 1.0);
  return clamp01(c1 * 0.68 + c2 * 0.32);
}
BioFluidOptics make_bf_preset(int k, float mod01) {
  float cm = clamp01(mod01);
  BioFluidOptics p;
  p.ior = 1.337; p.roughness = 0.008; p.sigmaA = vec3(0.45, 0.12, 0.08); p.sigmaS = vec3(0.08, 0.10, 0.14);
  p.gHg = 0.35; p.turbidity = 0.01; p.wetDarkening = 0.23; p.filmThicknessMm = 0.12; p.scatterTint = vec3(0.96, 0.98, 1.0); p.clearcoatBoost = 0.98;
  if (k == 0) { p.ior = 1.333; p.sigmaA = vec3(0.35, 0.06, 0.015); p.sigmaS = vec3(0.001, 0.002, 0.004); p.gHg = 0.05; p.turbidity = 0.0; p.wetDarkening = 0.24; p.filmThicknessMm = 0.15; }
  else if (k == 2) { p.ior = mix(1.334, 1.339, cm); p.roughness = mix(0.010, 0.016, cm); p.sigmaA = mix(vec3(0.50, 0.22, 0.25), vec3(1.30, 0.87, 1.35), cm); p.sigmaS = mix(vec3(0.15, 0.18, 0.24), vec3(1.55, 1.78, 2.24), cm); p.gHg = mix(0.30, 0.50, cm); p.turbidity = mix(0.01, 0.06, cm); p.wetDarkening = 0.24; p.filmThicknessMm = mix(0.10, 0.22, cm); p.scatterTint = mix(vec3(0.96, 0.97, 0.98), vec3(0.95, 0.93, 0.88), cm); }
  else if (k == 3) { p.ior = mix(1.335, 1.341, cm); p.roughness = mix(0.009, 0.014, cm); p.sigmaA = mix(vec3(1.5, 4.0, 18.0), vec3(18.0, 115.0, 420.0), cm); p.sigmaS = mix(vec3(0.15, 0.18, 0.25), vec3(1.8, 2.4, 3.5), cm); p.turbidity = mix(0.01, 0.08, cm); p.wetDarkening = 0.25; p.filmThicknessMm = 0.22; p.scatterTint = mix(vec3(0.98, 0.95, 0.78), vec3(0.92, 0.56, 0.08), cm); }
  else if (k == 4) { p.ior = mix(1.335, 1.339, cm); p.roughness = mix(0.008, 0.018, cm); p.sigmaA = mix(vec3(0.40, 0.15, 0.20), vec3(8.0, 28.0, 85.0), cm); p.sigmaS = mix(vec3(0.05, 0.06, 0.08), vec3(35.0, 42.0, 52.0), cm); p.gHg = mix(0.20, 0.62, cm); p.turbidity = mix(0.005, 0.32, cm); p.filmThicknessMm = 0.18; }
  else if (k == 6 || k == 11) { p.ior = mix(1.342, 1.352, cm); p.roughness = mix(0.014, 0.026, cm); p.sigmaA = mix(vec3(2.4, 8.5, 30.0), vec3(16.0, 62.0, 210.0), cm); p.sigmaS = mix(vec3(1.6, 2.0, 2.8), vec3(120.0, 140.0, 168.0), cm); p.gHg = mix(0.48, 0.68, cm); p.turbidity = mix(0.05, 0.48, cm); p.filmThicknessMm = 0.22; p.scatterTint = mix(vec3(0.96, 0.92, 0.72), vec3(0.91, 0.80, 0.42), cm); }
  else if (k == 7) { p.ior = mix(1.340, 1.345, cm); p.roughness = mix(0.012, 0.024, cm); p.sigmaA = mix(vec3(1.2, 1.0, 1.4), vec3(3.2, 3.2, 4.6), cm); p.sigmaS = mix(vec3(6.0, 7.5, 10.0), vec3(54.0, 61.5, 74.0), cm); p.gHg = mix(0.62, 0.72, cm); p.turbidity = mix(0.04, 0.28, cm); p.filmThicknessMm = 0.30; }
  else if (k == 8 || k == 9) { p.ior = mix(1.344, 1.360, cm); p.roughness = mix(0.018, 0.060, cm); p.sigmaA = mix(vec3(2.2, 2.0, 3.0), vec3(175.0, 105.0, 510.0), cm); p.sigmaS = mix(vec3(12.0, 14.0, 18.0), vec3(680.0, 780.0, 520.0), cm); p.gHg = mix(0.55, 0.75, cm); p.turbidity = mix(0.08, 0.86, cm); p.filmThicknessMm = mix(0.26, 0.62, cm); p.scatterTint = mix(vec3(0.94, 0.96, 0.96), vec3(0.73, 0.77, 0.25), cm); }
  else if (k == 10) { p.ior = 1.390; p.roughness = 0.018; p.sigmaA = mix(vec3(1950.0, 6400.0, 8200.0), vec3(480.0, 8200.0, 10500.0), cm); p.sigmaS = mix(vec3(520.0, 680.0, 840.0), vec3(780.0, 860.0, 980.0), cm); p.gHg = 0.92; p.turbidity = 0.94; p.wetDarkening = 0.28; p.filmThicknessMm = 0.35; p.scatterTint = mix(vec3(0.28, 0.025, 0.042), vec3(0.76, 0.022, 0.014), cm); p.clearcoatBoost = 0.96; }
  else if (k == 12) { p.ior = mix(1.344, 1.392, cm); p.roughness = mix(0.015, 0.045, cm); p.sigmaA = mix(vec3(2.0, 5.5, 16.0), vec3(8.0, 10.0, 16.0), cm); p.sigmaS = mix(vec3(2.5, 3.2, 4.5), vec3(2400.0, 2650.0, 3000.0), cm); p.gHg = mix(0.50, 0.74, cm); p.turbidity = mix(0.04, 0.92, cm); p.filmThicknessMm = mix(0.22, 0.38, cm); p.scatterTint = mix(vec3(0.96, 0.92, 0.78), vec3(0.98, 0.97, 0.92), cm); }
  else if (k == 13) { p.ior = mix(1.352, 1.368, cm); p.roughness = mix(0.018, 0.036, cm); p.sigmaA = mix(vec3(35.0, 85.0, 480.0), vec3(420.0, 260.0, 1200.0), cm); p.sigmaS = mix(vec3(18.0, 22.0, 28.0), vec3(90.0, 110.0, 85.0), cm); p.gHg = 0.60; p.turbidity = mix(0.22, 0.68, cm); p.filmThicknessMm = 0.30; p.scatterTint = mix(vec3(0.84, 0.62, 0.10), vec3(0.22, 0.34, 0.08), cm); }
)GLSL"
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
R"GLSL(  else if (k == 32) { p.ior = mix(1.348, 1.354, cm); p.roughness = mix(0.016, 0.040, cm); p.sigmaA = mix(vec3(1.4, 1.6, 2.5), vec3(8.0, 10.0, 18.0), cm); p.sigmaS = mix(vec3(16.0, 19.0, 25.0), vec3(520.0, 580.0, 660.0), cm); p.gHg = 0.68; p.turbidity = mix(0.08, 0.64, cm); p.filmThicknessMm = 0.40; p.scatterTint = vec3(0.97, 0.97, 0.96); }
  else if (k == 33 || k == 34) { p.ior = mix(1.342, 1.346, cm); p.roughness = mix(0.012, 0.018, cm); p.sigmaA = mix(vec3(0.8, 0.9, 1.4), vec3(1.8, 2.1, 3.2), cm); p.sigmaS = mix(vec3(6.0, 7.5, 10.5), vec3(26.0, 31.0, 40.0), cm); p.gHg = 0.64; p.turbidity = mix(0.02, 0.09, cm); p.wetDarkening = 0.24; p.filmThicknessMm = 0.24; p.scatterTint = vec3(0.98, 0.98, 0.99); }
  else if (k == 35) { p.ior = mix(1.362, 1.354, cm); p.roughness = mix(0.026, 0.018, cm); p.sigmaA = mix(vec3(4.5, 5.2, 8.5), vec3(2.8, 3.4, 5.6), cm); p.sigmaS = mix(vec3(680.0, 740.0, 860.0), vec3(260.0, 295.0, 355.0), cm); p.gHg = 0.72; p.turbidity = mix(0.68, 0.38, cm); p.wetDarkening = 0.20; p.filmThicknessMm = 0.50; p.scatterTint = vec3(0.96, 0.96, 0.96); }
  else if (k == 36) { p.ior = 1.392; p.roughness = mix(0.026, 0.038, cm); p.sigmaA = mix(vec3(2400.0, 7200.0, 9400.0), vec3(820.0, 7800.0, 10200.0), cm); p.sigmaS = mix(vec3(460.0, 560.0, 680.0), vec3(680.0, 740.0, 860.0), cm); p.gHg = 0.88; p.turbidity = 0.95; p.wetDarkening = 0.27; p.filmThicknessMm = 0.45; p.scatterTint = mix(vec3(0.24, 0.022, 0.032), vec3(0.58, 0.020, 0.022), cm); }
)GLSL"
#endif
R"GLSL(  return p;
}
bool resolve_gpu_biofluid(uint m, vec2 uv, float sw, out BioFluidOptics fp) {
  if (m == 198u) { fp = make_bf_preset(1, 0.0); return true; }
  if (m == 205u) {
    if (uv.x > 1.5) { fp = make_bf_preset(int(floor(uv.x - 1.5)), clamp01(uv.y)); return true; }
    int k = (uv.y < 0.05) ? 0 : ((sw > 0.25 && uv.y < 0.45) ? 2 : 1);
    fp = make_bf_preset(k, clamp01(sw * 0.40)); return true;
  }
  if (m == 164u) { fp = make_bf_preset(4, 0.0); return true; }
  if (m == 179u) {
)GLSL"
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
R"GLSL(    if (uv.y > 0.72) { fp = make_bf_preset(32, uv.x); return true; }
    if (uv.y > 0.48) { fp = make_bf_preset(35, uv.x); return true; }
)GLSL"
#endif
R"GLSL(    fp = make_bf_preset(3, clamp(0.22 + 0.45 * clamp01(uv.x), 0.0, 1.0)); return true;
  }
  if (m == 183u) { fp = make_bf_preset(12, 0.72); return true; }
  if (m == 139u) { fp = make_bf_preset(13, 0.35); return true; }
  fp = make_bf_preset(0, 0.0); return false;
}
SurfProps eval_env_mat(HitInfo hit) {
  SurfProps sp; sp.cls = 0; sp.albedo = vec3(0.5); sp.emissive = vec3(0); sp.sss_mfp = vec3(0.001); sp.sheen_tint = vec3(1); sp.scatter_tint = vec3(1);
  sp.roughness = 0.78; sp.ior = 1.45; sp.spec_weight = 0.20; sp.sheen_weight = 0.0; sp.cc_weight = 0.0; sp.cc_rough = 0.10; sp.turbidity = 0.0; sp.g_hg = 0.0; sp.bump_n = hit.n_shade;
  float n1 = fbm3(hit.pos * 1.8), n2 = vnoise3(hit.pos * 12.0); uint m = hit.mat_id;
  if (m == 220u || m == 237u) { sp.albedo = mix(vec3(0.32, 0.31, 0.29), vec3(0.46, 0.44, 0.41), n1) * (0.76 + 0.24 * hit.ao); sp.roughness = 0.84; }
  else if (m == 221u) { sp.albedo = mix(vec3(0.56, 0.52, 0.46), vec3(0.66, 0.62, 0.56), n1) * hit.ao; sp.roughness = 0.86; }
  else if (m == 222u) { sp.albedo = vec3(0.08, 0.09, 0.10); sp.roughness = 0.38; sp.spec_weight = 0.45; }
  else if (m == 223u) { sp.albedo = vec3(0.06, 0.09, 0.12); sp.roughness = 0.08; sp.spec_weight = 0.85; sp.ior = 1.52; }
  else if (m == 224u) { sp.albedo = mix(vec3(0.74, 0.72, 0.68), vec3(0.14, 0.12, 0.10), ss01(0.62, 0.88, vnoise3(vec3(hit.pos.x * 6.0, hit.pos.y * 28.0, hit.pos.z * 6.0))) * 0.65); }
  else if (m == 225u) { sp.cls = 4; sp.albedo = mix(vec3(0.14, 0.30, 0.06), vec3(0.48, 0.64, 0.14), clamp01(hit.uv.x)) * (0.86 + 0.24 * n2); sp.roughness = 0.52; sp.sheen_weight = 0.42; sp.sheen_tint = vec3(0.72, 0.84, 0.22); }
  else if (m == 226u) { float t = clamp01(hit.uv.x); sp.albedo = (t > 0.65) ? vec3(0.58, 0.42, 0.34) : ((t > 0.38) ? vec3(0.28, 0.19, 0.12) : vec3(0.10, 0.12, 0.16)); }
  else if (m == 227u) { sp.albedo = mix(vec3(0.85, 0.78, 0.64), vec3(0.90, 0.83, 0.69), n1) * hit.ao; sp.roughness = 0.84; sp.spec_weight = 0.12; }
  else if (m == 228u) { sp.albedo = mix(vec3(0.36, 0.35, 0.33), vec3(0.50, 0.48, 0.45), n2) * hit.ao; sp.roughness = 0.28; sp.spec_weight = 0.42; }
  else if (m == 229u) { sp.albedo = (hit.uv.x > 0.05 && hit.uv.x < 0.76) ? vec3(0.34, 0.35, 0.34) : vec3(0.92, 0.91, 0.88); sp.roughness = 0.32; sp.spec_weight = 0.38; }
  else if (m == 230u) { vec3 wt = mix(vec3(0.82, 0.78, 0.70), vec3(1.00, 0.96, 0.88), ss01(-0.10, 1.55, hit.pos.y)); sp.albedo = wt; sp.emissive = wt * vec3(0.86, 0.82, 0.74); sp.roughness = 0.20; }
  else if (m == 231u) { sp.albedo = vec3(0.96, 0.97, 0.95); sp.emissive = vec3(0.205, 0.200, 0.190); sp.roughness = 0.25; }
  else if (m == 232u) { sp.cls = 5; sp.albedo = vec3(0.72, 0.74, 0.76); sp.roughness = 0.22; }
  else if (m == 233u) { sp.albedo = (hit.uv.x < 0.35) ? vec3(0.28, 0.15, 0.06) : vec3(0.18, 0.38, 0.42); sp.roughness = 0.20; sp.spec_weight = 0.62; }
  else if (m == 234u) { sp.albedo = mix(vec3(0.18, 0.24, 0.16), vec3(0.25, 0.32, 0.21), n1); sp.roughness = 0.76; }
  else if (m == 235u) { sp.albedo = mix(vec3(0.28, 0.19, 0.11), vec3(0.46, 0.33, 0.19), n2) * (0.70 + 0.30 * hit.ao); sp.roughness = 0.46; }
  else if (m == 236u) { sp.albedo = mix(vec3(0.40, 0.15, 0.085), vec3(0.60, 0.24, 0.13), n1) * (0.76 + 0.24 * hit.ao); }
  return sp;
}
)GLSL"
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
R"GLSL(void apply_gpu_nac_shading(HitInfo hit, inout SurfProps sp) {
  if (hit.uv.x < 0.006 || hit.uv.x > 0.214 || hit.uv.y < 0.006 || hit.uv.y > 0.214) return;
  bool sa = (uSkinFlags.w >= 0.5); if ((sa ? clamp01(uSkinFlags.x) : 0.0) > 0.5) return;
  vec2 p_mm = ((hit.uv - vec2(0.110)) / 0.092) * 32.0; float r_mm = length(p_mm); if (r_mm > 29.0) return;
  float ang = (r_mm > 1e-4) ? atan(p_mm.y, p_mm.x) : 0.0, ne = fbm3(hit.pos * 120.0 + vec3(1.3, 2.7, -0.9)), ns = vnoise3(hit.pos * 420.0 + vec3(-2.1, 4.3, 1.7)), nf = vnoise3(hit.pos * 960.0 + vec3(5.2, -1.4, 3.8));
  float re = 18.0 * (1.0 + 0.028 * sin(ang * 3.0 + 0.7) + 0.018 * cos(ang * 5.0 - 1.3) + 0.010 * sin(ang * 9.0 + 2.0)) + (ne - 0.5) * 1.4, ar_m = clamp01((1.0 - ss01(re - 5.2, re + 3.8, r_mm)) + ss01(0.34, 0.78, ne * 0.55 + ns * 0.45) * (1.0 - ss01(re - 2.6, re + 4.8, r_mm)) * ss01(re - 5.8, re - 1.0, r_mm) * 0.22) * (1.0 - ss01(23.5, 28.5, r_mm));
  float rn = 5.10 * (1.0 + 0.022 * sin(ang * 3.0 - 0.5) + 0.015 * cos(ang * 5.0 + 1.2)), np_m = 1.0 - ss01(rn * 0.72, rn * 1.32, r_mm), sulc = exp(-sq((r_mm - rn * 1.18) / 1.10)), lob = pow(0.5 + 0.5 * cos(ang * 5.0 + 0.6 + (r_mm / rn) * 1.4), 1.8) * ss01(0.5, 1.8, r_mm) * (1.0 - ss01(2.8, 4.1, r_mm));
  const vec3 kTb[12] = vec3[12](vec3(0.24,12.2,2.10),vec3(0.78,14.5,1.95),vec3(1.31,11.4,2.20),vec3(1.84,15.1,2.00),vec3(2.38,12.8,2.30),vec3(2.94,14.2,1.90),vec3(3.46,11.8,2.15),vec3(3.98,15.4,2.05),vec3(4.52,13.1,2.25),vec3(5.06,11.2,2.00),vec3(5.58,14.6,2.15),vec3(6.02,12.6,1.95));
  float mw = 0.0; vec2 dm = vec2(0.0); for (int i = 0; i < 12; ++i) { vec2 dp = p_mm - vec2(cos(kTb[i].x), sin(kTb[i].x)) * kTb[i].y; float ir2 = 1.0 / (kTb[i].z * kTb[i].z), d2 = dot(dp, dp) * ir2; if (d2 < 5.5) { float g = exp(-d2 * 1.25); mw = max(mw, g); dm += dp * (ir2 * g * 2.5); } }
  float nw = clamp01(max(ar_m, np_m)); if (nw <= 1e-4) return;
  float mt = ss01(0.055, 0.28, sa ? clamp(uSkinPigment.x, 0.014, 0.46) : 0.056), am = ss01(32.0, 82.0, clamp(uCamLensFloor.w, 18.0, 95.0));
  vec3 af = mix(vec3(0.77, 0.50, 0.52), vec3(0.50, 0.36, 0.33), mt) * mix(vec3(1.0), vec3(0.95, 0.98, 1.0), am * 0.55), nf_c = mix(vec3(0.66, 0.38, 0.40), vec3(0.41, 0.28, 0.26), mt) * mix(vec3(1.0), vec3(0.95, 0.98, 1.0), am * 0.55), mc = mix(mix(af, nf_c, np_m), mix(vec3(1.0), af, 0.72), mw * 0.24) * (1.0 + (ne - 0.5) * 0.07 + (nf - 0.5) * 0.04) * (1.0 - 0.045 * sulc - 0.055 * lob);
  sp.albedo = clamp(sp.albedo * mix(vec3(1.0), mc, nw), vec3(0.004), vec3(0.95)); sp.roughness = clamp(sp.roughness + 0.062 * ar_m + 0.028 * np_m - 0.022 * mw, 0.24, 0.78); sp.spec_weight = clamp(sp.spec_weight * (1.0 - 0.12 * ar_m + 0.06 * mw), 0.10, 0.85); sp.cc_weight = clamp(sp.cc_weight * (1.0 - 0.22 * ar_m), 0.0, 0.85); sp.sss_mfp *= mix(vec3(1.0), vec3(0.94, 0.80, 0.80), nw);
  vec3 tu = cross(vec3(0.0, 1.0, 0.0), hit.n_shade), tl = (dot(tu, tu) > 1e-6) ? safe_norm(tu) : vec3(1.0, 0.0, 0.0), bl = safe_norm(cross(hit.n_shade, tl)); float rg = cos(r_mm * 4.8 + (ne - 0.5) * 4.0) * ar_m * (1.0 - 0.65 * np_m) * 0.048;
  sp.bump_n = safe_norm(sp.bump_n + tl * (dm.x * 0.08 + cos(ang) * rg + (nf - 0.5) * 0.036 * ar_m) + bl * (dm.y * 0.08 + sin(ang) * rg + (ns - 0.5) * 0.036 * ar_m));
}
)GLSL"
#else
R"GLSL(void apply_gpu_nac_shading(HitInfo hit, inout SurfProps sp) {}
)GLSL"
#endif
R"GLSL(SurfProps eval_surface_props(HitInfo hit, vec3 wo) {
  if (hit.mat_id >= 220u && hit.mat_id <= 239u) return eval_env_mat(hit);
  SurfProps sp; sp.cls = 0; sp.albedo = vec3(0.62, 0.58, 0.52); sp.emissive = vec3(0); sp.sss_mfp = vec3(0.0024, 0.0010, 0.0006); sp.sheen_tint = vec3(1); sp.scatter_tint = vec3(1);
  sp.roughness = 0.50; sp.ior = 1.42; sp.spec_weight = 0.30; sp.sheen_weight = 0.0; sp.cc_weight = 0.0; sp.cc_rough = 0.12; sp.turbidity = 0.0; sp.g_hg = 0.0; sp.bump_n = hit.n_shade;
  uint m = hit.mat_id;
  if (m >= 240u && m <= 254u) {
    eval_apartment_mat(hit, wo, sp);
    if (m == 240u) {
      float pk = clamp01(sp.cc_weight / 0.42);
      sp.albedo = clamp(sp.albedo * vec3(0.82, 0.76, 0.68) * (0.86 + 0.14 * clamp01(hit.ao)), vec3(0.02), vec3(0.72));
      sp.roughness = mix(sp.roughness, clamp(sp.roughness * 0.84, 0.19, 0.31), pk);
      sp.spec_weight = mix(sp.spec_weight, 0.68, pk); sp.cc_weight *= (0.58 / 0.42); sp.cc_rough = max(0.11, sp.cc_rough * 0.78);
    }
    return sp;
  }
  if (m == 255u) { sp.albedo = mix(vec3(0.26, 0.25, 0.24), vec3(0.36, 0.35, 0.34), 1.0 - ss01(1.2, 4.8, length(hit.pos.xz))); sp.roughness = 0.78; sp.spec_weight = 0.12; return sp; }
  if (m == 41u) { eval_skin_mat_gpu(hit, wo, sp); apply_gpu_nac_shading(hit, sp); return sp; }
  {
    float sw_f = (uSkinFlags.w >= 0.5) ? clamp01(uSkinFlags.y) : 0.0;
    BioFluidOptics bf;
    if (resolve_gpu_biofluid(m, hit.uv, sw_f, bf)) {
      sp.cls = 2; sp.ior = bf.ior; sp.roughness = bf.roughness;
      float dmul = (m == 205u && hit.uv.x > 1.5) ? ((bf.sigmaA.z > 12.0) ? 0.0065 : 0.0018) : 0.001;
      float thm = max(0.00012, bf.filmThicknessMm * dmul * (0.45 + 1.35 * clamp01(hit.ao)));
      vec3 trb = evalBioFluidTransmittance(bf, thm);
      float idr = (m == 205u && hit.front_face) ? (((hit.uv.x + hit.uv.y) <= 0.002 || hit.uv.x > 1.5) ? 1.0 : max(0.42, ss01(0.28, 0.80, hit.uv.y))) : 0.0;
      float idark = 1.0 - min(0.58, bf.wetDarkening * idr * (0.04 + 2.15 * pow(max(1e-5, 1.0 - clamp01(dot(hit.n_shade, wo))), 2.8)));
      sp.albedo = clamp(trb * idark, vec3(0.02), vec3(0.998));
      sp.scatter_tint = bf.scatterTint; sp.turbidity = bf.turbidity; sp.g_hg = bf.gHg;
      return sp;
    }
  }
  if (m == 200u || m == 196u) {
    sp.cls = 2; sp.albedo = vec3(0.993, 0.996, 0.999);
    sp.ior = (m == 200u) ? 1.46 : 1.50; sp.roughness = (m == 196u) ? 0.008 : 0.014; return sp;
  }
  if (m == 43u) {
    sp.cls = 6; float pr = clamp((uFacePupilState.x > 0.05) ? uFacePupilState.x : uFaceIrisParams.x, 0.118, 0.755);
    vec2 dv2 = hit.uv - vec2(0.5); float rn = clamp(length(dv2) / 0.34, 0.0, 1.45), sb = ss01(0.975, 1.045, rn);
    if (rn < pr - 0.012) { sp.albedo = vec3(0.0018, 0.0020, 0.0032); sp.roughness = 0.85; sp.spec_weight = 0.0; }
    else if (((uFlagsSeed.w & 8u) != 0u) && ((hit.uv.x + hit.uv.y) > 0.002)) {
      vec2 wuv = hit.uv;
      if (rn < 1.0) { float rs = max(rn, pr + 0.002), ua = clamp01((rs * rs - pr * pr) / max(1.0 - pr * pr, 0.08)); wuv = clamp(vec2(0.5) + dv2 * (sqrt(0.0784 + 0.9216 * ua) / max(1e-4, rs)), vec2(0.002), vec2(0.998)); }
      vec4 et = textureLod(uEyeMap, texel_uv(wuv, uTexInfo.y, uTexInfo.w), 0.0);
      sp.albedo = clamp(mix(vec3(0.002), et.xyz * mix(0.52 + 0.48 * clamp(et.w, 0.42, 1.0), 0.90 + 0.10 * clamp(et.w, 0.64, 1.0), sb) * 1.15, ss01(pr - 0.012, pr + 0.022, rn)), vec3(0.0018), vec3(0.96));
      sp.roughness = mix(0.46, 0.14, sb); sp.spec_weight = mix(0.02, 0.08, sb);
    } else {
      float ang = (abs(dv2.x) + abs(dv2.y) > 1e-6) ? atan(dv2.y, dv2.x) : 0.0;
      float fib = 0.5 + 0.35 * sin(ang * 38.0 + rn * 6.0) + 0.15 * cos(ang * 74.0 - rn * 12.0);
      sp.albedo = clamp(clamp(uFaceIrisColor.xyz, 0.03, 0.95) * (0.72 + 0.56 * fib) * (1.0 - 0.68 * ss01(0.78, 1.02, rn)), vec3(0.01), vec3(0.90));
      sp.roughness = 0.44; sp.spec_weight = 0.10;
    }
    sp.cc_weight = 0.86 * sb; sp.cc_rough = mix(0.08, 0.048, sb); sp.ior = 1.376; return sp;
  }
  if (m == 42u) {
    sp.cls = 6;
    if (((uFlagsSeed.w & 8u) != 0u) && ((hit.uv.x + hit.uv.y) > 0.002)) {
      vec4 st = textureLod(uEyeMap, texel_uv(hit.uv, uTexInfo.y, uTexInfo.w), 0.0);
      sp.albedo = clamp(st.xyz * (1.14 * (0.76 + 0.24 * clamp(st.w, 0.42, 1.0))), vec3(0.16), vec3(0.86));
    } else {
      sp.albedo = mix(vec3(0.82, 0.83, 0.84), vec3(0.76, 0.62, 0.60), clamp01(abs(hit.uv.x - 0.5) * 2.4 - 0.5) * 0.45) * (0.74 + 0.26 * hit.ao);
    }
    sp.roughness = 0.11; sp.cc_weight = 0.94; sp.cc_rough = 0.026; sp.ior = 1.376; return sp;
  }
  if (m == 186u || m == 187u || m == 206u) {
    sp.cls = 3;
    float cvar = vnoise3(vec3(hit.pos.x * 26.0, hit.pos.y * 7.5, hit.pos.z * 26.0)) - 0.5, svar = vnoise3(hit.pos * 195.0 + vec3(1.7, 3.1, 5.3)) - 0.5, mvar = cvar * 0.68 + svar * 0.32;
    vec3 bh = clamp(uHairColor.xyz, 0.018, 0.92); float bl = luma3(bh), dk = 1.0 - ss01(0.025, 0.095, bl);
    float ca_fl = 0.0;
    if (m == 187u) sp.albedo = clamp(vec3(0.74, 0.74, 0.76) * (0.56 + 0.48 * hit.ao) * (1.0 + 0.16 * mvar), vec3(0.22), vec3(0.94));
    else if (m == 206u) sp.albedo = mix(vec3(0.46, 0.38, 0.31), vec3(0.84, 0.76, 0.65), ss01(0.06, 0.18, bl)) * (0.76 + 0.24 * clamp01(hit.ao));
    else {
      float red = ss01(0.45, 0.78, uHairParams.x), ash = ss01(0.14, 0.18, bl) * (1.0 - ss01(0.255, 0.295, bl));
      float ca = ash * (1.0 - red), ra = ash * red, slen = ss01(0.56, 0.92, hit.ao);
      float sao = clamp01((hit.ao - mix(0.36, 0.335, ca)) / mix(0.34, 0.48, ca));
      float ib = ss01(0.176, 0.188, hit.ao) * (1.0 - ss01(0.295, 0.330, hit.ao)), il = 1.0 - ss01(0.158, 0.178, hit.ao);
      ca_fl = ca * (1.0 - ib) * (1.0 - il);
      float rdep = (0.24 + 0.14 * ra + 0.14 * ca) + (0.70 - 0.12 * ra - 0.10 * ca) * pow(max(1e-5, sao), 0.95 + 0.35 * ca);
      if (uFlagsSeed.y == 8u || uFlagsSeed.z == 4u) rdep = mix(rdep, max(rdep, 0.56), ca * ss01(0.32, 0.44, hit.ao));
      float tlift = (ss01(0.38, 0.94, sao) * (0.18 + 0.22 * ra - 0.04 * ca) + ss01(0.54, 0.95, hit.ao) * (ra * 0.26 + ca * 0.30)) * (1.0 - 0.68 * dk);
      float sgold = max(0.0, mvar) * (0.42 + 0.52 * ra + ca * (0.18 + 0.46 * slen)) * ss01(0.24, 0.92, sao) * (1.0 - 0.38 * dk);
      vec3 hc = bh * ((0.335 + 0.165 * ra + (0.145 + 0.045 * slen) * ca) * rdep) * vec3(
          (1.0 + 0.12 * ra + ca * (0.060 + 0.090 * slen)) * (1.0 + 0.85 * mvar + tlift * 1.14 + sgold * (1.28 - 0.04 * ca)),
          (1.0 - 0.13 * ra - 0.040 * ca) * (1.0 + 0.78 * mvar + tlift * 1.02 + sgold * 0.98),
          (1.0 - 0.32 * ra - 0.14 * dk + ca * (-0.200 - 0.080 * slen)) * (1.0 + 0.66 * mvar + tlift * (0.80 + 0.04 * ca * (1.0 - 0.50 * slen)) + sgold * (0.12 + 0.18 * ca * (1.0 - 0.45 * slen))));
      hc = mix(hc, mix(bh * 0.52, mix(vec3(0.06, 0.04, 0.025), vec3(0.068, 0.047, 0.029), ca), ss01(0.07, 0.20, bl)), ib);
      sp.albedo = clamp(mix(hc, vec3(0.013, 0.011, 0.010), il), vec3(0.008), vec3(0.90));
    }
    sp.roughness = (m == 206u) ? 0.58 : clamp(uHairParams.z + 0.04 * dk + 0.05 * svar, 0.16, 0.46); sp.spec_weight = (m == 206u) ? 0.26 : ((0.40 + 0.06 * ca_fl) * (1.0 - 0.50 * dk)); sp.cc_weight = ca_fl; return sp;
  }
  if ((m >= 188u && m <= 193u) || m == 47u) {
    sp.cls = 4; vec4 c4 = (m == 188u || m == 189u) ? uClothColor0 : ((m == 190u || m == 191u) ? uClothColor1 : ((m == 192u) ? uClothColor2 : ((m == 193u) ? uClothColor3 : vec4(0.14, 0.16, 0.20, 0.35))));
    vec3 c = c4.xyz; vec3 ot, ob; build_onb(hit.n_shade, ot, ob);
    bool has_wuv = (hit.uv.x >= 1.99); float wsat = has_wuv ? clamp01(hit.uv.x - 2.0) : 0.0, aod = has_wuv ? mix(hit.ao, max(hit.ao, 0.90), wsat) : hit.ao;
    float wv = 0.5 + 0.5 * sin((hit.pos.x + hit.pos.z) * 520.0) * sin(hit.pos.y * 520.0), fn = vnoise3(hit.pos * 90.0) - 0.5;
    if ((m == 190u || m == 193u) && c4.w > 0.01 && c4.w < 0.12) {
      bool itrim = (m == 193u), idark = (luma3(c) < 0.25);
      float g_ao = (!idark && (!hit.front_face || dot(hit.n_geom, wo) < 0.30)) ? max(aod, 0.88) : aod;
      float wk = sin(hit.pos.x * 3200.0 + hit.pos.z * 2400.0), ck = sin(hit.pos.y * 3800.0), st = vnoise3(hit.pos * 28.0) - 0.5, su = vnoise3(vec3(hit.pos.x * 16.0, hit.pos.y * 46.0, hit.pos.z * 16.0)) - 0.5;
      float cb = itrim ? (1.0 - ss01(0.905, 0.952, g_ao)) : 0.0;
      float cs = cb * ss01(0.28, 0.78, sin((hit.pos.x + hit.pos.y + hit.pos.z) * 1450.0));
      float ct = clamp01((0.946 - g_ao) / 0.16), att = itrim ? 0.22 : 0.24;
      float msh = 1.0 + 0.014 * st + 0.009 * wk * ck + (idark ? (-0.045 * cs) : (0.014 * cs - 0.016 * cb));
      sp.bump_n = safe_norm(hit.n_shade + ot * (wk * 0.018 + st * 0.015 + cs * 0.052) + ob * (ck * 0.012 + su * 0.024 + st * 0.010));
      sp.albedo = idark ? clamp(c * (0.78 + 0.22 * g_ao) * msh, vec3(0.008), vec3(0.92)) : clamp(c * ((itrim ? 0.982 : 1.0) * vec3(1.022, 1.044, 1.078)) * (vec3(1.0) - vec3(att, att * 0.93, att * 0.80) * ct) * msh, vec3(0.008), vec3(0.945));
      sp.ior = 1.53; sp.roughness = clamp((itrim ? 0.42 : (idark ? 0.35 : 0.33)) + 0.10 * ct - 0.045 * cs + 0.015 * wk, 0.26, 0.56);
      sp.spec_weight = (itrim ? 0.31 : (idark ? 0.45 : 0.48)) * (1.0 - 0.30 * ct) + 0.09 * cs; sp.cc_weight = itrim ? (0.06 + 0.05 * cs) : ((idark ? 0.14 : 0.13) * (1.0 - 0.62 * ct)); sp.cc_rough = itrim ? 0.32 : 0.27;
      sp.sheen_weight = itrim ? 0.26 : 0.34; sp.sheen_tint = idark ? mix(sp.albedo, vec3(0.14, 0.22, 0.42), 0.52) : vec3(0.94, 0.96, 0.99);
    } else {
      sp.bump_n = safe_norm(hit.n_shade + ot * ((wv - 0.5) * 0.06) + ob * (fn * 0.05));
      sp.albedo = clamp(c * (0.90 + 0.14 * wv + 0.12 * fn) * (0.72 + 0.28 * aod), vec3(0.01), vec3(0.92));
      sp.roughness = (m == 189u || m == 191u) ? 0.86 : 0.78; sp.spec_weight = 0.16; sp.sheen_weight = (m == 189u || m == 191u) ? 0.42 : 0.28; sp.sheen_tint = mix(sp.albedo, vec3(0.92), 0.35);
    }
    // Clamp grazing cloth shading normals cleanly into the viewer & geometric front hemisphere (zero silhouette blackouts).
    float b_ndv = dot(sp.bump_n, wo), b_ndg = dot(sp.bump_n, hit.n_geom);
    if (b_ndv < 0.14 || b_ndg < 0.45) {
      float pull = max(1.0 - ss01(0.02, 0.18, b_ndv), 1.0 - ss01(0.35, 0.55, b_ndg));
      sp.bump_n = safe_norm(mix(sp.bump_n, hit.n_geom, clamp01(pull)));
      if (dot(sp.bump_n, wo) < 0.04) sp.bump_n = hit.n_geom;
    }
    if (has_wuv && wsat > 0.002) {
      float se = clamp01(wsat + ((fbm3(hit.pos * 165.0 + vec3(2.3, 5.1, 1.7)) - 0.5) * 0.12 + (wv - 0.5) * 0.05) * ss01(0.015, 0.14, wsat) * (1.0 - ss01(0.82, 0.99, wsat)));
      if (se > 0.001) {
        float bw = clamp01(hit.uv.y), aw = clamp01(-hit.uv.y), cw = clamp01(1.0 - bw - aw), sp0 = max(1e-5, se), sd = pow(sp0, 0.76), gl = ss01(0.16, 0.94, se);
        vec3 clr_a = sp.albedo * mix(1.0, 0.56, sd) * mix(vec3(1.0), mix(vec3(0.96, 0.97, 0.99), vec3(0.96, 0.84, 0.77), ss01(0.55, 0.85, luma3(sp.albedo))), sd * 0.88);
        vec3 bld_a = sp.albedo * exp(-vec3(2.15, 5.65, 5.45) * pow(sp0, 0.82)) * mix(1.0, 0.54, ss01(0.52, 1.0, se));
        vec3 amb_a = sp.albedo * exp(-vec3(0.45, 0.72, 2.35) * pow(sp0, 0.80)) * mix(1.0, 0.74, sd);
        sp.albedo = clamp(clr_a * cw + bld_a * bw + amb_a * aw, vec3(0.006), vec3(0.94));
        sp.roughness = mix(sp.roughness, mix(0.20, 0.13, bw), gl); sp.ior = mix(sp.ior, mix(1.34, 1.39, bw), gl); sp.sheen_weight *= (1.0 - 0.86 * se);
        sp.spec_weight = mix(sp.spec_weight, mix(0.42, 0.64, bw), gl); sp.cc_weight = max(sp.cc_weight, mix(0.52, 0.82, bw) * ss01(0.28, 0.96, se)); sp.cc_rough = mix(sp.cc_rough, mix(0.095, 0.045, bw), gl);
      }
    }
    return sp;
  }
  if (m == 194u) { float gr = vnoise3(hit.pos * 150.0) - 0.5; sp.albedo = clamp(vec3(0.14, 0.075, 0.042) * (0.86 + 0.24 * gr) * (0.76 + 0.24 * hit.ao), vec3(0.01), vec3(0.55)); sp.roughness = clamp(0.44 + 0.10 * gr, 0.26, 0.64); sp.spec_weight = 0.48; sp.ior = 1.48; return sp; }
  if (m == 195u || m == 21u || m == 23u || m == 25u || m == 28u) { sp.cls = 5; sp.albedo = (m == 23u) ? vec3(0.86, 0.68, 0.28) : vec3(0.74, 0.76, 0.80); sp.roughness = 0.26; return sp; }
  if (m == 45u || m == 197u) {
    sp.cls = 6; bool huv = ((hit.uv.x + hit.uv.y) > 0.002); float nu = huv ? clamp01(hit.uv.x) : 0.5, nv = huv ? clamp01(hit.uv.y) : 0.5;
    float tip = ss01(0.80, 0.96, nv), lazy_lun = (1.0 - ss01(0.06, 0.22, nv)) * (1.0 - ss01(0.24, 0.48, abs(nu - 0.5))), ma = clamp(exp(-2.2 * (((uSkinFlags.w >= 0.5) ? clamp(uSkinPigment.x, 0.014, 0.46) : 0.056) - 0.045)), 0.42, 1.08);
    vec3 nc = mix(mix(vec3(0.44, 0.26, 0.21) * ma, vec3(0.55, 0.385, 0.315) * (0.45 + 0.55 * ma), lazy_lun * 0.28), vec3(0.64, 0.54, 0.46) * (0.68 + 0.32 * ma), tip * 0.42);
    float cut_n = (1.0 - ss01(0.0, 0.12, nv)) * 0.18; sp.albedo = clamp(nc * (0.86 + 0.14 * clamp01(hit.ao)) * (1.0 - cut_n), vec3(0.08), vec3(0.80));
    sp.ior = 1.52; sp.roughness = 0.25; sp.spec_weight = 0.34; sp.cc_weight = 0.34; sp.cc_rough = 0.095; sp.sheen_weight = 0.0; return sp;
  }
  if (m == 44u || m == 201u || m == 202u || m == 203u) {
    sp.cls = 6; sp.albedo = ((m == 44u) ? vec3(0.76, 0.44, 0.42) : vec3(0.60, 0.26, 0.28)) * (0.74 + 0.26 * hit.ao);
    sp.roughness = 0.18; sp.cc_weight = 0.72; sp.cc_rough = 0.05; sp.ior = 1.38;
    if (m == 44u && hit.ao < 0.88) { float sss_w = 1.0; applyWetFilmToSkinFull(make_bf_preset(11, 0.15), 0.45, 0.16, 0.60, sp.albedo, sp.roughness, sp.cc_weight, sp.cc_rough, sp.ior, sss_w); }
    return sp;
  }
  if (m == 3u) { sp.cls = 6; sp.albedo = vec3(0.56, 0.50, 0.40) * (0.74 + 0.26 * hit.ao); sp.roughness = 0.15; sp.cc_weight = 0.76; sp.cc_rough = 0.04; sp.ior = 1.62; return sp; }
  if (m == 0u || m == 2u || m == 18u) { sp.albedo = vec3(0.76, 0.71, 0.60) * (0.74 + 0.26 * hit.ao); sp.roughness = 0.46; return sp; }
  if (m == 40u || m == 184u) {
    sp.cls = 1; vec3 q = hit.pos * 155.0 + vec3(fbm3(hit.pos * 28.0) * 0.65, 0.0, 0.0);
    float c0 = voronoi_cell3(q), sept = 1.0 - ss01(0.02, 0.18, c0), dome = sqrt(clamp01(c0 * 1.40)) * (1.0 - sept * 0.35);
    vec3 ot, ob; build_onb(hit.n_shade, ot, ob);
    sp.bump_n = safe_norm(hit.n_shade - ot * ((voronoi_cell3(q + ot * 0.18) - c0) * 0.24) - ob * ((voronoi_cell3(q + ob * 0.18) - c0) * 0.24));
    vec3 lc = mix(vec3(0.62, 0.36, 0.065), vec3(0.93, 0.72, 0.20), dome * 0.66 + fbm3(hit.pos * 64.0) * 0.34);
    sp.albedo = clamp(mix(lc, vec3(0.84, 0.65, 0.52), sept * 0.42) * (0.74 + 0.26 * hit.ao), vec3(0.02), vec3(0.96));
    sp.sss_mfp = vec3(0.0038, 0.0022, 0.00055); sp.roughness = mix(0.42, 0.18, dome * (1.0 - sept));
    sp.ior = 1.44; sp.spec_weight = 0.38; sp.cc_weight = 0.78 * dome * (1.0 - sept * 0.65); sp.cc_rough = 0.042; return sp;
  }
  if (m == 33u || m == 32u || m == 37u || m == 38u) {
    bool ret = (m == 33u); float fn = fbm3(hit.pos * 240.0) * 0.62 + (0.5 + 0.5 * sin(dot(hit.pos, hit.fiber) * 1650.0)) * 0.38;
    sp.cls = ret ? 1 : 6;
    vec3 clo = ret ? vec3(0.82, 0.62, 0.57) : ((m == 38u) ? vec3(0.82, 0.83, 0.87) : vec3(0.80, 0.76, 0.71));
    vec3 chi = ret ? vec3(0.93, 0.78, 0.72) : ((m == 38u) ? vec3(0.94, 0.94, 0.96) : vec3(0.91, 0.88, 0.83));
    sp.albedo = clamp(mix(clo, chi, fn) * (0.74 + 0.26 * hit.ao), vec3(0.04), vec3(0.96));
    sp.sss_mfp = ret ? vec3(0.0026, 0.0011, 0.0007) : vec3(0.0020, 0.0014, 0.0011);
    sp.roughness = ret ? 0.28 : 0.21; sp.ior = 1.41; sp.spec_weight = 0.42; sp.cc_weight = ret ? 0.66 : 0.78; sp.cc_rough = 0.046;
    float sss_w = 1.0; applyWetFilmToSkinFull(make_bf_preset(6, 0.12), 0.55, 0.14, 0.50, sp.albedo, sp.roughness, sp.cc_weight, sp.cc_rough, sp.ior, sss_w);
    return sp;
  }
  if (m == 36u || m == 39u || m == 100u || m == 111u) {
)GLSL"
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
R"GLSL(    if (m == 100u && hit.ao > 0.92) {
      BioFluidOptics mf = make_bf_preset(36, 0.35);
      sp.cls = 6; sp.albedo = mf.scatterTint * 0.48; sp.roughness = mf.roughness; sp.ior = mf.ior; sp.spec_weight = 0.55; sp.cc_weight = 0.96; sp.cc_rough = 0.024; return sp;
    }
)GLSL"
#endif
R"GLSL(    sp.cls = 6; vec3 ot, ob; build_onb(hit.n_shade, ot, ob);
    vec3 tf = (dot(hit.fiber, hit.fiber) > 0.25) ? safe_norm(hit.fiber - hit.n_shade * dot(hit.fiber, hit.n_shade)) : ot;
    vec3 bf = safe_norm(cross(hit.n_shade, tf)); float sph = dot(hit.pos, bf) * 1950.0 + fbm3(hit.pos * 48.0) * 3.2; float sh = 0.5 + 0.5 * sin(sph);
    sp.bump_n = safe_norm(hit.n_shade + bf * (cos(sph) * 0.11));
    sp.albedo = clamp(mix(vec3(0.26, 0.036, 0.038), vec3(0.56, 0.115, 0.115), sh * 0.65 + fbm3(hit.pos * 54.0) * 0.35) * (0.72 + 0.28 * hit.ao), vec3(0.01), vec3(0.88));
    sp.roughness = 0.24 - 0.05 * sh; sp.ior = 1.39; sp.spec_weight = 0.46; sp.cc_weight = 0.84; sp.cc_rough = 0.036; return sp;
  }
  if (m == 101u || m == 102u || m == 35u || m == 26u) {
    sp.cls = 6;
    if (m == 26u) { BioFluidOptics ps = make_bf_preset(8, 0.96); sp.albedo = clamp(ps.scatterTint * (0.78 + 0.22 * hit.ao), vec3(0.04), vec3(0.92)); sp.roughness = 0.14; sp.ior = ps.ior; sp.cc_weight = 0.88; sp.cc_rough = 0.042; return sp; }
    bool icl = (m == 35u); float dry = icl ? ((hit.uv.x > 0.002) ? clamp01(hit.uv.x) : 0.38) : 0.0;
    float sp2 = (m == 101u) ? 0.96 : ((m == 102u) ? 0.08 : (0.18 * (1.0 - dry)));
    BioFluidOptics bl = make_bf_preset(10, sp2);
    vec3 wbl = (m == 101u) ? vec3(0.22, 0.005, 0.004) : vec3(0.078, 0.0025, 0.0035);
    vec3 fib = vec3(0.14, 0.014, 0.016), scb = vec3(0.068, 0.016, 0.013) * (0.82 + 0.36 * fbm3(hit.pos * 180.0));
    sp.albedo = clamp(((dry < 0.5) ? mix(wbl, fib, dry * 2.0) : mix(fib, scb, (dry - 0.5) * 2.0)) * (0.78 + 0.22 * hit.ao), vec3(0.006), vec3(0.75));
    sp.roughness = icl ? ((dry < 0.5) ? mix(0.045, 0.21, dry * 2.0) : mix(0.21, 0.62, (dry - 0.5) * 2.0)) : (0.018 + 0.006 * (1.0 - sp2));
    sp.ior = bl.ior; sp.spec_weight = (icl ? 0.55 : 0.92) * (1.0 - 0.65 * dry); sp.cc_weight = icl ? clamp01(0.95 * (1.0 - dry) * (1.0 - 0.35 * dry)) : 0.98; sp.cc_rough = 0.015 + 0.42 * dry * dry; return sp;
  }
  sp.albedo = vec3(0.64, 0.52, 0.46) * (0.74 + 0.26 * hit.ao); return sp;
}
)GLSL";

#include "render/pathtracer/pt_gpu_apartment.inl"

constexpr const char* kGlslPart4 = R"GLSL(
bool is_white_swim_gpu(SurfProps sp, HitInfo hit) {
  return (sp.cls == 4) && (hit.mat_id == 190u || hit.mat_id == 193u) && (min(sp.albedo.x, min(sp.albedo.y, sp.albedo.z)) > 0.48);
}
vec3 eval_bsdf_direct(SurfProps sp, HitInfo hit, vec3 wo, vec3 wi, bool skip_sss_diff) {
  vec3 n = sp.bump_n; float ndl = dot(n, wi), ndv = max(1e-4, dot(n, wo));
  if (sp.cls == 2) {
    if (hit.mat_id == 244u) return eval_arch_glass_direct(sp, hit, wo, wi);
    if (hit.mat_id == 200u || hit.mat_id == 196u) {
      if (ndl <= 0.0) return vec3(0.0);
      vec3 h = safe_norm(wo + wi); float f0 = sq((sp.ior - 1.0) / (sp.ior + 1.0)), a = max(0.004, sp.roughness * sp.roughness);
      return vec3(schlick(max(0.0, dot(wo, h)), f0) * min(18.0, ggx_d(max(0.0, dot(n, h)), a) * smith_g(ndv, ndl, a)) * ndl);
    }
    BioFluidOptics bf;
    if (!resolve_gpu_biofluid(hit.mat_id, hit.uv, 0.0, bf)) bf = make_bf_preset(0, 0.0);
    float pm = max(0.00015, bf.filmThicknessMm * 0.001 * (0.45 + 1.35 * clamp01(hit.ao)));
    vec3 bsp, btr, bsc; float bfr;
    evalBioFluidSurfaceBsdf(bf, n, wo, wi, pm, vec3(0.0), vec3(0.0), vec3(1.0), bsp, btr, bsc, bfr);
    vec3 dir_c = bsc;
    if (ndl > 0.0) {
      vec3 h = safe_norm(wo + wi); float al = max(0.0032, bf.roughness * bf.roughness);
      float fm = evalBioFluidFresnel(max(0.0, dot(wo, h)), bf.ior);
      dir_c += vec3(min(34.0, bfGgxNdf(max(0.0, dot(n, h)), al) * bfSmithGgxVis(ndv, ndl, al) * fm * ndl));
    }
    if (hit.mat_id == 205u && hit.front_face && bf.turbidity < 0.28) {
      float idr = ((hit.uv.x + hit.uv.y) <= 0.002 || hit.uv.x > 1.5) ? 1.0 : max(0.42, ss01(0.28, 0.80, hit.uv.y));
      float opp = ss01(0.38, -0.52, ndl), fwd = ss01(-0.15, 0.82, dot(-wo, wi));
      float db = ss01(0.04, 0.56, ndv) * (0.35 + 0.65 * pow(max(1e-5, 1.0 - ndv), 1.25));
      dir_c += sp.albedo * vec3(0.98, 0.86, 0.76) * (idr * (0.74 * opp + 0.26 * fwd) * db * (1.0 - bfr) * (1.0 - bf.turbidity) * 0.78);
    }
    return dir_c;
  }
  if (sp.cls == 3) {
    vec3 t = hit.fiber; float sti = clamp(dot(wi, t), -0.999, 0.999), sto = clamp(dot(wo, t), -0.999, 0.999);
    float th_h = 0.5 * (asin(sti) + asin(sto)), ctd = max(0.15, cos(0.5 * (asin(sti) - asin(sto))));
    vec3 wip = wi - t * sti, wop = wo - t * sto; float lip = length(wip), lop = length(wop);
    float cphi = (lip > 1e-4 && lop > 1e-4) ? clamp(dot(wip, wop) / (lip * lop), -1.0, 1.0) : 0.0;
    float chphi = sqrt(max(0.0, 0.5 * (1.0 + cphi))), bl = luma3(sp.albedo), dk = 1.0 - ss01(0.025, 0.110, bl), bl_ms = ss01(0.08, 0.28, bl), cg = ss01(0.32, 0.66, hit.ao);
    float wrap = clamp01((ndl + 0.45) / 1.45), br = clamp(0.165 + 0.165 * sp.roughness, 0.165, 0.31);
    float r_l = exp(-sq((th_h + 0.056) / br)), tt_l = exp(-sq((th_h - 0.028) / (br * 1.10))), trt_l = exp(-sq((th_h - 0.084) / clamp(br * 1.58 + 0.03, 0.27, 0.50)));
    float az_r = 0.72 * exp(-(1.0 - chphi) / max(0.04, 0.78 * br * br)) + 0.28 * chphi * chphi, dtt = clamp01(0.5 * (1.0 - cphi));
    float az_tt = 0.64 * pow(max(1e-6, dtt), 1.45) + 0.36 * dtt, az_trt = 0.28 + 0.72 * pow(max(1e-6, chphi), 2.8);
    float himp = (hit.uv.y >= 1.5) ? clamp(hit.uv.x, -0.98, 0.98) : 0.44, fker = schlick(sqrt(max(0.02, 1.0 - himp * himp)) * ctd, 0.0465), ttr = (1.0 - fker) * (1.0 - fker);
    vec3 sa = max(vec3(0.008), sp.albedo); float ca = clamp01(sp.cc_weight);
    vec3 r_s = mix(sp.albedo, mix(mix(vec3(0.42, 0.40, 0.37), vec3(0.46, 0.455, 0.445), ca), vec3(0.17, 0.15, 0.14), dk), 0.38 + 0.36 * cg) * ((0.36 + 1.95 * fker) * (0.26 + 0.74 * cg) * r_l * az_r * (0.34 + 0.66 * max(0.0, ndl)) / max(0.44, ctd));
    vec3 tt_s = (pow(sa, vec3(0.45 + 0.25 * dk)) * vec3(1.0, 0.95 + 0.02 * ca, 0.78 + 0.12 * ca)) * (1.16 * ttr * tt_l * az_tt * (0.74 + 0.90 * ss01(0.68, 0.96, hit.ao)) * (0.26 + 0.72 * cg) * ss01(0.285, 0.355, hit.ao));
    vec3 trt_s = (pow(sa, vec3(0.95 + 0.25 * dk)) * vec3(1.18 - 0.12 * ca, 1.10 - 0.06 * ca, 0.90 + 0.08 * ca)) * (1.05 * ttr * (0.68 + 2.2 * fker) * trt_l * az_trt * wrap * (0.38 + 0.62 * cg));
    vec3 ds = (sp.albedo / max(vec3(0.32), vec3(1.0) - vec3(0.62, 0.58, 0.50) * sp.albedo * sp.albedo)) * (kInvPi * ((0.30 + 0.22 * bl_ms) * wrap + (0.16 + 0.22 * bl_ms) * ss01(0.38, 0.92, hit.ao)));
    float vel_d = (sp.roughness > 0.50) ? 0.24 : 1.0, vel_tt = (sp.roughness > 0.50) ? 0.42 : 1.0;
    float hsp = clamp(sp.spec_weight * 2.5, 0.08, 1.0);
    return clamp((ds + (r_s + trt_s) * hsp) * vel_d + tt_s * (hsp * vel_tt), vec3(0.0), vec3(3.2));
  }
  bool ws_cloth = is_white_swim_gpu(sp, hit);
  if (ndl <= 0.0) {
    if (ws_cloth) {
      float g_ndl = dot(hit.n_geom, wi);
      float trans_w = max(0.0, -ndl) * 0.42 + max(0.0, g_ndl + 0.18) * 0.34;
      return sp.albedo * (kInvPi * trans_w);
    }
    return vec3(0.0);
  }
  float ndl_diff = ws_cloth ? max(ndl, clamp01(dot(hit.n_geom, wi) * 0.85 + 0.08)) : ndl;
  vec3 h = safe_norm(wo + wi); float ndh = max(0.0, dot(n, h)), vdh = max(0.0, dot(wo, h));
  if (sp.cls == 5) {
    float a = max(0.02, sp.roughness * sp.roughness), m = clamp01(1.0 - vdh), m5 = m * m * m * m * m;
    return (sp.albedo + (vec3(1.0) - sp.albedo) * m5) * (ggx_d(ndh, a) * smith_g(ndv, ndl, a) * ndl * ggx_ms_gain(ndv, sp.roughness, luma3(sp.albedo)));
  }
  bool apt_skin = (sp.cls == 1) && (uFlagsSeed.z == 4u || uFlagsSeed.y == 8u);
  float f0 = sq((sp.ior - 1.0) / (sp.ior + 1.0));
  float F = (apt_skin ? apt_skin_fresnel(vdh, f0, sp.roughness) : schlick(vdh, f0)) * sp.spec_weight;
  float a = max(0.02, sp.roughness * sp.roughness);
  float spec = ggx_d(ndh, a) * smith_g(ndv, ndl, a) * F * ggx_ms_gain(ndv, sp.roughness, f0);
  vec3 out_c = (skip_sss_diff && sp.cls == 1) ? vec3(spec * ndl) : (sp.albedo * ((1.0 - clamp01(F)) * kInvPi * ndl_diff) + vec3(spec * ndl));
  if (sp.cc_weight > 0.01) {
    float ac = max(0.0012, sp.cc_rough * sp.cc_rough);
    float Fc = (apt_skin ? apt_skin_fresnel(vdh, 0.022, sp.cc_rough) : schlick(vdh, 0.022)) * sp.cc_weight;
    out_c = out_c * (1.0 - clamp01(Fc)) + vec3(ggx_d(ndh, ac) * smith_g(ndv, ndl, ac) * Fc * ggx_ms_gain(ndv, sp.cc_rough, 0.022) * ndl);
  }
  if ((sp.cls == 4 || sp.cls == 1) && sp.sheen_weight > 0.01) {
    float sh_cap = apt_skin ? 0.16 : 0.50;
    out_c += sp.sheen_tint * min(sh_cap, charlie_d(ndh, max(0.25, sp.roughness)) * sp.sheen_weight * 0.23 * ndl);
  }
  return out_c;
}
bool sample_bsdf(SurfProps sp, HitInfo hit, vec3 wo, inout uint rng, out vec3 out_wi, out vec3 out_w, out bool out_spec, out bool out_sss) {
  out_spec = false; out_sss = false; vec3 n = sp.bump_n; float ndv = max(1e-4, dot(n, wo));
  if (sp.cls == 2) {
    if (hit.mat_id == 244u) return sample_arch_glass_scatter(sp, hit, wo, rng, out_wi, out_w, out_spec);
    bool is_men = (hit.mat_id == 198u), is_corn = (hit.mat_id == 200u), is_lens = (hit.mat_id == 196u);
    bool is_bf = !is_men && !is_corn && !is_lens;
    out_spec = !is_bf || (sp.turbidity < 0.25);
    if (!hit.front_face && (is_men || is_corn)) { out_wi = -wo; out_w = vec3(1.0); return true; }
    float ei = hit.front_face ? 1.0 : sp.ior, et = hit.front_face ? sp.ior : 1.0, eta = ei / et;
    if (is_bf) {
      float fe = evalBioFluidFresnelInterface(ndv, ei, et), s2t = eta * eta * max(0.0, 1.0 - ndv * ndv);
      bool idr = (hit.mat_id == 205u);
      if (!hit.front_face && idr) { out_wi = -wo; out_w = sp.albedo * (1.0 - 0.18 * fe * fe); return true; }
      bool tir = (s2t >= 1.0); float pr = tir ? 1.0 : clamp(max(fe, 0.22), 0.16, 0.94);
      if (tir || rng_f(rng) < pr) {
        vec3 hf = (sp.roughness > 0.012) ? sample_ggx_vndf(n, wo, sp.roughness, rng_f(rng), rng_f(rng)) : n;
        out_wi = safe_norm(reflect(-wo, hf)); if (dot(out_wi, hit.n_geom) <= 0.0) out_wi = safe_norm(reflect(-wo, hit.n_geom));
        out_w = vec3(tir ? 0.96 : min(1.45, fe / max(1e-4, pr)));
      } else {
        vec3 refr = safe_norm((-wo) * eta + n * (eta * ndv - sqrt(max(0.0, 1.0 - min(0.999, s2t)))));
        float wt = min(1.12, (1.0 - fe) / max(0.06, 1.0 - pr)), pm = (sp.turbidity > 0.10) ? clamp01(sp.turbidity * 0.78) : 0.0;
        if (pm > 0.0 && rng_f(rng) < pm) { out_spec = false; out_wi = sample_hg(refr, sp.g_hg, rng_f(rng), rng_f(rng)); out_w = clamp(sp.scatter_tint * wt, vec3(0.02), vec3(1.10)); }
        else { out_wi = safe_norm(mix(-wo, refr, idr ? (0.55 + 0.40 * clamp01(hit.ao)) : 0.92)); out_w = clamp(sp.albedo * wt, vec3(0.02), vec3(1.10)); }
        if (dot(out_wi, hit.n_geom) >= -0.005) out_wi = -wo;
      }
      return true;
    }
    float f0 = sq((sp.ior - 1.0) / (sp.ior + 1.0)), rim = is_corn ? clamp01(hit.ao * 1.15) : 1.0;
    float F = min(schlick(ndv, f0), is_men ? 0.24 : 0.65) * rim, s2t = eta * eta * max(0.0, 1.0 - ndv * ndv);
    bool tir = (s2t > 1.0) && !is_men && !is_corn;
    float pr = tir ? 1.0 : ((F > 0.002 && hit.front_face) ? clamp(max(F, is_men ? 0.08 : 0.26), 0.02, 0.88) : 0.0);
    if (tir || (pr > 0.0 && rng_f(rng) < pr)) {
      out_wi = safe_norm(reflect(-wo, n)); out_w = vec3(tir ? 1.0 : min(1.42, (F * (is_corn ? 1.18 : 1.12)) / max(1e-4, pr)));
    } else {
      vec3 refr = safe_norm((-wo) * eta + n * (eta * ndv - sqrt(max(0.0, 1.0 - min(0.999, s2t)))));
      out_wi = is_men ? (-wo) : safe_norm(mix(-wo, refr, 0.92 * rim)); out_w = sp.albedo * min(1.08, (1.0 - F) / max(0.08, 1.0 - pr));
    }
    return true;
  }
  if (sp.cls == 5) {
    out_spec = (sp.roughness < 0.15); if (sp.roughness < 0.035) return sample_mirror_scatter(sp, hit, wo, rng, out_wi, out_w);
    vec3 h = sample_ggx_vndf(n, wo, sp.roughness, rng_f(rng), rng_f(rng));
    out_wi = safe_norm(reflect(-wo, h)); if (dot(out_wi, hit.n_geom) <= 0.0) return false;
    float vdh = max(1e-4, dot(wo, h)), ndl = max(1e-4, dot(n, out_wi)), a = max(0.012, sp.roughness * sp.roughness), m = clamp01(1.0 - vdh);
    out_w = (sp.albedo + (vec3(1.0) - sp.albedo) * (m * m * m * m * m)) * (smith_g1(ndl, a) * ggx_ms_gain(ndv, sp.roughness, luma3(sp.albedo))); return true;
  }
  if (sp.cls == 3) {
    float u = rng_f(rng), hl = luma3(sp.albedo), dks = 1.0 - ss01(0.022, 0.095, hl), bls = ss01(0.038, 0.200, hl), ca = clamp01(sp.cc_weight), slen = ss01(0.56, 0.92, hit.ao);
    vec3 tf = hit.fiber, wop = wo - tf * dot(wo, tf), ncyl = (dot(wop, wop) > 1e-8) ? safe_norm(wop) : n;
    if (sp.roughness > 0.50) {
      if (u < 0.82) {
        out_wi = safe_norm(mix(-wo, sample_hg(-wo, 0.86, rng_f(rng), rng_f(rng)), 0.28));
        out_w = mix(vec3(0.94, 0.91, 0.87), vec3(0.98, 0.96, 0.93), bls);
      } else {
        out_wi = sample_cosine_hemi(ncyl, rng_f(rng), rng_f(rng));
        out_w = clamp(sp.albedo * 1.05, vec3(0.35), vec3(0.96));
      }
      return true;
    }
    float vel = 1.0;
    if (u < 0.26) {
      vec3 h = sample_ggx_vndf(safe_norm(ncyl - tf * 0.056), wo, clamp(0.14 + 0.44 * sp.roughness, 0.14, 0.32), rng_f(rng), rng_f(rng));
      out_wi = safe_norm(reflect(-wo, h)); out_w = mix(sp.albedo, mix(mix(vec3(0.86, 0.80, 0.70), vec3(0.88, 0.86, 0.83), ca), vec3(0.32, 0.30, 0.28), dks), 0.24 * (1.0 - 0.5 * dks)) * vel;
    } else if (u < 0.46) {
      vec3 h = sample_ggx_vndf(safe_norm(ncyl + tf * 0.084), wo, clamp(0.20 + 0.62 * sp.roughness, 0.20, 0.42), rng_f(rng), rng_f(rng));
      out_wi = safe_norm(reflect(-wo, h)); float trts = (1.08 + 0.14 * bls) * vel; vec3 sa = max(vec3(0.008), sp.albedo);
      out_w = vec3(pow(sa.x, 1.02), pow(sa.y, 1.08 - 0.015 * ca) * (0.94 + 0.015 * ca), pow(sa.z, 1.18 - 0.03 * ca) * (0.80 + 0.04 * ca)) * trts;
    } else if (u < 0.74) {
      out_wi = sample_hg(-wo, 0.62 + 0.10 * dks, rng_f(rng), rng_f(rng));
      out_w = sqrt(max(vec3(0.008), sp.albedo)) * vec3(1.0, 0.92 + 0.03 * ca, 0.78 + 0.11 * ca) * ((0.88 + 0.14 * bls) * (1.0 - 0.34 * dks) * vel);
    } else {
      out_wi = sample_cosine_hemi(ncyl, rng_f(rng), rng_f(rng));
      out_w = mix(sp.albedo * 0.94, sqrt(max(vec3(0.008), sp.albedo)) * mix(vec3(0.94, 0.84, 0.68), vec3(0.92, 0.84, 0.69), ca), bls * (0.84 - 0.20 * ca * (1.0 - slen))) * vel;
    }
    return true;
  }
  float f0 = sq((sp.ior - 1.0) / (sp.ior + 1.0));
  bool apt_skin = (sp.cls == 1) && (uFlagsSeed.z == 4u || uFlagsSeed.y == 8u);
  float f_ndv = apt_skin ? apt_skin_fresnel(ndv, f0, sp.roughness) : schlick(ndv, f0);
  float fc_ndv = apt_skin ? apt_skin_fresnel(ndv, 0.022, sp.cc_rough) : schlick(ndv, 0.022);
  float fv = clamp01(f_ndv * sp.spec_weight + sp.cc_weight * 0.72 * fc_ndv);
  bool wet_liq = (sp.cls == 6 && sp.cc_weight > 0.92 && sp.cc_rough < 0.025);
  float ps = clamp(fv, wet_liq ? 0.16 : ((sp.cls == 1) ? 0.08 : 0.04), apt_skin ? 0.24 : (wet_liq ? 0.88 : 0.72));
  if (rng_f(rng) < ps) {
    float pcc = wet_liq ? 0.85 : ((sp.cc_weight > 0.06) ? clamp(sp.cc_weight * 1.45, 0.16, 0.58) : 0.0);
    float reff = (pcc > 0.0 && rng_f(rng) < pcc) ? sp.cc_rough : sp.roughness; out_spec = (reff < 0.12);
    vec3 h = sample_ggx_vndf(n, wo, reff, rng_f(rng), rng_f(rng)); out_wi = safe_norm(reflect(-wo, h));
    if (dot(out_wi, hit.n_geom) <= 0.0) out_wi = safe_norm(reflect(-wo, hit.n_geom));
    if (dot(out_wi, hit.n_geom) <= 0.0) {
      if (sp.cls == 4) { out_spec = false; out_wi = sample_cosine_hemi(hit.n_geom, rng_f(rng), rng_f(rng)); out_w = clamp(sp.albedo, vec3(0.0), vec3(0.98)); return true; }
      return false;
    }
    float vdh = max(1e-4, dot(wo, h)), ndl = max(1e-4, dot(n, out_wi)), ae = max(0.0015, reff * reff);
    float f_vdh = apt_skin ? apt_skin_fresnel(vdh, f0, reff) : schlick(vdh, f0);
    float fc_vdh = apt_skin ? apt_skin_fresnel(vdh, 0.022, sp.cc_rough) : schlick(vdh, 0.022);
    float fh = clamp01(f_vdh * sp.spec_weight + sp.cc_weight * 0.72 * fc_vdh);
    out_w = vec3(clamp((fh * smith_g1(ndl, ae) * ggx_ms_gain(ndv, reff, f0)) / ps, 0.05, apt_skin ? 0.78 : ((sp.cls == 1) ? 1.15 : 1.35))); return true;
  }
  if (sp.cls == 1) { out_sss = true; out_w = vec3(clamp((1.0 - fv) / max(0.15, 1.0 - ps), 0.25, 1.15)); return true; }
  out_wi = sample_cosine_hemi(n, rng_f(rng), rng_f(rng));
  if (dot(out_wi, hit.n_geom) <= 0.02) out_wi = sample_cosine_hemi(hit.n_geom, rng_f(rng), rng_f(rng));
  vec3 ws_lift = is_white_swim_gpu(sp, hit) ? (vec3(0.06) * max(ss01(0.28, 0.0, ndv), hit.front_face ? 0.0 : 0.75)) : vec3(0.0);
  out_w = clamp(sp.albedo + ws_lift + ((sp.cls == 4 && sp.sheen_weight > 0.01) ? (sp.sheen_tint * (sp.sheen_weight * 0.22 * pow(max(1e-6, 1.0 - ndv), 2.5))) : vec3(0.0)), vec3(0.0), vec3(0.98));
  return true;
}
)GLSL";

constexpr const char* kGlslPart5 = R"GLSL(
void trace_single_path(
    Ray cam_ray, inout uint rng, inout uint rays,
    out vec3 out_rad, out vec3 out_spec, out vec3 out_alb, out vec3 out_nrm,
    out float out_dep, out float out_mask, out float out_prot, out float out_det) {
  Ray ray = cam_ray; vec3 th = vec3(1.0), rad = vec3(0.0), srad = vec3(0.0), hair_st = clamp(uHairColor.xyz, 0.02, 0.92);
  bool prev_spec = true, prev_eye = false, started_sspec = false, g_prim = false, m_prim = false, from_skin_spec = false;
  int max_b = clamp(uDimsBounces.z, 2, 8), b_lim = max_b, g_pass = 12, h_pass = 2, db = 0;
  bool do_floor = ((uFlagsSeed.w & 1u) != 0u) && (uFlagsSeed.z == 0u), do_sss = ((uFlagsSeed.w & 2u) != 0u);
  bool apt_mode = (uFlagsSeed.z == 4u || uFlagsSeed.y == 8u);
  out_alb = vec3(1.0); out_nrm = vec3(0, 0, 1); out_dep = 100.0; out_mask = 0.0; out_prot = 0.0; out_det = 0.0;

  for (int bounce = 0; bounce < b_lim; ++bounce) {
    HitInfo hit; bool hgeo = intersect_bvh(ray, 0xFFFFFFFFu, hit, rays);
    if (do_floor) { HitInfo fh; if (intersect_floor_plane(ray, uCamLensFloor.y, hgeo ? hit.t : ray.tmax, fh)) hit = fh; }
    if (!hit.hit) {
      vec3 env = (is_photo_studio_hdri() && (bounce > 0 || prev_eye)) ? eval_studio_photo_env(ray.d) : eval_hdri_env(ray.d);
      float esc = prev_eye ? (0.78 + 26.0 * ss01(0.966, 0.988, dot(ray.d, safe_norm(vec3(-0.36, 0.44, 0.82))))) : ((bounce == 0 || prev_spec) ? 1.0 : 0.72);
      vec3 env_c = th * env * esc;
      if (apt_mode && db >= 1 && !g_prim && !m_prim) env_c = apt_soft_clamp(env_c, from_skin_spec ? 0.85 : 2.4, from_skin_spec ? 1.65 : 4.6);
      if (started_sspec) srad += env_c; else rad += env_c;
      break;
    }
    SurfProps sp = eval_surface_props(hit, -ray.d);
    if (sp.cls == 6 && bounce >= 1) { sp.cc_rough = max(sp.cc_rough, 0.095); sp.roughness = max(sp.roughness, 0.22); }
    if (bounce == 0) {
      bool eye_s = (hit.mat_id == 200u || hit.mat_id == 198u || hit.mat_id == 43u); out_alb = eye_s ? vec3(1.0) : sp.albedo;
      float bdev = (sp.cls == 1) ? length(sp.bump_n - hit.n_shade) : 0.0;
      float snw = (uCamLensFloor.w > 55.0) ? 0.42 : (0.22 + 0.22 * ss01(0.12, 0.28, bdev));
      out_nrm = (sp.cls == 1) ? (apt_mode ? hit.n_shade : safe_norm(mix(hit.n_shade, sp.bump_n, snw))) : sp.bump_n;
      out_dep = hit.t; out_mask = (hit.mat_id == 255u || (hit.mat_id >= 220u && hit.mat_id <= 254u)) ? 0.5 : 1.0; out_prot = eye_s ? 1.0 : 0.0;
      g_prim = (hit.mat_id == 244u); m_prim = (hit.mat_id == 245u);
      out_det = (sp.cls == 3) ? ((hit.mat_id == 206u) ? 0.0 : ((hit.ao < 0.20 || hit.ao > 0.58) ? 1.0 : 0.55)) : ((sp.cls == 1 && !apt_mode) ? clamp01(ss01(0.13, 0.26, bdev) * 0.80) : 0.0);
    } else if (g_prim && hit.mat_id != 244u) {
      out_alb = sp.albedo; out_nrm = sp.bump_n; g_prim = false;
    } else if (m_prim && hit.mat_id != 245u) {
      out_alb = sp.albedo; out_nrm = (sp.cls == 1 && apt_mode) ? hit.n_shade : sp.bump_n; out_dep += hit.t; m_prim = false;
    } else if (bounce == 1 && prev_spec && sp.cls != 2 && out_mask > 0.8 && out_prot < 0.5 && !(hit.mat_id >= 220u && hit.mat_id <= 254u) && !started_sspec) {
      out_alb = sp.albedo;
    }
    if (sp.emissive.x > 0.0 || sp.emissive.y > 0.0 || sp.emissive.z > 0.0) {
      vec3 em_m = (hit.mat_id == 251u && bounce >= 1 && !prev_spec) ? vec3(1.56, 1.38, 1.14) : vec3((bounce == 0 || prev_spec || hit.mat_id == 251u) ? 1.0 : 0.35);
      vec3 ec = th * sp.emissive * em_m;
      if (apt_mode && db >= 1) ec = apt_soft_clamp(ec, from_skin_spec ? 0.85 : (prev_spec ? 1.6 : 4.2), from_skin_spec ? 1.65 : (prev_spec ? 3.0 : 7.8));
      if (started_sspec) srad += ec; else rad += ec; break;
    }
    vec3 wo = -ray.d;
    if (uFlagsSeed.z == 4u) {
      if (db == 1 && hit.mat_id != 244u && hit.mat_id != 245u) {
        vec3 fc = clamp(th * sp.albedo * apt_room_radiosity(hit, uCamLensFloor.z), vec3(0.0), vec3(3.0));
        if (from_skin_spec) fc = apt_soft_clamp(fc, 0.75, 1.40);
        if (started_sspec) srad += fc; else rad += fc;
      } else if (db == 0 && hit.mat_id == 245u) {
        rad += th * vec3(0.016, 0.018, 0.022);
      } else if (db == 0 && sp.cls == 3) {
        rad += clamp(th * apt_hair_indoor_fill(sp, hit, wo, uCamLensFloor.z), vec3(0.0), vec3(3.0));
      } else if (db == 0 && (hit.mat_id == 45u || hit.mat_id == 197u)) {
        g_apt_skin_pos = hit.pos; g_apt_skin_wo = wo; vec3 nf = apt_skin_indoor_fill(sp.bump_n, hit.ao, uCamLensFloor.z);
        rad += clamp(th * sp.albedo * (mix(nf, vec3(luma3(nf)) * vec3(1.05, 0.98, 0.91), 0.80) * 0.90), vec3(0.0), vec3(3.0));
      }
    }
    bool use_rw = do_sss && (bounce == 0 || (db == 0 && prev_spec));
    KeySample ks = sample_key_light(hit.pos, rng); float ndl = dot(hit.n_geom, ks.dir);
    bool bf_nee = (sp.cls == 2 && hit.mat_id != 200u && hit.mat_id != 196u && hit.mat_id != 244u);
    bool ws_nee = is_white_swim_gpu(sp, hit);
    if (ndl > 0.0 || sp.cls == 3 || bf_nee || ws_nee) {
      vec3 so = ((sp.cls == 3 || bf_nee || ws_nee) && ndl <= 0.0) ? (hit.pos + ks.dir * 0.0022 + (ws_nee ? hit.n_geom * 0.0005 : vec3(0.0))) : (hit.pos + hit.n_geom * (ws_nee ? 0.00085 : 0.00045));
      vec3 str = eval_shadow_trans(make_ray(so, ks.dir, 1.5e-4, ks.max_t), hair_st, rays);
      if (str.x > 1e-4 || str.y > 1e-4 || str.z > 1e-4) {
        vec3 ct = clamp(th * eval_bsdf_direct(sp, hit, wo, ks.dir, use_rw) * ks.rad * str / max(0.25, ks.pdf), vec3(0.0), vec3((bounce == 0) ? 14.0 : 6.0));
        if (apt_mode && (sp.cls == 1 || db >= 1)) ct = apt_soft_clamp(ct, (sp.cls == 1 || from_skin_spec) ? 0.85 : 2.6, (sp.cls == 1 || from_skin_spec) ? 1.55 : 4.8);
        bool skin_spec_nee = apt_mode ? (use_rw && sp.cls == 1) : (bounce == 0 && do_sss && sp.cls == 1);
        if (started_sspec || skin_spec_nee) srad += ct; else rad += ct;
      }
    }
    vec3 wi, bw; bool is_spec, enter_sss;
    if (!sample_bsdf(sp, hit, wo, rng, wi, bw, is_spec, enter_sss)) break;
    if (enter_sss) {
      if (use_rw && hit.mat_id != 255u) {
        HitInfo exh; vec3 sw; if (!trace_rw_sss(hit, sp, rng, exh, sw, rays)) break;
        vec3 th_pre = th;
        th *= bw * sw;
        vec3 exn = safe_norm(exh.n_shade + (sp.bump_n - hit.n_shade) * (exp(-length(exh.pos - hit.pos) / 0.0022) * 0.85));
        if (dot(exn, exh.n_geom) < 0.08) exn = exh.n_shade;
        KeySample eks = sample_key_light(exh.pos, rng); float endl = dot(exn, eks.dir);
        if (endl > 0.0 && dot(exh.n_geom, eks.dir) > -0.04) {
          vec3 str = eval_shadow_trans(make_ray(exh.pos + exh.n_geom * 0.00045, eks.dir, 1.5e-4, eks.max_t), hair_st, rays);
          if (str.x > 1e-4 || str.y > 1e-4 || str.z > 1e-4) {
            vec3 ec = clamp(th * eks.rad * str * (endl * kInvPi / max(0.25, eks.pdf)), vec3(0.0), vec3(8.0));
            rad += apt_mode ? apt_soft_clamp(ec, 1.65, 2.85) : ec;
          }
        }
        if (uFlagsSeed.z == 4u) {
          vec3 fill_alb = mix(sp.albedo, clamp(sw, sp.albedo * 0.55, sp.albedo * 1.45 + vec3(0.02)), 0.30);
          rad += clamp(th_pre * bw * fill_alb * apt_skin_indoor_fill(exn, exh.ao, uCamLensFloor.z), vec3(0.0), vec3(3.0));
        }
        wi = sample_cosine_hemi(exn, rng_f(rng), rng_f(rng));
        if (dot(wi, exh.n_geom) <= 0.02) wi = sample_cosine_hemi(exh.n_geom, rng_f(rng), rng_f(rng));
        ray = make_ray(exh.pos + exh.n_geom * 0.00045, wi, 1.5e-4, 1e30);
      } else {
        th *= sp.albedo;
        if (uFlagsSeed.z == 4u && db == 0) rad += clamp(th * apt_skin_indoor_fill(sp.bump_n, hit.ao, uCamLensFloor.z), vec3(0.0), vec3(3.0));
        ray = make_ray(hit.pos + hit.n_geom * 0.00045, sample_cosine_hemi(sp.bump_n, rng_f(rng), rng_f(rng)), 1.5e-4, 1e30);
      }
      prev_spec = false; prev_eye = false; ++db;
    } else {
      th *= bw;
      if (bounce == 0 && do_sss && sp.cls == 1) { started_sspec = true; from_skin_spec = true; }
      else if (db == 0 && sp.cls == 1) { if (apt_mode && do_sss) started_sspec = true; from_skin_spec = true; }
      bool refr = (sp.cls == 2 || sp.cls == 3 || hit.mat_id == 244u) && (dot(wi, hit.n_geom) < 0.0);
      vec3 nff = (dot(hit.n_geom, wo) >= 0.0) ? hit.n_geom : -hit.n_geom;
      if (hit.mat_id == 244u && refr) {
        ray = make_ray(hit.pos + wi * 0.002, wi, 1.5e-4, 1e30);
        if (g_pass > 0) { ++b_lim; --g_pass; }
      } else if (hit.mat_id == 244u) {
        ray = make_ray(hit.pos + nff * 0.002, wi, 1.5e-4, 1e30); ++db; g_prim = false;
        if (bounce == 0 && b_lim < max_b + 1) ++b_lim;
      } else if (hit.mat_id == 245u) {
        ray = make_ray(hit.pos + nff * 0.003, wi, 1.5e-4, 1e30);
        if (bounce == 0 && b_lim < max_b + 2) ++b_lim; else ++db;
      } else if (sp.cls == 2 && refr) {
        ray = make_ray(hit.pos - hit.n_geom * 0.000005, wi, 3.0e-6, 1e30);
        if (g_pass > 0) { ++b_lim; --g_pass; }
      } else {
        float obias = (ws_nee && (!hit.front_face || dot(hit.n_geom, wo) < 0.28)) ? 0.00090 : 0.00045;
        ray = make_ray(hit.pos + ((sp.cls == 3 && refr) ? (wi * 0.0012) : (hit.n_geom * (refr ? -0.00035 : obias))), wi, 1.5e-4, 1e30);
        if (sp.cls == 3 && h_pass > 0) { --bounce; --h_pass; } else ++db;
      }
      prev_spec = is_spec; prev_eye = ((hit.mat_id == 200u || hit.mat_id == 198u) && !refr);
    }
    th = clamp(th, vec3(0.0), vec3(4.0));
    if (db >= 2) { float q = clamp(max(th.x, max(th.y, th.z)), 0.08, 0.94); if (rng_f(rng) > q) break; th /= q; }
  }
  out_rad = (any(isnan(rad)) || any(isinf(rad))) ? vec3(0.0) : clamp(rad, vec3(0.0), vec3(24.0));
  out_spec = (any(isnan(srad)) || any(isinf(srad))) ? vec3(0.0) : clamp(srad, vec3(0.0), vec3(18.0));
}
void main() {
  if (gl_LocalInvocationIndex == 0u) wgRays = 0u;
  barrier();
  ivec2 gid = uTileOrigin + ivec2(gl_GlobalInvocationID.xy); int W = uDimsBounces.x, H = uDimsBounces.y; uint lrays = 0u;
  if (gid.x < uTileEnd.x && gid.y < uTileEnd.y && gid.x < W && gid.y < H) {
    uint px = uint(gid.y * W + gid.x);
    int sn = max(1, int(ceil(sqrt(float(max(1, uDimsBounces.w)))))), ssq = sn * sn; float inv_s = 1.0 / float(sn);
    int lrot = int((uint(gid.x) * 73856093u ^ uint(gid.y) * 19349663u) % uint(max(1, ssq)));
    vec4 s_rh = (uPassReset != 0) ? vec4(0) : aovBuf[px].rad_hit, s_sp = (uPassReset != 0) ? vec4(0) : aovBuf[px].spec_prot;
    vec4 s_ad = (uPassReset != 0) ? vec4(0) : aovBuf[px].alb_det, s_nd = (uPassReset != 0) ? vec4(0) : aovBuf[px].nrm_dep;
    for (int k = 0; k < uSampleCount; ++k) {
      int s = uSampleStart + k;
      uint rng = uFlagsSeed.x ^ (uint(gid.x) * 83492791u) ^ (uint(gid.y) * 19349663u) ^ (uint(s + 1) * 2654435761u); pcg_next(rng);
      float nx = (2.0 * (float(gid.x) + (float(s % sn) + rng_f(rng)) * inv_s) / float(W)) - 1.0;
      float ny = 1.0 - (2.0 * (float(gid.y) + (float((s / sn) % sn) + rng_f(rng)) * inv_s) / float(H));
      vec3 pd = safe_norm(uCamFwdFocus.xyz + uCamRightHalfW.xyz * (nx * uCamRightHalfW.w) + uCamUpHalfH.xyz * (ny * uCamUpHalfH.w)), ro = uCamEyeFov.xyz, rd = pd;
      if (uCamLensFloor.x > 1e-5) {
        int ls = (s * 17 + lrot) % max(1, ssq);
        float lu = 2.0 * ((float(ls % sn) + rng_f(rng)) * inv_s) - 1.0, lv = 2.0 * ((float((ls / sn) % sn) + rng_f(rng)) * inv_s) - 1.0;
        float r_d = 0.0, a_d = 0.0;
        if (abs(lu) > 1e-6 || abs(lv) > 1e-6) {
          if (abs(lu) > abs(lv)) { r_d = uCamLensFloor.x * lu; a_d = (kPi * 0.25) * (lv / lu); }
          else { r_d = uCamLensFloor.x * lv; a_d = (kPi * 0.5) - (kPi * 0.25) * (lu / lv); }
        }
        vec3 fpt = ro + pd * (uCamFwdFocus.w / max(0.15, dot(pd, uCamFwdFocus.xyz)));
        ro += uCamRightHalfW.xyz * (r_d * cos(a_d)) + uCamUpHalfH.xyz * (r_d * sin(a_d)); rd = safe_norm(fpt - ro);
      }
      vec3 pr, ps, pa, pn; float pdp, pmk, ppr, pdt;
      trace_single_path(make_ray(ro, rd, 1.5e-4, 1e30), rng, lrays, pr, ps, pa, pn, pdp, pmk, ppr, pdt);
      s_rh += vec4(pr, pmk); s_sp += vec4(ps, ppr); s_ad += vec4(pa, pdt); s_nd += vec4(pn, pdp);
    }
    aovBuf[px].rad_hit = s_rh; aovBuf[px].spec_prot = s_sp; aovBuf[px].alb_det = s_ad; aovBuf[px].nrm_dep = s_nd;
  }
  atomicAdd(wgRays, lrays); barrier();
  if (gl_LocalInvocationIndex == 0u) atomicAdd(gTotalRays, wgRays);
}
)GLSL";

struct ScopedEglContext {
  EGLDisplay prev_dpy = EGL_NO_DISPLAY, own_dpy = EGL_NO_DISPLAY;
  EGLSurface prev_draw = EGL_NO_SURFACE, prev_read = EGL_NO_SURFACE;
  EGLContext prev_ctx = EGL_NO_CONTEXT;
  bool bound = false;
  ScopedEglContext(EGLDisplay dpy, EGLSurface surf, EGLContext ctx) noexcept : own_dpy(dpy) {
    prev_ctx = eglGetCurrentContext();
    if (prev_ctx != EGL_NO_CONTEXT) {
      prev_dpy = eglGetCurrentDisplay(); prev_draw = eglGetCurrentSurface(EGL_DRAW); prev_read = eglGetCurrentSurface(EGL_READ);
    }
    if (dpy != EGL_NO_DISPLAY && ctx != EGL_NO_CONTEXT) bound = (eglMakeCurrent(dpy, surf, surf, ctx) == EGL_TRUE);
  }
  ~ScopedEglContext() {
    if (prev_ctx != EGL_NO_CONTEXT && prev_dpy != EGL_NO_DISPLAY) eglMakeCurrent(prev_dpy, prev_draw, prev_read, prev_ctx);
    else if (bound && own_dpy != EGL_NO_DISPLAY) eglMakeCurrent(own_dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
  }
  ScopedEglContext(const ScopedEglContext&) = delete;
  ScopedEglContext& operator=(const ScopedEglContext&) = delete;
};

struct CandidateContext {
  EGLDisplay dpy = EGL_NO_DISPLAY; EGLSurface surf = EGL_NO_SURFACE; EGLContext ctx = EGL_NO_CONTEXT;
  PtGpuDeviceInfo info{}; bool valid = false;
};

void destroy_candidate(CandidateContext& c) noexcept {
  if (c.dpy != EGL_NO_DISPLAY) {
    if (eglGetCurrentContext() == c.ctx && c.ctx != EGL_NO_CONTEXT) eglMakeCurrent(c.dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
    if (c.ctx != EGL_NO_CONTEXT) eglDestroyContext(c.dpy, c.ctx);
    if (c.surf != EGL_NO_SURFACE) eglDestroySurface(c.dpy, c.surf);
    eglTerminate(c.dpy);
  }
  c = CandidateContext{};
}

bool try_init_display_context(EGLDisplay dpy, CandidateContext& out) {
  out = CandidateContext{}; EGLint emaj = 0, emin = 0;
  if (dpy == EGL_NO_DISPLAY || !eglInitialize(dpy, &emaj, &emin)) return false;
  if (!eglBindAPI(EGL_OPENGL_ES_API)) { eglTerminate(dpy); return false; }
  EGLConfig cfg = nullptr; EGLint ncfg = 0; bool need_pb = false;
  const EGLint c_sl[] = {EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT, EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_ALPHA_SIZE, 8, EGL_NONE};
  const EGLint c_mn[] = {EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT, EGL_NONE};
  const EGLint c_pb[] = {EGL_SURFACE_TYPE, EGL_PBUFFER_BIT, EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT, EGL_NONE};
  if (!eglChooseConfig(dpy, c_sl, &cfg, 1, &ncfg) || ncfg < 1) {
    if (!eglChooseConfig(dpy, c_mn, &cfg, 1, &ncfg) || ncfg < 1) {
      if (!eglChooseConfig(dpy, c_pb, &cfg, 1, &ncfg) || ncfg < 1) { eglTerminate(dpy); return false; }
      need_pb = true;
    }
  }
  const EGLint a32[] = {EGL_CONTEXT_MAJOR_VERSION, 3, EGL_CONTEXT_MINOR_VERSION, 2, EGL_NONE};
  const EGLint a30[] = {EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE};
  EGLContext ctx = eglCreateContext(dpy, cfg, EGL_NO_CONTEXT, a32);
  if (ctx == EGL_NO_CONTEXT) ctx = eglCreateContext(dpy, cfg, EGL_NO_CONTEXT, a30);
  if (ctx == EGL_NO_CONTEXT) { eglTerminate(dpy); return false; }
  EGLSurface surf = EGL_NO_SURFACE;
  bool ok = !need_pb && (eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, ctx) == EGL_TRUE);
  if (!ok) {
    const EGLint pba[] = {EGL_WIDTH, 16, EGL_HEIGHT, 16, EGL_NONE};
    surf = eglCreatePbufferSurface(dpy, cfg, pba);
    ok = (surf != EGL_NO_SURFACE) && (eglMakeCurrent(dpy, surf, surf, ctx) == EGL_TRUE);
  }
  if (!ok) { if (surf != EGL_NO_SURFACE) eglDestroySurface(dpy, surf); eglDestroyContext(dpy, ctx); eglTerminate(dpy); return false; }
  GLint gmaj = 0, gmin = 0; glGetIntegerv(GL_MAJOR_VERSION, &gmaj); glGetIntegerv(GL_MINOR_VERSION, &gmin);
  const char* rstr = reinterpret_cast<const char*>(glGetString(GL_RENDERER));
  const char* vstr = reinterpret_cast<const char*>(glGetString(GL_VENDOR));
  const char* ver = reinterpret_cast<const char*>(glGetString(GL_VERSION));
  if (gmaj < 3 || (gmaj == 3 && gmin < 2) || rstr == nullptr) {
    eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
    if (surf != EGL_NO_SURFACE) eglDestroySurface(dpy, surf);
    eglDestroyContext(dpy, ctx); eglTerminate(dpy); return false;
  }
  out.dpy = dpy; out.surf = surf; out.ctx = ctx; out.valid = true; out.info.available = true;
  out.info.renderer = rstr; out.info.vendor = vstr ? vstr : ""; out.info.version = ver ? ver : "";
  out.info.is_hardware = !is_sw_renderer(out.info.renderer);
  return true;
}

GLuint compile_compute_program() {
  GLuint sh = glCreateShader(GL_COMPUTE_SHADER); if (sh == 0u) return 0u;
  const char* parts[8] = {kGlslPart0, biofluid_glsl_eval_snippet(), kGlslPart1, kGlslPart2, kGlslPart3, kGlslApartment, kGlslPart4, kGlslPart5};
  glShaderSource(sh, 8, parts, nullptr); glCompileShader(sh);
  GLint ok = 0; glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
  if (!ok) { char log[4096]{}; glGetShaderInfoLog(sh, static_cast<GLsizei>(sizeof(log)), nullptr, log); std::fprintf(stderr, "[PtGpuCompute] Shader compile failed:\n%s\n", log); glDeleteShader(sh); return 0u; }
  GLuint prog = glCreateProgram(); glAttachShader(prog, sh); glLinkProgram(prog); glDeleteShader(sh);
  glGetProgramiv(prog, GL_LINK_STATUS, &ok);
  if (!ok) { char log[4096]{}; glGetProgramInfoLog(prog, static_cast<GLsizei>(sizeof(log)), nullptr, log); std::fprintf(stderr, "[PtGpuCompute] Program link failed:\n%s\n", log); glDeleteProgram(prog); return 0u; }
  return prog;
}

void upload_tex_2d(GLuint& tex, int w, int h, GLint ifmt, GLenum fmt, const void* data) {
  if (tex == 0u) glGenTextures(1, &tex);
  glBindTexture(GL_TEXTURE_2D, tex); glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
  glTexImage2D(GL_TEXTURE_2D, 0, ifmt, w, h, 0, fmt, GL_UNSIGNED_BYTE, data);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
  glBindTexture(GL_TEXTURE_2D, 0);
}

void upload_ssbo(GLuint buf, GLsizeiptr bytes, const void* data, GLenum usage = GL_STATIC_DRAW) {
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, buf);
  glBufferData(GL_SHADER_STORAGE_BUFFER, bytes, data, usage);
}

}  // namespace

struct PtGpuComputeEngine::Impl {
  EGLDisplay dpy = EGL_NO_DISPLAY; EGLSurface surf = EGL_NO_SURFACE; EGLContext ctx = EGL_NO_CONTEXT;
  GLuint prog = 0u; GLint loc_start = -1, loc_count = -1, loc_reset = -1, loc_tile_org = -1, loc_tile_end = -1;
  GLuint ssbo_bvh = 0u, ssbo_idx = 0u, ssbo_tri = 0u, ssbo_hair = 0u, ssbo_aov = 0u, ssbo_stats = 0u, ubo_params = 0u;
  GLuint tex_d_chromo = 0u, tex_d_micro = 0u, tex_d_eye = 0u, tex_d_pheo = 0u;
  GLuint tex_chromo = 0u, tex_micro = 0u, tex_eye = 0u, tex_pheo = 0u;
  const ProceduralSkinMapPack* cached_maps = nullptr;
  int cached_fres = 0, cached_eres = 0; uint64_t cached_cfp = 0u, cached_efp = 0u;
  bool cached_hf = false, cached_he = false, cached_hp = false;
  std::vector<GpuTri> scratch_tris; std::vector<GpuHairSeg> scratch_hair; std::vector<PtAovPixel> scratch_aov;
  size_t aov_cap_px = 0u;
};

PtGpuComputeEngine::~PtGpuComputeEngine() { shutdown(); }

bool PtGpuComputeEngine::initialize(bool allow_software) {
  shutdown();
  EGLContext prev_ctx = eglGetCurrentContext();
  EGLDisplay prev_dpy = (prev_ctx != EGL_NO_CONTEXT) ? eglGetCurrentDisplay() : EGL_NO_DISPLAY;
  EGLSurface prev_draw = (prev_ctx != EGL_NO_CONTEXT) ? eglGetCurrentSurface(EGL_DRAW) : EGL_NO_SURFACE;
  EGLSurface prev_read = (prev_ctx != EGL_NO_CONTEXT) ? eglGetCurrentSurface(EGL_READ) : EGL_NO_SURFACE;
  auto restore = [&]() { if (prev_ctx != EGL_NO_CONTEXT && prev_dpy != EGL_NO_DISPLAY) eglMakeCurrent(prev_dpy, prev_draw, prev_read, prev_ctx); };

  auto query_devs = reinterpret_cast<PFNEGLQUERYDEVICESEXTPROC>(eglGetProcAddress("eglQueryDevicesEXT"));
  auto get_plat_ext = reinterpret_cast<PFNEGLGETPLATFORMDISPLAYEXTPROC>(eglGetProcAddress("eglGetPlatformDisplayEXT"));
  using GetPlat15Fn = EGLDisplay (*)(EGLenum, void*, const EGLAttrib*);
  auto get_plat_15 = reinterpret_cast<GetPlat15Fn>(eglGetProcAddress("eglGetPlatformDisplay"));
  auto open_dpy = [&](EGLenum plat, void* nat) -> EGLDisplay {
    if (get_plat_15 != nullptr) { EGLDisplay d = get_plat_15(plat, nat, nullptr); if (d != EGL_NO_DISPLAY) return d; }
    return (get_plat_ext != nullptr) ? get_plat_ext(plat, nat, nullptr) : EGL_NO_DISPLAY;
  };

  CandidateContext chosen{}; int sw_idx = -1; std::array<EGLDeviceEXT, 16> devs{}; EGLint ndevs = 0;
  if (query_devs != nullptr && query_devs(static_cast<EGLint>(devs.size()), devs.data(), &ndevs) && ndevs > 0) {
    for (EGLint i = 0; i < ndevs; ++i) {
      CandidateContext cand{};
      if (!try_init_display_context(open_dpy(EGL_PLATFORM_DEVICE_EXT, devs[static_cast<size_t>(i)]), cand)) continue;
      if (cand.info.is_hardware) { chosen = std::move(cand); break; }
      if (sw_idx < 0) sw_idx = static_cast<int>(i);
      destroy_candidate(cand);
    }
  }
  if (!chosen.valid) {
    const EGLDisplay fbs[2] = {open_dpy(EGL_PLATFORM_SURFACELESS_MESA, EGL_DEFAULT_DISPLAY), eglGetDisplay(EGL_DEFAULT_DISPLAY)};
    for (EGLDisplay d : fbs) {
      CandidateContext cand{};
      if (!try_init_display_context(d, cand)) continue;
      if (cand.info.is_hardware || allow_software) { chosen = std::move(cand); break; }
      destroy_candidate(cand);
    }
  }
  if (!chosen.valid && allow_software && sw_idx >= 0) {
    CandidateContext cand{};
    if (try_init_display_context(open_dpy(EGL_PLATFORM_DEVICE_EXT, devs[static_cast<size_t>(sw_idx)]), cand)) chosen = std::move(cand);
  }
  if (!chosen.valid) { restore(); return false; }

  GLuint prog = compile_compute_program();
  if (prog == 0u) { destroy_candidate(chosen); restore(); return false; }

  auto* im = new Impl();
  im->dpy = chosen.dpy; im->surf = chosen.surf; im->ctx = chosen.ctx; im->prog = prog;
  im->loc_start = glGetUniformLocation(prog, "uSampleStart");
  im->loc_count = glGetUniformLocation(prog, "uSampleCount");
  im->loc_reset = glGetUniformLocation(prog, "uPassReset");
  im->loc_tile_org = glGetUniformLocation(prog, "uTileOrigin");
  im->loc_tile_end = glGetUniformLocation(prog, "uTileEnd");
  GLuint bufs[7]{}; glGenBuffers(7, bufs);
  im->ssbo_bvh = bufs[0]; im->ssbo_idx = bufs[1]; im->ssbo_tri = bufs[2]; im->ssbo_hair = bufs[3];
  im->ssbo_aov = bufs[4]; im->ssbo_stats = bufs[5]; im->ubo_params = bufs[6];

  const uint8_t dc[4] = {128u, 128u, 0u, 0u}, dm[4] = {128u, 128u, 255u, 128u}, de[4] = {128u, 128u, 128u, 255u}, dp = 128u;
  upload_tex_2d(im->tex_d_chromo, 1, 1, GL_RGBA8, GL_RGBA, dc); upload_tex_2d(im->tex_d_micro, 1, 1, GL_RGBA8, GL_RGBA, dm);
  upload_tex_2d(im->tex_d_eye, 1, 1, GL_RGBA8, GL_RGBA, de); upload_tex_2d(im->tex_d_pheo, 1, 1, GL_R8, GL_RED, &dp);
  const uint32_t z = 0u; upload_ssbo(im->ssbo_stats, static_cast<GLsizeiptr>(sizeof(uint32_t)), &z, GL_DYNAMIC_COPY);
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);

  eglMakeCurrent(im->dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
  restore();
  info_ = std::move(chosen.info); impl_ = im;
  return true;
}

void PtGpuComputeEngine::shutdown() {
  if (impl_ == nullptr) { info_ = PtGpuDeviceInfo{}; return; }
  {
    ScopedEglContext guard(impl_->dpy, impl_->surf, impl_->ctx);
    if (guard.bound) {
      if (impl_->prog != 0u) glDeleteProgram(impl_->prog);
      const GLuint bs[7] = {impl_->ssbo_bvh, impl_->ssbo_idx, impl_->ssbo_tri, impl_->ssbo_hair, impl_->ssbo_aov, impl_->ssbo_stats, impl_->ubo_params};
      glDeleteBuffers(7, bs);
      const GLuint ts[8] = {impl_->tex_d_chromo, impl_->tex_d_micro, impl_->tex_d_eye, impl_->tex_d_pheo, impl_->tex_chromo, impl_->tex_micro, impl_->tex_eye, impl_->tex_pheo};
      for (GLuint t : ts) { if (t != 0u) glDeleteTextures(1, &t); }
      glFinish();
    }
  }
  if (impl_->dpy != EGL_NO_DISPLAY) {
    if (impl_->ctx != EGL_NO_CONTEXT) eglDestroyContext(impl_->dpy, impl_->ctx);
    if (impl_->surf != EGL_NO_SURFACE) eglDestroySurface(impl_->dpy, impl_->surf);
    eglTerminate(impl_->dpy);
  }
  delete impl_; impl_ = nullptr; info_ = PtGpuDeviceInfo{};
}

bool PtGpuComputeEngine::is_ready() const noexcept { return impl_ != nullptr && info_.available; }
const PtGpuDeviceInfo& PtGpuComputeEngine::device_info() const noexcept { return info_; }

bool PtGpuComputeEngine::render_frame(
    const PtScene& scene, const PtCamera& cam, const PtRenderOptions& opt,
    std::vector<uint8_t>& out_rgba, PtRenderStats* out_stats) {
  if (!is_ready()) return false;
  const int W = std::clamp(opt.width, 16, 8192), H = std::clamp(opt.height, 16, 8192), spp = std::clamp(opt.spp, 1, 2048);
  const size_t num_px = static_cast<size_t>(W) * static_cast<size_t>(H);
  const auto t0 = std::chrono::steady_clock::now();

  impl_->scratch_tris.resize(std::max<size_t>(1u, scene.tris.size()));
  if (scene.tris.empty()) { impl_->scratch_tris[0] = GpuTri{}; }
  else {
    for (size_t i = 0u; i < scene.tris.size(); ++i) {
      const PtTriangle& s = scene.tris[i]; GpuTri& d = impl_->scratch_tris[i];
      std::memcpy(d.p0, s.p0.data(), 12u); d.u0 = s.uv0[0]; std::memcpy(d.p1, s.p1.data(), 12u); d.v0 = s.uv0[1];
      std::memcpy(d.p2, s.p2.data(), 12u); d.u1 = s.uv1[0]; std::memcpy(d.n0, s.n0.data(), 12u); d.v1 = s.uv1[1];
      std::memcpy(d.n1, s.n1.data(), 12u); d.u2 = s.uv2[0]; std::memcpy(d.n2, s.n2.data(), 12u); d.v2 = s.uv2[1];
      std::memcpy(d.fn, s.fn.data(), 12u); d.ao0 = s.ao0;
      const Vec3f fa = vnorm({s.f0[0] + s.f1[0] + s.f2[0], s.f0[1] + s.f1[1] + s.f2[1], s.f0[2] + s.f1[2] + s.f2[2]}, {s.f0[0], s.f0[1], s.f0[2]});
      d.f0[0] = fa.x; d.f0[1] = fa.y; d.f0[2] = fa.z; d.ao1 = s.ao1; d.ao2 = s.ao2; d.mat_id = static_cast<uint32_t>(s.mat_id); d.pad0 = d.pad1 = 0.0f;
    }
  }
  impl_->scratch_hair.resize(std::max<size_t>(1u, scene.hair_segs.size()));
  if (scene.hair_segs.empty()) { impl_->scratch_hair[0] = GpuHairSeg{}; }
  else {
    for (size_t i = 0u; i < scene.hair_segs.size(); ++i) {
      const PtHairSeg& s = scene.hair_segs[i]; GpuHairSeg& d = impl_->scratch_hair[i];
      std::memcpy(d.p0, s.p0.data(), 12u); d.r0 = s.r0; std::memcpy(d.p1, s.p1.data(), 12u); d.r1 = s.r1;
      d.ao0 = s.ao0; d.ao1 = s.ao1; d.mat_id = static_cast<uint32_t>(s.mat_id); d.pad0 = 0.0f;
    }
  }

  const Vec3f eye{cam.eye[0], cam.eye[1], cam.eye[2]}, tgt{cam.target[0], cam.target[1], cam.target[2]};
  const Vec3f fwd = vnorm(vsub(tgt, eye), {0.0f, 0.0f, -1.0f});
  Vec3f right = vcross(fwd, vnorm({cam.up[0], cam.up[1], cam.up[2]}, {0.0f, 1.0f, 0.0f}));
  if (vlen(right) < 1e-6f) right = vcross(fwd, {0.0f, 0.0f, 1.0f});
  right = vnorm(right, {1.0f, 0.0f, 0.0f});
  const Vec3f cam_up = vnorm(vcross(right, fwd), {0.0f, 1.0f, 0.0f});
  const float half_h = std::tan(cam.fov_deg * 0.5f * (kPi / 180.0f)), half_w = half_h * (static_cast<float>(W) / static_cast<float>(H));
  const float focus_d = (cam.focus_dist_m > 0.05f) ? cam.focus_dist_m : std::max(0.15f, vlen(vsub(tgt, eye)));

  uint64_t total_rays = 0u;
  impl_->scratch_aov.resize(num_px);
  {
    ScopedEglContext guard(impl_->dpy, impl_->surf, impl_->ctx);
    if (!guard.bound) return false;

    bool has_face = false, has_eye = false, has_pheo = false; int face_res = 1, eye_res = 1;
    if (opt.skin_maps != nullptr) {
      const ProceduralSkinMapPack* sm = opt.skin_maps;
      const uint64_t cfp = quick_bytes_fp(sm->face_chromo_rgba), efp = quick_bytes_fp(sm->eye_iris_sclera_rgba);
      if (sm != impl_->cached_maps || sm->face_res != impl_->cached_fres || sm->eye_res != impl_->cached_eres || cfp != impl_->cached_cfp || efp != impl_->cached_efp) {
        const size_t nf1 = (sm->face_res > 8) ? static_cast<size_t>(sm->face_res) * static_cast<size_t>(sm->face_res) : 0u;
        const size_t ne4 = (sm->eye_res > 8) ? static_cast<size_t>(sm->eye_res) * static_cast<size_t>(sm->eye_res) * 4u : 0u;
        impl_->cached_hf = (nf1 > 0u && sm->face_chromo_rgba.size() >= nf1 * 4u && sm->face_micro_rgba.size() >= nf1 * 4u);
        impl_->cached_he = (ne4 > 0u && sm->eye_iris_sclera_rgba.size() >= ne4);
        impl_->cached_hp = (impl_->cached_hf && sm->face_pheo_u8.size() >= nf1);
        if (impl_->cached_hf) {
          upload_tex_2d(impl_->tex_chromo, sm->face_res, sm->face_res, GL_RGBA8, GL_RGBA, sm->face_chromo_rgba.data());
          upload_tex_2d(impl_->tex_micro, sm->face_res, sm->face_res, GL_RGBA8, GL_RGBA, sm->face_micro_rgba.data());
        }
        if (impl_->cached_he) upload_tex_2d(impl_->tex_eye, sm->eye_res, sm->eye_res, GL_RGBA8, GL_RGBA, sm->eye_iris_sclera_rgba.data());
        if (impl_->cached_hp) upload_tex_2d(impl_->tex_pheo, sm->face_res, sm->face_res, GL_R8, GL_RED, sm->face_pheo_u8.data());
        impl_->cached_maps = sm; impl_->cached_fres = sm->face_res; impl_->cached_eres = sm->eye_res; impl_->cached_cfp = cfp; impl_->cached_efp = efp;
      }
      has_face = impl_->cached_hf; has_eye = impl_->cached_he; has_pheo = impl_->cached_hp;
      if (has_face) face_res = sm->face_res;
      if (has_eye) eye_res = sm->eye_res;
    }

    const PtBvhNode dn{}; const uint32_t di = 0u;
    upload_ssbo(impl_->ssbo_bvh, static_cast<GLsizeiptr>(std::max<size_t>(1u, scene.nodes.size()) * sizeof(PtBvhNode)), scene.nodes.empty() ? static_cast<const void*>(&dn) : scene.nodes.data());
    upload_ssbo(impl_->ssbo_idx, static_cast<GLsizeiptr>(std::max<size_t>(1u, scene.tri_indices.size()) * sizeof(uint32_t)), scene.tri_indices.empty() ? static_cast<const void*>(&di) : scene.tri_indices.data());
    upload_ssbo(impl_->ssbo_tri, static_cast<GLsizeiptr>(impl_->scratch_tris.size() * sizeof(GpuTri)), impl_->scratch_tris.data());
    upload_ssbo(impl_->ssbo_hair, static_cast<GLsizeiptr>(impl_->scratch_hair.size() * sizeof(GpuHairSeg)), impl_->scratch_hair.data());
    const GLsizeiptr aov_bytes = static_cast<GLsizeiptr>(num_px * sizeof(GpuAov));
    if (impl_->aov_cap_px < num_px) { upload_ssbo(impl_->ssbo_aov, aov_bytes, nullptr, GL_DYNAMIC_READ); impl_->aov_cap_px = num_px; }
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);

    GpuUniforms u{};
    u.cam_eye_fov[0] = eye.x; u.cam_eye_fov[1] = eye.y; u.cam_eye_fov[2] = eye.z; u.cam_eye_fov[3] = cam.fov_deg;
    u.cam_fwd_focus[0] = fwd.x; u.cam_fwd_focus[1] = fwd.y; u.cam_fwd_focus[2] = fwd.z; u.cam_fwd_focus[3] = focus_d;
    u.cam_right_halfw[0] = right.x; u.cam_right_halfw[1] = right.y; u.cam_right_halfw[2] = right.z; u.cam_right_halfw[3] = half_w;
    u.cam_up_halfh[0] = cam_up.x; u.cam_up_halfh[1] = cam_up.y; u.cam_up_halfh[2] = cam_up.z; u.cam_up_halfh[3] = half_h;
    u.cam_lens_floor[0] = std::max(0.0f, cam.aperture_radius_m); u.cam_lens_floor[1] = opt.floor_y_m; u.cam_lens_floor[2] = opt.light_yaw_deg; u.cam_lens_floor[3] = opt.age_years;
    u.dims_bounces[0] = W; u.dims_bounces[1] = H; u.dims_bounces[2] = std::clamp(opt.max_bounces, 2, 8); u.dims_bounces[3] = spp;
    u.flags_seed[0] = opt.seed; u.flags_seed[1] = static_cast<uint32_t>(opt.hdri); u.flags_seed[2] = static_cast<uint32_t>(opt.env_preset);
    u.flags_seed[3] = (opt.render_floor_plane ? 1u : 0u) | (opt.enable_random_walk_sss ? 2u : 0u) | (has_face ? 4u : 0u) | (has_eye ? 8u : 0u) | (has_pheo ? 16u : 0u) | (!scene.nodes.empty() ? 32u : 0u);
    std::memcpy(u.skin_pigment, opt.skin.pigment.data(), 16u); std::memcpy(u.skin_surface, opt.skin.surface.data(), 16u); std::memcpy(u.skin_flags, opt.skin.flags.data(), 16u);
    std::memcpy(u.face_iris_color, opt.face.iris_color.data(), 16u); std::memcpy(u.face_iris_params, opt.face.iris_params.data(), 16u); std::memcpy(u.face_pupil_state, opt.face.pupil_state.data(), 16u);
    std::memcpy(u.hair_color, opt.hair.hair_color.data(), 16u); std::memcpy(u.hair_params, opt.hair.hair_params.data(), 16u);
    std::memcpy(u.cloth_color0, opt.cloth.cloth_color0.data(), 16u); std::memcpy(u.cloth_color1, opt.cloth.cloth_color1.data(), 16u);
    std::memcpy(u.cloth_color2, opt.cloth.cloth_color2.data(), 16u); std::memcpy(u.cloth_color3, opt.cloth.cloth_color3.data(), 16u); std::memcpy(u.cloth_pattern, opt.cloth.cloth_pattern.data(), 16u);
    u.tex_info[0] = static_cast<float>(face_res); u.tex_info[1] = static_cast<float>(eye_res);
    u.tex_info[2] = 1.0f / static_cast<float>(std::max(1, face_res)); u.tex_info[3] = 1.0f / static_cast<float>(std::max(1, eye_res));
    glBindBuffer(GL_UNIFORM_BUFFER, impl_->ubo_params); glBufferData(GL_UNIFORM_BUFFER, static_cast<GLsizeiptr>(sizeof(GpuUniforms)), &u, GL_DYNAMIC_DRAW); glBindBuffer(GL_UNIFORM_BUFFER, 0);

    glUseProgram(impl_->prog);
    const GLuint ssbos[6] = {impl_->ssbo_bvh, impl_->ssbo_idx, impl_->ssbo_tri, impl_->ssbo_hair, impl_->ssbo_aov, impl_->ssbo_stats};
    for (GLuint b = 0u; b < 6u; ++b) glBindBufferBase(GL_SHADER_STORAGE_BUFFER, b, ssbos[b]);
    glBindBufferBase(GL_UNIFORM_BUFFER, 0, impl_->ubo_params);
    glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, has_face ? impl_->tex_chromo : impl_->tex_d_chromo);
    glActiveTexture(GL_TEXTURE1); glBindTexture(GL_TEXTURE_2D, has_face ? impl_->tex_micro : impl_->tex_d_micro);
    glActiveTexture(GL_TEXTURE2); glBindTexture(GL_TEXTURE_2D, has_eye ? impl_->tex_eye : impl_->tex_d_eye);
    glActiveTexture(GL_TEXTURE3); glBindTexture(GL_TEXTURE_2D, has_pheo ? impl_->tex_pheo : impl_->tex_d_pheo);

    const bool dense_hair = (scene.hair_segs.size() > 400000u);
    const bool heavy_scene = (scene.hair_segs.size() > 120000u || scene.tris.size() > 200000u || num_px >= 2048u * 2048u);
    int batch_spp = (dense_hair || heavy_scene) ? 1 : ((num_px >= 1024u * 1024u) ? 2 : 4);
    batch_spp = std::min(batch_spp, spp);
    // Split every GPU compute submission into small Intel-Iris-Xe TDR-safe tiles (< 120 ms/dispatch even on 1M-hair hero10!).
    const int tile_w = 256;
    const int tile_h = dense_hair ? 64 : 128;

    for (int s0 = 0; s0 < spp; s0 += batch_spp) {
      const uint32_t zr = 0u;
      glBindBuffer(GL_SHADER_STORAGE_BUFFER, impl_->ssbo_stats);
      glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, static_cast<GLsizeiptr>(sizeof(uint32_t)), &zr);
      glUniform1i(impl_->loc_start, s0); glUniform1i(impl_->loc_count, std::min(batch_spp, spp - s0)); glUniform1i(impl_->loc_reset, (s0 == 0) ? 1 : 0);
      for (int ty = 0; ty < H; ty += tile_h) {
        const GLuint gy = static_cast<GLuint>((std::min(H, ty + tile_h) - ty + 7) / 8);
        for (int tx = 0; tx < W; tx += tile_w) {
          const GLuint gx = static_cast<GLuint>((std::min(W, tx + tile_w) - tx + 7) / 8);
          glUniform2i(impl_->loc_tile_org, tx, ty); glUniform2i(impl_->loc_tile_end, std::min(W, tx + tile_w), std::min(H, ty + tile_h));
          glDispatchCompute(gx, gy, 1u); glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT); glFinish();
        }
      }
      glBindBuffer(GL_SHADER_STORAGE_BUFFER, impl_->ssbo_stats);
      const auto* rp = static_cast<const uint32_t*>(glMapBufferRange(GL_SHADER_STORAGE_BUFFER, 0, static_cast<GLsizeiptr>(sizeof(uint32_t)), GL_MAP_READ_BIT));
      if (rp != nullptr) { total_rays += static_cast<uint64_t>(*rp); glUnmapBuffer(GL_SHADER_STORAGE_BUFFER); }
    }

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, impl_->ssbo_aov);
    const auto* mapped = static_cast<const GpuAov*>(glMapBufferRange(GL_SHADER_STORAGE_BUFFER, 0, aov_bytes, GL_MAP_READ_BIT));
    if (mapped == nullptr) { glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0); return false; }
    const float inv_spp = 1.0f / static_cast<float>(spp);
    for (size_t i = 0u; i < num_px; ++i) {
      const GpuAov& g = mapped[i]; PtAovPixel& p = impl_->scratch_aov[i];
      p.radiance = {g.rad_hit[0] * inv_spp, g.rad_hit[1] * inv_spp, g.rad_hit[2] * inv_spp};
      p.direct_spec = {g.spec_prot[0] * inv_spp, g.spec_prot[1] * inv_spp, g.spec_prot[2] * inv_spp};
      p.albedo = {g.alb_det[0] * inv_spp, g.alb_det[1] * inv_spp, g.alb_det[2] * inv_spp};
      const Vec3f nn = vnorm({g.nrm_dep[0], g.nrm_dep[1], g.nrm_dep[2]}, {0.0f, 0.0f, 1.0f});
      p.normal = {nn.x, nn.y, nn.z}; p.depth = g.nrm_dep[3] * inv_spp;
      p.hit_mask = g.rad_hit[3] * inv_spp; p.protect_spec = g.spec_prot[3] * inv_spp; p.detail_edge = std::clamp(g.alb_det[3] * inv_spp, 0.0f, 1.0f);
    }
    glUnmapBuffer(GL_SHADER_STORAGE_BUFFER); glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0); glUseProgram(0);
  }

  const auto t1 = std::chrono::steady_clock::now();
  if (out_stats != nullptr) {
    out_stats->triangles = scene.tris.size(); out_stats->hair_segments = scene.hair_segs.size(); out_stats->bvh_nodes = scene.nodes.size();
    out_stats->rays_traced = total_rays; out_stats->build_ms = scene.bvh_build_ms; out_stats->trace_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  }
  return finalize_pathtraced_aovs(impl_->scratch_aov, cam, opt, out_rgba, out_stats);
}

namespace {
std::mutex& gpu_mutex() { static std::mutex m; return m; }
PtGpuComputeEngine& shared_engine() { static PtGpuComputeEngine eng; return eng; }
bool ensure_engine_locked(bool allow_sw) {
  auto& eng = shared_engine();
  return eng.is_ready() ? (allow_sw || eng.device_info().is_hardware) : eng.initialize(allow_sw);
}
}  // namespace

PtGpuDeviceInfo query_pt_gpu_device(bool allow_software) {
  std::lock_guard<std::mutex> lock(gpu_mutex());
  return ensure_engine_locked(allow_software) ? shared_engine().device_info() : PtGpuDeviceInfo{};
}
bool render_pathtraced_frame_gpu(
    const PtScene& scene, const PtCamera& cam, const PtRenderOptions& opt,
    std::vector<uint8_t>& out_rgba, PtRenderStats* out_stats, bool allow_software) {
  std::lock_guard<std::mutex> lock(gpu_mutex());
  return ensure_engine_locked(allow_software) ? shared_engine().render_frame(scene, cam, opt, out_rgba, out_stats) : false;
}

#else  // !BS_HAS_EGL_GLES3

struct PtGpuComputeEngine::Impl {};
PtGpuComputeEngine::~PtGpuComputeEngine() = default;
bool PtGpuComputeEngine::initialize(bool allow_software) { (void)allow_software; info_ = PtGpuDeviceInfo{}; return false; }
void PtGpuComputeEngine::shutdown() { info_ = PtGpuDeviceInfo{}; }
bool PtGpuComputeEngine::is_ready() const noexcept { return false; }
const PtGpuDeviceInfo& PtGpuComputeEngine::device_info() const noexcept { return info_; }
bool PtGpuComputeEngine::render_frame(const PtScene& s, const PtCamera& c, const PtRenderOptions& o, std::vector<uint8_t>& out, PtRenderStats* st) {
  (void)s; (void)c; (void)o; (void)out; (void)st; return false;
}
PtGpuDeviceInfo query_pt_gpu_device(bool allow_software) { (void)allow_software; return PtGpuDeviceInfo{}; }
bool render_pathtraced_frame_gpu(const PtScene& s, const PtCamera& c, const PtRenderOptions& o, std::vector<uint8_t>& out, PtRenderStats* st, bool allow_sw) {
  (void)s; (void)c; (void)o; (void)out; (void)st; (void)allow_sw; return false;
}

#endif

}  // namespace bs::render
