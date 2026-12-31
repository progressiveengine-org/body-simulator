// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Intel Iris Xe / OpenGL ES 3.2 Hardware GPU Compute Zero-Triangle SDF Renderer (`bs_render`).
 *
 * Uses headless EGL 1.5 (`EGL_PLATFORM_DEVICE_EXT` hardware selection) + `#version 320 es`
 * Compute Shaders with Intel-i915 TDR-safe tiled 8x8 dispatches. Traces ZERO triangles!
 */
#include "render/implicit_sdf_gpu.h"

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
#include <string_view>
#include <vector>

#if defined(BS_HAS_EGL_GLES3) && (BS_HAS_EGL_GLES3 == 1)
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl32.h>
#endif

namespace bs::render {

#if defined(BS_HAS_EGL_GLES3) && (BS_HAS_EGL_GLES3 == 1)

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kDegToRad = kPi / 180.0f;
#ifndef EGL_PLATFORM_DEVICE_EXT
#define EGL_PLATFORM_DEVICE_EXT 0x313F
#endif
#ifndef EGL_PLATFORM_SURFACELESS_MESA
#define EGL_PLATFORM_SURFACELESS_MESA 0x31DD
#endif

struct Vec3 { float x = 0.0f, y = 0.0f, z = 0.0f; };
inline Vec3 v3_sub(Vec3 a, Vec3 b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 v3_cross(Vec3 a, Vec3 b) noexcept { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline float v3_len(Vec3 a) noexcept { return std::sqrt(std::max(0.0f, a.x * a.x + a.y * a.y + a.z * a.z)); }
inline Vec3 v3_norm(Vec3 a, Vec3 fb = {0.0f, 1.0f, 0.0f}) noexcept { const float l = v3_len(a); return (l > 1e-8f) ? Vec3{a.x / l, a.y / l, a.z / l} : fb; }
inline uint32_t f2u32(float f) noexcept { uint32_t u = 0u; std::memcpy(&u, &f, 4u); return u; }
inline int32_t f2i32(float f) noexcept { int32_t i = 0; std::memcpy(&i, &f, 4u); return i; }
inline float drop_h_gpu(const ImplicitFluidDrop& d) noexcept {
  if (d.height > 1e-5f) return d.height;
  const float th = std::clamp(d.contact_angle_deg, 20.0f, 145.0f) * kDegToRad;
  return std::max(d.radius * 0.12f, d.radius * (1.0f - std::cos(th)) / std::max(0.25f, std::sin(th)));
}
bool is_sw_renderer(std::string_view r) {
  std::string low; low.reserve(r.size());
  for (char c : r) low.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  return low.find("llvmpipe") != std::string::npos || low.find("softpipe") != std::string::npos ||
         low.find("swrast") != std::string::npos || low.find("swiftshader") != std::string::npos || low.find("lavapipe") != std::string::npos;
}

struct alignas(16) GpuVec4 { float x = 0.0f, y = 0.0f, z = 0.0f, w = 0.0f; };
struct alignas(16) GpuPrim {
  float p0_r0[4], p1_r1[4], ax_e1[4], ay_e2[4], az_k[4], alb_rgh[4], sss_cc_met_m[4], bmin_kind[4], bmax_op[4];
};
struct alignas(16) GpuImplicitUniforms {
  float cam_eye_exp[4], cam_fwd_hw[4], cam_right_hh[4], cam_up_floor[4];
  float scene_bmin_maxd[4], scene_bmax_omega[4], light_bg_top[4], light_bg_bot[4], floor_alb_pore[4], trace_eps_pad[4];
  int32_t dims_spp_steps[4], bis_flags_prims[4], fl_counts[4], spec_offs[4], hair_info[4];
  float bvol_orig_vs[4]; int32_t bvol_dims_off[4], bvol_coff_boff[4];
  float fvol_orig_vs[4]; int32_t fvol_dims_boff[4];
};
static_assert(sizeof(GpuVec4) == 16u && sizeof(GpuPrim) == 144u && sizeof(GpuImplicitUniforms) == 320u);

// ---------------------------------------------------------------------------
// GLSL ES 3.20 Zero-Triangle SDF Compute Shader (1:1 parity with CPU!)
// ---------------------------------------------------------------------------

constexpr const char* kSdfGlslPart0 = R"GLSL(#version 320 es
precision highp float;
precision highp int;
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
struct GpuPrim { vec4 p0_r0, p1_r1, ax_e1, ay_e2, az_k, alb_rgh, sss_cc_met_m, bmin_kind, bmax_op; };
layout(std430, binding = 0) readonly buffer PrimBuf { GpuPrim gPrims[]; };
layout(std430, binding = 1) readonly buffer SpecialBuf { vec4 gSpec[]; };
layout(std430, binding = 2) readonly buffer HairBuf { vec4 gHair[]; };
layout(std430, binding = 3) readonly buffer VolMetaBuf { int gMeta[]; };
layout(std430, binding = 4) readonly buffer VolBrickBuf { uint gBricks[]; };
layout(std430, binding = 5) buffer OutBuf { uint gOut[]; };
layout(std140, binding = 0) uniform ImplicitUniforms {
  vec4 uCamEyeExp, uCamFwdHw, uCamRightHh, uCamUpFloor;
  vec4 uSceneBminMaxD, uSceneBmaxOmega, uBgTopYaw, uBgBotShK, uFloorAlbPore, uTraceEps;
  ivec4 uDimsSppSteps, uBisFlagsPrims, uFlCounts, uSpecOffs, uHairInfo;
  vec4 uBvolOrigVs; ivec4 uBvolDimsOff, uBvolCoffBoff;
  vec4 uFvolOrigVs; ivec4 uFvolDimsBoff;
};
uniform ivec2 uTileOrigin; uniform ivec2 uTileSize;
const float kPi = 3.14159265359, kInvPi = 0.31830988618, kDegToRad = 0.01745329252;
const int kBrickStrideU32 = 1843;
shared uint wgEvals, wgLitFg, wgNonFin;

float clamp01(float v) { return clamp(v, 0.0, 1.0); }
vec3 safe_norm(vec3 v) { float l2 = dot(v, v); return (l2 > 1e-16) ? (v * inversesqrt(l2)) : vec3(0.0, 1.0, 0.0); }
float luma3(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }
float ss01(float e0, float e1, float x) { float d = e1 - e0, t = (abs(d) < 1e-6) ? ((x >= e1) ? 1.0 : 0.0) : clamp01((x - e0) / d); return t * t * (3.0 - 2.0 * t); }
float sign_nz(float x) { return (x < 0.0) ? -1.0 : 1.0; }
void build_onb(vec3 n, out vec3 t, out vec3 b) {
  float s = (n.z >= 0.0) ? 1.0 : -1.0, a = -1.0 / (s + n.z), bb = n.x * n.y * a;
  t = vec3(1.0 + s * n.x * n.x * a, s * bb, -s * n.x); b = vec3(bb, s + n.y * n.y * a, -n.y);
}
void smin_cubic(float a, float b, float k, out float od, out float oh) {
  if (k <= 1e-6) { if (a <= b) { od = a; oh = 0.0; } else { od = b; oh = 1.0; } return; }
  float u = max(k - abs(a - b), 0.0) / k, m = u * u * u * 0.5, s = m * k * (1.0 / 3.0);
  if (a < b) { od = a - s; oh = m; } else { od = b - s; oh = 1.0 - m; }
}
void smax_cubic(float a, float b, float k, out float od, out float oh) { float nd, nh; smin_cubic(-a, -b, k, nd, nh); od = -nd; oh = nh; }
float hash31(vec3 p) { return fract(sin(dot(p, vec3(127.1, 311.7, 74.7))) * 43758.5453123); }
float vnoise3(vec3 p) {
  vec3 i = floor(p), f = p - i; f = f * f * (3.0 - 2.0 * f);
  return mix(mix(mix(hash31(i), hash31(i + vec3(1, 0, 0)), f.x), mix(hash31(i + vec3(0, 1, 0)), hash31(i + vec3(1, 1, 0)), f.x), f.y),
             mix(mix(hash31(i + vec3(0, 0, 1)), hash31(i + vec3(1, 0, 1)), f.x), mix(hash31(i + vec3(0, 1, 1)), hash31(i + vec3(1, 1, 1)), f.x), f.y), f.z);
}
float sd_aabb_dist(vec3 p, vec3 mn, vec3 mx) { vec3 q = abs(p - 0.5 * (mn + mx)) - 0.5 * (mx - mn); return length(max(q, vec3(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0); }
float eval_prim_sdf(GpuPrim pr, vec3 p) {
  int kind = int(pr.bmin_kind.w + 0.5); vec3 p0 = pr.p0_r0.xyz; float r0 = pr.p0_r0.w;
  if (kind == 0) return length(p - p0) - r0;
  if (kind == 1) { vec3 pa = p - p0, ba = pr.p1_r1.xyz - p0; return length(pa - ba * clamp01(dot(pa, ba) / max(dot(ba, ba), 1e-12))) - r0; }
  if (kind == 2) {
    vec3 p1 = pr.p1_r1.xyz, ba = p1 - p0; float r1 = pr.p1_r1.w, l2 = dot(ba, ba);
    if (l2 < 1e-10) return length(p - p0) - max(r0, r1);
    float rr = r0 - r1, a2 = l2 - rr * rr; if (a2 <= 1e-10) return (r0 >= r1) ? (length(p - p0) - r0) : (length(p - p1) - r1);
    float il2 = 1.0 / l2; vec3 pa = p - p0; float y = dot(pa, ba), z = y - l2;
    vec3 xv = pa * l2 - ba * y; float x2 = dot(xv, xv), y2 = y * y * l2, z2 = z * z * l2, k = sign_nz(rr) * rr * rr * x2;
    if (sign_nz(z) * a2 * z2 > k) return sqrt(max(0.0, x2 + z2)) * il2 - r1;
    if (sign_nz(y) * a2 * y2 < k) return sqrt(max(0.0, x2 + y2)) * il2 - r0;
    return (sqrt(max(0.0, x2 * a2 * il2)) + y * rr) * il2 - r0;
  }
  vec3 rel = p - p0, q = vec3(dot(rel, pr.ax_e1.xyz), dot(rel, pr.ay_e2.xyz), dot(rel, pr.az_k.xyz));
  if (kind == 4) { float qxz = length(q.xz) - r0; return sqrt(qxz * qxz + q.y * q.y) - pr.p1_r1.w; }
  vec3 rad = max(pr.p1_r1.xyz, vec3(1e-4));
  if (kind == 3) { float k0 = length(q / rad); return (k0 < 1e-6) ? -min(rad.x, min(rad.y, rad.z)) : (k0 * (k0 - 1.0) / max(length(q / (rad * rad)), 1e-8)); }
  float e1 = clamp(pr.ax_e1.w, 0.45, 2.0), e2 = clamp(pr.ay_e2.w, 0.45, 2.0), p2 = 2.0 / e2, p1 = 2.0 / e1;
  vec3 u = abs(q) / rad + vec3(1e-7); float axz = pow(u.x, p2) + pow(u.z, p2), stot = pow(axz, e2 / e1) + pow(u.y, p1);
  float fv = pow(stot, 0.5 * e1), df = 0.5 * e1 * pow(stot, 0.5 * e1 - 1.0), dr = (e2 / e1) * pow(axz, e2 / e1 - 1.0);
  float gx = df * dr * p2 * pow(u.x, p2 - 1.0) / rad.x, gz = df * dr * p2 * pow(u.z, p2 - 1.0) / rad.z, gy = df * p1 * pow(u.y, p1 - 1.0) / rad.y;
  float de = (fv - 1.0) / max(sqrt(gx * gx + gy * gy + gz * gz), 1.0 / max(rad.x, max(rad.y, rad.z)));
  return (de > 0.0) ? (de * 0.85) : de;
}
)GLSL";

constexpr const char* kSdfGlslPart1 = R"GLSL(
vec4 bspline_w(float t) { float om = 1.0 - t, t2 = t * t, t3 = t2 * t; return vec4(om * om * om, 3.0 * t3 - 6.0 * t2 + 4.0, -3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0, t3) * (1.0 / 6.0); }
float eval_sparse_vol(vec3 orig, float vs, ivec3 dims, int bidx_off, int coarse_off, int brick_u32_off, vec3 p, inout vec3 o_alb, inout uint o_mat, bool fm) {
  if (vs <= 0.0 || dims.x <= 0) return 1e6;
  float bm = vs * 8.0, dbox = sd_aabb_dist(p, orig, orig + vec3(dims) * bm);
  if (dbox > 0.0) return dbox + vs * 0.5;
  vec3 g = (p - orig) / vs, fb = g * 0.125; ivec3 b = clamp(ivec3(floor(fb)), ivec3(0), dims - ivec3(1));
  int bi = gMeta[bidx_off + (b.z * dims.y + b.y) * dims.x + b.x];
  if (bi >= 0) {
    vec3 u = g - vec3(b * 8); ivec3 iv = clamp(ivec3(floor(u)), ivec3(0), ivec3(7));
    vec3 tf = clamp(u - vec3(iv), vec3(0.0), vec3(1.0));
    vec4 wx = bspline_w(tf.x), wy = bspline_w(tf.y), wz = bspline_w(tf.z);
    int base = brick_u32_off + bi * kBrickStrideU32;
    if (fm) { uint pk = gBricks[base + 1331 + (iv.z * 8 + iv.y) * 8 + iv.x]; o_alb = vec3(float(pk & 255u), float((pk >> 8u) & 255u), float((pk >> 16u) & 255u)) * (1.0 / 255.0); o_mat = (pk >> 24u) & 255u; }
    float acc = 0.0;
    for (int dz = 0; dz < 4; ++dz) {
      float sy = 0.0; int zo = base + (iv.z + dz) * 121;
      for (int dy = 0; dy < 4; ++dy) {
        int yzo = zo + (iv.y + dy) * 11 + iv.x;
        sy += wy[dy] * (wx.x * uintBitsToFloat(gBricks[yzo]) + wx.y * uintBitsToFloat(gBricks[yzo + 1]) + wx.z * uintBitsToFloat(gBricks[yzo + 2]) + wx.w * uintBitsToFloat(gBricks[yzo + 3]));
      }
      acc += wz[dz] * sy;
    }
    return acc;
  }
  int cx = dims.x + 1, cy = dims.y + 1, i000 = coarse_off + (b.z * cy + b.y) * cx + b.x;
  vec3 t = clamp(fb - vec3(b), vec3(0.0), vec3(1.0));
  float dc = mix(mix(mix(intBitsToFloat(gMeta[i000]), intBitsToFloat(gMeta[i000 + 1]), t.x), mix(intBitsToFloat(gMeta[i000 + cx]), intBitsToFloat(gMeta[i000 + cx + 1]), t.x), t.y),
                 mix(mix(intBitsToFloat(gMeta[i000 + cx * cy]), intBitsToFloat(gMeta[i000 + cx * cy + 1]), t.x), mix(intBitsToFloat(gMeta[i000 + cx * cy + cx]), intBitsToFloat(gMeta[i000 + cx * cy + cx + 1]), t.x), t.y), t.z);
  float smag = max(vs * 1.5, abs(dc) - bm * 0.45);
  return (dc >= 0.0) ? smag : -smag;
}
float eval_drop_sdf(int idx, vec3 p) {
  int base = uSpecOffs.x + idx * 5; vec4 v0 = gSpec[base], v1 = gSpec[base + 1];
  vec3 c = v0.xyz, n = safe_norm(v1.xyz); float R = max(1e-4, v0.w), H = max(1e-4, v1.w), rs = (R * R + H * H) / (2.0 * H);
  float od, oh; smax_cubic(length(p - (c + n * (H - rs))) - rs, -dot(p - c, n) - H * 0.25, min(R, H) * 0.18, od, oh); return od;
}
float eval_puddle_sdf(int idx, vec3 p) {
  int base = uSpecOffs.y + idx * 6; vec4 v0 = gSpec[base], v1 = gSpec[base + 1], v5 = gSpec[base + 5];
  vec3 c = v0.xyz, n = safe_norm(v1.xyz), tx, tz; build_onb(n, tx, tz);
  float rx = max(1e-4, v0.w), rz = max(1e-4, v1.w), thick = max(1e-4, v5.x); vec3 rel = p - c;
  float rell = (length(vec2(dot(rel, tx) / rx, dot(rel, tz) / rz)) - 1.0) * min(rx, rz);
  float dy = abs(dot(rel, n) - 0.5 * thick) - 0.5 * thick, rr = min(thick * 0.45, 0.002);
  vec2 q = vec2(rell + rr, dy + rr); return length(max(q, vec2(0.0))) + min(max(q.x, q.y), 0.0) - rr;
}
float eval_filament_sdf(int idx, vec3 p) {
  int base = uSpecOffs.z + idx * 6; vec4 v0 = gSpec[base], v1 = gSpec[base + 1], v5 = gSpec[base + 5];
  vec3 p0 = v0.xyz, p1 = v1.xyz; float re = v0.w, rm = v1.w, sag = v5.x, rq = mix(re, rm, 0.65);
  vec3 pm = 0.5 * (p0 + p1) - vec3(0, sag, 0), pa = mix(p0, p1, 0.25) - vec3(0, sag * 0.75, 0), pb = mix(p0, p1, 0.75) - vec3(0, sag * 0.75, 0);
  vec3 a0 = pa - p0, a1 = pm - pa, a2 = pb - pm, a3 = p1 - pb;
  float t0 = clamp01(dot(p - p0, a0) / max(dot(a0, a0), 1e-10)), d0 = length((p - p0) - a0 * t0) - mix(re, rq, t0);
  float t1 = clamp01(dot(p - pa, a1) / max(dot(a1, a1), 1e-10)), d1 = length((p - pa) - a1 * t1) - mix(rq, rm, t1);
  float t2 = clamp01(dot(p - pm, a2) / max(dot(a2, a2), 1e-10)), d2 = length((p - pm) - a2 * t2) - mix(rm, rq, t2);
  float t3 = clamp01(dot(p - pb, a3) / max(dot(a3, a3), 1e-10)), d3 = length((p - pb) - a3 * t3) - mix(rq, re, t3);
  float k = max(rm * 1.2, 0.0008), da, db, dc, ht;
  smin_cubic(d0, d1, k, da, ht); smin_cubic(d2, d3, k, db, ht); smin_cubic(da, db, k, dc, ht); return dc;
}
float eval_cut_sdf(int idx, vec3 p, out float out_depth) {
  int base = uSpecOffs.w + idx * 4; vec4 v0 = gSpec[base], v1 = gSpec[base + 1], v2 = gSpec[base + 2];
  vec3 p0 = v0.xyz, p1 = v1.xyz, ddir = safe_norm(v2.xyz), seg = p1 - p0; float l2 = dot(seg, seg);
  float s = (l2 > 1e-10) ? clamp01(dot(p - p0, seg) / l2) : 0.5;
  vec3 rel = p - (p0 + seg * s); float zin = dot(rel, ddir), xlat = length(rel - ddir * zin);
  float taper = sin(kPi * clamp(s, 0.02, 0.98)), ds = max(0.001, v1.w * (0.20 + 0.80 * taper));
  float ws = max(0.0004, v0.w * taper * (1.0 - 0.58 * clamp01(zin / ds))); out_depth = max(0.0, zin);
  float dx = xlat - ws, dz = max(zin - ds, -0.04 - zin);
  return (length(max(vec2(dx, dz), vec2(0.0))) + min(max(dx, dz), 0.0)) * 0.68;
}
struct SdfSamp { float dist, rough, sss, cc, met, fl_cov; vec3 alb; uint mat_id; int fl_base; };
SdfSamp eval_solid(vec3 p, bool fm) {
  SdfSamp o; o.dist = 1e6; o.alb = vec3(0.62, 0.43, 0.35); o.rough = 0.46; o.sss = 1.0; o.cc = 0.12; o.met = 0.0; o.mat_id = 41u; o.fl_cov = 0.0; o.fl_base = -1;
  int npr = uBisFlagsPrims.z;
  for (int i = 0; i < npr; ++i) {
    GpuPrim pr = gPrims[i]; int op = int(pr.bmax_op.w + 0.5); float bk = pr.az_k.w;
    if (o.dist < 1e5 && op != 2) {
      float lb = sd_aabb_dist(p, pr.bmin_kind.xyz, pr.bmax_op.xyz);
      if (op == 1) { if (lb > bk + 0.02) continue; } else if (lb > o.dist + bk + 0.002) continue;
    }
    float dp = eval_prim_sdf(pr, p);
    if (o.dist > 1e5) { o.dist = dp; if (fm) { o.alb = pr.alb_rgh.xyz; o.rough = pr.alb_rgh.w; o.sss = pr.sss_cc_met_m.x; o.cc = pr.sss_cc_met_m.y; o.met = pr.sss_cc_met_m.z; o.mat_id = uint(pr.sss_cc_met_m.w + 0.5); } }
    else if (op == 0) {
      float nd, h; smin_cubic(o.dist, dp, bk, nd, h); o.dist = nd;
      if (fm) { o.alb = mix(o.alb, pr.alb_rgh.xyz, h); o.rough = mix(o.rough, pr.alb_rgh.w, h); o.sss = mix(o.sss, pr.sss_cc_met_m.x, h); o.cc = mix(o.cc, pr.sss_cc_met_m.y, h); o.met = mix(o.met, pr.sss_cc_met_m.z, h); if (h > 0.5) o.mat_id = uint(pr.sss_cc_met_m.w + 0.5); }
    } else if (op == 1) { float nd, h; smax_cubic(o.dist, -dp, bk, nd, h); o.dist = nd; }
    else if (op == 2) { float nd, h; smax_cubic(o.dist, dp, bk, nd, h); o.dist = nd; }
    else if (dp < o.dist) { o.dist = dp; if (fm) { o.alb = pr.alb_rgh.xyz; o.rough = pr.alb_rgh.w; o.sss = pr.sss_cc_met_m.x; o.cc = pr.sss_cc_met_m.y; o.met = pr.sss_cc_met_m.z; o.mat_id = uint(pr.sss_cc_met_m.w + 0.5); } }
  }
  if (uBvolOrigVs.w > 0.0) {
    vec3 valb = o.alb; uint vmid = o.mat_id;
    float dv = eval_sparse_vol(uBvolOrigVs.xyz, uBvolOrigVs.w, uBvolDimsOff.xyz, uBvolDimsOff.w, uBvolCoffBoff.x, uBvolCoffBoff.y, p, valb, vmid, fm);
    if (uFvolOrigVs.w > 0.0) {
      float fdb = sd_aabb_dist(p, uFvolOrigVs.xyz, uFvolOrigVs.xyz + vec3(uFvolDimsBoff.xyz) * (uFvolOrigVs.w * 8.0));
      if (fdb < 0.0) {
        vec3 falb = valb; uint fmid = vmid;
        float df = eval_sparse_vol(uFvolOrigVs.xyz, uFvolOrigVs.w, uFvolDimsBoff.xyz, uBvolCoffBoff.z, uBvolCoffBoff.w, uFvolDimsBoff.w, p, falb, fmid, fm);
        float bl = clamp01(-fdb / max(0.01, uFvolOrigVs.w * 4.0)); dv = mix(dv, df, bl);
        if (fm) { valb = mix(valb, falb, bl); if (bl > 0.5) vmid = fmid; }
      }
    }
    if (o.dist > 1e5 || dv < o.dist) {
      o.dist = dv; if (fm) { o.alb = valb; o.mat_id = vmid; o.rough = (vmid == 41u) ? 0.45 : ((vmid == 44u) ? 0.24 : 0.52); o.sss = (vmid == 41u || vmid == 44u) ? 1.0 : 0.15; o.cc = (vmid == 41u) ? 0.14 : ((vmid == 44u) ? 0.48 : 0.08); o.met = 0.0; }
    }
  }
  int ncuts = uFlCounts.w; float bcb = 0.0, bcd = 0.0, bbl = 0.0;
  for (int i = 0; i < ncuts; ++i) {
    float dm, dc = eval_cut_sdf(i, p, dm), nd, h; vec4 v3 = gSpec[uSpecOffs.w + i * 4 + 3];
    smax_cubic(o.dist, -dc, max(1e-4, v3.x), nd, h); if (h > bcb) { bcb = h; bcd = dm; bbl = clamp01(v3.y); } o.dist = nd;
  }
  if (fm && bcb > 0.01) {
    float lob = vnoise3(p * 420.0), stri = 0.5 + 0.5 * sin(p.x * 520.0 + p.y * 180.0 + lob * 2.2);
    float wf = ss01(0.0014, 0.0028, bcd), wm = ss01(0.0052, 0.0074, bcd);
    vec3 cst = mix(mix(vec3(0.80, 0.43, 0.39), vec3(0.88, 0.67, 0.22) * (0.84 + 0.28 * lob), wf), vec3(0.46, 0.075, 0.070) * (0.82 + 0.28 * stri), wm);
    if (bbl > 0.01) cst = mix(cst, vec3(0.22, 0.015, 0.015), ss01(0.0065, 0.0105, bcd) * bbl * 0.72);
    o.alb = mix(o.alb, cst, bcb); o.rough = mix(o.rough, mix(0.32, 0.16, wm), bcb); o.cc = mix(o.cc, mix(0.40, 0.86, wm), bcb); o.sss = mix(o.sss, 0.55, bcb);
  }
  return o;
}
SdfSamp eval_scene(vec3 p, bool fm, inout uint evals) {
  evals += 1u; SdfSamp o = eval_solid(p, fm);
  int nd = uFlCounts.x, npd = uFlCounts.y, nfl = uFlCounts.z; if (nd == 0 && npd == 0 && nfl == 0) return o;
  float dfl = 1e6, kfl = 0.0012; int bbase = -1;
  for (int i = 0; i < nd; ++i) { float dd = eval_drop_sdf(i, p), ki = gSpec[uSpecOffs.x + i * 5 + 2].x; if (dfl > 1e5) { dfl = dd; kfl = ki; bbase = uSpecOffs.x + i * 5; } else { float n2, h; smin_cubic(dfl, dd, max(kfl, ki), n2, h); dfl = n2; if (h > 0.5) { kfl = ki; bbase = uSpecOffs.x + i * 5; } } }
  for (int i = 0; i < npd; ++i) { float dp = eval_puddle_sdf(i, p), ki = gSpec[uSpecOffs.y + i * 6 + 2].x; if (dfl > 1e5) { dfl = dp; kfl = ki; bbase = uSpecOffs.y + i * 6; } else { float n2, h; smin_cubic(dfl, dp, max(kfl, ki), n2, h); dfl = n2; if (h > 0.5) { kfl = ki; bbase = uSpecOffs.y + i * 6; } } }
  for (int i = 0; i < nfl; ++i) { float df = eval_filament_sdf(i, p), ki = gSpec[uSpecOffs.z + i * 6 + 2].x; if (dfl > 1e5) { dfl = df; kfl = ki; bbase = uSpecOffs.z + i * 6; } else { float n2, h; smin_cubic(dfl, df, max(kfl, ki), n2, h); dfl = n2; if (h > 0.5) { kfl = ki; bbase = uSpecOffs.z + i * 6; } } }
  if (dfl < 1e5) { if (o.dist > 1e5) { o.dist = dfl; o.fl_cov = 1.0; o.fl_base = bbase; } else { float n2, h; smin_cubic(o.dist, dfl, max(0.0002, kfl), n2, h); o.dist = n2; o.fl_cov = h; o.fl_base = bbase; } }
  return o;
}
)GLSL";

constexpr const char* kSdfGlslPart2 = R"GLSL(
vec3 rot_yaw(vec3 d, float deg) { float r = deg * kDegToRad, c = cos(r), s = sin(r); return vec3(d.x * c + d.z * s, d.y, -d.x * s + d.z * c); }
float eval_fresnel(float cti, float ior) {
  float c = clamp01(cti), g2 = ior * ior - 1.0 + c * c; if (g2 <= 0.0) return 1.0;
  float g = sqrt(g2), t1 = (g - c) / max(1e-6, g + c), t2 = (c * (g + c) - 1.0) / max(1e-6, c * (g - c) + 1.0);
  return clamp01(0.5 * t1 * t1 * (1.0 + t2 * t2));
}
float ggx_d(float ndh, float a) { float a2 = a * a, d = ndh * ndh * (a2 - 1.0) + 1.0; return a2 / max(1e-7, kPi * d * d); }
float smith_g(float ndv, float ndl, float a) { float a2 = a * a; return 0.5 / max(1e-6, ndl * sqrt(a2 + (1.0 - a2) * ndv * ndv) + ndv * sqrt(a2 + (1.0 - a2) * ndl * ndl)); }
float schlick(float c, float f0) { float m = clamp01(1.0 - c), m2 = m * m; return f0 + (1.0 - f0) * (m2 * m2 * m); }
struct Rig { vec3 kd, kc, fd, fc, rd, rc; };
Rig make_rig(float yaw) {
  Rig r; r.kd = safe_norm(rot_yaw(vec3(-0.52, 0.56, 0.64), yaw - 28.0)); r.kc = vec3(3.10, 2.98, 2.86);
  r.fd = safe_norm(rot_yaw(vec3(0.78, 0.20, 0.59), yaw - 28.0)); r.fc = vec3(0.72, 0.78, 0.88);
  r.rd = safe_norm(rot_yaw(vec3(-0.46, 0.52, -0.72), yaw - 28.0)); r.rc = vec3(1.55, 1.52, 1.48); return r;
}
vec3 eval_env(vec3 dir, Rig rig) {
  vec3 col = mix(uBgBotShK.xyz, uBgTopYaw.xyz, clamp01(dir.y * 0.5 + 0.5));
  float kd = max(0.0, dot(dir, rig.kd)), rd = max(0.0, dot(dir, rig.rd)), fd = max(0.0, dot(dir, rig.fd));
  return col + rig.kc * (0.65 * pow(max(1e-6, kd), 14.0) + 0.08 * pow(max(1e-6, kd), 3.0)) + rig.rc * (0.45 * pow(max(1e-6, rd), 12.0)) + rig.fc * (0.14 * pow(max(1e-6, fd), 4.0));
}
vec3 eval_pbr(vec3 alb, float rgh, float cc, float met, float sss, vec3 n, vec3 wo, vec3 wi, vec3 lcol, vec3 sss_g) {
  float ndlr = dot(n, wi), ndl = max(0.0, ndlr), ndv = max(1e-4, dot(n, wo)), wrap = 0.24 * sss, wndl = clamp01((ndlr + wrap) / (1.0 + wrap));
  float tb = ss01(-0.22, 0.14, ndlr) * (1.0 - ss01(0.14, 0.52, ndlr)) * sss;
  vec3 diff = (alb * vec3(1.0 + 0.22 * tb, 1.0 - 0.06 * tb, 1.0 - 0.16 * tb) * (kInvPi * (1.0 - met) * wndl) + alb * sss_g) * lcol;
  if (ndl <= 0.0) return diff;
  vec3 h = safe_norm(wo + wi); float ndh = max(0.0, dot(n, h)), vdh = max(0.0, dot(wo, h)), a = max(0.025, rgh * rgh);
  vec3 f0 = mix(vec3(mix(0.028, 0.80, met)), alb, met); float om = clamp01(1.0 - vdh), f5 = om * om * om * om * om;
  vec3 spec = (f0 + (vec3(1.0) - f0) * f5) * (min(16.0, ggx_d(ndh, a) * smith_g(ndv, ndl, a)) * ndl) * lcol;
  if (cc > 0.01) spec += lcol * (cc * schlick(vdh, 0.04) * min(22.0, ggx_d(ndh, 0.045) * smith_g(ndv, ndl, 0.045)) * ndl);
  return diff + spec;
}
float eval_shadow(vec3 ro, vec3 rd, float t0, float tmax, float ks, inout uint ev) {
  float res = 1.0, t = t0, prev = 1e20;
  for (int i = 0; i < 36 && t < tmax; ++i) {
    ev += 1u; float h = eval_solid(ro + rd * t, false).dist; if (h < 1e-4) return 0.0;
    float y = (i == 0) ? 0.0 : (h * h / max(1e-6, 2.0 * prev));
    res = min(res, ks * sqrt(max(0.0, h * h - y * y)) / max(1e-4, t - y));
    prev = h; t += clamp(h, 0.004, 0.25); if (res < 0.005) return 0.0;
  }
  return clamp01(res);
}
float eval_ao(vec3 p, vec3 n, inout uint ev) {
  float ds[5] = float[5](0.008, 0.020, 0.045, 0.095, 0.180), occ = 0.0, w = 0.55;
  for (int i = 0; i < 5; ++i) { ev += 1u; occ += w * max(0.0, ds[i] - eval_solid(p + n * ds[i], false).dist) / ds[i]; w *= 0.62; }
  return clamp01(1.0 - 0.92 * occ);
}
vec3 eval_sss(vec3 p, vec3 n, vec3 ldir, vec3 vdir, float sss_s, inout uint ev) {
  if (sss_s <= 0.02) return vec3(0.0);
  float ds[4] = float[4](0.004, 0.011, 0.024, 0.046), thin = 0.0, wsum = 0.0;
  for (int i = 0; i < 4; ++i) {
    ev += 2u; float di = eval_solid(p - n * ds[i], false).dist, dl = eval_solid(p + ldir * ds[i], false).dist, wi = 1.0 / float(i + 1);
    thin += wi * (0.45 * clamp01((di + ds[i]) / (1.5 * ds[i])) + 0.55 * clamp01((dl + ds[i]) / (1.5 * ds[i]))); wsum += wi;
  }
  thin = clamp01(thin / max(1e-4, wsum));
  float back = pow(max(1e-6, clamp01(dot(vdir, -(ldir + n * 0.35)))), 2.5), rim = pow(max(1e-6, clamp01(1.0 - max(0.0, dot(n, vdir)))), 2.2);
  return vec3(0.92, 0.26, 0.14) * (sss_s * thin * (0.28 + 0.95 * back + 0.25 * rim));
}
vec3 eval_caustics(vec3 p, vec3 n, vec3 ldir) {
  vec3 mul = vec3(1.0); int nd = uFlCounts.x;
  for (int i = 0; i < nd; ++i) {
    int base = uSpecOffs.x + i * 5; vec4 v0 = gSpec[base], v1 = gSpec[base + 1], v2 = gSpec[base + 2], v3 = gSpec[base + 3];
    vec3 rel = p - v0.xyz; float R = max(1e-4, v0.w); if (dot(rel, rel) > 9.0 * R * R) continue;
    vec3 ns = safe_norm(v1.xyz); float H = max(1e-4, v1.w), ln = max(0.18, dot(ldir, ns));
    vec3 ltan = ldir - ns * dot(ldir, ns); float ltl = length(ltan); vec3 opp = (ltl > 1e-4) ? (-ltan / ltl) : vec3(1, 0, 0);
    vec3 trel = rel - ns * dot(rel, ns), shs = ltan * (-H * 0.65 / ln), dsh = trel - shs;
    float rsh = length(dsh) / R, sh_att = 1.0 - 0.54 * exp(-rsh * rsh * 2.4);
    float rc = length(trel - shs * 1.18) / R, along = dot(dsh, opp) / R, perp = length(dsh - opp * dot(dsh, opp)) / R;
    float cres = exp(-pow((rc - 0.36) / 0.24, 2.0)) * ss01(-0.10, 0.42, along) * exp(-perp * perp * 2.2);
    mul *= (vec3(sh_att) + exp(-v3.xyz * (2.0 * H)) * (clamp01((v2.y - 1.15) * 3.8) * 2.45 * cres));
  }
  return mul;
}
vec3 shade_solid(vec3 p, vec3 ng, vec3 wo, SdfSamp sp, Rig rig, inout uint ev) {
  vec3 n = ng;
  if ((uBisFlagsPrims.y & 16) != 0 && sp.mat_id == 41u && uFloorAlbPore.w > 1e-4) {
    vec3 t, b; build_onb(ng, t, b); vec3 ps = p * 290.0;
    n = safe_norm(ng - t * ((vnoise3(ps + t * 0.22) - vnoise3(ps - t * 0.22)) * uFloorAlbPore.w) - b * ((vnoise3(ps + b * 0.22) - vnoise3(ps - b * 0.22)) * uFloorAlbPore.w));
  }
  float ao = ((uBisFlagsPrims.y & 4) != 0) ? eval_ao(p, ng, ev) : 1.0;
  float sh = ((uBisFlagsPrims.y & 2) != 0) ? eval_shadow(p + ng * 0.0018, rig.kd, 0.004, 3.0, uBgBotShK.w, ev) : 1.0;
  vec3 cmul = (uFlCounts.x > 0) ? eval_caustics(p, ng, rig.kd) : vec3(1.0);
  vec3 sk = ((uBisFlagsPrims.y & 8) != 0) ? eval_sss(p, ng, rig.kd, wo, sp.sss, ev) : vec3(0.0);
  vec3 sr = ((uBisFlagsPrims.y & 8) != 0) ? eval_sss(p, ng, rig.rd, wo, sp.sss, ev) : vec3(0.0);
  vec3 rad = eval_pbr(sp.alb, sp.rough, sp.cc, sp.met, sp.sss, n, wo, rig.kd, rig.kc * sh * cmul, sk) +
             eval_pbr(sp.alb, sp.rough, sp.cc, sp.met, sp.sss, n, wo, rig.fd, rig.fc * ao, vec3(0.0)) +
             eval_pbr(sp.alb, sp.rough, sp.cc, sp.met, sp.sss, n, wo, rig.rd, rig.rc, sr);
  float fe = schlick(max(0.0, dot(n, wo)), mix(0.03, 0.70, sp.met));
  return rad + sp.alb * eval_env(n, rig) * (0.38 * ao * (1.0 - sp.met)) + eval_env(reflect(-wo, n), rig) * ((fe * (1.0 - sp.rough * 0.7) + sp.cc * 0.35) * ao * 0.55);
}
)GLSL";

constexpr const char* kSdfGlslPart3 = R"GLSL(
vec3 tetra_norm(vec3 p, float h, bool solid_only, inout uint ev) {
  float d0, d1, d2, d3;
  if (solid_only) {
    ev += 4u;
    d0 = eval_solid(p + vec3( h, -h, -h), false).dist; d1 = eval_solid(p + vec3(-h, -h,  h), false).dist;
    d2 = eval_solid(p + vec3(-h,  h, -h), false).dist; d3 = eval_solid(p + vec3( h,  h,  h), false).dist;
  } else {
    d0 = eval_scene(p + vec3( h, -h, -h), false, ev).dist; d1 = eval_scene(p + vec3(-h, -h,  h), false, ev).dist;
    d2 = eval_scene(p + vec3(-h,  h, -h), false, ev).dist; d3 = eval_scene(p + vec3( h,  h,  h), false, ev).dist;
  }
  return safe_norm(vec3(d0 - d1 - d2 + d3, -d0 - d1 + d2 + d3, -d0 + d1 - d2 + d3));
}
bool hit_aabb(vec3 ro, vec3 invd, vec3 mn, vec3 mx, float t0, float t1, out float oen, out float oex) {
  vec3 a = (mn - ro) * invd, b = (mx - ro) * invd, lo = min(a, b), hi = max(a, b);
  float en = max(max(lo.x, lo.y), lo.z), ex = min(min(hi.x, hi.y), hi.z);
  if (ex < max(en, t0) || en >= t1) return false; oen = max(en, t0); oex = min(ex, t1); return true;
}
bool hit_sphere(vec3 ro, vec3 rd, vec3 c, float r, float t0, float t1, out float ot) {
  vec3 oc = ro - c; float b = dot(oc, rd), disc = b * b - (dot(oc, oc) - r * r); if (disc < 0.0) return false;
  float sd = sqrt(disc), t = -b - sd; if (t <= t0) t = -b + sd; if (t <= t0 || t >= t1) return false; ot = t; return true;
}
bool trace_eyes(vec3 ro, vec3 rd, float t0, float tmax, out float bt, out int bi, out bool is_c, out vec3 bp, out vec3 bn) {
  bt = tmax; bi = -1; is_c = false; bp = vec3(0); bn = vec3(0, 1, 0);
  for (int i = 0; i < uBisFlagsPrims.w; ++i) {
    vec4 e0 = gSpec[i * 5], e1 = gSpec[i * 5 + 1], e2 = gSpec[i * 5 + 2];
    vec3 ec = e0.xyz, gz = safe_norm(e1.xyz), cc = ec + gz * e2.w; float ts, tc;
    if (hit_sphere(ro, rd, ec, e0.w, t0, bt, ts)) { bt = ts; bi = i; is_c = false; bp = ro + rd * ts; bn = safe_norm(bp - ec); }
    if (hit_sphere(ro, rd, cc, e1.w, t0, bt, tc)) { vec3 pc = ro + rd * tc; if (dot(pc - ec, gz) > e0.w * 0.62) { bt = tc; bi = i; is_c = true; bp = pc; bn = safe_norm(pc - cc); } }
  }
  return bi >= 0;
}
vec3 shade_eye(int ei, bool is_c, vec3 pos, vec3 n, vec3 rd, Rig rig) {
  vec3 wo = -rd; vec4 e0 = gSpec[ei * 5], e1 = gSpec[ei * 5 + 1], e2 = gSpec[ei * 5 + 2], e3 = gSpec[ei * 5 + 3], e4 = gSpec[ei * 5 + 4];
  vec3 ec = e0.xyz, gz = safe_norm(e1.xyz), up = safe_norm(e2.xyz - gz * dot(e2.xyz, gz)), rt = safe_norm(cross(up, gz)); up = cross(gz, rt);
  vec3 sc_col = e4.xyz;
  if (!is_c) return eval_pbr(sc_col, 0.16, 0.88, 0.0, 0.25, n, wo, rig.kd, rig.kc, vec3(0)) + eval_pbr(sc_col, 0.16, 0.88, 0.0, 0.25, n, wo, rig.fd, rig.fc, vec3(0)) + sc_col * eval_env(n, rig) * 0.42;
  float ior = max(1.01, e4.w), fc = eval_fresnel(max(0.0, dot(n, wo)), ior);
  vec3 h = safe_norm(wo + rig.kd); float gl = min(36.0, ggx_d(max(0.0, dot(n, h)), 0.018)) * max(0.0, dot(n, rig.kd)) * 0.06;
  vec3 spc = eval_env(reflect(rd, n), rig) * (fc * 1.4) + rig.kc * (gl * (0.25 + fc));
  vec3 refr = refract(rd, n, 1.0 / ior); if (dot(refr, refr) < 1e-6) refr = rd;
  float iris_r = max(1e-4, e3.w), pup_r = max(1e-4, e3.w * 0.345);
  vec3 ic = ec + gz * sqrt(max(1e-6, e0.w * e0.w - iris_r * iris_r)); float den = dot(refr, gz);
  vec3 pi = (abs(den) > 1e-5) ? (pos + refr * clamp(dot(ic - pos, gz) / den, 0.0, 0.015)) : pos;
  vec3 irel = pi - ic; float ix = dot(irel, rt), iy = dot(irel, up), rn = sqrt(ix * ix + iy * iy) / iris_r, pr = pup_r / iris_r;
  vec3 ialb = vec3(0.002, 0.002, 0.003);
  if (rn >= pr) {
    if (rn <= 1.04) {
      float ang = (abs(ix) + abs(iy) > 1e-6) ? atan(iy, ix) : 0.0, fib = 0.55 + 0.30 * sin(ang * 36.0 + rn * 7.0) + 0.15 * cos(ang * 68.0 - rn * 11.0);
      ialb = mix(e3.xyz * ((0.68 + 0.60 * fib) * (1.0 - 0.62 * ss01(0.80, 1.02, rn)) * ss01(pr, pr + 0.06, rn)), sc_col, ss01(0.96, 1.04, rn));
    } else ialb = sc_col;
  }
  return spc + (ialb * rig.kc * (kInvPi * max(0.15, dot(gz, rig.kd)) * 1.15) + ialb * rig.fc * (kInvPi * 0.65)) * (1.0 - fc);
}
bool trace_hair(vec3 ro, vec3 rd, vec3 invd, float t0, float tmax, out float bt, out int bseg, out float bs, out vec3 bn, out vec3 btg) {
  bt = tmax; bseg = -1; bs = 0.0; bn = vec3(0, 1, 0); btg = vec3(0, 1, 0);
  if (uHairInfo.x <= 0) return false;
  float te, tx; if (!hit_aabb(ro, invd, gHair[0].xyz, gHair[1].xyz, t0, bt, te, tx)) return false;
  int st[48]; int sp = 0, cur = 0;
  for (int g = 0; g < 4096; ++g) {
    vec4 n0 = gHair[cur * 2], n1 = gHair[cur * 2 + 1]; int lf = floatBitsToInt(n0.w), cnt = floatBitsToInt(n1.w);
    if (cnt > 0) {
      for (int i = 0; i < cnt; ++i) {
        int si = gMeta[uHairInfo.w + lf + i], sb = uHairInfo.z + si * 3; vec4 s0 = gHair[sb], s1 = gHair[sb + 1];
        vec3 p0 = s0.xyz, a = s1.xyz - p0; float l2 = dot(a, a); if (l2 < 1e-12) continue;
        float il = inversesqrt(l2); vec3 tg = a * il; float dd = dot(rd, tg), aq = 1.0 - dd * dd; if (aq < 1e-6) continue;
        vec3 w0 = ro - p0; float wdt = dot(w0, tg); vec3 dp = rd - tg * dd, wp = w0 - tg * wdt;
        float tmid = -dot(wp, dp) / aq, isin = inversesqrt(aq), rmax = max(s0.w, s1.w);
        if (tmid + rmax * isin <= t0 || tmid - rmax * isin >= bt) continue;
        float sm = (wdt + tmid * dd) * il; if (sm < -0.02 || sm > 1.02) continue;
        float rs = mix(s0.w, s1.w, clamp01(sm)); vec3 qp = wp + dp * tmid; float d2 = dot(qp, qp); if (d2 >= rs * rs) continue;
        float dt = sqrt(max(0.0, rs * rs - d2)) * isin, th = tmid - dt; if (th <= t0) th = tmid + dt; if (th <= t0 || th >= bt) continue;
        float sh = clamp01((wdt + th * dd) * il); vec3 rv = (ro + rd * th) - (p0 + a * sh); rv -= tg * dot(rv, tg);
        vec3 nc = (dot(rv, rv) > 1e-16) ? safe_norm(rv) : safe_norm(-dp); if (dot(nc, rd) > 0.0) nc = -nc;
        bt = th; bseg = si; bs = sh; bn = nc; btg = tg;
      }
      if (sp == 0) break; cur = st[--sp];
    } else {
      int c0 = lf, c1 = lf + 1; float e0, x0, e1, x1;
      bool h0 = hit_aabb(ro, invd, gHair[c0 * 2].xyz, gHair[c0 * 2 + 1].xyz, t0, bt, e0, x0);
      bool h1 = hit_aabb(ro, invd, gHair[c1 * 2].xyz, gHair[c1 * 2 + 1].xyz, t0, bt, e1, x1);
      if (h0 && h1) { if (e0 <= e1) { if (sp < 48) st[sp++] = c1; cur = c0; } else { if (sp < 48) st[sp++] = c0; cur = c1; } }
      else if (h0) cur = c0; else if (h1) cur = c1; else { if (sp == 0) break; cur = st[--sp]; }
    }
  }
  return bseg >= 0;
}
vec3 shade_hair(int si, float s, vec3 n, vec3 tg, vec3 wo, Rig rig) {
  vec4 s2 = gHair[uHairInfo.z + si * 3 + 2]; vec3 alb = s2.xyz;
  float rgh = clamp(fract(s2.w), 0.16, 0.48), ao = clamp(floor(s2.w) * 0.004, 0.25, 1.0), br = clamp(0.17 + 0.18 * rgh, 0.16, 0.34);
  vec3 lds[3] = vec3[3](rig.kd, rig.fd, rig.rd), lcs[3] = vec3[3](rig.kc, rig.fc, rig.rc), rad = vec3(0.0);
  float sto = clamp(dot(wo, tg), -0.999, 0.999);
  for (int k = 0; k < 3; ++k) {
    vec3 wi = lds[k]; float th = 0.5 * (asin(clamp(dot(wi, tg), -0.999, 0.999)) + asin(sto)), wr = clamp01((dot(n, wi) + 0.45) / 1.45);
    float rl = exp(-pow((th + 0.055) / br, 2.0)), trt = exp(-pow((th - 0.082) / (br * 1.55), 2.0)), tt = exp(-pow((th - 0.025) / (br * 1.15), 2.0));
    rad += (alb * (kInvPi * 0.55 * wr) + vec3(0.46, 0.44, 0.41) * (0.42 * rl * wr) + alb * (0.78 * trt * wr) + alb * (0.52 * tt * clamp01(0.5 - 0.5 * dot(wi, wo)))) * lcs[k];
  }
  return (rad + alb * eval_env(n, rig) * 0.25) * (0.45 + 0.55 * ao);
}
vec3 agx_srgb(vec3 x) {
  x = max(x, vec3(0.0));
  vec3 v = vec3(0.84247906 * x.x + 0.07843360 * x.y + 0.07922375 * x.z, 0.04232824 * x.x + 0.87846864 * x.y + 0.07916613 * x.z, 0.04237565 * x.x + 0.07843360 * x.y + 0.87914297 * x.z);
  v = clamp((log2(max(v, vec3(1e-6))) + vec3(12.47393)) / 16.50000, vec3(0.0), vec3(1.0));
  vec3 v2 = v * v, v4 = v2 * v2;
  v = 15.5 * v4 * v2 - 40.14 * v4 * v + 31.96 * v4 - 6.868 * v2 * v + 0.4298 * v2 + 0.1191 * v - 0.00232;
  vec3 o = clamp(vec3(1.19687901 * v.x - 0.09802088 * v.y - 0.09902974 * v.z, -0.05289685 * v.x + 1.15190313 * v.y - 0.09896118 * v.z, -0.05297164 * v.x - 0.09804345 * v.y + 1.15107367 * v.z), vec3(0.0), vec3(1.0));
  float l0 = luma3(o), ls = (l0 < 0.5) ? (0.5 * pow(max(0.0, 2.0 * l0), 1.18)) : (1.0 - 0.5 * pow(max(0.0, 2.0 * (1.0 - l0)), 1.18));
  return clamp(o * ((l0 > 1e-5) ? (ls / l0) : 1.0), vec3(0.0), vec3(1.0));
}
void main() {
  if (gl_LocalInvocationIndex == 0u) { wgEvals = 0u; wgLitFg = 0u; wgNonFin = 0u; }
  barrier();
  ivec2 px = uTileOrigin + ivec2(gl_GlobalInvocationID.xy); int W = uDimsSppSteps.x, H = uDimsSppSteps.y;
  uint evals = 0u, lit_fg = 0u, non_fin = 0u;
  if (px.x < W && px.y < H && int(gl_GlobalInvocationID.x) < uTileSize.x && int(gl_GlobalInvocationID.y) < uTileSize.y) {
    Rig rig = make_rig(uBgTopYaw.w); int spp = uDimsSppSteps.z, max_steps = uDimsSppSteps.w, bis_steps = uBisFlagsPrims.x;
    float omega = uSceneBmaxOmega.w, eps = uTraceEps.x, maxd = uSceneBminMaxD.w;
    vec2 r2[2] = vec2[2](vec2(0.25, 0.35), vec2(0.75, 0.65));
    vec2 r4[4] = vec2[4](vec2(0.375, 0.125), vec2(0.875, 0.375), vec2(0.125, 0.625), vec2(0.625, 0.875));
    vec3 accum = vec3(0.0); bool hfg = false;
    for (int s = 0; s < spp; ++s) {
      vec2 off = (spp == 4) ? r4[s] : ((spp == 2) ? r2[s] : vec2(0.5, 0.5));
      vec3 ro = uCamEyeExp.xyz, rd = safe_norm(uCamFwdHw.xyz + uCamRightHh.xyz * ((((float(px.x) + off.x) / float(W)) * 2.0 - 1.0) * uCamFwdHw.w) + uCamUpFloor.xyz * ((1.0 - ((float(px.y) + off.y) / float(H)) * 2.0) * uCamRightHh.w));
      vec3 invd = vec3((abs(rd.x) > 1e-12) ? (1.0 / rd.x) : ((rd.x >= 0.0) ? 1e12 : -1e12), (abs(rd.y) > 1e-12) ? (1.0 / rd.y) : ((rd.y >= 0.0) ? 1e12 : -1e12), (abs(rd.z) > 1e-12) ? (1.0 / rd.z) : ((rd.z >= 0.0) ? 1e12 : -1e12));
      vec3 wo = -rd; bool shit = false; float st = maxd, ten, tex; vec3 spos = vec3(0);
      if (hit_aabb(ro, invd, uSceneBminMaxD.xyz - vec3(0.08), uSceneBmaxOmega.xyz + vec3(0.08), 0.005, maxd, ten, tex)) {
        float t = ten, pr = 0.0, sl = 0.0, tp = ten;
        for (int k = 0; k < max_steps && t < tex; ++k) {
          float sr = eval_scene(ro + rd * t, false, evals).dist, r = abs(sr);
          if (omega > 1.0 && k > 0 && (pr + r) < sl) { t = tp + pr; sl = 0.0; pr = 0.0; continue; }
          if (sr < eps) {
            if (sr < 0.0 && tp < t) { float lo = tp, hi = t; for (int b = 0; b < bis_steps; ++b) { float mid = 0.5 * (lo + hi); if (eval_scene(ro + rd * mid, false, evals).dist > 0.0) lo = mid; else hi = mid; } t = 0.5 * (lo + hi); }
            shit = true; st = t; spos = ro + rd * t; break;
          }
          tp = t; pr = r; sl = r * omega; t += max(eps * 0.5, sl);
        }
      }
      float bt = shit ? st : maxd, et, ht, hs; int ei, hseg; bool eic; vec3 ep, en, hn, htg, rad = vec3(0.0);
      bool ehit = trace_eyes(ro, rd, 0.005, bt, et, ei, eic, ep, en); if (ehit) bt = et;
      bool hhit = trace_hair(ro, rd, invd, 0.005, bt, ht, hseg, hs, hn, htg);
      if (hhit) { hfg = true; rad = shade_hair(hseg, hs, hn, htg, wo, rig); }
      else if (ehit) { hfg = true; rad = shade_eye(ei, eic, ep, en, rd, rig); }
      else if (shit) {
        hfg = true; vec3 ng = tetra_norm(spos, 2.5e-4, false, evals); SdfSamp sp = eval_scene(spos, true, evals);
        if (sp.fl_cov > 0.08 && sp.fl_base >= 0) {
          vec4 f2 = gSpec[sp.fl_base + 2], f3 = gSpec[sp.fl_base + 3], f4 = gSpec[sp.fl_base + 4];
          float ior = f2.y, frgh = f2.z, turb = f2.w, wdark = f3.w, fmm = f4.w;
          float ndv = max(0.0, dot(ng, wo)), fres = eval_fresnel(ndv, ior), ndl = max(0.0, dot(ng, rig.kd));
          vec3 hk = safe_norm(wo + rig.kd);
          float sggx = min(48.0, ggx_d(max(0.0, dot(ng, hk)), max(0.010, frgh * frgh))) * smith_g(max(1e-4, ndv), max(1e-4, ndl), 0.020) * ndl;
          vec3 spf = eval_env(reflect(rd, ng), rig) * (fres * 1.65) + rig.kc * (sggx * (0.06 + 0.94 * fres) * 0.65);
          vec3 refr = refract(rd, ng, 1.0 / max(1.01, ior)); if (dot(refr, refr) < 1e-6) refr = rd;
          float pm = max(0.0005, fmm * 0.001); vec3 psub = spos; SdfSamp sub;
          for (int k = 0; k < 14; ++k) { psub = spos + refr * pm; sub = eval_solid(psub, true); if (sub.dist <= 0.00025) break; pm += clamp(sub.dist, 0.0004, 0.006); if (pm > 0.04) break; }
          vec3 tr = exp(-f3.xyz * pm); sub.alb *= (1.0 - wdark * 0.95); sub.rough = mix(sub.rough, 0.14, 0.65); sub.cc = max(sub.cc, 0.45);
          vec3 nsub = (sub.dist < 0.02) ? tetra_norm(psub, 3.0e-4, true, evals) : ng;
          vec3 bgr = (sub.dist < 0.02) ? shade_solid(psub, nsub, wo, sub, rig, evals) : eval_env(refr, rig);
          float fb = 1.0 + 0.70 * clamp01(1.0 - turb) * max(0.0, dot(ng, rig.kd));
          vec3 flr = spf + (bgr * tr * fb + f4.xyz * ((vec3(1.0) - tr) * turb * 0.45)) * (1.0 - fres);
          rad = (sp.fl_cov < 0.96) ? mix(shade_solid(spos, ng, wo, sp, rig, evals), flr, sp.fl_cov) : flr;
        } else rad = shade_solid(spos, ng, wo, sp, rig, evals);
      } else {
        bool hfl = false;
        if ((uBisFlagsPrims.y & 1) != 0 && rd.y < -1e-5) {
          float tf = (uCamUpFloor.w - ro.y) / rd.y;
          if (tf > 0.01 && tf < maxd) {
            vec3 pf = ro + rd * tf; float r2 = dot(pf.xz, pf.xz);
            if (r2 < 24.0) {
              hfl = true; float fade = 1.0 - ss01(2.2, 4.8, sqrt(r2));
              float shf = ((uBisFlagsPrims.y & 2) != 0) ? eval_shadow(pf + vec3(0, 0.002, 0), rig.kd, 0.005, 4.0, uBgBotShK.w * 0.75, evals) : 1.0;
              float aof = ((uBisFlagsPrims.y & 4) != 0) ? eval_ao(pf, vec3(0, 1, 0), evals) : 1.0;
              vec3 flc = eval_pbr(uFloorAlbPore.xyz, 0.72, 0.06, 0.0, 0.0, vec3(0, 1, 0), wo, rig.kd, rig.kc * shf, vec3(0)) + uFloorAlbPore.xyz * eval_env(vec3(0, 1, 0), rig) * (0.45 * aof);
              rad = mix(eval_env(rd, rig), flc, fade);
            }
          }
        }
        if (!hfl) rad = eval_env(rd, rig);
      }
      accum += rad;
    }
    vec3 lin = accum * (uCamEyeExp.w / float(spp));
    if (any(isnan(lin)) || any(isinf(lin))) { non_fin = 1u; lin = vec3(0.0); }
    if (hfg && luma3(lin) > 0.02) lit_fg = 1u;
    uvec3 u8 = uvec3(clamp(round(agx_srgb(lin) * 255.0), 0.0, 255.0));
    gOut[px.y * W + px.x] = u8.x | (u8.y << 8u) | (u8.z << 16u) | (255u << 24u);
  }
  atomicAdd(wgEvals, evals); atomicAdd(wgLitFg, lit_fg); atomicAdd(wgNonFin, non_fin); barrier();
  if (gl_LocalInvocationIndex == 0u) { int so = W * H; atomicAdd(gOut[so], wgEvals); atomicAdd(gOut[so + 1], wgLitFg); atomicAdd(gOut[so + 2], wgNonFin); }
}
)GLSL";

// ---------------------------------------------------------------------------
// Headless EGL 1.5 Context Management & Compute Pipeline
// ---------------------------------------------------------------------------

struct CandidateContext {
  EGLDisplay dpy = EGL_NO_DISPLAY; EGLSurface surf = EGL_NO_SURFACE; EGLContext ctx = EGL_NO_CONTEXT;
  ImplicitGpuDeviceInfo info{}; bool valid = false;
};

struct ScopedEglContext {
  EGLDisplay prev_dpy = EGL_NO_DISPLAY, cur_dpy = EGL_NO_DISPLAY;
  EGLSurface prev_draw = EGL_NO_SURFACE, prev_read = EGL_NO_SURFACE;
  EGLContext prev_ctx = EGL_NO_CONTEXT; bool bound = false;
  ScopedEglContext(EGLDisplay dpy, EGLSurface surf, EGLContext ctx) : cur_dpy(dpy) {
    prev_ctx = eglGetCurrentContext();
    if (prev_ctx != EGL_NO_CONTEXT) { prev_dpy = eglGetCurrentDisplay(); prev_draw = eglGetCurrentSurface(EGL_DRAW); prev_read = eglGetCurrentSurface(EGL_READ); }
    bound = (eglMakeCurrent(dpy, surf, surf, ctx) == EGL_TRUE);
  }
  ~ScopedEglContext() {
    if (!bound) return;
    if (prev_ctx != EGL_NO_CONTEXT && prev_dpy != EGL_NO_DISPLAY) eglMakeCurrent(prev_dpy, prev_draw, prev_read, prev_ctx);
    else eglMakeCurrent(cur_dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
  }
};

void destroy_candidate(CandidateContext& c) {
  if (!c.valid) return;
  eglMakeCurrent(c.dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
  if (c.ctx != EGL_NO_CONTEXT) eglDestroyContext(c.dpy, c.ctx);
  if (c.surf != EGL_NO_SURFACE) eglDestroySurface(c.dpy, c.surf);
  if (c.dpy != EGL_NO_DISPLAY) eglTerminate(c.dpy);
  c = {};
}

bool try_init_display_context(EGLDisplay dpy, CandidateContext& out) {
  out = {}; EGLint emaj = 0, emin = 0;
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
  if (!ok) { const EGLint pba[] = {EGL_WIDTH, 16, EGL_HEIGHT, 16, EGL_NONE}; surf = eglCreatePbufferSurface(dpy, cfg, pba); ok = (surf != EGL_NO_SURFACE) && (eglMakeCurrent(dpy, surf, surf, ctx) == EGL_TRUE); }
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

GLuint compile_sdf_program() {
  GLuint sh = glCreateShader(GL_COMPUTE_SHADER); if (sh == 0u) return 0u;
  const char* parts[4] = {kSdfGlslPart0, kSdfGlslPart1, kSdfGlslPart2, kSdfGlslPart3};
  glShaderSource(sh, 4, parts, nullptr); glCompileShader(sh);
  GLint ok = 0; glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
  if (!ok) { char log[4096]{}; glGetShaderInfoLog(sh, static_cast<GLsizei>(sizeof(log)), nullptr, log); std::fprintf(stderr, "[ImplicitSdfGpu] Compile failed:\n%s\n", log); glDeleteShader(sh); return 0u; }
  GLuint prog = glCreateProgram(); glAttachShader(prog, sh); glLinkProgram(prog); glDeleteShader(sh);
  glGetProgramiv(prog, GL_LINK_STATUS, &ok);
  if (!ok) { char log[4096]{}; glGetProgramInfoLog(prog, static_cast<GLsizei>(sizeof(log)), nullptr, log); std::fprintf(stderr, "[ImplicitSdfGpu] Link failed:\n%s\n", log); glDeleteProgram(prog); return 0u; }
  return prog;
}

void upload_ssbo(GLuint buf, GLsizeiptr bytes, const void* data, GLenum usage = GL_STATIC_DRAW) {
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, buf); glBufferData(GL_SHADER_STORAGE_BUFFER, bytes, data, usage);
}

}  // namespace

struct ImplicitSdfGpuEngine::Impl {
  EGLDisplay dpy = EGL_NO_DISPLAY; EGLSurface surf = EGL_NO_SURFACE; EGLContext ctx = EGL_NO_CONTEXT;
  GLuint prog = 0u; GLint loc_to = -1, loc_ts = -1;
  GLuint ssbo_prim = 0u, ssbo_spec = 0u, ssbo_hair = 0u, ssbo_meta = 0u, ssbo_bricks = 0u, ssbo_out = 0u, ubo = 0u;
  size_t out_cap_u32 = 0u;
  bool render_channels(const ImplicitGpuDeviceInfo& info, const ImplicitScene& scene, const ImplicitCamera& cam,
                       const ImplicitRenderOptions& opt, int channels, std::vector<uint8_t>& out_buf, ImplicitRenderStats* out_stats);
};

ImplicitSdfGpuEngine::~ImplicitSdfGpuEngine() { shutdown(); }

bool ImplicitSdfGpuEngine::initialize(bool allow_software) {
  shutdown();
  EGLContext pctx = eglGetCurrentContext();
  EGLDisplay pdpy = (pctx != EGL_NO_CONTEXT) ? eglGetCurrentDisplay() : EGL_NO_DISPLAY;
  EGLSurface pdrw = (pctx != EGL_NO_CONTEXT) ? eglGetCurrentSurface(EGL_DRAW) : EGL_NO_SURFACE;
  EGLSurface prd = (pctx != EGL_NO_CONTEXT) ? eglGetCurrentSurface(EGL_READ) : EGL_NO_SURFACE;
  auto restore = [&]() { if (pctx != EGL_NO_CONTEXT && pdpy != EGL_NO_DISPLAY) eglMakeCurrent(pdpy, pdrw, prd, pctx); };

  auto qdevs = reinterpret_cast<PFNEGLQUERYDEVICESEXTPROC>(eglGetProcAddress("eglQueryDevicesEXT"));
  auto gpe = reinterpret_cast<PFNEGLGETPLATFORMDISPLAYEXTPROC>(eglGetProcAddress("eglGetPlatformDisplayEXT"));
  using GP15 = EGLDisplay (*)(EGLenum, void*, const EGLAttrib*);
  auto gp15 = reinterpret_cast<GP15>(eglGetProcAddress("eglGetPlatformDisplay"));
  auto open_dpy = [&](EGLenum plat, void* nat) -> EGLDisplay {
    if (gp15) { EGLDisplay d = gp15(plat, nat, nullptr); if (d != EGL_NO_DISPLAY) return d; }
    return gpe ? gpe(plat, nat, nullptr) : EGL_NO_DISPLAY;
  };

  CandidateContext chosen{}; int sw_idx = -1; std::array<EGLDeviceEXT, 16> devs{}; EGLint nd = 0;
  if (qdevs && qdevs(static_cast<EGLint>(devs.size()), devs.data(), &nd) && nd > 0) {
    for (EGLint i = 0; i < nd; ++i) {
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
      CandidateContext cand{}; if (!try_init_display_context(d, cand)) continue;
      if (cand.info.is_hardware || allow_software) { chosen = std::move(cand); break; }
      destroy_candidate(cand);
    }
  }
  if (!chosen.valid && allow_software && sw_idx >= 0) {
    CandidateContext cand{};
    if (try_init_display_context(open_dpy(EGL_PLATFORM_DEVICE_EXT, devs[static_cast<size_t>(sw_idx)]), cand)) chosen = std::move(cand);
  }
  if (!chosen.valid) { restore(); return false; }
  GLuint prog = compile_sdf_program();
  if (prog == 0u) { destroy_candidate(chosen); restore(); return false; }

  auto* im = new Impl();
  im->dpy = chosen.dpy; im->surf = chosen.surf; im->ctx = chosen.ctx; im->prog = prog;
  im->loc_to = glGetUniformLocation(prog, "uTileOrigin"); im->loc_ts = glGetUniformLocation(prog, "uTileSize");
  GLuint bs[7]{}; glGenBuffers(7, bs);
  im->ssbo_prim = bs[0]; im->ssbo_spec = bs[1]; im->ssbo_hair = bs[2]; im->ssbo_meta = bs[3];
  im->ssbo_bricks = bs[4]; im->ssbo_out = bs[5]; im->ubo = bs[6];
  eglMakeCurrent(im->dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT); restore();
  info_ = std::move(chosen.info); impl_ = im; return true;
}

void ImplicitSdfGpuEngine::shutdown() {
  if (impl_ == nullptr) { info_ = {}; return; }
  {
    ScopedEglContext guard(impl_->dpy, impl_->surf, impl_->ctx);
    if (guard.bound) {
      if (impl_->prog != 0u) glDeleteProgram(impl_->prog);
      const GLuint bs[7] = {impl_->ssbo_prim, impl_->ssbo_spec, impl_->ssbo_hair, impl_->ssbo_meta, impl_->ssbo_bricks, impl_->ssbo_out, impl_->ubo};
      glDeleteBuffers(7, bs); glFinish();
    }
  }
  if (impl_->dpy != EGL_NO_DISPLAY) {
    if (impl_->ctx != EGL_NO_CONTEXT) eglDestroyContext(impl_->dpy, impl_->ctx);
    if (impl_->surf != EGL_NO_SURFACE) eglDestroySurface(impl_->dpy, impl_->surf);
    eglTerminate(impl_->dpy);
  }
  delete impl_; impl_ = nullptr; info_ = {};
}

bool ImplicitSdfGpuEngine::is_ready() const noexcept { return impl_ != nullptr && info_.available; }
const ImplicitGpuDeviceInfo& ImplicitSdfGpuEngine::device_info() const noexcept { return info_; }

bool ImplicitSdfGpuEngine::Impl::render_channels(
    const ImplicitGpuDeviceInfo& info, const ImplicitScene& scene, const ImplicitCamera& cam,
    const ImplicitRenderOptions& opt, int channels, std::vector<uint8_t>& out_buf, ImplicitRenderStats* out_stats) {
  if (!info.available) return false;
  const int W = std::clamp(opt.width, 8, 8192), H = std::clamp(opt.height, 8, 8192);
  const int spp = (opt.spp >= 4) ? 4 : ((opt.spp >= 2) ? 2 : 1);
  const size_t num_px = static_cast<size_t>(W) * static_cast<size_t>(H);
  const auto t0 = std::chrono::steady_clock::now();

  std::vector<GpuPrim> prims(std::max<size_t>(1u, scene.primitives.size()));
  for (size_t i = 0u; i < scene.primitives.size(); ++i) {
    const auto& s = scene.primitives[i]; auto& d = prims[i];
    d.p0_r0[0] = s.p0[0]; d.p0_r0[1] = s.p0[1]; d.p0_r0[2] = s.p0[2]; d.p0_r0[3] = s.r0;
    d.p1_r1[0] = s.p1[0]; d.p1_r1[1] = s.p1[1]; d.p1_r1[2] = s.p1[2]; d.p1_r1[3] = s.r1;
    d.ax_e1[0] = s.axis_x[0]; d.ax_e1[1] = s.axis_x[1]; d.ax_e1[2] = s.axis_x[2]; d.ax_e1[3] = s.e1;
    d.ay_e2[0] = s.axis_y[0]; d.ay_e2[1] = s.axis_y[1]; d.ay_e2[2] = s.axis_y[2]; d.ay_e2[3] = s.e2;
    d.az_k[0] = s.axis_z[0]; d.az_k[1] = s.axis_z[1]; d.az_k[2] = s.axis_z[2]; d.az_k[3] = s.blend_k;
    d.alb_rgh[0] = s.albedo_linear[0]; d.alb_rgh[1] = s.albedo_linear[1]; d.alb_rgh[2] = s.albedo_linear[2]; d.alb_rgh[3] = s.roughness;
    d.sss_cc_met_m[0] = s.sss_strength; d.sss_cc_met_m[1] = s.clearcoat; d.sss_cc_met_m[2] = s.metallic; d.sss_cc_met_m[3] = static_cast<float>(s.mat_id);
    d.bmin_kind[0] = s.bmin[0]; d.bmin_kind[1] = s.bmin[1]; d.bmin_kind[2] = s.bmin[2]; d.bmin_kind[3] = static_cast<float>(static_cast<uint32_t>(s.kind));
    d.bmax_op[0] = s.bmax[0]; d.bmax_op[1] = s.bmax[1]; d.bmax_op[2] = s.bmax[2]; d.bmax_op[3] = static_cast<float>(static_cast<uint32_t>(s.blend_op));
  }

  std::vector<GpuVec4> spec;
  for (const auto& e : scene.eyes) {
    spec.push_back({e.center[0], e.center[1], e.center[2], e.sclera_radius});
    spec.push_back({e.gaze_dir[0], e.gaze_dir[1], e.gaze_dir[2], e.cornea_radius});
    spec.push_back({e.up_dir[0], e.up_dir[1], e.up_dir[2], e.cornea_offset});
    spec.push_back({e.iris_color_linear[0], e.iris_color_linear[1], e.iris_color_linear[2], e.iris_radius});
    spec.push_back({e.sclera_color_linear[0], e.sclera_color_linear[1], e.sclera_color_linear[2], e.cornea_ior});
  }
  auto push_opt = [&](BioFluidOpticalKind fk, float fm, float bk) {
    const BioFluidOpticalParams fp = make_biofluid_optical_params(fk, fm);
    spec.push_back({bk, fp.ior, fp.roughness, fp.turbidity_01});
    spec.push_back({fp.sigma_a_rgb[0] + fp.sigma_s_rgb[0], fp.sigma_a_rgb[1] + fp.sigma_s_rgb[1], fp.sigma_a_rgb[2] + fp.sigma_s_rgb[2], fp.meniscus_wet_darkening_01});
    spec.push_back({fp.scatter_tint_rgb[0], fp.scatter_tint_rgb[1], fp.scatter_tint_rgb[2], fp.film_thickness_mm});
  };
  const int32_t drop_off = static_cast<int32_t>(spec.size());
  for (const auto& d : scene.fluid_drops) {
    spec.push_back({d.center[0], d.center[1], d.center[2], d.radius});
    spec.push_back({d.surface_normal[0], d.surface_normal[1], d.surface_normal[2], drop_h_gpu(d)});
    push_opt(d.fluid_kind, d.clinical_mod_01, d.blend_k);
  }
  const int32_t puddle_off = static_cast<int32_t>(spec.size());
  for (const auto& p : scene.fluid_puddles) {
    spec.push_back({p.center[0], p.center[1], p.center[2], p.radius_x});
    spec.push_back({p.normal[0], p.normal[1], p.normal[2], p.radius_z});
    push_opt(p.fluid_kind, p.clinical_mod_01, p.blend_k); spec.push_back({p.thickness, 0, 0, 0});
  }
  const int32_t fil_off = static_cast<int32_t>(spec.size());
  for (const auto& f : scene.fluid_filaments) {
    spec.push_back({f.p0[0], f.p0[1], f.p0[2], f.r_ends});
    spec.push_back({f.p1[0], f.p1[1], f.p1[2], f.r_mid});
    push_opt(f.fluid_kind, f.clinical_mod_01, f.blend_k); spec.push_back({f.sag, 0, 0, 0});
  }
  const int32_t cut_off = static_cast<int32_t>(spec.size());
  for (const auto& c : scene.csg_cuts) {
    spec.push_back({c.p0[0], c.p0[1], c.p0[2], c.half_width});
    spec.push_back({c.p1[0], c.p1[1], c.p1[2], c.depth});
    spec.push_back({c.depth_dir[0], c.depth_dir[1], c.depth_dir[2], 0});
    spec.push_back({c.bevel_k, c.bleeding_01, 0, 0});
  }
  if (spec.empty()) spec.push_back({});

  std::vector<GpuVec4> hair_buf;
  for (const auto& nd : scene.hair_bvh) {
    float lff = 0.0f, cnf = 0.0f; const int32_t lfi = static_cast<int32_t>(nd.left_first), cni = static_cast<int32_t>(nd.count);
    std::memcpy(&lff, &lfi, 4u); std::memcpy(&cnf, &cni, 4u);
    hair_buf.push_back({nd.bmin[0], nd.bmin[1], nd.bmin[2], lff}); hair_buf.push_back({nd.bmax[0], nd.bmax[1], nd.bmax[2], cnf});
  }
  const int32_t hair_seg_off = static_cast<int32_t>(hair_buf.size());
  for (const auto& hs : scene.hair_segments) {
    hair_buf.push_back({hs.p0[0], hs.p0[1], hs.p0[2], hs.r0});
    hair_buf.push_back({hs.p1[0], hs.p1[1], hs.p1[2], hs.r1});
    hair_buf.push_back({hs.albedo_linear[0], hs.albedo_linear[1], hs.albedo_linear[2],
                        std::floor(std::clamp(0.5f * (hs.ao0 + hs.ao1), 0.25f, 1.0f) * 250.0f) + std::clamp(hs.roughness, 0.16f, 0.48f)});
  }
  if (hair_buf.empty()) hair_buf.push_back({});

  std::vector<int32_t> meta_buf; std::vector<uint32_t> brick_buf;
  const int32_t hair_idx_off = static_cast<int32_t>(meta_buf.size());
  for (uint32_t hi : scene.hair_indices) meta_buf.push_back(static_cast<int32_t>(hi));
  auto pack_vol = [&](const ImplicitSparseSdfGrid& g, int32_t& bio, int32_t& coo, int32_t& bro) {
    bio = static_cast<int32_t>(meta_buf.size()); coo = bio; bro = static_cast<int32_t>(brick_buf.size());
    if (!g.valid()) return;
    meta_buf.insert(meta_buf.end(), g.brick_indices.begin(), g.brick_indices.end());
    coo = static_cast<int32_t>(meta_buf.size());
    for (float cf : g.coarse_corner_sdf) meta_buf.push_back(f2i32(cf));
    brick_buf.reserve(brick_buf.size() + g.bricks.size() * 1843u);
    for (const auto& br : g.bricks) {
      for (float c : br.coeffs) brick_buf.push_back(f2u32(c));
      for (uint32_t m : br.rgba8) brick_buf.push_back(m);
    }
  };
  int32_t bv_bi = 0, bv_co = 0, bv_br = 0, fv_bi = 0, fv_co = 0, fv_br = 0;
  pack_vol(scene.body_volume, bv_bi, bv_co, bv_br); pack_vol(scene.focus_volume, fv_bi, fv_co, fv_br);
  if (meta_buf.empty()) meta_buf.push_back(0);
  if (brick_buf.empty()) brick_buf.push_back(0u);

  const Vec3 eye{cam.eye[0], cam.eye[1], cam.eye[2]}, fwd = v3_norm(v3_sub({cam.target[0], cam.target[1], cam.target[2]}, eye), {0, 0, -1});
  Vec3 right = v3_cross(fwd, v3_norm({cam.up[0], cam.up[1], cam.up[2]}, {0, 1, 0}));
  if (v3_len(right) < 1e-6f) right = v3_cross(fwd, {0, 0, 1});
  right = v3_norm(right, {1, 0, 0});
  const Vec3 cam_up = v3_norm(v3_cross(right, fwd), {0, 1, 0});
  const float hh = std::tan(cam.fov_deg * 0.5f * kDegToRad), hw = hh * (static_cast<float>(W) / static_cast<float>(H));

  GpuImplicitUniforms u{};
  u.cam_eye_exp[0] = eye.x; u.cam_eye_exp[1] = eye.y; u.cam_eye_exp[2] = eye.z; u.cam_eye_exp[3] = std::pow(2.0f, cam.exposure_ev);
  u.cam_fwd_hw[0] = fwd.x; u.cam_fwd_hw[1] = fwd.y; u.cam_fwd_hw[2] = fwd.z; u.cam_fwd_hw[3] = hw;
  u.cam_right_hh[0] = right.x; u.cam_right_hh[1] = right.y; u.cam_right_hh[2] = right.z; u.cam_right_hh[3] = hh;
  u.cam_up_floor[0] = cam_up.x; u.cam_up_floor[1] = cam_up.y; u.cam_up_floor[2] = cam_up.z; u.cam_up_floor[3] = opt.floor_y_m;
  u.scene_bmin_maxd[0] = scene.bmin[0]; u.scene_bmin_maxd[1] = scene.bmin[1]; u.scene_bmin_maxd[2] = scene.bmin[2]; u.scene_bmin_maxd[3] = opt.max_distance;
  u.scene_bmax_omega[0] = scene.bmax[0]; u.scene_bmax_omega[1] = scene.bmax[1]; u.scene_bmax_omega[2] = scene.bmax[2]; u.scene_bmax_omega[3] = std::clamp(opt.over_relaxation, 1.0f, 1.6f);
  u.light_bg_top[0] = opt.bg_top_linear[0]; u.light_bg_top[1] = opt.bg_top_linear[1]; u.light_bg_top[2] = opt.bg_top_linear[2]; u.light_bg_top[3] = opt.light_yaw_deg;
  u.light_bg_bot[0] = opt.bg_bottom_linear[0]; u.light_bg_bot[1] = opt.bg_bottom_linear[1]; u.light_bg_bot[2] = opt.bg_bottom_linear[2]; u.light_bg_bot[3] = opt.soft_shadow_k;
  u.floor_alb_pore[0] = opt.floor_albedo_linear[0]; u.floor_alb_pore[1] = opt.floor_albedo_linear[1]; u.floor_alb_pore[2] = opt.floor_albedo_linear[2]; u.floor_alb_pore[3] = opt.pore_strength;
  u.trace_eps_pad[0] = std::max(1e-5f, opt.hit_epsilon);
  u.dims_spp_steps[0] = W; u.dims_spp_steps[1] = H; u.dims_spp_steps[2] = spp; u.dims_spp_steps[3] = opt.max_steps;
  u.bis_flags_prims[0] = opt.bisection_steps;
  u.bis_flags_prims[1] = (opt.render_floor_plane ? 1 : 0) | (opt.enable_soft_shadows ? 2 : 0) | (opt.enable_ao ? 4 : 0) | (opt.enable_sss ? 8 : 0) | (opt.enable_micro_pores ? 16 : 0);
  u.bis_flags_prims[2] = static_cast<int32_t>(scene.primitives.size()); u.bis_flags_prims[3] = static_cast<int32_t>(scene.eyes.size());
  u.fl_counts[0] = static_cast<int32_t>(scene.fluid_drops.size()); u.fl_counts[1] = static_cast<int32_t>(scene.fluid_puddles.size());
  u.fl_counts[2] = static_cast<int32_t>(scene.fluid_filaments.size()); u.fl_counts[3] = static_cast<int32_t>(scene.csg_cuts.size());
  u.spec_offs[0] = drop_off; u.spec_offs[1] = puddle_off; u.spec_offs[2] = fil_off; u.spec_offs[3] = cut_off;
  u.hair_info[0] = static_cast<int32_t>(scene.hair_bvh.size()); u.hair_info[1] = static_cast<int32_t>(scene.hair_segments.size());
  u.hair_info[2] = hair_seg_off; u.hair_info[3] = hair_idx_off;
  if (scene.body_volume.valid()) {
    u.bvol_orig_vs[0] = scene.body_volume.origin[0]; u.bvol_orig_vs[1] = scene.body_volume.origin[1]; u.bvol_orig_vs[2] = scene.body_volume.origin[2]; u.bvol_orig_vs[3] = scene.body_volume.voxel_size;
    u.bvol_dims_off[0] = scene.body_volume.nbx; u.bvol_dims_off[1] = scene.body_volume.nby; u.bvol_dims_off[2] = scene.body_volume.nbz; u.bvol_dims_off[3] = bv_bi;
    u.bvol_coff_boff[0] = bv_co; u.bvol_coff_boff[1] = bv_br;
  }
  if (scene.focus_volume.valid()) {
    u.fvol_orig_vs[0] = scene.focus_volume.origin[0]; u.fvol_orig_vs[1] = scene.focus_volume.origin[1]; u.fvol_orig_vs[2] = scene.focus_volume.origin[2]; u.fvol_orig_vs[3] = scene.focus_volume.voxel_size;
    u.fvol_dims_boff[0] = scene.focus_volume.nbx; u.fvol_dims_boff[1] = scene.focus_volume.nby; u.fvol_dims_boff[2] = scene.focus_volume.nbz; u.fvol_dims_boff[3] = fv_br;
    u.bvol_coff_boff[2] = fv_bi; u.bvol_coff_boff[3] = fv_co;
  }

  uint64_t total_evals = 0u, lit_fg = 0u, non_fin = 0u; double sum_luma = 0.0;
  out_buf.resize(num_px * static_cast<size_t>(channels));
  {
    ScopedEglContext guard(dpy, surf, ctx); if (!guard.bound) return false;
    upload_ssbo(ssbo_prim, static_cast<GLsizeiptr>(prims.size() * sizeof(GpuPrim)), prims.data());
    upload_ssbo(ssbo_spec, static_cast<GLsizeiptr>(spec.size() * sizeof(GpuVec4)), spec.data());
    upload_ssbo(ssbo_hair, static_cast<GLsizeiptr>(hair_buf.size() * sizeof(GpuVec4)), hair_buf.data());
    upload_ssbo(ssbo_meta, static_cast<GLsizeiptr>(meta_buf.size() * sizeof(int32_t)), meta_buf.data());
    upload_ssbo(ssbo_bricks, static_cast<GLsizeiptr>(brick_buf.size() * sizeof(uint32_t)), brick_buf.data());
    const size_t need = num_px + 4u;
    if (out_cap_u32 < need) { upload_ssbo(ssbo_out, static_cast<GLsizeiptr>(need * 4u), nullptr, GL_DYNAMIC_READ); out_cap_u32 = need; }
    glBindBuffer(GL_UNIFORM_BUFFER, ubo); glBufferData(GL_UNIFORM_BUFFER, static_cast<GLsizeiptr>(sizeof(GpuImplicitUniforms)), &u, GL_DYNAMIC_DRAW); glBindBuffer(GL_UNIFORM_BUFFER, 0);

    glUseProgram(prog);
    const GLuint ssbos[6] = {ssbo_prim, ssbo_spec, ssbo_hair, ssbo_meta, ssbo_bricks, ssbo_out};
    for (GLuint b = 0u; b < 6u; ++b) glBindBufferBase(GL_SHADER_STORAGE_BUFFER, b, ssbos[b]);
    glBindBufferBase(GL_UNIFORM_BUFFER, 0, ubo);

    // TDR-safe 128x128 tiled 8x8 compute dispatches for Intel i915.
    constexpr int kTile = 128; const uint32_t zeros[4] = {0u, 0u, 0u, 0u};
    const GLintptr st_off = static_cast<GLintptr>(num_px * sizeof(uint32_t));
    for (int ty = 0; ty < H; ty += kTile) {
      const int th = std::min(kTile, H - ty);
      for (int tx = 0; tx < W; tx += kTile) {
        const int tw = std::min(kTile, W - tx);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, ssbo_out); glBufferSubData(GL_SHADER_STORAGE_BUFFER, st_off, 12, zeros);
        glUniform2i(loc_to, tx, ty); glUniform2i(loc_ts, tw, th);
        glDispatchCompute(static_cast<GLuint>((tw + 7) / 8), static_cast<GLuint>((th + 7) / 8), 1u);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT); glFinish();
        const auto* sp = static_cast<const uint32_t*>(glMapBufferRange(GL_SHADER_STORAGE_BUFFER, st_off, 12, GL_MAP_READ_BIT));
        if (sp != nullptr) { total_evals += sp[0]; lit_fg += sp[1]; non_fin += sp[2]; glUnmapBuffer(GL_SHADER_STORAGE_BUFFER); }
      }
    }
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, ssbo_out);
    const auto* mapped = static_cast<const uint32_t*>(glMapBufferRange(GL_SHADER_STORAGE_BUFFER, 0, static_cast<GLsizeiptr>(num_px * 4u), GL_MAP_READ_BIT));
    if (mapped == nullptr) { glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0); glUseProgram(0); return false; }
    for (size_t i = 0u; i < num_px; ++i) {
      const uint32_t pk = mapped[i];
      const uint8_t r = static_cast<uint8_t>(pk & 255u), g = static_cast<uint8_t>((pk >> 8u) & 255u), b = static_cast<uint8_t>((pk >> 16u) & 255u);
      const size_t oi = i * static_cast<size_t>(channels);
      out_buf[oi] = r; out_buf[oi + 1u] = g; out_buf[oi + 2u] = b; if (channels == 4) out_buf[oi + 3u] = 255u;
      sum_luma += (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255.0;
    }
    glUnmapBuffer(GL_SHADER_STORAGE_BUFFER); glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0); glUseProgram(0);
  }
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  if (out_stats != nullptr) {
    out_stats->triangle_count = 0u; out_stats->triangles_traced = 0u;
    out_stats->analytic_primitives = scene.primitives.size();
    out_stats->active_sdf_bricks = scene.body_volume.bricks.size() + scene.focus_volume.bricks.size();
    out_stats->hair_segments = scene.hair_segments.size();
    out_stats->fluid_primitives = scene.fluid_drops.size() + scene.fluid_puddles.size() + scene.fluid_filaments.size();
    out_stats->csg_cuts = scene.csg_cuts.size();
    out_stats->primary_rays = static_cast<uint64_t>(W) * static_cast<uint64_t>(H) * static_cast<uint64_t>(spp);
    out_stats->total_sdf_evals = total_evals; out_stats->build_ms = scene.build_ms; out_stats->render_ms = ms;
    out_stats->mean_luminance = static_cast<float>(sum_luma / static_cast<double>(num_px));
    out_stats->lit_foreground_pixels = static_cast<size_t>(lit_fg);
    out_stats->non_finite_pixels = static_cast<size_t>(non_fin);
    out_stats->used_gpu = true; out_stats->backend_name = "GLES 3.2 GPU Compute Zero-Triangle SDF (" + info.renderer + ")";
  }
  return true;
}

namespace {
std::mutex& gpu_sdf_mutex() { static std::mutex m; return m; }
ImplicitSdfGpuEngine& shared_sdf_engine() { static ImplicitSdfGpuEngine eng; return eng; }
bool ensure_sdf_engine_locked(bool allow_sw) {
  auto& eng = shared_sdf_engine();
  return eng.is_ready() ? (allow_sw || eng.device_info().is_hardware) : eng.initialize(allow_sw);
}
}  // namespace

bool ImplicitSdfGpuEngine::render_rgb(const ImplicitScene& s, const ImplicitCamera& c, const ImplicitRenderOptions& o, std::vector<uint8_t>& rgb, ImplicitRenderStats* st) {
  return (impl_ != nullptr) && impl_->render_channels(info_, s, c, o, 3, rgb, st);
}
bool ImplicitSdfGpuEngine::render_rgba(const ImplicitScene& s, const ImplicitCamera& c, const ImplicitRenderOptions& o, std::vector<uint8_t>& rgba, ImplicitRenderStats* st) {
  return (impl_ != nullptr) && impl_->render_channels(info_, s, c, o, 4, rgba, st);
}
ImplicitGpuDeviceInfo query_implicit_gpu_device(bool allow_software) {
  std::lock_guard<std::mutex> lock(gpu_sdf_mutex());
  return ensure_sdf_engine_locked(allow_software) ? shared_sdf_engine().device_info() : ImplicitGpuDeviceInfo{};
}
bool render_implicit_gpu(const ImplicitScene& s, const ImplicitCamera& c, const ImplicitRenderOptions& o, std::vector<uint8_t>& rgb, ImplicitRenderStats* st, bool allow_sw, bool fb_cpu) {
  { std::lock_guard<std::mutex> lock(gpu_sdf_mutex()); if (ensure_sdf_engine_locked(allow_sw) && shared_sdf_engine().render_rgb(s, c, o, rgb, st)) return true; }
  return fb_cpu ? render_implicit_cpu(s, c, o, rgb, st) : false;
}
bool render_implicit_gpu_rgba(const ImplicitScene& s, const ImplicitCamera& c, const ImplicitRenderOptions& o, std::vector<uint8_t>& rgba, ImplicitRenderStats* st, bool allow_sw, bool fb_cpu) {
  { std::lock_guard<std::mutex> lock(gpu_sdf_mutex()); if (ensure_sdf_engine_locked(allow_sw) && shared_sdf_engine().render_rgba(s, c, o, rgba, st)) return true; }
  return fb_cpu ? render_implicit_cpu_rgba(s, c, o, rgba, st) : false;
}

#else  // !BS_HAS_EGL_GLES3

struct ImplicitSdfGpuEngine::Impl {};
ImplicitSdfGpuEngine::~ImplicitSdfGpuEngine() = default;
bool ImplicitSdfGpuEngine::initialize(bool allow_software) { (void)allow_software; info_ = {}; return false; }
void ImplicitSdfGpuEngine::shutdown() { info_ = {}; }
bool ImplicitSdfGpuEngine::is_ready() const noexcept { return false; }
const ImplicitGpuDeviceInfo& ImplicitSdfGpuEngine::device_info() const noexcept { return info_; }
bool ImplicitSdfGpuEngine::render_rgb(const ImplicitScene& s, const ImplicitCamera& c, const ImplicitRenderOptions& o, std::vector<uint8_t>& out, ImplicitRenderStats* st) { (void)s; (void)c; (void)o; (void)out; (void)st; return false; }
bool ImplicitSdfGpuEngine::render_rgba(const ImplicitScene& s, const ImplicitCamera& c, const ImplicitRenderOptions& o, std::vector<uint8_t>& out, ImplicitRenderStats* st) { (void)s; (void)c; (void)o; (void)out; (void)st; return false; }
ImplicitGpuDeviceInfo query_implicit_gpu_device(bool allow_software) { (void)allow_software; return {}; }
bool render_implicit_gpu(const ImplicitScene& s, const ImplicitCamera& c, const ImplicitRenderOptions& o, std::vector<uint8_t>& rgb, ImplicitRenderStats* st, bool allow_sw, bool fb_cpu) { (void)allow_sw; return fb_cpu ? render_implicit_cpu(s, c, o, rgb, st) : false; }
bool render_implicit_gpu_rgba(const ImplicitScene& s, const ImplicitCamera& c, const ImplicitRenderOptions& o, std::vector<uint8_t>& rgba, ImplicitRenderStats* st, bool allow_sw, bool fb_cpu) { (void)allow_sw; return fb_cpu ? render_implicit_cpu_rgba(s, c, o, rgba, st) : false; }

#endif

}  // namespace bs::render
