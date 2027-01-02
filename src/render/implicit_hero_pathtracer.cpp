// SPDX-License-Identifier: AGPL-3.0-only
/**
 * 100% Zero-Triangle Multi-Bounce Monte Carlo Photorealistic Hero Human Path Tracer.
 *
 * Traces ZERO triangles (`triangles_traced == 0 && triangle_count == 0`):
 *   - Multi-layer over-relaxed sphere tracing over 4 separate C2 tricubic B-spline SDF volumes
 *   - Exact analytical Gullstrand cornea/iris/sclera/caruncle intersection
 *   - Exact analytical tapered cylindrical hair BVH traversal + translucent blonde hair shadows
 *   - Pure SDF-accelerated 3D Random-Walk Volumetric Subsurface Scattering
 *   - Direct integration with `pt_detail::evaluate_surface_props`, `eval_bsdf_direct`,
 *     `sample_bsdf_scatter`, `eval_skin_micro_shadow`, and `finalize_pathtraced_aovs`.
 */
#include "render/implicit_hero_pathtracer.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <vector>

#include "core/parallel_for.h"
#include "render/implicit_sdf_clothing_detail.h"
#include "render/pathtracer/pt_math_bvh.h"

namespace bs::render {

namespace {

using pt_detail::BsdfClass;
using pt_detail::HitInfo;
using pt_detail::HdriKeySample;
using pt_detail::Onb;
using pt_detail::Ray;
using pt_detail::Rng;
using pt_detail::SurfaceProps;
using pt_detail::V3;

constexpr float kPiH = 3.14159265358979323846f;
constexpr float kInvPiH = 1.0f / kPiH;
constexpr float kTwoPiH = 2.0f * kPiH;
constexpr float kDegToRadH = kPiH / 180.0f;

// Strict no-unary-minus vector helpers (NEVER apply unary '-' to V3!).
inline V3 neg_v3(const V3& v) noexcept { return {0.0f - v.x, 0.0f - v.y, 0.0f - v.z}; }
inline std::array<float, 3> arr_from_v3(const V3& v) noexcept { return {v.x, v.y, v.z}; }
inline V3 v3_from_arr(const std::array<float, 3>& a) noexcept { return {a[0], a[1], a[2]}; }
inline float clamp01_h(float v) noexcept { return std::clamp(v, 0.0f, 1.0f); }
inline float mix_h(float a, float b, float t) noexcept { return a + (b - a) * t; }

inline V3 safe_inv_dir(const V3& d) noexcept {
  auto si = [](float v) noexcept {
    return (std::fabs(v) > 1e-12f) ? (1.0f / v) : ((v >= 0.0f) ? 1e12f : -1e12f);
  };
  return {si(d.x), si(d.y), si(d.z)};
}

inline Ray make_ray_h(const V3& o, const V3& d, float t0 = 1.5e-4f, float t1 = 1e30f) noexcept {
  Ray r{};
  r.orig = o;
  r.dir = pt_detail::norm3(d);
  r.inv_dir = safe_inv_dir(r.dir);
  r.tmin = t0;
  r.tmax = t1;
  return r;
}

inline bool hit_aabb_h(
    const Ray& r,
    const std::array<float, 3>& bmin,
    const std::array<float, 3>& bmax,
    float tmax,
    float& out_enter,
    float& out_exit) noexcept {
  const float tx0 = (bmin[0] - r.orig.x) * r.inv_dir.x;
  const float tx1 = (bmax[0] - r.orig.x) * r.inv_dir.x;
  const float ty0 = (bmin[1] - r.orig.y) * r.inv_dir.y;
  const float ty1 = (bmax[1] - r.orig.y) * r.inv_dir.y;
  const float tz0 = (bmin[2] - r.orig.z) * r.inv_dir.z;
  const float tz1 = (bmax[2] - r.orig.z) * r.inv_dir.z;
  const float en = std::max(std::min(tx0, tx1), std::max(std::min(ty0, ty1), std::min(tz0, tz1)));
  const float ex = std::min(std::max(tx0, tx1), std::min(std::max(ty0, ty1), std::max(tz0, tz1)));
  if (ex < std::max(en, r.tmin) || en >= tmax) return false;
  out_enter = std::max(en, r.tmin);
  out_exit = std::min(ex, tmax);
  return true;
}

inline bool hit_sphere_h(
    const V3& ro, const V3& rd, const V3& c, float rad, float t0, float t1, float& out_t) noexcept {
  const V3 oc = ro - c;
  const float b = pt_detail::dot3(oc, rd);
  const float c_term = pt_detail::dot3(oc, oc) - rad * rad;
  const float disc = b * b - c_term;
  if (disc < 0.0f) return false;
  const float sd = std::sqrt(disc);
  float t = (0.0f - b) - sd;
  if (t <= t0) t = (0.0f - b) + sd;
  if (t <= t0 || t >= t1) return false;
  out_t = t;
  return true;
}

// ---------------------------------------------------------------------------
// Studio Lighting Rig (Photographic 3-Point Softbox + Studio Cyclorama)
// ---------------------------------------------------------------------------

inline V3 rotate_yaw_h(const V3& d, float deg) noexcept {
  const float r = deg * kDegToRadH;
  const float c = std::cos(r);
  const float s = std::sin(r);
  return {d.x * c + d.z * s, d.y, (0.0f - d.x) * s + d.z * c};
}

inline V3 eval_studio_photo_env_h(const V3& dir_world, const PtRenderOptions& opt) noexcept {
  const V3 d = pt_detail::norm3(rotate_yaw_h(dir_world, 28.0f - opt.light_yaw_deg));
  if (opt.hdri == PtHdriPreset::ApartmentDaylight) {
    // Warm Scandinavian 5200K sunlit window daylight + luminous 6800K north-sky interior fill + honey-oak bounce!
    const V3 up_plaster{0.44f, 0.43f, 0.40f};
    const V3 oak_bounce{0.46f, 0.37f, 0.27f};
    const V3 dome = (d.y >= 0.0f)
                        ? pt_detail::lerp3(V3{0.52f, 0.50f, 0.46f}, up_plaster, std::pow(clamp01_h(d.y), 0.55f))
                        : pt_detail::lerp3(V3{0.50f, 0.46f, 0.40f}, oak_bounce, clamp01_h((0.0f - d.y) * 2.2f));
    const float win_d = std::max(0.0f, pt_detail::dot3(d, pt_detail::norm3({0.48f, 0.54f, 0.69f})));
    const float fill_d = std::max(0.0f, pt_detail::dot3(d, pt_detail::norm3({-0.66f, 0.34f, 0.67f})));
    const float rim_d = std::max(0.0f, pt_detail::dot3(d, pt_detail::norm3({-0.46f, 0.48f, -0.74f})));
    return dome + V3{1.08f, 0.99f, 0.87f} * (3.60f * std::pow(win_d, 14.0f) + 0.34f * std::pow(win_d, 3.0f)) +
           V3{0.88f, 0.96f, 1.08f} * (0.68f * std::pow(fill_d, 3.0f)) +
           V3{1.04f, 0.98f, 0.90f} * (0.85f * std::pow(rim_d, 10.0f));
  }
  const bool is_cl = (opt.hdri == PtHdriPreset::ClinicDaylight);
  const float dome_l = (is_cl ? ((d.y >= 0.0f) ? 0.41f : 0.25f) : ((d.y >= 0.0f) ? 0.34f : 0.19f)) *
                       (0.84f + 0.16f * clamp01_h(d.y * 0.5f + 0.5f));
  const float side_m = 1.0f - (is_cl ? 0.28f : 0.28f) * std::max(0.0f, d.x) + 0.08f * std::max(0.0f, 0.0f - d.x);
  // Warm-neutral photographic daylight key (eliminates chilly hospital cyan skin cast while keeping white cloth neutral!)
  const V3 key_t = is_cl ? V3{1.015f, 0.998f, 0.972f} : V3{1.035f, 1.000f, 0.955f};
  const V3 rim_t = is_cl ? V3{1.010f, 1.000f, 0.985f} : V3{1.020f, 1.000f, 0.975f};
  const V3 dome_t = pt_detail::lerp3(key_t, V3{1.06f, 1.00f, 0.92f}, clamp01_h(d.x * 0.85f));
  const float kd = std::max(0.0f, pt_detail::dot3(d, pt_detail::norm3({-0.515f, 0.525f, 0.678f})));
  const float rd = std::max(0.0f, pt_detail::dot3(d, pt_detail::norm3({-0.520f, 0.510f, -0.685f})));
  const float fd = std::max(0.0f, pt_detail::dot3(d, pt_detail::norm3({0.820f, 0.050f, 0.570f})));
  return dome_t * (dome_l * side_m) +
         key_t * ((is_cl ? 3.25f : 1.95f) * std::pow(kd, 10.0f) + (is_cl ? 0.22f : 0.14f) * std::pow(kd, 3.0f)) +
         rim_t * ((is_cl ? 1.32f : 0.90f) * std::pow(rd, 12.0f)) +
         V3{1.06f, 1.00f, 0.91f} * ((is_cl ? 0.20f : 0.12f) * std::pow(fd, 4.0f));
}

inline HdriKeySample sample_studio_photo_key_h(const PtRenderOptions& opt, Rng& rng) noexcept {
  if (opt.hdri == PtHdriPreset::ApartmentDaylight) {
    // 2-lobe MIS NEE: 76% warm 5200K Scandinavian sunlit window + 24% luminous 6800K north-sky interior fill!
    const bool pick_win = (rng.next_f() < 0.76f);
    const V3 base_d = pick_win ? pt_detail::norm3({0.48f, 0.54f, 0.69f}) : pt_detail::norm3({-0.66f, 0.34f, 0.67f});
    const V3 key_w = pt_detail::norm3(rotate_yaw_h(base_d, opt.light_yaw_deg - 28.0f));
    const float cos_max = std::cos(pick_win ? 0.24f : 0.42f);
    const float cos_th = 1.0f - rng.next_f() * (1.0f - cos_max);
    const float sin_th = std::sqrt(std::max(0.0f, 1.0f - cos_th * cos_th));
    const float phi = kTwoPiH * rng.next_f();
    const V3 dir = pt_detail::norm3(Onb::from_normal(key_w).to_world({sin_th * std::cos(phi), sin_th * std::sin(phi), cos_th}));
    const V3 rad = pick_win ? (V3{1.08f, 0.99f, 0.87f} * 13.0f) : (V3{0.88f, 0.96f, 1.08f} * 3.5f);
    return {dir, rad, (pick_win ? 0.76f : 0.24f) / std::max(1e-5f, kTwoPiH * (1.0f - cos_max)), 1e20f};
  }
  const bool is_cl = (opt.hdri == PtHdriPreset::ClinicDaylight);
  const bool pk = (rng.next_f() < 0.76f);
  const V3 base_d = pk ? pt_detail::norm3({-0.515f, 0.525f, 0.678f}) : pt_detail::norm3({-0.520f, 0.510f, -0.685f});
  const V3 key_w = pt_detail::norm3(rotate_yaw_h(base_d, opt.light_yaw_deg - 28.0f));
  const float cos_max = std::cos(pk ? 0.29f : 0.34f);
  const float cos_th = 1.0f - rng.next_f() * (1.0f - cos_max);
  const float sin_th = std::sqrt(std::max(0.0f, 1.0f - cos_th * cos_th));
  const float phi = kTwoPiH * rng.next_f();
  const V3 dir = pt_detail::norm3(Onb::from_normal(key_w).to_world({sin_th * std::cos(phi), sin_th * std::sin(phi), cos_th}));
  const float rad_s = pk ? (is_cl ? 13.4f : 6.4f) : (is_cl ? 3.45f : 2.00f);
  const V3 tint = pk ? (is_cl ? V3{1.015f, 0.998f, 0.972f} : V3{1.035f, 1.000f, 0.955f})
                     : (is_cl ? V3{1.010f, 1.000f, 0.985f} : V3{1.020f, 1.000f, 0.975f});
  return {dir, tint * rad_s, (pk ? 0.76f : 0.24f) / std::max(1e-5f, kTwoPiH * (1.0f - cos_max)), 1e20f};
}

inline V3 eval_studio_backdrop_primary(const V3& dir, const ImplicitHeroRenderOptions& opt) noexcept {
  if (!opt.use_studio_cyclorama) {
    PtRenderOptions tmp{}; tmp.hdri = opt.hdri; tmp.light_yaw_deg = opt.light_yaw_deg;
    return pt_detail::eval_hdri_env(dir, tmp);
  }
  const float t_y = pt_detail::smoothstep01(-0.22f, 0.38f, dir.y);
  V3 wall = pt_detail::lerp3(v3_from_arr(opt.studio_wall_bot_linear), v3_from_arr(opt.studio_wall_top_linear), t_y);
  if (opt.hdri == PtHdriPreset::ApartmentDaylight) wall = wall * V3{1.05f, 1.01f, 0.94f};
  const float sweep = 0.94f + 0.08f * pt_detail::smoothstep01(-0.6f, 0.6f, dir.y - dir.x * 0.35f);
  return wall * sweep;
}

// ---------------------------------------------------------------------------
// Zero-Triangle Ray Intersectors (4 SDF Layers + Eyes + Hair BVH + Floor)
// ---------------------------------------------------------------------------

struct HeroTraceHit {
  HitInfo info{};
  ImplicitHeroLayerId layer = ImplicitHeroLayerId::None;
  int32_t eye_index = -1;
};

inline bool intersect_hero_hair_bvh(
    const ImplicitHeroScene& scene,
    const Ray& r,
    float tmax,
    HeroTraceHit& out_hit) noexcept {
  if (scene.hair_bvh.empty()) return false;
  float te = 0.0f;
  float tx = 0.0f;
  if (!hit_aabb_h(r, scene.hair_bvh[0].bmin, scene.hair_bvh[0].bmax, tmax, te, tx)) return false;

  bool found = false;
  float best_t = tmax;
  uint32_t st[64];
  int sp = 0;
  uint32_t cur = 0u;
  for (int guard = 0; guard < 65536; ++guard) {
    const auto& nd = scene.hair_bvh[cur];
    if (nd.count > 0u) {
      for (uint32_t i = 0u; i < nd.count; ++i) {
        const uint32_t si = scene.hair_indices[nd.left_first + i];
        const auto& seg = scene.hair_segments[si];
        const V3 p0 = v3_from_arr(seg.p0);
        const V3 a = v3_from_arr(seg.p1) - p0;
        const float l2 = pt_detail::dot3(a, a);
        if (l2 < 1e-12f) continue;
        const float inv_l = 1.0f / std::sqrt(l2);
        const V3 tang = a * inv_l;
        const float dd = pt_detail::dot3(r.dir, tang);
        const float aq = 1.0f - dd * dd;
        if (aq < 1e-6f) continue;

        const V3 w0 = r.orig - p0;
        const float wdt = pt_detail::dot3(w0, tang);
        const V3 dp = r.dir - tang * dd;
        const V3 wp = w0 - tang * wdt;
        const float tmid = (0.0f - pt_detail::dot3(wp, dp)) / aq;
        const float inv_sin = 1.0f / std::sqrt(aq);
        const float rmax = std::max(seg.r0, seg.r1);
        if (tmid + rmax * inv_sin <= r.tmin || tmid - rmax * inv_sin >= best_t) continue;

        const float smid = (wdt + tmid * dd) * inv_l;
        if (smid < -0.025f || smid > 1.025f) continue;
        const float sc = clamp01_h(smid);
        const float rs = mix_h(seg.r0, seg.r1, sc);
        const V3 qp = wp + dp * tmid;
        const float d2 = pt_detail::dot3(qp, qp);
        if (d2 >= rs * rs) continue;

        const float dt = std::sqrt(std::max(0.0f, rs * rs - d2)) * inv_sin;
        float th = tmid - dt;
        if (th <= r.tmin) th = tmid + dt;
        if (th <= r.tmin || th >= best_t) continue;

        const float sh = clamp01_h((wdt + th * dd) * inv_l);
        const float rh = std::max(1e-6f, mix_h(seg.r0, seg.r1, sh));
        const V3 ph = r.orig + r.dir * th;
        V3 rv = ph - (p0 + a * sh);
        rv = rv - tang * pt_detail::dot3(rv, tang);
        V3 nc = (pt_detail::len2_3(rv) > 1e-16f) ? pt_detail::norm3(rv) : pt_detail::norm3(neg_v3(dp));
        if (pt_detail::dot3(nc, r.dir) > 0.0f) nc = neg_v3(nc);
        const V3 side = pt_detail::cross3(tang, r.dir) * inv_sin;
        const float h_imp = std::clamp(pt_detail::dot3(qp, side) / rh, -1.0f, 1.0f);

        best_t = th; found = true;
        out_hit.layer = ImplicitHeroLayerId::Hair; out_hit.eye_index = -1;
        out_hit.info.hit = true; out_hit.info.front_face = true; out_hit.info.t = th; out_hit.info.tri_idx = 0u;
        out_hit.info.pos = ph; out_hit.info.n_geom = nc; out_hit.info.n_shade = nc; out_hit.info.fiber = tang;
        out_hit.info.u_uv = h_imp; out_hit.info.v_uv = 2.0f + sh;  // Signals Chiang azimuthal impact parameter to pt_materials.cpp
        out_hit.info.ao = mix_h(seg.ao0, seg.ao1, sh); out_hit.info.mat_id = seg.mat_id;
      }
      if (sp == 0) break;
      cur = st[--sp];
    } else {
      const uint32_t c0 = nd.left_first;
      const uint32_t c1 = c0 + 1u;
      float e0 = 0.0f, x0 = 0.0f, e1 = 0.0f, x1 = 0.0f;
      const bool h0 = hit_aabb_h(r, scene.hair_bvh[c0].bmin, scene.hair_bvh[c0].bmax, best_t, e0, x0);
      const bool h1 = hit_aabb_h(r, scene.hair_bvh[c1].bmin, scene.hair_bvh[c1].bmax, best_t, e1, x1);
      if (h0 && h1) {
        if (e0 <= e1) { if (sp < 64) st[sp++] = c1; cur = c0; }
        else { if (sp < 64) st[sp++] = c0; cur = c1; }
      } else if (h0) {
        cur = c0;
      } else if (h1) {
        cur = c1;
      } else {
        if (sp == 0) break;
        cur = st[--sp];
      }
    }
  }
  return found;
}

inline bool intersect_hero_eyes(
    const ImplicitHeroScene& scene,
    const Ray& r,
    float tmax,
    bool allow_cornea,
    HeroTraceHit& out_hit) noexcept {
  if (scene.eyes.empty()) return false;
  bool found = false;
  float best_t = tmax;

  for (size_t i = 0u; i < scene.eyes.size(); ++i) {
    const auto& e = scene.eyes[i];
    const V3 ec = v3_from_arr(e.center);
    const V3 gz = pt_detail::norm3(v3_from_arr(e.gaze_dir));
    const V3 rt = pt_detail::norm3(v3_from_arr(e.right_dir));
    const V3 up = pt_detail::norm3(v3_from_arr(e.up_dir));
    const float cos_limbus = std::cos(e.theta_limbus);

    // 1. Outer refractive convex cornea dome (front-facing anterior cap only, IOR 1.376/1.46)
    if (allow_cornea) {
      const V3 cc = ec + gz * e.cornea_offset;
      const V3 oc_c = r.orig - cc;
      if (pt_detail::dot3(oc_c, oc_c) > e.cornea_radius * e.cornea_radius * 1.0002f) {
        float tc = 0.0f;
        if (hit_sphere_h(r.orig, r.dir, cc, e.cornea_radius, r.tmin, best_t, tc)) {
          const V3 pc = r.orig + r.dir * tc;
          const V3 nc = pt_detail::norm3(pc - cc);
          if (pt_detail::dot3(nc, r.dir) < 0.0f &&
              pt_detail::dot3(pc - ec, gz) > e.sclera_radius * cos_limbus * 0.96f) {
            best_t = tc; found = true;
            out_hit.layer = ImplicitHeroLayerId::Eye; out_hit.eye_index = static_cast<int32_t>(i);
            out_hit.info.hit = true; out_hit.info.front_face = true; out_hit.info.t = tc; out_hit.info.pos = pc;
            out_hit.info.n_geom = nc; out_hit.info.n_shade = nc; out_hit.info.u_uv = 0.5f; out_hit.info.v_uv = 0.5f;
            out_hit.info.ao = 1.0f; out_hit.info.mat_id = static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::CorneaRefractiveDome);
          }
        }
      }
    }

    // 2. Ellipsoidal sclera globe & recessed anterior-chamber iris bowl (exact optical UV!)
    {
      const float rx = e.sclera_radius * e.sclera_x_scale;
      const float ry = e.sclera_radius;
      const float rz = e.sclera_radius;
      const V3 rel_o = r.orig - ec;
      const V3 lo{pt_detail::dot3(rel_o, rt) / rx, pt_detail::dot3(rel_o, up) / ry, pt_detail::dot3(rel_o, gz) / rz};
      const V3 ld{pt_detail::dot3(r.dir, rt) / rx, pt_detail::dot3(r.dir, up) / ry, pt_detail::dot3(r.dir, gz) / rz};
      const float aq = pt_detail::dot3(ld, ld);
      const float bq = pt_detail::dot3(lo, ld);
      const float cq = pt_detail::dot3(lo, lo) - 1.0f;
      const float disc = bq * bq - aq * cq;
      if (disc >= 0.0f && aq > 1e-12f) {
        const float sd = std::sqrt(disc);
        float ts = ((0.0f - bq) - sd) / aq;
        if (ts <= r.tmin) ts = ((0.0f - bq) + sd) / aq;
        if (ts > r.tmin && ts < best_t) {
          const V3 ps = r.orig + r.dir * ts;
          const V3 rel_p = ps - ec;
          const float px = pt_detail::dot3(rel_p, rt);
          const float py = pt_detail::dot3(rel_p, up);
          const float pz = pt_detail::dot3(rel_p, gz);
          const V3 ns_loc = pt_detail::norm3({px / (rx * rx), py / (ry * ry), pz / (rz * rz)});
          V3 ns = pt_detail::norm3(rt * ns_loc.x + up * ns_loc.y + gz * ns_loc.z);
          const bool front = (pt_detail::dot3(ns, r.dir) < 0.0f);
          if (!front) ns = neg_v3(ns);

          const float pr = std::hypot(px, py);
          const float theta = std::atan2(pr, pz);
          const float phi = std::atan2(py, px);
          const float cph = std::cos(phi);
          const float sph = std::sin(phi);
          const bool is_iris = (pz > 0.0f && theta <= e.theta_limbus * 1.02f);

          constexpr float kLimbusUvR = 0.34f;
          float u_eye = 0.5f;
          float v_eye = 0.5f;
          float ao_eye = 0.92f;
          uint8_t mat_eye = static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::ScleraCornea);
          V3 n_shade = ns;

          if (is_iris) {
            const float fr = clamp01_h(theta / std::max(1e-4f, e.theta_limbus));
            const float r_uv = fr * kLimbusUvR;
            u_eye = clamp01_h(0.5f + r_uv * cph);
            v_eye = clamp01_h(0.5f + r_uv * sph);
            ao_eye = std::clamp(fr, 0.01f, 0.99f);
            mat_eye = static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::IrisBlue);
            n_shade = pt_detail::norm3(gz * 0.66f + ns * 0.34f);
          } else {
            const float scl_t = clamp01_h((theta - e.theta_limbus) / std::max(0.1f, 1.32f - e.theta_limbus));
            const float r_uv = kLimbusUvR + 0.155f * scl_t;
            u_eye = clamp01_h(0.5f + r_uv * cph);
            v_eye = clamp01_h(0.5f + r_uv * sph);
            const float lid_up = pt_detail::smoothstep01(0.08f, 0.78f, sph) * (1.0f - scl_t);
            const float canth_c = pt_detail::smoothstep01(0.42f, 0.92f, std::fabs(cph)) * (1.0f - scl_t * 0.45f);
            const float lid_lo = pt_detail::smoothstep01(-0.55f, -0.92f, sph) * (1.0f - scl_t);
            ao_eye = std::clamp(0.94f - 0.34f * lid_up - 0.14f * canth_c - 0.06f * lid_lo, 0.50f, 0.96f);
          }

          best_t = ts; found = true;
          out_hit.layer = ImplicitHeroLayerId::Eye; out_hit.eye_index = static_cast<int32_t>(i);
          out_hit.info.hit = true; out_hit.info.front_face = front; out_hit.info.t = ts; out_hit.info.pos = ps;
          out_hit.info.n_geom = ns; out_hit.info.n_shade = n_shade; out_hit.info.u_uv = u_eye; out_hit.info.v_uv = v_eye;
          out_hit.info.ao = ao_eye; out_hit.info.mat_id = mat_eye;
        }
      }
    }

    // 3. Analytic moist pink lacrimal caruncle ellipsoid in medial canthus
    if (e.has_caruncle) {
      const V3 cc = v3_from_arr(e.caruncle_center);
      const float rx = e.caruncle_radii[0];
      const float ry = e.caruncle_radii[1];
      const float rz = e.caruncle_radii[2];
      const V3 rel_o = r.orig - cc;
      const V3 lo{rel_o.x / rx, rel_o.y / ry, rel_o.z / rz};
      const V3 ld{r.dir.x / rx, r.dir.y / ry, r.dir.z / rz};
      const float aq = pt_detail::dot3(ld, ld);
      const float bq = pt_detail::dot3(lo, ld);
      const float cq = pt_detail::dot3(lo, lo) - 1.0f;
      const float disc = bq * bq - aq * cq;
      if (disc >= 0.0f && aq > 1e-12f) {
        const float sd = std::sqrt(disc);
        float tk = ((0.0f - bq) - sd) / aq;
        if (tk <= r.tmin) tk = ((0.0f - bq) + sd) / aq;
        if (tk > r.tmin && tk < best_t) {
          const V3 pk = r.orig + r.dir * tk;
          const V3 rp = pk - cc;
          V3 nk = pt_detail::norm3({rp.x / (rx * rx), rp.y / (ry * ry), rp.z / (rz * rz)});
          const bool front = (pt_detail::dot3(nk, r.dir) < 0.0f);
          if (!front) nk = neg_v3(nk);
          best_t = tk; found = true;
          out_hit.layer = ImplicitHeroLayerId::Eye; out_hit.eye_index = static_cast<int32_t>(i);
          out_hit.info.hit = true; out_hit.info.front_face = front; out_hit.info.t = tk; out_hit.info.pos = pk;
          out_hit.info.n_geom = nk; out_hit.info.n_shade = nk; out_hit.info.u_uv = 0.0f; out_hit.info.v_uv = 0.0f;
          out_hit.info.ao = 0.89f; out_hit.info.mat_id = static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::LipMucosa);
        }
      }
    }
  }
  return found;
}

inline bool sphere_trace_hero_solid(
    const ImplicitHeroScene& scene,
    const Ray& r,
    float tmax,
    int max_steps,
    float omega,
    int bisect_steps,
    float hit_eps,
    bool include_fluids,
    HeroTraceHit& out_hit,
    uint64_t& sdf_evals) noexcept {
  // Check separate layer AABBs so rays missing the garment skip garment_sdf completely!
  float s_en = 0.0f, s_ex = 0.0f;
  const bool hit_body_box =
      scene.body_skin_sdf.valid() &&
      hit_aabb_h(r, scene.body_skin_sdf.bmin(), scene.body_skin_sdf.bmax(), tmax, s_en, s_ex);
  float f_en = 0.0f, f_ex = 0.0f;
  const bool hit_face_box =
      scene.face_head_hd_sdf.valid() &&
      hit_aabb_h(r, scene.face_head_hd_sdf.bmin(), scene.face_head_hd_sdf.bmax(), tmax, f_en, f_ex);
  float g_en = 0.0f, g_ex = 0.0f;
  const bool hit_garment_box =
      scene.garment_sdf.valid() &&
      hit_aabb_h(r, scene.garment_sdf.bmin(), scene.garment_sdf.bmax(), tmax, g_en, g_ex);
  float c_en = 0.0f, c_ex = 0.0f;
  const bool hit_cap_box =
      scene.scalp_cap_sdf.valid() &&
      hit_aabb_h(r, scene.scalp_cap_sdf.bmin(), scene.scalp_cap_sdf.bmax(), tmax, c_en, c_ex);

  const bool hit_skin_box = hit_body_box || hit_face_box;
  if (!hit_skin_box && !hit_garment_box && !hit_cap_box) return false;

  float t_enter = tmax;
  float t_exit = r.tmin;
  if (hit_body_box) { t_enter = std::min(t_enter, s_en); t_exit = std::max(t_exit, s_ex); }
  if (hit_face_box) { t_enter = std::min(t_enter, f_en); t_exit = std::max(t_exit, f_ex); }
  if (hit_garment_box) { t_enter = std::min(t_enter, g_en); t_exit = std::max(t_exit, g_ex); }
  if (hit_cap_box) { t_enter = std::min(t_enter, c_en); t_exit = std::max(t_exit, c_ex); }
  t_enter = std::max(r.tmin, t_enter);
  t_exit = std::min(tmax, t_exit);
  if (t_enter >= t_exit) return false;

  const bool do_fluids = include_fluids && !scene.fluid_drops.empty();
  auto eval_d = [&](float t_val) noexcept -> float {
    ++sdf_evals;
    const std::array<float, 3> p = arr_from_v3(r.orig + r.dir * t_val);
    if (do_fluids) {
      return eval_hero_solid_sdf(scene, p, nullptr, false, true);
    }
    float d = 1e6f;
    if (hit_skin_box) d = eval_hero_skin_sdf(scene, p, nullptr, false);
    if (hit_garment_box) { const float dg = eval_hero_garment_sdf(scene, p, nullptr, false); if (dg < d) d = dg; }
    if (hit_cap_box) { const float dc = eval_hero_scalp_cap_sdf(scene, p, nullptr, false); if (dc < d) d = dc; }
    return d;
  };

  float t = t_enter, prev_r = 0.0f, step_len = 0.0f, t_prev = t_enter, d_prev = 1e6f;
  const float om = std::clamp(omega, 1.0f, 1.48f);
  const int b_iters = std::clamp(bisect_steps, 4, 8);
  auto refine_root = [&](float lo, float hi, float dlo, float dhi, int iters) noexcept -> float {
    for (int b = 0; b < iters; ++b) {
      const float alpha = (dlo > 0.0f && dhi < 0.0f) ? std::clamp(dlo / std::max(1e-8f, dlo - dhi), 0.15f, 0.85f) : 0.5f;
      const float mid = lo + (hi - lo) * alpha;
      const float dm = eval_d(mid);
      if (dm > 0.0f) { lo = mid; dlo = dm; } else { hi = mid; dhi = dm; }
    }
    return (dlo > 0.0f && dhi < 0.0f) ? (lo + (hi - lo) * std::clamp(dlo / std::max(1e-8f, dlo - dhi), 0.15f, 0.85f)) : (0.5f * (lo + hi));
  };

  for (int k = 0; k < max_steps && t < t_exit; ++k) {
    const float sr = eval_d(t);
    const float r_abs = std::fabs(sr);
    if (om > 1.0f && k > 0 && (prev_r + r_abs) < step_len) {
      t = t_prev + prev_r; step_len = 0.0f; prev_r = 0.0f;
      continue;
    }
    if (sr < hit_eps) {
      if (sr < 0.0f && t_prev < t && d_prev > 0.0f) {
        t = refine_root(t_prev, t, d_prev, sr, b_iters);
      } else if (sr >= 0.0f) {
        // Grazing positive-approach secant refinement: snap cleanly to d == 0 (zero contour stepping!)
        float tc = t, dc = sr;
        for (int a = 0; a < 4 && dc > 3.5e-6f && tc < t_exit; ++a) {
          const float tn = std::min(t_exit, tc + std::clamp(dc, 2.0e-6f, hit_eps * 2.5f));
          const float dn = eval_d(tn);
          if (dn < 0.0f) { tc = refine_root(tc, tn, dc, dn, 4); break; }
          if (dn > dc * 1.05f) break;
          tc = tn; dc = dn;
        }
        t = tc;
      }
      if (t <= r.tmin || t >= tmax) return false;

      const V3 ph = r.orig + r.dir * t;
      const std::array<float, 3> pa = arr_from_v3(ph);
      ++sdf_evals;
      ImplicitHeroEvalResult ev{};
      (void)eval_hero_solid_sdf(scene, pa, &ev, true, do_fluids);

      const V3 raw_g = v3_from_arr(ev.grad);
      const float g_len2 = pt_detail::len2_3(raw_g);
      V3 ng = pt_detail::norm3(raw_g);
      // Smooth adaptive tetrahedral central-difference gradient on the MATCHED layer SDF
      // (zero skin/garment normal cross-bleed at swimsuit hems, zero neck feather or grazing crease steps!)
      const bool need_tetra = (ev.cut_blend > 0.02f || ev.fluid_coverage > 0.02f || ((ev.flags & 8u) != 0u) ||
                               ev.layer == ImplicitHeroLayerId::Garment || ev.layer == ImplicitHeroLayerId::BodySkin ||
                               g_len2 < 0.65f || g_len2 > 1.45f || std::fabs(pt_detail::dot3(ng, r.dir)) < 0.40f);
      if (need_tetra) {
        const float l_vs = (ev.layer == ImplicitHeroLayerId::FaceHeadHd && scene.face_head_hd_sdf.valid()) ? scene.face_head_hd_sdf.voxel_size
                         : ((ev.layer == ImplicitHeroLayerId::Garment && scene.garment_sdf.valid()) ? scene.garment_sdf.voxel_size
                         : ((ev.layer == ImplicitHeroLayerId::Hair && scene.scalp_cap_sdf.valid()) ? scene.scalp_cap_sdf.voxel_size
                         : (scene.body_skin_sdf.valid() ? scene.body_skin_sdf.voxel_size : 0.0012f)));
        const float h = std::clamp(l_vs * 0.42f + 3.5e-5f * t, 1.8e-4f, 6.8e-4f);
        auto eval_layer = [&](const std::array<float, 3>& q) noexcept -> float {
          if (ev.fluid_coverage > 0.02f) return eval_hero_solid_sdf(scene, q, nullptr, false, do_fluids);
          if (ev.layer == ImplicitHeroLayerId::Garment) return eval_hero_garment_sdf(scene, q, nullptr, false);
          if (ev.layer == ImplicitHeroLayerId::Hair) return eval_hero_scalp_cap_sdf(scene, q, nullptr, false);
          return eval_hero_skin_sdf(scene, q, nullptr, false);
        };
        const float d0 = eval_layer({pa[0] + h, pa[1] - h, pa[2] - h});
        const float d1 = eval_layer({pa[0] - h, pa[1] - h, pa[2] + h});
        const float d2 = eval_layer({pa[0] - h, pa[1] + h, pa[2] - h});
        const float d3 = eval_layer({pa[0] + h, pa[1] + h, pa[2] + h});
        sdf_evals += 4u;
        const V3 tg{d0 - d1 - d2 + d3, (0.0f - d0) - d1 + d2 + d3, (0.0f - d0) + d1 - d2 + d3};
        if (pt_detail::len2_3(tg) > 1e-14f) ng = pt_detail::norm3(tg);
      }
      const bool front = (pt_detail::dot3(ng, r.dir) < 0.0f);
      if (!front) ng = neg_v3(ng);

      out_hit.layer = ev.layer; out_hit.eye_index = -1;
      out_hit.info.hit = true; out_hit.info.front_face = front; out_hit.info.t = t;
      out_hit.info.tri_idx = 0u; out_hit.info.pos = ph;
      out_hit.info.n_geom = ng; out_hit.info.n_shade = ng; out_hit.info.fiber = {0.0f, 1.0f, 0.0f};
      if (ev.layer == ImplicitHeroLayerId::Garment || ev.layer == ImplicitHeroLayerId::Hair || ((ev.flags & 1u) == 0u)) {
        out_hit.info.u_uv = 0.0f; out_hit.info.v_uv = 0.0f;
      } else {
        out_hit.info.u_uv = ev.u_uv; out_hit.info.v_uv = ev.v_uv;
      }
      if (ev.layer == ImplicitHeroLayerId::Hair) {
        // Anatomical parted-crown-to-occipital-gather flow aligned with overlying hair strands!
        const V3 gather{0.5f * (scene.head_bmin[0] + scene.head_bmax[0]),
                        mix_h(scene.head_bmin[1], scene.head_bmax[1], 0.56f),
                        scene.head_bmin[2] + 0.025f};
        const V3 to_g = pt_detail::norm3(gather - ph);
        const V3 tang = to_g - ng * pt_detail::dot3(to_g, ng);
        out_hit.info.fiber = (pt_detail::len2_3(tang) > 1e-6f) ? pt_detail::norm3(tang) : pt_detail::norm3(V3{0.0f, -0.35f, -0.92f} - ng * pt_detail::dot3({0.0f, -0.35f, -0.92f}, ng));
      }
      out_hit.info.ao = ev.ao; out_hit.info.mat_id = ev.mat_id;
      return true;
    }
    t_prev = t; d_prev = sr; prev_r = r_abs; step_len = r_abs * om;
    t += std::max(hit_eps * 0.5f, step_len);
  }
  return false;
}

inline bool intersect_hero_scene(
    const ImplicitHeroScene& scene,
    const Ray& r,
    const ImplicitHeroRenderOptions& opt,
    bool is_primary,
    bool allow_cornea,
    HeroTraceHit& out_hit,
    uint64_t& sdf_evals) noexcept {
  out_hit = {};
  float best_t = std::min(r.tmax, opt.max_distance);

  // 1. Optional studio floor plane
  if (opt.render_floor_plane && r.dir.y < -1e-5f) {
    const float tf = (opt.floor_y_m - r.orig.y) / r.dir.y;
    if (tf > r.tmin && tf < best_t) {
      const V3 pf = r.orig + r.dir * tf;
      if (pf.x * pf.x + pf.z * pf.z <= 25.0f) {
        best_t = tf;
        out_hit.layer = ImplicitHeroLayerId::Floor;
        out_hit.info.hit = true;
        out_hit.info.front_face = true;
        out_hit.info.t = tf;
        out_hit.info.pos = pf;
        out_hit.info.n_geom = {0.0f, 1.0f, 0.0f};
        out_hit.info.n_shade = {0.0f, 1.0f, 0.0f};
        out_hit.info.ao = 1.0f;
        out_hit.info.mat_id = 254u;
      }
    }
  }

  // 2. Multi-layer C2 tricubic B-spline SDF solids (skin layers + separate garment layer)
  HeroTraceHit solid_hit{};
  const int steps = is_primary ? opt.max_sphere_steps : std::min(opt.max_sphere_steps, 64);
  const int bsteps = is_primary ? opt.bisection_steps : std::min(opt.bisection_steps, 3);
  const float eps = is_primary ? opt.hit_epsilon : std::max(opt.hit_epsilon, 1.8e-4f);
  if (sphere_trace_hero_solid(scene, r, best_t, steps, opt.over_relaxation, bsteps, eps, true, solid_hit, sdf_evals)) {
    best_t = solid_hit.info.t;
    out_hit = solid_hit;
  }

  // 3. Exact analytical Gullstrand eyes & caruncles (zero triangles!)
  HeroTraceHit eye_hit{};
  if (intersect_hero_eyes(scene, r, best_t, allow_cornea, eye_hit)) {
    best_t = eye_hit.info.t;
    out_hit = eye_hit;
  }

  // 4. Full-density zero-triangle hair capsule SAH BVH (zero triangles!)
  HeroTraceHit hair_hit{};
  if (intersect_hero_hair_bvh(scene, r, best_t, hair_hit)) {
    out_hit = hair_hit;
  }

  return out_hit.info.hit;
}

// ---------------------------------------------------------------------------
// Zero-Triangle Translucent Shadow Transmittance (Blonde Hair + Crisp Garment/Skin)
// ---------------------------------------------------------------------------

inline V3 eval_hero_shadow_transmittance(
    const ImplicitHeroScene& scene,
    const Ray& r,
    const V3& hair_tint,
    bool check_hair_trans,
    uint64_t& sdf_evals) noexcept {
  const float tmax = std::min(r.tmax, 4.0f);

  // 1. Root-refined solid opaque skin + separate garment SDF shadow march (zero grazing self-shadow acne!)
  float s_en = 0.0f, s_ex = 0.0f;
  const bool hit_box = hit_aabb_h(r, scene.bmin, scene.bmax, tmax, s_en, s_ex);
  if (hit_box) {
    float t = std::max(r.tmin, s_en), t_prev = t, d_prev = 1e6f;
    const float t_end = std::min(tmax, s_ex);
    for (int k = 0; k < 64 && t < t_end; ++k) {
      ++sdf_evals;
      const float d = eval_hero_solid_sdf(scene, arr_from_v3(r.orig + r.dir * t), nullptr, false, false);
      if (d < 0.0f) {
        if (k > 0 && d_prev > 0.0f && t_prev < t) {
          float lo = t_prev, hi = t, dlo = d_prev, dhi = d;
          for (int b = 0; b < 4; ++b) {
            const float alpha = std::clamp(dlo / std::max(1e-8f, dlo - dhi), 0.15f, 0.85f);
            const float mid = lo + (hi - lo) * alpha;
            ++sdf_evals;
            const float dm = eval_hero_solid_sdf(scene, arr_from_v3(r.orig + r.dir * mid), nullptr, false, false);
            if (dm > 0.0f) { lo = mid; dlo = dm; } else { hi = mid; dhi = dm; }
          }
          const float th = 0.5f * (lo + hi);
          if (th > r.tmin + 1.5e-4f && th < t_end) return {0.0f, 0.0f, 0.0f};
        } else if (t > r.tmin + 0.0012f) {
          return {0.0f, 0.0f, 0.0f};
        }
        t_prev = t; d_prev = 0.0f; t += 0.00055f;
        continue;
      }
      if (d < 2.2e-5f && t > 0.0022f && d < d_prev) return {0.0f, 0.0f, 0.0f};
      t_prev = t; d_prev = d;
      t += (t < 0.045f) ? std::max(1.8e-4f, d * 0.90f) : std::max(3.5e-4f, d * 1.00f);
    }
  }

  // 2. Single-pass physical Beer-Lambert hair canopy shadow transmittance (matches pt_bvh.cpp:951-986!)
  V3 tr{1.0f, 1.0f, 1.0f};
  if (check_hair_trans && !scene.hair_bvh.empty()) {
    float h_en = 0.0f, h_ex = 0.0f;
    if (hit_aabb_h(r, scene.hair_bvh[0].bmin, scene.hair_bvh[0].bmax, tmax, h_en, h_ex)) {
      const V3 scalp_t{
          std::clamp(0.24f + 0.56f * std::sqrt(std::max(0.01f, hair_tint.x)), 0.24f, 0.80f),
          std::clamp(0.20f + 0.54f * std::sqrt(std::max(0.01f, hair_tint.y)), 0.20f, 0.76f),
          std::clamp(0.16f + 0.50f * std::sqrt(std::max(0.01f, hair_tint.z)), 0.16f, 0.68f),
      };
      const V3 brow_t{0.46f, 0.39f, 0.33f};
      const V3 lash_t{0.28f, 0.26f, 0.24f};
      int crossings = 0;
      uint32_t st[64]; int sp = 0; uint32_t cur = 0u;
      for (int guard = 0; guard < 16384; ++guard) {
        const auto& nd = scene.hair_bvh[cur];
        if (nd.count > 0u) {
          for (uint32_t i = 0u; i < nd.count; ++i) {
            const auto& seg = scene.hair_segments[scene.hair_indices[nd.left_first + i]];
            const V3 p0 = v3_from_arr(seg.p0), a = v3_from_arr(seg.p1) - p0;
            const float l2 = pt_detail::dot3(a, a);
            if (l2 < 1e-12f) continue;
            const float inv_l = 1.0f / std::sqrt(l2);
            const V3 tang = a * inv_l;
            const float dd = pt_detail::dot3(r.dir, tang), aq = 1.0f - dd * dd;
            if (aq < 1e-6f) continue;
            const V3 w0 = r.orig - p0;
            const float wdt = pt_detail::dot3(w0, tang);
            const V3 dp = r.dir - tang * dd, wp = w0 - tang * wdt;
            const float tmid = (0.0f - pt_detail::dot3(wp, dp)) / aq;
            const float inv_sin = 1.0f / std::sqrt(aq), rmax = std::max(seg.r0, seg.r1);
            if (tmid + rmax * inv_sin <= r.tmin || tmid - rmax * inv_sin >= tmax) continue;
            const float smid = (wdt + tmid * dd) * inv_l;
            if (smid < -0.025f || smid > 1.025f) continue;
            const float sc = clamp01_h(smid), rs = mix_h(seg.r0, seg.r1, sc);
            const V3 qp = wp + dp * tmid;
            const float d2 = pt_detail::dot3(qp, qp);
            if (d2 >= rs * rs) continue;
            const float dt = std::sqrt(std::max(0.0f, rs * rs - d2)) * inv_sin;
            float th = tmid - dt; if (th <= r.tmin) th = tmid + dt;
            if (th <= r.tmin || th >= tmax) continue;
            const float h2 = std::min(1.0f, d2 / std::max(1e-12f, rs * rs));
            const float ao_m = 0.5f * (seg.ao0 + seg.ao1);
            const V3& ft = (ao_m <= 0.168f) ? lash_t : ((ao_m <= 0.320f) ? brow_t : scalp_t);
            const float ep = 0.20f * h2;
            tr = {tr.x * std::min(0.95f, ft.x + ep), tr.y * std::min(0.95f, ft.y + ep), tr.z * std::min(0.95f, ft.z + ep)};
            if (++crossings >= 8 || std::max({tr.x, tr.y, tr.z}) < 0.07f) break;
          }
          if (crossings >= 8 || std::max({tr.x, tr.y, tr.z}) < 0.07f) break;
          if (sp == 0) break;
          cur = st[--sp];
        } else {
          const uint32_t c0 = nd.left_first, c1 = c0 + 1u;
          float e0 = 0.0f, x0 = 0.0f, e1 = 0.0f, x1 = 0.0f;
          const bool h0 = hit_aabb_h(r, scene.hair_bvh[c0].bmin, scene.hair_bvh[c0].bmax, tmax, e0, x0);
          const bool h1 = hit_aabb_h(r, scene.hair_bvh[c1].bmin, scene.hair_bvh[c1].bmax, tmax, e1, x1);
          if (h0 && h1) { if (sp < 64) st[sp++] = c1; cur = c0; }
          else if (h0) cur = c0; else if (h1) cur = c1;
          else { if (sp == 0) break; cur = st[--sp]; }
        }
      }
      if (crossings > 0) {
        // Multi-scattering blonde canopy floor: kills harsh black shadow speckles inside layered crown hair!
        const V3 fl{0.05f + 0.14f * hair_tint.x, 0.04f + 0.13f * hair_tint.y, 0.03f + 0.11f * hair_tint.z};
        tr = {std::max(tr.x, fl.x), std::max(tr.y, fl.y), std::max(tr.z, fl.z)};
      }
    }
  }
  return tr;
}

// ---------------------------------------------------------------------------
// Zero-Triangle 4-Wavelength Pixar Similarity-Hybrid Volumetric SDF SSS!
// ---------------------------------------------------------------------------

inline float burley_single_scatter_albedo(float a) noexcept {
  const float c = std::clamp(a, 0.002f, 0.995f);
  return std::clamp(1.0f - std::exp((0.0f - 5.09406f) * c + 2.61188f * c * c - 4.31805f * c * c * c), 0.02f, 0.992f);
}

inline bool trace_hero_sdf_random_walk_sss(
    const ImplicitHeroScene& scene,
    const HitInfo& entry_hit,
    const SurfaceProps& sp,
    Rng& rng,
    HitInfo& out_exit_hit,
    V3& out_throughput,
    uint64_t& sdf_evals) noexcept {
  if (sp.sss_mfp_m.x < 1.5e-4f) {
    out_exit_hit = entry_hit;
    out_throughput = sp.albedo;
    return true;
  }
  // Exact Phase H36/K23 thin pretarsal eyelid guard (kills dark terracotta orange-red upper lids!)
  const float p_thin_lid = pt_detail::smoothstep01(0.00140f, 0.00040f, sp.sss_mfp_m.x);
  if (p_thin_lid > 0.005f && rng.next_f() < p_thin_lid) {
    out_exit_hit = entry_hit;
    out_throughput = sp.albedo * V3{0.97f, 0.98f, 1.00f};
    return true;
  }
  const bool chrom = (sp.sss_mfp_m.x > 0.0008f && std::fabs(sp.sss_mfp_m.x - sp.sss_mfp_m.z) > 0.0002f);
  float lsc = 1.0f, venous = 0.0f;
  if (chrom) {
    lsc = (rng.next_f() < 0.32f) ? 0.26f : 1.24f;
    if ((entry_hit.u_uv + entry_hit.v_uv) > 0.002f && entry_hit.pos.y > 0.30f) {
      const float adu = std::fabs(entry_hit.u_uv - 0.50f);
      const float b_br = std::exp((0.0f - (adu * adu)) / (0.022f * 0.022f)) *
                         pt_detail::smoothstep01(0.47f, 0.51f, entry_hit.v_uv) *
                         (1.0f - pt_detail::smoothstep01(0.57f, 0.61f, entry_hit.v_uv));
      const float b_fo = pt_detail::smoothstep01(0.65f, 0.74f, entry_hit.v_uv) *
                         (1.0f - pt_detail::smoothstep01(0.10f, 0.17f, adu));
      lsc *= (1.0f - 0.24f * clamp01_h(std::max(b_br, b_fo * 0.75f)));
      const float dv = entry_hit.v_uv - 0.526f, du = adu - 0.048f;
      venous = std::exp((0.0f - (du * du)) / (0.026f * 0.026f)) * std::exp((0.0f - (dv * dv)) / (0.017f * 0.017f));
    }
  }
  const float ar = std::clamp(sp.albedo.x, 0.002f, 0.995f);
  const float ag = std::clamp(sp.albedo.y, 0.002f, 0.995f);
  const float ab = std::clamp(sp.albedo.z, 0.002f, 0.995f);
  const float alb4[4] = {
      chrom ? std::clamp(ar * 1.02f, 0.002f, 0.995f) : ar,
      chrom ? std::clamp(0.42f * ar + 0.58f * ag, 0.002f, 0.995f) : ag,
      chrom ? std::clamp(ag * 0.96f, 0.002f, 0.995f) : ag, ab};
  constexpr int kSteps = 20;
  constexpr float kG = 0.52f, kSim = (1.0f - kG) / (1.0f - 0.15f);
  auto sim_a = [](float a0) noexcept {
    const float c = std::clamp(a0, 0.001f, 0.998f);
    return std::clamp(c / std::max(1e-4f, 1.0f - kG * (1.0f - c)), 0.001f, 0.999f);
  };
  const float alpha4[4] = {sim_a(burley_single_scatter_albedo(alb4[0])), sim_a(burley_single_scatter_albedo(alb4[1])),
                           sim_a(burley_single_scatter_albedo(alb4[2])), sim_a(burley_single_scatter_albedo(alb4[3]))};
  const float tg = clamp01_h(sp.transmission);
  const float mfp4[4] = {
      std::max(1.2e-4f, sp.sss_mfp_m.x * lsc * kSim * (chrom ? 1.08f : 1.0f) * (1.0f - 0.32f * tg)),
      std::max(1.2e-4f, sp.sss_mfp_m.y * lsc * kSim * (chrom ? 0.84f : 1.0f) * (1.0f - 0.10f * tg)),
      std::max(1.2e-4f, sp.sss_mfp_m.y * lsc * kSim * (chrom ? 1.06f : 1.0f) * (1.0f - 0.10f * tg)),
      std::max(1.2e-4f, sp.sss_mfp_m.z * lsc * kSim * (chrom ? 0.96f : 1.0f) * (1.0f - 0.04f * tg))};
  const float sig4[4] = {1.0f / mfp4[0], 1.0f / mfp4[1], 1.0f / mfp4[2], 1.0f / mfp4[3]};
  const V3 snorm{ar / std::max(1e-4f, 0.78f * alb4[0] + 0.22f * alb4[1]),
                 ag / std::max(1e-4f, 0.04f * alb4[0] + 0.44f * alb4[1] + 0.50f * alb4[2] + 0.02f * alb4[3]),
                 ab / std::max(1e-4f, 0.04f * alb4[2] + 0.96f * alb4[3])};
  const float cao = (chrom && (entry_hit.u_uv + entry_hit.v_uv) > 0.002f) ? (1.0f - pt_detail::smoothstep01(0.35f, 0.86f, entry_hit.ao)) : 0.0f;
  const V3 cwarm{1.0f + 0.08f * cao + 0.28f * tg, 1.0f + 0.02f * cao + 0.03f * tg, 1.0f - 0.05f * cao - 0.10f * tg};
  const float ws = std::max(1e-5f, alb4[0] + alb4[1] + alb4[2] + alb4[3]);
  const float pch[4] = {alb4[0] / ws, alb4[1] / ws, alb4[2] / ws, alb4[3] / ws};
  const float uc = rng.next_f();
  const int hero = (uc < pch[0]) ? 0 : ((uc < pch[0] + pch[1]) ? 1 : ((uc < pch[0] + pch[1] + pch[2]) ? 2 : 3));

  V3 pos = entry_hit.pos + neg_v3(entry_hit.n_geom) * 0.00030f;
  ++sdf_evals;
  if (eval_hero_skin_sdf(scene, arr_from_v3(pos), nullptr, false) >= 0.0f) {
    out_exit_hit = entry_hit;
    out_throughput = sp.albedo;
    return true;
  }
  float dpdf = 1.0f;
  V3 dir = pt_detail::sample_cosine_hemisphere(neg_v3(entry_hit.n_geom), rng.next_f(), rng.next_f(), dpdf);
  float b4[4] = {1.0f, 1.0f, 1.0f, 1.0f};

  for (int step = 0; step < kSteps; ++step) {
    const float ds = (0.0f - std::log(std::max(1e-5f, 1.0f - rng.next_f()))) / sig4[hero];
    float m = 0.0f, tin = 0.0f, tout = 0.0f;
    bool exited = false;
    for (int sub = 0; sub < 20 && m < ds; ++sub) {
      ++sdf_evals;
      const float dc = eval_hero_skin_sdf(scene, arr_from_v3(pos + dir * m), nullptr, false);
      if (dc >= 0.0f) { tout = m; exited = true; break; }
      tin = m; m += std::max(0.00028f, std::fabs(dc) * 0.92f);
    }
    if (!exited) {
      ++sdf_evals;
      if (eval_hero_skin_sdf(scene, arr_from_v3(pos + dir * ds), nullptr, false) >= 0.0f) { tout = ds; exited = true; }
    }
    if (exited) {
      float lo = tin, hi = tout;
      for (int b = 0; b < 5; ++b) {
        const float mid = 0.5f * (lo + hi); ++sdf_evals;
        if (eval_hero_skin_sdf(scene, arr_from_v3(pos + dir * mid), nullptr, false) < 0.0f) lo = mid; else hi = mid;
      }
      const float tex = 0.5f * (lo + hi);
      if (step == 0 && tex < 0.0028f) {
        out_exit_hit = entry_hit;
        out_throughput = sp.albedo;
        return true;
      }
      float tr4[4], ptr = 0.0f;
      for (int c = 0; c < 4; ++c) { tr4[c] = std::exp((0.0f - sig4[c]) * tex); ptr += pch[c] * tr4[c]; }
      const float ip = 1.0f / std::max(1e-5f, ptr);
      for (int c = 0; c < 4; ++c) { float ew = tr4[c] * ip; if (step == 0) ew *= alb4[c]; b4[c] *= ew; }
      const V3 pex = pos + dir * tex;
      ++sdf_evals;
      ImplicitHeroEvalResult ev{};
      (void)eval_hero_skin_sdf(scene, arr_from_v3(pex), &ev, true);
      V3 nex = pt_detail::norm3(v3_from_arr(ev.grad));
      if (pt_detail::dot3(nex, dir) < 0.0f) nex = neg_v3(nex);
      out_exit_hit = entry_hit; out_exit_hit.hit = true; out_exit_hit.front_face = true;
      out_exit_hit.pos = pex; out_exit_hit.n_geom = nex; out_exit_hit.n_shade = nex;
      out_exit_hit.ao = ev.ao; out_exit_hit.mat_id = ev.mat_id;
      if ((ev.flags & 1u) != 0u) { out_exit_hit.u_uv = ev.u_uv; out_exit_hit.v_uv = ev.v_uv; }
      out_throughput = pt_detail::clamp_v3({
          (0.78f * b4[0] + 0.22f * b4[1]) * snorm.x * cwarm.x,
          (0.04f * b4[0] + 0.44f * b4[1] + 0.50f * b4[2] + 0.02f * b4[3]) * snorm.y * cwarm.y,
          (0.04f * b4[2] + 0.96f * b4[3]) * snorm.z * cwarm.z}, 0.0f, 2.18f);
      return true;
    }
    float tr4[4], psc = 0.0f;
    for (int c = 0; c < 4; ++c) { tr4[c] = std::exp((0.0f - sig4[c]) * ds); psc += pch[c] * sig4[c] * tr4[c]; }
    const float ip = 1.0f / std::max(1e-5f, psc);
    for (int c = 0; c < 4; ++c) b4[c] = std::clamp(b4[c] * (alpha4[c] * sig4[c] * tr4[c] * ip), 0.0f, 2.40f);
    if (venous > 0.08f && step == 3) { b4[0] *= (1.0f - 0.14f * venous); b4[3] *= (1.0f + 0.08f * venous); }
    pos = pos + dir * ds;
    dir = pt_detail::sample_henyey_greenstein(dir, kG, rng.next_f(), rng.next_f());
    if (step >= 4) {
      const float q = std::clamp(std::max({b4[0], b4[1], b4[2], b4[3]}), 0.08f, 0.94f);
      if (rng.next_f() > q) return false;
      const float iq = 1.0f / q;
      for (int c = 0; c < 4; ++c) b4[c] *= iq;
    }
  }
  out_exit_hit = entry_hit;
  out_throughput = sp.albedo;
  return true;
}

// ---------------------------------------------------------------------------
// Single Monte Carlo Path Integrator (0 Triangles Traced!)
// ---------------------------------------------------------------------------

// Aligns zero-triangle SDF surface props with Hannah's warm sunlit athletic skin, deeper steel-blue-grey
// iris + upper-lid contact shadow, micro-ribbed white Lycra/cotton garment sheen, and scalp root depth.
inline void apply_hero_zero_tri_shading_polish(
    const HeroTraceHit& hhit, const HitInfo& hit, const V3& wo,
    const ImplicitHeroRenderOptions& opt, SurfaceProps& sp) noexcept {
  using M = bs::anatomy::BoneMaterialKind;
  const M m = static_cast<M>(hit.mat_id);
  if (hhit.layer == ImplicitHeroLayerId::Eye && (m == M::IrisBlue || m == M::ScleraCornea)) {
    const float du = hit.u_uv - 0.5f, dv = hit.v_uv - 0.5f, r_n = std::hypot(du, dv) / 0.34f;
    const float lid_arc = dv - 0.048f * (1.0f - clamp01_h(std::fabs(du) * 2.5f));
    const float up_lid = pt_detail::smoothstep01(-0.010f, 0.215f, lid_arc);
    const float lo_lid = pt_detail::smoothstep01(-0.21f, -0.36f, dv);
    if (m == M::IrisBlue) {
      const float lum = pt_detail::luminance3(sp.albedo);
      if (lum > 0.012f && sp.albedo.z > sp.albedo.x * 1.08f) {
        const V3 steel = pt_detail::lerp3(sp.albedo, V3{lum, lum, lum}, 0.28f) * V3{0.84f, 0.80f, 0.77f};
        const float limbus_d = pt_detail::smoothstep01(0.76f, 0.96f, r_n) * (1.0f - pt_detail::smoothstep01(0.99f, 1.06f, r_n));
        sp.albedo = pt_detail::clamp_v3(steel * (1.0f - 0.40f * limbus_d), 0.002f, 0.94f);
      }
      sp.albedo = sp.albedo * std::clamp(1.0f - 0.42f * up_lid - 0.10f * lo_lid, 0.42f, 1.0f);
    } else {
      const float sh_scl = std::clamp(1.0f - 0.32f * up_lid - 0.10f * lo_lid, 0.56f, 1.0f);
      sp.albedo = sp.albedo * pt_detail::lerp3(V3{1.0f, 1.0f, 1.0f}, V3{1.00f, 0.96f, 0.93f}, up_lid * 0.45f) * sh_scl;
    }
    return;
  }
  if (sp.cls == BsdfClass::SkinSss && opt.age_years < 50.0f && opt.skin.flags[3] >= 0.5f && opt.skin.pigment[0] < 0.12f) {
    const float youth_w = 1.0f - pt_detail::smoothstep01(34.0f, 50.0f, opt.age_years);
    if ((hit.u_uv + hit.v_uv) <= 0.002f) {
      // Unmapped body SDF skin: harmonize directly with Hannah's warm sunlit golden-peach athletic body tone!
      sp.albedo = pt_detail::clamp_v3(sp.albedo * pt_detail::lerp3({1.0f, 1.0f, 1.0f}, {0.985f, 0.875f, 0.785f}, youth_w), 0.004f, 0.95f);
      sp.roughness = std::clamp(sp.roughness - 0.02f * youth_w, 0.32f, 0.68f);
      sp.clearcoat_weight = std::max(sp.clearcoat_weight, 0.085f * youth_w);
      sp.sss_mfp_m = sp.sss_mfp_m * V3{1.03f, 0.98f, 0.94f};
    } else {
      const float adu = std::fabs(hit.u_uv - 0.50f);
      const float hairline_w = pt_detail::smoothstep01(0.705f, 0.785f, hit.v_uv) * (1.0f - pt_detail::smoothstep01(0.115f, 0.175f, adu));
      const float non_lip = 1.0f - std::exp((0.0f - (adu * adu)) / (0.045f * 0.045f)) *
                                       std::exp((0.0f - ((hit.v_uv - 0.352f) * (hit.v_uv - 0.352f))) / (0.032f * 0.032f));
      sp.albedo = pt_detail::clamp_v3(sp.albedo * pt_detail::lerp3({1.0f, 1.0f, 1.0f}, {1.005f, 0.965f, 0.915f}, youth_w * non_lip) *
                                      pt_detail::lerp3({1.0f, 1.0f, 1.0f}, {0.93f, 0.90f, 0.85f}, hairline_w * 0.36f * youth_w), 0.004f, 0.95f);
    }
    return;
  }
  if (hhit.layer == ImplicitHeroLayerId::Garment && sp.cls == BsdfClass::ClothCharlie) {
    // Separated SDF garment: genuine micro-ribbed white Lycra/cotton sheen + weave bump + edge grazing sheen!
    sdf_detail::HeroGarmentMaterialIn gin{arr_from_v3(hit.pos), arr_from_v3(hit.n_geom), arr_from_v3(hit.n_shade),
                                          arr_from_v3(wo), hit.mat_id, hit.ao, hit.front_face};
    sdf_detail::HeroGarmentMaterialOut gout{};
    sdf_detail::apply_hero_garment_fabric_polish(gin, arr_from_v3(sp.albedo), gout);
    sp.albedo = v3_from_arr(gout.albedo);
    sp.bump_n = v3_from_arr(gout.bump_n);
    sp.tangent = v3_from_arr(gout.tangent);
    sp.anisotropy = gout.anisotropy;
    sp.roughness = gout.roughness;
    sp.spec_weight = gout.spec_weight;
    sp.clearcoat_weight = gout.clearcoat_weight;
    sp.clearcoat_rough = gout.clearcoat_rough;
    sp.sheen_weight = gout.sheen_weight;
    sp.sheen_tint = v3_from_arr(gout.sheen_tint);
    return;
  }
  if (hhit.layer == ImplicitHeroLayerId::Hair) {
    if (hit.v_uv < 1.5f) {
      // Cohesive honey/ash-blonde follicular crown volume under-cap (zero muddy dark hairline patch!).
      sp.albedo = pt_detail::clamp_v3(sp.albedo * V3{0.89f, 0.86f, 0.80f}, 0.012f, 0.90f);
      sp.roughness = std::clamp(sp.roughness, 0.24f, 0.36f);
    } else if (hit.ao >= 0.176f && hit.ao <= 0.335f) {
      // Warm soft ash-taupe eyebrow harmonization (removes dull olive/grey cast on blonde brows).
      sp.albedo = pt_detail::clamp_v3(sp.albedo * V3{1.08f, 1.00f, 0.92f}, 0.010f, 0.85f);
    }
  }
}

// Smooth variance-clamped Marschner dual-lobe silk hair sheen (primary R + soft golden-tinted TRT + canopy wrap).
inline V3 eval_hero_hair_silk_sheen(const SurfaceProps& sp, const HitInfo& hit, const V3& wo, const V3& wi) noexcept {
  const V3 t = hit.fiber;
  const float si = std::clamp(pt_detail::dot3(wi, t), -0.999f, 0.999f), so = std::clamp(pt_detail::dot3(wo, t), -0.999f, 0.999f);
  const float th = 0.5f * (std::asin(si) + std::asin(so));
  const float br = std::clamp(0.19f + 0.18f * sp.roughness, 0.19f, 0.35f);
  const float r_l = std::exp((0.0f - (th + 0.056f) * (th + 0.056f)) / (br * br));
  const float trt_l = std::exp((0.0f - (th - 0.084f) * (th - 0.084f)) / (br * br * 2.55f));
  const float wr = clamp01_h((pt_detail::dot3(hit.n_shade, wi) + 0.55f) / 1.55f);
  const float crown = pt_detail::smoothstep01(0.28f, 0.62f, hit.ao);
  const V3 ms{std::sqrt(std::max(0.01f, sp.albedo.x)), std::sqrt(std::max(0.01f, sp.albedo.y)), std::sqrt(std::max(0.01f, sp.albedo.z))};
  const V3 r_col = pt_detail::lerp3(sp.albedo, V3{0.58f, 0.55f, 0.50f}, 0.52f) * (0.28f * r_l * wr * (0.30f + 0.70f * crown));
  const V3 trt_col = pt_detail::lerp3(sp.albedo, ms, 0.42f) * (0.46f * trt_l * wr * (0.35f + 0.65f * crown));
  const V3 diff_c = pt_detail::lerp3(sp.albedo, ms, 0.25f) * (kInvPiH * (0.48f + 0.30f * wr));
  return pt_detail::clamp_v3(diff_c + r_col + trt_col, 0.0f, 1.85f);
}

void trace_hero_single_path(
    const ImplicitHeroScene& scene,
    const Ray& cam_ray,
    const ImplicitHeroRenderOptions& opt,
    const PtRenderOptions& pt_opt,
    Rng& rng,
    V3& out_rad,
    V3& out_direct_spec,
    V3& out_albedo,
    V3& out_normal,
    float& out_depth,
    float& out_hit_mask,
    float& out_protect_spec,
    float& out_detail_edge,
    ImplicitHeroLayerId& out_primary_layer,
    uint64_t& ray_counter,
    uint64_t& sdf_evals) noexcept {
  Ray ray = cam_ray;
  V3 throughput{1.0f, 1.0f, 1.0f};
  V3 rad{0.0f, 0.0f, 0.0f};
  V3 spec_rad{0.0f, 0.0f, 0.0f};
  bool prev_was_specular = true;
  bool prev_was_eye_spec = false;
  bool started_skin_spec = false;
  bool allow_cornea = true;
  int eye_pass_budget = 3;
  int hair_pass_budget = 2;
  const int max_bounces = std::clamp(opt.max_bounces, 2, 8);
  const V3 hair_shadow_tint = pt_detail::clamp_v3(
      {opt.hair.hair_color[0], opt.hair.hair_color[1], opt.hair.hair_color[2]}, 0.02f, 0.92f);

  out_direct_spec = {0.0f, 0.0f, 0.0f}; out_albedo = {1.0f, 1.0f, 1.0f}; out_normal = {0.0f, 0.0f, 1.0f};
  out_depth = 100.0f; out_hit_mask = 0.0f; out_protect_spec = 0.0f; out_detail_edge = 0.0f;
  out_primary_layer = ImplicitHeroLayerId::None;

  for (int bounce = 0; bounce < max_bounces; ++bounce) {
    ++ray_counter;
    HeroTraceHit hhit{};
    const bool got_hit = intersect_hero_scene(
        scene, ray, opt, (bounce == 0), allow_cornea, hhit, sdf_evals);
    allow_cornea = true;

    if (!got_hit) {
      V3 env{};
      if (bounce == 0 && opt.use_studio_cyclorama) {
        env = eval_studio_backdrop_primary(ray.dir, opt);
      } else {
        env = eval_studio_photo_env_h(ray.dir, pt_opt);
      }
      if (prev_was_eye_spec) {
        // Crisp softbox or Scandinavian window corneal catchlight (keeps pupils jet black & steel-blue irises deep!)
        const V3 catch_dir = (opt.hdri == PtHdriPreset::ApartmentDaylight)
                                 ? pt_detail::norm3(rotate_yaw_h(pt_detail::norm3({0.42f, 0.48f, 0.77f}), opt.light_yaw_deg - 28.0f))
                                 : pt_detail::norm3({-0.36f, 0.44f, 0.82f});
        const float catch_lobe = pt_detail::smoothstep01(0.966f, 0.989f, pt_detail::dot3(ray.dir, catch_dir));
        env = env * (0.56f + 24.0f * catch_lobe);
      } else if (bounce > 0 && !prev_was_specular) {
        env = env * 0.76f;
      }
      const V3 env_c = throughput * env;
      if (started_skin_spec) spec_rad = spec_rad + env_c;
      else rad = rad + env_c;
      break;
    }

    const HitInfo& hit = hhit.info;
    const V3 wo = neg_v3(ray.dir);

    SurfaceProps sp{};
    if (hit.mat_id == 254u) {
      sp.cls = BsdfClass::DiffuseOpaque;
      const float r_fade = 1.0f - pt_detail::smoothstep01(1.4f, 4.8f, std::hypot(hit.pos.x, hit.pos.z));
      const V3 fcol = v3_from_arr(opt.studio_floor_linear);
      sp.albedo = pt_detail::lerp3(fcol * 0.86f, fcol * 1.12f, r_fade);
      sp.roughness = 0.80f;
      sp.spec_weight = 0.10f;
      sp.bump_n = {0.0f, 1.0f, 0.0f};
    } else {
      sp = pt_detail::evaluate_surface_props(hit, pt_opt, wo);
      apply_hero_zero_tri_shading_polish(hhit, hit, wo, opt, sp);
      if (bounce == 0 && sp.cls == BsdfClass::SkinSss && scene.garment_sdf.valid()) {
        const float dg_hem = eval_hero_garment_sdf(scene, arr_from_v3(hit.pos), nullptr, false);
        if (dg_hem > 0.0f && dg_hem < 0.0048f) {
          sp.albedo = sp.albedo * sdf_detail::eval_garment_skin_edge_ao(dg_hem);
        }
      }
      if (sp.cls == BsdfClass::WetMucosa && (bounce >= 1 || eye_pass_budget < 3)) {
        sp.clearcoat_rough = std::max(sp.clearcoat_rough, 0.095f);
        sp.roughness = std::max(sp.roughness, 0.22f);
      }
    }

    if (bounce == 0) {
      out_primary_layer = hhit.layer;
      using M = bs::anatomy::BoneMaterialKind;
      const M hm = static_cast<M>(hit.mat_id);
      const bool is_eye_sharp = (sp.cls == BsdfClass::DielectricEye || hm == M::IrisBlue);
      out_albedo = is_eye_sharp ? V3{1.0f, 1.0f, 1.0f} : sp.albedo;
      const float bump_dev = (sp.cls == BsdfClass::SkinSss) ? pt_detail::len3(sp.bump_n - hit.n_shade) : 0.0f;
      const float skin_nw = 0.22f + 0.22f * pt_detail::smoothstep01(0.12f, 0.28f, bump_dev);
      if (sp.cls == BsdfClass::SkinSss) {
        out_normal = pt_detail::norm3(pt_detail::lerp3(hit.n_shade, sp.bump_n, skin_nw));
      } else if (sp.cls == BsdfClass::HairStrand && hit.v_uv >= 1.5f) {
        // Coherent view-orthogonal lock normal for A-Trous denoising (kills salt-and-pepper hair grain!).
        const V3 wo_o = wo - hit.fiber * pt_detail::dot3(wo, hit.fiber);
        const V3 cyl_m = (pt_detail::len2_3(wo_o) > 1e-6f) ? pt_detail::norm3(wo_o) : hit.n_shade;
        out_normal = pt_detail::norm3(pt_detail::lerp3(cyl_m, hit.n_shade, 0.15f));
      } else {
        out_normal = sp.bump_n;
      }
      out_depth = hit.t;
      out_hit_mask = (hit.mat_id == 254u) ? 0.5f : 1.0f;
      out_protect_spec = is_eye_sharp ? 1.0f : 0.0f;
      if (sp.cls == BsdfClass::HairStrand) {
        out_detail_edge = (hit.ao < 0.20f) ? 0.82f : ((hit.ao < 0.34f) ? 0.48f : 0.22f);
      } else if (sp.cls == BsdfClass::SkinSss) {
        out_detail_edge = clamp01_h(pt_detail::smoothstep01(0.13f, 0.26f, bump_dev) * 0.80f);
      } else if (hhit.layer == ImplicitHeroLayerId::Garment) {
        out_detail_edge = 0.35f;
      }
    } else if (bounce == 1 && prev_was_specular && sp.cls != BsdfClass::DielectricEye &&
               out_hit_mask > 0.8f && out_protect_spec < 0.5f && !started_skin_spec && hit.mat_id != 254u) {
      out_albedo = sp.albedo;
    }

    const bool use_rw_sss = opt.enable_random_walk_sss && (bounce == 0) &&
                            (sp.cls == BsdfClass::SkinSss) &&
                            (hhit.layer == ImplicitHeroLayerId::BodySkin ||
                             hhit.layer == ImplicitHeroLayerId::FaceHeadHd ||
                             hhit.layer == ImplicitHeroLayerId::HandsFeetHd);

    // Next-Event Estimation toward photographic studio key / rim softboxes
    {
      const HdriKeySample ks = sample_studio_photo_key_h(pt_opt, rng);
      const float ndl = pt_detail::dot3(hit.n_geom, ks.dir);
      if (ndl > 0.0f || sp.cls == BsdfClass::HairStrand) {
        const V3 s_orig = (sp.cls == BsdfClass::HairStrand && ndl <= 0.0f)
                              ? (hit.pos + ks.dir * 0.0020f)
                              : (hit.pos + hit.n_geom * 0.00055f);
        const Ray s_ray = make_ray_h(s_orig, ks.dir, 2.0e-4f, ks.max_t);
        ++ray_counter;
        const V3 s_tr = eval_hero_shadow_transmittance(
            scene, s_ray, hair_shadow_tint, (bounce <= 1), sdf_evals);
        if (s_tr.x > 1e-4f || s_tr.y > 1e-4f || s_tr.z > 1e-4f) {
          V3 f_cos = pt_detail::eval_bsdf_direct(sp, hit, wo, ks.dir, use_rw_sss);
          if (sp.cls == BsdfClass::HairStrand && hit.ao >= 0.20f) {
            // Smooth Marschner dual-lobe silk blend with clamped variance (zero sparse glitter speckles!).
            f_cos = pt_detail::lerp3(f_cos, eval_hero_hair_silk_sheen(sp, hit, wo, ks.dir), 0.34f);
          }
          float micro_vis = 1.0f;
          if (bounce == 0 && sp.cls == BsdfClass::SkinSss) {
            micro_vis = pt_detail::eval_skin_micro_shadow(hit, pt_opt, ks.dir);
          }
          const float cap = (sp.cls == BsdfClass::HairStrand) ? ((bounce == 0) ? 4.4f : 2.2f) : ((bounce == 0) ? 14.0f : 6.0f);
          const V3 contrib = pt_detail::clamp_v3(
              throughput * f_cos * ks.radiance * s_tr * (micro_vis / std::max(0.25f, ks.pdf)),
              0.0f, cap);
          if (started_skin_spec || use_rw_sss) spec_rad = spec_rad + contrib;
          else rad = rad + contrib;
        }
      }
    }

    // Sample BSDF scatter direction
    V3 wi{};
    V3 bsdf_w{};
    bool is_spec = false;
    bool enter_sss = false;
    if (!pt_detail::sample_bsdf_scatter(sp, hit, wo, rng, wi, bsdf_w, is_spec, enter_sss)) {
      break;
    }

    if (enter_sss) {
      HitInfo exit_hit{};
      V3 sss_w{};
      if (use_rw_sss && trace_hero_sdf_random_walk_sss(scene, hit, sp, rng, exit_hit, sss_w, sdf_evals)) {
        throughput = throughput * bsdf_w * sss_w;
        const float walk_d = pt_detail::len3(exit_hit.pos - hit.pos);
        const V3 n_delta = sp.bump_n - hit.n_shade;
        const float micro_keep = std::exp((0.0f - walk_d) / 0.0022f) * 0.88f;
        V3 exit_n = pt_detail::norm3(exit_hit.n_shade + n_delta * micro_keep);
        if (pt_detail::dot3(exit_n, exit_hit.n_geom) < 0.08f) exit_n = exit_hit.n_shade;

        const HdriKeySample ks = sample_studio_photo_key_h(pt_opt, rng);
        const float exit_ndl = pt_detail::dot3(exit_n, ks.dir);
        if (exit_ndl > 0.0f && pt_detail::dot3(exit_hit.n_geom, ks.dir) > -0.04f) {
          const Ray s_ray = make_ray_h(exit_hit.pos + exit_hit.n_geom * 0.00055f, ks.dir, 2.0e-4f, ks.max_t);
          ++ray_counter;
          const V3 s_tr = eval_hero_shadow_transmittance(scene, s_ray, hair_shadow_tint, true, sdf_evals);
          if (s_tr.x > 1e-4f || s_tr.y > 1e-4f || s_tr.z > 1e-4f) {
            const V3 c_sss = throughput * ks.radiance * s_tr * (exit_ndl * kInvPiH / std::max(0.25f, ks.pdf));
            rad = rad + pt_detail::clamp_v3(c_sss, 0.0f, 8.0f);
          }
        }
        float pdf_out = 1.0f;
        wi = pt_detail::sample_cosine_hemisphere(exit_n, rng.next_f(), rng.next_f(), pdf_out);
        if (pt_detail::dot3(wi, exit_hit.n_geom) <= 0.02f) {
          wi = pt_detail::sample_cosine_hemisphere(exit_hit.n_geom, rng.next_f(), rng.next_f(), pdf_out);
        }
        ray = make_ray_h(exit_hit.pos + exit_hit.n_geom * 0.00055f, wi);
      } else {
        // Fallback diffuse bounce (for secondary skin hits or ultra-thin grazing edges)
        throughput = throughput * sp.albedo;
        float pdf_out = 1.0f;
        wi = pt_detail::sample_cosine_hemisphere(sp.bump_n, rng.next_f(), rng.next_f(), pdf_out);
        if (pt_detail::dot3(wi, hit.n_geom) <= 0.02f) {
          wi = pt_detail::sample_cosine_hemisphere(hit.n_geom, rng.next_f(), rng.next_f(), pdf_out);
        }
        ray = make_ray_h(hit.pos + hit.n_geom * 0.00055f, wi);
      }
      prev_was_specular = false;
      prev_was_eye_spec = false;
    } else {
      throughput = throughput * bsdf_w;
      if (bounce == 0 && use_rw_sss) started_skin_spec = true;
      const float bias_sign = (pt_detail::dot3(wi, hit.n_geom) >= 0.0f) ? 1.0f : -1.0f;
      const bool refracting_cornea = (sp.cls == BsdfClass::DielectricEye && bias_sign < 0.0f);
      if (sp.cls == BsdfClass::HairStrand && hit.v_uv >= 1.5f) {
        // Local hair multi-scattering step along scatter direction (prevents teleporting past thin strands!).
        ray = make_ray_h(hit.pos + wi * 0.00014f, wi, 2.0e-5f, opt.max_distance);
      } else {
        const float ray_bias = refracting_cornea ? 0.00005f : 0.00055f;
        ray = make_ray_h(hit.pos + hit.n_geom * (ray_bias * bias_sign), wi, 1.0e-5f, opt.max_distance);
      }
      prev_was_specular = is_spec;
      prev_was_eye_spec = (sp.cls == BsdfClass::DielectricEye && is_spec && bias_sign > 0.0f);
      if (refracting_cornea) {
        allow_cornea = false;  // Next hit goes directly onto inner recessed iris/sclera bowl!
        if (eye_pass_budget > 0) { --bounce; --eye_pass_budget; }
      } else if (sp.cls == BsdfClass::HairStrand && hair_pass_budget > 0) {
        --bounce;
        --hair_pass_budget;
      }
    }

    throughput = pt_detail::clamp_v3(throughput, 0.0f, (sp.cls == BsdfClass::HairStrand) ? 2.2f : 4.0f);
    if (bounce >= 2) {
      const float p_surv = std::clamp(std::max({throughput.x, throughput.y, throughput.z}), 0.08f, 0.95f);
      if (rng.next_f() > p_surv) break;
      throughput = throughput * (1.0f / p_surv);
    }
  }

  out_rad = pt_detail::is_finite3(rad) ? pt_detail::clamp_v3(rad, 0.0f, 24.0f) : V3{0.0f, 0.0f, 0.0f};
  out_direct_spec = pt_detail::is_finite3(spec_rad) ? pt_detail::clamp_v3(spec_rad, 0.0f, 18.0f) : V3{0.0f, 0.0f, 0.0f};
}

// ---------------------------------------------------------------------------
// Zero-Dependency Lossless RGBA8 PNG Writer
// ---------------------------------------------------------------------------

inline uint32_t crc32_png(const uint8_t* data, size_t len) noexcept {
  uint32_t c = 0xFFFFFFFFu;
  for (size_t i = 0u; i < len; ++i) {
    c ^= data[i];
    for (int b = 0; b < 8; ++b) c = ((c & 1u) != 0u) ? ((c >> 1u) ^ 0xEDB88320u) : (c >> 1u);
  }
  return c ^ 0xFFFFFFFFu;
}
inline void push_be32_png(std::vector<uint8_t>& out, uint32_t v) {
  out.insert(out.end(), {static_cast<uint8_t>((v >> 24u) & 255u), static_cast<uint8_t>((v >> 16u) & 255u),
                         static_cast<uint8_t>((v >> 8u) & 255u), static_cast<uint8_t>(v & 255u)});
}
inline void push_chunk_png(std::vector<uint8_t>& out, const char tag[4], const std::vector<uint8_t>& payload) {
  push_be32_png(out, static_cast<uint32_t>(payload.size()));
  const size_t tp = out.size();
  out.insert(out.end(), {static_cast<uint8_t>(tag[0]), static_cast<uint8_t>(tag[1]),
                         static_cast<uint8_t>(tag[2]), static_cast<uint8_t>(tag[3])});
  out.insert(out.end(), payload.begin(), payload.end());
  push_be32_png(out, crc32_png(out.data() + tp, 4u + payload.size()));
}

}  // namespace

// ---------------------------------------------------------------------------
// Public API: Multi-Threaded Zero-Triangle Hero Path Tracer & PNG Writer
// ---------------------------------------------------------------------------

bool render_implicit_hero_pathtraced(
    const ImplicitHeroScene& scene,
    const PtCamera& cam,
    const ImplicitHeroRenderOptions& opt,
    std::vector<uint8_t>& out_rgba,
    ImplicitHeroRenderStats* out_stats) {
  const int W = std::clamp(opt.width, 16, 4096);
  const int H = std::clamp(opt.height, 16, 4096);
  const int spp = std::clamp(opt.spp, 1, 256);
  const size_t num_px = static_cast<size_t>(W) * static_cast<size_t>(H);

  PtRenderOptions pt_opt{};
  pt_opt.width = W; pt_opt.height = H; pt_opt.spp = spp;
  pt_opt.max_bounces = opt.max_bounces; pt_opt.num_threads = opt.num_threads;
  pt_opt.enable_random_walk_sss = opt.enable_random_walk_sss; pt_opt.enable_denoiser = opt.enable_denoiser;
  pt_opt.render_floor_plane = opt.render_floor_plane; pt_opt.floor_y_m = opt.floor_y_m;
  pt_opt.light_yaw_deg = opt.light_yaw_deg; pt_opt.age_years = opt.age_years;
  pt_opt.hdri = opt.hdri; pt_opt.env_preset = PtEnvPreset::None; pt_opt.seed = opt.seed;
  pt_opt.skin = opt.skin; pt_opt.face = opt.face; pt_opt.hair = opt.hair;
  pt_opt.cloth = opt.cloth; pt_opt.oral = opt.oral; pt_opt.skin_maps = opt.skin_maps;

  const auto t_trace0 = std::chrono::steady_clock::now();
  const V3 eye = v3_from_arr(cam.eye), target = v3_from_arr(cam.target);
  const V3 fwd = pt_detail::norm3(target - eye);
  V3 right = pt_detail::cross3(fwd, pt_detail::norm3(v3_from_arr(cam.up)));
  if (pt_detail::len3(right) < 1e-6f) right = pt_detail::cross3(fwd, {0.0f, 0.0f, 1.0f});
  right = pt_detail::norm3(right);
  const V3 cam_up = pt_detail::norm3(pt_detail::cross3(right, fwd));
  const float half_h = std::tan(cam.fov_deg * 0.5f * kDegToRadH), half_w = half_h * (static_cast<float>(W) / static_cast<float>(H));
  const float lens_r = std::max(0.0f, cam.aperture_radius_m);
  const float focus_d = (cam.focus_dist_m > 0.05f) ? cam.focus_dist_m : pt_detail::len3(target - eye);

  std::vector<PtAovPixel> aovs(num_px);
  std::atomic<uint64_t> tot_rays{0u}, tot_sdf{0u}, tot_fg{0u}, tot_skin{0u}, tot_gar{0u}, tot_hair{0u}, tot_eye{0u};
  constexpr int kTile = 16;
  const int tiles_x = (W + kTile - 1) / kTile, tiles_y = (H + kTile - 1) / kTile, total_tiles = tiles_x * tiles_y;

  auto run_tile = [&](int tid, uint64_t& lr, uint64_t& ls, uint64_t& lfg,
                      uint64_t& lsk, uint64_t& lga, uint64_t& lha, uint64_t& ley) {
    const int tx = tid % tiles_x, ty = tid / tiles_x;
    const int x0 = tx * kTile, y0 = ty * kTile, x1 = std::min(W, x0 + kTile), y1 = std::min(H, y0 + kTile);

    for (int y = y0; y < y1; ++y) {
      for (int x = x0; x < x1; ++x) {
        const uint64_t px_seed =
            (static_cast<uint64_t>(y) * 73856093ULL) ^ (static_cast<uint64_t>(x) * 19349663ULL) ^
            (static_cast<uint64_t>(opt.seed) * 83492791ULL);
        Rng rng(px_seed, static_cast<uint64_t>(y * W + x) + 1u);

        V3 sum_rad{}, sum_spec{}, sum_alb{}, sum_nrm{};
        float sum_dep = 0.0f, sum_mask = 0.0f, sum_prot = 0.0f, sum_det = 0.0f;
        int hair_hits = 0;
        ImplicitHeroLayerId dom_layer = ImplicitHeroLayerId::None;

        auto shoot_one = [&](float jx, float jy) {
          const float ndc_x = (2.0f * (static_cast<float>(x) + jx) / static_cast<float>(W)) - 1.0f;
          const float ndc_y = 1.0f - (2.0f * (static_cast<float>(y) + jy) / static_cast<float>(H));
          const V3 pdir = pt_detail::norm3(fwd + right * (ndc_x * half_w) + cam_up * (ndc_y * half_h));
          V3 ro = eye, rd = pdir;
          if (lens_r > 1e-5f) {
            const float rad_l = lens_r * std::sqrt(rng.next_f()), ang_l = kTwoPiH * rng.next_f();
            const V3 loff = right * (rad_l * std::cos(ang_l)) + cam_up * (rad_l * std::sin(ang_l));
            const V3 fpt = eye + pdir * (focus_d / std::max(0.15f, pt_detail::dot3(pdir, fwd)));
            ro = eye + loff; rd = pt_detail::norm3(fpt - ro);
          }
          V3 prad{}, pspec{}, palb{}, pnrm{};
          float pdep = 0.0f, pmask = 0.0f, pprot = 0.0f, pdet = 0.0f;
          ImplicitHeroLayerId pl = ImplicitHeroLayerId::None;
          trace_hero_single_path(scene, make_ray_h(ro, rd), opt, pt_opt, rng,
                                 prad, pspec, palb, pnrm, pdep, pmask, pprot, pdet, pl, lr, ls);
          sum_rad = sum_rad + prad; sum_spec = sum_spec + pspec; sum_alb = sum_alb + palb; sum_nrm = sum_nrm + pnrm;
          sum_dep += pdep; sum_mask += pmask; sum_prot += pprot; sum_det += pdet;
          if (pl == ImplicitHeroLayerId::Hair) ++hair_hits;
          if (dom_layer == ImplicitHeroLayerId::None && pl != ImplicitHeroLayerId::None && pl != ImplicitHeroLayerId::Floor) dom_layer = pl;
        };

        const int grid_s = std::max(1, static_cast<int>(std::floor(std::sqrt(static_cast<float>(spp)))));
        for (int s = 0; s < spp; ++s) {
          const float jx = (s < grid_s * grid_s) ? ((static_cast<float>(s % grid_s) + rng.next_f()) / static_cast<float>(grid_s)) : rng.next_f();
          const float jy = (s < grid_s * grid_s) ? ((static_cast<float>(s / grid_s) + rng.next_f()) / static_cast<float>(grid_s)) : rng.next_f();
          shoot_one(jx, jy);
        }
        int total_s = spp;
        if (sum_prot > 0.25f * static_cast<float>(spp) && spp >= 4 && spp <= 64) {
          for (int e = 0; e < spp; ++e) shoot_one(rng.next_f(), rng.next_f());
          total_s += spp;
        } else if (hair_hits > 0 && spp >= 4 && spp <= 24) {
          const int extra_h = (hair_hits < spp) ? std::min(spp, 8) : ((spp <= 16) ? 4 : 0);
          for (int e = 0; e < extra_h; ++e) shoot_one(rng.next_f(), rng.next_f());
          total_s += extra_h;
        }

        const float inv_s = 1.0f / static_cast<float>(total_s);
        const size_t idx = static_cast<size_t>(y * W + x);
        aovs[idx].radiance = arr_from_v3(sum_rad * inv_s); aovs[idx].direct_spec = arr_from_v3(sum_spec * inv_s);
        aovs[idx].albedo = arr_from_v3(sum_alb * inv_s); aovs[idx].normal = arr_from_v3(pt_detail::norm3(sum_nrm));
        aovs[idx].depth = sum_dep * inv_s; aovs[idx].hit_mask = sum_mask * inv_s;
        aovs[idx].protect_spec = sum_prot * inv_s; aovs[idx].detail_edge = clamp01_h(sum_det * inv_s);

        if (dom_layer != ImplicitHeroLayerId::None) {
          ++lfg;
          if (dom_layer == ImplicitHeroLayerId::BodySkin || dom_layer == ImplicitHeroLayerId::FaceHeadHd ||
              dom_layer == ImplicitHeroLayerId::HandsFeetHd) ++lsk;
          else if (dom_layer == ImplicitHeroLayerId::Garment) ++lga;
          else if (dom_layer == ImplicitHeroLayerId::Hair) ++lha;
          else if (dom_layer == ImplicitHeroLayerId::Eye) ++ley;
        }
      }
    }
  };

  if (opt.num_threads == 1) {
    uint64_t lr = 0u, ls = 0u, lfg = 0u, lsk = 0u, lga = 0u, lha = 0u, ley = 0u;
    for (int tid = 0; tid < total_tiles; ++tid) run_tile(tid, lr, ls, lfg, lsk, lga, lha, ley);
    tot_rays.store(lr); tot_sdf.store(ls); tot_fg.store(lfg);
    tot_skin.store(lsk); tot_gar.store(lga); tot_hair.store(lha); tot_eye.store(ley);
  } else {
    bs::parallel_for_range(0u, static_cast<size_t>(total_tiles), [&](size_t tb, size_t te) {
      uint64_t lr = 0u, ls = 0u, lfg = 0u, lsk = 0u, lga = 0u, lha = 0u, ley = 0u;
      for (size_t tid = tb; tid < te; ++tid) run_tile(static_cast<int>(tid), lr, ls, lfg, lsk, lga, lha, ley);
      tot_rays.fetch_add(lr, std::memory_order_relaxed); tot_sdf.fetch_add(ls, std::memory_order_relaxed);
      tot_fg.fetch_add(lfg, std::memory_order_relaxed); tot_skin.fetch_add(lsk, std::memory_order_relaxed);
      tot_gar.fetch_add(lga, std::memory_order_relaxed); tot_hair.fetch_add(lha, std::memory_order_relaxed);
      tot_eye.fetch_add(ley, std::memory_order_relaxed);
    }, 1u);
  }

  const auto t_trace1 = std::chrono::steady_clock::now();
  PtRenderStats pt_stats{};
  if (!finalize_pathtraced_aovs(aovs, cam, pt_opt, out_rgba, &pt_stats)) return false;

  if (out_stats != nullptr) {
    out_stats->triangle_count = scene.triangle_count(); out_stats->triangles_traced = 0u;  // Guaranteed 0
    out_stats->body_skin_bricks = scene.body_skin_sdf.brick_count();
    out_stats->face_hd_bricks = scene.face_head_hd_sdf.brick_count();
    size_t hf_b = 0u; for (const auto& g : scene.hands_feet_hd_sdf) hf_b += g.brick_count();
    out_stats->hands_feet_hd_bricks = hf_b; out_stats->garment_bricks = scene.garment_sdf.brick_count();
    out_stats->total_active_bricks = scene.total_active_bricks(); out_stats->total_active_voxels = scene.total_active_voxels();
    out_stats->hair_segments = scene.hair_segments.size(); out_stats->eyes_count = scene.eyes.size();
    out_stats->primary_rays = static_cast<uint64_t>(num_px) * static_cast<uint64_t>(spp);
    out_stats->total_rays = tot_rays.load(std::memory_order_relaxed);
    out_stats->total_sdf_evals = tot_sdf.load(std::memory_order_relaxed);
    out_stats->build_ms = scene.build_ms;
    out_stats->trace_ms = std::chrono::duration<double, std::milli>(t_trace1 - t_trace0).count();
    out_stats->denoise_ms = pt_stats.denoise_ms; out_stats->mean_luminance = pt_stats.mean_luminance;
    out_stats->lit_foreground_pixels = static_cast<size_t>(tot_fg.load(std::memory_order_relaxed));
    out_stats->skin_pixels = static_cast<size_t>(tot_skin.load(std::memory_order_relaxed));
    out_stats->garment_pixels = static_cast<size_t>(tot_gar.load(std::memory_order_relaxed));
    out_stats->hair_pixels = static_cast<size_t>(tot_hair.load(std::memory_order_relaxed));
    out_stats->eye_pixels = static_cast<size_t>(tot_eye.load(std::memory_order_relaxed));
    out_stats->non_finite_pixels = pt_stats.non_finite_pixels;
  }
  return true;
}

bool write_implicit_hero_png(const std::string& path, int width, int height, const std::vector<uint8_t>& rgba) {
  if (width <= 0 || height <= 0) return false;
  const size_t stride = static_cast<size_t>(width) * 4u, expected = stride * static_cast<size_t>(height);
  if (rgba.size() < expected) return false;
  const size_t raw_sz = static_cast<size_t>(height) * (stride + 1u);
  std::vector<uint8_t> raw(raw_sz, 0u);
  for (int y = 0; y < height; ++y) {
    uint8_t* dst = raw.data() + static_cast<size_t>(y) * (stride + 1u);
    dst[0] = 0u;
    std::memcpy(dst + 1u, rgba.data() + static_cast<size_t>(y) * stride, stride);
  }
  const size_t n_blocks = (raw_sz + 65534u) / 65535u;
  std::vector<uint8_t> zdat; zdat.reserve(raw_sz + n_blocks * 5u + 16u);
  zdat.insert(zdat.end(), {0x78u, 0x01u});
  for (size_t pos = 0u; pos < raw_sz;) {
    const size_t blk = std::min<size_t>(65535u, raw_sz - pos);
    const uint16_t nb = static_cast<uint16_t>(~static_cast<uint16_t>(blk));
    zdat.insert(zdat.end(), {static_cast<uint8_t>((pos + blk >= raw_sz) ? 0x01u : 0x00u),
                             static_cast<uint8_t>(blk & 255u), static_cast<uint8_t>((blk >> 8u) & 255u),
                             static_cast<uint8_t>(nb & 255u), static_cast<uint8_t>((nb >> 8u) & 255u)});
    const size_t cur_sz = zdat.size(); zdat.resize(cur_sz + blk);
    std::memcpy(zdat.data() + cur_sz, raw.data() + pos, blk); pos += blk;
  }
  uint32_t s1 = 1u, s2 = 0u;
  for (uint8_t b : raw) { s1 = (s1 + b) % 65521u; s2 = (s2 + s1) % 65521u; }
  push_be32_png(zdat, (s2 << 16u) | s1);
  std::vector<uint8_t> png{137u, 80u, 78u, 71u, 13u, 10u, 26u, 10u}, ihdr;
  push_be32_png(ihdr, static_cast<uint32_t>(width)); push_be32_png(ihdr, static_cast<uint32_t>(height));
  ihdr.insert(ihdr.end(), {8u, 6u, 0u, 0u, 0u});
  push_chunk_png(png, "IHDR", ihdr); push_chunk_png(png, "IDAT", zdat); push_chunk_png(png, "IEND", {});
  std::ofstream ofs(path, std::ios::binary);
  if (!ofs) return false;
  ofs.write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
  return static_cast<bool>(ofs);
}

}  // namespace bs::render
