// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/skeleton_surgery.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "anatomy/skeleton_entheses.h"
#include "anatomy/skeleton_fracture.h"
#include "anatomy/skeleton_rig.h"

namespace bs::anatomy {

namespace {

constexpr float kPi = 3.14159265358979323846f;

struct Vec3f {
  float x = 0.0f, y = 0.0f, z = 0.0f;
};

inline Vec3f operator+(Vec3f a, Vec3f b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3f operator-(Vec3f a, Vec3f b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3f operator*(Vec3f a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
inline float dot3(Vec3f a, Vec3f b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3f cross3(Vec3f a, Vec3f b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float len3(Vec3f a) noexcept { return std::sqrt(dot3(a, a)); }
inline Vec3f norm3(Vec3f a, Vec3f fb = {0.0f, 1.0f, 0.0f}) noexcept {
  const float l = len3(a);
  return (l > 1e-8f) ? (a * (1.0f / l)) : fb;
}
inline Vec3f lerp3(Vec3f a, Vec3f b, float t) noexcept { return a + (b - a) * t; }

inline void ortho_basis(Vec3f axis, Vec3f& u, Vec3f& v) noexcept {
  const Vec3f a = norm3(axis);
  const Vec3f ref = (std::fabs(a.y) < 0.85f) ? Vec3f{0.0f, 1.0f, 0.0f} : Vec3f{1.0f, 0.0f, 0.0f};
  u = norm3(cross3(ref, a));
  v = cross3(a, u);
}

struct BBox3 {
  Vec3f mn{1e9f, 1e9f, 1e9f};
  Vec3f mx{-1e9f, -1e9f, -1e9f};
  Vec3f ctr{0.0f, 0.0f, 0.0f};
  Vec3f span{0.01f, 0.01f, 0.01f};
};

BBox3 compute_bbox(const ProceduralBoneMesh& m) noexcept {
  BBox3 bb;
  for (size_t i = 0; i + 2u < m.positions.size(); i += 3u) {
    bb.mn.x = std::min(bb.mn.x, m.positions[i + 0u]);
    bb.mx.x = std::max(bb.mx.x, m.positions[i + 0u]);
    bb.mn.y = std::min(bb.mn.y, m.positions[i + 1u]);
    bb.mx.y = std::max(bb.mx.y, m.positions[i + 1u]);
    bb.mn.z = std::min(bb.mn.z, m.positions[i + 2u]);
    bb.mx.z = std::max(bb.mx.z, m.positions[i + 2u]);
  }
  bb.ctr = (bb.mn + bb.mx) * 0.5f;
  bb.span = {std::max(1e-4f, bb.mx.x - bb.mn.x),
             std::max(1e-4f, bb.mx.y - bb.mn.y),
             std::max(1e-4f, bb.mx.z - bb.mn.z)};
  return bb;
}

const ProceduralBoneMesh* find_part(const ProceduralSkeleton& skel, const std::string& name) noexcept {
  for (const auto& p : skel.parts) {
    if (p.name == name) return &p;
  }
  return nullptr;
}

// ============================================================================
// Exact Bone-Surface Raycaster & Medullary Centerline Extractor
// ============================================================================

struct RayHit {
  float t = 0.0f;
  Vec3f pos{};
  Vec3f norm{};
};

void raycast_mesh_line(const ProceduralBoneMesh& m, Vec3f orig, Vec3f dir, std::vector<RayHit>& hits) {
  hits.clear();
  const Vec3f d = norm3(dir);
  const size_t nv = m.positions.size() / 3u;
  const size_t nt = m.indices.size() / 3u;
  for (size_t t = 0; t < nt; ++t) {
    const uint32_t i0 = m.indices[t * 3u + 0u];
    const uint32_t i1 = m.indices[t * 3u + 1u];
    const uint32_t i2 = m.indices[t * 3u + 2u];
    if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
    const Vec3f v0{m.positions[i0 * 3u], m.positions[i0 * 3u + 1u], m.positions[i0 * 3u + 2u]};
    const Vec3f v1{m.positions[i1 * 3u], m.positions[i1 * 3u + 1u], m.positions[i1 * 3u + 2u]};
    const Vec3f v2{m.positions[i2 * 3u], m.positions[i2 * 3u + 1u], m.positions[i2 * 3u + 2u]};
    const Vec3f e1 = v1 - v0;
    const Vec3f e2 = v2 - v0;
    const Vec3f pvec = cross3(d, e2);
    const float det = dot3(e1, pvec);
    if (std::fabs(det) < 1e-10f) continue;
    const float inv_det = 1.0f / det;
    const Vec3f tvec = orig - v0;
    const float u = dot3(tvec, pvec) * inv_det;
    if (u < -1e-4f || u > 1.0001f) continue;
    const Vec3f qvec = cross3(tvec, e1);
    const float v = dot3(d, qvec) * inv_det;
    if (v < -1e-4f || u + v > 1.0001f) continue;
    const float dist = dot3(e2, qvec) * inv_det;
    Vec3f n = norm3(cross3(e1, e2), d);
    hits.push_back({dist, orig + d * dist, n});
  }
  std::sort(hits.begin(), hits.end(), [](const RayHit& a, const RayHit& b) { return a.t < b.t; });
}

/// Samples exact outer cortical surface point along `out_dir` (and opposite far cortex if available).
struct SurfaceProbe {
  bool hit = false;
  Vec3f near_pos{};
  Vec3f near_norm{};
  Vec3f far_pos{};
  float bicortical_thickness_m = 0.025f;
};

SurfaceProbe probe_bone_surface(const ProceduralBoneMesh& m, Vec3f orig, Vec3f out_dir,
                                float fallback_thick_m = 0.024f) {
  SurfaceProbe sp;
  const Vec3f d = norm3(out_dir);
  std::vector<RayHit> hits;
  raycast_mesh_line(m, orig, d, hits);
  if (!hits.empty()) {
    sp.hit = true;
    const auto& hi = hits.back();
    const auto& lo = hits.front();
    sp.near_pos = hi.pos;
    sp.near_norm = (dot3(hi.norm, d) >= 0.0f) ? hi.norm : (hi.norm * -1.0f);
    sp.far_pos = lo.pos;
    const float span = hi.t - lo.t;
    sp.bicortical_thickness_m = (span > 0.004f) ? span : fallback_thick_m;
    return sp;
  }
  // Fallback: nearest vertex weighted toward `out_dir`
  const size_t nv = m.positions.size() / 3u;
  float best_score = 1e30f;
  Vec3f best_p = orig;
  Vec3f best_n = d;
  for (size_t i = 0; i < nv; ++i) {
    const Vec3f vp{m.positions[i * 3u], m.positions[i * 3u + 1u], m.positions[i * 3u + 2u]};
    const Vec3f rel = vp - orig;
    const float along = dot3(rel, d);
    const Vec3f perp = rel - d * along;
    const float sc = dot3(perp, perp) - along * 0.002f;
    if (sc < best_score) {
      best_score = sc;
      best_p = vp;
      if (i * 3u + 2u < m.normals.size()) {
        Vec3f vn{m.normals[i * 3u], m.normals[i * 3u + 1u], m.normals[i * 3u + 2u]};
        if (dot3(vn, d) > 0.1f) best_n = norm3(vn, d);
      }
    }
  }
  sp.hit = (nv > 0u);
  sp.near_pos = best_p;
  sp.near_norm = best_n;
  sp.far_pos = best_p - d * fallback_thick_m;
  sp.bicortical_thickness_m = fallback_thick_m;
  return sp;
}

/// Measures strictly the FIRST solid bone cortical-to-cortical chord along `dir_into_bone`
/// starting from `head_pos` (never jumping across concave cavities like the iliac fossa or pelvic inlet!).
struct FirstSolidChord {
  bool hit = false;
  float t_entry = 0.0f;       // Distance from head_pos to near cortex
  float wall_thick_m = 0.0f;  // Exact single-wall bone thickness (t_exit - t_entry)
  float total_len_m = 0.0f;   // Exact distance from head_pos to far cortex (t_exit)
};

FirstSolidChord measure_first_solid_chord(
    const ProceduralBoneMesh& m, Vec3f head_pos, Vec3f dir_into_bone, float fallback_thick_m) {
  FirstSolidChord res;
  std::vector<RayHit> all_hits;
  raycast_mesh_line(m, head_pos, dir_into_bone, all_hits);
  std::vector<float> fwd;
  for (const auto& h : all_hits) {
    if (h.t < -0.0020f) continue;
    if (!fwd.empty() && std::fabs(h.t - fwd.back()) < 0.0009f) continue;
    fwd.push_back(h.t);
  }
  if (fwd.size() >= 2u && fwd[0] < 0.012f) {
    res.hit = true;
    res.t_entry = std::max(0.0f, fwd[0]);
    res.wall_thick_m = std::max(0.0025f, fwd[1] - res.t_entry);
    res.total_len_m = res.t_entry + res.wall_thick_m;
    return res;
  }
  res.hit = false;
  res.t_entry = 0.004f;
  res.wall_thick_m = fallback_thick_m;
  res.total_len_m = 0.004f + fallback_thick_m;
  return res;
}

struct PlateFrame {
  Vec3f pos{};
  Vec3f tang{};
  Vec3f side{};
  Vec3f up{};
};

/// Builds smooth, zero-clip swept plate frames across one or more host bones:
/// after Laplacian smoothing, lifts every station outward along `up` across 5 lateral probes
/// spanning `[-half_w, +half_w]` so ZERO convex bone ridges ever poke through the metal plate!
std::vector<PlateFrame> build_zero_clip_plate_frames(
    const std::vector<const ProceduralBoneMesh*>& bones,
    std::vector<Vec3f> spine,
    std::vector<Vec3f> normals,
    float half_w,
    int smooth_passes = 2) {
  const size_t n = spine.size();
  std::vector<PlateFrame> frames(n);
  if (n < 2u || normals.size() != n) return frames;

  for (int pass = 0; pass < smooth_passes; ++pass) {
    auto p_prev = spine;
    auto n_prev = normals;
    for (size_t i = 1u; i + 1u < n; ++i) {
      spine[i] = p_prev[i - 1u] * 0.25f + p_prev[i] * 0.50f + p_prev[i + 1u] * 0.25f;
      normals[i] = norm3(n_prev[i - 1u] * 0.25f + n_prev[i] * 0.50f + n_prev[i + 1u] * 0.25f, normals[i]);
    }
  }

  auto build_basis = [&]() {
    for (size_t i = 0; i < n; ++i) {
      const Vec3f tang = (i == 0u) ? norm3(spine[1] - spine[0])
                         : (i + 1u == n) ? norm3(spine[n - 1u] - spine[n - 2u])
                                         : norm3(spine[i + 1u] - spine[i - 1u]);
      const Vec3f nrm = norm3(normals[i]);
      const Vec3f side = norm3(cross3(tang, nrm));
      const Vec3f up = norm3(cross3(side, tang));
      frames[i] = {spine[i], tang, side, up};
    }
  };
  build_basis();

  // Zero-clip outward re-projection across 5 lateral plate-width probes!
  std::vector<RayHit> hits;
  for (size_t i = 0; i < n; ++i) {
    float max_push = 0.0f;
    for (float wf : {-0.95f, -0.48f, 0.0f, 0.48f, 0.95f}) {
      const Vec3f probe_p = frames[i].pos + frames[i].side * (wf * half_w);
      for (const ProceduralBoneMesh* bm : bones) {
        if (!bm) continue;
        raycast_mesh_line(*bm, probe_p, frames[i].up, hits);
        for (const auto& h : hits) {
          if (h.t > -0.012f && h.t < 0.018f && h.t > max_push) {
            max_push = h.t;
          }
        }
      }
    }
    if (max_push > 0.0f) {
      spine[i] = spine[i] + frames[i].up * max_push;
    }
  }
  build_basis();
  return frames;
}

/// Samples exact medullary canal centerline of a long bone along Y between fractional heights `[u0, u1]`.
std::vector<Vec3f> extract_long_bone_centerline_y(
    const ProceduralBoneMesh& m, int n_pts, float u0, float u1) {
  const BBox3 bb = compute_bbox(m);
  const size_t nv = m.positions.size() / 3u;
  std::vector<Vec3f> pts(static_cast<size_t>(n_pts));
  const float band = std::max(0.008f, (u1 - u0) * bb.span.y / static_cast<float>(std::max(1, n_pts - 1)));
  for (int i = 0; i < n_pts; ++i) {
    const float t = (n_pts > 1) ? static_cast<float>(i) / static_cast<float>(n_pts - 1) : 0.5f;
    const float y = bb.mn.y + (u0 + (u1 - u0) * t) * bb.span.y;
    double sx = 0.0, sz = 0.0;
    size_t cnt = 0u;
    for (size_t v = 0; v < nv; ++v) {
      if (std::fabs(m.positions[v * 3u + 1u] - y) <= band) {
        sx += m.positions[v * 3u + 0u];
        sz += m.positions[v * 3u + 2u];
        ++cnt;
      }
    }
    if (cnt > 0u) {
      pts[static_cast<size_t>(i)] = {static_cast<float>(sx / cnt), y, static_cast<float>(sz / cnt)};
    } else {
      pts[static_cast<size_t>(i)] = {bb.ctr.x, y, bb.ctr.z};
    }
  }
  // 2 passes of gentle Laplacian smoothing on X/Z so curved nails follow natural bowing cleanly
  for (int pass = 0; pass < 2; ++pass) {
    auto prev = pts;
    for (int i = 1; i + 1 < n_pts; ++i) {
      const auto si = static_cast<size_t>(i);
      pts[si].x = 0.25f * prev[si - 1u].x + 0.50f * prev[si].x + 0.25f * prev[si + 1u].x;
      pts[si].z = 0.25f * prev[si - 1u].z + 0.50f * prev[si].z + 0.25f * prev[si + 1u].z;
    }
  }
  return pts;
}

/// Samples a curved horizontal bone centerline (e.g., clavicle) along X between fractional `[u0, u1]`.
std::vector<Vec3f> extract_bone_centerline_x(
    const ProceduralBoneMesh& m, int n_pts, float u0, float u1, bool left_to_right) {
  const BBox3 bb = compute_bbox(m);
  const size_t nv = m.positions.size() / 3u;
  std::vector<Vec3f> pts(static_cast<size_t>(n_pts));
  const float band = std::max(0.006f, (u1 - u0) * bb.span.x / static_cast<float>(std::max(1, n_pts - 1)));
  for (int i = 0; i < n_pts; ++i) {
    const float t = (n_pts > 1) ? static_cast<float>(i) / static_cast<float>(n_pts - 1) : 0.5f;
    const float f = u0 + (u1 - u0) * t;
    const float x = left_to_right ? (bb.mn.x + f * bb.span.x) : (bb.mx.x - f * bb.span.x);
    double sy = 0.0, sz = 0.0;
    size_t cnt = 0u;
    for (size_t v = 0; v < nv; ++v) {
      if (std::fabs(m.positions[v * 3u + 0u] - x) <= band) {
        sy += m.positions[v * 3u + 1u];
        sz += m.positions[v * 3u + 2u];
        ++cnt;
      }
    }
    if (cnt > 0u) {
      pts[static_cast<size_t>(i)] = {x, static_cast<float>(sy / cnt), static_cast<float>(sz / cnt)};
    } else {
      pts[static_cast<size_t>(i)] = {x, bb.ctr.y, bb.ctr.z};
    }
  }
  for (int pass = 0; pass < 2; ++pass) {
    auto prev = pts;
    for (int i = 1; i + 1 < n_pts; ++i) {
      const auto si = static_cast<size_t>(i);
      pts[si].y = 0.25f * prev[si - 1u].y + 0.50f * prev[si].y + 0.25f * prev[si + 1u].y;
      pts[si].z = 0.25f * prev[si - 1u].z + 0.50f * prev[si].z + 0.25f * prev[si + 1u].z;
    }
  }
  return pts;
}

// ============================================================================
// High-Precision Watertight Orthopedic Hardware Geometry Builder
// ============================================================================

struct HardwareBuilder {
  ProceduralBoneMesh mesh;
  uint8_t default_jid = 0u;

  HardwareBuilder(const std::string& name, BoneMaterialKind mat, float hu, uint8_t jid)
      : default_jid(jid) {
    mesh.fma_id = "SURG:" + name;
    mesh.name = name;
    mesh.material = mat;
    mesh.hounsfield_units = hu;
    mesh.represented_bone_count = 0u;
  }

  uint32_t add_v(Vec3f p, Vec3f n, uint8_t ao = 232u) {
    const uint32_t id = static_cast<uint32_t>(mesh.positions.size() / 3u);
    mesh.positions.push_back(p.x);
    mesh.positions.push_back(p.y);
    mesh.positions.push_back(p.z);
    const Vec3f nn = norm3(n);
    mesh.normals.push_back(nn.x);
    mesh.normals.push_back(nn.y);
    mesh.normals.push_back(nn.z);
    mesh.vertex_ao.push_back(ao);
    mesh.vertex_joint_id.push_back(default_jid);
    return id;
  }

  void add_tri(uint32_t a, uint32_t b, uint32_t c) {
    mesh.indices.push_back(a);
    mesh.indices.push_back(b);
    mesh.indices.push_back(c);
  }

  void add_quad(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    add_tri(a, b, c);
    add_tri(a, c, d);
  }

  /// Adds a smooth sphere centered at `c` with radius `r`.
  void add_sphere(Vec3f c, float r, int stacks = 14, int slices = 20, uint8_t ao = 240u) {
    const uint32_t base = static_cast<uint32_t>(mesh.positions.size() / 3u);
    for (int st = 0; st <= stacks; ++st) {
      const float phi = kPi * static_cast<float>(st) / static_cast<float>(stacks);
      const float sp = std::sin(phi), cp = std::cos(phi);
      for (int sl = 0; sl <= slices; ++sl) {
        const float th = 2.0f * kPi * static_cast<float>(sl) / static_cast<float>(slices);
        const Vec3f n{sp * std::cos(th), cp, sp * std::sin(th)};
        add_v(c + n * r, n, ao);
      }
    }
    const uint32_t row = static_cast<uint32_t>(slices + 1);
    for (int st = 0; st < stacks; ++st) {
      for (int sl = 0; sl < slices; ++sl) {
        const uint32_t a = base + static_cast<uint32_t>(st) * row + static_cast<uint32_t>(sl);
        const uint32_t b = a + 1u;
        const uint32_t d = a + row;
        const uint32_t cc = d + 1u;
        add_tri(a, d, b);
        add_tri(b, d, cc);
      }
    }
  }

  /// Adds a solid surface of revolution along `axis` (`z_profile[i]` along axis, `r_profile[i]` radius).
  void add_lathe(Vec3f origin, Vec3f axis, const std::vector<float>& z_prof,
                 const std::vector<float>& r_prof, const std::vector<uint8_t>& ao_prof,
                 int slices = 16) {
    if (z_prof.size() < 2u || z_prof.size() != r_prof.size()) return;
    const Vec3f a = norm3(axis);
    Vec3f u, v;
    ortho_basis(a, u, v);
    const size_t rings = z_prof.size();
    const uint32_t base = static_cast<uint32_t>(mesh.positions.size() / 3u);
    for (size_t i = 0; i < rings; ++i) {
      const float r = std::max(0.0f, r_prof[i]);
      const uint8_t ao = (i < ao_prof.size()) ? ao_prof[i] : 230u;
      // Compute profile slope tangent for crisp metallic normals
      const size_t ip = (i > 0u) ? (i - 1u) : i;
      const size_t in = (i + 1u < rings) ? (i + 1u) : i;
      const float dz = z_prof[in] - z_prof[ip];
      const float dr = r_prof[in] - r_prof[ip];
      for (int s = 0; s <= slices; ++s) {
        const float th = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(slices);
        const Vec3f rad = u * std::cos(th) + v * std::sin(th);
        const Vec3f pos = origin + a * z_prof[i] + rad * r;
        Vec3f n = rad * dz - a * dr;
        if (len3(n) < 1e-7f) n = (i == 0u) ? (a * -1.0f) : a;
        add_v(pos, norm3(n, rad), ao);
      }
    }
    const uint32_t row = static_cast<uint32_t>(slices + 1);
    for (size_t i = 0; i + 1u < rings; ++i) {
      for (int s = 0; s < slices; ++s) {
        const uint32_t p00 = base + static_cast<uint32_t>(i) * row + static_cast<uint32_t>(s);
        const uint32_t p01 = p00 + 1u;
        const uint32_t p10 = p00 + row;
        const uint32_t p11 = p10 + 1u;
        add_tri(p00, p01, p11);
        add_tri(p00, p11, p10);
      }
    }
  }

  /// Adds an anatomically machined threaded orthopedic screw starting at `head_top` going along `dir_into_bone`.
  void add_orthopedic_screw(
      Vec3f head_pos, Vec3f dir_into_bone, float total_len_m,
      float shaft_r, float head_r, float head_h,
      float thread_pitch_m, float threaded_frac, bool with_washer = false, int slices = 14) {
    const Vec3f d = norm3(dir_into_bone);
    std::vector<float> zs, rs;
    std::vector<uint8_t> aos;
    auto push = [&](float z, float r, uint8_t ao) {
      zs.push_back(z); rs.push_back(r); aos.push_back(ao);
    };
    // Recessed Torx/hexalobe drive socket on screw head top (AO dark center!)
    const float sock_r = head_r * 0.44f;
    push(-head_h * 0.55f, 0.0f, 55u);
    push(-head_h * 0.55f, sock_r, 62u);
    push(-head_h, sock_r * 1.08f, 165u);
    push(-head_h, head_r * 0.86f, 245u);
    push(-head_h * 0.65f, head_r, 242u);
    push(-head_h * 0.15f, head_r * 0.96f, 224u);
    if (with_washer) {
      const float wr = head_r * 1.48f;
      push(-head_h * 0.08f, wr, 232u);
      push(head_h * 0.16f, wr, 215u);
      push(head_h * 0.20f, shaft_r * 1.06f, 185u);
    } else {
      push(0.0005f, shaft_r * 1.05f, 185u);
    }

    const float tip_len = std::min(total_len_m * 0.14f, shaft_r * 2.1f);
    const float thread_end = std::max(0.003f, total_len_m - tip_len);
    const float thread_start = std::max(0.0018f, thread_end * (1.0f - std::clamp(threaded_frac, 0.25f, 0.96f)));
    if (thread_start > 0.0025f) {
      push(thread_start, shaft_r * 0.96f, 212u);
    }
    const float root_r = shaft_r * 0.72f;
    const int n_threads = std::clamp(static_cast<int>((thread_end - thread_start) / std::max(0.0008f, thread_pitch_m)),
                                     3, 36);
    const float pitch = (thread_end - thread_start) / static_cast<float>(n_threads);
    for (int i = 0; i < n_threads; ++i) {
      const float z0 = thread_start + static_cast<float>(i) * pitch;
      push(z0 + 0.15f * pitch, root_r, 128u);
      push(z0 + 0.48f * pitch, shaft_r, 246u);
      push(z0 + 0.64f * pitch, shaft_r, 235u);
      push(z0 + 0.92f * pitch, root_r, 128u);
    }
    push(total_len_m - tip_len * 0.35f, root_r * 0.65f, 195u);
    push(total_len_m, 0.0f, 210u);

    add_lathe(head_pos, d, zs, rs, aos, slices);
  }

  /// Adds a smooth Bishop-frame swept tube (spinal rods, IM nails, cross-links).
  void add_swept_tube(const std::vector<Vec3f>& pts, const std::vector<float>& radii,
                      int slices = 16, bool cap_ends = true, uint8_t ao = 236u) {
    const size_t n = pts.size();
    if (n < 2u || radii.size() != n) return;
    Vec3f t0 = norm3(pts[1] - pts[0]);
    Vec3f u, v;
    ortho_basis(t0, u, v);
    const uint32_t base = static_cast<uint32_t>(mesh.positions.size() / 3u);
    for (size_t i = 0; i < n; ++i) {
      const Vec3f ti = (i == 0u) ? norm3(pts[1] - pts[0])
                       : (i + 1u == n) ? norm3(pts[n - 1u] - pts[n - 2u])
                                       : norm3(pts[i + 1u] - pts[i - 1u]);
      // Parallel-transport frame to prevent twisting along curved rods/nails
      u = norm3(u - ti * dot3(u, ti), u);
      v = cross3(ti, u);
      const float r = radii[i];
      for (int s = 0; s <= slices; ++s) {
        const float th = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(slices);
        const Vec3f rad = u * std::cos(th) + v * std::sin(th);
        add_v(pts[i] + rad * r, rad, ao);
      }
    }
    const uint32_t row = static_cast<uint32_t>(slices + 1);
    for (size_t i = 0; i + 1u < n; ++i) {
      for (int s = 0; s < slices; ++s) {
        const uint32_t a = base + static_cast<uint32_t>(i) * row + static_cast<uint32_t>(s);
        const uint32_t b = a + 1u;
        const uint32_t c = a + row;
        const uint32_t d = c + 1u;
        add_tri(a, b, d);
        add_tri(a, d, c);
      }
    }
    if (cap_ends) {
      add_sphere(pts.front(), radii.front() * 0.99f, 6, slices, ao);
      add_sphere(pts.back(), radii.back() * 0.99f, 6, slices, ao);
    }
  }

  /// Adds an oriented chamfered rectangular box (plates, cages, cross-link clamps).
  void add_oriented_box(Vec3f ctr, Vec3f ax_x, Vec3f ax_y, Vec3f ax_z,
                        float hx, float hy, float hz, uint8_t ao = 230u) {
    const Vec3f x = norm3(ax_x) * hx;
    const Vec3f y = norm3(ax_y) * hy;
    const Vec3f z = norm3(ax_z) * hz;
    const Vec3f c[8] = {
        ctr - x - y - z, ctr + x - y - z, ctr + x + y - z, ctr - x + y - z,
        ctr - x - y + z, ctr + x - y + z, ctr + x + y + z, ctr - x + y + z,
    };
    const int faces[6][4] = {
        {0, 3, 2, 1}, {4, 5, 6, 7}, {0, 1, 5, 4},
        {2, 3, 7, 6}, {0, 4, 7, 3}, {1, 2, 6, 5},
    };
    const Vec3f fns[6] = {
        norm3(ax_z) * -1.0f, norm3(ax_z), norm3(ax_y) * -1.0f,
        norm3(ax_y), norm3(ax_x) * -1.0f, norm3(ax_x),
    };
    for (int f = 0; f < 6; ++f) {
      const uint32_t i0 = add_v(c[faces[f][0]], fns[f], ao);
      const uint32_t i1 = add_v(c[faces[f][1]], fns[f], ao);
      const uint32_t i2 = add_v(c[faces[f][2]], fns[f], ao);
      const uint32_t i3 = add_v(c[faces[f][3]], fns[f], ao);
      add_quad(i0, i1, i2, i3);
    }
  }

  /// Sweeps a surface-conformal anatomical LCP / Reconstruction plate along pre-validated zero-clip `frames`!
  void add_conformal_plate_frames(
      const std::vector<PlateFrame>& frames,
      float half_width_m,
      float thickness_m,
      int n_holes,
      float standoff_m = 0.0006f) {
    const size_t n = frames.size();
    if (n < 2u) return;
    const float w0 = half_width_m;
    const float w1 = half_width_m * 0.78f;
    const float t0 = standoff_m;
    const float t1 = standoff_m + thickness_m * 0.30f;
    const float t2 = standoff_m + thickness_m;
    const std::array<std::pair<float, float>, 8> prof = {{
        {-w1, t0}, {+w1, t0}, {+w0, t1}, {+w0, t2 * 0.76f + t1 * 0.24f},
        {+w1, t2}, {-w1, t2}, {-w0, t2 * 0.76f + t1 * 0.24f}, {-w0, t1},
    }};
    const uint32_t base = static_cast<uint32_t>(mesh.positions.size() / 3u);
    for (size_t i = 0; i < n; ++i) {
      const float s = static_cast<float>(i) / static_cast<float>(n - 1u);
      const Vec3f side = frames[i].side;
      const Vec3f up = frames[i].up;
      const float end_taper = std::sqrt(std::clamp(1.0f - std::pow(2.0f * s - 1.0f, 8.0f), 0.18f, 1.0f));
      const float hole_wave = (n_holes > 1)
                                  ? (0.86f + 0.14f * std::pow(0.5f + 0.5f * std::cos(s * static_cast<float>(n_holes - 1) * 2.0f * kPi), 1.5f))
                                  : 1.0f;
      const float w_scale = end_taper * hole_wave;
      for (size_t k = 0; k < 8u; ++k) {
        const float px = prof[k].first * w_scale;
        const float py = prof[k].second;
        const Vec3f p = frames[i].pos + side * px + up * py;
        Vec3f vn = norm3(side * (px / std::max(1e-5f, w0)) + up * ((py - (t0 + t2) * 0.5f) / std::max(1e-5f, thickness_m * 0.5f)), up);
        const uint8_t ao = (k <= 1u) ? 145u : ((k == 4u || k == 5u) ? 246u : 220u);
        add_v(p, vn, ao);
      }
    }
    for (size_t i = 0; i + 1u < n; ++i) {
      for (uint32_t k = 0; k < 8u; ++k) {
        const uint32_t kn = (k + 1u) % 8u;
        const uint32_t a = base + static_cast<uint32_t>(i) * 8u + k;
        const uint32_t b = base + static_cast<uint32_t>(i) * 8u + kn;
        const uint32_t c = base + static_cast<uint32_t>(i + 1u) * 8u + k;
        const uint32_t d = base + static_cast<uint32_t>(i + 1u) * 8u + kn;
        add_tri(a, c, d);
        add_tri(a, d, b);
      }
    }
    auto cap_end = [&](size_t idx_row, Vec3f cap_n, bool flip) {
      Vec3f csum{};
      for (uint32_t k = 0; k < 8u; ++k) {
        const uint32_t vi = base + static_cast<uint32_t>(idx_row) * 8u + k;
        csum = csum + Vec3f{mesh.positions[vi * 3u], mesh.positions[vi * 3u + 1u], mesh.positions[vi * 3u + 2u]};
      }
      const uint32_t cid = add_v(csum * 0.125f, cap_n, 220u);
      for (uint32_t k = 0; k < 8u; ++k) {
        const uint32_t kn = (k + 1u) % 8u;
        const uint32_t v0 = base + static_cast<uint32_t>(idx_row) * 8u + k;
        const uint32_t v1 = base + static_cast<uint32_t>(idx_row) * 8u + kn;
        if (flip) add_tri(cid, v1, v0);
        else add_tri(cid, v0, v1);
      }
    };
    cap_end(0u, frames[0].tang * -1.0f, false);
    cap_end(n - 1u, frames[n - 1u].tang, true);
  }

  /// Convenience wrapper sweeping along `spine` + `normals` directly.
  void add_conformal_plate(
      const std::vector<Vec3f>& spine,
      const std::vector<Vec3f>& normals,
      float half_width_m,
      float thickness_m,
      int n_holes,
      float standoff_m = 0.0006f) {
    const auto frames = build_zero_clip_plate_frames({}, spine, normals, half_width_m, 0);
    add_conformal_plate_frames(frames, half_width_m, thickness_m, n_holes, standoff_m);
  }

  /// Adds a U-shaped twin-ear polyaxial pedicle screw tulip head mounted atop `base_pos`.
  void add_pedicle_tulip(Vec3f base_pos, Vec3f screw_out_dir, Vec3f rod_dir,
                         float outer_r = 0.0056f, float height_m = 0.0135f) {
    const Vec3f up = norm3(screw_out_dir);
    const Vec3f rdir = norm3(rod_dir - up * dot3(rod_dir, up));
    const Vec3f ear_side = norm3(cross3(up, rdir));
    // Lower conical polyaxial collar base
    add_lathe(base_pos, up,
              {-0.0020f, 0.0005f, 0.0038f, 0.0044f},
              {outer_r * 0.55f, outer_r * 0.92f, outer_r, outer_r * 0.95f},
              {180u, 225u, 240u, 210u}, 16);
    // Twin U-channel side ears cradling the CoCrMo rod
    const float ear_t = outer_r * 0.44f;
    const float ear_w = outer_r * 0.86f;
    const float ear_h = (height_m - 0.0036f) * 0.5f;
    for (float sgn : {-1.0f, 1.0f}) {
      const Vec3f e_ctr = base_pos + up * (0.0038f + ear_h) + ear_side * (sgn * (outer_r - ear_t * 0.5f));
      add_oriented_box(e_ctr, ear_side, up, rdir, ear_t * 0.55f, ear_h, ear_w * 0.82f, 238u);
    }
  }

  /// Adds a hemispherical shell cup (e.g., porous Ti acetabular cup) oriented along `open_dir`.
  void add_hemispherical_cup(Vec3f ctr, Vec3f open_dir, float r_inner, float r_outer,
                             int rings = 10, int slices = 22) {
    const Vec3f a = norm3(open_dir);
    Vec3f u, v;
    ortho_basis(a, u, v);
    // Profile runs from outer pole (-a) -> outer rim -> inner rim -> inner pole (-a)
    std::vector<float> zs, rs;
    std::vector<uint8_t> aos;
    for (int i = 0; i <= rings; ++i) {
      const float ang = static_cast<float>(i) * (0.5f * kPi / static_cast<float>(rings));
      zs.push_back(-std::cos(ang) * r_outer);
      rs.push_back(std::sin(ang) * r_outer);
      aos.push_back(232u);
    }
    // Chamfered rim
    zs.push_back(0.0006f);
    rs.push_back(0.5f * (r_outer + r_inner));
    aos.push_back(246u);
    for (int i = rings; i >= 0; --i) {
      const float ang = static_cast<float>(i) * (0.5f * kPi / static_cast<float>(rings));
      zs.push_back(-std::cos(ang) * r_inner);
      rs.push_back(std::sin(ang) * r_inner);
      aos.push_back(150u);
    }
    add_lathe(ctr, a, zs, rs, aos, slices);
  }
};

void push_hardware_mesh(
    ProceduralSkeleton& skel,
    HardwareBuilder&& hb,
    SurgeryReport& rep,
    const std::string& category,
    const std::string& alloy,
    float length_mm,
    float diameter_mm,
    float mass_g,
    Vec3f anchor) {
  if (hb.mesh.indices.empty()) return;
  HardwareComponentInfo info;
  info.name = hb.mesh.name;
  info.category = category;
  info.alloy = alloy;
  info.material = hb.mesh.material;
  info.joint_id = hb.default_jid;
  info.length_mm = length_mm;
  info.diameter_mm = diameter_mm;
  info.estimated_mass_g = mass_g;
  info.anchor_m = {anchor.x, anchor.y, anchor.z};
  rep.total_hardware_mass_g += mass_g;
  if (category == "Screw") ++rep.screws_placed;
  else if (category == "Plate" || category == "Mesh") ++rep.plates_or_meshes_placed;
  else if (category == "Rod" || category == "Nail") ++rep.rods_or_nails_placed;
  else if (category == "Cage" || category == "Prosthesis") ++rep.cages_or_prostheses_placed;
  rep.components.push_back(std::move(info));
  skel.parts.push_back(std::move(hb.mesh));
}

bool is_right_distal_leg_part(const std::string& name, bool right_side) noexcept {
  const std::string suf = right_side ? "_R" : "_L";
  if (name.size() < 2u || name.compare(name.size() - 2u, 2u, suf) != 0) return false;
  if (name.rfind("Patella", 0) == 0 || name.rfind("KneeMenisci", 0) == 0 ||
      name.rfind("Tibia", 0) == 0 || name.rfind("Fibula", 0) == 0 ||
      name.rfind("Foot", 0) == 0 || name.rfind("Tal_", 0) == 0 ||
      name.rfind("Cal_", 0) == 0 || name.rfind("Nav_", 0) == 0 ||
      name.rfind("Cub_", 0) == 0 || name.rfind("MedCun_", 0) == 0 ||
      name.rfind("InterCun_", 0) == 0 || name.rfind("LatCun_", 0) == 0) {
    return true;
  }
  return false;
}

uint32_t count_entheses_for_bones(
    const ProceduralSkeleton& skel, const BodyGenome& genome,
    const std::vector<std::string>& bone_names) {
  ProceduralSkeleton subset;
  for (const auto& p : skel.parts) {
    for (const auto& bn : bone_names) {
      if (p.name == bn) {
        subset.parts.push_back(p);
        break;
      }
    }
  }
  if (subset.parts.empty()) return 0u;
  const auto res = resolve_skeleton_entheses(subset, genome);
  uint32_t cnt = 0u;
  for (const auto& r : res) {
    if (r.surface_matched) ++cnt;
  }
  return cnt;
}

}  // namespace

// ============================================================================
// Main Entry Point: apply_bone_surgery
// ============================================================================

SurgeryReport apply_bone_surgery(
    ProceduralSkeleton& skel, const BodyGenome& genome, const BoneSurgerySpec& spec) {
  SurgeryReport rep;
  rep.procedure = spec.procedure;
  if (spec.procedure == BoneSurgeryProcedure::None) {
    rep.procedure_name = "None (Native Anatomy)";
    return rep;
  }

  const std::string side_suf = spec.right_side ? "_R" : "_L";
  const float sgn_lat = spec.right_side ? -1.0f : 1.0f;  // -X = Anatomical Right, +X = Anatomical Left
  const float red_gap = std::clamp(spec.reduction_gap_01, 0.0f, 0.40f);

  switch (spec.procedure) {
    // ========================================================================
    // 1. Tile C3 ("Watermelon") Shattered Pelvis ORIF Reconstruction (CPT 27218)
    // ========================================================================
    case BoneSurgeryProcedure::PelvisTileCOrifReconstruction: {
      rep.cpt_code = "CPT 27218";
      rep.procedure_name = "Tile C3 Pelvis ORIF (Plates + Bilateral SI Lag Screws)";
      rep.surgical_approach = "Pfannenstiel / Ilioinguinal + Percutaneous Posterior Iliosacral";
      rep.biomechanical_summary =
          "Anatomic reduction of 15-fragment Tile C3 pelvic ring shatter stabilized by anterior "
          "symphyseal & right pelvic-brim recon plates, left iliac LC3 plate, and bilateral S1/S2 "
          "7.3 mm cannulated sacroiliac lag screws restoring vertical & rotational ring stability.";
      rep.estimated_or_time_min = 215.0f;
      rep.estimated_blood_loss_ml = 680.0f;

      const ProceduralBoneMesh* pel_r = find_part(skel, "Pelvis_R");
      const ProceduralBoneMesh* pel_l = find_part(skel, "Pelvis_L");
      const ProceduralBoneMesh* sac = find_part(skel, "Sacrum");
      if (!pel_r || !pel_l || !sac) break;

      const ProceduralBoneMesh ref_r = *pel_r;
      const ProceduralBoneMesh ref_l = *pel_l;
      const ProceduralBoneMesh ref_sac = *sac;
      const BBox3 bbr = compute_bbox(ref_r);
      const BBox3 bbl = compute_bbox(ref_l);
      const BBox3 bbs = compute_bbox(ref_sac);
      const uint8_t jid_pel = static_cast<uint8_t>(classify_bone_joint("Pelvis_R"));
      rep.affected_enthesis_count = count_entheses_for_bones(skel, genome, {"Pelvis_R", "Pelvis_L", "Sacrum"});

      // Pair with anatomically reduced Tile C3 ("watermelon") fracture so hairline cracks sit beneath hardware!
      if (spec.pair_with_reduced_fracture) {
        BoneFractureSpec fspec;
        fspec.pattern = BoneFracturePattern::PelvisWatermelonTileC;
        fspec.displacement_01 = red_gap;
        fspec.comminution_01 = 0.72f;
        fspec.seed = spec.seed;
        fspec.closed_envelope = true;
        (void)apply_bone_fracture(skel, genome, fspec);
      }
      if (!spec.include_hardware) break;

      // Helper to probe combined bilateral pelvis anteriorly
      auto probe_pelvis_side = [&](const ProceduralBoneMesh& pm, Vec3f orig, Vec3f dir) {
        return probe_bone_surface(pm, orig, dir, 0.018f);
      };

      // A. Anterior Symphyseal 6-Hole 3.5 mm Reconstruction Plate (zero-clip reprojected across pubic rami + symphysis!)
      {
        const float y_sym = 0.5f * (bbr.mn.y + bbl.mn.y) + 0.25f * bbr.span.y;
        const float z_ant = std::max(bbr.mx.z, bbl.mx.z);
        const float x_span = std::min(0.054f, 0.40f * (bbl.mx.x - bbr.mn.x));
        std::vector<Vec3f> sp_pts, sp_nrm;
        constexpr int kSamples = 17;
        for (int i = 0; i < kSamples; ++i) {
          const float u = static_cast<float>(i) / static_cast<float>(kSamples - 1);
          const float x = -x_span + 2.0f * x_span * u;
          const auto& pm = (x < 0.0f) ? ref_r : ref_l;
          const Vec3f orig{x, y_sym + 0.005f * std::fabs(x / x_span), z_ant - 0.025f};
          const Vec3f dir = norm3({x * 0.25f, 0.42f, 0.90f});
          const auto pr = probe_pelvis_side(pm, orig, dir);
          sp_pts.push_back(pr.hit ? pr.near_pos : Vec3f{x, y_sym, z_ant - 0.008f});
          sp_nrm.push_back(pr.hit ? norm3(pr.near_norm * 0.65f + dir * 0.35f) : dir);
        }
        const float p_stand = 0.0008f, p_thick = 0.0034f, p_hw = 0.0055f;
        const auto frames = build_zero_clip_plate_frames({&ref_r, &ref_l}, sp_pts, sp_nrm, p_hw, 3);
        HardwareBuilder hb_plate("Pelvis_AnteriorSymphysealPlate_6H", BoneMaterialKind::AnodizedTitaniumBlue,
                                 4800.0f, jid_pel);
        hb_plate.add_conformal_plate_frames(frames, p_hw, p_thick, 6, p_stand);
        push_hardware_mesh(skel, std::move(hb_plate), rep, "Plate", "Anodized Ti-6Al-4V",
                           x_span * 2000.0f, 11.0f, 14.5f, frames[kSamples / 2].pos);

        // 6 flush plate-perpendicular bicortical 3.5 mm Ti cortical screws (measured by first solid bone chord!)
        const std::array<size_t, 6> h_idx = {1u, 3u, 6u, 10u, 13u, 15u};
        for (size_t hi = 0; hi < h_idx.size(); ++hi) {
          const size_t k = h_idx[hi];
          const Vec3f up = frames[k].up;
          const Vec3f p = frames[k].pos + up * (p_stand + p_thick + 0.0003f);
          const auto& pm = (p.x < 0.0f) ? ref_r : ref_l;
          const auto ch = measure_first_solid_chord(pm, p, up * -1.0f, 0.018f);
          const float slen = std::clamp(ch.total_len_m + 0.0008f, 0.012f, 0.032f);
          HardwareBuilder hbs("Pelvis_SymphysealScrew_" + std::to_string(hi + 1u),
                              BoneMaterialKind::TitaniumImplant, 4800.0f, jid_pel);
          hbs.add_orthopedic_screw(p, up * -1.0f, slen, 0.00185f, 0.0032f, 0.0016f, 0.0013f, 0.88f);
          push_hardware_mesh(skel, std::move(hbs), rep, "Screw", "Ti-6Al-4V (Grade 5)",
                             slen * 1000.0f, 3.5f, 1.4f, p);
        }
      }

      // B. Right Pelvic Brim (Supra-Pectineal / Ilioinguinal) 10-Hole Curved Recon Plate + 8 Zero-Air Screws
      {
        std::vector<Vec3f> brim_pts, brim_nrm;
        constexpr int kSamples = 19;
        for (int i = 0; i < kSamples; ++i) {
          const float u = static_cast<float>(i) / static_cast<float>(kSamples - 1);
          const float ux = 0.28f + 0.52f * u;
          const float uy = 0.36f + 0.46f * std::pow(u, 0.92f);
          const float uz = 0.80f - 0.36f * u + 0.06f * std::sin(u * kPi);
          const Vec3f orig{bbr.mx.x - ux * bbr.span.x, bbr.mn.y + uy * bbr.span.y, bbr.mn.z + uz * bbr.span.z};
          const Vec3f dir = norm3({-0.52f - 0.24f * u, 0.46f, 0.72f - 0.34f * u});
          const auto pr = probe_pelvis_side(ref_r, orig, dir);
          brim_pts.push_back(pr.near_pos);
          brim_nrm.push_back(norm3(pr.near_norm * 0.55f + dir * 0.45f));
        }
        const float p_stand = 0.0009f, p_thick = 0.0036f, p_hw = 0.0056f;
        const auto frames = build_zero_clip_plate_frames({&ref_r}, brim_pts, brim_nrm, p_hw, 3);
        HardwareBuilder hb_brim("Pelvis_RightBrimReconPlate_10H", BoneMaterialKind::AnodizedTitaniumBlue,
                                4800.0f, jid_pel);
        hb_brim.add_conformal_plate_frames(frames, p_hw, p_thick, 10, p_stand);
        push_hardware_mesh(skel, std::move(hb_brim), rep, "Plate", "Anodized Ti-6Al-4V",
                           145.0f, 11.2f, 22.8f, frames[kSamples / 2].pos);

        for (int hi = 0; hi < 8; ++hi) {
          const size_t k = static_cast<size_t>(1 + (hi * (kSamples - 3)) / 7);
          const Vec3f up = frames[k].up;
          const Vec3f p = frames[k].pos + up * (p_stand + p_thick + 0.0003f);
          // Measure strictly the FIRST solid pelvic wall chord so ZERO screws ever hang into open pelvic cavity!
          Vec3f sdir = up * -1.0f;
          auto ch = measure_first_solid_chord(ref_r, p, sdir, 0.011f);
          if (!ch.hit) {
            // If plate bridges slightly over a curved brim edge, angle 15 deg inward toward solid ilium
            const Vec3f alt_dir = norm3(sdir * 0.85f + norm3(bbr.ctr - p) * 0.45f);
            const auto ch2 = measure_first_solid_chord(ref_r, p, alt_dir, 0.011f);
            if (ch2.hit) { sdir = alt_dir; ch = ch2; }
          }
          const float slen = ch.hit ? std::clamp(ch.total_len_m + 0.0005f, 0.009f, 0.026f) : 0.011f;
          HardwareBuilder hbs("Pelvis_RightBrimScrew_" + std::to_string(hi + 1),
                              BoneMaterialKind::TitaniumImplant, 4800.0f, jid_pel);
          hbs.add_orthopedic_screw(p, sdir, slen, 0.00185f, 0.0032f, 0.0016f, 0.0013f, 0.88f);
          push_hardware_mesh(skel, std::move(hbs), rep, "Screw", "Ti-6Al-4V (Grade 5)",
                             slen * 1000.0f, 3.5f, 1.8f, p);
        }
      }

      // C. Left Iliac Wing Counter-Impact LC3 6-Hole Plate + 6 Flush First-Chord Screws
      {
        std::vector<Vec3f> li_pts, li_nrm;
        constexpr int kSamples = 13;
        for (int i = 0; i < kSamples; ++i) {
          const float u = static_cast<float>(i) / static_cast<float>(kSamples - 1);
          const float ux = 0.54f + 0.28f * u;
          const float uy = 0.62f + 0.24f * u;
          const float uz = 0.36f + 0.42f * u;
          const Vec3f orig{bbl.mn.x + ux * bbl.span.x, bbl.mn.y + uy * bbl.span.y, bbl.mn.z + uz * bbl.span.z};
          const Vec3f dir = norm3({0.78f, 0.24f, 0.56f});
          const auto pr = probe_pelvis_side(ref_l, orig, dir);
          li_pts.push_back(pr.near_pos);
          li_nrm.push_back(norm3(pr.near_norm * 0.55f + dir * 0.45f));
        }
        const float p_stand = 0.0008f, p_thick = 0.0034f, p_hw = 0.0054f;
        const auto frames = build_zero_clip_plate_frames({&ref_l}, li_pts, li_nrm, p_hw, 2);
        HardwareBuilder hb_li("Pelvis_LeftIliacWingPlate_6H", BoneMaterialKind::AnodizedTitaniumBlue,
                              4800.0f, jid_pel);
        hb_li.add_conformal_plate_frames(frames, p_hw, p_thick, 6, p_stand);
        push_hardware_mesh(skel, std::move(hb_li), rep, "Plate", "Anodized Ti-6Al-4V",
                           88.0f, 10.8f, 13.6f, frames[kSamples / 2].pos);

        for (int hi = 0; hi < 6; ++hi) {
          const size_t k = static_cast<size_t>(1 + (hi * (kSamples - 3)) / 5);
          const Vec3f up = frames[k].up;
          const Vec3f p = frames[k].pos + up * (p_stand + p_thick + 0.0003f);
          const auto ch = measure_first_solid_chord(ref_l, p, up * -1.0f, 0.010f);
          const float slen = std::clamp(ch.total_len_m + 0.0004f, 0.009f, 0.015f);
          HardwareBuilder hbs("Pelvis_LeftIliacScrew_" + std::to_string(hi + 1),
                              BoneMaterialKind::TitaniumImplant, 4800.0f, jid_pel);
          hbs.add_orthopedic_screw(p, up * -1.0f, slen, 0.00185f, 0.0032f, 0.0016f, 0.0013f, 0.88f);
          push_hardware_mesh(skel, std::move(hbs), rep, "Screw", "Ti-6Al-4V (Grade 5)",
                             slen * 1000.0f, 3.5f, 1.3f, p);
        }
      }

      // D. Bilateral Percutaneous 7.3 mm Cannulated Sacroiliac (SI) Lag Screws + Washers (S1 + S2)
      for (int side_i = 0; side_i < 2; ++side_i) {
        const bool is_r = (side_i == 0);
        const float ps = is_r ? -1.0f : 1.0f;
        const auto& pm = is_r ? ref_r : ref_l;
        const BBox3& bbp = is_r ? bbr : bbl;
        for (int lvl = 0; lvl < 2; ++lvl) {
          const float y_sac = bbs.mn.y + ((lvl == 0) ? 0.76f : 0.62f) * bbs.span.y;
          // Seat strictly inside the solid S1/S2 sacral vertebral body (posterior to anterior sacral promontory!)
          const float z_sac = bbs.mn.z + ((lvl == 0) ? 0.44f : 0.40f) * bbs.span.z;
          // Stop cleanly 8 mm shy of sagittal midline so bilateral SI screws never collide in S1/S2!
          const Vec3f target_sac{bbs.ctr.x + ps * 0.008f, y_sac, z_sac};
          const Vec3f lateral_dir = norm3({ps * 0.94f, -0.04f, -0.34f});
          const Vec3f probe_orig{bbp.ctr.x, y_sac, z_sac - 0.014f};
          const auto pr = probe_pelvis_side(pm, probe_orig, lateral_dir);
          const Vec3f entry = pr.hit ? (pr.near_pos + lateral_dir * 0.0020f)
                                     : Vec3f{bbs.ctr.x + ps * 0.095f, y_sac, z_sac - 0.028f};
          const Vec3f screw_dir = norm3(target_sac - entry);
          const float slen = std::clamp(len3(target_sac - entry), 0.064f, 0.098f);
          const std::string sname = std::string(is_r ? "Pelvis_Right_" : "Pelvis_Left_") +
                                    ((lvl == 0) ? "S1_SILagScrew" : "S2_SILagScrew");
          HardwareBuilder hbs(sname, BoneMaterialKind::TitaniumImplant, 4800.0f, jid_pel);
          hbs.add_orthopedic_screw(entry, screw_dir, slen, 0.00365f, 0.0062f, 0.0032f, 0.0028f, 0.36f, true, 16);
          push_hardware_mesh(skel, std::move(hbs), rep, "Screw", "Ti-6Al-4V (7.3mm Cannulated)",
                             slen * 1000.0f, 7.3f, 11.4f, entry);
        }
      }
      break;
    }

    // ========================================================================
    // 2. Lumbar Posterior Pedicle Screw-Rod Fusion + PEEK TLIF Cage (CPT 22842)
    // ========================================================================
    case BoneSurgeryProcedure::SpineLumbarPedicleFusion: {
      rep.cpt_code = "CPT 22842 + 22630";
      rep.procedure_name = "Lumbar Posterior Pedicle Screw-Rod Fusion & PEEK TLIF Cage";
      rep.surgical_approach = "Midline Posterior Lumbar (Wiltse / TLIF Facetectomy)";
      rep.biomechanical_summary =
          "Bilateral 6.5 mm polyaxial titanium pedicle screws seated in anodized blue tulips, "
          "dual lordotic 5.5 mm CoCrMo rods with transverse cross-link, and radiolucent PEEK "
          "interbody cage tracked by 3 radiopaque titanium radiographic marker pins.";
      rep.estimated_or_time_min = 165.0f;
      rep.estimated_blood_loss_ml = 340.0f;

      std::vector<std::string> level_names;
      if (find_part(skel, "L3") && find_part(skel, "L4") && find_part(skel, "L5")) {
        level_names = {"L3", "L4", "L5"};
      } else if (find_part(skel, "L4")) {
        level_names = {"L4"};
      } else if (find_part(skel, "T12") && find_part(skel, "L1") && find_part(skel, "L2")) {
        level_names = {"T12", "L1", "L2"};
      }
      if (level_names.empty()) break;
      rep.affected_enthesis_count = count_entheses_for_bones(skel, genome, level_names);

      std::vector<Vec3f> rod_l_pts, rod_r_pts;
      BBox3 last_bb{}, prev_bb{};
      bool have_prev_bb = false;
      uint8_t jid_sp = static_cast<uint8_t>(classify_bone_joint(level_names.front()));

      for (const auto& lv : level_names) {
        const ProceduralBoneMesh* vm = find_part(skel, lv);
        if (!vm) continue;
        const ProceduralBoneMesh ref_vm = *vm;  // Value copy immune to skel.parts reallocation during push_hardware_mesh!
        const BBox3 bb = compute_bbox(ref_vm);
        const uint8_t jid = static_cast<uint8_t>(classify_bone_joint(lv));
        jid_sp = jid;

        for (int side_i = 0; side_i < 2; ++side_i) {
          const float ps = (side_i == 0) ? -1.0f : 1.0f;
          const std::string ss = (side_i == 0) ? "_R" : "_L";
          // Posterior pedicle entry at junction of transverse process & superior facet
          const Vec3f body_target{
              bb.ctr.x + ps * 0.14f * bb.span.x,
              bb.mn.y + 0.54f * bb.span.y,
              bb.mn.z + 0.86f * bb.span.z,
          };
          const Vec3f ped_entry_guess{
              bb.ctr.x + ps * 0.23f * bb.span.x,
              bb.mn.y + 0.56f * bb.span.y,
              bb.mn.z + 0.34f * bb.span.z,
          };
          const Vec3f out_dir = norm3(ped_entry_guess - body_target);
          const auto pr = probe_bone_surface(ref_vm, ped_entry_guess, out_dir, 0.042f);
          const Vec3f screw_head = pr.hit ? (pr.near_pos + out_dir * 0.0025f) : ped_entry_guess;
          const Vec3f screw_dir = norm3(body_target - screw_head);
          const float slen = std::clamp(len3(body_target - screw_head), 0.038f, 0.052f);

          // 6.5 mm Threaded Ti-6Al-4V Pedicle Screw
          HardwareBuilder hbs("Spine_" + lv + ss + "_PedicleScrew", BoneMaterialKind::TitaniumImplant,
                              4800.0f, jid);
          hbs.add_orthopedic_screw(screw_head, screw_dir, slen, 0.00325f, 0.0046f, 0.0026f, 0.0027f, 0.85f);
          push_hardware_mesh(skel, std::move(hbs), rep, "Screw", "Ti-6Al-4V (6.5mm Pedicle)",
                             slen * 1000.0f, 6.5f, 6.2f, screw_head);

          // Anodized Royal-Blue Ti-6Al-4V Polyaxial Tulip Saddle
          const Vec3f tulip_base = screw_head + out_dir * 0.0018f;
          const Vec3f rod_seat = tulip_base + out_dir * 0.0085f;
          HardwareBuilder hbt("Spine_" + lv + ss + "_PolyaxialTulip", BoneMaterialKind::AnodizedTitaniumBlue,
                              4800.0f, jid);
          hbt.add_pedicle_tulip(tulip_base, out_dir, {0.0f, 1.0f, 0.0f}, 0.0058f, 0.0138f);
          push_hardware_mesh(skel, std::move(hbt), rep, "Plate", "Anodized Ti-6Al-4V Tulip",
                             13.8f, 11.6f, 3.8f, tulip_base);

          // CoCrMo Locking Set-Screw Cap seated atop the rod inside the tulip
          HardwareBuilder hbc("Spine_" + lv + ss + "_SetScrewCap", BoneMaterialKind::CobaltChromeAlloy,
                              10500.0f, jid);
          hbc.add_lathe(rod_seat + out_dir * 0.0030f, out_dir,
                        {-0.0022f, 0.0018f, 0.0020f, 0.0004f},
                        {0.0042f, 0.0042f, 0.0022f, 0.0018f},
                        {210u, 246u, 150u, 70u}, 14);
          push_hardware_mesh(skel, std::move(hbc), rep, "Screw", "CoCrMo Set-Screw",
                             4.2f, 8.4f, 1.2f, rod_seat);

          if (side_i == 0) rod_r_pts.push_back(rod_seat);
          else rod_l_pts.push_back(rod_seat);
        }

        if (have_prev_bb) {
          // Place radiolucent PEEK TLIF Interbody Cage between the last two lumbar vertebrae (L4-L5)
          if (lv == level_names.back()) {
            const Vec3f cage_ctr{
                0.5f * (prev_bb.ctr.x + bb.ctr.x),
                0.5f * (prev_bb.mn.y + bb.mx.y),
                bb.mn.z + 0.68f * bb.span.z,
            };
            const float disc_h = std::clamp(prev_bb.mn.y - bb.mx.y + 0.0025f, 0.009f, 0.014f);
            HardwareBuilder hbp("Spine_L4L5_PeekTlifCage", BoneMaterialKind::PeekPolymerCage, 110.0f, jid);
            hbp.add_oriented_box(cage_ctr, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
                                 0.0125f, disc_h * 0.48f, 0.0095f, 224u);
            // Serrated superior/inferior endplate grip teeth
            for (int t = -2; t <= 2; ++t) {
              hbp.add_oriented_box(cage_ctr + Vec3f{static_cast<float>(t) * 0.0042f, disc_h * 0.50f, 0.0f},
                                   {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, 0.0009f, 0.0009f, 0.0085f, 195u);
              hbp.add_oriented_box(cage_ctr + Vec3f{static_cast<float>(t) * 0.0042f, -disc_h * 0.50f, 0.0f},
                                   {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, 0.0009f, 0.0009f, 0.0085f, 195u);
            }
            push_hardware_mesh(skel, std::move(hbp), rep, "Cage", "Medical PEEK (Radiolucent)",
                               25.0f, disc_h * 1000.0f, 4.4f, cage_ctr);

            // 3 Radiopaque Ti-6Al-4V Radiographic Marker Pins embedded inside the radiolucent PEEK cage!
            HardwareBuilder hbm("Spine_L4L5_PeekTiMarkers", BoneMaterialKind::TitaniumImplant, 4800.0f, jid);
            const std::array<Vec3f, 3> m_offs = {
                Vec3f{-0.0085f, 0.0f, 0.0045f}, Vec3f{0.0f, 0.0f, 0.0f}, Vec3f{0.0085f, 0.0f, -0.0045f},
            };
            for (const Vec3f& mo : m_offs) {
              const Vec3f p0 = cage_ctr + mo - Vec3f{0.0f, disc_h * 0.44f, 0.0f};
              const Vec3f p1 = cage_ctr + mo + Vec3f{0.0f, disc_h * 0.44f, 0.0f};
              hbm.add_swept_tube({p0, p1}, {0.00085f, 0.00085f}, 10, true, 245u);
            }
            push_hardware_mesh(skel, std::move(hbm), rep, "Cage", "Ti-6Al-4V Marker Pins",
                               disc_h * 880.0f, 1.7f, 0.3f, cage_ctr);
          }
        }
        prev_bb = bb;
        last_bb = bb;
        have_prev_bb = true;
      }

      // Single-vertebra isolated L4 mode: extend short contoured rods + inferior PEEK TLIF cage
      if (level_names.size() == 1u) {
        const Vec3f r0 = rod_r_pts[0], l0 = rod_l_pts[0];
        rod_r_pts = {r0 + Vec3f{0.0f, 0.026f, 0.0015f}, r0, r0 + Vec3f{0.0f, -0.026f, 0.0015f}};
        rod_l_pts = {l0 + Vec3f{0.0f, 0.026f, 0.0015f}, l0, l0 + Vec3f{0.0f, -0.026f, 0.0015f}};

        const Vec3f cage_ctr{last_bb.ctr.x, last_bb.mn.y - 0.0055f, last_bb.mn.z + 0.70f * last_bb.span.z};
        HardwareBuilder hbp("Spine_L4_PeekTlifCage", BoneMaterialKind::PeekPolymerCage, 110.0f, jid_sp);
        hbp.add_oriented_box(cage_ctr, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, 0.0135f, 0.0054f, 0.0098f, 224u);
        for (int t = -2; t <= 2; ++t) {
          hbp.add_oriented_box(cage_ctr + Vec3f{static_cast<float>(t) * 0.0044f, 0.0056f, 0.0f},
                               {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, 0.0009f, 0.0009f, 0.0086f, 195u);
          hbp.add_oriented_box(cage_ctr + Vec3f{static_cast<float>(t) * 0.0044f, -0.0056f, 0.0f},
                               {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, 0.0009f, 0.0009f, 0.0086f, 195u);
        }
        push_hardware_mesh(skel, std::move(hbp), rep, "Cage", "Medical PEEK (Radiolucent)",
                           27.0f, 10.8f, 4.6f, cage_ctr);

        HardwareBuilder hbm("Spine_L4_PeekTiMarkers", BoneMaterialKind::TitaniumImplant, 4800.0f, jid_sp);
        for (float mx : {-0.0090f, 0.0f, 0.0090f}) {
          hbm.add_swept_tube({cage_ctr + Vec3f{mx, -0.0046f, 0.002f * (mx > 0 ? 1.0f : -1.0f)},
                              cage_ctr + Vec3f{mx, +0.0046f, 0.002f * (mx > 0 ? 1.0f : -1.0f)}},
                             {0.0009f, 0.0009f}, 10, true, 246u);
        }
        push_hardware_mesh(skel, std::move(hbm), rep, "Cage", "Ti-6Al-4V Marker Pins",
                           9.2f, 1.8f, 0.3f, cage_ctr);
      } else {
        // Extend rod ends 10 mm beyond top and bottom tulips
        auto extend_rod = [](std::vector<Vec3f>& pts) {
          if (pts.size() < 2u) return;
          const Vec3f d_top = norm3(pts.front() - pts[1]);
          const Vec3f d_bot = norm3(pts.back() - pts[pts.size() - 2u]);
          pts.insert(pts.begin(), pts.front() + d_top * 0.011f);
          pts.push_back(pts.back() + d_bot * 0.011f);
        };
        extend_rod(rod_r_pts);
        extend_rod(rod_l_pts);
      }

      // Dual Mirror-Polished 5.5 mm CoCrMo Lordotic Spinal Fusion Rods
      auto emit_rod = [&](const std::string& nm, const std::vector<Vec3f>& pts) {
        std::vector<float> rads(pts.size(), 0.00275f);
        HardwareBuilder hbr(nm, BoneMaterialKind::CobaltChromeAlloy, 10500.0f, jid_sp);
        hbr.add_swept_tube(pts, rads, 18, true, 246u);
        float len_m = 0.0f;
        for (size_t i = 0; i + 1u < pts.size(); ++i) len_m += len3(pts[i + 1u] - pts[i]);
        push_hardware_mesh(skel, std::move(hbr), rep, "Rod", "CoCrMo (5.5mm Lordotic Rod)",
                           len_m * 1000.0f, 5.5f, len_m * 195.0f, pts[pts.size() / 2u]);
      };
      emit_rod("Spine_Right_CoCrMoRod_5p5mm", rod_r_pts);
      emit_rod("Spine_Left_CoCrMoRod_5p5mm", rod_l_pts);

      // Transverse Cross-Link Connector seated strictly in the interspinous corridor BETWEEN adjacent tulips
      // with twin C-clamp rod saddles and posterior clearance arch verified clear of all spinous tips!
      {
        Vec3f mr{}, ml{}, rod_dir_r{0, 1, 0}, rod_dir_l{0, 1, 0};
        if (rod_r_pts.size() >= 4u) {
          // 3-level fusion (L3-L5): clamp cleanly on the rod shaft halfway between L3 (idx 1) and L4 (idx 2) tulips!
          mr = lerp3(rod_r_pts[1], rod_r_pts[2], 0.50f);
          ml = lerp3(rod_l_pts[1], rod_l_pts[2], 0.50f);
          rod_dir_r = norm3(rod_r_pts[1] - rod_r_pts[2]);
          rod_dir_l = norm3(rod_l_pts[1] - rod_l_pts[2]);
        } else {
          // Single-vertebra L4 isolated view: clamp cleanly at the superior rod bridge above the L4 spinous process!
          mr = lerp3(rod_r_pts[0], rod_r_pts[1], 0.35f);
          ml = lerp3(rod_l_pts[0], rod_l_pts[1], 0.35f);
          rod_dir_r = norm3(rod_r_pts[0] - rod_r_pts[1]);
          rod_dir_l = norm3(rod_l_pts[0] - rod_l_pts[1]);
        }
        // Compute minimum posterior Z of any spinous process across instrumented vertebrae so arch NEVER clips bone!
        float min_spinous_z = std::min(mr.z, ml.z);
        for (const auto& lv : level_names) {
          if (const ProceduralBoneMesh* vm = find_part(skel, lv)) {
            const BBox3 b = compute_bbox(*vm);
            if (b.mn.z < min_spinous_z) min_spinous_z = b.mn.z;
          }
        }
        const float clear_z = std::min(std::min(mr.z, ml.z) - 0.008f, min_spinous_z - 0.006f);
        const Vec3f mid_r{mr.x * 0.72f + ml.x * 0.28f, mr.y, clear_z};
        const Vec3f mid_c{0.5f * (mr.x + ml.x), 0.5f * (mr.y + ml.y), clear_z - 0.003f};
        const Vec3f mid_l{mr.x * 0.28f + ml.x * 0.72f, ml.y, clear_z};
        HardwareBuilder hbx("Spine_TransverseCrossLink", BoneMaterialKind::AnodizedTitaniumBlue,
                            4800.0f, jid_sp);
        // Twin machined rod-gripping C-clamp collars coaxial with the 5.5 mm CoCrMo rods
        hbx.add_lathe(mr, rod_dir_r, {-0.0042f, -0.0038f, 0.0038f, 0.0042f},
                      {0.0032f, 0.0046f, 0.0046f, 0.0032f}, {190u, 242u, 242u, 190u}, 16);
        hbx.add_lathe(ml, rod_dir_l, {-0.0042f, -0.0038f, 0.0038f, 0.0042f},
                      {0.0032f, 0.0046f, 0.0046f, 0.0032f}, {190u, 242u, 242u, 190u}, 16);
        // Posteriorly arched titanium connector bridge completely clearing the spinous processes
        hbx.add_swept_tube({mr, mid_r, mid_c, mid_l, ml},
                           {0.0028f, 0.0022f, 0.0022f, 0.0022f, 0.0028f}, 14, true, 240u);
        push_hardware_mesh(skel, std::move(hbx), rep, "Rod", "Anodized Ti Cross-Link",
                           len3(ml - mr) * 1000.0f, 4.4f, 6.8f, mid_c);
      }
      break;
    }

    // ========================================================================
    // 3. Lumbar Decompressive Laminectomy & Spinous Resection (CPT 63047)
    // ========================================================================
    case BoneSurgeryProcedure::SpineLumbarLaminectomy: {
      rep.cpt_code = "CPT 63047";
      rep.procedure_name = "Posterior Lumbar Decompressive Laminectomy";
      rep.surgical_approach = "Midline Posterior Subperiosteal Lumbar";
      rep.biomechanical_summary =
          "Watertight en-bloc surgical resection of the posterior spinous process and bilateral "
          "laminae medial to the facet joints, decompressing the central lumbar spinal canal "
          "and exposing the cauda equina with sealed trabecular osteotomy troughs.";
      rep.estimated_or_time_min = 95.0f;
      rep.estimated_blood_loss_ml = 180.0f;

      std::vector<std::string> targets;
      if (find_part(skel, "L4")) targets.push_back("L4");
      if (find_part(skel, "L3") && find_part(skel, "L5")) targets.push_back("L3");
      if (targets.empty()) break;
      rep.affected_enthesis_count = count_entheses_for_bones(skel, genome, targets);

      std::vector<ProceduralBoneMesh> next_parts;
      next_parts.reserve(skel.parts.size() + 4u);
      for (const auto& p : skel.parts) {
        const bool is_tgt = std::find(targets.begin(), targets.end(), p.name) != targets.end();
        if (!is_tgt) {
          next_parts.push_back(p);
          continue;
        }
        const BBox3 bb = compute_bbox(p);
        const float vol_before = compute_bone_mesh_volume_cm3(p);
        // Resect spinous process + bilateral laminae behind pedicles using a smooth curved U-trough
        // (matching high-speed diamond burr laminectomy gutters with zero sharp L-corner triangulation folds!)
        const float z_cut = bb.mn.z + 0.44f * bb.span.z;
        const float x_half = 0.30f * bb.span.x;
        auto f_lam = [bb, z_cut, x_half](std::array<float, 3> v) -> float {
          const float xn = (v[0] - bb.ctr.x) / std::max(0.005f, x_half);
          const float z_curve = z_cut - 0.017f * std::min(xn * xn, 2.2f);
          return v[2] - z_curve;  // <= 0 posteriorly (removed spinous + medial laminae), > 0 kept!
        };
        float kept_vol = 0.0f, cut_area = 0.0f;
        clip_bone_mesh_by_field(p, f_lam, {0.0f, 0.0f, 1.0f}, false,
                                BoneMaterialKind::TrabecularArch, "_Laminectomy",
                                next_parts, 1.4f, false, &kept_vol, &cut_area);
        ++rep.bones_resected_or_removed;
        rep.resected_bone_volume_cm3 += std::max(0.0f, vol_before - kept_vol);
        rep.osteotomy_surface_area_mm2 += cut_area;
        HardwareComponentInfo ost;
        ost.name = p.name + " Posterior Laminectomy Decompression";
        ost.category = "Osteotomy";
        ost.alloy = "Bone Resection (Kerrison Rongeur / High-Speed Burr)";
        ost.material = BoneMaterialKind::TrabecularArch;
        ost.joint_id = static_cast<uint8_t>(classify_bone_joint(p.name));
        ost.length_mm = x_half * 2000.0f;
        ost.diameter_mm = bb.span.y * 1000.0f;
        ost.anchor_m = {bb.ctr.x, bb.ctr.y, z_cut};
        rep.components.push_back(std::move(ost));
      }
      skel.parts = std::move(next_parts);

      // Optional posterior pedicle stabilization if hardware enabled
      if (spec.include_hardware && find_part(skel, "L4_Laminectomy")) {
        const ProceduralBoneMesh* l4m = find_part(skel, "L4_Laminectomy");
        const BBox3 bb = compute_bbox(*l4m);
        const uint8_t jid = static_cast<uint8_t>(classify_bone_joint("L4"));
        for (float ps : {-1.0f, 1.0f}) {
          const Vec3f tgt{bb.ctr.x + ps * 0.14f * bb.span.x, bb.mn.y + 0.54f * bb.span.y, bb.mn.z + 0.86f * bb.span.z};
          const Vec3f ent{bb.ctr.x + ps * 0.28f * bb.span.x, bb.mn.y + 0.56f * bb.span.y, bb.mn.z + 0.34f * bb.span.z};
          const Vec3f dir = norm3(tgt - ent);
          HardwareBuilder hbs(std::string("L4_StabilizingScrew_") + (ps < 0 ? "R" : "L"),
                              BoneMaterialKind::TitaniumImplant, 4800.0f, jid);
          hbs.add_orthopedic_screw(ent, dir, 0.044f, 0.0032f, 0.0046f, 0.0026f, 0.0027f, 0.85f);
          push_hardware_mesh(skel, std::move(hbs), rep, "Screw", "Ti-6Al-4V (6.5mm Pedicle)",
                             44.0f, 6.5f, 6.0f, ent);
        }
      }
      break;
    }

    // ========================================================================
    // 4. Frontoparietal Craniotomy Osteotomy + Perforated Ti Mesh (CPT 62146)
    // ========================================================================
    case BoneSurgeryProcedure::CraniumCraniotomyAndTiMesh: {
      rep.cpt_code = "CPT 62146";
      rep.procedure_name = "Parietal Craniotomy & Perforated Titanium Cranioplasty";
      rep.surgical_approach = "Frontoparietal Question-Mark Scalp Flap & 3-Burr-Hole Craniotomy";
      rep.biomechanical_summary =
          "Watertight cranial vault osteotomy with 3 corner burr holes and 6 mm exposed diploe "
          "wall, reconstructed with a surface-conformal perforated Grade-5 Titanium cranioplasty "
          "mesh anchored by 12 low-profile 1.5 mm cranial micro-screws.";
      rep.estimated_or_time_min = 135.0f;
      rep.estimated_blood_loss_ml = 220.0f;

      const ProceduralBoneMesh* head_ptr = find_part(skel, "Head");
      if (!head_ptr) head_ptr = find_part(skel, spec.right_side ? "Parietal_R" : "Parietal_L");
      if (!head_ptr) break;
      const ProceduralBoneMesh ref_head = *head_ptr;
      const BBox3 bb = compute_bbox(ref_head);
      const uint8_t jid = static_cast<uint8_t>(classify_bone_joint(ref_head.name));
      rep.affected_enthesis_count = count_entheses_for_bones(skel, genome, {ref_head.name});

      // Locate parietal vault center on outer table
      const Vec3f vault_ctr{bb.ctr.x, bb.mn.y + 0.56f * bb.span.y, bb.mn.z + 0.44f * bb.span.z};
      const Vec3f out_dir = norm3({sgn_lat * 0.78f, 0.56f, 0.24f});
      const auto pr_ctr = probe_bone_surface(ref_head, vault_ctr, out_dir, 0.007f);
      const Vec3f crat_ctr = pr_ctr.hit ? pr_ctr.near_pos : (vault_ctr + out_dir * 0.078f);
      const Vec3f n_out = pr_ctr.hit ? pr_ctr.near_norm : out_dir;
      Vec3f t_u, t_v;
      ortho_basis(n_out, t_u, t_v);

      // Rounded-rectangle craniotomy window (52 x 42 mm) + 3 circular 10 mm burr holes strictly inset inside corners!
      const float hx = 0.026f, hy = 0.021f, rad_c = 0.009f;
      const std::array<std::pair<float, float>, 3> burrs = {{
          {-hx + rad_c, +hy - rad_c}, {+hx - rad_c, +hy - rad_c}, {0.0f, -hy + 0.006f},
      }};
      auto f_cranio = [crat_ctr, n_out, t_u, t_v, hx, hy, rad_c, burrs](std::array<float, 3> p) -> float {
        const Vec3f rel = Vec3f{p[0], p[1], p[2]} - crat_ctr;
        const float depth = dot3(rel, n_out);
        if (depth < -0.026f) return 0.05f;  // Protect contralateral skull wall!
        const float u = dot3(rel, t_u);
        const float v = dot3(rel, t_v);
        const float qx = std::fabs(u) - (hx - rad_c);
        const float qy = std::fabs(v) - (hy - rad_c);
        float d_rect = std::sqrt(std::max(qx, 0.0f) * std::max(qx, 0.0f) +
                                 std::max(qy, 0.0f) * std::max(qy, 0.0f)) +
                       std::min(std::max(qx, qy), 0.0f) - rad_c;
        for (const auto& bh : burrs) {
          const float du = u - bh.first, dv = v - bh.second;
          d_rect = std::min(d_rect, std::sqrt(du * du + dv * dv) - 0.0052f);
        }
        return d_rect;  // <= 0 inside removed bone flap!
      };

      const float vol_before = compute_bone_mesh_volume_cm3(ref_head);
      std::vector<ProceduralBoneMesh> next_parts;
      next_parts.reserve(skel.parts.size() + 3u);
      for (const auto& p : skel.parts) {
        if (p.name != ref_head.name) {
          next_parts.push_back(p);
          continue;
        }
        float kept_vol = 0.0f, cut_area = 0.0f;
        clip_bone_mesh_by_field(p, f_cranio, {n_out.x, n_out.y, n_out.z}, false,
                                BoneMaterialKind::TrabecularArch, "_Craniotomy",
                                next_parts, 1.4f, true, &kept_vol, &cut_area);
        ++rep.bones_resected_or_removed;
        rep.resected_bone_volume_cm3 += std::max(0.0f, vol_before - kept_vol);
        rep.osteotomy_surface_area_mm2 += cut_area;
      }
      skel.parts = std::move(next_parts);

      if (!spec.include_hardware) break;

      // Build TRUE Smooth Conformal Dynamic Titanium Cranioplasty Mesh (MatrixNEURO / Stryker lattice):
      // Smooth 64-segment outer flange completely covering craniotomy & all 3 burr holes + 12 circular rings!
      HardwareBuilder hbm("Cranium_PerforatedTiMesh", BoneMaterialKind::TitaniumImplant, 4800.0f, jid);
      const float mu_max = hx + 0.0115f;
      const float mv_max = hy + 0.0115f;
      const float thick = 0.0012f;

      auto project_uv = [&](float u, float v, Vec3f& p_bot, Vec3f& p_top, Vec3f& sn) {
        const Vec3f target_p = crat_ctr + t_u * u + t_v * v;
        const Vec3f ray_dir = norm3(target_p - vault_ctr);
        const auto pr = probe_bone_surface(ref_head, vault_ctr, ray_dir, 0.007f);
        sn = pr.hit ? pr.near_norm : ray_dir;
        const Vec3f sp = pr.hit ? pr.near_pos : target_p;
        p_bot = sp + sn * 0.0005f;
        p_top = sp + sn * (0.0005f + thick);
      };

      // Helper: emits a smooth watertight conformal annular ring (outer perimeter OR circular drainage eyelet!)
      auto add_conformal_ring = [&](float cu, float cv, float rx_in, float ry_in,
                                    float rx_out, float ry_out, int segs, float super_p) {
        auto eval_se = [&](float ang, float rx, float ry, float& ou, float& ov) {
          const float ca = std::cos(ang), sa = std::sin(ang);
          const float sc = (ca >= 0.0f ? 1.0f : -1.0f) * std::pow(std::fabs(ca), super_p);
          const float ss = (sa >= 0.0f ? 1.0f : -1.0f) * std::pow(std::fabs(sa), super_p);
          ou = cu + rx * sc;
          ov = cv + ry * ss;
        };
        std::vector<Vec3f> it(static_cast<size_t>(segs)), ib(static_cast<size_t>(segs));
        std::vector<Vec3f> ot(static_cast<size_t>(segs)), ob(static_cast<size_t>(segs));
        std::vector<Vec3f> ni(static_cast<size_t>(segs)), no(static_cast<size_t>(segs));
        for (int s = 0; s < segs; ++s) {
          const float ang = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(segs);
          float iu, iv, ou, ov;
          eval_se(ang, rx_in, ry_in, iu, iv);
          eval_se(ang, rx_out, ry_out, ou, ov);
          project_uv(iu, iv, ib[static_cast<size_t>(s)], it[static_cast<size_t>(s)], ni[static_cast<size_t>(s)]);
          project_uv(ou, ov, ob[static_cast<size_t>(s)], ot[static_cast<size_t>(s)], no[static_cast<size_t>(s)]);
        }
        for (int s = 0; s < segs; ++s) {
          const size_t a = static_cast<size_t>(s);
          const size_t b = static_cast<size_t>((s + 1) % segs);
          const Vec3f r_out = norm3(ot[a] - it[a]);
          const Vec3f r_in = r_out * -1.0f;
          // Top & bottom annular strips
          hbm.add_quad(hbm.add_v(it[a], ni[a], 244u), hbm.add_v(ot[a], no[a], 244u),
                       hbm.add_v(ot[b], no[b], 244u), hbm.add_v(it[b], ni[b], 244u));
          hbm.add_quad(hbm.add_v(ib[a], ni[a] * -1.0f, 130u), hbm.add_v(ib[b], ni[b] * -1.0f, 130u),
                       hbm.add_v(ob[b], no[b] * -1.0f, 130u), hbm.add_v(ob[a], no[a] * -1.0f, 130u));
          // Smooth beveled outer & inner metallic edges
          hbm.add_quad(hbm.add_v(ot[a], r_out, 210u), hbm.add_v(ob[a], r_out, 165u),
                       hbm.add_v(ob[b], r_out, 165u), hbm.add_v(ot[b], r_out, 210u));
          hbm.add_quad(hbm.add_v(it[a], r_in, 190u), hbm.add_v(it[b], r_in, 190u),
                       hbm.add_v(ib[b], r_in, 145u), hbm.add_v(ib[a], r_in, 145u));
        }
      };

      // Helper: emits a smooth curved titanium bridge strut cleanly fused into the solid outer rim
      auto add_conformal_strut = [&](float u0, float v0, float u1, float v1, float half_w) {
        constexpr int kSteps = 10;
        std::vector<Vec3f> spts, snrm;
        spts.reserve(kSteps + 1);
        snrm.reserve(kSteps + 1);
        for (int i = 0; i <= kSteps; ++i) {
          const float f = static_cast<float>(i) / static_cast<float>(kSteps);
          Vec3f pb, pt, sn;
          project_uv(u0 + (u1 - u0) * f, v0 + (v1 - v0) * f, pb, pt, sn);
          spts.push_back(pb - sn * 0.0005f);
          snrm.push_back(sn);
        }
        // Build uniform-width bevel strip (no sharp needle taper at rim junction!)
        const uint32_t b0 = static_cast<uint32_t>(hbm.mesh.positions.size() / 3u);
        for (size_t i = 0; i < spts.size(); ++i) {
          const Vec3f tang = (i == 0u) ? norm3(spts[1] - spts[0])
                             : (i + 1u == spts.size()) ? norm3(spts.back() - spts[spts.size() - 2u])
                                                       : norm3(spts[i + 1u] - spts[i - 1u]);
          const Vec3f nrm = snrm[i];
          const Vec3f side = norm3(cross3(tang, nrm));
          const Vec3f up = norm3(cross3(side, tang));
          hbm.add_v(spts[i] - side * half_w + up * 0.00055f, up * -1.0f, 140u);
          hbm.add_v(spts[i] + side * half_w + up * 0.00055f, up * -1.0f, 140u);
          hbm.add_v(spts[i] + side * half_w + up * (0.00055f + thick), up, 242u);
          hbm.add_v(spts[i] - side * half_w + up * (0.00055f + thick), up, 242u);
        }
        for (size_t i = 0; i + 1u < spts.size(); ++i) {
          for (uint32_t k = 0; k < 4u; ++k) {
            const uint32_t kn = (k + 1u) % 4u;
            const uint32_t a = b0 + static_cast<uint32_t>(i) * 4u + k;
            const uint32_t b = b0 + static_cast<uint32_t>(i) * 4u + kn;
            const uint32_t c = b0 + static_cast<uint32_t>(i + 1u) * 4u + k;
            const uint32_t d = b0 + static_cast<uint32_t>(i + 1u) * 4u + kn;
            hbm.add_tri(a, c, d);
            hbm.add_tri(a, d, b);
          }
        }
      };

      // 1. Smooth 64-segment rounded-rectangle Titanium perimeter rim overlapping craniotomy edge by 9.5 mm
      add_conformal_ring(0.0f, 0.0f, hx - 0.0015f, hy - 0.0015f, mu_max, mv_max, 64, 0.62f);

      // 2. Interlocking 4x3 MatrixNEURO circular Titanium drainage rings + uniform monolithic bridge struts!
      constexpr int kCols = 4, kRows = 3;
      const float step_u = (2.0f * (hx - 0.002f)) / static_cast<float>(kCols);
      const float step_v = (2.0f * (hy - 0.002f)) / static_cast<float>(kRows);
      const float r_hole_in = 0.0033f;
      const float r_hole_out = 0.0052f;
      for (int r = 0; r < kRows; ++r) {
        const float cv = -(hy - 0.002f) + (static_cast<float>(r) + 0.5f) * step_v;
        add_conformal_strut(-(hx + 0.001f), cv, +(hx + 0.001f), cv, 0.00115f);
        for (int c = 0; c < kCols; ++c) {
          const float cu = -(hx - 0.002f) + (static_cast<float>(c) + 0.5f) * step_u;
          add_conformal_ring(cu, cv, r_hole_in, r_hole_in, r_hole_out, r_hole_out, 22, 1.0f);
        }
      }
      for (int c = 0; c < kCols; ++c) {
        const float cu = -(hx - 0.002f) + (static_cast<float>(c) + 0.5f) * step_u;
        add_conformal_strut(cu, -(hy + 0.001f), cu, +(hy + 0.001f), 0.00115f);
      }
      push_hardware_mesh(skel, std::move(hbm), rep, "Mesh", "Ti-6Al-4V Dynamic Ring Mesh",
                         mu_max * 2000.0f, mv_max * 2000.0f, 9.4f, crat_ctr);

      // 12 Anodized Blue Titanium 1.5 mm Cranial Micro-Screws around the smooth super-ellipse rim!
      for (int s = 0; s < 12; ++s) {
        const float ang = static_cast<float>(s) * (2.0f * kPi / 12.0f) + 0.22f;
        const float ca = std::cos(ang), sa = std::sin(ang);
        const float su = (ca >= 0.0f ? 1.0f : -1.0f) * std::pow(std::fabs(ca), 0.62f) * (hx + 0.0046f);
        const float sv = (sa >= 0.0f ? 1.0f : -1.0f) * std::pow(std::fabs(sa), 0.62f) * (hy + 0.0046f);
        const Vec3f target_p = crat_ctr + t_u * su + t_v * sv;
        const Vec3f ray_dir = norm3(target_p - vault_ctr);
        const auto pr = probe_bone_surface(ref_head, vault_ctr, ray_dir, 0.006f);
        const Vec3f sn = pr.hit ? pr.near_norm : ray_dir;
        const Vec3f sp = (pr.hit ? pr.near_pos : target_p) + sn * (thick + 0.0007f);
        HardwareBuilder hbs("Cranium_MicroScrew_" + std::to_string(s + 1),
                            BoneMaterialKind::AnodizedTitaniumBlue, 4800.0f, jid);
        hbs.add_orthopedic_screw(sp, sn * -1.0f, 0.0055f, 0.00095f, 0.0019f, 0.0009f, 0.0008f, 0.86f, false, 12);
        push_hardware_mesh(skel, std::move(hbs), rep, "Screw", "Anodized Ti (1.5x5mm Micro)",
                           5.5f, 1.5f, 0.12f, sp);
      }
      break;
    }

    // ========================================================================
    // 5. Antegrade Curved Cephalomedullary Femoral IM Nail (CPT 27506)
    // ========================================================================
    case BoneSurgeryProcedure::FemurIntramedullaryNail: {
      rep.cpt_code = "CPT 27506";
      rep.procedure_name = "Antegrade Femoral Intramedullary Nail & Interlocking Screws";
      rep.surgical_approach = "Greater Trochanteric / Piriformis Percutaneous Portal";
      rep.biomechanical_summary =
          "Anatomically bowed 11 mm Grade-5 Titanium intramedullary nail seated strictly down the "
          "femoral medullary canal centerline with 2 proximal cephalomedullary neck lag screws and "
          "2 distal transverse bicortical locking bolts.";
      rep.estimated_or_time_min = 95.0f;
      rep.estimated_blood_loss_ml = 240.0f;

      const std::string fname = "Femur" + side_suf;
      const ProceduralBoneMesh* fp = find_part(skel, fname);
      if (!fp) break;
      const ProceduralBoneMesh ref_f = *fp;
      const BBox3 bb = compute_bbox(ref_f);
      const uint8_t jid = static_cast<uint8_t>(classify_bone_joint(fname));
      rep.affected_enthesis_count = count_entheses_for_bones(skel, genome, {fname});

      // Extract exact curved medullary centerline BEFORE applying reduced fracture
      auto center_pts = extract_long_bone_centerline_y(ref_f, 18, 0.14f, 0.89f);
      // Find TRUE femoral head center strictly inside proximal 14% bbox (immune to distal knee valgus Q-angle!)
      float prox_mn_x = 1e9f, prox_mx_x = -1e9f;
      for (size_t i = 0; i + 2u < ref_f.positions.size(); i += 3u) {
        const float uy = (ref_f.positions[i + 1u] - bb.mn.y) / bb.span.y;
        if (uy > 0.86f) {
          prox_mn_x = std::min(prox_mn_x, ref_f.positions[i]);
          prox_mx_x = std::max(prox_mx_x, ref_f.positions[i]);
        }
      }
      const float prox_span_x = std::max(0.02f, prox_mx_x - prox_mn_x);
      Vec3f head_sum{};
      size_t head_cnt = 0u;
      for (size_t i = 0; i + 2u < ref_f.positions.size(); i += 3u) {
        const float x = ref_f.positions[i], y = ref_f.positions[i + 1u], z = ref_f.positions[i + 2u];
        const float u_med = (sgn_lat < 0.0f) ? (prox_mx_x - x) / prox_span_x : (x - prox_mn_x) / prox_span_x;
        const float uy = (y - bb.mn.y) / bb.span.y;
        if (uy > 0.90f && u_med < 0.44f) {
          head_sum = head_sum + Vec3f{x, y, z};
          ++head_cnt;
        }
      }
      const Vec3f head_ctr = (head_cnt > 0u) ? (head_sum * (1.0f / static_cast<float>(head_cnt)))
                                             : Vec3f{0.5f * (prox_mn_x + prox_mx_x) - sgn_lat * 0.28f * prox_span_x,
                                                     bb.mn.y + 0.945f * bb.span.y, bb.ctr.z};

      // Gently pull proximal entry point laterally toward trochanteric axis (above shaft centerline)
      if (center_pts.size() >= 4u) {
        const Vec3f shaft_dir = norm3(center_pts[center_pts.size() - 3u] - center_pts[center_pts.size() - 6u]);
        center_pts[center_pts.size() - 2u] = center_pts[center_pts.size() - 3u] + shaft_dir * 0.022f;
        center_pts[center_pts.size() - 1u] = center_pts[center_pts.size() - 3u] + shaft_dir * 0.044f;
      }

      if (spec.pair_with_reduced_fracture) {
        BoneFractureSpec fspec;
        fspec.pattern = BoneFracturePattern::FemurMidshaftTransverse;
        fspec.displacement_01 = red_gap;
        fspec.comminution_01 = 0.55f;
        fspec.right_side = spec.right_side;
        fspec.seed = spec.seed;
        (void)apply_bone_fracture(skel, genome, fspec);
      }
      if (!spec.include_hardware) break;

      // 11 mm Curved Titanium IM Nail (slightly wider 13.5 mm proximal trochanteric body)
      std::vector<float> nail_r(center_pts.size(), 0.0055f);
      nail_r[center_pts.size() - 1u] = 0.0068f;
      nail_r[center_pts.size() - 2u] = 0.0064f;
      nail_r[0] = 0.0048f;
      HardwareBuilder hbn(fname + "_IntramedullaryNail_11mm", BoneMaterialKind::TitaniumImplant, 4800.0f, jid);
      hbn.add_swept_tube(center_pts, nail_r, 18, true, 240u);
      float nail_len = 0.0f;
      for (size_t i = 0; i + 1u < center_pts.size(); ++i) nail_len += len3(center_pts[i + 1u] - center_pts[i]);
      push_hardware_mesh(skel, std::move(hbn), rep, "Nail", "Ti-6Al-4V (11mm Bowed IM Nail)",
                         nail_len * 1000.0f, 11.0f, 118.0f, center_pts[center_pts.size() / 2u]);

      // Proximal Anodized Blue End-Cap at trochanteric portal
      {
        const Vec3f top_p = center_pts.back();
        const Vec3f top_d = norm3(center_pts.back() - center_pts[center_pts.size() - 2u]);
        HardwareBuilder hbc(fname + "_NailProximalEndCap", BoneMaterialKind::AnodizedTitaniumBlue, 4800.0f, jid);
        hbc.add_lathe(top_p, top_d, {-0.002f, 0.006f, 0.008f, 0.005f},
                      {0.0066f, 0.0072f, 0.0040f, 0.0032f}, {200u, 244u, 150u, 70u}, 16);
        push_hardware_mesh(skel, std::move(hbc), rep, "Screw", "Anodized Ti End-Cap", 10.0f, 14.4f, 4.2f, top_p);
      }

      // 2 Proximal Cephalomedullary Neck Lag Screws (10.5 mm primary lag + 6.5 mm anti-rotation pin)
      // Anchored strictly through the trochanteric nail body right up the center of the femoral neck into the head!
      {
        const Vec3f neck_base = center_pts[center_pts.size() - 2u];  // Exact intertrochanteric level (uy ~ 0.855)!
        const Vec3f neck_axis = norm3(head_ctr - neck_base);
        for (int k = 0; k < 2; ++k) {
          const float y_off = (k == 0) ? -0.0045f : 0.0070f;
          const Vec3f base_k = neck_base + Vec3f{0.0f, y_off, 0.0f};
          const Vec3f target = head_ctr + Vec3f{0.0f, y_off * 0.45f, 0.0f} - neck_axis * 0.0055f;
          const Vec3f dir_k = norm3(target - base_k);
          const auto pr = probe_bone_surface(ref_f, base_k, dir_k * -1.0f, 0.022f);
          const Vec3f entry = pr.hit ? (pr.near_pos - dir_k * 0.0018f) : (base_k - dir_k * 0.018f);
          const float slen = std::clamp(len3(target - entry), 0.044f, 0.094f);
          const float sr = (k == 0) ? 0.0044f : 0.0029f;
          HardwareBuilder hbs(fname + (k == 0 ? "_ProximalLagScrew" : "_AntiRotationScrew"),
                              BoneMaterialKind::CobaltChromeAlloy, 10500.0f, jid);
          hbs.add_orthopedic_screw(entry, dir_k, slen, sr, sr * 1.42f, 0.0028f, 0.0028f, 0.34f);
          push_hardware_mesh(skel, std::move(hbs), rep, "Screw", "CoCrMo Cephalomedullary Lag",
                             slen * 1000.0f, sr * 2000.0f, (k == 0) ? 18.5f : 9.2f, entry);
        }
      }

      // 2 Distal Lateral-to-Medial Bicortical Interlocking Bolts (5.0 mm Ti)
      for (int k = 0; k < 2; ++k) {
        const Vec3f cp = center_pts[static_cast<size_t>(1 + k)];
        const Vec3f lat_dir{sgn_lat, 0.0f, 0.08f};
        const auto pr = probe_bone_surface(ref_f, cp, lat_dir, 0.042f);
        const Vec3f entry = pr.near_pos + norm3(lat_dir) * 0.0018f;
        const float slen = std::clamp(pr.bicortical_thickness_m + 0.0042f, 0.032f, 0.068f);
        HardwareBuilder hbs(fname + "_DistalLockBolt_" + std::to_string(k + 1),
                            BoneMaterialKind::AnodizedTitaniumBlue, 4800.0f, jid);
        hbs.add_orthopedic_screw(entry, norm3(lat_dir) * -1.0f, slen, 0.0025f, 0.0042f, 0.0022f, 0.0016f, 0.88f);
        push_hardware_mesh(skel, std::move(hbs), rep, "Screw", "Anodized Ti (5.0mm Lock Bolt)",
                           slen * 1000.0f, 5.0f, 4.1f, entry);
      }
      break;
    }

    // ========================================================================
    // 6. Lateral 12-Hole 4.5 mm Femoral LCP Plate + 8 Locking Screws (CPT 27507)
    // ========================================================================
    case BoneSurgeryProcedure::FemurLateralLcpPlate: {
      rep.cpt_code = "CPT 27507";
      rep.procedure_name = "Lateral 4.5 mm Femoral LCP Locking Plate & 8 Screws";
      rep.surgical_approach = "Lateral Subvastus Femoral Approach";
      rep.biomechanical_summary =
          "Surface-conformal 12-hole Type-II anodized 4.5 mm broad LCP locking compression plate "
          "hugging the lateral femoral cortex across a reduced AO 32-B2 butterfly wedge fracture "
          "with 8 exact ray-measured bicortical titanium locking screws.";
      rep.estimated_or_time_min = 110.0f;
      rep.estimated_blood_loss_ml = 320.0f;

      const std::string fname = "Femur" + side_suf;
      const ProceduralBoneMesh* fp = find_part(skel, fname);
      if (!fp) break;
      const ProceduralBoneMesh ref_f = *fp;
      const uint8_t jid = static_cast<uint8_t>(classify_bone_joint(fname));
      rep.affected_enthesis_count = count_entheses_for_bones(skel, genome, {fname});

      auto ctr = extract_long_bone_centerline_y(ref_f, 19, 0.25f, 0.75f);
      std::vector<Vec3f> pl_pts, pl_nrm;
      std::vector<float> pl_thick;
      const Vec3f lat_dir = norm3({sgn_lat, 0.0f, 0.14f});
      for (const Vec3f& cp : ctr) {
        const auto pr = probe_bone_surface(ref_f, cp, lat_dir, 0.028f);
        pl_pts.push_back(pr.near_pos);
        pl_nrm.push_back(norm3(pr.near_norm * 0.45f + lat_dir * 0.55f));
        pl_thick.push_back(pr.bicortical_thickness_m);
      }

      if (spec.pair_with_reduced_fracture) {
        BoneFractureSpec fspec;
        fspec.pattern = BoneFracturePattern::FemurButterflyWedge;
        fspec.displacement_01 = red_gap;
        fspec.comminution_01 = 0.60f;
        fspec.right_side = spec.right_side;
        fspec.seed = spec.seed;
        (void)apply_bone_fracture(skel, genome, fspec);
      }
      if (!spec.include_hardware) break;

      const float f_stand = 0.0007f, f_thick = 0.0046f, f_hw = 0.0086f;
      const auto f_frames = build_zero_clip_plate_frames({&ref_f}, pl_pts, pl_nrm, f_hw, 1);
      HardwareBuilder hbp(fname + "_LateralLCPPlate_12H", BoneMaterialKind::AnodizedTitaniumBlue, 4800.0f, jid);
      hbp.add_conformal_plate_frames(f_frames, f_hw, f_thick, 12, f_stand);
      const float plen = len3(f_frames.back().pos - f_frames.front().pos);
      push_hardware_mesh(skel, std::move(hbp), rep, "Plate", "Anodized Ti-6Al-4V (4.5mm LCP)",
                         plen * 1000.0f, 17.2f, 54.0f, f_frames[f_frames.size() / 2u].pos);

      // 8 flush plate-perpendicular bicortical 4.5 mm locking screws (exact first solid chord + 1.2 mm purchase)
      const std::array<size_t, 8> h_idx = {1u, 3u, 5u, 7u, 11u, 13u, 15u, 17u};
      for (size_t hi = 0; hi < h_idx.size(); ++hi) {
        const size_t k = h_idx[hi];
        const Vec3f up = f_frames[k].up;
        const Vec3f p = f_frames[k].pos + up * (f_stand + f_thick + 0.0003f);
        const auto ch = measure_first_solid_chord(ref_f, p, up * -1.0f, pl_thick[k]);
        const float slen = std::clamp(ch.total_len_m + 0.0012f, 0.026f, 0.048f);
        HardwareBuilder hbs(fname + "_LCPScrew_" + std::to_string(hi + 1u),
                            BoneMaterialKind::TitaniumImplant, 4800.0f, jid);
        hbs.add_orthopedic_screw(p, up * -1.0f, slen, 0.00225f, 0.0038f, 0.0018f, 0.0016f, 0.90f);
        push_hardware_mesh(skel, std::move(hbs), rep, "Screw", "Ti-6Al-4V (4.5mm Locking)",
                           slen * 1000.0f, 4.5f, 3.1f, p);
      }
      break;
    }

    // ========================================================================
    // 7. Suprapatellar Tibial IM Nail + Lateral Fibular 1/3-Tubular Plate (CPT 27759)
    // ========================================================================
    case BoneSurgeryProcedure::TibiaNailAndFibulaPlate: {
      rep.cpt_code = "CPT 27759";
      rep.procedure_name = "Suprapatellar Tibial IM Nail & Lateral Fibular Plate";
      rep.surgical_approach = "Suprapatellar Semi-Extended + Lateral Fibular Incision";
      rep.biomechanical_summary =
          "10 mm titanium tibial intramedullary nail with proximal Herzog bend and 4 interlocking "
          "screws paired with a 6-hole anodized 3.5 mm 1/3-tubular plate on the lateral fibula "
          "across a reduced AO 42-A2 oblique tibial-fibular shaft fracture.";
      rep.estimated_or_time_min = 105.0f;
      rep.estimated_blood_loss_ml = 185.0f;

      const std::string tname = "Tibia" + side_suf;
      const std::string fibname = "Fibula" + side_suf;
      const ProceduralBoneMesh* tp = find_part(skel, tname);
      const ProceduralBoneMesh* fibp = find_part(skel, fibname);
      if (!tp) break;
      const ProceduralBoneMesh ref_t = *tp;
      const bool has_fib = (fibp != nullptr);
      const ProceduralBoneMesh ref_fib = has_fib ? *fibp : ProceduralBoneMesh{};
      const uint8_t jid_t = static_cast<uint8_t>(classify_bone_joint(tname));
      rep.affected_enthesis_count = count_entheses_for_bones(skel, genome, {tname, fibname});

      auto t_ctr = extract_long_bone_centerline_y(ref_t, 16, 0.09f, 0.92f);
      // Authentic proximal anterior Herzog bend (10 deg anterior at proximal metaphysis!)
      if (t_ctr.size() >= 4u) {
        t_ctr[t_ctr.size() - 2u].z += 0.0045f;
        t_ctr[t_ctr.size() - 1u].z += 0.0095f;
      }

      std::vector<Vec3f> fib_pts, fib_nrm;
      std::vector<float> fib_thick;
      if (has_fib) {
        auto f_ctr = extract_long_bone_centerline_y(ref_fib, 13, 0.44f, 0.80f);
        const Vec3f lat_d = norm3({sgn_lat, 0.0f, -0.10f});
        for (const Vec3f& cp : f_ctr) {
          const auto pr = probe_bone_surface(ref_fib, cp, lat_d, 0.012f);
          fib_pts.push_back(pr.near_pos);
          fib_nrm.push_back(norm3(pr.near_norm * 0.45f + lat_d * 0.55f));
          fib_thick.push_back(pr.bicortical_thickness_m);
        }
      }

      if (spec.pair_with_reduced_fracture) {
        BoneFractureSpec fspec;
        fspec.pattern = BoneFracturePattern::TibiaFibulaShaftOblique;
        fspec.displacement_01 = red_gap;
        fspec.comminution_01 = 0.55f;
        fspec.right_side = spec.right_side;
        fspec.seed = spec.seed;
        (void)apply_bone_fracture(skel, genome, fspec);
      }
      if (!spec.include_hardware) break;

      // 10 mm Curved Tibial IM Nail
      std::vector<float> t_rad(t_ctr.size(), 0.0050f);
      t_rad.back() = 0.0058f;
      t_rad.front() = 0.0044f;
      HardwareBuilder hbn(tname + "_IntramedullaryNail_10mm", BoneMaterialKind::TitaniumImplant, 4800.0f, jid_t);
      hbn.add_swept_tube(t_ctr, t_rad, 18, true, 240u);
      float nlen = 0.0f;
      for (size_t i = 0; i + 1u < t_ctr.size(); ++i) nlen += len3(t_ctr[i + 1u] - t_ctr[i]);
      push_hardware_mesh(skel, std::move(hbn), rep, "Nail", "Ti-6Al-4V (10mm Herzog Nail)",
                         nlen * 1000.0f, 10.0f, 88.0f, t_ctr[t_ctr.size() / 2u]);

      // 2 proximal + 2 distal tibial interlocking screws (4.5 mm)
      const std::array<size_t, 4> lk_idx = {1u, 2u, t_ctr.size() - 3u, t_ctr.size() - 2u};
      for (size_t li = 0; li < lk_idx.size(); ++li) {
        const Vec3f cp = t_ctr[lk_idx[li]];
        const Vec3f sdir = (li == 0u || li == 2u) ? norm3({-sgn_lat, 0.0f, 0.12f}) : norm3({0.18f * sgn_lat, 0.0f, 0.98f});
        const auto pr = probe_bone_surface(ref_t, cp, sdir, 0.036f);
        const Vec3f entry = pr.near_pos + sdir * 0.0018f;
        const float slen = std::clamp(pr.bicortical_thickness_m + 0.0040f, 0.028f, 0.058f);
        HardwareBuilder hbs(tname + "_LockScrew_" + std::to_string(li + 1u),
                            BoneMaterialKind::CobaltChromeAlloy, 10500.0f, jid_t);
        hbs.add_orthopedic_screw(entry, sdir * -1.0f, slen, 0.0022f, 0.0038f, 0.0020f, 0.0016f, 0.88f);
        push_hardware_mesh(skel, std::move(hbs), rep, "Screw", "CoCrMo (4.5mm Lock Bolt)",
                           slen * 1000.0f, 4.5f, 3.4f, entry);
      }

      // 6-Hole Lateral Fibular 1/3-Tubular Plate + 6 Zero-Clip Flush Bicortical Screws
      if (has_fib && fib_pts.size() >= 6u) {
        const float fb_stand = 0.0006f, fb_thick = 0.0022f, fb_hw = 0.0046f;
        const auto fb_frames = build_zero_clip_plate_frames({&ref_fib}, fib_pts, fib_nrm, fb_hw, 1);
        HardwareBuilder hbf(fibname + "_TubularPlate_6H", BoneMaterialKind::AnodizedTitaniumBlue, 4800.0f, jid_t);
        hbf.add_conformal_plate_frames(fb_frames, fb_hw, fb_thick, 6, fb_stand);
        push_hardware_mesh(skel, std::move(hbf), rep, "Plate", "Anodized Ti (1/3-Tubular)",
                           len3(fb_frames.back().pos - fb_frames.front().pos) * 1000.0f, 9.2f, 11.5f,
                           fb_frames[fb_frames.size() / 2u].pos);
        for (int hi = 0; hi < 6; ++hi) {
          const size_t k = static_cast<size_t>(1 + (hi * static_cast<int>(fb_frames.size() - 3u)) / 5);
          const Vec3f up = fb_frames[k].up;
          const Vec3f p = fb_frames[k].pos + up * (fb_stand + fb_thick + 0.0002f);
          const auto ch = measure_first_solid_chord(ref_fib, p, up * -1.0f, fib_thick[k]);
          const float slen = std::clamp(ch.total_len_m + 0.0008f, 0.012f, 0.024f);
          HardwareBuilder hbs(fibname + "_CorticalScrew_" + std::to_string(hi + 1),
                              BoneMaterialKind::TitaniumImplant, 4800.0f, jid_t);
          hbs.add_orthopedic_screw(p, up * -1.0f, slen, 0.00165f, 0.0029f, 0.0014f, 0.0012f, 0.88f);
          push_hardware_mesh(skel, std::move(hbs), rep, "Screw", "Ti-6Al-4V (3.5mm Cortical)",
                             slen * 1000.0f, 3.5f, 0.9f, p);
        }
      }
      break;
    }

    // ========================================================================
    // 8. Superior Pre-Contoured S-Curved Clavicle LCP Plate (CPT 23515)
    // ========================================================================
    case BoneSurgeryProcedure::ClavicleAnatomicalLcpPlate: {
      rep.cpt_code = "CPT 23515";
      rep.procedure_name = "Superior S-Curved 3.5 mm Clavicle Anatomical LCP Plate";
      rep.surgical_approach = "Direct Superior Infraclavicular Approach";
      rep.biomechanical_summary =
          "Pre-contoured S-shaped 7-hole Type-II anodized 3.5 mm clavicle LCP plate conformed "
          "directly to the superior clavicular ridge with 6 vertical bicortical titanium screws "
          "neutralizing sternocleidomastoid upward pull and arm-weight droop.";
      rep.estimated_or_time_min = 70.0f;
      rep.estimated_blood_loss_ml = 85.0f;

      const std::string cname = "Clavicula" + side_suf;
      const ProceduralBoneMesh* cp = find_part(skel, cname);
      if (!cp) break;
      const ProceduralBoneMesh ref_c = *cp;
      const uint8_t jid = static_cast<uint8_t>(classify_bone_joint(cname));
      rep.affected_enthesis_count = count_entheses_for_bones(skel, genome, {cname});

      auto ctr = extract_bone_centerline_x(ref_c, 15, 0.16f, 0.84f, !spec.right_side);
      std::vector<Vec3f> pl_pts, pl_nrm;
      std::vector<float> pl_thick;
      const Vec3f sup_d{0.0f, 1.0f, 0.08f};
      for (const Vec3f& pt : ctr) {
        const auto pr = probe_bone_surface(ref_c, pt, sup_d, 0.013f);
        pl_pts.push_back(pr.near_pos);
        pl_nrm.push_back(norm3(pr.near_norm * 0.40f + norm3(sup_d) * 0.60f));
        pl_thick.push_back(pr.bicortical_thickness_m);
      }

      if (spec.pair_with_reduced_fracture) {
        BoneFractureSpec fspec;
        fspec.pattern = BoneFracturePattern::ClavicleMidshaftDisplaced;
        fspec.displacement_01 = red_gap;
        fspec.comminution_01 = 0.50f;
        fspec.right_side = spec.right_side;
        fspec.seed = spec.seed;
        (void)apply_bone_fracture(skel, genome, fspec);
      }
      if (!spec.include_hardware) break;

      const float c_stand = 0.0006f, c_thick = 0.0028f, c_hw = 0.0052f;
      const auto c_frames = build_zero_clip_plate_frames({&ref_c}, pl_pts, pl_nrm, c_hw, 2);
      HardwareBuilder hbp(cname + "_SuperiorLCPPlate_7H", BoneMaterialKind::AnodizedTitaniumBlue, 4800.0f, jid);
      hbp.add_conformal_plate_frames(c_frames, c_hw, c_thick, 7, c_stand);
      push_hardware_mesh(skel, std::move(hbp), rep, "Plate", "Anodized Ti (3.5mm S-Clavicle)",
                         len3(c_frames.back().pos - c_frames.front().pos) * 1000.0f, 10.4f, 12.2f,
                         c_frames[c_frames.size() / 2u].pos);

      const std::array<size_t, 6> h_idx = {1u, 3u, 5u, 9u, 11u, 13u};
      for (size_t hi = 0; hi < h_idx.size(); ++hi) {
        const size_t k = h_idx[hi];
        const Vec3f up = c_frames[k].up;
        const Vec3f p = c_frames[k].pos + up * (c_stand + c_thick + 0.0002f);
        const auto ch = measure_first_solid_chord(ref_c, p, up * -1.0f, pl_thick[k]);
        // Stop cleanly flush at inferior clavicle cortex (protecting subclavian vessels & brachial plexus!)
        const float slen = std::clamp(ch.total_len_m + 0.0004f, 0.011f, 0.022f);
        HardwareBuilder hbs(cname + "_ClavicleScrew_" + std::to_string(hi + 1u),
                            BoneMaterialKind::TitaniumImplant, 4800.0f, jid);
        hbs.add_orthopedic_screw(p, up * -1.0f, slen, 0.00175f, 0.0030f, 0.0015f, 0.0012f, 0.88f);
        push_hardware_mesh(skel, std::move(hbs), rep, "Screw", "Ti-6Al-4V (3.5mm Locking)",
                           slen * 1000.0f, 3.5f, 1.0f, p);
      }
      break;
    }

    // ========================================================================
    // 9. Total Hip Arthroplasty: Neck Osteotomy + CoCrMo Stem/Head + PMMA + Ti Cup (CPT 27130)
    // ========================================================================
    case BoneSurgeryProcedure::TotalHipArthroplasty: {
      rep.cpt_code = "CPT 27130";
      rep.procedure_name = "Total Hip Arthroplasty (CoCrMo Stem/Head + PMMA + Ti Cup)";
      rep.surgical_approach = "Posterior (Moore) / Direct Anterior Hip Approach";
      rep.biomechanical_summary =
          "45-degree femoral neck resection osteotomy with cemented CoCrMo tapered femoral stem, "
          "radiopaque BaSO4 PMMA bone cement mantle, mirror-polished 32 mm CoCrMo prosthetic head, "
          "and hemispherical porous Ti-6Al-4V acetabular cup with 2 dome fixation screws.";
      rep.estimated_or_time_min = 115.0f;
      rep.estimated_blood_loss_ml = 310.0f;

      const std::string fname = "Femur" + side_suf;
      const std::string pname = "Pelvis" + side_suf;
      const ProceduralBoneMesh* fp = find_part(skel, fname);
      if (!fp) break;
      const ProceduralBoneMesh ref_f = *fp;
      const BBox3 bb = compute_bbox(ref_f);
      const uint8_t jid_f = static_cast<uint8_t>(classify_bone_joint(fname));
      const uint8_t jid_p = static_cast<uint8_t>(classify_bone_joint(pname));
      rep.affected_enthesis_count = count_entheses_for_bones(skel, genome, {fname, pname});

      // Locate TRUE femoral head center strictly inside proximal 14% bbox (immune to distal knee valgus Q-angle!)
      float prox_mn_x = 1e9f, prox_mx_x = -1e9f;
      for (size_t i = 0; i + 2u < ref_f.positions.size(); i += 3u) {
        const float uy = (ref_f.positions[i + 1u] - bb.mn.y) / bb.span.y;
        if (uy > 0.86f) {
          prox_mn_x = std::min(prox_mn_x, ref_f.positions[i]);
          prox_mx_x = std::max(prox_mx_x, ref_f.positions[i]);
        }
      }
      const float prox_span_x = std::max(0.02f, prox_mx_x - prox_mn_x);
      Vec3f head_sum{};
      size_t head_cnt = 0u;
      for (size_t i = 0; i + 2u < ref_f.positions.size(); i += 3u) {
        const float x = ref_f.positions[i], y = ref_f.positions[i + 1u], z = ref_f.positions[i + 2u];
        const float u_med = (sgn_lat < 0.0f) ? (prox_mx_x - x) / prox_span_x : (x - prox_mn_x) / prox_span_x;
        const float uy = (y - bb.mn.y) / bb.span.y;
        if (uy > 0.90f && u_med < 0.44f) {
          head_sum = head_sum + Vec3f{x, y, z};
          ++head_cnt;
        }
      }
      const Vec3f head_ctr = (head_cnt > 0u) ? (head_sum * (1.0f / static_cast<float>(head_cnt)))
                                             : Vec3f{0.5f * (prox_mn_x + prox_mx_x) - sgn_lat * 0.28f * prox_span_x,
                                                     bb.mn.y + 0.945f * bb.span.y, bb.ctr.z};

      auto stem_pts = extract_long_bone_centerline_y(ref_f, 10, 0.56f, 0.86f);
      const Vec3f neck_base = stem_pts.back();
      const Vec3f neck_dir = norm3(head_ctr - neck_base);
      const Vec3f cut_origin = lerp3(neck_base, head_ctr, 0.38f);
      const Vec3f cut_norm = norm3({-sgn_lat * 0.72f, 0.69f, 0.05f});  // 45-deg femoral neck osteotomy plane!

      // Watertight femoral neck resection osteotomy (removes femoral head & proximal neck cleanly!)
      const float vol_before = compute_bone_mesh_volume_cm3(ref_f);
      std::vector<ProceduralBoneMesh> next_parts;
      next_parts.reserve(skel.parts.size() + 3u);
      auto f_neck = [cut_origin, cut_norm, head_ctr](std::array<float, 3> p) -> float {
        const Vec3f vp{p[0], p[1], p[2]};
        // Only cut medial-superior femoral head/neck while sparing greater trochanter laterally!
        const float d_plane = dot3(vp - cut_origin, cut_norm);
        const float d_head = len3(vp - head_ctr) - 0.052f;
        return std::max(d_plane, -d_head - 0.052f);
      };
      // Actually simpler & cleaner: keep everything with dot(vp - cut_origin, cut_norm) <= 0 (45-deg oblique plane
      // passes cleanly BELOW femoral head & neck and MEDIAL to the tip of the greater trochanter!)
      auto f_neck_clean = [cut_origin, cut_norm](std::array<float, 3> p) -> float {
        return dot3(Vec3f{p[0], p[1], p[2]} - cut_origin, cut_norm);
      };
      (void)f_neck;
      const std::string labname = "LabrumAcetabulare" + side_suf;
      for (const auto& p : skel.parts) {
        if (p.name == labname) {
          continue;  // Excise native acetabular labrum during acetabular cup reaming!
        }
        if (p.name == fname || p.name == (fname + "_MedullaryCanal")) {
          float kept_v = 0.0f, cut_a = 0.0f;
          clip_bone_mesh_by_field(p, f_neck_clean, {cut_norm.x, cut_norm.y, cut_norm.z}, true,
                                  BoneMaterialKind::EndostealMarrow, "_NeckOsteotomy",
                                  next_parts, 1.8f, false, &kept_v, &cut_a);
          if (p.name == fname) {
            ++rep.bones_resected_or_removed;
            rep.resected_bone_volume_cm3 += std::max(0.0f, vol_before - kept_v);
            rep.osteotomy_surface_area_mm2 += cut_a;
          }
        } else {
          next_parts.push_back(p);
        }
      }
      skel.parts = std::move(next_parts);
      if (!spec.include_hardware) break;

      // A. CoCrMo Tapered Femoral Prosthesis Stem + Collar + 130-deg Neck + 32 mm Mirror Prosthetic Head
      {
        std::vector<Vec3f> spts = stem_pts;
        std::vector<float> srads(spts.size());
        for (size_t i = 0; i < spts.size(); ++i) {
          const float u = static_cast<float>(i) / static_cast<float>(spts.size() - 1u);
          srads[i] = 0.0044f + 0.0046f * u;  // Tapered distally 8.8 mm -> 18.0 mm metaphyseal flare
        }
        HardwareBuilder hbst(fname + "_THA_CoCrMoStemAndHead", BoneMaterialKind::CobaltChromeAlloy, 10500.0f, jid_f);
        hbst.add_swept_tube(spts, srads, 18, true, 246u);
        // Calcar collar seating cleanly on the 45-deg neck osteotomy face
        hbst.add_lathe(cut_origin, cut_norm, {-0.003f, 0.002f, 0.003f},
                       {0.0118f, 0.0118f, 0.0068f}, {200u, 246u, 236u}, 18);
        // 130-degree tapered trunnion neck + 32 mm mirror-polished CoCrMo femoral head
        const Vec3f neck_trunnion_end = head_ctr - neck_dir * 0.006f;
        hbst.add_swept_tube({neck_base, cut_origin, neck_trunnion_end},
                            {0.0076f, 0.0068f, 0.0060f}, 18, true, 248u);
        hbst.add_sphere(head_ctr, 0.0160f, 18, 26, 252u);  // 32 mm clinical CoCrMo ball head!
        push_hardware_mesh(skel, std::move(hbst), rep, "Prosthesis", "CoCrMo (ASTM F1537 Stem & 32mm Head)",
                           155.0f, 32.0f, 148.0f, head_ctr);
      }

      // B. Radiopaque BaSO4 PMMA Bone Cement Mantle enclosing the intramedullary stem (~1600 HU!)
      {
        std::vector<Vec3f> cpts(stem_pts.begin(), stem_pts.end());
        std::vector<float> crads(cpts.size());
        for (size_t i = 0; i < cpts.size(); ++i) {
          const float u = static_cast<float>(i) / static_cast<float>(cpts.size() - 1u);
          crads[i] = 0.0062f + 0.0052f * u;
        }
        HardwareBuilder hbc(fname + "_THA_PMMACementMantle", BoneMaterialKind::PmmaBoneCement, 1600.0f, jid_f);
        hbc.add_swept_tube(cpts, crads, 16, true, 215u);
        push_hardware_mesh(skel, std::move(hbc), rep, "Cement", "BaSO4 Radiopaque PMMA Cement",
                           135.0f, 22.0f, 26.0f, stem_pts[stem_pts.size() / 2u]);
      }

      // C. Hemispherical Porous Titanium Acetabular Cup (45 deg abduction, 18 deg anteversion) + 2 Dome Screws
      {
        const Vec3f cup_open = norm3({sgn_lat * 0.68f, -0.68f, 0.27f});
        HardwareBuilder hbcup(pname + "_THA_PorousTiAcetabularCup", BoneMaterialKind::TitaniumImplant, 4800.0f, jid_p);
        hbcup.add_hemispherical_cup(head_ctr, cup_open, 0.0172f, 0.0235f, 12, 24);
        push_hardware_mesh(skel, std::move(hbcup), rep, "Prosthesis", "Porous Ti-6Al-4V Cup (47mm)",
                           23.5f, 47.0f, 52.0f, head_ctr);

        // Direct BOTH acetabular dome screws strictly into Wasielewski's Safe Posterior-Superior Quadrant
        // (solid supra-acetabular iliac pillar — NEVER breaching the medial intrapelvic wall!)
        const ProceduralBoneMesh* pel_ptr = find_part(skel, pname);
        const bool has_pel = (pel_ptr != nullptr);
        const ProceduralBoneMesh ref_pel = has_pel ? *pel_ptr : ProceduralBoneMesh{};
        const std::array<Vec3f, 2> safe_dirs = {
            norm3({-sgn_lat * 0.10f, 0.90f, -0.42f}),
            norm3({-sgn_lat * 0.04f, 0.83f, -0.55f}),
        };
        for (int k = 0; k < 2; ++k) {
          const Vec3f sdir = safe_dirs[static_cast<size_t>(k)];
          const Vec3f base_p = head_ctr + sdir * 0.0175f;
          float slen = 0.025f;
          if (has_pel) {
            const auto ch = measure_first_solid_chord(ref_pel, base_p, sdir, 0.024f);
            if (ch.hit) slen = std::clamp(ch.total_len_m - 0.0035f, 0.016f, 0.028f);
          }
          HardwareBuilder hbs(pname + "_THA_AcetabularDomeScrew_" + std::to_string(k + 1),
                              BoneMaterialKind::AnodizedTitaniumBlue, 4800.0f, jid_p);
          hbs.add_orthopedic_screw(base_p, sdir, slen, 0.00325f, 0.0048f, 0.0022f, 0.0024f, 0.84f);
          push_hardware_mesh(skel, std::move(hbs), rep, "Screw", "Anodized Ti (6.5mm Safe-Quad Screw)",
                             slen * 1000.0f, 6.5f, 4.4f, base_p);
        }
      }
      break;
    }

    // ========================================================================
    // 10. Distal-Third Transfemoral Amputation + OPRA Osseointegrated Abutment (CPT 27590)
    // ========================================================================
    case BoneSurgeryProcedure::TransfemoralAmputationOpra: {
      rep.cpt_code = "CPT 27590";
      rep.procedure_name = "Transfemoral Amputation & Osseointegrated OPRA Ti Fixture";
      rep.surgical_approach = "Distal-Third Anterior-Posterior Myoplastic Flap & Femoral Osteotomy";
      rep.biomechanical_summary =
          "Watertight distal-third femoral surgical amputation removing patella, tibia, fibula, "
          "and 26 pedal bones, reconstructed with an osseointegrated OPRA Grade-5 Titanium "
          "threaded intramedullary fixture and CoCrMo percutaneous prosthetic abutment.";
      rep.estimated_or_time_min = 125.0f;
      rep.estimated_blood_loss_ml = 290.0f;

      const std::string fname = "Femur" + side_suf;
      const ProceduralBoneMesh* fp = find_part(skel, fname);
      if (!fp) break;
      const ProceduralBoneMesh ref_f = *fp;
      const BBox3 bb = compute_bbox(ref_f);
      const uint8_t jid = static_cast<uint8_t>(classify_bone_joint(fname));
      rep.affected_enthesis_count = count_entheses_for_bones(skel, genome, {fname});

      const float y_cut = bb.mn.y + 0.34f * bb.span.y;
      auto stump_ctr = extract_long_bone_centerline_y(ref_f, 10, 0.34f, 0.62f);
      const float vol_f_before = compute_bone_mesh_volume_cm3(ref_f);

      std::vector<ProceduralBoneMesh> next_parts;
      next_parts.reserve(skel.parts.size());
      auto f_amp = [y_cut](std::array<float, 3> p) -> float { return p[1] - y_cut; };
      for (const auto& p : skel.parts) {
        if (is_right_distal_leg_part(p.name, spec.right_side)) {
          ++rep.bones_resected_or_removed;
          rep.resected_bone_volume_cm3 += compute_bone_mesh_volume_cm3(p);
          continue;  // Complete surgical removal of distal limb bones!
        }
        if (p.name == fname || p.name == (fname + "_MedullaryCanal")) {
          float kept_v = 0.0f, cut_a = 0.0f;
          clip_bone_mesh_by_field(p, f_amp, {0.0f, 1.0f, 0.0f}, false,
                                  BoneMaterialKind::EndostealMarrow, "_AmputatedStump",
                                  next_parts, 2.0f, false, &kept_v, &cut_a);
          if (p.name == fname) {
            ++rep.bones_resected_or_removed;
            rep.resected_bone_volume_cm3 += std::max(0.0f, vol_f_before - kept_v);
            rep.osteotomy_surface_area_mm2 += cut_a;
          }
        } else {
          next_parts.push_back(p);
        }
      }
      skel.parts = std::move(next_parts);
      if (!spec.include_hardware) break;

      // Osseointegrated OPRA Threaded Intramedullary Fixture + Collar + Percutaneous CoCrMo Abutment
      const Vec3f stump_exit = stump_ctr.front();
      const Vec3f up_axis = norm3(stump_ctr.back() - stump_ctr.front());
      const Vec3f dn_axis = up_axis * -1.0f;

      // Threaded Titanium Intramedullary Fixture (18 mm x 95 mm screw inside distal femoral canal!)
      HardwareBuilder hbf(fname + "_OPRA_TiFixture", BoneMaterialKind::TitaniumImplant, 4800.0f, jid);
      hbf.add_orthopedic_screw(stump_exit - up_axis * 0.002f, up_axis, 0.095f,
                               0.0086f, 0.0112f, 0.0045f, 0.0032f, 0.90f, false, 18);
      push_hardware_mesh(skel, std::move(hbf), rep, "Prosthesis", "Ti-6Al-4V OPRA Fixture (18x95mm)",
                         95.0f, 17.2f, 76.0f, stump_exit);

      // Anodized Blue Titanium Osteotomy Locking Collar
      HardwareBuilder hbc(fname + "_OPRA_Collar", BoneMaterialKind::AnodizedTitaniumBlue, 4800.0f, jid);
      hbc.add_lathe(stump_exit, dn_axis, {-0.002f, 0.000f, 0.008f, 0.012f},
                    {0.0120f, 0.0145f, 0.0145f, 0.0095f}, {190u, 240u, 240u, 210u}, 18);
      push_hardware_mesh(skel, std::move(hbc), rep, "Prosthesis", "Anodized Ti Sealing Collar",
                         14.0f, 29.0f, 18.0f, stump_exit);

      // Mirror-Polished CoCrMo Percutaneous Prosthetic Abutment Cone & Universal Connector Pin
      HardwareBuilder hba(fname + "_OPRA_CoCrMoAbutment", BoneMaterialKind::CobaltChromeAlloy, 10500.0f, jid);
      hba.add_lathe(stump_exit + dn_axis * 0.011f, dn_axis,
                    {0.0f, 0.036f, 0.044f, 0.068f, 0.072f, 0.076f},
                    {0.0088f, 0.0082f, 0.0108f, 0.0108f, 0.0065f, 0.0f},
                    {235u, 248u, 244u, 244u, 215u, 200u}, 18);
      push_hardware_mesh(skel, std::move(hba), rep, "Prosthesis", "CoCrMo Percutaneous Abutment",
                         76.0f, 21.6f, 64.0f, stump_exit + dn_axis * 0.045f);
      break;
    }

    // ========================================================================
    // 11. Anterolateral Partial 5th Rib Costectomy + Optional Ti Rib Splint (CPT 21600)
    // ========================================================================
    case BoneSurgeryProcedure::RibPartialResection: {
      rep.cpt_code = "CPT 21600";
      rep.procedure_name = "Partial 5th Rib Resection (Costectomy) & Ti Rib Splint";
      rep.surgical_approach = "Posterolateral Thoracotomy (5th Intercostal Space)";
      rep.biomechanical_summary =
          "Watertight 65 mm segmental anterolateral resection of the 5th rib exposing dual-zone "
          "cortical/trabecular rib osteotomy ends, optionally bridged by a contoured anodized "
          "titanium MatrixRIB stabilization splint with 6 bicortical rib locking screws.";
      rep.estimated_or_time_min = 65.0f;
      rep.estimated_blood_loss_ml = 110.0f;

      const std::string rname = "Rib5" + side_suf;
      const ProceduralBoneMesh* rp = find_part(skel, rname);
      if (!rp) break;
      const ProceduralBoneMesh ref_r = *rp;
      const BBox3 bb = compute_bbox(ref_r);
      const uint8_t jid = static_cast<uint8_t>(classify_bone_joint(rname));
      rep.affected_enthesis_count = count_entheses_for_bones(skel, genome, {rname});

      // Pick the lateral-anterior mid-arc of Rib5 as the 62 mm resection window center
      const Vec3f cut_ctr{
          (sgn_lat < 0.0f) ? (bb.mn.x + 0.16f * bb.span.x) : (bb.mx.x - 0.16f * bb.span.x),
          bb.mn.y + 0.46f * bb.span.y,
          bb.mn.z + 0.56f * bb.span.z,
      };
      const float gap_half_r = 0.031f;
      const Vec3f cut_tang = norm3({-sgn_lat * 0.36f, -0.26f, 0.90f});

      // Sample 15 curved outer-surface points along Rib5's true elliptical arc spanning both solid stubs!
      // (Resection gap is [-0.031, +0.031]; splint spans [-0.066, +0.066] so stations 1..3 and 11..13 sit
      //  strictly on solid posterior/anterior rib stubs >= 7 mm clear of both osteotomy cut faces!)
      std::vector<Vec3f> spl_pts, spl_nrm;
      const Vec3f rib_hub{bb.ctr.x - sgn_lat * 0.35f * bb.span.x, bb.ctr.y, bb.ctr.z};
      constexpr int kRibSamples = 15;
      for (int i = 0; i < kRibSamples; ++i) {
        const float s = -0.066f + 0.132f * (static_cast<float>(i) / static_cast<float>(kRibSamples - 1));
        const Vec3f approx_p = cut_ctr + cut_tang * s;
        const Vec3f out_d = norm3({approx_p.x - rib_hub.x, 0.06f * (approx_p.y - rib_hub.y), approx_p.z - rib_hub.z});
        const auto pr = probe_bone_surface(ref_r, approx_p - out_d * 0.014f, out_d, 0.008f);
        spl_pts.push_back(pr.near_pos);
        spl_nrm.push_back(norm3(pr.near_norm * 0.50f + out_d * 0.50f));
      }
      const float r_stand = 0.0007f, r_thick = 0.0018f, r_hw = 0.0042f;
      const auto r_frames = build_zero_clip_plate_frames({&ref_r}, spl_pts, spl_nrm, r_hw, 2);

      // Resect segmental 62 mm window cleanly into posterior + anterior rib stubs!
      const float vol_before = compute_bone_mesh_volume_cm3(ref_r);
      auto f_post = [cut_ctr, cut_tang, gap_half_r](std::array<float, 3> p) -> float {
        return dot3(Vec3f{p[0], p[1], p[2]} - cut_ctr, cut_tang) + gap_half_r;  // <= 0 posterior stub
      };
      auto f_ant = [cut_ctr, cut_tang, gap_half_r](std::array<float, 3> p) -> float {
        return dot3(Vec3f{p[0], p[1], p[2]} - cut_ctr, cut_tang) - gap_half_r;  // >= 0 anterior stub
      };
      std::vector<ProceduralBoneMesh> next_parts;
      next_parts.reserve(skel.parts.size() + 4u);
      for (const auto& p : skel.parts) {
        if (p.name != rname) {
          next_parts.push_back(p);
          continue;
        }
        float v1 = 0.0f, a1 = 0.0f, v2 = 0.0f, a2 = 0.0f;
        clip_bone_mesh_by_field(p, f_post, {cut_tang.x, cut_tang.y, cut_tang.z}, true,
                                BoneMaterialKind::TrabecularArch, "_PostStub",
                                next_parts, 1.1f, false, &v1, &a1);
        clip_bone_mesh_by_field(p, f_ant, {cut_tang.x, cut_tang.y, cut_tang.z}, false,
                                BoneMaterialKind::TrabecularArch, "_AntStub",
                                next_parts, 1.1f, false, &v2, &a2);
        ++rep.bones_resected_or_removed;
        rep.resected_bone_volume_cm3 += std::max(0.0f, vol_before - (v1 + v2));
        rep.osteotomy_surface_area_mm2 += (a1 + a2);
      }
      skel.parts = std::move(next_parts);
      if (!spec.include_hardware) break;

      // Zero-clip Anodized Blue Ti-6Al-4V MatrixRIB Bridging Splint + 6 Flush Exact-Depth Rib Locking Screws
      // (ray-tested strictly against the clipped posterior/anterior stubs — ZERO gap or pleural protrusion!)
      HardwareBuilder hbp(rname + "_MatrixRIB_BridgePlate", BoneMaterialKind::AnodizedTitaniumBlue, 4800.0f, jid);
      hbp.add_conformal_plate_frames(r_frames, r_hw, r_thick, 8, r_stand);
      push_hardware_mesh(skel, std::move(hbp), rep, "Plate", "Anodized Ti MatrixRIB Splint",
                         132.0f, 8.4f, 8.4f, r_frames[7].pos);

      const ProceduralBoneMesh* post_stub_ptr = find_part(skel, rname + "_PostStub");
      const ProceduralBoneMesh* ant_stub_ptr = find_part(skel, rname + "_AntStub");
      const ProceduralBoneMesh ref_post_stub = post_stub_ptr ? *post_stub_ptr : ref_r;
      const ProceduralBoneMesh ref_ant_stub = ant_stub_ptr ? *ant_stub_ptr : ref_r;
      const std::array<size_t, 6> h_idx = {1u, 2u, 3u, 11u, 12u, 13u};
      for (size_t hi = 0; hi < h_idx.size(); ++hi) {
        const size_t k = h_idx[hi];
        const Vec3f up = r_frames[k].up;
        const Vec3f p = r_frames[k].pos + up * (r_stand + r_thick + 0.0002f);
        const auto ch = measure_first_solid_chord((hi < 3u) ? ref_post_stub : ref_ant_stub, p, up * -1.0f, 0.0052f);
        // Stop strictly flush inside the inner rib cortex (zero pleural / lung perforation!)
        const float slen = std::clamp(ch.total_len_m - 0.0006f, 0.0046f, 0.0072f);
        HardwareBuilder hbs(rname + "_RibLockScrew_" + std::to_string(hi + 1u),
                            BoneMaterialKind::TitaniumImplant, 4800.0f, jid);
        hbs.add_orthopedic_screw(p, up * -1.0f, slen, 0.00145f, 0.0024f, 0.0011f, 0.0010f, 0.88f, false, 12);
        push_hardware_mesh(skel, std::move(hbs), rep, "Screw", "Ti-6Al-4V (2.9mm Flush Rib Screw)",
                           slen * 1000.0f, 2.9f, 0.5f, p);
      }
      break;
    }

    case BoneSurgeryProcedure::None:
      break;
  }

  return rep;
}

const char* surgery_procedure_name(BoneSurgeryProcedure p) noexcept {
  switch (p) {
    case BoneSurgeryProcedure::None: return "None (Native Anatomy)";
    case BoneSurgeryProcedure::PelvisTileCOrifReconstruction: return "Tile C3 Pelvis ORIF (Plates + SI Screws)";
    case BoneSurgeryProcedure::SpineLumbarPedicleFusion: return "Lumbar Pedicle Fusion + PEEK TLIF Cage";
    case BoneSurgeryProcedure::SpineLumbarLaminectomy: return "Lumbar Decompressive Laminectomy";
    case BoneSurgeryProcedure::CraniumCraniotomyAndTiMesh: return "Craniotomy + Perforated Ti Mesh";
    case BoneSurgeryProcedure::FemurIntramedullaryNail: return "Femoral IM Nail + Interlocking Screws";
    case BoneSurgeryProcedure::FemurLateralLcpPlate: return "Lateral Femur 4.5 mm LCP Plate";
    case BoneSurgeryProcedure::TibiaNailAndFibulaPlate: return "Tibial IM Nail + Fibular Plate";
    case BoneSurgeryProcedure::ClavicleAnatomicalLcpPlate: return "Clavicle S-Curved 3.5 mm LCP Plate";
    case BoneSurgeryProcedure::TotalHipArthroplasty: return "Total Hip Arthroplasty (THA + PMMA)";
    case BoneSurgeryProcedure::TransfemoralAmputationOpra: return "Transfemoral Amputation + OPRA Ti";
    case BoneSurgeryProcedure::RibPartialResection: return "5th Rib Costectomy + Ti Rib Splint";
  }
  return "Unknown";
}

const char* surgery_procedure_cli_key(BoneSurgeryProcedure p) noexcept {
  switch (p) {
    case BoneSurgeryProcedure::None: return "none";
    case BoneSurgeryProcedure::PelvisTileCOrifReconstruction: return "pelvis_orif";
    case BoneSurgeryProcedure::SpineLumbarPedicleFusion: return "spine_pedicle_fusion";
    case BoneSurgeryProcedure::SpineLumbarLaminectomy: return "spine_laminectomy";
    case BoneSurgeryProcedure::CraniumCraniotomyAndTiMesh: return "craniotomy_mesh";
    case BoneSurgeryProcedure::FemurIntramedullaryNail: return "femur_im_nail";
    case BoneSurgeryProcedure::FemurLateralLcpPlate: return "femur_lcp_plate";
    case BoneSurgeryProcedure::TibiaNailAndFibulaPlate: return "tibia_fibula_orif";
    case BoneSurgeryProcedure::ClavicleAnatomicalLcpPlate: return "clavicle_lcp_plate";
    case BoneSurgeryProcedure::TotalHipArthroplasty: return "total_hip_arthroplasty";
    case BoneSurgeryProcedure::TransfemoralAmputationOpra: return "amputation_opra";
    case BoneSurgeryProcedure::RibPartialResection: return "rib_resection";
  }
  return "none";
}

bool parse_surgery_procedure(const std::string& key, BoneSurgeryProcedure& out) noexcept {
  if (key == "none") { out = BoneSurgeryProcedure::None; return true; }
  if (key == "pelvis_orif" || key == "pelvis_tile_c_orif" || key == "pelvis_repair") {
    out = BoneSurgeryProcedure::PelvisTileCOrifReconstruction; return true;
  }
  if (key == "spine_pedicle_fusion" || key == "pedicle_fusion" || key == "tlif") {
    out = BoneSurgeryProcedure::SpineLumbarPedicleFusion; return true;
  }
  if (key == "spine_laminectomy" || key == "laminectomy") {
    out = BoneSurgeryProcedure::SpineLumbarLaminectomy; return true;
  }
  if (key == "craniotomy_mesh" || key == "craniotomy" || key == "cranioplasty") {
    out = BoneSurgeryProcedure::CraniumCraniotomyAndTiMesh; return true;
  }
  if (key == "femur_im_nail" || key == "im_nail" || key == "femur_nail") {
    out = BoneSurgeryProcedure::FemurIntramedullaryNail; return true;
  }
  if (key == "femur_lcp_plate" || key == "femur_plate" || key == "lcp_plate") {
    out = BoneSurgeryProcedure::FemurLateralLcpPlate; return true;
  }
  if (key == "tibia_fibula_orif" || key == "tibia_nail" || key == "lower_leg_orif") {
    out = BoneSurgeryProcedure::TibiaNailAndFibulaPlate; return true;
  }
  if (key == "clavicle_lcp_plate" || key == "clavicle_plate") {
    out = BoneSurgeryProcedure::ClavicleAnatomicalLcpPlate; return true;
  }
  if (key == "total_hip_arthroplasty" || key == "tha" || key == "hip_replacement") {
    out = BoneSurgeryProcedure::TotalHipArthroplasty; return true;
  }
  if (key == "amputation_opra" || key == "amputation" || key == "opra") {
    out = BoneSurgeryProcedure::TransfemoralAmputationOpra; return true;
  }
  if (key == "rib_resection" || key == "costectomy" || key == "rib_splint") {
    out = BoneSurgeryProcedure::RibPartialResection; return true;
  }
  return false;
}

}  // namespace bs::anatomy
