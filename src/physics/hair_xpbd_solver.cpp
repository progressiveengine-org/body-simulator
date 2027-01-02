// SPDX-License-Identifier: AGPL-3.0-only
#include "physics/hair_xpbd_solver.h"
#include "core/parallel_for.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace bs::physics {
namespace {

constexpr float kPi = 3.14159265358979323846f;

struct V3 {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
};

inline V3 to_v3(const std::array<float, 3>& a) noexcept { return {a[0], a[1], a[2]}; }
inline std::array<float, 3> to_a3(const V3& v) noexcept { return {v.x, v.y, v.z}; }
inline V3 operator+(const V3& a, const V3& b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 operator-(const V3& a, const V3& b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 operator*(const V3& a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
inline float dot3(const V3& a, const V3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross3(const V3& a, const V3& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float len3(const V3& a) noexcept { return std::sqrt(std::max(0.0f, dot3(a, a))); }
inline V3 norm3(const V3& a) noexcept {
  const float l = len3(a);
  return (l > 1e-7f) ? (a * (1.0f / l)) : V3{0.0f, -1.0f, 0.0f};
}
inline V3 safe_norm3(const V3& a, const V3& fallback) noexcept {
  const float l = len3(a);
  if (l > 1e-6f && std::isfinite(l)) return a * (1.0f / l);
  const float lf = len3(fallback);
  return (lf > 1e-6f && std::isfinite(lf)) ? (fallback * (1.0f / lf)) : V3{0.0f, -1.0f, 0.0f};
}
inline float clampf(float v, float lo, float hi) noexcept { return std::clamp(v, lo, hi); }
inline float clamp01(float v) noexcept { return std::clamp(v, 0.0f, 1.0f); }
inline float smoothstep01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}

/// Applies the exact minimal rotation mapping unit vector `d0_u` onto `d1_u` to `v` (Cosserat material frame transport).
inline V3 rotate_minimal_from_to(const V3& d0_u, const V3& d1_u, const V3& v) noexcept {
  const float c = clampf(dot3(d0_u, d1_u), -1.0f, 1.0f);
  if (c > 0.99995f) return v;
  if (c < -0.9995f) {
    const V3 alt = (std::fabs(d0_u.y) < 0.88f) ? V3{0.0f, 1.0f, 0.0f} : V3{1.0f, 0.0f, 0.0f};
    const V3 ax = safe_norm3(cross3(d0_u, alt), V3{1.0f, 0.0f, 0.0f});
    return ax * (2.0f * dot3(ax, v)) - v;
  }
  const V3 q_raw = cross3(d0_u, d1_u);
  const float qw_raw = 1.0f + c;
  const float q_len = std::sqrt(std::max(1e-12f, dot3(q_raw, q_raw) + qw_raw * qw_raw));
  const V3 qv = q_raw * (1.0f / q_len);
  const float qw = qw_raw / q_len;
  const V3 t = cross3(qv, v) * 2.0f;
  return v + t * qw + cross3(qv, t);
}

/// Smooth divergence-free-like turbulent gust velocity field so neighboring hair locks flutter organically.
inline V3 eval_turbulent_wind(
    const V3& p,
    const V3& base_wind,
    float turb_01,
    float t_s,
    uint32_t seed) noexcept {
  const float w_speed = len3(base_wind);
  if (w_speed < 1e-4f && turb_01 < 1e-4f) return {0.0f, 0.0f, 0.0f};
  const float ph = static_cast<float>(seed & 0xFFFFu) * 0.00037f;
  const float amp = (0.35f + 0.42f * w_speed) * clamp01(turb_01);
  const float gx = std::sin(p.y * 14.0f + p.z * 9.0f + t_s * 3.1f + ph) *
                   std::cos(p.x * 11.0f - t_s * 1.9f);
  const float gy = std::sin(p.x * 13.0f - p.z * 10.0f + t_s * 2.4f + ph * 1.3f) * 0.55f;
  const float gz = std::cos(p.y * 12.0f + p.x * 10.0f - t_s * 2.8f + ph * 0.7f);
  const float gust = 0.85f + 0.30f * std::sin(t_s * 1.7f + p.x * 4.5f + p.z * 3.5f);
  return base_wind * gust + V3{gx, gy, gz} * amp;
}

inline float query_head_shell_radius(const HairHeadSphereShell& hs, const V3& dir_unit) noexcept {
  if (!hs.r_grid || hs.n_phi <= 2 || hs.n_theta <= 2) return hs.min_radius_m;
  // Transform world direction into head-local rest frame via R^T (columns of `head_rot` dotted with `dir_unit`).
  const V3 d_loc{
      hs.head_rot[0] * dir_unit.x + hs.head_rot[1] * dir_unit.y + hs.head_rot[2] * dir_unit.z,
      hs.head_rot[3] * dir_unit.x + hs.head_rot[4] * dir_unit.y + hs.head_rot[5] * dir_unit.z,
      hs.head_rot[6] * dir_unit.x + hs.head_rot[7] * dir_unit.y + hs.head_rot[8] * dir_unit.z,
  };
  const float ph = std::atan2(d_loc.x, d_loc.z);
  const float th = std::acos(clampf(d_loc.y, -1.0f, 1.0f));
  const float fp = (ph + kPi) / (2.0f * kPi) * static_cast<float>(hs.n_phi) - 0.5f;
  const float ft = th / kPi * static_cast<float>(hs.n_theta) - 0.5f;
  const int ip0 = (static_cast<int>(std::floor(fp)) % hs.n_phi + hs.n_phi) % hs.n_phi;
  const int ip1 = (ip0 + 1) % hs.n_phi;
  const int it0 = std::clamp(static_cast<int>(std::floor(ft)), 0, hs.n_theta - 1);
  const int it1 = std::clamp(it0 + 1, 0, hs.n_theta - 1);
  const float u = fp - std::floor(fp);
  const float v = clamp01(ft - std::floor(ft));
  const float r00 = hs.r_grid[static_cast<size_t>(it0 * hs.n_phi + ip0)];
  const float r10 = hs.r_grid[static_cast<size_t>(it0 * hs.n_phi + ip1)];
  const float r01 = hs.r_grid[static_cast<size_t>(it1 * hs.n_phi + ip0)];
  const float r11 = hs.r_grid[static_cast<size_t>(it1 * hs.n_phi + ip1)];
  const float r0 = r00 + (r10 - r00) * u;
  const float r1 = r01 + (r11 - r01) * u;
  return r0 + (r1 - r0) * v;
}

/// Applies Macklin et al. (2016) XPBD regularized static/kinetic Coulomb sliding friction on a contact plane,
/// then re-projects onto the curved collider boundary so friction never pulls a node back inside skin.
inline void apply_coulomb_surface_friction(
    V3& p,
    const V3& prev_p,
    const V3& center_or_closest,
    const V3& normal_u,
    float r_lim,
    float pen_depth,
    float mu) noexcept {
  if (mu <= 1e-4f || pen_depth <= 1e-7f) return;
  const V3 dp = p - prev_p;
  const V3 dp_t = dp - normal_u * dot3(dp, normal_u);
  const float t_len = len3(dp_t);
  if (t_len <= 1e-7f) return;
  const float max_static = mu * pen_depth;
  // Smooth regularized Stribeck-Coulomb slip prevents stick-slip snapping while gliding over neck/shoulders.
  const float slip_arrest = std::min(0.86f, max_static / std::sqrt(t_len * t_len + 1.2e-7f));
  p = p - dp_t * slip_arrest;
  // Re-seat strictly outside the curved surface after tangential friction correction.
  const V3 d_post = p - center_or_closest;
  const float dist_post = len3(d_post);
  if (dist_post < r_lim) {
    const V3 n_post = (dist_post > 1e-6f) ? (d_post * (1.0f / dist_post)) : normal_u;
    p = center_or_closest + n_post * r_lim;
  }
}

/// Projects a strand node strictly outside the head shell and all neck/clavicle/shoulder/back capsules
/// with XPBD position-based tangential Coulomb sliding friction (2 passes for overlapping joints).
inline bool resolve_node_collisions(
    V3& p,
    const V3& prev_p,
    V3& vel,
    const HairCollisionRig& rig,
    float clearance_m,
    float friction_scale,
    float* out_contact_drag = nullptr) noexcept {
  bool pushed = false;
  const V3 hc = to_v3(rig.head.center);

  for (int pass = 0; pass < 2; ++pass) {
    // 1. Live cranium / face / ear spherical-heightfield collider (above neck junction).
    if (p.y > hc.y - 0.135f) {
      const V3 d = p - hc;
      const float r = len3(d);
      if (r > 1e-5f) {
        const V3 dir = d * (1.0f / r);
        const float r_lim = query_head_shell_radius(rig.head, dir) + clearance_m;
        if (r < r_lim) {
          const float pen = r_lim - r;
          p = hc + dir * r_lim;
          const float mu = clampf(0.24f * friction_scale, 0.0f, 0.85f);
          apply_coulomb_surface_friction(p, prev_p, hc, dir, r_lim, pen, mu);
          const float vn = dot3(vel, dir);
          if (vn < 0.0f) vel = vel - dir * vn;
          vel = vel * (1.0f - 0.18f * mu);
          if (out_contact_drag) *out_contact_drag = std::max(*out_contact_drag, 0.30f);
          pushed = true;
        }
      }
    }

    // 2. Anatomical neck, bilateral clavicle/shoulder/deltoid, upper-thorax & upper-back capsules.
    for (const auto& cap : rig.capsules) {
      const V3 a = to_v3(cap.a);
      const V3 b = to_v3(cap.b);
      const V3 ab = b - a;
      const float ab2 = dot3(ab, ab);
      const float t = (ab2 > 1e-8f) ? clamp01(dot3(p - a, ab) / ab2) : 0.0f;
      const V3 cl = a + ab * t;
      const V3 d = p - cl;
      const float dist = len3(d);
      const float r_lim = cap.radius_m + clearance_m;
      if (dist < r_lim) {
        const float pen = r_lim - dist;
        const V3 n = (dist > 1e-6f) ? (d * (1.0f / dist)) : V3{0.0f, 1.0f, 0.0f};
        p = cl + n * r_lim;
        const float mu = clampf(cap.friction_01 * friction_scale, 0.0f, 0.90f);
        apply_coulomb_surface_friction(p, prev_p, cl, n, r_lim, pen, mu);
        const float vn = dot3(vel, n);
        if (vn < 0.0f) vel = vel - n * vn;
        vel = vel * (1.0f - clamp01(cap.friction_01) * 0.45f);
        if (out_contact_drag) *out_contact_drag = std::max(*out_contact_drag, clampf(cap.friction_01, 0.28f, 0.48f));
        pushed = true;
      }
    }
  }
  return pushed;
}

/// Pure geometric non-penetration projection (used inside coupled inextensibility + sliding refinement).
inline bool project_outside_rig_geometric(
    V3& p,
    const HairCollisionRig& rig,
    float clearance_m) noexcept {
  bool pushed = false;
  const V3 hc = to_v3(rig.head.center);
  if (p.y > hc.y - 0.135f) {
    const V3 d = p - hc;
    const float r = len3(d);
    if (r > 1e-5f) {
      const V3 dir = d * (1.0f / r);
      const float r_lim = query_head_shell_radius(rig.head, dir) + clearance_m;
      if (r < r_lim) {
        p = hc + dir * r_lim;
        pushed = true;
      }
    }
  }
  for (const auto& cap : rig.capsules) {
    const V3 a = to_v3(cap.a);
    const V3 b = to_v3(cap.b);
    const V3 ab = b - a;
    const float ab2 = dot3(ab, ab);
    const float t = (ab2 > 1e-8f) ? clamp01(dot3(p - a, ab) / ab2) : 0.0f;
    const V3 cl = a + ab * t;
    const V3 d = p - cl;
    const float dist = len3(d);
    const float r_lim = cap.radius_m + clearance_m;
    if (dist < r_lim) {
      const V3 n = (dist > 1e-6f) ? (d * (1.0f / dist)) : V3{0.0f, 1.0f, 0.0f};
      p = cl + n * r_lim;
      pushed = true;
    }
  }
  return pushed;
}

/// Enforces exact segment length `L0` from `p_prev` while sliding `p_cur` tangentially outside contact surfaces
/// and checking the segment midpoint so fast-moving locks cannot clip across curved neck/shoulder capsules.
inline void enforce_inextensible_slide(
    const V3& p_prev,
    V3& p_cur,
    float L0,
    const HairCollisionRig& rig,
    float clearance_m,
    const V3& rest_seg_fallback) noexcept {
  for (int micro = 0; micro < 3; ++micro) {
    const V3 diff = p_cur - p_prev;
    const float d = len3(diff);
    if (d > 1e-7f) {
      p_cur = p_prev + diff * (L0 / d);
    } else {
      p_cur = p_prev + rest_seg_fallback;
    }
    const V3 p_pre_col = p_cur;
    bool hit = project_outside_rig_geometric(p_cur, rig, clearance_m);
    // Mid-segment chord projection prevents curved capsule slicing on 2..4 cm hair segments.
    V3 mid = (p_prev + p_cur) * 0.5f;
    const V3 mid_orig = mid;
    if (project_outside_rig_geometric(mid, rig, clearance_m)) {
      p_cur = p_cur + (mid - mid_orig) * 1.65f;
      (void)project_outside_rig_geometric(p_cur, rig, clearance_m);
      hit = true;
    }
    if (!hit) {
      return;
    }
    // Slight outward lift along push direction rotates `p_cur` around sphere S(p_prev, L0) cleanly clear of skin.
    const V3 push = p_cur - p_pre_col;
    p_cur = p_cur + push * 0.14f;
  }
  // Guarantee exact inextensibility (< 0.5% strain) on final step.
  const V3 diff_f = p_cur - p_prev;
  const float d_f = len3(diff_f);
  if (d_f > 1e-7f) {
    p_cur = p_prev + diff_f * (L0 / d_f);
  }
}

struct StrandCohesionLink {
  size_t nb_wi = 0u;
  uint16_t ia = 0u;
  uint16_t ib = 0u;
  float rest_dist = 0.0f;
  float coh_weight = 0.0f;
};

struct StrandWorkData {
  size_t strand_idx = 0u;
  size_t n = 0u;
  float total_len = 0.0f;
  float heavy_density = 1.0f;
  std::vector<V3> rest_seg;
  std::vector<V3> rest_dir;
  std::vector<float> arc_u;
  std::vector<float> inv_m;
  std::vector<float> bend_stiff;
  std::vector<V3> prev_p;
  std::vector<V3> ftl_corr;
  std::vector<V3> coll_push;
  std::vector<float> contact_drag;
  std::vector<StrandCohesionLink> coh_links;
};

struct ClumpNodeLink {
  size_t ia = 0u;
  size_t ib = 0u;
  float rest_dist = 0.0f;
  float coh_weight = 0.0f;
};

struct ClumpEdge {
  size_t wa = 0u;
  size_t wb = 0u;
  std::vector<ClumpNodeLink> links;
};

struct RootCellEntry {
  int32_t ix = 0;
  int32_t iy = 0;
  int32_t iz = 0;
  size_t work_idx = 0u;
};

inline bool root_cell_less(const RootCellEntry& a, const RootCellEntry& b) noexcept {
  if (a.ix != b.ix) return a.ix < b.ix;
  if (a.iy != b.iy) return a.iy < b.iy;
  if (a.iz != b.iz) return a.iz < b.iz;
  return a.work_idx < b.work_idx;
}

/// Builds deterministic O(N log N) inter-strand clump-cohesion neighbor links from follicle roots & aligned tangents.
inline std::vector<ClumpEdge> build_clump_cohesion_edges(
    const std::vector<HairStrandState>& strands,
    const std::vector<StrandWorkData>& work,
    float clump_tip_breakup_01,
    float wet_01) {
  std::vector<ClumpEdge> edges;
  const size_t nw = work.size();
  if (nw < 2u) return edges;

  constexpr float kCellSize = 0.018f;
  constexpr float kMaxRootDist = 0.024f;
  constexpr float kMaxRootDist2 = kMaxRootDist * kMaxRootDist;
  constexpr size_t kMaxNeighborsPerStrand = 4u;

  std::vector<RootCellEntry> cells(nw);
  for (size_t wi = 0u; wi < nw; ++wi) {
    const V3 r0 = to_v3(strands[work[wi].strand_idx].rest_pos[0]);
    cells[wi] = {
        static_cast<int32_t>(std::floor(r0.x / kCellSize)),
        static_cast<int32_t>(std::floor(r0.y / kCellSize)),
        static_cast<int32_t>(std::floor(r0.z / kCellSize)),
        wi,
    };
  }
  std::sort(cells.begin(), cells.end(), root_cell_less);

  struct Cand {
    float dist2 = 0.0f;
    size_t wb = 0u;
  };
  const float coh_base = 0.45f + 0.55f * wet_01;
  std::vector<std::vector<ClumpEdge>> per_strand_edges(nw);

  bs::parallel_for_range(0u, nw, [&](size_t b, size_t e) {
    std::vector<Cand> cands;
    cands.reserve(16u);
    for (size_t wa = b; wa < e; ++wa) {
      const auto& sta = strands[work[wa].strand_idx];
      const V3 ra = to_v3(sta.rest_pos[0]);
      const int32_t cx = static_cast<int32_t>(std::floor(ra.x / kCellSize));
      const int32_t cy = static_cast<int32_t>(std::floor(ra.y / kCellSize));
      const int32_t cz = static_cast<int32_t>(std::floor(ra.z / kCellSize));
      const V3 ta = work[wa].rest_dir[0];
      const float la = std::max(1e-4f, work[wa].total_len);

      cands.clear();
      for (int32_t dx = -1; dx <= 1; ++dx) {
        for (int32_t dy = -1; dy <= 1; ++dy) {
          for (int32_t dz = -1; dz <= 1; ++dz) {
            const RootCellEntry key{cx + dx, cy + dy, cz + dz, 0u};
            auto it = std::lower_bound(cells.begin(), cells.end(), key, root_cell_less);
            for (; it != cells.end() && it->ix == key.ix && it->iy == key.iy && it->iz == key.iz; ++it) {
              const size_t wb = it->work_idx;
              if (wb <= wa) continue;
              const auto& stb = strands[work[wb].strand_idx];
              const V3 d_root = to_v3(stb.rest_pos[0]) - ra;
              const float d2 = dot3(d_root, d_root);
              if (d2 > kMaxRootDist2 || d2 < 1e-10f) continue;
              // Never bridge across opposite sides of a scalp parting seam or incompatible lengths.
              if (dot3(ta, work[wb].rest_dir[0]) < 0.45f) continue;
              const float lb = std::max(1e-4f, work[wb].total_len);
              const float l_ratio = la / lb;
              if (l_ratio < 0.65f || l_ratio > 1.54f) continue;
              cands.push_back({d2, wb});
            }
          }
        }
      }

      if (cands.empty()) continue;
      std::sort(cands.begin(), cands.end(), [](const Cand& u, const Cand& v) {
        return (u.dist2 != v.dist2) ? (u.dist2 < v.dist2) : (u.wb < v.wb);
      });
      const size_t take = std::min(kMaxNeighborsPerStrand, cands.size());
      auto& out_wa = per_strand_edges[wa];
      out_wa.reserve(take);
      for (size_t ci = 0u; ci < take; ++ci) {
        const size_t wb = cands[ci].wb;
        const auto& stb = strands[work[wb].strand_idx];
        ClumpEdge edge{};
        edge.wa = wa;
        edge.wb = wb;
        const size_t na = work[wa].n;
        const size_t nb = work[wb].n;
        edge.links.reserve(na);
        for (size_t ia = 1u; ia < na; ++ia) {
          const float ua = work[wa].arc_u[ia];
          // Strong cohesion near root, smoothly releasing distally according to `clump_tip_breakup_01`.
          const float release = smoothstep01(0.32f, 0.92f, ua);
          const float coh = clamp01(coh_base * (1.0f - clump_tip_breakup_01 * release));
          if (coh < 0.03f) continue;
          // Match normalized arc-length node on neighbor strand b.
          const long raw_ib = std::lround(ua * static_cast<float>(nb - 1u));
          const size_t ib = static_cast<size_t>(std::clamp(raw_ib, 1L, static_cast<long>(nb - 1u)));
          const float d0 = len3(to_v3(stb.rest_pos[ib]) - to_v3(sta.rest_pos[ia]));
          if (d0 > 0.065f) continue;
          edge.links.push_back({ia, ib, std::max(0.0015f, d0), coh});
        }
        if (!edge.links.empty()) out_wa.push_back(std::move(edge));
      }
    }
  }, 32u);

  // Flatten in ascending strand index order for 100% deterministic edge order.
  size_t total_edges = 0u;
  for (const auto& v : per_strand_edges) total_edges += v.size();
  edges.reserve(total_edges);
  for (auto& v : per_strand_edges) {
    for (auto& edge : v) edges.push_back(std::move(edge));
  }
  return edges;
}

}  // namespace

HairCollisionRig build_hair_collision_rig_from_skeleton(
    const anatomy::ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const std::array<float, 3>& head_center) {
  HairCollisionRig rig{};
  rig.head.center = head_center;
  const float h_scale = clampf(static_cast<float>(genome.height_m) / 1.74f, 0.78f, 1.30f);
  const bool is_male = (genome.sex == BiologicalSex::Male);
  rig.head.min_radius_m = (is_male ? 0.088f : 0.082f) * h_scale;

  // Measure live neck/clavicle/upper-back landmarks from clavicle, scapula, ribcage, or torso skin parts if present.
  float shoulder_half_w = (is_male ? 0.195f : 0.168f) * h_scale;
  float shoulder_y = head_center[1] - 0.245f * h_scale;
  float torso_z = head_center[2] - 0.018f * h_scale;
  float upper_back_z = torso_z - 0.026f * h_scale;

  bool found_clavicle = false;
  bool found_scapula = false;
  float raw_back_z_min = 0.0f;
  for (const auto& part : skel.parts) {
    if (part.positions.empty()) continue;
    if (!found_clavicle &&
        (part.name == "ClavicleL" || part.name == "Clavicle_L" ||
         part.name == "LeftClavicle" || part.name == "clavicles")) {
      float mx = -1e9f;
      float sy = 0.0f;
      float sz = 0.0f;
      size_t cnt = 0u;
      for (size_t i = 0u; i + 2u < part.positions.size(); i += 3u) {
        const float px = part.positions[i];
        if (part.name == "clavicles" && px < 0.0f) continue;
        mx = std::max(mx, px);
        sy += part.positions[i + 1u];
        sz += part.positions[i + 2u];
        ++cnt;
      }
      if (cnt > 4u) {
        shoulder_half_w = clampf(mx + 0.025f * h_scale, 0.135f * h_scale, 0.245f * h_scale);
        shoulder_y = sy / static_cast<float>(cnt) - 0.015f * h_scale;
        torso_z = sz / static_cast<float>(cnt) - 0.015f * h_scale;
        found_clavicle = true;
      }
    } else if (part.name == "scapulae" || (!found_scapula && part.name == "thoracic_ribcage_sternum")) {
      float z_min = 1e9f;
      size_t cnt = 0u;
      for (size_t i = 0u; i + 2u < part.positions.size(); i += 3u) {
        z_min = std::min(z_min, part.positions[i + 2u]);
        ++cnt;
      }
      if (cnt > 8u && std::isfinite(z_min)) {
        raw_back_z_min = z_min;
        found_scapula = true;
      }
    }
  }
  upper_back_z = found_scapula
                     ? clampf(raw_back_z_min + 0.048f * h_scale, torso_z - 0.065f * h_scale, torso_z - 0.008f * h_scale)
                     : (torso_z - 0.026f * h_scale);

  // 1. Cervical Neck Capsule (base of skull -> suprasternal notch).
  rig.capsules.push_back({
      {head_center[0], head_center[1] - 0.105f * h_scale, head_center[2] - 0.014f * h_scale},
      {head_center[0], shoulder_y + 0.010f * h_scale, torso_z - 0.005f * h_scale},
      (is_male ? 0.062f : 0.053f) * h_scale,
      0.24f,
  });

  // 2. Bilateral Shoulder / Trapezius / Deltoid Sloped Capsules (drapes long waves over collarbones & shoulders).
  for (float sx : {1.0f, -1.0f}) {
    rig.capsules.push_back({
        {head_center[0] + sx * 0.055f * h_scale, shoulder_y + 0.020f * h_scale, torso_z - 0.004f * h_scale},
        {head_center[0] + sx * shoulder_half_w, shoulder_y - 0.032f * h_scale, torso_z - 0.014f * h_scale},
        (is_male ? 0.068f : 0.058f) * h_scale,
        0.34f,
    });
  }

  // 3. Bilateral Anterior Clavicle Contour Capsules (smooth forward collarbone drape for chest-length hair).
  for (float sx : {1.0f, -1.0f}) {
    rig.capsules.push_back({
        {head_center[0] + sx * 0.036f * h_scale, shoulder_y + 0.012f * h_scale, torso_z + 0.012f * h_scale},
        {head_center[0] + sx * (shoulder_half_w * 0.84f), shoulder_y - 0.018f * h_scale, torso_z - 0.004f * h_scale},
        (is_male ? 0.046f : 0.040f) * h_scale,
        0.28f,
    });
  }

  // 4. Upper Thorax / Clavicular Chest-Back Capsule (prevents shoulder locks & ponytails clipping into chest/back).
  rig.capsules.push_back({
      {head_center[0] - 0.090f * h_scale, shoulder_y - 0.095f * h_scale, torso_z - 0.006f * h_scale},
      {head_center[0] + 0.090f * h_scale, shoulder_y - 0.095f * h_scale, torso_z - 0.006f * h_scale},
      (is_male ? 0.112f : 0.102f) * h_scale,
      0.32f,
  });

  // 5. Upper-to-Mid Back Scapular / Thoracic Drape Capsule (smooth sliding support for long 0.45..0.85 m back hair).
  rig.capsules.push_back({
      {head_center[0], shoulder_y - 0.055f * h_scale, upper_back_z},
      {head_center[0], shoulder_y - 0.300f * h_scale, upper_back_z - 0.006f * h_scale},
      (is_male ? 0.106f : 0.096f) * h_scale,
      0.36f,
  });

  return rig;
}

HairStrandState init_hair_strand_state(
    const std::vector<std::array<float, 3>>& rest_spine,
    uint32_t seed,
    float stiffness_mult,
    bool pin_second_node) {
  HairStrandState st{};
  st.rest_pos = rest_spine;
  st.pos = rest_spine;
  st.vel.assign(rest_spine.size(), {0.0f, 0.0f, 0.0f});
  st.seg_len.resize(rest_spine.size() > 1u ? (rest_spine.size() - 1u) : 0u, 0.0f);
  for (size_t i = 0u; i + 1u < rest_spine.size(); ++i) {
    st.seg_len[i] = std::max(1e-5f, len3(to_v3(rest_spine[i + 1u]) - to_v3(rest_spine[i])));
  }
  st.seed = seed;
  st.stiffness_mult = clampf(stiffness_mult, 0.15f, 3.0f);
  st.pin_second_node = pin_second_node;
  return st;
}

HairPhysicsReport solve_hair_strands_xpbd(
    std::vector<HairStrandState>& strands,
    const HairCollisionRig& rig,
    const HairPhysicsParams& params) {
  HairPhysicsReport rep{};
  if (strands.empty()) return rep;

  const int steps = params.enable_physics ? std::clamp(params.substeps, 1, 64) : 0;
  const float dt = clampf(params.dt_s, 0.002f, 0.040f);
  const float inv_dt = 1.0f / dt;
  const float inv_dt2 = inv_dt * inv_dt;
  const float wet = clamp01(params.wetness_01);
  // Wet hair gains +45% effective gravitational weight while softening curl springiness and increasing cohesion.
  const V3 grav = to_v3(params.gravity_mps2) * (1.0f + 0.45f * wet);
  const V3 wind_base = to_v3(params.wind_mps);
  // Dt-invariant exponential user damping prevents weightless snapping across varying substep sizes.
  const float damp_user = std::exp(-(clampf(params.damping_01, 0.0f, 0.90f) * 5.2f + 0.55f * wet) * dt);
  const float base_stiff = clampf(params.stiffness_01 * (1.0f - 0.48f * wet), 0.04f, 0.98f);
  const float curl_mem = clamp01(params.curl_retention_01 * (1.0f - 0.55f * wet));
  const float friction_scale = 0.90f + 0.35f * wet;
  // Derive tip clump breakup physically from wetness, curl retention & airflow turbulence.
  const float clump_tip_breakup_01 = clampf(
      0.64f - 0.36f * wet - 0.16f * curl_mem + 0.14f * clamp01(params.turbulence_01), 0.16f, 0.90f);

  // 1. Precompute per-strand Cosserat rest frames, true normalized arc-lengths, physical mass density &
  //    3-zone longitudinal bending stiffness profile along the strand / ponytail length.
  std::vector<StrandWorkData> work;
  work.reserve(strands.size());
  for (size_t si = 0u; si < strands.size(); ++si) {
    const auto& st = strands[si];
    const size_t n = st.pos.size();
    if (n < 2u || st.rest_pos.size() != n || st.seg_len.size() + 1u != n) continue;
    ++rep.strands_solved;
    rep.total_nodes += n;
    StrandWorkData wd{};
    wd.strand_idx = si;
    wd.n = n;
    work.push_back(std::move(wd));
  }
  const size_t nw = work.size();
  bs::parallel_for(0u, nw, [&](size_t wi) {
    auto& wd = work[wi];
    auto& st = strands[wd.strand_idx];
    const size_t n = wd.n;
    if (st.vel.size() != n) st.vel.assign(n, {0.0f, 0.0f, 0.0f});
    for (size_t i = 0u; i < n; ++i) {
      if (!std::isfinite(st.pos[i][0]) || !std::isfinite(st.pos[i][1]) || !std::isfinite(st.pos[i][2])) {
        st.pos[i] = st.rest_pos[i];
      }
      if (!std::isfinite(st.vel[i][0]) || !std::isfinite(st.vel[i][1]) || !std::isfinite(st.vel[i][2])) {
        st.vel[i] = {0.0f, 0.0f, 0.0f};
      }
    }

    wd.rest_seg.resize(n - 1u);
    wd.rest_dir.resize(n - 1u);
    wd.arc_u.assign(n, 0.0f);
    wd.inv_m.assign(n, 1.0f);
    wd.bend_stiff.assign(n, 0.1f);
    wd.prev_p.resize(n);
    wd.ftl_corr.assign(n, V3{0.0f, 0.0f, 0.0f});
    wd.coll_push.assign(n, V3{0.0f, 0.0f, 0.0f});
    wd.contact_drag.assign(n, 0.0f);

    float cum = 0.0f;
    for (size_t i = 0u; i + 1u < n; ++i) {
      wd.rest_seg[i] = to_v3(st.rest_pos[i + 1u]) - to_v3(st.rest_pos[i]);
      wd.rest_dir[i] = safe_norm3(wd.rest_seg[i], V3{0.0f, -1.0f, 0.0f});
      cum += std::max(1e-5f, st.seg_len[i]);
      wd.arc_u[i + 1u] = cum;
    }
    wd.total_len = std::max(1e-4f, cum);
    for (size_t i = 0u; i < n; ++i) {
      wd.arc_u[i] = clamp01(wd.arc_u[i] / wd.total_len);
    }

    // Calibrated heavy-mass linear keratin density along ponytail length:
    //   - Long locks & wet strands carry greater cumulative inertial mass (authentic pendulum follow-through).
    //   - Gentle taper across proximal/mid belly (0..0.72), feathering smoothly at distal tips (0.72..1.0).
    //   - 3-zone Cosserat bending stiffness profile (stiff follicle/tie exit -> elastic mid-shaft -> supple tips).
    const float mean_l = wd.total_len / std::max(1.0f, static_cast<float>(n - 1u));
    const float long_w = smoothstep01(0.16f, 0.45f, wd.total_len);
    wd.heavy_density = (1.0f + 0.45f * wet) * (1.0f + 0.42f * long_w);
    const float long_soften = 1.0f - 0.20f * long_w;
    wd.inv_m[0] = 0.0f;
    for (size_t i = 1u; i < n; ++i) {
      const float u = wd.arc_u[i];
      if (st.pin_second_node && i == 1u) {
        wd.inv_m[i] = 0.0f;
      } else {
        const float seg_l = (i + 1u < n) ? 0.5f * (st.seg_len[i - 1u] + st.seg_len[i]) : st.seg_len[i - 1u];
        const float len_w = clampf(seg_l / std::max(1e-5f, mean_l), 0.55f, 1.85f);
        const float taper = 1.0f - 0.24f * smoothstep01(0.0f, 0.72f, u) - 0.28f * smoothstep01(0.72f, 1.0f, u);
        const float node_mass = std::max(0.40f, len_w * taper * wd.heavy_density);
        wd.inv_m[i] = 1.0f / node_mass;
      }
      const float root_zone = 1.0f - smoothstep01(0.0f, 0.16f, u);
      const float mid_decay = 1.0f - 0.48f * smoothstep01(0.14f, 0.68f, u);
      const float tip_supple = 1.0f - 0.62f * smoothstep01(0.60f, 1.0f, u);
      float zone_k = base_stiff * mid_decay * tip_supple * long_soften + params.root_stiffness_boost * root_zone;
      if (rig.has_tie_ring && rig.tie_pin_node > 0u && i >= rig.tie_pin_node) {
        const float du_tie = clamp01(u - wd.arc_u[std::min(rig.tie_pin_node, n - 1u)]);
        zone_k += 0.24f * (1.0f - smoothstep01(0.0f, 0.18f, du_tie));
      }
      wd.bend_stiff[i] = clampf(zone_k * st.stiffness_mult, 0.015f, 1.45f);
    }
  }, 32u);

  // 2. Build deterministic symmetric per-strand clump-cohesion adjacency lists so multi-strand position &
  //    cohesive sliding-viscosity sweeps run in parallel via `bs::parallel_for` with 1T == 8T bit-exact parity!
  const std::vector<ClumpEdge> clump_edges =
      (nw > 1u && steps > 0)
          ? build_clump_cohesion_edges(strands, work, clump_tip_breakup_01, wet)
          : std::vector<ClumpEdge>{};
  const bool has_cohesion = !clump_edges.empty();
  if (has_cohesion) {
    for (const auto& edge : clump_edges) {
      auto& la = work[edge.wa].coh_links;
      auto& lb = work[edge.wb].coh_links;
      for (const auto& lnk : edge.links) {
        la.push_back({edge.wb, static_cast<uint16_t>(lnk.ia), static_cast<uint16_t>(lnk.ib), lnk.rest_dist, lnk.coh_weight});
        lb.push_back({edge.wa, static_cast<uint16_t>(lnk.ib), static_cast<uint16_t>(lnk.ia), lnk.rest_dist, lnk.coh_weight});
      }
    }
  }

  // 3. Coupled XPBD / Cosserat / FTL integration loop across all strands in lockstep.
  std::vector<size_t> strand_pushes(nw, 0u);
  std::vector<std::vector<V3>> snap_pos;
  std::vector<std::vector<V3>> snap_vel;
  if (has_cohesion) {
    snap_pos.resize(nw);
    snap_vel.resize(nw);
    for (size_t wi = 0u; wi < nw; ++wi) {
      snap_pos[wi].resize(work[wi].n);
      snap_vel[wi].resize(work[wi].n);
    }
  }

  auto predict_strand = [&](size_t wi, float t_sub) {
    auto& wd = work[wi];
    auto& st = strands[wd.strand_idx];
    const size_t n = wd.n;
    for (size_t i = 0u; i < n; ++i) {
      wd.prev_p[i] = to_v3(st.pos[i]);
      wd.ftl_corr[i] = {0.0f, 0.0f, 0.0f};
      wd.coll_push[i] = {0.0f, 0.0f, 0.0f};
      wd.contact_drag[i] = 0.0f;
    }

    for (size_t i = 1u; i < n; ++i) {
      if (st.pin_second_node && i == 1u) continue;
      const float u = wd.arc_u[i];
      V3 p = to_v3(st.pos[i]);
      V3 v = to_v3(st.vel[i]);

      // Heavy-mass anisotropic viscous + quadratic aerodynamic drag (unconditionally stable exponential decay).
      const V3 seg_t = safe_norm3(p - to_v3(st.pos[i - 1u]), wd.rest_dir[i - 1u]);
      const V3 v_par = seg_t * dot3(v, seg_t);
      const V3 v_perp = v - v_par;
      const float k_dp = (1.85f + 0.85f * u) * (1.0f - 0.15f * wet);
      const float k_dp_eff = k_dp * (1.0f + 0.55f * len3(v_perp));
      const float k_dpar = 0.65f + 0.30f * u;
      v = (v_perp * std::exp(-k_dp_eff * dt) + v_par * std::exp(-k_dpar * dt)) * damp_user;

      // Mass-weighted anisotropic wind forcing (heavier & wet locks resist wind lift and droop lower).
      const V3 w_loc = eval_turbulent_wind(p, wind_base, params.turbulence_01, t_sub, st.seed);
      if (len3(w_loc) > 1e-4f) {
        const V3 v_rel = w_loc - v;
        const V3 vr_par = seg_t * dot3(v_rel, seg_t);
        const V3 vr_perp = v_rel - vr_par;
        const float inv_m_wind = clampf(wd.inv_m[i], 0.35f, 1.25f);
        const float c_wp = (1.65f - 0.65f * wet) * (0.34f + 0.66f * u) * inv_m_wind;
        const float c_wpar = 0.22f * c_wp;
        v = v + (vr_perp * c_wp + vr_par * c_wpar) * dt;
      }

      // Full gravitational dominance past immediate follicular emergence for authentic heavy pendulum weight.
      const float grav_w = 0.34f + 0.66f * smoothstep01(0.02f, 0.34f, u);
      v = v + grav * (grav_w * dt);
      p = p + v * dt;

      // Extra follicular root emergence stiffness for s < 0.16 (dermal papilla exit clamping).
      if (u < 0.16f) {
        const float root_w = 1.0f - smoothstep01(0.0f, 0.16f, u);
        const float k_root = clampf(
            (base_stiff + params.root_stiffness_boost) * st.stiffness_mult * 0.32f * root_w,
            0.03f, 0.62f);
        p = p + (to_v3(st.rest_pos[i]) - p) * k_root;
      }

      // Optional elastic hairband / ponytail tie ring constraint.
      if (rig.has_tie_ring && rig.tie_pin_node > 0u && i == rig.tie_pin_node) {
        const V3 tc = to_v3(rig.tie_center);
        const V3 dtie = p - tc;
        const float rtie = len3(dtie);
        if (rtie > rig.tie_radius_m && rtie > 1e-6f) {
          p = tc + dtie * (rig.tie_radius_m / rtie);
        }
      }

      st.pos[i] = to_a3(p);
      st.vel[i] = to_a3(v);
    }

    // Momentum-conserving symmetric 3-node XPBD Cosserat bending compliance sweep along strand length.
    // Heavier mass nodes yield with genuine inertial lag while preserving biological curl/wave rest memory.
    if (n >= 2u && !st.pin_second_node) {
      const float eff_b1 = wd.bend_stiff[1] * (0.28f + 0.72f * curl_mem);
      const float alpha1 = 0.0028f / std::max(0.012f, eff_b1);
      const float k1 = clampf(wd.inv_m[1] / (wd.inv_m[1] + alpha1 * inv_dt2), 0.008f, 0.44f);
      const V3 tgt1 = to_v3(st.pos[0]) + wd.rest_seg[0];
      st.pos[1] = to_a3(to_v3(st.pos[1]) + (tgt1 - to_v3(st.pos[1])) * k1);
    }
    for (size_t i = 2u; i < n; ++i) {
      const float w0 = wd.inv_m[i - 2u];
      const float w1 = wd.inv_m[i - 1u];
      const float w2 = wd.inv_m[i];
      const float w_tot = w0 + 4.0f * w1 + w2;
      if (w_tot <= 1e-6f) continue;

      const V3 p0 = to_v3(st.pos[i - 2u]);
      const V3 p1 = to_v3(st.pos[i - 1u]);
      const V3 p2 = to_v3(st.pos[i]);
      const V3 cur_parent_dir = safe_norm3(p1 - p0, wd.rest_dir[i - 2u]);
      V3 cos_seg = rotate_minimal_from_to(wd.rest_dir[i - 2u], cur_parent_dir, wd.rest_seg[i - 1u]);
      const float crown_hold = (1.0f - smoothstep01(0.08f, 0.30f, wd.arc_u[i])) *
                               clampf(base_stiff * st.stiffness_mult * 0.40f, 0.0f, 0.48f);
      cos_seg = cos_seg * (1.0f - crown_hold) + wd.rest_seg[i - 1u] * crown_hold;

      const float eff_bend = wd.bend_stiff[i] * (0.26f + 0.74f * curl_mem);
      const float alpha_bend = 0.0014f / std::max(0.012f, eff_bend);
      const float denom = w_tot + alpha_bend * inv_dt2;
      const V3 err = (p2 - p1) - cos_seg;
      const float k_cap = std::min(0.55f, w_tot / denom);
      const V3 corr = err * (k_cap / w_tot);
      if (w0 > 0.0f) st.pos[i - 2u] = to_a3(p0 - corr * w0);
      if (w1 > 0.0f) st.pos[i - 1u] = to_a3(p1 + corr * (2.0f * w1));
      if (w2 > 0.0f) st.pos[i] = to_a3(p2 - corr * w2);
    }
  };

  auto solve_strand_and_vel = [&](size_t wi) {
    auto& wd = work[wi];
    auto& st = strands[wd.strand_idx];
    const size_t n = wd.n;
    size_t loc_pushes = 0u;

    // Pass 1: Bottom-up zero-compliance XPBD distance sweep propagates distal gravitational tension up to root.
    for (size_t i = n - 1u; i >= 1u; --i) {
      const float w0 = wd.inv_m[i - 1u];
      const float w1 = wd.inv_m[i];
      const float ws = w0 + w1;
      if (ws <= 1e-6f) continue;
      V3 p0 = to_v3(st.pos[i - 1u]);
      V3 p1 = to_v3(st.pos[i]);
      const V3 diff = p1 - p0;
      const float d = len3(diff);
      const float L0 = st.seg_len[i - 1u];
      if (d > 1e-7f) {
        const float C = d - L0;
        const V3 n_dir = diff * (1.0f / d);
        p0 = p0 + n_dir * (C * (w0 / ws));
        p1 = p1 - n_dir * (C * (w1 / ws));
        st.pos[i - 1u] = to_a3(p0);
        st.pos[i] = to_a3(p1);
      }
    }

    // Pass 2 & 3: Top-down exact Follow-the-Leader (FTL) projection + Coulomb-friction capsule sliding.
    for (int iter = 0; iter < 2; ++iter) {
      st.pos[0] = st.rest_pos[0];
      if (st.pin_second_node && n > 1u) st.pos[1] = st.rest_pos[1];

      for (size_t i = 1u; i < n; ++i) {
        const V3 p_prev = to_v3(st.pos[i - 1u]);
        V3 p_cur = to_v3(st.pos[i]);
        V3 v_cur = to_v3(st.vel[i]);
        const V3 p_before = p_cur;
        const float L0 = st.seg_len[i - 1u];

        // Enforce tie ring pin when active.
        if (rig.has_tie_ring && rig.tie_pin_node > 0u && i == rig.tie_pin_node) {
          const V3 tc = to_v3(rig.tie_center);
          const V3 dtie = p_cur - tc;
          const float rtie = len3(dtie);
          if (rtie > rig.tie_radius_m && rtie > 1e-6f) {
            p_cur = tc + dtie * (rig.tie_radius_m / rtie);
          }
        }

        const V3 diff = p_cur - p_prev;
        const float d = len3(diff);
        if (d > 1e-7f) {
          p_cur = p_prev + diff * (L0 / d);
        } else {
          p_cur = p_prev + wd.rest_seg[i - 1u];
        }

        const V3 p_pre_col = p_cur;
        float cdrag = 0.0f;
        if (resolve_node_collisions(p_cur, wd.prev_p[i], v_cur, rig, params.strand_clearance_m, friction_scale, &cdrag)) {
          ++loc_pushes;
          wd.contact_drag[i] = std::max(wd.contact_drag[i], cdrag);
          // Coupled inextensible tangent slide: preserves < 0.5% strain while draping smoothly over shoulders/back.
          enforce_inextensible_slide(p_prev, p_cur, L0, rig, params.strand_clearance_m, wd.rest_seg[i - 1u]);
          wd.coll_push[i] = wd.coll_push[i] + (p_cur - p_pre_col);
        }

        if (iter == 1) {
          wd.ftl_corr[i] = p_pre_col - p_before;
        }
        st.pos[i] = to_a3(p_cur);
        st.vel[i] = to_a3(v_cur);
      }
    }

    // 3D. XPBD velocity update with inelastic collision depenetration (zero bounce-kick!),
    //     FTL child-correction damping & symmetric Rayleigh strain-rate damping along the strand.
    const float vel_retain = (params.velocity_damping_override >= 0.0f)
                                 ? clampf(params.velocity_damping_override, 0.10f, 0.999f)
                                 : 0.78f;
    for (size_t i = 1u; i < n; ++i) {
      const V3 p_cur = to_v3(st.pos[i]);
      V3 v_new = (p_cur - wd.prev_p[i]) * inv_dt;
      if (i + 1u < n) {
        v_new = v_new - wd.ftl_corr[i + 1u] * (0.24f * inv_dt);
      }
      // Inelastic e=0 contact depenetration prevents hair snapping/bouncing off neck, clavicle, or shoulders.
      const float c_len = len3(wd.coll_push[i]);
      if (c_len > 1e-6f) {
        const V3 n_c = wd.coll_push[i] * (1.0f / c_len);
        const float v_n = dot3(v_new, n_c);
        if (v_n > 0.0f) {
          v_new = v_new - n_c * (v_n - std::min(v_n * 0.18f, 0.14f));
        }
      }
      const float slide_retain = (wd.contact_drag[i] > 0.0f) ? std::exp(-(22.0f * wd.contact_drag[i]) * dt) : 1.0f;
      v_new = v_new * (vel_retain * slide_retain);
      const float vm = len3(v_new);
      if (vm > 3.6f) v_new = v_new * (3.6f / vm);
      st.vel[i] = to_a3(v_new);
    }

    // Mass-weighted Rayleigh transverse strain-rate damping: kills twitchy whip while preserving heavy swing!
    const float om_ray = 18.0f + 10.0f * smoothstep01(0.18f, 0.45f, wd.total_len) + 8.0f * wet;
    const float k_ray = clampf(1.0f - std::exp(-om_ray * dt), 0.0f, 0.26f);
    for (int r_it = 0; r_it < 2; ++r_it) {
      for (size_t i = 1u; i < n; ++i) {
        const float w0 = wd.inv_m[i - 1u];
        const float w1 = wd.inv_m[i];
        const float ws = w0 + w1;
        if (ws <= 1e-6f) continue;
        const V3 t_seg = safe_norm3(to_v3(st.pos[i]) - to_v3(st.pos[i - 1u]), wd.rest_dir[i - 1u]);
        const V3 dv = to_v3(st.vel[i]) - to_v3(st.vel[i - 1u]);
        const V3 dv_perp = dv - t_seg * dot3(dv, t_seg);
        if (w0 > 0.0f) st.vel[i - 1u] = to_a3(to_v3(st.vel[i - 1u]) + dv_perp * (k_ray * (w0 / ws)));
        st.vel[i] = to_a3(to_v3(st.vel[i]) - dv_perp * (k_ray * (w1 / ws)));
      }
    }
    strand_pushes[wi] += loc_pushes;
  };

  if (!has_cohesion && steps > 0) {
    // Fully independent strands across all substeps -> single parallel dispatch with zero barrier overhead.
    bs::parallel_for(0u, nw, [&](size_t wi) {
      for (int sub = 0; sub < steps; ++sub) {
        const float t_sub = params.wind_time_s + static_cast<float>(sub) * dt;
        predict_strand(wi, t_sub);
        solve_strand_and_vel(wi);
      }
    }, 8u);
  } else {
    for (int sub = 0; sub < steps; ++sub) {
      const float t_sub = params.wind_time_s + static_cast<float>(sub) * dt;

      // 3A. Symplectic heavy-mass prediction (gravity + anisotropic quadratic air drag) + symmetric Cosserat bend.
      bs::parallel_for(0u, nw, [&](size_t wi) { predict_strand(wi, t_sub); }, 16u);

      // 3B. Parallel deterministic Jacobi inter-strand clump-cohesion position constraint (`1T == 8T` bit-exact).
      bs::parallel_for(0u, nw, [&](size_t wi) {
        const auto& st = strands[work[wi].strand_idx];
        for (size_t i = 0u; i < work[wi].n; ++i) snap_pos[wi][i] = to_v3(st.pos[i]);
      }, 32u);
      bs::parallel_for(0u, nw, [&](size_t wi) {
        const auto& wd = work[wi];
        if (wd.coh_links.empty()) return;
        auto& st = strands[wd.strand_idx];
        std::vector<V3> dp_acc(wd.n, V3{0.0f, 0.0f, 0.0f});
        std::vector<float> w_cnt(wd.n, 0.0f);
        for (const auto& lnk : wd.coh_links) {
          const float wi_a = wd.inv_m[lnk.ia];
          const float wi_b = work[lnk.nb_wi].inv_m[lnk.ib];
          const float w_sum = wi_a + wi_b;
          if (w_sum <= 1e-6f) continue;
          const V3 pa = snap_pos[wi][lnk.ia];
          const V3 pb = snap_pos[lnk.nb_wi][lnk.ib];
          const V3 delta = pb - pa;
          const float d = len3(delta);
          if (d <= 1e-6f) continue;
          const V3 dir = delta * (1.0f / d);
          const float hi_lim = lnk.rest_dist * 1.06f;
          const float lo_lim = lnk.rest_dist * 0.50f;
          if (d > hi_lim) {
            const float C = d - hi_lim;
            const float alpha_coh = 0.0014f / std::max(0.03f, lnk.coh_weight);
            const float dl = std::min(C * 0.28f, C / (w_sum + alpha_coh * inv_dt2));
            dp_acc[lnk.ia] = dp_acc[lnk.ia] + dir * (wi_a * dl);
            w_cnt[lnk.ia] += 1.0f;
          } else if (d < lo_lim) {
            const float C = lo_lim - d;
            const float corr = C * 0.14f / w_sum;
            dp_acc[lnk.ia] = dp_acc[lnk.ia] - dir * (wi_a * corr);
            w_cnt[lnk.ia] += 1.0f;
          }
        }
        for (size_t i = 1u; i < wd.n; ++i) {
          if (w_cnt[i] > 0.0f) {
            // Jacobi under-relaxation guarantees stability and bit-exact symmetry without Gauss-Seidel order bias.
            const float scale = 0.55f / std::max(1.0f, w_cnt[i] * 0.55f);
            st.pos[i] = to_a3(snap_pos[wi][i] + dp_acc[i] * scale);
          }
        }
      }, 16u);

      // 3C + 3D. Bidirectional XPBD stretch + Coulomb-friction sliding collisions + inelastic FTL + Rayleigh damp.
      bs::parallel_for(0u, nw, [&](size_t wi) { solve_strand_and_vel(wi); }, 16u);

      // 3E. Parallel deterministic Jacobi inter-strand cohesive sliding friction / viscosity (`1T == 8T` bit-exact).
      bs::parallel_for(0u, nw, [&](size_t wi) {
        const auto& st = strands[work[wi].strand_idx];
        for (size_t i = 0u; i < work[wi].n; ++i) {
          snap_pos[wi][i] = to_v3(st.pos[i]);
          snap_vel[wi][i] = to_v3(st.vel[i]);
        }
      }, 32u);
      bs::parallel_for(0u, nw, [&](size_t wi) {
        const auto& wd = work[wi];
        if (wd.coh_links.empty()) return;
        auto& st = strands[wd.strand_idx];
        std::vector<V3> v_sum(wd.n, V3{0.0f, 0.0f, 0.0f});
        std::vector<float> w_sum(wd.n, 0.0f);
        for (const auto& lnk : wd.coh_links) {
          const float d = len3(snap_pos[lnk.nb_wi][lnk.ib] - snap_pos[wi][lnk.ia]);
          const float exc = std::max(0.0f, d - lnk.rest_dist * 1.30f);
          const float w = lnk.coh_weight / (1.0f + (exc / 0.042f) * (exc / 0.042f));
          v_sum[lnk.ia] = v_sum[lnk.ia] + snap_vel[lnk.nb_wi][lnk.ib] * w;
          w_sum[lnk.ia] += w;
        }
        for (size_t i = 1u; i < wd.n; ++i) {
          if (wd.inv_m[i] <= 0.0f || w_sum[i] <= 1e-5f) continue;
          const float om_visc = (26.0f + 18.0f * wet) * (1.0f - 0.24f * wd.arc_u[i]);
          const float kv = clampf(1.0f - std::exp(-om_visc * dt), 0.0f, 0.42f);
          const V3 v_mean = v_sum[i] * (1.0f / w_sum[i]);
          const V3 vi = snap_vel[wi][i];
          st.vel[i] = to_a3(vi + (v_mean - vi) * kv);
        }
      }, 16u);
    }
  }

  // 4. Quantitative audit: per-strand metrics reduced deterministically in strand index order.
  struct StrandAudit {
    size_t non_finite = 0u;
    float max_strain_pct = 0.0f;
    float tip_d_mm = 0.0f;
  };
  std::vector<StrandAudit> audits(nw);
  bs::parallel_for(0u, nw, [&](size_t wi) {
    const auto& wd = work[wi];
    auto& st = strands[wd.strand_idx];
    const size_t n = wd.n;
    StrandAudit sa{};
    for (size_t i = 0u; i < n; ++i) {
      if (!std::isfinite(st.pos[i][0]) || !std::isfinite(st.pos[i][1]) || !std::isfinite(st.pos[i][2])) {
        ++sa.non_finite;
        st.pos[i] = st.rest_pos[i];
      }
      if (i + 1u < n) {
        const float d = len3(to_v3(st.pos[i + 1u]) - to_v3(st.pos[i]));
        const float strain_pct = std::fabs(d - st.seg_len[i]) / std::max(1e-5f, st.seg_len[i]) * 100.0f;
        sa.max_strain_pct = std::max(sa.max_strain_pct, strain_pct);
      }
    }
    sa.tip_d_mm = len3(to_v3(st.pos.back()) - to_v3(st.rest_pos.back())) * 1000.0f;
    audits[wi] = sa;
  }, 32u);

  double tip_disp_sum = 0.0;
  for (size_t wi = 0u; wi < nw; ++wi) {
    rep.collision_pushes += strand_pushes[wi];
    rep.non_finite_nodes += audits[wi].non_finite;
    rep.max_length_strain_pct = std::max(rep.max_length_strain_pct, audits[wi].max_strain_pct);
    tip_disp_sum += static_cast<double>(audits[wi].tip_d_mm);
    rep.max_tip_displacement_mm = std::max(rep.max_tip_displacement_mm, audits[wi].tip_d_mm);
  }

  if (rep.strands_solved > 0u) {
    rep.mean_tip_displacement_mm = static_cast<float>(tip_disp_sum / static_cast<double>(rep.strands_solved));
  }
  return rep;
}

HairPhysicsReport solve_single_hair_strand_xpbd(
    std::vector<std::array<float, 3>>& in_out_spine,
    const HairCollisionRig& rig,
    const HairPhysicsParams& params,
    uint32_t seed,
    float stiffness_mult) {
  if (in_out_spine.size() < 2u || !params.enable_physics) return {};
  std::vector<HairStrandState> batch;
  batch.push_back(init_hair_strand_state(in_out_spine, seed, stiffness_mult, false));
  const HairPhysicsReport rep = solve_hair_strands_xpbd(batch, rig, params);
  in_out_spine = std::move(batch[0].pos);
  return rep;
}

}  // namespace bs::physics
