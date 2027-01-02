// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Multi-Threaded Perineal and Mucocutaneous Multi-Part Soft-Tissue XPBD Compliance Physics Engine
 * (`bs::physics`, C++23).
 *
 * Strictly guarded under `#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)`.
 * Under `BS_EDITION_FULL == 0` (`CENSORED`), clean zero-cost no-op stubs are compiled.
 */
#include "physics/perineal_soft_tissue_xpbd.h"

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <queue>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/parallel_for.h"
#include "physics/perineal_finger_traction.h"

namespace bs::physics {
namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kRefAnchorLengthM = 0.020f;
constexpr float kProbeClearanceMarginM = 0.00025f;
constexpr size_t kChunkVerts = 128u;
constexpr size_t kChunkConstraints = 256u;

struct V3 { float x = 0.0f, y = 0.0f, z = 0.0f; };

inline V3 to_v3(const std::array<float, 3>& a) noexcept { return {a[0], a[1], a[2]}; }
inline std::array<float, 3> to_arr(const V3& v) noexcept { return {v.x, v.y, v.z}; }
inline V3 operator+(const V3& a, const V3& b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 operator-(const V3& a, const V3& b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 operator-(const V3& a) noexcept { return {-a.x, -a.y, -a.z}; }
inline V3 operator*(const V3& a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
inline float dot3(const V3& a, const V3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross3(const V3& a, const V3& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float len2_3(const V3& a) noexcept { return dot3(a, a); }
inline float len3(const V3& a) noexcept { return std::sqrt(std::max(0.0f, dot3(a, a))); }
inline bool is_finite3(const V3& a) noexcept { return std::isfinite(a.x) && std::isfinite(a.y) && std::isfinite(a.z); }
inline V3 norm3(const V3& a, const V3& fb = {0.0f, 1.0f, 0.0f}) noexcept {
  const float l = len3(a);
  return (l > 1e-8f) ? (a * (1.0f / l)) : fb;
}
inline float clamp01(float v) noexcept { return std::clamp(v, 0.0f, 1.0f); }
inline float smoothstep01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}
inline uint64_t make_edge_key(uint32_t a, uint32_t b) noexcept {
  return (static_cast<uint64_t>(std::min(a, b)) << 32u) | static_cast<uint64_t>(std::max(a, b));
}
inline int64_t make_cell_key(int ix, int iy, int iz) noexcept {
  const int64_t kx = static_cast<int64_t>(ix + 100000) & 0x1FFFFFLL;
  const int64_t ky = static_cast<int64_t>(iy + 100000) & 0x1FFFFFLL;
  const int64_t kz = static_cast<int64_t>(iz + 100000) & 0x1FFFFFLL;
  return (kx << 42) | (ky << 21) | kz;
}
inline PerinealTissueRegion sanitize_region(uint8_t raw) noexcept {
  return (raw < static_cast<uint8_t>(PerinealTissueRegion::Count))
             ? static_cast<PerinealTissueRegion>(raw)
             : PerinealTissueRegion::VestibuleMucosa;
}
inline V3 closest_point_on_segment(const V3& p, const V3& a, const V3& b) noexcept {
  const V3 ab = b - a;
  const float d2 = len2_3(ab);
  return (d2 < 1e-12f) ? a : (a + ab * clamp01(dot3(p - a, ab) / d2));
}

/// Exact Ericson Voronoi-region closest point on triangle (a, b, c).
inline V3 closest_point_on_triangle(const V3& p, const V3& a, const V3& b, const V3& c) noexcept {
  const V3 ab = b - a, ac = c - a, ap = p - a;
  const float d1 = dot3(ab, ap), d2 = dot3(ac, ap);
  if (d1 <= 0.0f && d2 <= 0.0f) return a;
  const V3 bp = p - b;
  const float d3 = dot3(ab, bp), d4 = dot3(ac, bp);
  if (d3 >= 0.0f && d4 <= d3) return b;
  const float vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
    const float den = d1 - d3;
    return a + ab * ((den > 1e-12f) ? (d1 / den) : 0.0f);
  }
  const V3 cp = p - c;
  const float d5 = dot3(ab, cp), d6 = dot3(ac, cp);
  if (d6 >= 0.0f && d5 <= d6) return c;
  const float vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
    const float den = d2 - d6;
    return a + ac * ((den > 1e-12f) ? (d2 / den) : 0.0f);
  }
  const float va = d3 * d6 - d5 * d4;
  if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
    const float num = d4 - d3, den = num + (d5 - d6);
    return b + (c - b) * ((den > 1e-12f) ? (num / den) : 0.0f);
  }
  const float sum = va + vb + vc;
  if (sum <= 1e-12f) return (a + b + c) * (1.0f / 3.0f);
  const float inv_s = 1.0f / sum;
  return a + ab * (vb * inv_s) + ac * (vc * inv_s);
}

inline float compute_dihedral_angle(const V3& pa, const V3& pb, const V3& pc, const V3& pd) noexcept {
  const V3 e = pb - pa;
  const float el = len3(e);
  if (el < 1e-7f) return 0.0f;
  const V3 n1 = cross3(e, pc - pa), n2 = cross3(pd - pa, e);
  const float l1 = len3(n1), l2 = len3(n2);
  if (l1 < 1e-10f || l2 < 1e-10f) return 0.0f;
  const V3 u1 = n1 * (1.0f / l1), u2 = n2 * (1.0f / l2);
  return std::atan2(dot3(cross3(u1, u2), e * (1.0f / el)), std::clamp(dot3(u1, u2), -1.0f, 1.0f));
}

struct EdgeConstraint { uint32_t a = 0u, b = 0u; float rest_len = 0.0f, rest_lat_align = 0.0f; uint8_t reg_a = 0u, reg_b = 0u; };
struct HingeConstraint { uint32_t a = 0u, b = 0u, c = 0u, d = 0u; float rest_dihedral = 0.0f; uint8_t reg_a = 0u, reg_b = 0u; };
struct SpatialTriEntry { int64_t key = 0; uint32_t tri_idx = 0u; };
struct ContactAccumulator {
  uint32_t probe_id = 0u, hits = 0u;
  V3 pos_sum{}, normal_sum{};
  float force_n_sum = 0.0f, force_t_sum = 0.0f, mu_sum = 0.0f, wetness_sum = 0.0f, slip_speed_sum = 0.0f;
  bool is_self_contact = false;
};

template <typename Fn>
inline void for_each_spatial_tri(const std::vector<SpatialTriEntry>& table, const V3& p, float inv_h, Fn&& fn) {
  const int64_t key = make_cell_key(
      static_cast<int>(std::floor(p.x * inv_h)),
      static_cast<int>(std::floor(p.y * inv_h)),
      static_cast<int>(std::floor(p.z * inv_h)));
  auto it = std::lower_bound(table.begin(), table.end(), key,
                             [](const SpatialTriEntry& e, int64_t k) { return e.key < k; });
  uint32_t last_t = 0xFFFFFFFFu;
  for (; it != table.end() && it->key == key; ++it) {
    if (it->tri_idx == last_t) continue;
    last_t = it->tri_idx;
    fn(it->tri_idx);
  }
}

struct BaseRegionProfile {
  float e_kpa, turg0, turg_ar, thick_m, rho, n_scale, t_scale, dry_mu, wet_mu, swell_m, age_soft, ar_stiff;
  bool pinned;
};

constexpr std::array<BaseRegionProfile, static_cast<size_t>(PerinealTissueRegion::Count)> kBaseProfiles{{
    {80.0f, 0.00f,  0.00f, 0.0060f, 1080.0f, 1.00f, 1.000f, 0.55f, 0.100f, 0.0000f, 0.00f, 0.00f, true},  // PubicFasciaAnchor
    {14.0f, 0.25f,  0.35f, 0.0180f,  920.0f, 1.05f, 0.850f, 0.55f, 0.080f, 0.0004f, 0.16f, 0.00f, false}, // MonsPubisAdipose
    {10.0f, 0.30f,  1.40f, 0.0110f,  950.0f, 0.90f, 0.620f, 0.58f, 0.060f, 0.0014f, 0.38f, 0.15f, false}, // LabiaMajoraL
    {10.0f, 0.30f,  1.40f, 0.0110f,  950.0f, 0.90f, 0.620f, 0.58f, 0.060f, 0.0014f, 0.38f, 0.15f, false}, // LabiaMajoraR
    { 2.5f, 0.18f,  2.00f, 0.0028f, 1020.0f, 0.72f, 0.440f, 0.62f, 0.045f, 0.0016f, 0.18f, 0.30f, false}, // LabiaMinoraL
    { 2.5f, 0.18f,  2.00f, 0.0028f, 1020.0f, 0.72f, 0.440f, 0.62f, 0.045f, 0.0016f, 0.18f, 0.30f, false}, // LabiaMinoraR
    { 3.0f, 0.20f,  1.00f, 0.0022f, 1015.0f, 0.78f, 0.085f, 0.62f, 0.045f, 0.0005f, 0.15f, 0.18f, false}, // ClitoralHood
    { 6.0f, 0.50f, 11.50f, 0.0055f, 1050.0f, 0.95f, 0.850f, 0.62f, 0.045f, 0.0022f, 0.00f, 0.00f, false}, // ClitoralGlans
    { 5.5f, 0.20f,  1.20f, 0.0045f, 1030.0f, 0.85f, 0.600f, 0.62f, 0.045f, 0.0006f, 0.16f, 0.20f, false}, // VestibuleMucosa
}};

}  // namespace

PerinealRegionMaterial evaluate_perineal_region_material(
    PerinealTissueRegion region, float age_years, float arousal_01) noexcept {
  const auto reg = sanitize_region(static_cast<uint8_t>(region));
  const auto& bp = kBaseProfiles[static_cast<size_t>(reg)];
  const float postmeno = smoothstep01(55.0f, 85.0f, std::clamp(age_years, 18.0f, 95.0f));
  const float ar = clamp01(arousal_01);

  PerinealRegionMaterial m{};
  m.density_kg_m3 = bp.rho; m.dry_friction_mu = bp.dry_mu; m.wet_friction_mu = bp.wet_mu; m.is_pinned = bp.pinned;
  if (reg == PerinealTissueRegion::ClitoralGlans) {
    const float ar_stiff = std::pow(ar, 1.35f);
    m.youngs_modulus_kpa = bp.e_kpa + 22.0f * ar_stiff;
    m.turgor_pressure_kpa = bp.turg0 + bp.turg_ar * std::pow(ar, 1.20f);
    m.thickness_m = bp.thick_m;
    m.normal_tether_scale = bp.n_scale + 0.40f * ar_stiff;
    m.tangent_tether_scale = bp.t_scale + 0.25f * ar_stiff;
    m.arousal_swelling_m = bp.swell_m * std::pow(ar, 1.10f);
  } else {
    m.youngs_modulus_kpa = bp.e_kpa * (1.0f - bp.age_soft * postmeno) * (1.0f + bp.ar_stiff * ar);
    m.turgor_pressure_kpa = bp.turg0 + bp.turg_ar * ar;
    m.thickness_m = bp.thick_m * (1.0f - 0.45f * bp.age_soft * postmeno);
    m.normal_tether_scale = bp.n_scale;
    m.tangent_tether_scale = bp.t_scale;
    m.arousal_swelling_m = bp.swell_m * ar;
  }
  return m;
}

float evaluate_mucocutaneous_friction_mu(PerinealTissueRegion region, float wetness_01) noexcept {
  const auto m = evaluate_perineal_region_material(region, 28.0f, 0.0f);
  return m.wet_friction_mu + (m.dry_friction_mu - m.wet_friction_mu) * std::pow(1.0f - clamp01(wetness_01), 1.6f);
}

struct PerinealSoftTissueXpbdSolver::Impl {
  bool initialized = false, has_glans = false;
  size_t nv = 0u, nt = 0u;
  float rest_midline_x = 0.0f, vestibule_half_w = 0.008f;
  V3 glans_centroid{};

  std::vector<V3> p_rest, n_rest, p_live, p_prev, v_live;
  std::vector<float> area, vertex_wetness, fold_arch_env, rest_lat_offset;
  std::vector<uint8_t> regions;
  std::vector<uint32_t> indices, adj_offsets, adj_indices, vtri_offsets, vtri_indices;

  std::vector<EdgeConstraint> edges;
  std::vector<std::vector<uint32_t>> edge_color_batches;
  std::vector<uint32_t> edge_overflow;
  std::vector<HingeConstraint> hinges;
  std::vector<std::vector<uint32_t>> hinge_color_batches;
  std::vector<uint32_t> hinge_overflow;
  std::vector<traction_detail::SubcutaneousFascialLink> fascial_links;
  std::vector<std::vector<uint32_t>> fascial_color_batches;
  std::vector<uint32_t> fascial_overflow;

  std::vector<uint32_t> majora_l_verts, majora_r_verts, majora_l_tris, majora_r_tris;
  std::vector<uint32_t> minora_l_verts, minora_r_verts, minora_l_tris, minora_r_tris;
  std::vector<uint32_t> hood_verts, glans_tris;

  // Reusable per-step scratch buffers (zero steady-state heap churn)
  std::vector<float> inv_m, base_mass, force_n_load, self_pen_a, self_pen_b;
  std::vector<V3> ext_force, tmp_pos, tri_normals, corr_a, corr_b;
  std::vector<uint8_t> corr_hit_a, corr_hit_b;
  std::vector<SpatialTriEntry> spatial_a, spatial_b;
  std::vector<ContactAccumulator> self_contact_acc;

  void build_spatial_tri_table(
      const std::vector<uint32_t>& tri_list, float cell_h, float pad, std::vector<SpatialTriEntry>& table) const {
    table.clear();
    if (tri_list.empty()) return;
    const float inv_h = 1.0f / std::max(1e-4f, cell_h);
    table.reserve(tri_list.size() * 4u);
    for (uint32_t t : tri_list) {
      const V3& a = p_live[indices[t * 3u]];
      const V3& b = p_live[indices[t * 3u + 1u]];
      const V3& c = p_live[indices[t * 3u + 2u]];
      const int ix0 = static_cast<int>(std::floor((std::min({a.x, b.x, c.x}) - pad) * inv_h));
      const int ix1 = std::min(ix0 + 6, static_cast<int>(std::floor((std::max({a.x, b.x, c.x}) + pad) * inv_h)));
      const int iy0 = static_cast<int>(std::floor((std::min({a.y, b.y, c.y}) - pad) * inv_h));
      const int iy1 = std::min(iy0 + 6, static_cast<int>(std::floor((std::max({a.y, b.y, c.y}) + pad) * inv_h)));
      const int iz0 = static_cast<int>(std::floor((std::min({a.z, b.z, c.z}) - pad) * inv_h));
      const int iz1 = std::min(iz0 + 6, static_cast<int>(std::floor((std::max({a.z, b.z, c.z}) + pad) * inv_h)));
      for (int ix = ix0; ix <= ix1; ++ix) {
        for (int iy = iy0; iy <= iy1; ++iy) {
          for (int iz = iz0; iz <= iz1; ++iz) table.push_back({make_cell_key(ix, iy, iz), t});
        }
      }
    }
    std::sort(table.begin(), table.end(), [](const SpatialTriEntry& x, const SpatialTriEntry& y) {
      return (x.key != y.key) ? (x.key < y.key) : (x.tri_idx < y.tri_idx);
    });
  }

  /// Multi-threaded Jacobi bilateral self-collision guard preventing L/R fold interpenetration.
  size_t resolve_bilateral_pair(
      const std::vector<uint32_t>& verts_l, const std::vector<uint32_t>& tris_l,
      const std::vector<uint32_t>& verts_r, const std::vector<uint32_t>& tris_r,
      const V3& left_axis, float min_clear, float dt_sub, int sweeps,
      bool record_self, float global_wet) {
    if (verts_l.empty() || verts_r.empty() || tris_l.empty() || tris_r.empty()) return 0u;
    // Fast O(N) bilateral separation early-out: if closest L/R projections along left_axis already
    // exceed search_d, zero bilateral collision is possible -> skip spatial-hash sorting cleanly!
    const float search_d = std::max(0.0090f, min_clear * 8.0f);
    {
      float min_l = std::numeric_limits<float>::max(), max_r = -std::numeric_limits<float>::max();
      for (uint32_t vi : verts_l) min_l = std::min(min_l, dot3(p_live[vi], left_axis));
      for (uint32_t vi : verts_r) max_r = std::max(max_r, dot3(p_live[vi], left_axis));
      if (min_l - max_r > search_d) return 0u;
    }
    const float cell_h = std::max(0.0060f, min_clear * 6.0f);
    const float pad = std::max(0.0024f, min_clear * 3.0f);
    const float inv_h = 1.0f / cell_h;
    const float dt2 = std::max(1e-8f, dt_sub * dt_sub);
    size_t total_res = 0u;

    for (int sw = 0; sw < sweeps; ++sw) {
      build_spatial_tri_table(tris_r, cell_h, pad, spatial_b);
      build_spatial_tri_table(tris_l, cell_h, pad, spatial_a);

      auto query_side = [&](const std::vector<uint32_t>& q_verts, const std::vector<SpatialTriEntry>& opp_tbl,
                            float side_sign, std::vector<V3>& out_corr,
                            std::vector<uint8_t>& out_hit, std::vector<float>& out_pen) {
        const V3 side_dir = left_axis * side_sign;
        out_corr.resize(q_verts.size()); out_hit.resize(q_verts.size()); out_pen.resize(q_verts.size());
        bs::parallel_for_range(0u, q_verts.size(), [&](size_t b_i, size_t e_i) {
          for (size_t k = b_i; k < e_i; ++k) {
            const uint32_t vi = q_verts[k];
            out_corr[k] = {}; out_hit[k] = 0u; out_pen[k] = 0.0f;
            if (inv_m[vi] <= 0.0f) continue;
            const V3 p = p_live[vi];
            float worst_pen = 0.0f;
            V3 best_push = side_dir;
            for_each_spatial_tri(opp_tbl, p, inv_h, [&](uint32_t t) {
              const V3& a = p_live[indices[t * 3u]];
              const V3& b = p_live[indices[t * 3u + 1u]];
              const V3& c = p_live[indices[t * 3u + 2u]];
              const V3 q = closest_point_on_triangle(p, a, b, c);
              const V3 diff = p - q;
              const float dist = len3(diff);
              if (dist > search_d) return;
              const V3 tri_n = norm3(cross3(b - a, c - a), side_dir);
              const float sag_gap = dot3(diff, side_dir);
              const float perp_d = len3(diff - side_dir * sag_gap);
              if (dot3(tri_n, side_dir) > 0.15f) {
                const float sd = dot3(diff, tri_n);
                if (sd < min_clear && sd > -0.016f && len3(diff - tri_n * sd) < 0.0035f && min_clear - sd > worst_pen) {
                  worst_pen = min_clear - sd; best_push = tri_n;
                }
              }
              if (perp_d < 0.0045f && sag_gap < min_clear && sag_gap > -0.016f && min_clear - sag_gap > worst_pen) {
                worst_pen = min_clear - sag_gap; best_push = side_dir;
              }
              if (dist < min_clear && min_clear - dist > worst_pen) {
                worst_pen = min_clear - dist;
                best_push = (sag_gap >= 0.0f && dist > 1e-6f) ? (diff * (1.0f / dist)) : side_dir;
              }
            });
            if (worst_pen > 1e-7f) { out_corr[k] = best_push * worst_pen; out_hit[k] = 1u; out_pen[k] = worst_pen; }
          }
        }, kChunkVerts);
      };

      query_side(verts_l, spatial_b, +1.0f, corr_a, corr_hit_a, self_pen_a);
      query_side(verts_r, spatial_a, -1.0f, corr_b, corr_hit_b, self_pen_b);
      const float relax = (sw + 1 == sweeps) ? 0.72f : 0.58f;
      auto apply_side = [&](const std::vector<uint32_t>& q_verts, const std::vector<V3>& corr,
                            const std::vector<uint8_t>& hit, const std::vector<float>& pens) {
        size_t hits = 0u;
        for (size_t k = 0u; k < q_verts.size(); ++k) {
          if (!hit[k]) continue;
          ++hits;
          const uint32_t vi = q_verts[k];
          const V3 dp = corr[k] * relax;
          p_live[vi] = p_live[vi] + dp;
          if (record_self && sw == 0) {
            const float fn = (inv_m[vi] > 0.0f) ? (pens[k] * 0.5f / (inv_m[vi] * dt2)) : 0.0f;
            const float w_eff = std::max(global_wet, vertex_wetness[vi]);
            auto& acc = self_contact_acc[vi];
            acc.probe_id = kPerinealSelfContactProbeId; acc.is_self_contact = true;
            acc.pos_sum = acc.pos_sum + p_live[vi]; acc.normal_sum = acc.normal_sum + norm3(dp, left_axis);
            acc.force_n_sum += fn; acc.wetness_sum += w_eff; ++acc.hits;
            acc.mu_sum += evaluate_mucocutaneous_friction_mu(sanitize_region(regions[vi]), w_eff);
          }
        }
        return hits;
      };
      const size_t hl = apply_side(verts_l, corr_a, corr_hit_a, self_pen_a);
      const size_t hr = apply_side(verts_r, corr_b, corr_hit_b, self_pen_b);
      total_res += hl + hr;
      if (hl == 0u && hr == 0u) break;
    }
    return total_res;
  }

  /// Non-clipping gliding barrier keeping `ClitoralHood` smoothly above outward-facing `ClitoralGlans` dome.
  size_t resolve_hood_glans_barrier(float clear_m) {
    if (hood_verts.empty() || glans_tris.empty()) return 0u;
    const float cell_h = std::max(0.0040f, clear_m * 5.0f), inv_h = 1.0f / cell_h;
    const float search_d = std::max(0.0045f, clear_m * 5.0f);
    build_spatial_tri_table(glans_tris, cell_h, std::max(0.0025f, clear_m * 3.0f), spatial_a);
    corr_a.resize(hood_verts.size()); corr_hit_a.resize(hood_verts.size());

    bs::parallel_for_range(0u, hood_verts.size(), [&](size_t b_i, size_t e_i) {
      for (size_t k = b_i; k < e_i; ++k) {
        const uint32_t vi = hood_verts[k];
        corr_a[k] = {}; corr_hit_a[k] = 0u;
        if (inv_m[vi] <= 0.0f) continue;
        const V3 p = p_live[vi], nr = n_rest[vi];
        float worst_pen = 0.0f;
        V3 best_push = nr;
        for_each_spatial_tri(spatial_a, p, inv_h, [&](uint32_t t) {
          const V3& a = p_live[indices[t * 3u]];
          const V3& b = p_live[indices[t * 3u + 1u]];
          const V3& c = p_live[indices[t * 3u + 2u]];
          const V3 q = closest_point_on_triangle(p, a, b, c);
          const V3 diff = p - q;
          const float dist = len3(diff);
          if (dist > search_d) return;
          const V3 gn = norm3(cross3(b - a, c - a), nr);
          // Only enforce signed barrier against outward-facing dorsal glans dome (never posterior underside!)
          if (dot3(gn, nr) > 0.15f) {
            const float sd = dot3(diff, gn);
            if (sd < clear_m && sd > -0.006f && len3(diff - gn * sd) < 0.0025f && clear_m - sd > worst_pen) {
              worst_pen = clear_m - sd; best_push = gn;
            }
          } else if (dist < clear_m && clear_m - dist > worst_pen) {
            worst_pen = clear_m - dist;
            // Push strictly outward along glans surface normal (never inward along closed-hood underside normal!)
            best_push = (dot3(diff, gn) > 0.0f && dist > 1e-6f) ? (diff * (1.0f / dist)) : gn;
          }
        });
        if (worst_pen > 1e-7f) { corr_a[k] = best_push * worst_pen; corr_hit_a[k] = 1u; }
      }
    }, kChunkVerts);

    size_t res = 0u;
    for (size_t k = 0u; k < hood_verts.size(); ++k) {
      if (corr_hit_a[k]) { p_live[hood_verts[k]] = p_live[hood_verts[k]] + corr_a[k]; ++res; }
    }
    return res;
  }

  /// Measures exact bilateral signed separation (positive = clean clearance, negative = penetration).
  void measure_bilateral_clearance(
      const std::vector<uint32_t>& verts_l, const std::vector<uint32_t>& tris_r,
      const V3& left_axis, bool& has_sample, float& min_gap_m) {
    if (verts_l.empty() || tris_r.empty()) return;
    const float cell_h = 0.0080f, inv_h = 1.0f / cell_h;
    build_spatial_tri_table(tris_r, cell_h, 0.0060f, spatial_b);
    std::vector<float> v_min(verts_l.size(), std::numeric_limits<float>::max());

    bs::parallel_for_range(0u, verts_l.size(), [&](size_t b_i, size_t e_i) {
      for (size_t k = b_i; k < e_i; ++k) {
        const V3 p = p_live[verts_l[k]];
        float best = std::numeric_limits<float>::max();
        for_each_spatial_tri(spatial_b, p, inv_h, [&](uint32_t t) {
          const V3 q = closest_point_on_triangle(
              p, p_live[indices[t * 3u]], p_live[indices[t * 3u + 1u]], p_live[indices[t * 3u + 2u]]);
          const V3 diff = p - q;
          const float sg = dot3(diff, left_axis);
          if (len3(diff - left_axis * sg) < 0.0055f) best = std::min(best, sg);
        });
        v_min[k] = best;
      }
    }, kChunkVerts);

    float found = std::numeric_limits<float>::max();
    for (float g : v_min) found = std::min(found, g);
    if (found == std::numeric_limits<float>::max()) {
      float min_l = std::numeric_limits<float>::max(), max_r = -std::numeric_limits<float>::max();
      for (uint32_t vi : verts_l) min_l = std::min(min_l, dot3(p_live[vi], left_axis));
      for (uint32_t t : tris_r) {
        for (size_t k = 0u; k < 3u; ++k) max_r = std::max(max_r, dot3(p_live[indices[t * 3u + k]], left_axis));
      }
      if (min_l < std::numeric_limits<float>::max() && max_r > -std::numeric_limits<float>::max()) found = min_l - max_r;
    }
    if (found < std::numeric_limits<float>::max()) {
      min_gap_m = has_sample ? std::min(min_gap_m, found) : found;
      has_sample = true;
    }
  }

  /// Lock-free parallel smooth area-weighted normal recomputation via CSR incident triangles.
  void recompute_mesh_normals(anatomy::ProceduralBoneMesh& mesh) {
    if (nv == 0u || nt == 0u) return;
    if (mesh.normals.size() != nv * 3u) mesh.normals.assign(nv * 3u, 0.0f);
    tri_normals.resize(nt);
    bs::parallel_for_range(0u, nt, [&](size_t tb, size_t te) {
      for (size_t t = tb; t < te; ++t) {
        tri_normals[t] = cross3(
            p_live[indices[t * 3u + 1u]] - p_live[indices[t * 3u]],
            p_live[indices[t * 3u + 2u]] - p_live[indices[t * 3u]]);
      }
    }, kChunkConstraints);
    bs::parallel_for_range(0u, nv, [&](size_t vb, size_t ve) {
      for (size_t i = vb; i < ve; ++i) {
        V3 acc{};
        for (uint32_t k = vtri_offsets[i]; k < vtri_offsets[i + 1u]; ++k) acc = acc + tri_normals[vtri_indices[k]];
        const V3 nn = (len2_3(acc) > 1e-16f) ? norm3(acc, n_rest[i]) : n_rest[i];
        mesh.normals[i * 3u] = nn.x; mesh.normals[i * 3u + 1u] = nn.y; mesh.normals[i * 3u + 2u] = nn.z;
      }
    }, kChunkVerts);
  }
};

PerinealSoftTissueXpbdSolver::PerinealSoftTissueXpbdSolver() = default;
PerinealSoftTissueXpbdSolver::~PerinealSoftTissueXpbdSolver() = default;
PerinealSoftTissueXpbdSolver::PerinealSoftTissueXpbdSolver(PerinealSoftTissueXpbdSolver&&) noexcept = default;
PerinealSoftTissueXpbdSolver& PerinealSoftTissueXpbdSolver::operator=(PerinealSoftTissueXpbdSolver&&) noexcept = default;

bool PerinealSoftTissueXpbdSolver::initialize(
    const anatomy::ProceduralBoneMesh& rest_mesh, const std::vector<uint8_t>& vertex_regions) {
  const size_t nv = rest_mesh.positions.size() / 3u;
  const size_t nt = rest_mesh.indices.size() / 3u;
  if (nv < 3u || nt < 1u) { impl_.reset(); return false; }

  auto st = std::make_unique<Impl>();
  st->nv = nv;
  st->p_rest.resize(nv); st->n_rest.resize(nv); st->p_live.resize(nv); st->p_prev.resize(nv);
  st->v_live.assign(nv, {}); st->area.assign(nv, 0.0f); st->vertex_wetness.assign(nv, 0.0f);
  st->regions.assign(nv, static_cast<uint8_t>(PerinealTissueRegion::VestibuleMucosa));
  st->indices.reserve(nt * 3u);

  const bool has_reg = (vertex_regions.size() == nv), has_nrm = (rest_mesh.normals.size() == nv * 3u);
  for (size_t i = 0u; i < nv; ++i) {
    const V3 p{rest_mesh.positions[i * 3u], rest_mesh.positions[i * 3u + 1u], rest_mesh.positions[i * 3u + 2u]};
    st->p_rest[i] = is_finite3(p) ? p : V3{};
    st->p_live[i] = st->p_rest[i]; st->p_prev[i] = st->p_rest[i];
    if (has_nrm) {
      const V3 nr{rest_mesh.normals[i * 3u], rest_mesh.normals[i * 3u + 1u], rest_mesh.normals[i * 3u + 2u]};
      st->n_rest[i] = is_finite3(nr) ? norm3(nr, {0.0f, 0.0f, 1.0f}) : V3{0.0f, 0.0f, 1.0f};
    } else { st->n_rest[i] = {0.0f, 0.0f, 1.0f}; }
    if (has_reg) st->regions[i] = static_cast<uint8_t>(sanitize_region(vertex_regions[i]));
  }

  struct EdgeAdj { uint32_t c = 0u, d = 0u; uint8_t cnt = 0u; };
  std::unordered_map<uint64_t, EdgeAdj> edge_map;
  edge_map.reserve(nt * 2u);
  std::vector<V3> n_acc(nv);
  std::vector<uint32_t> vtri_cnt(nv, 0u);
  std::vector<std::vector<uint32_t>> adj_tmp(nv);

  for (size_t t = 0u; t < nt; ++t) {
    const uint32_t i0 = rest_mesh.indices[t * 3u], i1 = rest_mesh.indices[t * 3u + 1u], i2 = rest_mesh.indices[t * 3u + 2u];
    if (i0 >= nv || i1 >= nv || i2 >= nv || i0 == i1 || i1 == i2 || i2 == i0) continue;
    const uint32_t vt = static_cast<uint32_t>(st->indices.size() / 3u);
    st->indices.insert(st->indices.end(), {i0, i1, i2});
    ++vtri_cnt[i0]; ++vtri_cnt[i1]; ++vtri_cnt[i2];
    const V3 fn = cross3(st->p_rest[i1] - st->p_rest[i0], st->p_rest[i2] - st->p_rest[i0]);
    const float share = (0.5f * len3(fn)) * (1.0f / 3.0f);
    st->area[i0] += share; st->area[i1] += share; st->area[i2] += share;
    n_acc[i0] = n_acc[i0] + fn; n_acc[i1] = n_acc[i1] + fn; n_acc[i2] = n_acc[i2] + fn;
    const uint32_t te[3][3] = {{i0, i1, i2}, {i1, i2, i0}, {i2, i0, i1}};
    for (int e = 0; e < 3; ++e) {
      auto& adj = edge_map[make_edge_key(te[e][0], te[e][1])];
      if (adj.cnt == 0u) { adj.c = te[e][2]; adj.cnt = 1u; }
      else if (adj.cnt == 1u && te[e][2] != adj.c) { adj.d = te[e][2]; adj.cnt = 2u; }
    }
    auto has_r = [&](PerinealTissueRegion r) noexcept {
      const uint8_t ru = static_cast<uint8_t>(r);
      return st->regions[i0] == ru || st->regions[i1] == ru || st->regions[i2] == ru;
    };
    if (has_r(PerinealTissueRegion::LabiaMajoraL)) st->majora_l_tris.push_back(vt);
    if (has_r(PerinealTissueRegion::LabiaMajoraR)) st->majora_r_tris.push_back(vt);
    if (has_r(PerinealTissueRegion::LabiaMinoraL)) st->minora_l_tris.push_back(vt);
    if (has_r(PerinealTissueRegion::LabiaMinoraR)) st->minora_r_tris.push_back(vt);
    if (has_r(PerinealTissueRegion::ClitoralGlans)) st->glans_tris.push_back(vt);
  }
  st->nt = st->indices.size() / 3u;
  if (st->nt == 0u) { impl_.reset(); return false; }

  double maj_lx = 0.0, maj_rx = 0.0, min_lx = 0.0, min_rx = 0.0;
  size_t maj_ln = 0u, maj_rn = 0u, min_ln = 0u, min_rn = 0u, gl_n = 0u;
  V3 gl_acc{};
  constexpr size_t kNReg = static_cast<size_t>(PerinealTissueRegion::Count);
  std::array<float, kNReg> y_min{}, y_max{};
  y_min.fill(std::numeric_limits<float>::max()); y_max.fill(-std::numeric_limits<float>::max());

  for (size_t i = 0u; i < nv; ++i) {
    st->area[i] = std::max(1.0e-7f, st->area[i]);
    if (!has_nrm && len2_3(n_acc[i]) > 1e-16f) st->n_rest[i] = norm3(n_acc[i], {0.0f, 0.0f, 1.0f});
    const uint8_t ru = st->regions[i];
    const auto r = static_cast<PerinealTissueRegion>(ru);
    y_min[ru] = std::min(y_min[ru], st->p_rest[i].y); y_max[ru] = std::max(y_max[ru], st->p_rest[i].y);
    if (r == PerinealTissueRegion::LabiaMajoraL) { st->majora_l_verts.push_back(static_cast<uint32_t>(i)); maj_lx += st->p_rest[i].x; ++maj_ln; }
    else if (r == PerinealTissueRegion::LabiaMajoraR) { st->majora_r_verts.push_back(static_cast<uint32_t>(i)); maj_rx += st->p_rest[i].x; ++maj_rn; }
    else if (r == PerinealTissueRegion::LabiaMinoraL) { st->minora_l_verts.push_back(static_cast<uint32_t>(i)); min_lx += st->p_rest[i].x; ++min_ln; }
    else if (r == PerinealTissueRegion::LabiaMinoraR) { st->minora_r_verts.push_back(static_cast<uint32_t>(i)); min_rx += st->p_rest[i].x; ++min_rn; }
    else if (r == PerinealTissueRegion::ClitoralHood) st->hood_verts.push_back(static_cast<uint32_t>(i));
    else if (r == PerinealTissueRegion::ClitoralGlans) { gl_acc = gl_acc + st->p_rest[i]; ++gl_n; }
  }
  if (maj_ln > 0u && maj_rn > 0u) st->rest_midline_x = static_cast<float>(0.5 * (maj_lx / static_cast<double>(maj_ln) + maj_rx / static_cast<double>(maj_rn)));
  else if (min_ln > 0u && min_rn > 0u) st->rest_midline_x = static_cast<float>(0.5 * (min_lx / static_cast<double>(min_ln) + min_rx / static_cast<double>(min_rn)));
  if (gl_n > 0u) { st->glans_centroid = gl_acc * (1.0f / static_cast<float>(gl_n)); st->has_glans = true; }

  st->vtri_offsets.assign(nv + 1u, 0u);
  for (size_t i = 0u; i < nv; ++i) st->vtri_offsets[i + 1u] = st->vtri_offsets[i] + vtri_cnt[i];
  st->vtri_indices.resize(st->vtri_offsets[nv]);
  auto vtri_cur = st->vtri_offsets;
  for (size_t t = 0u; t < st->nt; ++t) {
    for (size_t k = 0u; k < 3u; ++k) st->vtri_indices[vtri_cur[st->indices[t * 3u + k]]++] = static_cast<uint32_t>(t);
  }

  st->edges.reserve(edge_map.size()); st->hinges.reserve(edge_map.size());
  for (const auto& [ek, adj] : edge_map) {
    const uint32_t a = static_cast<uint32_t>(ek >> 32u), b = static_cast<uint32_t>(ek & 0xFFFFFFFFu);
    const V3 d = st->p_rest[b] - st->p_rest[a];
    const float l0 = len3(d);
    if (l0 < 1e-6f) continue;
    st->edges.push_back({a, b, l0, std::fabs(d.x) / l0, st->regions[a], st->regions[b]});
    adj_tmp[a].push_back(b); adj_tmp[b].push_back(a);
    if (adj.cnt == 2u) {
      st->hinges.push_back({a, b, adj.c, adj.d,
                            compute_dihedral_angle(st->p_rest[a], st->p_rest[b], st->p_rest[adj.c], st->p_rest[adj.d]),
                            st->regions[a], st->regions[b]});
    }
  }
  std::sort(st->edges.begin(), st->edges.end(), [](const EdgeConstraint& x, const EdgeConstraint& y) {
    return (x.a != y.a) ? (x.a < y.a) : (x.b < y.b);
  });
  std::sort(st->hinges.begin(), st->hinges.end(), [](const HingeConstraint& x, const HingeConstraint& y) {
    return (x.a != y.a) ? (x.a < y.a) : ((x.b != y.b) ? (x.b < y.b) : (x.c < y.c));
  });

  // Greedy 64-bit mask graph coloring for race-free parallel edge & hinge batches
  std::vector<uint64_t> vm(nv, 0ULL), hm(nv, 0ULL);
  for (uint32_t ei = 0u; ei < static_cast<uint32_t>(st->edges.size()); ++ei) {
    const auto& ec = st->edges[ei];
    const uint64_t used = vm[ec.a] | vm[ec.b];
    if (used != ~0ULL) {
      const unsigned col = static_cast<unsigned>(std::countr_one(used));
      vm[ec.a] |= (1ULL << col); vm[ec.b] |= (1ULL << col);
      if (col >= st->edge_color_batches.size()) st->edge_color_batches.resize(col + 1u);
      st->edge_color_batches[col].push_back(ei);
    } else { st->edge_overflow.push_back(ei); }
  }
  for (uint32_t hi = 0u; hi < static_cast<uint32_t>(st->hinges.size()); ++hi) {
    const auto& hc = st->hinges[hi];
    const uint64_t used = hm[hc.a] | hm[hc.b] | hm[hc.c] | hm[hc.d];
    if (used != ~0ULL) {
      const unsigned col = static_cast<unsigned>(std::countr_one(used));
      const uint64_t bit = 1ULL << col;
      hm[hc.a] |= bit; hm[hc.b] |= bit; hm[hc.c] |= bit; hm[hc.d] |= bit;
      if (col >= st->hinge_color_batches.size()) st->hinge_color_batches.resize(col + 1u);
      st->hinge_color_batches[col].push_back(hi);
    } else { st->hinge_overflow.push_back(hi); }
  }

  // Build & graph-color compliant cross-submesh subcutaneous fascial links uniting continuous
  // multi-part perineal soft tissues (empty on single-region patches, never bridging L<->R or Hood<->Glans).
  st->fascial_links = traction_detail::build_subcutaneous_fascial_links(
      rest_mesh.positions.data(), st->regions.data(), nv, 0.0072f);
  std::vector<uint64_t> fm(nv, 0ULL);
  for (uint32_t fi = 0u; fi < static_cast<uint32_t>(st->fascial_links.size()); ++fi) {
    const auto& fl = st->fascial_links[fi];
    const uint64_t used = fm[fl.a] | fm[fl.b];
    if (used != ~0ULL) {
      const unsigned col = static_cast<unsigned>(std::countr_one(used));
      const uint64_t bit = 1ULL << col;
      fm[fl.a] |= bit; fm[fl.b] |= bit;
      if (col >= st->fascial_color_batches.size()) st->fascial_color_batches.resize(col + 1u);
      st->fascial_color_batches[col].push_back(fi);
    } else { st->fascial_overflow.push_back(fi); }
  }

  st->adj_offsets.assign(nv + 1u, 0u);
  for (size_t i = 0u; i < nv; ++i) {
    std::sort(adj_tmp[i].begin(), adj_tmp[i].end());
    adj_tmp[i].erase(std::unique(adj_tmp[i].begin(), adj_tmp[i].end()), adj_tmp[i].end());
    st->adj_offsets[i + 1u] = st->adj_offsets[i] + static_cast<uint32_t>(adj_tmp[i].size());
  }
  st->adj_indices.reserve(st->adj_offsets[nv]);
  for (size_t i = 0u; i < nv; ++i) st->adj_indices.insert(st->adj_indices.end(), adj_tmp[i].begin(), adj_tmp[i].end());

  // Topological BFS distance from PubicFasciaAnchor prevents sharp edge-strain steps near pinned rims
  std::vector<uint8_t> anchor_ring(nv, 5u);
  std::queue<uint32_t> bfs;
  for (size_t i = 0u; i < nv; ++i) {
    if (st->regions[i] == static_cast<uint8_t>(PerinealTissueRegion::PubicFasciaAnchor)) {
      anchor_ring[i] = 0u; bfs.push(static_cast<uint32_t>(i));
    }
  }
  while (!bfs.empty()) {
    const uint32_t u = bfs.front(); bfs.pop();
    if (anchor_ring[u] >= 4u) continue;
    const uint8_t nd = static_cast<uint8_t>(anchor_ring[u] + 1u);
    for (uint32_t k = st->adj_offsets[u]; k < st->adj_offsets[u + 1u]; ++k) {
      const uint32_t nb = st->adj_indices[k];
      if (nd < anchor_ring[nb]) { anchor_ring[nb] = nd; bfs.push(nb); }
    }
  }

  st->fold_arch_env.assign(nv, 1.0f); st->rest_lat_offset.assign(nv, 0.0f);
  float vest_max_x = 0.0f;
  for (size_t i = 0u; i < nv; ++i) {
    const uint8_t ru = st->regions[i];
    st->rest_lat_offset[i] = st->p_rest[i].x - st->rest_midline_x;
    const float span_y = y_max[ru] - y_min[ru];
    const float arch = (span_y > 1e-4f)
                           ? std::pow(std::max(0.0f, std::sin(kPi * clamp01((st->p_rest[i].y - y_min[ru]) / span_y))), 1.10f)
                           : 1.0f;
    st->fold_arch_env[i] = arch * smoothstep01(0.0f, 4.0f, static_cast<float>(anchor_ring[i]));
    if (static_cast<PerinealTissueRegion>(ru) == PerinealTissueRegion::VestibuleMucosa) {
      vest_max_x = std::max(vest_max_x, std::fabs(st->rest_lat_offset[i]));
    }
  }
  st->vestibule_half_w = std::max(0.004f, vest_max_x);
  st->inv_m.assign(nv, 1.0f); st->base_mass.assign(nv, 1e-5f);
  st->ext_force.assign(nv, {}); st->force_n_load.assign(nv, 0.0f);
  st->tmp_pos.resize(nv); st->self_contact_acc.resize(nv);
  st->initialized = true;
  impl_ = std::move(st);
  return true;
}

void PerinealSoftTissueXpbdSolver::reset(anatomy::ProceduralBoneMesh& mesh) {
  if (!impl_ || !impl_->initialized) return;
  impl_->p_live = impl_->p_rest; impl_->p_prev = impl_->p_rest; impl_->v_live.assign(impl_->nv, {});
  if (mesh.positions.size() == impl_->nv * 3u) {
    for (size_t i = 0u; i < impl_->nv; ++i) {
      mesh.positions[i * 3u] = impl_->p_rest[i].x;
      mesh.positions[i * 3u + 1u] = impl_->p_rest[i].y;
      mesh.positions[i * 3u + 2u] = impl_->p_rest[i].z;
    }
    impl_->recompute_mesh_normals(mesh);
  }
}

void PerinealSoftTissueXpbdSolver::set_vertex_wetness(const std::vector<float>& vertex_wetness_01) {
  if (!impl_ || !impl_->initialized) return;
  const size_t n = std::min(impl_->nv, vertex_wetness_01.size());
  for (size_t i = 0u; i < n; ++i) impl_->vertex_wetness[i] = clamp01(vertex_wetness_01[i]);
}

bool PerinealSoftTissueXpbdSolver::is_initialized() const noexcept { return impl_ && impl_->initialized; }
size_t PerinealSoftTissueXpbdSolver::vertex_count() const noexcept { return (impl_ && impl_->initialized) ? impl_->nv : 0u; }

PerinealXpbdReport PerinealSoftTissueXpbdSolver::step(
    anatomy::ProceduralBoneMesh& mesh, const PerinealPhysicsParams& params,
    const std::vector<SoftTissueContactProbe>& probes, float dt_s) {
  PerinealXpbdReport rep{};
  if (!impl_ || !impl_->initialized) return rep;
  const size_t nv = impl_->nv;
  if (mesh.positions.size() != nv * 3u) return rep;
  rep.vertex_count = nv; rep.edge_count = impl_->edges.size(); rep.hinge_count = impl_->hinges.size();

  bs::parallel_for_range(0u, nv, [&](size_t vb, size_t ve) {
    for (size_t i = vb; i < ve; ++i) {
      const V3 mp{mesh.positions[i * 3u], mesh.positions[i * 3u + 1u], mesh.positions[i * 3u + 2u]};
      impl_->p_live[i] = is_finite3(mp) ? mp : impl_->p_rest[i];
    }
  }, kChunkVerts);

  const float dt_total = std::clamp(dt_s, 0.001f, 0.050f);
  const int substeps = std::clamp(params.substeps, 2, 32);
  const float dt_sub = dt_total / static_cast<float>(substeps), dt2 = dt_sub * dt_sub;
  const float arousal = clamp01(params.arousal_01), global_wet = clamp01(params.global_wetness_01);
  const float abd_factor = std::sin(std::clamp(params.thigh_abduction_deg, 0.0f, 75.0f) * (kPi / 180.0f)) /
                           std::sin(45.0f * kPi / 180.0f);
  const float max_disp = std::max(0.004f, params.max_displacement_m);
  const float damp_sub = std::pow(1.0f - std::clamp(params.viscoelastic_damping_01, 0.0f, 0.95f), dt_sub / 0.016f);
  const V3 grav = params.enable_gravity ? to_v3(params.gravity_mps2) : V3{};
  const V3 left_axis = norm3(to_v3(params.bilateral_left_axis), {1.0f, 0.0f, 0.0f});
  const V3 cranial_axis = norm3(to_v3(params.cranial_axis), {0.0f, 1.0f, 0.0f});

  constexpr size_t kNReg = static_cast<size_t>(PerinealTissueRegion::Count);
  std::array<PerinealRegionMaterial, kNReg> reg_mat{};
  for (size_t r = 0u; r < kNReg; ++r) {
    reg_mat[r] = evaluate_perineal_region_material(static_cast<PerinealTissueRegion>(r), params.age_years, arousal);
  }

  std::vector<V3> p_target(nv), t_cranial(nv), t_lat(nv);
  std::vector<float> alpha_n(nv, 1.0f), alpha_tc(nv, 1.0f), alpha_tl(nv, 1.0f);
  bs::parallel_for_range(0u, nv, [&](size_t vb, size_t ve) {
    for (size_t i = vb; i < ve; ++i) {
      const uint8_t ru = impl_->regions[i];
      const auto reg = static_cast<PerinealTissueRegion>(ru);
      const auto& mat = reg_mat[ru];
      const float m_i = std::max(1.0e-6f, impl_->area[i] * mat.thickness_m * mat.density_kg_m3);
      impl_->base_mass[i] = m_i;
      impl_->inv_m[i] = mat.is_pinned ? 0.0f : (1.0f / m_i);

      const V3 nr = impl_->n_rest[i];
      V3 tc = cranial_axis - nr * dot3(cranial_axis, nr);
      if (len2_3(tc) < 1e-6f) tc = V3{0.0f, 0.0f, 1.0f} - nr * nr.z;
      tc = norm3(tc, {0.0f, 1.0f, 0.0f});
      t_cranial[i] = tc; t_lat[i] = norm3(cross3(nr, tc), left_axis);

      const float e_pa = std::max(250.0f, mat.youngs_modulus_kpa * 1000.0f);
      const float k_base = e_pa * impl_->area[i] / kRefAnchorLengthM;
      const float k_n = std::max(1e-4f, k_base * mat.normal_tether_scale * (1.0f + 0.08f * mat.turgor_pressure_kpa));
      const float k_tc = std::max(1e-5f, (e_pa / 2.9f) * impl_->area[i] / kRefAnchorLengthM * mat.tangent_tether_scale);
      alpha_n[i] = 1.0f / k_n; alpha_tc[i] = 1.0f / k_tc;
      alpha_tl[i] = 1.0f / std::max(1e-5f, k_tc * ((reg == PerinealTissueRegion::ClitoralHood) ? 2.4f : 1.0f));

      V3 tgt = impl_->p_rest[i];
      if (!mat.is_pinned) {
        if (mat.arousal_swelling_m > 1e-7f) {
          V3 sw_dir = nr;
          if (reg == PerinealTissueRegion::ClitoralGlans && impl_->has_glans) {
            const V3 rad = impl_->p_rest[i] - impl_->glans_centroid;
            if (len2_3(rad) > 1e-10f) sw_dir = norm3(nr * 0.55f + norm3(rad) * 0.45f, nr);
          }
          tgt = tgt + sw_dir * mat.arousal_swelling_m;
        }
        const float env = impl_->fold_arch_env[i];
        if (reg == PerinealTissueRegion::LabiaMajoraL) tgt = tgt + left_axis * ((0.0062f * abd_factor + 0.0010f * arousal) * env);
        else if (reg == PerinealTissueRegion::LabiaMajoraR) tgt = tgt - left_axis * ((0.0062f * abd_factor + 0.0010f * arousal) * env);
        else if (reg == PerinealTissueRegion::LabiaMinoraL) tgt = tgt + left_axis * ((0.0040f * abd_factor + 0.0008f * arousal) * env);
        else if (reg == PerinealTissueRegion::LabiaMinoraR) tgt = tgt - left_axis * ((0.0040f * abd_factor + 0.0008f * arousal) * env);
        else if (reg == PerinealTissueRegion::VestibuleMucosa) {
          const float lf = std::clamp(impl_->rest_lat_offset[i] / impl_->vestibule_half_w, -1.0f, 1.0f);
          tgt = tgt + left_axis * (0.0032f * abd_factor * lf * env);
        } else if (reg == PerinealTissueRegion::ClitoralHood) {
          const float lf = std::clamp(impl_->rest_lat_offset[i] / 0.006f, -1.0f, 1.0f);
          tgt = tgt + left_axis * (0.0010f * abd_factor * lf) + cranial_axis * (0.0011f * abd_factor);
        } else if (reg == PerinealTissueRegion::MonsPubisAdipose) {
          const float lf = std::clamp(impl_->rest_lat_offset[i] / 0.040f, -1.0f, 1.0f);
          tgt = tgt + left_axis * (0.0012f * abd_factor * lf * env);
        }
      }
      p_target[i] = tgt;
    }
  }, kChunkVerts);

  std::vector<size_t> active_probes;
  active_probes.reserve(probes.size());
  for (size_t pi = 0u; pi < probes.size(); ++pi) {
    if (probes[pi].active && probes[pi].radius_m > 1e-5f) active_probes.push_back(pi);
  }
  const size_t n_ap = active_probes.size();
  std::vector<ContactAccumulator> probe_accs(n_ap * nv);
  impl_->self_contact_acc.assign(nv, ContactAccumulator{});
  std::vector<float> h_w(nv);
  std::vector<V3> h_dir(nv);

  for (int sub = 0; sub < substeps; ++sub) {
    const float rem_t = static_cast<float>(substeps - 1 - sub) * dt_sub;
    bs::parallel_for_range(0u, nv, [&](size_t vb, size_t ve) {
      for (size_t i = vb; i < ve; ++i) { impl_->ext_force[i] = {}; impl_->force_n_load[i] = 0.0f; }
    }, kChunkVerts);

    // 1. Force-controlled Hertzian palpation probes (`applied_force_n > 0`)
    for (size_t api = 0u; api < n_ap; ++api) {
      const auto& pr = probes[active_probes[api]];
      if (pr.applied_force_n <= 0.0f) continue;
      const V3 pv = to_v3(pr.velocity_mps), pa = to_v3(pr.position_m) - pv * rem_t;
      const V3 pb = (pr.shape == ContactProbeShape::Capsule) ? (to_v3(pr.endpoint_b_m) - pv * rem_t) : pa;
      const V3 fd_raw = to_v3(pr.force_dir);
      const bool has_fd = (len2_3(fd_raw) > 1e-8f);
      const V3 fdir = has_fd ? norm3(fd_raw) : V3{0.0f, 0.0f, -1.0f};
      const float r_inf = pr.radius_m + std::max(0.0020f, 0.25f * pr.radius_m), r_inf2 = r_inf * r_inf;

      float s_min = std::numeric_limits<float>::max();
      if (has_fd) {
        for (size_t i = 0u; i < nv; ++i) {
          if (impl_->inv_m[i] <= 0.0f) continue;
          const V3 rel = impl_->p_live[i] - closest_point_on_segment(impl_->p_live[i], pa, pb);
          const float s_ax = dot3(rel, fdir);
          if (s_ax >= -pr.radius_m && s_ax <= pr.radius_m + max_disp && len2_3(rel - fdir * s_ax) < r_inf2) {
            s_min = std::min(s_min, s_ax);
          }
        }
      }
      double w_sum = 0.0;
      const float layer_th = std::max(0.0050f, 0.75f * pr.radius_m);
      for (size_t i = 0u; i < nv; ++i) {
        h_w[i] = 0.0f;
        if (impl_->inv_m[i] <= 0.0f) continue;
        const V3 rel = impl_->p_live[i] - closest_point_on_segment(impl_->p_live[i], pa, pb);
        float r2 = 0.0f;
        if (has_fd) {
          const float s_ax = dot3(rel, fdir);
          if (s_ax < -pr.radius_m || s_ax > s_min + layer_th) continue;
          r2 = len2_3(rel - fdir * s_ax);
          if (r2 >= r_inf2) continue;
          h_dir[i] = fdir;
        } else {
          r2 = len2_3(rel);
          if (r2 >= r_inf2) continue;
          h_dir[i] = norm3(rel, -impl_->n_rest[i]);
        }
        h_w[i] = impl_->area[i] * std::pow(clamp01(1.0f - r2 / r_inf2), 1.5f);
        w_sum += static_cast<double>(h_w[i]);
      }
      if (w_sum > 1e-12) {
        const float inv_ws = static_cast<float>(1.0 / w_sum);
        const size_t base = api * nv;
        bs::parallel_for_range(0u, nv, [&](size_t vb, size_t ve) {
          for (size_t i = vb; i < ve; ++i) {
            if (h_w[i] <= 0.0f) continue;
            const float fi = pr.applied_force_n * h_w[i] * inv_ws;
            impl_->ext_force[i] = impl_->ext_force[i] + h_dir[i] * fi;
            impl_->force_n_load[i] += fi;
            const float w_t = std::max(global_wet, impl_->vertex_wetness[i]);
            const float w_eff = 1.0f - (1.0f - w_t) * (1.0f - clamp01(pr.wetness_01));
            const float mu = (pr.friction_override >= 0.0f)
                                 ? pr.friction_override
                                 : evaluate_mucocutaneous_friction_mu(sanitize_region(impl_->regions[i]), w_eff);
            auto& acc = probe_accs[base + i];
            acc.probe_id = pr.probe_id; acc.pos_sum = acc.pos_sum + impl_->p_live[i];
            acc.normal_sum = acc.normal_sum - h_dir[i];
            acc.force_n_sum += fi; acc.mu_sum += mu; acc.wetness_sum += w_eff; ++acc.hits;
          }
        }, kChunkVerts);
      }
    }

    // 2. Parallel XPBD prediction & 3. Anisotropic rest-shape tether + vascular turgor projection
    bs::parallel_for_range(0u, nv, [&](size_t vb, size_t ve) {
      for (size_t i = vb; i < ve; ++i) {
        impl_->p_prev[i] = impl_->p_live[i];
        const float wi = impl_->inv_m[i];
        if (wi <= 0.0f) { impl_->p_live[i] = p_target[i]; impl_->v_live[i] = {}; continue; }
        V3 v = impl_->v_live[i] * damp_sub + (grav + impl_->ext_force[i] * wi) * dt_sub;
        const float vl = len3(v);
        if (vl > 2.5f) v = v * (2.5f / vl);
        impl_->v_live[i] = v;
        V3 p = impl_->p_live[i] + v * dt_sub;
        const V3 disp = p - p_target[i];
        const V3 nr = impl_->n_rest[i], tc = t_cranial[i], tl = t_lat[i];
        p = p - nr * ((wi / (wi + alpha_n[i] / dt2)) * dot3(disp, nr))
              - tc * ((wi / (wi + alpha_tc[i] / dt2)) * dot3(disp, tc))
              - tl * ((wi / (wi + alpha_tl[i] / dt2)) * dot3(disp, tl));
        impl_->p_live[i] = p;
      }
    }, kChunkVerts);

    // 4a. Graph-colored parallel cross-submesh subcutaneous fascial coupling (Colles'/dartos lamina)
    //     Active during external finger/probe manipulation; strictly tension-only (collagen fascia
    //     transmits smooth pull across adjacent submeshes without compressive point-pinching) and
    //     runs BEFORE Neo-Hookean edge projection so all mesh edge strains remain bounded!
    if (n_ap > 0u && !impl_->fascial_links.empty()) {
      auto solve_fascia = [&](uint32_t fi) {
        const auto& fl = impl_->fascial_links[fi];
        const float wa = impl_->inv_m[fl.a], wb = impl_->inv_m[fl.b], ws = wa + wb;
        if (ws <= 0.0f) return;
        const float env_f = std::min(impl_->fold_arch_env[fl.a], impl_->fold_arch_env[fl.b]);
        if (env_f < 0.10f) return;
        const V3 diff = impl_->p_live[fl.b] - impl_->p_live[fl.a];
        const float d = len3(diff);
        const float l_rest = fl.rest_len * (1.0f + 0.08f * abd_factor);
        if (d <= l_rest * 1.02f || d < 1e-7f) return;  // Tension-only fascial collagen bridge
        const float eps = (d - l_rest) / std::max(1e-5f, l_rest);
        const auto& ma = reg_mat[fl.reg_a], &mb = reg_mat[fl.reg_b];
        const float e_pa = 500.0f * (ma.youngs_modulus_kpa + mb.youngs_modulus_kpa);
        const float t_avg = 0.5f * (ma.thickness_m + mb.thickness_m);
        const float dir_scale = traction_detail::eval_fung_neohookean_stiffening(eps * 0.35f, t_avg);
        const float k_f = std::max(1e-3f, e_pa * t_avg * 0.14f * env_f * fl.stiffness_scale * dir_scale);
        const float dl = -(d - l_rest) / (ws + (1.0f / k_f) / dt2);
        const float max_dp = 0.00035f * env_f;
        const float dp_a = std::clamp(-dl * wa, -max_dp, max_dp);
        const float dp_b = std::clamp(+dl * wb, -max_dp, max_dp);
        const V3 u_dir = diff * (1.0f / d);
        impl_->p_live[fl.a] = impl_->p_live[fl.a] + u_dir * dp_a;
        impl_->p_live[fl.b] = impl_->p_live[fl.b] + u_dir * dp_b;
      };
      for (const auto& batch : impl_->fascial_color_batches) {
        bs::parallel_for_range(0u, batch.size(), [&](size_t bb, size_t be) {
          for (size_t k = bb; k < be; ++k) solve_fascia(batch[k]);
        }, kChunkConstraints);
      }
      for (uint32_t fi : impl_->fascial_overflow) solve_fascia(fi);
    }

    // 4b. Graph-colored parallel Neo-Hookean edge stretch constraints
    auto solve_edge = [&](uint32_t ei) {
      const auto& ec = impl_->edges[ei];
      const float wa = impl_->inv_m[ec.a], wb = impl_->inv_m[ec.b], ws = wa + wb;
      if (ws <= 0.0f) return;
      const V3 diff = impl_->p_live[ec.b] - impl_->p_live[ec.a];
      const float d = len3(diff);
      if (d < 1e-7f) return;
      const auto& ma = reg_mat[ec.reg_a], &mb = reg_mat[ec.reg_b];
      const auto ra = static_cast<PerinealTissueRegion>(ec.reg_a), rb = static_cast<PerinealTissueRegion>(ec.reg_b);
      float l_rest = ec.rest_len;
      if (ra == PerinealTissueRegion::ClitoralGlans && rb == PerinealTissueRegion::ClitoralGlans) {
        l_rest *= (1.0f + 0.14f * std::pow(arousal, 1.10f));
      } else if ((ra == PerinealTissueRegion::LabiaMinoraL || ra == PerinealTissueRegion::LabiaMinoraR) && ra == rb) {
        l_rest *= (1.0f + 0.06f * arousal);
      } else if (ra == PerinealTissueRegion::VestibuleMucosa || rb == PerinealTissueRegion::VestibuleMucosa) {
        l_rest *= (1.0f + ((ra == rb) ? 0.16f : 0.10f) * abd_factor * ec.rest_lat_align * ec.rest_lat_align);
      }
      const float eps = (d - l_rest) / std::max(1e-6f, l_rest);
      const float e_pa = 500.0f * (ma.youngs_modulus_kpa + mb.youngs_modulus_kpa);
      const float t_avg = 0.5f * (ma.thickness_m + mb.thickness_m);
      const float nh = traction_detail::eval_fung_neohookean_stiffening(eps, t_avg);
      // Continuum scaling k ~ E * t * (L_ref_edge / L0) keeps engineering strain uniform across varied edge lengths
      const float len_scale = std::clamp(0.0030f / std::max(0.0006f, l_rest), 0.50f, 3.50f);
      const float alpha_e = (eps > 0.24f) ? 0.0f : (1.0f / std::max(1e-3f, e_pa * t_avg * 0.48f * len_scale * nh));
      const float dl = -(d - l_rest) / (ws + alpha_e / dt2);
      const V3 corr = diff * (dl / d);
      impl_->p_live[ec.a] = impl_->p_live[ec.a] - corr * wa;
      impl_->p_live[ec.b] = impl_->p_live[ec.b] + corr * wb;
    };
    // Symmetric 2-pass graph-colored edge sweep balances tension cleanly across adjacent edges
    const size_t n_eb = impl_->edge_color_batches.size();
    for (int ep = 0; ep < 2; ++ep) {
      const bool rev = ((sub + ep) & 1) != 0;
      for (size_t bi = 0u; bi < n_eb; ++bi) {
        const auto& batch = impl_->edge_color_batches[rev ? (n_eb - 1u - bi) : bi];
        bs::parallel_for_range(0u, batch.size(), [&](size_t bb, size_t be) {
          for (size_t k = bb; k < be; ++k) solve_edge(batch[k]);
        }, kChunkConstraints);
      }
      for (uint32_t ei : impl_->edge_overflow) solve_edge(ei);
    }

    // 5. Graph-colored parallel dihedral hinge bending constraints
    if (params.enable_bending) {
      auto solve_hinge = [&](uint32_t hi) {
        const auto& hc = impl_->hinges[hi];
        const float wc = impl_->inv_m[hc.c], wd = impl_->inv_m[hc.d], ws = wc + wd;
        if (ws <= 0.0f) return;
        float dth = compute_dihedral_angle(
            impl_->p_live[hc.a], impl_->p_live[hc.b], impl_->p_live[hc.c], impl_->p_live[hc.d]) - hc.rest_dihedral;
        if (dth > kPi) dth -= 2.0f * kPi;
        if (dth < -kPi) dth += 2.0f * kPi;
        if (std::fabs(dth) < 1e-4f) return;
        const float e_pa = 500.0f * (reg_mat[hc.reg_a].youngs_modulus_kpa + reg_mat[hc.reg_b].youngs_modulus_kpa);
        const float t_avg = 0.5f * (reg_mat[hc.reg_a].thickness_m + reg_mat[hc.reg_b].thickness_m);
        const float alpha_b = 1.0f / std::max(1.0e-5f, 30.0f * std::max(1.0e-8f, e_pa * t_avg * t_avg * t_avg / 9.57f));
        const V3 e_ab = impl_->p_live[hc.b] - impl_->p_live[hc.a];
        const V3 n1 = norm3(cross3(e_ab, impl_->p_live[hc.c] - impl_->p_live[hc.a]));
        const V3 n2 = norm3(cross3(impl_->p_live[hc.d] - impl_->p_live[hc.a], e_ab));
        const float cm = std::clamp(-dth * 0.14f * std::max(0.0015f, len3(e_ab)) / (ws + alpha_b / dt2), -0.0012f, 0.0012f);
        impl_->p_live[hc.c] = impl_->p_live[hc.c] + n1 * (cm * wc);
        impl_->p_live[hc.d] = impl_->p_live[hc.d] + n2 * (cm * wd);
      };
      for (const auto& batch : impl_->hinge_color_batches) {
        bs::parallel_for_range(0u, batch.size(), [&](size_t bb, size_t be) {
          for (size_t k = bb; k < be; ++k) solve_hinge(batch[k]);
        }, kChunkConstraints);
      }
      for (uint32_t hi : impl_->hinge_overflow) solve_hinge(hi);
    }

    // 6. Parallel probe contact projection, wetness-coupled Coulomb stick-slip friction & soft-flesh welt
    for (size_t api = 0u; api < n_ap; ++api) {
      const auto& pr = probes[active_probes[api]];
      const V3 pv = to_v3(pr.velocity_mps), pa = to_v3(pr.position_m) - pv * rem_t;
      const V3 pb = (pr.shape == ContactProbeShape::Capsule) ? (to_v3(pr.endpoint_b_m) - pv * rem_t) : pa;
      const V3 dx_probe = pv * dt_sub;
      const float r_eff = pr.radius_m + kProbeClearanceMarginM, pr_wet = clamp01(pr.wetness_01);
      const float r_welt_max = r_eff * 2.35f;
      const float est_indent = std::clamp(pr.applied_force_n * 0.0022f, 0.0f, 0.0026f);
      const size_t base = api * nv;

      bs::parallel_for_range(0u, nv, [&](size_t vb, size_t ve) {
        for (size_t i = vb; i < ve; ++i) {
          const V3 q = closest_point_on_segment(impl_->p_live[i], pa, pb);
          const V3 diff = impl_->p_live[i] - q;
          const float dist = len3(diff);
          if (dist >= r_eff) {
            // Soft-flesh incompressible annular rim bulge around force-indented fingertip pad
            if (est_indent > 1e-5f && dist < r_welt_max && impl_->inv_m[i] > 0.0f) {
              const float bulge = traction_detail::eval_incompressible_rim_bulge_m(dist, r_eff, est_indent, 0.48f);
              if (bulge > 1e-6f) {
                const V3 nr = impl_->n_rest[i];
                if (dot3(diff, nr) < 0.35f * dist) {
                  impl_->p_live[i] = impl_->p_live[i] + nr * (bulge * (1.0f / static_cast<float>(substeps)));
                }
              }
            }
            continue;
          }
          const V3 n_push = (dist > 1e-7f) ? (diff * (1.0f / dist)) : (-impl_->n_rest[i]);
          const float pen = r_eff - dist, wi = impl_->inv_m[i];
          if (wi > 0.0f) impl_->p_live[i] = q + n_push * r_eff;

          const float w_t = std::max(global_wet, impl_->vertex_wetness[i]);
          const float w_eff = 1.0f - (1.0f - w_t) * (1.0f - pr_wet);
          const float mu = (pr.friction_override >= 0.0f)
                               ? pr.friction_override
                               : evaluate_mucocutaneous_friction_mu(sanitize_region(impl_->regions[i]), w_eff);

          const V3 dx_rel = (impl_->p_live[i] - impl_->p_prev[i]) - dx_probe;
          const V3 dx_t = dx_rel - n_push * dot3(dx_rel, n_push);
          const float len_t = len3(dx_t), dn_eff = pen + wi * impl_->force_n_load[i] * dt2;
          const float max_stick = mu * dn_eff;
          float shear_d = 0.0f, slip_spd = 0.0f;
          if (wi > 0.0f && len_t > 1e-9f && dn_eff > 1e-9f) {
            V3 dp_t{};
            if (len_t <= max_stick) { dp_t = -dx_t; shear_d = len_t; }
            else { const float sc = 0.92f * max_stick; dp_t = -dx_t * (sc / len_t); shear_d = sc; slip_spd = (len_t - sc) / dt_sub; }
            impl_->p_live[i] = impl_->p_live[i] + dp_t;
            const V3 d2v = impl_->p_live[i] - q;
            const float d2 = len3(d2v);
            if (d2 < r_eff && d2 > 1e-7f) impl_->p_live[i] = q + d2v * (r_eff / d2);
          }
          const float m_eff = (wi > 0.0f) ? (1.0f / wi) : impl_->base_mass[i];
          auto& acc = probe_accs[base + i];
          acc.probe_id = pr.probe_id; acc.pos_sum = acc.pos_sum + impl_->p_live[i];
          acc.normal_sum = acc.normal_sum - n_push;
          acc.force_n_sum += m_eff * pen / dt2; acc.force_t_sum += m_eff * shear_d / dt2;
          acc.mu_sum += mu; acc.wetness_sum += w_eff; acc.slip_speed_sum += slip_spd; ++acc.hits;
        }
      }, kChunkVerts);
    }

    // 7. Bilateral self-collision guard & hood-over-glans glide barrier
    if (params.enable_bilateral_self_collision &&
        (nv <= 4000u || (sub & 1) == 0 || (sub + 1 == substeps))) {
      const bool rec_sc = params.emit_self_contact_events && (sub + 1 == substeps);
      const float b_clr = std::max(0.0002f, params.bilateral_clearance_m);
      const int sw_cnt = (nv > 4000u && sub + 1 < substeps) ? 1 : 2;
      rep.bilateral_collisions_resolved += impl_->resolve_bilateral_pair(
          impl_->majora_l_verts, impl_->majora_l_tris, impl_->majora_r_verts, impl_->majora_r_tris,
          left_axis, b_clr, dt_sub, sw_cnt, rec_sc, global_wet);
      rep.bilateral_collisions_resolved += impl_->resolve_bilateral_pair(
          impl_->minora_l_verts, impl_->minora_l_tris, impl_->minora_r_verts, impl_->minora_r_tris,
          left_axis, b_clr, dt_sub, sw_cnt, rec_sc, global_wet);
      rep.hood_glans_collisions_resolved +=
          impl_->resolve_hood_glans_barrier(std::max(0.0002f, params.hood_glans_clearance_m));
    }

    // 8. Parallel velocity update & displacement safety clamp
    bs::parallel_for_range(0u, nv, [&](size_t vb, size_t ve) {
      for (size_t i = vb; i < ve; ++i) {
        if (impl_->inv_m[i] <= 0.0f || !is_finite3(impl_->p_live[i])) {
          impl_->p_live[i] = p_target[i]; impl_->v_live[i] = {}; continue;
        }
        const V3 disp = impl_->p_live[i] - impl_->p_rest[i];
        const float dl = len3(disp);
        if (dl > max_disp) impl_->p_live[i] = impl_->p_rest[i] + disp * (max_disp / dl);
        impl_->v_live[i] = (impl_->p_live[i] - impl_->p_prev[i]) * (1.0f / dt_sub);
      }
    }, kChunkVerts);
  }

  // 9. Rest-curvature-preserving parallel Taubin fairing on displacement field (p_live - p_rest)
  if (params.enable_fairing && params.fairing_iterations > 0) {
    const int n_it = std::clamp(params.fairing_iterations, 1, 6);
    const float kTau[2] = {0.22f, -0.23f};
    for (int it = 0; it < n_it; ++it) {
      for (int ph = 0; ph < 2; ++ph) {
        const float lam = kTau[ph];
        bs::parallel_for_range(0u, nv, [&](size_t vb, size_t ve) {
          for (size_t i = vb; i < ve; ++i) {
            const uint32_t beg = impl_->adj_offsets[i], end = impl_->adj_offsets[i + 1u];
            if (impl_->inv_m[i] <= 0.0f || beg >= end) { impl_->tmp_pos[i] = impl_->p_live[i]; continue; }
            const uint8_t ri = impl_->regions[i];
            const V3 di = impl_->p_live[i] - impl_->p_rest[i];
            V3 avg_d{}; uint32_t cnt = 0u;
            for (uint32_t k = beg; k < end; ++k) {
              const uint32_t nb = impl_->adj_indices[k];
              const uint8_t rnb = impl_->regions[nb];
              if (rnb == ri || rnb == static_cast<uint8_t>(PerinealTissueRegion::PubicFasciaAnchor)) {
                avg_d = avg_d + (impl_->p_live[nb] - impl_->p_rest[nb]);
                ++cnt;
              }
            }
            if (cnt < 2u) { impl_->tmp_pos[i] = impl_->p_live[i]; continue; }
            const V3 cand = impl_->p_rest[i] + di + (avg_d * (1.0f / static_cast<float>(cnt)) - di) * lam;
            impl_->tmp_pos[i] = is_finite3(cand) ? cand : impl_->p_live[i];
          }
        }, kChunkVerts);
        impl_->p_live.swap(impl_->tmp_pos);
      }
    }
    for (size_t api = 0u; api < n_ap; ++api) {
      const auto& pr = probes[active_probes[api]];
      const V3 pa = to_v3(pr.position_m);
      const V3 pb = (pr.shape == ContactProbeShape::Capsule) ? to_v3(pr.endpoint_b_m) : pa;
      const float r_eff = pr.radius_m + kProbeClearanceMarginM;
      bs::parallel_for_range(0u, nv, [&](size_t vb, size_t ve) {
        for (size_t i = vb; i < ve; ++i) {
          if (impl_->inv_m[i] <= 0.0f) continue;
          const V3 q = closest_point_on_segment(impl_->p_live[i], pa, pb);
          const V3 diff = impl_->p_live[i] - q;
          const float d = len3(diff);
          if (d < r_eff && d > 1e-7f) impl_->p_live[i] = q + diff * (r_eff / d);
        }
      }, kChunkVerts);
    }
    if (params.enable_bilateral_self_collision) {
      const float b_clr = std::max(0.0002f, params.bilateral_clearance_m);
      rep.bilateral_collisions_resolved += impl_->resolve_bilateral_pair(
          impl_->majora_l_verts, impl_->majora_l_tris, impl_->majora_r_verts, impl_->majora_r_tris,
          left_axis, b_clr, dt_sub, 3, false, global_wet);
      rep.bilateral_collisions_resolved += impl_->resolve_bilateral_pair(
          impl_->minora_l_verts, impl_->minora_l_tris, impl_->minora_r_verts, impl_->minora_r_tris,
          left_axis, b_clr, dt_sub, 3, false, global_wet);
      rep.hood_glans_collisions_resolved +=
          impl_->resolve_hood_glans_barrier(std::max(0.0002f, params.hood_glans_clearance_m));
    }
  }

  // 10. Write back positions & recompute smooth normals in parallel
  bs::parallel_for_range(0u, nv, [&](size_t vb, size_t ve) {
    for (size_t i = vb; i < ve; ++i) {
      mesh.positions[i * 3u] = impl_->p_live[i].x;
      mesh.positions[i * 3u + 1u] = impl_->p_live[i].y;
      mesh.positions[i * 3u + 2u] = impl_->p_live[i].z;
    }
  }, kChunkVerts);
  if (params.recompute_normals) impl_->recompute_mesh_normals(mesh);

  // 11. Deterministic contact event emission & quantitative report
  double disp_sum = 0.0;
  for (size_t i = 0u; i < nv; ++i) {
    if (!is_finite3(impl_->p_live[i])) { ++rep.non_finite_vertices; continue; }
    const float dl = len3(impl_->p_live[i] - impl_->p_rest[i]);
    disp_sum += static_cast<double>(dl);
    rep.max_displacement_mm = std::max(rep.max_displacement_mm, dl * 1000.0f);
  }
  rep.mean_displacement_mm = static_cast<float>((disp_sum / static_cast<double>(nv)) * 1000.0);
  for (const auto& ec : impl_->edges) {
    const float d = len3(impl_->p_live[ec.b] - impl_->p_live[ec.a]);
    rep.max_edge_strain_pct = std::max(rep.max_edge_strain_pct,
                                       (std::fabs(d - ec.rest_len) / std::max(1e-6f, ec.rest_len)) * 100.0f);
  }

  auto emit_acc = [&](const ContactAccumulator& acc, size_t vi) {
    if (acc.hits == 0u) return;
    const float inv_h = 1.0f / static_cast<float>(acc.hits), area_i = impl_->area[vi];
    const float p_kpa = std::clamp(((acc.force_n_sum * inv_h) / area_i) * 1.0e-3f, 0.01f, 250.0f);
    const float s_kpa = std::clamp(((acc.force_t_sum * inv_h) / area_i) * 1.0e-3f, 0.0f, p_kpa);
    PerinealContactEvent ev{};
    ev.probe_id = acc.probe_id; ev.vertex_index = static_cast<uint32_t>(vi);
    ev.region = sanitize_region(impl_->regions[vi]);
    ev.position_m = to_arr(acc.pos_sum * inv_h);
    ev.normal = to_arr(norm3(acc.normal_sum, impl_->n_rest[vi]));
    ev.pressure_kpa = p_kpa; ev.shear_stress_kpa = s_kpa; ev.contact_area_m2 = area_i;
    ev.effective_friction_mu = acc.mu_sum * inv_h;
    ev.effective_wetness_01 = clamp01(acc.wetness_sum * inv_h);
    ev.slip_speed_mps = acc.slip_speed_sum * inv_h;
    ev.is_self_contact = acc.is_self_contact;
    rep.max_contact_pressure_kpa = std::max(rep.max_contact_pressure_kpa, p_kpa);
    if (!acc.is_self_contact) ++rep.probe_contacts;
    rep.contact_events.push_back(ev);
  };
  for (size_t api = 0u; api < n_ap; ++api) {
    for (size_t i = 0u; i < nv; ++i) emit_acc(probe_accs[api * nv + i], i);
  }
  if (params.emit_self_contact_events) {
    for (size_t i = 0u; i < nv; ++i) emit_acc(impl_->self_contact_acc[i], i);
  }

  bool has_bilat = false;
  float min_gap_m = 0.0f;
  impl_->measure_bilateral_clearance(impl_->majora_l_verts, impl_->majora_r_tris, left_axis, has_bilat, min_gap_m);
  impl_->measure_bilateral_clearance(impl_->minora_l_verts, impl_->minora_r_tris, left_axis, has_bilat, min_gap_m);
  if (has_bilat) {
    rep.min_bilateral_clearance_mm = min_gap_m * 1000.0f;
    rep.max_bilateral_penetration_mm = std::max(0.0f, -min_gap_m) * 1000.0f;
  }
  rep.executed = true;
  return rep;
}

PerinealXpbdReport solve_perineal_soft_tissue_xpbd(
    anatomy::ProceduralBoneMesh& mesh, const std::vector<uint8_t>& vertex_regions,
    const PerinealPhysicsParams& params, const std::vector<SoftTissueContactProbe>& probes,
    int frames, float dt_s) {
  PerinealSoftTissueXpbdSolver solver;
  if (!solver.initialize(mesh, vertex_regions)) return {};
  const int n_frames = std::clamp(frames, 1, 240);
  PerinealXpbdReport last{};
  for (int f = 0; f < n_frames; ++f) last = solver.step(mesh, params, probes, dt_s);
  return last;
}

}  // namespace bs::physics

#else  // BS_EDITION_FULL == 0 (CENSORED edition: zero-cost no-op stubs)

namespace bs::physics {

PerinealRegionMaterial evaluate_perineal_region_material(
    PerinealTissueRegion region, float age_years, float arousal_01) noexcept {
  (void)region; (void)age_years; (void)arousal_01;
  return PerinealRegionMaterial{};
}
float evaluate_mucocutaneous_friction_mu(PerinealTissueRegion region, float wetness_01) noexcept {
  (void)region; (void)wetness_01;
  return 0.0f;
}
PerinealSoftTissueXpbdSolver::PerinealSoftTissueXpbdSolver() = default;
PerinealSoftTissueXpbdSolver::~PerinealSoftTissueXpbdSolver() = default;
PerinealSoftTissueXpbdSolver::PerinealSoftTissueXpbdSolver(PerinealSoftTissueXpbdSolver&&) noexcept = default;
PerinealSoftTissueXpbdSolver& PerinealSoftTissueXpbdSolver::operator=(PerinealSoftTissueXpbdSolver&&) noexcept = default;

bool PerinealSoftTissueXpbdSolver::initialize(
    const anatomy::ProceduralBoneMesh& rest_mesh, const std::vector<uint8_t>& vertex_regions) {
  (void)rest_mesh; (void)vertex_regions;
  return false;
}
void PerinealSoftTissueXpbdSolver::reset(anatomy::ProceduralBoneMesh& mesh) { (void)mesh; }
void PerinealSoftTissueXpbdSolver::set_vertex_wetness(const std::vector<float>& vertex_wetness_01) { (void)vertex_wetness_01; }
bool PerinealSoftTissueXpbdSolver::is_initialized() const noexcept { return false; }
size_t PerinealSoftTissueXpbdSolver::vertex_count() const noexcept { return 0u; }

PerinealXpbdReport PerinealSoftTissueXpbdSolver::step(
    anatomy::ProceduralBoneMesh& mesh, const PerinealPhysicsParams& params,
    const std::vector<SoftTissueContactProbe>& probes, float dt_s) {
  (void)mesh; (void)params; (void)probes; (void)dt_s;
  return PerinealXpbdReport{};
}
PerinealXpbdReport solve_perineal_soft_tissue_xpbd(
    anatomy::ProceduralBoneMesh& mesh, const std::vector<uint8_t>& vertex_regions,
    const PerinealPhysicsParams& params, const std::vector<SoftTissueContactProbe>& probes,
    int frames, float dt_s) {
  (void)mesh; (void)vertex_regions; (void)params; (void)probes; (void)frames; (void)dt_s;
  return PerinealXpbdReport{};
}

}  // namespace bs::physics

#endif  // defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
