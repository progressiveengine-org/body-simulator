// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Two-Way Fluid-Structure Interaction (FSI) Engine (`bs::physics`, C++20/C++23, SI metric).
 *
 * Implements:
 *   1. Boussinesq/Hertz skin fluid-weight indentation, dynamic damped elastic ripple buffer,
 *      and exact Newton's 3rd-law particle impulse transfer (`FluidSkinIndentationSolver`).
 *   2. Hydrodynamic urinary jet, wall-shear, Coanda suction & Karman flutter coupling onto
 *      compliant perineal folds with closed-loop labial aperture feedback
 *      (`UrinaryPerinealFsiCoupler`, strictly active in `BS_EDITION_FULL == 1`).
 *   3. Gravity-oriented internal hollow organ hydrostatic pressure gradient, Fung/Laplace
 *      hyperelastic wall distension, gravitational visceral sag, and pelvic-floor load transfer
 *      (`OrganHydrostaticFsiSolver`).
 *   4. Unified deterministic (`1T == 8T`) orchestrator (`TwoWayFluidTissueFsi`).
 */
#include "physics/fluid_soft_tissue_fsi.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "core/parallel_for.h"

namespace bs::physics {
namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 2.0f * kPi;

// Local 3D vector helper (avoids unary operator- per repository safety rules).
struct V3 { float x = 0.0f, y = 0.0f, z = 0.0f; };

inline V3 to_v3(const std::array<float, 3>& a) noexcept { return {a[0], a[1], a[2]}; }
inline std::array<float, 3> to_a3(const V3& v) noexcept { return {v.x, v.y, v.z}; }
inline V3 operator+(const V3& a, const V3& b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 operator-(const V3& a, const V3& b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 operator*(const V3& a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
inline V3 neg3(const V3& v) noexcept { return {0.0f - v.x, 0.0f - v.y, 0.0f - v.z}; }
inline float dot3(const V3& a, const V3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross3(const V3& a, const V3& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float len2_3(const V3& v) noexcept { return std::max(0.0f, dot3(v, v)); }
inline float len3(const V3& v) noexcept { return std::sqrt(len2_3(v)); }
inline bool is_fin3(const V3& v) noexcept { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }
inline V3 safe_norm3(const V3& v, const V3& fb = {0.0f, 1.0f, 0.0f}) noexcept {
  if (is_fin3(v)) { const float l = len3(v); if (l > 1.0e-7f && std::isfinite(l)) return v * (1.0f / l); }
  const float lf = len3(fb);
  return (lf > 1.0e-7f && std::isfinite(lf)) ? (fb * (1.0f / lf)) : V3{0.0f, 1.0f, 0.0f};
}
inline float clampf(float v, float lo, float hi) noexcept { return std::isfinite(v) ? std::clamp(v, lo, hi) : lo; }
inline float clamp01(float v) noexcept { return clampf(v, 0.0f, 1.0f); }
inline float clamp_adult_age(float age_years) noexcept { return clampf(age_years, 18.0f, 95.0f); }
inline float smoothstep01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1.0e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}

inline float fclamp(float v, float lo, float hi) noexcept { return (v < lo) ? lo : ((v > hi) ? hi : v); }
inline float fsmooth01(float t) noexcept { const float c = fclamp(t, 0.0f, 1.0f); return c * c * (3.0f - 2.0f * c); }

// Branchless SSE2 range-reduced sin/cos (< 2e-5 error, zero libm calls, 1T == 8T bit-identical).
inline void fast_sincos(float x, float& out_s, float& out_c) noexcept {
  constexpr float kInvTwoPi = 0.15915494309189533577f;
  const float z = (x + kPi) * kInvTwoPi;
  const int32_t zi = static_cast<int32_t>(z);
  const float fl = static_cast<float>(zi - ((z < static_cast<float>(zi)) ? 1 : 0));
  float t = x - fl * kTwoPi, sign_c = 1.0f;
  if (t > 0.5f * kPi) { t = kPi - t; sign_c = -1.0f; }
  else if (t < -0.5f * kPi) { t = -kPi - t; sign_c = -1.0f; }
  const float t2 = t * t;
  out_s = t * (1.0f + t2 * (-0.166666567f + t2 * (0.008332161f - 0.000195153f * t2)));
  out_c = sign_c * (1.0f + t2 * (-0.499999940f + t2 * (0.041663585f - 0.001385370f * t2)));
}

// Leaf-function L1-seeded Newton-Raphson vector length clamp (zero libm calls, 1T == 8T exact).
inline void clamp_vec3_len_leaf(V3& v, float max_l, float max_l2) noexcept {
  const float l2 = dot3(v, v);
  if (l2 > max_l2) {
    float r = std::fabs(v.x) + std::fabs(v.y) + std::fabs(v.z);
    if (r > 1.0e-7f) {
      r = 0.5f * (r + l2 / r); r = 0.5f * (r + l2 / r); r = 0.5f * (r + l2 / r);
      const float s = max_l / r;
      v.x *= s; v.y *= s; v.z *= s;
    }
  }
}

template <typename RangeFn>
inline void dispatch_parallel_range(
    uint32_t thread_count, size_t begin, size_t end, RangeFn&& fn, size_t min_chunk = 512u) {
  if (end <= begin) return;
  if (thread_count == 1u || (end - begin) <= min_chunk) { fn(begin, end); return; }
  bs::parallel_for_range(begin, end, std::forward<RangeFn>(fn), min_chunk);
}

void restore_mesh_from_rest(
    bs::anatomy::ProceduralBoneMesh& mesh,
    const std::vector<std::array<float, 3>>& p_rest,
    const std::vector<std::array<float, 3>>& n_rest) {
  const size_t nv = p_rest.size();
  if (mesh.positions.size() != nv * 3u) return;
  for (size_t i = 0u; i < nv; ++i) {
    mesh.positions[i * 3u] = p_rest[i][0]; mesh.positions[i * 3u + 1u] = p_rest[i][1]; mesh.positions[i * 3u + 2u] = p_rest[i][2];
  }
  if (mesh.normals.size() == nv * 3u && n_rest.size() == nv) {
    for (size_t i = 0u; i < nv; ++i) {
      mesh.normals[i * 3u] = n_rest[i][0]; mesh.normals[i * 3u + 1u] = n_rest[i][1]; mesh.normals[i * 3u + 2u] = n_rest[i][2];
    }
  }
}

void build_deterministic_mesh_topology(
    const bs::anatomy::ProceduralBoneMesh& mesh,
    std::vector<std::array<float, 3>>& out_p_rest,
    std::vector<std::array<float, 3>>& out_n_rest,
    std::vector<float>* out_area_m2,
    std::vector<uint32_t>& out_v2tri_offsets,
    std::vector<uint32_t>& out_v2tri_list,
    std::vector<uint32_t>& out_indices,
    std::vector<uint32_t>* out_adj_offsets,
    std::vector<uint32_t>* out_adj_neighbors,
    std::vector<float>* out_adj_inv_len2,
    float* out_mean_edge_len) {
  const size_t nv = mesh.positions.size() / 3u, nt = mesh.indices.size() / 3u;
  out_p_rest.resize(nv); out_n_rest.assign(nv, {0.0f, 1.0f, 0.0f}); out_indices = mesh.indices;
  for (size_t i = 0u; i < nv; ++i) {
    const V3 p{mesh.positions[i * 3u], mesh.positions[i * 3u + 1u], mesh.positions[i * 3u + 2u]};
    out_p_rest[i] = is_fin3(p) ? to_a3(p) : std::array<float, 3>{0.0f, 0.0f, 0.0f};
  }
  std::vector<uint32_t> deg(nv, 0u);
  for (size_t t = 0u; t < nt; ++t) {
    const uint32_t a = mesh.indices[t * 3u], b = mesh.indices[t * 3u + 1u], c = mesh.indices[t * 3u + 2u];
    if (a < nv && b < nv && c < nv) { ++deg[a]; ++deg[b]; ++deg[c]; }
  }
  out_v2tri_offsets.assign(nv + 1u, 0u);
  for (size_t i = 0u; i < nv; ++i) out_v2tri_offsets[i + 1u] = out_v2tri_offsets[i] + deg[i];
  out_v2tri_list.assign(out_v2tri_offsets[nv], 0u);
  std::vector<uint32_t> cur = out_v2tri_offsets;
  std::vector<V3> tri_n(nt);
  if (out_area_m2 != nullptr) out_area_m2->assign(nv, 0.0f);
  for (size_t t = 0u; t < nt; ++t) {
    const uint32_t a = mesh.indices[t * 3u], b = mesh.indices[t * 3u + 1u], c = mesh.indices[t * 3u + 2u];
    if (a >= nv || b >= nv || c >= nv) continue;
    out_v2tri_list[cur[a]++] = static_cast<uint32_t>(t);
    out_v2tri_list[cur[b]++] = static_cast<uint32_t>(t);
    out_v2tri_list[cur[c]++] = static_cast<uint32_t>(t);
    const V3 cr = cross3(to_v3(out_p_rest[b]) - to_v3(out_p_rest[a]),
                         to_v3(out_p_rest[c]) - to_v3(out_p_rest[a]));
    tri_n[t] = cr;
    if (out_area_m2 != nullptr) {
      const float a3 = (0.5f * len3(cr)) / 3.0f;
      (*out_area_m2)[a] += a3; (*out_area_m2)[b] += a3; (*out_area_m2)[c] += a3;
    }
  }
  if (out_area_m2 != nullptr) for (float& a : *out_area_m2) a = std::max(a, 1.0e-8f);
  const bool has_in_nrm = (mesh.normals.size() == nv * 3u);
  for (size_t i = 0u; i < nv; ++i) {
    V3 acc{};
    for (uint32_t k = out_v2tri_offsets[i]; k < out_v2tri_offsets[i + 1u]; ++k) acc = acc + tri_n[out_v2tri_list[k]];
    if (len2_3(acc) > 1.0e-14f) out_n_rest[i] = to_a3(safe_norm3(acc));
    else if (has_in_nrm) out_n_rest[i] = to_a3(safe_norm3({mesh.normals[i * 3u], mesh.normals[i * 3u + 1u], mesh.normals[i * 3u + 2u]}));
  }
  if (out_adj_offsets != nullptr && out_adj_neighbors != nullptr) {
    std::vector<std::vector<uint32_t>> nbrs(nv);
    for (size_t t = 0u; t < nt; ++t) {
      const uint32_t v[3] = {mesh.indices[t * 3u], mesh.indices[t * 3u + 1u], mesh.indices[t * 3u + 2u]};
      if (v[0] >= nv || v[1] >= nv || v[2] >= nv) continue;
      for (int e = 0; e < 3; ++e) {
        const uint32_t u0 = v[e], u1 = v[(e + 1) % 3];
        if (u0 != u1) { nbrs[u0].push_back(u1); nbrs[u1].push_back(u0); }
      }
    }
    out_adj_offsets->assign(nv + 1u, 0u);
    for (size_t i = 0u; i < nv; ++i) {
      auto& r = nbrs[i]; std::sort(r.begin(), r.end()); r.erase(std::unique(r.begin(), r.end()), r.end());
      (*out_adj_offsets)[i + 1u] = (*out_adj_offsets)[i] + static_cast<uint32_t>(r.size());
    }
    out_adj_neighbors->resize((*out_adj_offsets)[nv]);
    if (out_adj_inv_len2 != nullptr) out_adj_inv_len2->resize((*out_adj_offsets)[nv]);
    double len_sum = 0.0; size_t cnt = 0u;
    for (size_t i = 0u; i < nv; ++i) {
      const uint32_t base = (*out_adj_offsets)[i]; const V3 pi = to_v3(out_p_rest[i]);
      for (size_t k = 0u; k < nbrs[i].size(); ++k) {
        const uint32_t j = nbrs[i][k]; (*out_adj_neighbors)[base + k] = j;
        const float l2 = std::max(1.0e-8f, len2_3(to_v3(out_p_rest[j]) - pi));
        if (out_adj_inv_len2 != nullptr) (*out_adj_inv_len2)[base + k] = 1.0f / l2;
        len_sum += static_cast<double>(std::sqrt(l2)); ++cnt;
      }
    }
    if (out_mean_edge_len != nullptr) *out_mean_edge_len = (cnt > 0u) ? static_cast<float>(len_sum / static_cast<double>(cnt)) : 0.004f;
  }
}

void recompute_mesh_normals_deterministic(
    bs::anatomy::ProceduralBoneMesh& mesh,
    const std::vector<std::array<float, 3>>& n_rest,
    const std::vector<uint32_t>& indices,
    const std::vector<uint32_t>& v2tri_offsets,
    const std::vector<uint32_t>& v2tri_list,
    std::vector<std::array<float, 3>>& tri_normals_scratch,
    uint32_t thread_count) {
  const size_t nv = mesh.positions.size() / 3u, nt = indices.size() / 3u;
  if (nv == 0u || nt == 0u) return;
  mesh.normals.resize(nv * 3u); tri_normals_scratch.resize(nt);
  dispatch_parallel_range(
      thread_count, 0u, nt,
      [&](size_t tb, size_t te) {
        for (size_t t = tb; t < te; ++t) {
          const uint32_t a = indices[t * 3u], b = indices[t * 3u + 1u], c = indices[t * 3u + 2u];
          if (a >= nv || b >= nv || c >= nv) { tri_normals_scratch[t] = {0.0f, 0.0f, 0.0f}; continue; }
          const V3 pa{mesh.positions[a * 3u], mesh.positions[a * 3u + 1u], mesh.positions[a * 3u + 2u]};
          const V3 pb{mesh.positions[b * 3u], mesh.positions[b * 3u + 1u], mesh.positions[b * 3u + 2u]};
          const V3 pc{mesh.positions[c * 3u], mesh.positions[c * 3u + 1u], mesh.positions[c * 3u + 2u]};
          tri_normals_scratch[t] = to_a3(cross3(pb - pa, pc - pa));
        }
      },
      2048u);
  dispatch_parallel_range(
      thread_count, 0u, nv,
      [&](size_t vb, size_t ve) {
        for (size_t i = vb; i < ve; ++i) {
          V3 acc{};
          for (uint32_t k = v2tri_offsets[i]; k < v2tri_offsets[i + 1u]; ++k) acc = acc + to_v3(tri_normals_scratch[v2tri_list[k]]);
          const V3 nrm = safe_norm3(acc, (i < n_rest.size()) ? to_v3(n_rest[i]) : V3{0.0f, 1.0f, 0.0f});
          mesh.normals[i * 3u] = nrm.x; mesh.normals[i * 3u + 1u] = nrm.y; mesh.normals[i * 3u + 2u] = nrm.z;
        }
      },
      2048u);
}

/// Compact-support Boussinesq/Hertz half-space normal compliance kernel (m / N).
inline float boussinesq_kernel_m_per_n(
    float r_m, float a_eff_m, float one_minus_nu2, float e_pa, bool enable_rim_bulge, float nu) noexcept {
  const float r_cut = 5.5f * a_eff_m;
  if (r_m >= r_cut) return 0.0f;
  const float s = r_m / r_cut;
  const float win = (1.0f - s * s) * (1.0f - s * s);
  const float half_a = 0.5f * a_eff_m;
  float k_val = (one_minus_nu2 / std::max(kPi * e_pa * std::sqrt(r_m * r_m + half_a * half_a), 1.0e-6f)) * win;
  if (enable_rim_bulge && nu > 0.40f && r_m > 1.85f * a_eff_m) {
    const float k0 = one_minus_nu2 / std::max(kPi * e_pa * half_a, 1.0e-6f);
    const float d_rim = (r_m - 2.90f * a_eff_m) / (0.75f * a_eff_m);
    k_val -= 0.085f * clamp01((nu - 0.40f) / 0.10f) * k0 * std::exp(-d_rim * d_rim) * win;
  }
  return k_val;
}

inline int64_t pack_grid_key(int ix, int iy, int iz) noexcept {
  return ((static_cast<int64_t>(ix + 50000) & 0xFFFFFLL) << 40) |
         ((static_cast<int64_t>(iy + 50000) & 0xFFFFFLL) << 20) |
         (static_cast<int64_t>(iz + 50000) & 0xFFFFFLL);
}

size_t find_nearest_vertex_deterministic(
    const std::vector<std::array<float, 3>>& pts, const V3& query, float& out_dist2) noexcept {
  size_t best_i = 0u; float best_d2 = std::numeric_limits<float>::max();
  for (size_t i = 0u; i < pts.size(); ++i) {
    const float d2 = len2_3(to_v3(pts[i]) - query);
    if (d2 < best_d2) { best_d2 = d2; best_i = i; }
  }
  out_dist2 = best_d2; return best_i;
}

inline float inverse_spherical_fill_height(float fill_01) noexcept {
  const float f = clamp01(fill_01);
  if (f <= 1.0e-6f) return 0.0f;
  if (f >= 1.0f - 1.0e-6f) return 1.0f;
  float lo = 0.0f, hi = 1.0f;
  for (int it = 0; it < 18; ++it) { const float m = 0.5f * (lo + hi); if (m * m * (3.0f - 2.0f * m) < f) lo = m; else hi = m; }
  return 0.5f * (lo + hi);
}

double compute_enclosed_volume_m3(
    const std::vector<float>& positions, const std::vector<uint32_t>& indices) noexcept {
  const size_t nv = positions.size() / 3u, nt = indices.size() / 3u;
  double vol6 = 0.0;
  for (size_t t = 0u; t < nt; ++t) {
    const uint32_t a = indices[t * 3u], b = indices[t * 3u + 1u], c = indices[t * 3u + 2u];
    if (a >= nv || b >= nv || c >= nv) continue;
    const double ax = positions[a * 3u], ay = positions[a * 3u + 1u], az = positions[a * 3u + 2u];
    const double bx = positions[b * 3u], by = positions[b * 3u + 1u], bz = positions[b * 3u + 2u];
    const double cx = positions[c * 3u], cy = positions[c * 3u + 1u], cz = positions[c * 3u + 2u];
    vol6 += ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx);
  }
  return std::fabs(vol6) / 6.0;
}

}  // namespace

// ============================================================================
// 1. Fluid Mass & Hydrostatic Weight Indentation on Compliant Skin
// ============================================================================

float evaluate_effective_skin_modulus_kpa(const SkinTissueComplianceParams& params) noexcept {
  const float base_e = clampf(params.youngs_modulus_kpa, 4.0f, 200.0f);
  const float af = clamp01((clamp_adult_age(params.age_years) - 30.0f) / 65.0f);
  return clampf(base_e * (1.0f - 0.24f * af * af) * clampf(params.regional_softness_scale, 0.35f, 3.0f), 3.5f, 240.0f);
}

bool FluidSkinIndentationSolver::initialize(
    const bs::anatomy::ProceduralBoneMesh& rest_mesh,
    const std::vector<float>& vertex_compliance_scale) {
  initialized_ = false;
  nv_ = rest_mesh.positions.size() / 3u; nt_ = rest_mesh.indices.size() / 3u;
  if (nv_ < 3u || nt_ == 0u) return false;
  build_deterministic_mesh_topology(
      rest_mesh, p_rest_, n_rest_, &area_m2_, v2tri_offsets_, v2tri_list_, indices_,
      &adj_offsets_, &adj_neighbors_, &adj_inv_len2_, &mean_edge_len_m_);
  compliance_.assign(nv_, 1.0f);
  if (vertex_compliance_scale.size() == nv_) {
    for (size_t i = 0u; i < nv_; ++i) compliance_[i] = clampf(vertex_compliance_scale[i], 0.0f, 3.0f);
  }
  aabb_min_ = p_rest_[0]; aabb_max_ = p_rest_[0];
  for (size_t i = 1u; i < nv_; ++i) {
    for (int d = 0; d < 3; ++d) { aabb_min_[d] = std::min(aabb_min_[d], p_rest_[i][d]); aabb_max_[d] = std::max(aabb_max_[d], p_rest_[i][d]); }
  }
  u_live_.assign(nv_, 0.0f); v_live_.assign(nv_, 0.0f);
  u_eq_.assign(nv_, 0.0f); u_tmp_.assign(nv_, 0.0f); v_kick_.assign(nv_, 0.0f);
  tri_normals_scratch_.resize(nt_);
  initialized_ = true; return true;
}

void FluidSkinIndentationSolver::reset(bs::anatomy::ProceduralBoneMesh& skin_mesh) {
  if (!initialized_) return;
  std::fill(u_live_.begin(), u_live_.end(), 0.0f);
  std::fill(v_live_.begin(), v_live_.end(), 0.0f);
  std::fill(u_eq_.begin(), u_eq_.end(), 0.0f);
  restore_mesh_from_rest(skin_mesh, p_rest_, n_rest_);
}

SkinFluidIndentationReport FluidSkinIndentationSolver::step(
    bs::anatomy::ProceduralBoneMesh& skin_mesh,
    const SkinTissueComplianceParams& params,
    const BioFluidSolver* fluid_solver,
    uint32_t surface_id,
    float dt_s,
    const std::vector<SkinFluidLoadPatch>& extra_loads,
    std::vector<BioFluidParticle>* mutable_particles) {
  const auto t0 = std::chrono::steady_clock::now();
  SkinFluidIndentationReport rep{};
  if (!initialized_ || skin_mesh.positions.size() != nv_ * 3u) return rep;

  const uint32_t eff_threads = (params.thread_count != 0u) ? params.thread_count : thread_count_;
  const float dt = clampf(dt_s, 1.0e-4f, 0.050f);
  const float e_kpa = evaluate_effective_skin_modulus_kpa(params), e_pa = e_kpa * 1000.0f;
  const float nu = clampf(params.poisson_ratio, 0.30f, 0.495f), one_minus_nu2 = 1.0f - nu * nu;
  const float rho_t = clampf(params.tissue_density_kg_m3, 800.0f, 1300.0f);
  const float h_eff = clampf(params.effective_thickness_m, 0.004f, 0.060f);
  const float zeta = clampf(params.damping_ratio, 0.12f, 1.25f);
  const float a_min = clampf(params.min_contact_radius_m, 0.0015f, 0.030f);
  const float e_restit = clampf(params.droplet_restitution, 0.0f, 0.50f);
  const float max_indent = clampf(params.max_indentation_m, 0.0005f, 0.025f);
  const V3 grav = to_v3(params.gravity_m_s2);
  const float g_mag = len3(grav);
  const float c_shear = std::sqrt(std::max(0.05f, (e_pa / (2.0f * (1.0f + nu))) / rho_t));
  const float omega_0 = clampf((kPi * 0.5f) * c_shear / h_eff, 65.0f, 340.0f);

  struct EffectiveLoad { V3 pos{}; float force_n = 0.0f, impulse_n = 0.0f, radius_m = 0.004f; };
  std::vector<EffectiveLoad> loads; loads.reserve(32u);
  double total_mass_kg = 0.0, total_normal_f = 0.0;
  V3 net_j_f_on_t{}, net_j_t_on_f{};

  // A. Thin-film wetness mass (`h * rho * A`) clustered deterministically on spatial grid.
  if (fluid_solver != nullptr && surface_id != 0u) {
    if (const SurfaceWetnessField* sf = fluid_solver->find_surface_field(surface_id);
        sf != nullptr && sf->volume_m3.size() == nv_) {
      struct WetCell { int64_t key; V3 pos_w; float f, area, ws; };
      std::vector<WetCell> cells;
      const float inv_cell = 1.0f / std::max(a_min, 0.005f);
      for (size_t j = 0u; j < nv_; ++j) {
        const float vol = sf->volume_m3[j];
        if (!(vol > 1.0e-12f)) continue;
        const uint32_t sp = (j < sf->species_id.size() && sf->species_id[j] != 0u) ? sf->species_id[j] : 1u;
        const auto& rheo = fluid_solver->get_rheology(sp);
        const float m_j = clampf(rheo.rest_density_kg_m3, 500.0f, 2000.0f) * vol;
        const V3 nj = to_v3(n_rest_[j]);
        const float g_in = dot3(grav, neg3(nj));
        const float f_n = (g_in >= 0.0f) ? (m_j * g_in) : (m_j * std::max(g_in, -0.20f * g_mag));
        // Couple sliding rivulet wall-shear / contact-line pinning impulse with exact 3rd-law balance.
        V3 j_tan{};
        if (j < sf->rivulet_velocity.size()) {
          const V3 rv = to_v3(sf->rivulet_velocity[j]);
          const V3 rv_t = rv - nj * dot3(rv, nj);
          const float rspd = len3(rv_t);
          if (rspd > 1.0e-4f) {
            const float h_j = std::max(sf->thickness_m[j], 1.0e-5f);
            const float f_shear = std::min(m_j * g_mag * 0.85f,
                                           (rheo.viscosity_zero_pa_s * rspd / h_j) * area_m2_[j] +
                                           rheo.surface_tension_n_m * std::sqrt(area_m2_[j]) * 0.12f);
            j_tan = rv_t * ((f_shear * dt) / rspd);
          }
        }
        total_mass_kg += static_cast<double>(m_j); total_normal_f += static_cast<double>(std::max(0.0f, f_n));
        const V3 j_ft = neg3(nj) * (f_n * dt) + j_tan;
        net_j_f_on_t = net_j_f_on_t + j_ft; net_j_t_on_f = net_j_t_on_f + neg3(j_ft);
        const V3 pj = to_v3(p_rest_[j]); const float wp = std::max(std::fabs(f_n), 1.0e-9f);
        cells.push_back({pack_grid_key(static_cast<int>(std::floor(pj.x * inv_cell)),
                                       static_cast<int>(std::floor(pj.y * inv_cell)),
                                       static_cast<int>(std::floor(pj.z * inv_cell))),
                         pj * wp, f_n, area_m2_[j], wp});
      }
      if (!cells.empty()) {
        std::sort(cells.begin(), cells.end(), [](const WetCell& a, const WetCell& b) { return a.key < b.key; });
        for (size_t idx = 0u; idx < cells.size();) {
          const int64_t k = cells[idx].key; V3 pw{}; float f_s = 0.0f, a_s = 0.0f, ws = 0.0f;
          for (; idx < cells.size() && cells[idx].key == k; ++idx) {
            pw = pw + cells[idx].pos_w; f_s += cells[idx].f; a_s += cells[idx].area; ws += cells[idx].ws;
          }
          if (ws > 1.0e-12f && std::fabs(f_s) > 1.0e-9f) {
            loads.push_back({pw * (1.0f / ws), f_s, 0.0f, std::max(a_min, std::sqrt(a_s / kPi))});
          }
        }
      }
    }
  }

  // B. Free PBF droplets (weight + impact momentum impulse with exact Newton's 3rd law).
  const std::vector<BioFluidParticle>* p_list =
      (mutable_particles != nullptr) ? mutable_particles
                                     : ((fluid_solver != nullptr) ? &fluid_solver->particles() : nullptr);
  if (p_list != nullptr && !p_list->empty()) {
    const float pad = std::max(0.025f, a_min * 4.0f);
    for (size_t pi = 0u; pi < p_list->size(); ++pi) {
      const BioFluidParticle& p = (*p_list)[pi];
      if (!p.active) continue;
      const V3 pp = to_v3(p.position);
      if (!is_fin3(pp) || pp.x < aabb_min_[0] - pad || pp.x > aabb_max_[0] + pad ||
          pp.y < aabb_min_[1] - pad || pp.y > aabb_max_[1] + pad ||
          pp.z < aabb_min_[2] - pad || pp.z > aabb_max_[2] + pad) continue;
      const float m_p = (p.mass_kg > 1.0e-12f) ? p.mass_kg : (std::max(0.0f, p.volume_m3) * ((p.density_kg_m3 > 100.0f) ? p.density_kg_m3 : 998.0f));
      if (!(m_p > 1.0e-12f)) continue;
      float d2 = 0.0f;
      const size_t vi = find_nearest_vertex_deterministic(p_rest_, pp, d2);
      const V3 nv_dir = to_v3(n_rest_[vi]);
      const V3 rel = pp - (to_v3(p_rest_[vi]) + neg3(nv_dir) * u_live_[vi]);
      const float h_n = dot3(rel, nv_dir), d_lat = len3(rel - nv_dir * h_n);
      const float r_p = clampf(p.radius_m, 0.0005f, 0.025f), h_env = std::max(r_p * 2.5f, a_min * 1.25f);
      if (h_n < -r_p * 2.5f || h_n > h_env || d_lat > h_env * 2.2f) continue;
      const float w_prox = (h_n <= r_p * 1.1f) ? 1.0f : smoothstep01(h_env, r_p * 1.1f, h_n);
      if (w_prox <= 1.0e-4f) continue;
      const V3 v_rel = to_v3(p.velocity) - neg3(nv_dir) * v_live_[vi];
      const float v_in = std::max(0.0f, dot3(v_rel, neg3(nv_dir)));
      const float f_w = m_p * std::max(0.0f, dot3(grav, neg3(nv_dir))) * w_prox;
      const float j_imp = (1.0f + e_restit) * m_p * v_in * w_prox;
      // Contact-line pinning & oblique sliding traction (exact 3D Newton's 3rd-law impulse).
      V3 j_tan{};
      const V3 v_t = v_rel - nv_dir * dot3(v_rel, nv_dir);
      const float vt_mag = len3(v_t);
      if (vt_mag > 1.0e-4f) {
        const float gamma_s = (fluid_solver != nullptr) ? fluid_solver->get_rheology(p.species_id).surface_tension_n_m : 0.064f;
        const float f_pin = gamma_s * kPi * r_p * 0.35f;
        const float jt_mag = std::min(m_p * vt_mag * 0.45f, (f_pin * dt + 0.18f * (f_w * dt + j_imp))) * w_prox;
        j_tan = v_t * (jt_mag / vt_mag);
      }
      const V3 j_ft = neg3(nv_dir) * (f_w * dt + j_imp) + j_tan, j_tf = neg3(j_ft);
      net_j_f_on_t = net_j_f_on_t + j_ft; net_j_t_on_f = net_j_t_on_f + j_tf;
      total_mass_kg += static_cast<double>(m_p * w_prox); total_normal_f += static_cast<double>(f_w + j_imp / dt);
      const V3 dv = j_tf * (1.0f / std::max(m_p, 1.0e-12f));
      rep.particle_impulses.push_back({pi, to_a3(j_ft), to_a3(j_tf), to_a3(dv)});
      if (mutable_particles != nullptr) {
        auto& mp = (*mutable_particles)[pi]; mp.velocity[0] += dv.x; mp.velocity[1] += dv.y; mp.velocity[2] += dv.z;
      }
      loads.push_back({to_v3(p_rest_[vi]), f_w, j_imp, std::max(a_min, r_p * 1.20f)});
    }
  }

  // C. Resting floor puddles & explicit fluid load patches.
  if (fluid_solver != nullptr) {
    for (const FloorPuddle& pud : fluid_solver->floor_puddles()) {
      if (!pud.active || !(pud.volume_m3 > 1.0e-11f)) continue;
      const V3 pc = to_v3(pud.center);
      if (pc.x < aabb_min_[0] - 0.025f || pc.x > aabb_max_[0] + 0.025f ||
          pc.y < aabb_min_[1] - 0.025f || pc.y > aabb_max_[1] + 0.025f ||
          pc.z < aabb_min_[2] - 0.025f || pc.z > aabb_max_[2] + 0.025f) continue;
      float d2 = 0.0f; const size_t vi = find_nearest_vertex_deterministic(p_rest_, pc, d2);
      if (d2 > 0.020f * 0.020f) continue;
      const float m_p = clampf(fluid_solver->get_rheology(pud.species_id).rest_density_kg_m3, 500.0f, 2000.0f) * pud.volume_m3;
      const V3 nv_dir = to_v3(n_rest_[vi]);
      const float f_w = m_p * std::max(0.0f, dot3(grav, neg3(nv_dir)));
      total_mass_kg += static_cast<double>(m_p); total_normal_f += static_cast<double>(f_w);
      const V3 j_ft = neg3(nv_dir) * (f_w * dt);
      net_j_f_on_t = net_j_f_on_t + j_ft; net_j_t_on_f = net_j_t_on_f + neg3(j_ft);
      loads.push_back({to_v3(p_rest_[vi]), f_w, 0.0f, std::max(a_min, pud.radius_m)});
    }
  }
  for (const SkinFluidLoadPatch& lp : extra_loads) {
    const float m_l = (lp.mass_kg > 1.0e-12f) ? lp.mass_kg : (std::max(0.0f, lp.volume_m3) * clampf(lp.density_kg_m3, 500.0f, 2000.0f));
    const V3 pos_l = to_v3(lp.position_m);
    if (!(m_l > 1.0e-12f) || !is_fin3(pos_l)) continue;
    float d2 = 0.0f; const size_t vi = find_nearest_vertex_deterministic(p_rest_, pos_l, d2);
    const V3 nv_dir = to_v3(n_rest_[vi]);
    const float f_w = m_l * std::max(0.0f, dot3(grav, neg3(nv_dir)));
    const float j_imp = (1.0f + e_restit) * m_l * std::max(0.0f, dot3(to_v3(lp.velocity_m_s), neg3(nv_dir)));
    total_mass_kg += static_cast<double>(m_l); total_normal_f += static_cast<double>(f_w + j_imp / dt);
    const V3 j_ft = neg3(nv_dir) * (f_w * dt + j_imp);
    net_j_f_on_t = net_j_f_on_t + j_ft; net_j_t_on_f = net_j_t_on_f + neg3(j_ft);
    loads.push_back({to_v3(p_rest_[vi]), f_w, j_imp, std::max(a_min, lp.footprint_radius_m)});
  }

  // D. Parallel Boussinesq equilibrium target + impulsive velocity kick per vertex.
  const bool rim_bulge = params.enable_incompressible_rim_bulge, dyn_ripple = params.enable_dynamic_ripple;
  const float zc = clampf(zeta, 0.05f, 0.92f);
  const float peak_fac = std::exp((-zc / std::sqrt(1.0f - zc * zc)) * std::acos(zc));
  dispatch_parallel_range(
      eff_threads, 0u, nv_,
      [&](size_t vb, size_t ve) {
        for (size_t i = vb; i < ve; ++i) {
          const float comp = compliance_[i];
          float u_sum = 0.0f, vk_sum = 0.0f;
          if (comp > 0.0f && !loads.empty()) {
            const V3 pi = to_v3(p_rest_[i]);
            for (const EffectiveLoad& ld : loads) {
              const float k = boussinesq_kernel_m_per_n(len3(pi - ld.pos), ld.radius_m, one_minus_nu2, e_pa, rim_bulge, nu);
              if (k == 0.0f) continue;
              u_sum += k * ld.force_n;
              if (ld.impulse_n > 0.0f) vk_sum += (omega_0 * omega_0) * std::max(0.0f, k) * ld.impulse_n;
            }
          }
          u_eq_[i] = clampf(u_sum * comp, -0.30f * max_indent, max_indent);
          v_kick_[i] = clampf(vk_sum * comp, -1.5f, 1.5f);
          if (!dyn_ripple) {
            u_live_[i] = clampf(u_eq_[i] + (v_kick_[i] / omega_0) * peak_fac, -0.30f * max_indent, max_indent);
            v_live_[i] = 0.0f;
          } else {
            v_live_[i] = clampf(v_live_[i] + v_kick_[i], -2.0f, 2.0f);
          }
        }
      },
      1024u);

  // E. Dynamic 2nd-order damped elastic wave integration.
  if (dyn_ripple) {
    const int n_sub = std::clamp(static_cast<int>(std::ceil(dt / 0.0020f)), 2, 16);
    const float dt_sub = dt / static_cast<float>(n_sub);
    const float c_w2 = std::min(clamp01(params.wave_coupling_01) * c_shear * c_shear,
                                0.18f * (mean_edge_len_m_ * mean_edge_len_m_) / std::max(dt_sub * dt_sub, 1.0e-7f));
    const float inv_damp = 1.0f / (1.0f + 2.0f * zeta * omega_0 * dt_sub), om2 = omega_0 * omega_0;
    for (int sub = 0; sub < n_sub; ++sub) {
      dispatch_parallel_range(
          eff_threads, 0u, nv_,
          [&](size_t vb, size_t ve) {
            for (size_t i = vb; i < ve; ++i) {
              if (compliance_[i] <= 0.0f) { u_tmp_[i] = 0.0f; v_live_[i] = 0.0f; continue; }
              const float ui = u_live_[i]; float lap = 0.0f;
              const uint32_t beg = adj_offsets_[i], end = adj_offsets_[i + 1u];
              if (c_w2 > 0.0f && end > beg) {
                float acc = 0.0f;
                for (uint32_t k = beg; k < end; ++k) acc += (u_live_[adj_neighbors_[k]] - ui) * adj_inv_len2_[k];
                lap = acc / static_cast<float>(end - beg);
              }
              const float vn = clampf((v_live_[i] + (-om2 * (ui - u_eq_[i]) + c_w2 * lap) * dt_sub) * inv_damp, -2.0f, 2.0f);
              v_live_[i] = vn;
              u_tmp_[i] = clampf(ui + vn * dt_sub, -0.35f * max_indent, max_indent);
            }
          },
          4096u);
      u_live_.swap(u_tmp_);
    }
  }

  dispatch_parallel_range(
      eff_threads, 0u, nv_,
      [&](size_t vb, size_t ve) {
        for (size_t i = vb; i < ve; ++i) {
          const V3 p = to_v3(p_rest_[i]) + neg3(to_v3(n_rest_[i])) * u_live_[i];
          skin_mesh.positions[i * 3u] = p.x; skin_mesh.positions[i * 3u + 1u] = p.y; skin_mesh.positions[i * 3u + 2u] = p.z;
        }
      },
      2048u);
  if (params.recompute_normals) {
    recompute_mesh_normals_deterministic(
        skin_mesh, n_rest_, indices_, v2tri_offsets_, v2tri_list_, tri_normals_scratch_, eff_threads);
  }

  double indent_sum = 0.0, rip_sq_sum = 0.0;
  float max_ind = 0.0f, max_rim = 0.0f, max_v = 0.0f; size_t non_fin = 0u;
  for (size_t i = 0u; i < nv_; ++i) {
    const float ui = u_live_[i], vi = v_live_[i];
    if (!std::isfinite(ui) || !std::isfinite(vi)) { ++non_fin; continue; }
    if (ui > 0.0f) { indent_sum += static_cast<double>(ui); max_ind = std::max(max_ind, ui); }
    else { max_rim = std::max(max_rim, -ui); }
    const float rip = ui - u_eq_[i]; rip_sq_sum += static_cast<double>(rip * rip); max_v = std::max(max_v, std::fabs(vi));
  }
  rep.valid = (non_fin == 0u); rep.vertex_count = nv_; rep.active_fluid_loads = loads.size();
  rep.non_finite_vertices = non_fin; rep.effective_modulus_kpa = e_kpa;
  rep.total_fluid_mass_g = static_cast<float>(total_mass_kg * 1000.0);
  rep.total_normal_force_n = static_cast<float>(total_normal_f);
  rep.max_indentation_mm = max_ind * 1000.0f;
  rep.mean_indentation_mm = static_cast<float>((indent_sum / static_cast<double>(nv_)) * 1000.0);
  rep.max_rim_uplift_mm = max_rim * 1000.0f;
  rep.ripple_rms_mm = static_cast<float>(std::sqrt(rip_sq_sum / static_cast<double>(nv_)) * 1000.0);
  rep.max_ripple_velocity_mm_s = max_v * 1000.0f;
  rep.net_impulse_fluid_on_tissue_ns = to_a3(net_j_f_on_t);
  rep.net_impulse_tissue_on_fluid_ns = to_a3(net_j_t_on_f);
  rep.newton_third_law_error_ns = len3(net_j_f_on_t + net_j_t_on_f);
  rep.step_wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return rep;
}

SkinFluidIndentationReport apply_fluid_weight_skin_indentation(
    bs::anatomy::ProceduralBoneMesh& skin_mesh, const SkinTissueComplianceParams& params,
    const BioFluidSolver* fluid_solver, uint32_t surface_id, float dt_s,
    const std::vector<SkinFluidLoadPatch>& extra_loads) {
  FluidSkinIndentationSolver solver;
  if (!solver.initialize(skin_mesh)) return {};
  SkinTissueComplianceParams p = params; p.enable_dynamic_ripple = false;
  return solver.step(skin_mesh, p, fluid_solver, surface_id, dt_s, extra_loads, nullptr);
}

// ============================================================================
// 2. Hydrodynamic Urinary Jet & Coanda Soft-Tissue Deflection / Flutter
// ============================================================================

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)

namespace {

inline void build_fallback_near_jet(
    const V3& meatus_pos, const V3& meatus_dir, float v_jet, float d_jet, std::vector<UrinaryJetNode>& out) {
  out.clear(); out.reserve(3u);
  const V3 dir = safe_norm3(meatus_dir, {0.0f, -0.94f, 0.34f});
  const float r0 = 0.5f * std::max(0.002f, d_jet);
  for (int k = 0; k < 3; ++k) {
    const float s = 0.032f * static_cast<float>(k), tf = s / std::max(v_jet, 0.25f);
    UrinaryJetNode nd{};
    const V3 p = meatus_pos + dir * s + V3{0.0f, -4.905f * tf * tf, 0.0f};
    const V3 v = dir * v_jet + V3{0.0f, -9.81f * tf, 0.0f};
    nd.position_m = to_a3(p); nd.velocity_m_s = to_a3(v); nd.tangent = to_a3(safe_norm3(v, dir));
    nd.arc_length_m = s; nd.time_of_flight_s = tf; nd.eq_radius_m = r0;
    out.push_back(nd);
  }
}

struct JetSegPrecomp { V3 a{}, ab{}, t{}; float inv_ab2 = 0.0f, s0 = 0.0f, ds = 0.0f; };

inline void closest_point_on_jet_precomp(
    const V3& query, const V3& p0, const V3& t0,
    const JetSegPrecomp* segs, size_t n_segs,
    V3& out_t, float& out_s, float& out_d2) noexcept {
  float best_d2 = std::numeric_limits<float>::max();
  out_t = t0; out_s = 0.0f;
  const V3 qp0 = query - p0;
  const float s_up = dot3(qp0, t0);
  if (s_up < 0.0f && s_up > -0.016f) {
    const float d2 = len2_3(qp0 - t0 * s_up);
    if (d2 < best_d2) { best_d2 = d2; out_s = s_up; }
  }
  for (size_t k = 0u; k < n_segs; ++k) {
    const JetSegPrecomp& sg = segs[k];
    const V3 qa = query - sg.a;
    const float u = fclamp(dot3(qa, sg.ab) * sg.inv_ab2, 0.0f, 1.0f);
    const float d2 = len2_3(qa - sg.ab * u);
    if (d2 < best_d2) { best_d2 = d2; out_t = sg.t; out_s = sg.s0 + u * sg.ds; }
  }
  out_d2 = best_d2;
}

}  // namespace

bool UrinaryPerinealFsiCoupler::build_topology_and_cache(
    const bs::anatomy::ProceduralBoneMesh& rest_mesh,
    const std::vector<FsiSubRegion>& subregions,
    const UrinaryPerinealFsiConfig& cfg,
    bool has_landmarks,
    const std::array<float, 3>& meatus_ref,
    const std::array<float, 3>& introitus_ref) {
  initialized_ = false;
  nv_ = rest_mesh.positions.size() / 3u; nt_ = rest_mesh.indices.size() / 3u;
  if (nv_ < 3u || nt_ == 0u || subregions.size() != nv_) return false;
  cfg_ = cfg; cfg_.age_years = clamp_adult_age(cfg_.age_years); cfg_.arousal_01 = clamp01(cfg_.arousal_01);
  subregions_ = subregions;

  build_deterministic_mesh_topology(
      rest_mesh, p_rest_, n_rest_, &area_m2_, v2tri_offsets_, v2tri_list_, indices_,
      nullptr, nullptr, nullptr, nullptr);
  p_base_ = p_rest_;

  const V3 left_ax = safe_norm3(to_v3(cfg_.bilateral_left_axis), {1.0f, 0.0f, 0.0f});
  V3 minora_sum{}; size_t minora_cnt = 0u;
  float minora_y_min = std::numeric_limits<float>::max(), minora_y_max = -std::numeric_limits<float>::max();
  for (size_t i = 0u; i < nv_; ++i) {
    if (subregions_[i] == FsiSubRegion::LabiaMinoraL || subregions_[i] == FsiSubRegion::LabiaMinoraR) {
      const V3 p = to_v3(p_rest_[i]);
      minora_sum = minora_sum + p; ++minora_cnt;
      minora_y_min = std::min(minora_y_min, p.y); minora_y_max = std::max(minora_y_max, p.y);
    }
  }
  const V3 m_ctr = (minora_cnt > 0u) ? (minora_sum * (1.0f / static_cast<float>(minora_cnt))) : to_v3(p_rest_[0]);
  midline_origin_m_ = has_landmarks ? meatus_ref : to_a3(m_ctr);
  ref_meatus_m_ = has_landmarks ? meatus_ref : to_a3(m_ctr + V3{0.0f, 0.004f, 0.006f});
  ref_introitus_m_ = has_landmarks ? introitus_ref : to_a3(m_ctr + V3{0.0f, 0.0f, -0.010f});

  const V3 mid_o = to_v3(midline_origin_m_), m_ref = to_v3(ref_meatus_m_);
  const float intro_y = ref_introitus_m_[1], half_clr = 0.5f * clampf(cfg_.bilateral_clearance_m, 0.0002f, 0.003f);
  float minora_lat_max = 0.008f;
  for (size_t i = 0u; i < nv_; ++i) {
    if (subregions_[i] == FsiSubRegion::LabiaMinoraL || subregions_[i] == FsiSubRegion::LabiaMinoraR) {
      minora_lat_max = std::max(minora_lat_max, std::fabs(dot3(to_v3(p_rest_[i]) - mid_o, left_ax)));
    }
  }
  const float y_span = std::max(0.008f, minora_y_max - minora_y_min);
  std::vector<float> full_mob(nv_, 0.0f);
  active_verts_.clear();
  for (size_t i = 0u; i < nv_; ++i) {
    const V3 p = to_v3(p_rest_[i]);
    const float lx = std::fabs(dot3(p - mid_o, left_ax));
    float mob = 0.0f, r_act = 0.019f;
    switch (subregions_[i]) {
      case FsiSubRegion::Pinned:
      case FsiSubRegion::Mons: mob = 0.0f; break;
      case FsiSubRegion::LabiaMinoraL:
      case FsiSubRegion::LabiaMinoraR: {
        const float free_y = clamp01((minora_y_max - p.y) / y_span);
        mob = clampf((0.45f + 0.55f * free_y) * (1.0f - 0.35f * clamp01(lx / std::max(minora_lat_max, 0.006f))), 0.20f, 1.0f);
        r_act = 0.020f;
        break;
      }
      case FsiSubRegion::VestibuleIntroitus:
        mob = (has_landmarks && p.y > intro_y + 0.009f) ? 0.0f : 0.80f; r_act = 0.019f; break;
      case FsiSubRegion::FourchettePerineal: mob = 0.68f; r_act = 0.019f; break;
      case FsiSubRegion::ClitoralFrenulumHood: mob = 0.72f; r_act = 0.0185f; break;
      case FsiSubRegion::ClitoralGlans: mob = 0.35f; r_act = 0.014f; break;
      case FsiSubRegion::LabiaMajoraL:
      case FsiSubRegion::LabiaMajoraR:
        mob = (n_rest_[i][1] > 0.50f) ? 0.0f : (0.15f + 0.38f * (1.0f - clamp01((lx - 0.012f) / 0.025f)));
        r_act = 0.015f; break;
    }
    full_mob[i] = mob;
    if (mob > 1.0e-4f && p.y <= m_ref.y + 0.012f && len2_3(p - m_ref) <= r_act * r_act) {
      active_verts_.push_back(static_cast<uint32_t>(i));
    }
  }

  // Pack active-vertex attributes contiguously (0..na-1) + precomputed unit parting direction & clearance side.
  const size_t na = active_verts_.size();
  std::vector<float> act_area(na), act_mob(na);
  std::vector<FsiSubRegion> act_sub(na);
  disp_tmp_.resize(na); adj_offsets_.assign(na, 0u);
  corridor_l_verts_.clear(); corridor_r_verts_.clear();
  double l_sum = 0.0, r_sum = 0.0;
  for (size_t idx = 0u; idx < na; ++idx) {
    const uint32_t vi = active_verts_[idx];
    const auto sr = subregions_[vi];
    act_area[idx] = area_m2_[vi]; act_mob[idx] = full_mob[vi]; act_sub[idx] = sr;
    const V3 p = to_v3(p_rest_[vi]), n0 = to_v3(n_rest_[vi]);
    const float lx_r = dot3(p - mid_o, left_ax);
    if (sr == FsiSubRegion::LabiaMinoraL || sr == FsiSubRegion::LabiaMajoraL) {
      disp_tmp_[idx] = to_a3(left_ax);
      if (lx_r > half_clr) adj_offsets_[idx] = 1u;
    } else if (sr == FsiSubRegion::LabiaMinoraR || sr == FsiSubRegion::LabiaMajoraR) {
      disp_tmp_[idx] = to_a3(neg3(left_ax));
      if (lx_r < -half_clr) adj_offsets_[idx] = 2u;
    } else {
      V3 rv = p - m_ref; rv.y = 0.0f;
      const V3 rv_u = (len2_3(rv) > 1.0e-10f) ? safe_norm3(rv, n0) : safe_norm3(p - m_ref, n0);
      disp_tmp_[idx] = to_a3(safe_norm3(rv_u * 0.65f + neg3(n0) * 0.35f, n0));
    }
    if ((sr == FsiSubRegion::LabiaMinoraL || sr == FsiSubRegion::LabiaMinoraR) && act_mob[idx] >= 0.52f) {
      if (sr == FsiSubRegion::LabiaMinoraL && lx_r > 0.0005f) { l_sum += static_cast<double>(lx_r); corridor_l_verts_.push_back(static_cast<uint32_t>(idx)); }
      if (sr == FsiSubRegion::LabiaMinoraR && lx_r < -0.0005f) { r_sum += static_cast<double>(lx_r); corridor_r_verts_.push_back(static_cast<uint32_t>(idx)); }
    }
  }
  area_m2_ = std::move(act_area); fold_mobility_ = std::move(act_mob); subregions_ = std::move(act_sub);
  rest_aperture_m_ = (!corridor_l_verts_.empty() && !corridor_r_verts_.empty())
                         ? clampf(static_cast<float>(l_sum / static_cast<double>(corridor_l_verts_.size()) -
                                                     r_sum / static_cast<double>(corridor_r_verts_.size())),
                                  0.0015f, 0.045f)
                         : 0.0070f;

  // Cache sorted unique active triangles + sequential triangle triples in `adj_neighbors_`.
  std::vector<uint8_t> tri_mark(nt_, 0u);
  active_tris_.clear();
  for (uint32_t vi : active_verts_) {
    for (uint32_t k = v2tri_offsets_[vi]; k < v2tri_offsets_[vi + 1u]; ++k) {
      const uint32_t t = v2tri_list_[k];
      if (!tri_mark[t]) { tri_mark[t] = 1u; active_tris_.push_back(t); }
    }
  }
  std::sort(active_tris_.begin(), active_tris_.end());
  adj_neighbors_.resize(active_tris_.size() * 3u);
  for (size_t k = 0u; k < active_tris_.size(); ++k) {
    const uint32_t t = active_tris_[k];
    adj_neighbors_[k * 3u] = indices_[t * 3u]; adj_neighbors_[k * 3u + 1u] = indices_[t * 3u + 1u]; adj_neighbors_[k * 3u + 2u] = indices_[t * 3u + 2u];
  }
  active_normal_verts_ = active_verts_;

  disp_live_.assign(na, {0.0f, 0.0f, 0.0f}); disp_mean_.assign(na, {0.0f, 0.0f, 0.0f});
  vel_live_.assign(na, {0.0f, 0.0f, 0.0f});
  peak_shear_scratch_.assign(na, 0.0f); peak_force_scratch_.assign(na, 0.0f);
  moved_flag_.assign(nv_, 0u);
  tri_normals_scratch_.assign(nt_, {0.0f, 0.0f, 0.0f});
  for (size_t t = 0u; t < nt_; ++t) {
    const uint32_t a = indices_[t * 3u], b = indices_[t * 3u + 1u], c = indices_[t * 3u + 2u];
    if (a < nv_ && b < nv_ && c < nv_) {
      tri_normals_scratch_[t] = to_a3(cross3(to_v3(p_rest_[b]) - to_v3(p_rest_[a]), to_v3(p_rest_[c]) - to_v3(p_rest_[a])));
    }
  }
  sim_time_s_ = 0.0; initialized_ = true; return true;
}

bool UrinaryPerinealFsiCoupler::initialize(
    const bs::anatomy::ProceduralBoneMesh& rest_mesh, const std::vector<uint8_t>& xpbd_regions,
    const UrinaryPerinealFsiConfig& cfg) {
  const size_t nv = rest_mesh.positions.size() / 3u;
  if (nv < 3u || xpbd_regions.size() != nv) return false;
  std::vector<FsiSubRegion> subs(nv, FsiSubRegion::VestibuleIntroitus);
  for (size_t i = 0u; i < nv; ++i) {
    using PR = PerinealTissueRegion;
    switch (static_cast<PR>(xpbd_regions[i])) {
      case PR::PubicFasciaAnchor: subs[i] = FsiSubRegion::Pinned; break;
      case PR::MonsPubisAdipose: subs[i] = FsiSubRegion::Mons; break;
      case PR::LabiaMajoraL: subs[i] = FsiSubRegion::LabiaMajoraL; break;
      case PR::LabiaMajoraR: subs[i] = FsiSubRegion::LabiaMajoraR; break;
      case PR::LabiaMinoraL: subs[i] = FsiSubRegion::LabiaMinoraL; break;
      case PR::LabiaMinoraR: subs[i] = FsiSubRegion::LabiaMinoraR; break;
      case PR::ClitoralHood: subs[i] = FsiSubRegion::ClitoralFrenulumHood; break;
      case PR::ClitoralGlans: subs[i] = FsiSubRegion::ClitoralGlans; break;
      default: subs[i] = FsiSubRegion::VestibuleIntroitus; break;
    }
  }
  return build_topology_and_cache(rest_mesh, subs, cfg, false, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f});
}

bool UrinaryPerinealFsiCoupler::initialize_from_perineal_anatomy(
    const bs::anatomy::FemalePerinealBuildResult& anatomy, const UrinaryPerinealFsiConfig& cfg) {
  if (!anatomy.edition_enabled || anatomy.collapsed || anatomy.total_vertices == 0u) return false;
  const size_t nv = anatomy.mesh.positions.size() / 3u;
  if (nv < 3u || anatomy.vertex_subregion.size() != nv) return false;
  std::vector<FsiSubRegion> subs(nv, FsiSubRegion::VestibuleIntroitus);
  for (size_t i = 0u; i < nv; ++i) {
    using SR = bs::anatomy::PerinealSubRegion;
    switch (anatomy.vertex_subregion[i]) {
      case SR::MonsPubis: subs[i] = FsiSubRegion::Mons; break;
      case SR::LabiaMajoraL: subs[i] = FsiSubRegion::LabiaMajoraL; break;
      case SR::LabiaMajoraR: subs[i] = FsiSubRegion::LabiaMajoraR; break;
      case SR::LabiaMinoraL: subs[i] = FsiSubRegion::LabiaMinoraL; break;
      case SR::LabiaMinoraR: subs[i] = FsiSubRegion::LabiaMinoraR; break;
      case SR::ClitoralHood: case SR::ClitoralFrenulum: subs[i] = FsiSubRegion::ClitoralFrenulumHood; break;
      case SR::ClitoralGlans: subs[i] = FsiSubRegion::ClitoralGlans; break;
      case SR::Vestibule: case SR::UrethralMeatus: case SR::VaginalIntroitus: subs[i] = FsiSubRegion::VestibuleIntroitus; break;
      case SR::Fourchette: case SR::PerinealBody: subs[i] = FsiSubRegion::FourchettePerineal; break;
      default: subs[i] = FsiSubRegion::Pinned; break;
    }
  }
  return build_topology_and_cache(anatomy.mesh, subs, cfg, anatomy.landmarks.valid,
                                  anatomy.landmarks.skene_urethral_pos, anatomy.landmarks.introitus_emitter_pos);
}

void UrinaryPerinealFsiCoupler::reset(bs::anatomy::ProceduralBoneMesh& perineal_mesh) {
  if (!initialized_) return;
  sim_time_s_ = 0.0; p_base_ = p_rest_;
  const std::array<float, 3> z3{0.0f, 0.0f, 0.0f};
  std::fill(disp_live_.begin(), disp_live_.end(), z3); std::fill(disp_mean_.begin(), disp_mean_.end(), z3);
  std::fill(vel_live_.begin(), vel_live_.end(), z3); std::fill(moved_flag_.begin(), moved_flag_.end(), 0u);
  restore_mesh_from_rest(perineal_mesh, p_rest_, n_rest_);
}

void UrinaryPerinealFsiCoupler::set_thread_count(uint32_t threads) noexcept { cfg_.thread_count = threads; }
uint32_t UrinaryPerinealFsiCoupler::thread_count() const noexcept { return cfg_.thread_count; }
bool UrinaryPerinealFsiCoupler::is_initialized() const noexcept { return initialized_; }
size_t UrinaryPerinealFsiCoupler::vertex_count() const noexcept { return nv_; }

UrinaryPerinealFsiReport UrinaryPerinealFsiCoupler::step(
    bs::anatomy::ProceduralBoneMesh& perineal_mesh, UrinaryFlowEngine& urinary_engine, float dt_s,
    PerinealSoftTissueXpbdSolver* xpbd_solver, const PerinealPhysicsParams* xpbd_params, uint32_t fluid_surface_id) {
  if (!initialized_) return {};
  if (xpbd_solver != nullptr && xpbd_solver->is_initialized() && fluid_surface_id != 0u) {
    if (const SurfaceWetnessField* sf = urinary_engine.solver().find_surface_field(fluid_surface_id);
        sf != nullptr && sf->wetness_01.size() == nv_) xpbd_solver->set_vertex_wetness(sf->wetness_01);
  }
  UrinaryPerinealFsiReport rep = step_with_jet_state(
      perineal_mesh, urinary_engine.state(), urinary_engine.jet_nodes(),
      urinary_engine.config().meatus_position_m, urinary_engine.config().meatus_direction, dt_s, xpbd_solver, xpbd_params);
  if (rep.executed && cfg_.enable_two_way_jet_feedback) {
    if (rep.flow_rate_ml_s > 0.10f && rep.feedback.active) {
      urinary_engine.set_meatus_pose(urinary_engine.config().meatus_position_m, rep.feedback.deflected_jet_direction);
    }
    if (fluid_surface_id != 0u && perineal_mesh.positions.size() == nv_ * 3u) {
      std::vector<std::array<float, 3>> live_pos(nv_);
      for (size_t i = 0u; i < nv_; ++i) {
        live_pos[i] = {perineal_mesh.positions[i * 3u], perineal_mesh.positions[i * 3u + 1u], perineal_mesh.positions[i * 3u + 2u]};
      }
      (void)urinary_engine.solver().update_surface_mesh_positions(fluid_surface_id, live_pos, dt_s);
    }
  }
  return rep;
}

UrinaryPerinealFsiReport UrinaryPerinealFsiCoupler::step_with_jet_state(
    bs::anatomy::ProceduralBoneMesh& perineal_mesh, const UrodynamicStepState& jet_state,
    const std::vector<UrinaryJetNode>& jet_nodes, const std::array<float, 3>& meatus_pos_m,
    const std::array<float, 3>& meatus_dir, float dt_s,
    PerinealSoftTissueXpbdSolver* xpbd_solver, const PerinealPhysicsParams* xpbd_params) {
  const auto t0 = std::chrono::steady_clock::now();
  UrinaryPerinealFsiReport rep{}; rep.edition_enabled = true;
  if (!initialized_ || perineal_mesh.positions.size() != nv_ * 3u) return rep;
  const float dt = clampf(dt_s, 1.0e-4f, 0.050f);
  sim_time_s_ += static_cast<double>(dt);
  const bool ran_xpbd = (xpbd_solver != nullptr && xpbd_solver->is_initialized() && xpbd_solver->vertex_count() == nv_);
  if (ran_xpbd) {
    for (size_t i = 0u; i < nv_; ++i) {
      perineal_mesh.positions[i * 3u] = p_base_[i][0]; perineal_mesh.positions[i * 3u + 1u] = p_base_[i][1]; perineal_mesh.positions[i * 3u + 2u] = p_base_[i][2];
    }
    PerinealPhysicsParams xp = (xpbd_params != nullptr) ? *xpbd_params : PerinealPhysicsParams{};
    xp.recompute_normals = false; (void)xpbd_solver->step(perineal_mesh, xp, {}, dt);
    for (size_t i = 0u; i < nv_; ++i) p_base_[i] = {perineal_mesh.positions[i * 3u], perineal_mesh.positions[i * 3u + 1u], perineal_mesh.positions[i * 3u + 2u]};
  }

  const float q_ml_s = std::max(0.0f, jet_state.flow_rate_ml_s), v_jet = std::max(0.0f, jet_state.exit_speed_m_s);
  const float rho = clampf(jet_state.urine_density_kg_m3, 995.0f, 1060.0f);
  const float mu = clampf(jet_state.urine_viscosity_pa_s, 0.0005f, 0.005f);
  const float d_jet = clampf((jet_state.exit_diameter_m > 0.001f) ? jet_state.exit_diameter_m : 0.0042f, 0.0020f, 0.0090f);
  const float re = (jet_state.reynolds_number > 1.0f) ? jet_state.reynolds_number : ((rho * v_jet * d_jet) / mu);
  const float we = std::max(0.0f, jet_state.weber_number);
  const bool flow_active = (q_ml_s > 0.05f && v_jet > 0.05f);
  const float q_dyn_pa = flow_active ? (0.5f * rho * v_jet * v_jet) : 0.0f;
  // Direct mass-flow momentum flux F_mom = rho * Q * v_jet distributed over labial grazing footprint.
  const float f_mom_n = flow_active ? (rho * (q_ml_s * 1.0e-6f) * v_jet) : 0.0f;
  const float p_mom_pa = flow_active ? (f_mom_n / std::max(kPi * d_jet * 0.022f, 1.0e-4f)) : 0.0f;
  const float p_eff_pa = q_dyn_pa + 0.35f * p_mom_pa;
  const float cf_lam = 16.0f / std::max(re, 12.0f), cf_turb = 0.079f * std::pow(std::max(re, 1800.0f), -0.25f);
  const float c_f = (re < 1800.0f) ? cf_lam : (cf_lam + (cf_turb - cf_lam) * smoothstep01(1800.0f, 3200.0f, re));
  const float tau_w_pa = flow_active ? (c_f * q_dyn_pa) : 0.0f;
  const float coanda_we = flow_active ? std::max(clamp01(jet_state.coanda_cling_fraction_01), smoothstep01(140.0f, 18.0f, we)) : 0.0f;
  const float coanda_suction_pa = flow_active ? (0.28f * clampf(cfg_.coanda_suction_scale, 0.0f, 2.0f) * coanda_we * q_dyn_pa) : 0.0f;
  // Strouhal-scaled high-frequency labial micro-flutter locked in physiological [15..35] Hz band.
  const float f_dom_hz = flow_active ? clampf(0.21f * v_jet / (0.012f + 0.85f * d_jet), 15.0f, 35.0f) : 0.0f;
  const float i_turb = flow_active ? clampf(0.22f * std::pow(std::max(re, 400.0f) / 4000.0f, 0.15f), 0.10f, 0.34f) : 0.0f;
  const float flut_scale = clampf(cfg_.flutter_intensity_scale, 0.0f, 2.0f);

  std::vector<UrinaryJetNode> near_jet;
  const V3 m_pos = to_v3(meatus_pos_m), m_dir = safe_norm3(to_v3(meatus_dir), {0.0f, -0.94f, 0.34f});
  V3 jet_bb_min = m_pos, jet_bb_max = m_pos;
  std::array<JetSegPrecomp, 8> jet_segs{};
  size_t n_jet_segs = 0u;
  V3 jet_p0 = m_pos, jet_t0 = m_dir; float jet_r0 = 0.002f;
  if (flow_active) {
    if (!jet_nodes.empty()) {
      near_jet.reserve(5u);
      // Sample at most 4 near-perineal segments (<= 0.080 m) for fast sub-mm accurate centerline queries.
      float next_s = 0.0f;
      for (const auto& nd : jet_nodes) {
        if (near_jet.empty() || nd.arc_length_m >= next_s) {
          near_jet.push_back(nd);
          next_s = nd.arc_length_m + 0.022f;
        }
        if (nd.arc_length_m > 0.080f || near_jet.size() >= 5u) break;
      }
    } else { build_fallback_near_jet(m_pos, m_dir, v_jet, d_jet, near_jet); }
    for (const auto& nd : near_jet) {
      jet_bb_min.x = std::min(jet_bb_min.x, nd.position_m[0]); jet_bb_max.x = std::max(jet_bb_max.x, nd.position_m[0]);
      jet_bb_min.y = std::min(jet_bb_min.y, nd.position_m[1]); jet_bb_max.y = std::max(jet_bb_max.y, nd.position_m[1]);
      jet_bb_min.z = std::min(jet_bb_min.z, nd.position_m[2]); jet_bb_max.z = std::max(jet_bb_max.z, nd.position_m[2]);
    }
    if (!near_jet.empty()) {
      jet_p0 = to_v3(near_jet[0].position_m);
      jet_t0 = safe_norm3(to_v3(near_jet[0].tangent), m_dir);
      jet_r0 = std::max(0.0012f, near_jet[0].eq_radius_m);
      for (size_t k = 0u; k + 1u < near_jet.size() && n_jet_segs < jet_segs.size(); ++k) {
        const V3 a = to_v3(near_jet[k].position_m), ab = to_v3(near_jet[k + 1u].position_m) - a;
        const float ab2 = len2_3(ab);
        jet_segs[n_jet_segs++] = {a, ab, safe_norm3(ab, jet_t0), (ab2 > 1.0e-12f) ? (1.0f / ab2) : 0.0f,
                                  near_jet[k].arc_length_m, near_jet[k + 1u].arc_length_m - near_jet[k].arc_length_m};
      }
    }
  }
  jet_bb_min = jet_bb_min - V3{0.032f, 0.032f, 0.032f}; jet_bb_max = jet_bb_max + V3{0.032f, 0.032f, 0.032f};

  const int n_sub = std::clamp(static_cast<int>(std::ceil(dt / 0.0050f)), 2, 8);
  const float dt_sub = dt / static_cast<float>(n_sub), t_start = static_cast<float>(sim_time_s_) - dt;
  const float u_conv = std::max(0.45f, 0.65f * v_jet), w0 = 0.5f * kTwoPi * f_dom_hz;
  std::array<float, 8> s1t{}, c1t{}, s2t{}, c2t{}, s3t{}, c3t{};
  if (flow_active && f_dom_hz > 1.0f) {
    for (int sub = 0; sub < n_sub; ++sub) {
      const float ts = t_start + dt_sub * static_cast<float>(sub + 1);
      s1t[sub] = std::sin(2.0f * w0 * ts); c1t[sub] = std::cos(2.0f * w0 * ts);
      s2t[sub] = std::sin(3.0f * w0 * ts + 1.37f); c2t[sub] = std::cos(3.0f * w0 * ts + 1.37f);
      s3t[sub] = std::sin(w0 * ts + 2.61f); c3t[sub] = std::cos(w0 * ts + 2.61f);
    }
  }

  const float age_soft = 1.0f - 0.18f * clamp01((clamp_adult_age(cfg_.age_years) - 50.0f) / 45.0f);
  const float e_minora = clampf(cfg_.labia_minora_modulus_kpa, 8.0f, 25.0f) * 1000.0f * age_soft * (1.0f + 0.14f * clamp01(cfg_.arousal_01));
  const float e_vest = clampf(cfg_.vestibule_introitus_modulus_kpa, 12.0f, 35.0f) * 1000.0f * age_soft;
  const float e_fren = clampf(cfg_.frenulum_hood_modulus_kpa, 12.0f, 32.0f) * 1000.0f * age_soft;
  const float e_majora = clampf(cfg_.labia_majora_modulus_kpa, 18.0f, 55.0f) * 1000.0f * age_soft;
  const V3 left_ax = safe_norm3(to_v3(cfg_.bilateral_left_axis), {1.0f, 0.0f, 0.0f}), mid_o = to_v3(midline_origin_m_);
  const float zeta = clampf(cfg_.damping_ratio, 0.18f, 0.95f), max_defl = clampf(cfg_.max_deflection_m, 0.003f, 0.020f);
  const float half_clr = 0.5f * clampf(cfg_.bilateral_clearance_m, 0.0002f, 0.003f);
  const float lp_alpha = 1.0f - std::exp(-dt / (flow_active ? 0.14f : 0.035f));

  // Precomputed 10-entry subregion table with quadratic fits for inv_m_dt(w), inv_damp(w), and d^2 falloff (zero sqrt/div in hot loop).
  struct SubPhys { float k_area, m0, m1, m2, d0, d1, d2, r_inf2, inv_r2_span, reg_gain, flut_gain, half_side_phase; };
  const float r_jet_ref2 = std::max(0.0012f, jet_r0) * std::max(0.0012f, jet_r0) * 0.5625f;
  auto mk_sp = [&](float e_pa, float t_m, float l_eff, float r_inf, float rg, float fg, float sph) {
    const float ka = (e_pa * t_m) / (l_eff * l_eff), mb = 1020.0f * t_m, dm = rho * 0.0026f, ri2 = r_inf * r_inf;
    auto ev_m = [&](float w) { return dt_sub / (mb + dm * w); };
    auto ev_d = [&](float w) { return 1.0f / (1.0f + 2.0f * zeta * clampf(std::sqrt(ka / std::max(mb + dm * w, 1.0e-4f)), 70.0f, 320.0f) * dt_sub); };
    const float im0 = ev_m(0.0f), im5 = ev_m(0.5f), im1 = ev_m(1.0f);
    const float id0 = ev_d(0.0f), id5 = ev_d(0.5f), id1 = ev_d(1.0f);
    return SubPhys{ka, im0, 4.0f * im5 - 3.0f * im0 - im1, 2.0f * (im0 - 2.0f * im5 + im1),
                   id0, 4.0f * id5 - 3.0f * id0 - id1, 2.0f * (id0 - 2.0f * id5 + id1),
                   ri2, 1.0f / std::max(ri2 - r_jet_ref2, 1.0e-6f), rg, fg, 0.5f * sph};
  };
  const SubPhys sp_vest = mk_sp(e_vest, 0.0040f, 0.0135f, 0.020f, 0.74f, 0.70f, 0.55f);
  const std::array<SubPhys, 10> sub_lut{{
      sp_vest, sp_vest,
      mk_sp(e_majora, 0.0100f, 0.0180f, 0.016f, 0.42f, 0.22f, 0.00f),
      mk_sp(e_majora, 0.0100f, 0.0180f, 0.016f, 0.42f, 0.22f, 1.18f),
      mk_sp(e_minora, 0.0030f, 0.0145f, 0.021f, 0.62f, 0.66f, 0.00f),
      mk_sp(e_minora, 0.0030f, 0.0145f, 0.021f, 0.62f, 0.66f, 1.18f),
      mk_sp(e_fren,   0.0032f, 0.0120f, 0.020f, 0.64f, 0.58f, 0.55f),
      mk_sp(e_fren * 1.45f, 0.0055f, 0.0100f, 0.015f, 0.28f, 0.18f, 0.55f),
      sp_vest, sp_vest,
  }};
  const float inv_u_conv = w0 / u_conv, max_defl2 = max_defl * max_defl;
  const float p_part_base = 0.48f * p_eff_pa, p_tang_base = tau_w_pa + 0.18f * p_eff_pa;
  const float p_flut_base = flut_scale * (1.00f * i_turb * p_eff_pa), rho_film_g = rho * 9.81f * 0.00045f;
  const float inv_v_jet = flow_active ? (1.0f / std::max(v_jet, 0.25f)) : 0.0f;
  const bool has_jet = flow_active && (n_jet_segs > 0u);
  const size_t na = active_verts_.size();

  // Hoist raw pointers so parallel leaf loops stay register-resident (zero `this` aliasing or libm calls).
  const uint32_t *act_v_ptr = active_verts_.data(), *clr_ptr = adj_offsets_.data();
  const std::array<float, 3> *p_base_ptr = p_base_.data(), *p_dir_ptr = disp_tmp_.data();
  const float *mob_ptr = fold_mobility_.data(), *area_ptr = area_m2_.data();
  const FsiSubRegion* sub_ptr = subregions_.data();
  std::array<float, 3> *d_live_ptr = disp_live_.data(), *d_mean_ptr = disp_mean_.data(), *v_live_ptr = vel_live_.data();
  float *shear_ptr = peak_shear_scratch_.data(), *force_ptr = peak_force_scratch_.data(), *mesh_pos = perineal_mesh.positions.data();
  uint8_t* moved_ptr = moved_flag_.data();
  const JetSegPrecomp* jseg_ptr = jet_segs.data();
  const SubPhys* lut_ptr = sub_lut.data();

  dispatch_parallel_range(
      cfg_.thread_count, 0u, na,
      [=](size_t ab, size_t ae) {
        for (size_t idx = ab; idx < ae; ++idx) {
          const uint32_t i = act_v_ptr[idx];
          const V3 pb = to_v3(p_base_ptr[i]);
          V3 d_cur = to_v3(d_live_ptr[idx]), v_cur = to_v3(v_live_ptr[idx]);
          const bool in_bb = has_jet && pb.x >= jet_bb_min.x && pb.x <= jet_bb_max.x &&
                             pb.y >= jet_bb_min.y && pb.y <= jet_bb_max.y && pb.z >= jet_bb_min.z && pb.z <= jet_bb_max.z;
          if (!in_bb && len2_3(d_cur) < 1.0e-12f && len2_3(v_cur) < 1.0e-10f) {
            shear_ptr[idx] = 0.0f; force_ptr[idx] = 0.0f; moved_ptr[i] = 0u; continue;
          }
          const SubPhys& sp = lut_ptr[static_cast<size_t>(sub_ptr[idx])];
          float w_jet = 0.0f, p_flut_amp = 0.0f, s_jet = 0.0f;
          V3 f_steady_pa{}, flut_axis{};
          if (in_bb) {
            V3 t_jet{}; float d2_perp = 1.0f;
            closest_point_on_jet_precomp(pb, jet_p0, jet_t0, jseg_ptr, n_jet_segs, t_jet, s_jet, d2_perp);
            if (d2_perp < sp.r_inf2 && s_jet > -0.018f && s_jet < 0.068f) {
              w_jet = fsmooth01((sp.r_inf2 - d2_perp) * sp.inv_r2_span) *
                      fsmooth01((s_jet + 0.018f) * 62.5f) * fsmooth01((0.068f - s_jet) * 22.727272f) * mob_ptr[idx];
              if (w_jet > 1.0e-3f) {
                const V3 part_dir = to_v3(p_dir_ptr[idx]);
                const float v_rel_fac = fclamp(1.0f - dot3(v_cur, t_jet) * inv_v_jet, 0.45f, 1.35f);
                const float rg_vr_w = sp.reg_gain * v_rel_fac * w_jet;
                const float p_n = p_part_base * rg_vr_w - coanda_suction_pa * 0.55f * w_jet;
                f_steady_pa = part_dir * p_n + t_jet * (p_tang_base * rg_vr_w);
                f_steady_pa.y -= rho_film_g * w_jet;
                p_flut_amp = p_flut_base * sp.flut_gain * w_jet;
                flut_axis = part_dir * 0.94f + t_jet * 0.26f;
                shear_ptr[idx] = tau_w_pa * w_jet;
                force_ptr[idx] = (p_part_base * rg_vr_w) * area_ptr[idx];
              } else { shear_ptr[idx] = 0.0f; force_ptr[idx] = 0.0f; }
            } else { shear_ptr[idx] = 0.0f; force_ptr[idx] = 0.0f; }
          } else { shear_ptr[idx] = 0.0f; force_ptr[idx] = 0.0f; }

          if (w_jet <= 1.0e-3f && len2_3(d_cur) < 1.0e-12f && len2_3(v_cur) < 1.0e-10f) { moved_ptr[i] = 0u; continue; }
          moved_ptr[i] = 1u;
          const float k_area = sp.k_area;
          const float inv_m_dt = sp.m0 + w_jet * (sp.m1 + w_jet * sp.m2);
          const float inv_damp = sp.d0 + w_jet * (sp.d1 + w_jet * sp.d2);
          if (p_flut_amp > 1.5f && f_dom_hz > 1.0f) {
            float sb3 = 0.0f, cb3 = 1.0f;
            fast_sincos(s_jet * inv_u_conv - sp.half_side_phase, sb3, cb3);
            const float sb1 = 2.0f * sb3 * cb3, cb1 = cb3 * cb3 - sb3 * sb3;
            const float sb2 = sb3 * (3.0f - 4.0f * sb3 * sb3), cb2 = cb3 * (4.0f * cb3 * cb3 - 3.0f);
            for (int sub = 0; sub < n_sub; ++sub) {
              const float wave = 0.58f * (s1t[sub] * cb1 - c1t[sub] * sb1) +
                                 0.28f * (s2t[sub] * cb2 - c2t[sub] * sb2) +
                                 0.14f * (s3t[sub] * cb3 - c3t[sub] * sb3);
              const V3 f_tot = f_steady_pa + flut_axis * (p_flut_amp * wave);
              v_cur = (v_cur + (f_tot - d_cur * k_area) * inv_m_dt) * inv_damp;
              d_cur = d_cur + v_cur * dt_sub;
            }
          } else {
            for (int sub = 0; sub < n_sub; ++sub) {
              v_cur = (v_cur + (f_steady_pa - d_cur * k_area) * inv_m_dt) * inv_damp;
              d_cur = d_cur + v_cur * dt_sub;
            }
          }
          clamp_vec3_len_leaf(v_cur, 1.2f, 1.44f);
          clamp_vec3_len_leaf(d_cur, max_defl, max_defl2);
          V3 p_out = pb + d_cur;
          const uint32_t cf = clr_ptr[idx];
          if (cf == 1u) {
            const float lx_l = dot3(p_out - mid_o, left_ax);
            if (lx_l < half_clr) { p_out = p_out + left_ax * (half_clr - lx_l); d_cur = p_out - pb; }
          } else if (cf == 2u) {
            const float lx_l = dot3(p_out - mid_o, left_ax);
            if (lx_l > -half_clr) { p_out = p_out + neg3(left_ax) * (lx_l + half_clr); d_cur = p_out - pb; }
          }
          d_live_ptr[idx] = to_a3(d_cur); v_live_ptr[idx] = to_a3(v_cur);
          const V3 dm = to_v3(d_mean_ptr[idx]); d_mean_ptr[idx] = to_a3(dm + (d_cur - dm) * lp_alpha);
          mesh_pos[i * 3u] = p_out.x; mesh_pos[i * 3u + 1u] = p_out.y; mesh_pos[i * 3u + 2u] = p_out.z;
        }
      },
      4096u);

  if (cfg_.recompute_normals) {
    if (ran_xpbd) {
      recompute_mesh_normals_deterministic(
          perineal_mesh, n_rest_, indices_, v2tri_offsets_, v2tri_list_, tri_normals_scratch_, cfg_.thread_count);
    } else {
      perineal_mesh.normals.resize(nv_ * 3u);
      const float* pos_ptr = perineal_mesh.positions.data();
      const uint32_t *tri_v = adj_neighbors_.data(), *act_t = active_tris_.data();
      std::array<float, 3>* tri_n = tri_normals_scratch_.data();
      dispatch_parallel_range(
          cfg_.thread_count, 0u, active_tris_.size(),
          [=](size_t tb, size_t te) {
            for (size_t k = tb; k < te; ++k) {
              const uint32_t a = tri_v[k * 3u], b = tri_v[k * 3u + 1u], c = tri_v[k * 3u + 2u];
              if ((moved_ptr[a] | moved_ptr[b] | moved_ptr[c]) == 0u) continue;
              const float ax = pos_ptr[a * 3u], ay = pos_ptr[a * 3u + 1u], az = pos_ptr[a * 3u + 2u];
              const float ex = pos_ptr[b * 3u] - ax, ey = pos_ptr[b * 3u + 1u] - ay, ez = pos_ptr[b * 3u + 2u] - az;
              const float fx = pos_ptr[c * 3u] - ax, fy = pos_ptr[c * 3u + 1u] - ay, fz = pos_ptr[c * 3u + 2u] - az;
              tri_n[act_t[k]] = {ey * fz - ez * fy, ez * fx - ex * fz, ex * fy - ey * fx};
            }
          },
          8192u);
      float* nrm_out = perineal_mesh.normals.data();
      const uint32_t *v2o = v2tri_offsets_.data(), *v2l = v2tri_list_.data();
      const std::array<float, 3>* nr_ptr = n_rest_.data();
      dispatch_parallel_range(
          cfg_.thread_count, 0u, na,
          [=](size_t vb, size_t ve) {
            for (size_t k = vb; k < ve; ++k) {
              const uint32_t i = act_v_ptr[k];
              if (moved_ptr[i] == 0u) continue;
              float ax = 0.0f, ay = 0.0f, az = 0.0f;
              for (uint32_t j = v2o[i]; j < v2o[i + 1u]; ++j) {
                const auto& tn = tri_n[v2l[j]]; ax += tn[0]; ay += tn[1]; az += tn[2];
              }
              const float l2 = ax * ax + ay * ay + az * az;
              if (l2 > 1.0e-14f) {
                float r = std::fabs(ax) + std::fabs(ay) + std::fabs(az);
                r = 0.5f * (r + l2 / r); r = 0.5f * (r + l2 / r); r = 0.5f * (r + l2 / r);
                const float inv = 1.0f / r;
                nrm_out[i * 3u] = ax * inv; nrm_out[i * 3u + 1u] = ay * inv; nrm_out[i * 3u + 2u] = az * inv;
              } else {
                nrm_out[i * 3u] = nr_ptr[i][0]; nrm_out[i * 3u + 1u] = nr_ptr[i][1]; nrm_out[i * 3u + 2u] = nr_ptr[i][2];
              }
            }
          },
          4096u);
    }
  }

  float peak_minora2 = 0.0f, peak_intro2 = 0.0f, peak_fren2 = 0.0f, max_shear = 0.0f;
  double sum_minora = 0.0, flut_minora_sq = 0.0, flut_intro_sq = 0.0, tot_force = 0.0;
  size_t cnt_minora = 0u, cnt_intro = 0u, non_fin = 0u;
  for (size_t idx = 0u; idx < na; ++idx) {
    const V3 d = to_v3(disp_live_[idx]);
    if (!is_fin3(d)) { ++non_fin; continue; }
    const float dm2 = len2_3(d), dac2 = len2_3(d - to_v3(disp_mean_[idx]));
    max_shear = std::max(max_shear, peak_shear_scratch_[idx]);
    tot_force += static_cast<double>(peak_force_scratch_[idx]);
    const auto sr = subregions_[idx];
    if (sr == FsiSubRegion::LabiaMinoraL || sr == FsiSubRegion::LabiaMinoraR) {
      peak_minora2 = std::max(peak_minora2, dm2);
      sum_minora += static_cast<double>(std::sqrt(dm2));
      flut_minora_sq += static_cast<double>(dac2); ++cnt_minora;
    } else if (sr == FsiSubRegion::VestibuleIntroitus || sr == FsiSubRegion::FourchettePerineal) {
      peak_intro2 = std::max(peak_intro2, dm2); flut_intro_sq += static_cast<double>(dac2); ++cnt_intro;
    } else if (sr == FsiSubRegion::ClitoralFrenulumHood) {
      peak_fren2 = std::max(peak_fren2, dm2);
    }
  }
  const float peak_minora = std::sqrt(peak_minora2), peak_intro = std::sqrt(peak_intro2), peak_fren = std::sqrt(peak_fren2);
  float live_ap_m = rest_aperture_m_, asym_m = 0.0f;
  if (!corridor_l_verts_.empty() && !corridor_r_verts_.empty()) {
    double ls = 0.0, rs = 0.0;
    for (uint32_t idx : corridor_l_verts_) {
      ls += static_cast<double>(dot3((to_v3(p_base_[active_verts_[idx]]) + to_v3(disp_live_[idx])) - mid_o, left_ax));
    }
    for (uint32_t idx : corridor_r_verts_) {
      rs += static_cast<double>(dot3((to_v3(p_base_[active_verts_[idx]]) + to_v3(disp_live_[idx])) - mid_o, left_ax));
    }
    const float lx_l = static_cast<float>(ls / static_cast<double>(corridor_l_verts_.size()));
    const float lx_r = static_cast<float>(rs / static_cast<double>(corridor_r_verts_.size()));
    live_ap_m = clampf(lx_l - lx_r, 0.0008f, 0.065f); asym_m = 0.5f * (lx_l + lx_r);
  }
  UrinaryPerinealFeedback fb{};
  fb.active = (cnt_minora > 0u);
  fb.rest_labial_aperture_mm = rest_aperture_m_ * 1000.0f;
  fb.live_labial_aperture_mm = live_ap_m * 1000.0f;
  fb.aperture_widening_mm = (live_ap_m - rest_aperture_m_) * 1000.0f;
  fb.labial_asymmetry_mm = asym_m * 1000.0f;
  const float ref_gap = 2.40f * d_jet;
  fb.occlusion_ratio_01 = clamp01((ref_gap - live_ap_m) / std::max(ref_gap, 0.002f));
  fb.stream_dispersion_deg = 1.2f + 12.5f * fb.occlusion_ratio_01;
  fb.coanda_attachment_gain_01 = clamp01(0.15f + 0.75f * fb.occlusion_ratio_01);
  fb.grazing_drag_factor_01 = clampf(1.0f - 0.16f * fb.occlusion_ratio_01, 0.80f, 1.0f);
  const float steer = clampf(-asym_m * 10.0f * (0.25f + 0.75f * fb.occlusion_ratio_01), -0.18f, 0.18f);
  fb.deflected_jet_direction = to_a3(safe_norm3(m_dir + left_ax * steer, m_dir));

  rep.executed = true; rep.vertex_count = nv_; rep.non_finite_vertices = non_fin;
  rep.flow_rate_ml_s = q_ml_s; rep.jet_speed_m_s = v_jet; rep.reynolds_number = re;
  rep.stagnation_pressure_kpa = q_dyn_pa * 0.001f; rep.peak_wall_shear_pa = max_shear;
  rep.coanda_suction_kpa = coanda_suction_pa * 0.001f; rep.total_hydrodynamic_force_n = static_cast<float>(tot_force);
  rep.peak_labia_minora_deflection_mm = peak_minora * 1000.0f;
  rep.mean_labia_minora_deflection_mm = (cnt_minora > 0u) ? static_cast<float>((sum_minora / static_cast<double>(cnt_minora)) * 1000.0) : 0.0f;
  rep.peak_introitus_vestibule_deflection_mm = peak_intro * 1000.0f;
  rep.peak_frenulum_deflection_mm = peak_fren * 1000.0f;
  rep.labia_flutter_rms_mm = (cnt_minora > 0u) ? static_cast<float>(std::sqrt(flut_minora_sq / static_cast<double>(cnt_minora)) * 1000.0) : 0.0f;
  rep.introitus_flutter_rms_mm = (cnt_intro > 0u) ? static_cast<float>(std::sqrt(flut_intro_sq / static_cast<double>(cnt_intro)) * 1000.0) : 0.0f;
  rep.dominant_flutter_hz = f_dom_hz; rep.feedback = fb;
  rep.step_wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return rep;
}

#else  // BS_EDITION_FULL == 0 (CENSORED zero-geometry no-op stubs)

bool UrinaryPerinealFsiCoupler::initialize(const bs::anatomy::ProceduralBoneMesh&, const std::vector<uint8_t>&, const UrinaryPerinealFsiConfig& cfg) { thread_count_ = cfg.thread_count; return false; }
void UrinaryPerinealFsiCoupler::reset(bs::anatomy::ProceduralBoneMesh&) {}
void UrinaryPerinealFsiCoupler::set_thread_count(uint32_t threads) noexcept { thread_count_ = threads; }
uint32_t UrinaryPerinealFsiCoupler::thread_count() const noexcept { return thread_count_; }
bool UrinaryPerinealFsiCoupler::is_initialized() const noexcept { return false; }
size_t UrinaryPerinealFsiCoupler::vertex_count() const noexcept { return 0u; }
UrinaryPerinealFsiReport UrinaryPerinealFsiCoupler::step(bs::anatomy::ProceduralBoneMesh&, UrinaryFlowEngine&, float, PerinealSoftTissueXpbdSolver*, const PerinealPhysicsParams*, uint32_t) { return {}; }
UrinaryPerinealFsiReport UrinaryPerinealFsiCoupler::step_with_jet_state(bs::anatomy::ProceduralBoneMesh&, const UrodynamicStepState&, const std::vector<UrinaryJetNode>&, const std::array<float, 3>&, const std::array<float, 3>&, float, PerinealSoftTissueXpbdSolver*, const PerinealPhysicsParams*) { return {}; }

#endif

// ============================================================================
// 3. Internal Hollow Organ Hydrostatic Mass & Wall Distension
// ============================================================================

OrganHydrostaticFsiSolver::EffectiveOrganProps OrganHydrostaticFsiSolver::resolve_props() const noexcept {
  EffectiveOrganProps p{};
  const float af = clamp01((clamp_adult_age(cfg_.age_years) - 45.0f) / 50.0f);
  switch (cfg_.kind) {
    case HollowOrganKind::UrinaryBladder: p = {50.0f, 550.0f, 1015.0f, 16000.0f, 3.4f, 0.0032f, 520.0f}; break;
    case HollowOrganKind::Stomach:        p = {110.0f, 1200.0f, 1030.0f, 18000.0f, 3.0f, 0.0040f, 640.0f}; break;
    case HollowOrganKind::Uterus:         p = {30.0f, 180.0f, 1045.0f, 45000.0f, 4.5f, 0.0080f, 880.0f}; break;
    case HollowOrganKind::Rectum:         p = {45.0f, 350.0f, 1050.0f, 22000.0f, 3.2f, 0.0030f, 720.0f}; break;
  }
  if (cfg_.rest_volume_ml > 1.0f) p.rest_vol_ml = cfg_.rest_volume_ml;
  else if (rest_mesh_volume_ml_ > 5.0f) p.rest_vol_ml = rest_mesh_volume_ml_;
  if (cfg_.capacity_volume_ml > 10.0f) p.cap_vol_ml = cfg_.capacity_volume_ml;
  p.cap_vol_ml = std::max(p.cap_vol_ml, p.rest_vol_ml * 1.5f);
  if (cfg_.fluid_density_kg_m3 > 100.0f) p.density_kg_m3 = cfg_.fluid_density_kg_m3;
  if (cfg_.wall_modulus_kpa > 1.0f) p.wall_e0_pa = cfg_.wall_modulus_kpa * 1000.0f;
  if (cfg_.fung_stiffening_beta > 0.1f) p.fung_beta = cfg_.fung_stiffening_beta;
  if (cfg_.wall_thickness_m > 0.0005f) p.wall_t0_m = cfg_.wall_thickness_m;
  if (cfg_.suspension_stiffness_n_m > 10.0f) p.k_susp_n_m = cfg_.suspension_stiffness_n_m;
  p.k_susp_n_m *= (1.0f - 0.22f * af); p.fung_beta *= (1.0f + 0.15f * af);
  return p;
}

bool OrganHydrostaticFsiSolver::initialize(const bs::anatomy::ProceduralBoneMesh& rest_organ_mesh, const HollowOrganFsiConfig& cfg) {
  initialized_ = false;
  nv_ = rest_organ_mesh.positions.size() / 3u; nt_ = rest_organ_mesh.indices.size() / 3u;
  if (nv_ < 4u || nt_ == 0u) return false;
  cfg_ = cfg; cfg_.age_years = clamp_adult_age(cfg_.age_years);
  build_deterministic_mesh_topology(rest_organ_mesh, p_rest_, n_rest_, nullptr, v2tri_offsets_, v2tri_list_, indices_, nullptr, nullptr, nullptr, nullptr);
  p_live_ = p_rest_;
  const double vol_m3 = compute_enclosed_volume_m3(rest_organ_mesh.positions, indices_);
  rest_mesh_volume_ml_ = static_cast<float>(vol_m3 * 1.0e6);
  rest_equiv_radius_m_ = static_cast<float>(std::cbrt(std::max(vol_m3, 1.0e-6) * 3.0 / (4.0 * kPi)));
  V3 c_sum{}; for (size_t i = 0u; i < nv_; ++i) c_sum = c_sum + to_v3(p_rest_[i]);
  const V3 ctr = c_sum * (1.0f / static_cast<float>(nv_)), g_hat = safe_norm3(to_v3(cfg_.gravity_m_s2), {0.0f, -1.0f, 0.0f});
  rest_centroid_ = to_a3(ctr);
  float max_gp = -std::numeric_limits<float>::max(); V3 inf_p = ctr;
  for (size_t i = 0u; i < nv_; ++i) { const float gp = dot3(to_v3(p_rest_[i]), g_hat); if (gp > max_gp) { max_gp = gp; inf_p = to_v3(p_rest_[i]); } }
  inferior_anchor_ = to_a3(inf_p);
  p_hydro_pa_.assign(nv_, 0.0f); hoop_stress_pa_.assign(nv_, 0.0f);
  tri_normals_scratch_.resize(nt_); last_report_ = {}; initialized_ = true; return true;
}

void OrganHydrostaticFsiSolver::reset(bs::anatomy::ProceduralBoneMesh& organ_mesh) {
  if (!initialized_) return;
  p_live_ = p_rest_; std::fill(p_hydro_pa_.begin(), p_hydro_pa_.end(), 0.0f);
  std::fill(hoop_stress_pa_.begin(), hoop_stress_pa_.end(), 0.0f); last_report_ = {};
  restore_mesh_from_rest(organ_mesh, p_rest_, n_rest_);
}

OrganHydrostaticFsiReport OrganHydrostaticFsiSolver::evaluate_internal(
    bs::anatomy::ProceduralBoneMesh& organ_mesh, float fluid_volume_ml,
    float external_lumen_pressure_pa, float blend_alpha) {
  const auto t0 = std::chrono::steady_clock::now();
  OrganHydrostaticFsiReport rep{}; rep.kind = cfg_.kind;
  if (!initialized_ || organ_mesh.positions.size() != nv_ * 3u) return rep;

  const EffectiveOrganProps pr = resolve_props();
  const float vol_ml = clampf(fluid_volume_ml, 0.0f, pr.cap_vol_ml * 1.25f);
  const float fill_01 = clamp01(vol_ml / pr.cap_vol_ml), fluid_mass_kg = pr.density_kg_m3 * (vol_ml * 1.0e-6f);
  const V3 grav = to_v3(cfg_.gravity_m_s2), g_hat = safe_norm3(grav, {0.0f, -1.0f, 0.0f}), up_hat = neg3(g_hat);
  const float g_mag = len3(grav), fluid_weight_n = fluid_mass_kg * g_mag;
  const float vol_ratio = (vol_ml > pr.rest_vol_ml) ? (vol_ml / std::max(pr.rest_vol_ml, 10.0f)) : 1.0f;
  const float lambda_vol = 1.0f + (std::cbrt(vol_ratio) - 1.0f) / (1.0f + 0.35f * std::max(0.0f, (vol_ml - pr.cap_vol_ml) / pr.cap_vol_ml));
  const float eps = std::max(0.0f, lambda_vol - 1.0f), eps_c = std::min(eps, 0.85f);
  const float fung_exp = std::exp(std::min(pr.fung_beta * eps_c * eps_c, 6.0f));
  const float e_tan_pa = pr.wall_e0_pa * (1.0f + 2.0f * pr.fung_beta * eps_c * eps_c) * fung_exp;
  const float sigma_fung_pa = pr.wall_e0_pa * eps * fung_exp;

  float p_lumen_pa = 0.0f;
  if (external_lumen_pressure_pa >= 0.0f) p_lumen_pa = external_lumen_pressure_pa;
  else if (vol_ml > 0.5f) {
    const float r_est = rest_equiv_radius_m_ * lambda_vol, t_est = pr.wall_t0_m / std::max(lambda_vol * lambda_vol, 0.5f);
    p_lumen_pa = 320.0f * clamp01(vol_ml / std::max(pr.rest_vol_ml, 25.0f)) +
                 0.18f * (2.0f * t_est / std::max(r_est, 0.010f)) * sigma_fung_pa;
  }

  float h_min_0 = std::numeric_limits<float>::max(), h_max_0 = -std::numeric_limits<float>::max();
  for (size_t i = 0u; i < nv_; ++i) {
    const float hi = dot3(to_v3(p_rest_[i]), up_hat); h_min_0 = std::min(h_min_0, hi); h_max_0 = std::max(h_max_0, hi);
  }
  const float h_span_0 = std::max(0.010f, h_max_0 - h_min_0), xi_fill = inverse_spherical_fill_height(fill_01);
  const float sag_base_m = (vol_ml > 0.5f) ? (fluid_weight_n / std::max(pr.k_susp_n_m, 25.0f)) : 0.0f;
  const V3 ctr_0 = to_v3(rest_centroid_); const float h_ctr_0 = dot3(ctr_0, up_hat);
  const float est_h_level = (h_min_0 - sag_base_m) + xi_fill * (h_span_0 * lambda_vol), alpha = clamp01(blend_alpha);

  dispatch_parallel_range(
      cfg_.thread_count, 0u, nv_,
      [&](size_t vb, size_t ve) {
        for (size_t i = vb; i < ve; ++i) {
          const V3 pr_i = to_v3(p_rest_[i]), rel = pr_i - ctr_0;
          const float h_i = dot3(pr_i, up_hat), zh = clamp01((h_i - h_min_0) / h_span_0);
          const V3 d_vol = rel * ((lambda_vol - 1.0f) * (0.88f + 0.24f * zh));
          const float h_est = h_i + dot3(d_vol, up_hat) - sag_base_m * (0.40f + 0.60f * (1.0f - zh));
          const float p_hyd = (vol_ml > 0.5f) ? (pr.density_kg_m3 * g_mag * std::max(0.0f, est_h_level - h_est)) : 0.0f;
          const float d_hyd = clampf((p_hyd * rest_equiv_radius_m_) / std::max(2.0f * pr.wall_t0_m * e_tan_pa, 200.0f) * 0.008f, 0.0f, 0.010f);
          const V3 p_tgt = pr_i + d_vol + safe_norm3(rel, to_v3(n_rest_[i])) * (d_hyd * (1.0f - 0.65f * zh)) +
                           g_hat * (sag_base_m * (0.35f + 0.65f * (1.0f - zh))) +
                           up_hat * ((lambda_vol - 1.0f) * rest_equiv_radius_m_ * 0.22f * zh);
          const V3 p_cur = to_v3(p_live_[i]), p_new = p_cur + (p_tgt - p_cur) * alpha;
          p_live_[i] = to_a3(p_new);
          organ_mesh.positions[i * 3u] = p_new.x; organ_mesh.positions[i * 3u + 1u] = p_new.y; organ_mesh.positions[i * 3u + 2u] = p_new.z;
        }
      },
      1024u);

  if (cfg_.recompute_normals) {
    recompute_mesh_normals_deterministic(
        organ_mesh, n_rest_, indices_, v2tri_offsets_, v2tri_list_, tri_normals_scratch_, cfg_.thread_count);
  }

  float h_min_def = std::numeric_limits<float>::max(), h_max_def = -std::numeric_limits<float>::max();
  float dome_exp_m = 0.0f, inf_sag_m = 0.0f, max_disp_m = 0.0f;
  size_t non_fin = 0u, inf_cnt = 0u; V3 inf_sum{};
  for (size_t i = 0u; i < nv_; ++i) {
    const V3 pl = to_v3(p_live_[i]), pr_i = to_v3(p_rest_[i]);
    if (!is_fin3(pl)) { ++non_fin; continue; }
    const float h_def = dot3(pl, up_hat), h_rst = dot3(pr_i, up_hat);
    h_min_def = std::min(h_min_def, h_def); h_max_def = std::max(h_max_def, h_def);
    max_disp_m = std::max(max_disp_m, len3(pl - pr_i));
    if (h_rst >= h_ctr_0 + 0.30f * h_span_0) dome_exp_m = std::max(dome_exp_m, h_def - h_rst);
    if (h_rst <= h_min_0 + 0.22f * h_span_0) { inf_sag_m = std::max(inf_sag_m, h_rst - h_def); inf_sum = inf_sum + pl; ++inf_cnt; }
  }
  if (inf_cnt > 0u) inferior_anchor_ = to_a3(inf_sum * (1.0f / static_cast<float>(inf_cnt)));

  const float h_level_def = (vol_ml > 0.5f) ? (h_min_def + xi_fill * std::max(0.005f, h_max_def - h_min_def)) : h_min_def;
  const float sub_depth_m = std::max(0.0f, h_level_def - h_min_def);
  const double def_vol_m3 = compute_enclosed_volume_m3(organ_mesh.positions, indices_);
  const float r_def = static_cast<float>(std::cbrt(std::max(def_vol_m3, 1.0e-6) * 3.0 / (4.0 * kPi)));
  const float t_def = pr.wall_t0_m / std::max(lambda_vol * lambda_vol, 0.5f);

  dispatch_parallel_range(
      cfg_.thread_count, 0u, nv_,
      [&](size_t vb, size_t ve) {
        for (size_t i = vb; i < ve; ++i) {
          const float p_tot = p_lumen_pa + ((vol_ml > 0.5f) ? (pr.density_kg_m3 * g_mag * std::max(0.0f, h_level_def - dot3(to_v3(p_live_[i]), up_hat))) : 0.0f);
          p_hydro_pa_[i] = p_tot;
          hoop_stress_pa_[i] = (p_tot * r_def) / std::max(2.0f * t_def, 1.0e-4f);
        }
      },
      2048u);

  float p_top = std::numeric_limits<float>::max(), p_bot = 0.0f, hoop_peak = 0.0f; double hoop_sum = 0.0;
  for (size_t i = 0u; i < nv_; ++i) {
    p_top = std::min(p_top, p_hydro_pa_[i]); p_bot = std::max(p_bot, p_hydro_pa_[i]);
    hoop_sum += static_cast<double>(hoop_stress_pa_[i]); hoop_peak = std::max(hoop_peak, hoop_stress_pa_[i]);
  }
  if (p_top > p_bot) p_top = p_bot;

  rep.valid = (non_fin == 0u); rep.vertex_count = nv_; rep.non_finite_vertices = non_fin;
  rep.fluid_volume_ml = vol_ml; rep.fluid_mass_kg = fluid_mass_kg; rep.fluid_weight_n = fluid_weight_n;
  rep.fill_fraction_01 = fill_01; rep.liquid_level_h_m = h_level_def; rep.submerged_depth_m = sub_depth_m;
  rep.lumen_basal_pressure_pa = p_lumen_pa; rep.top_pressure_pa = p_top; rep.bottom_pressure_pa = p_bot;
  rep.hydrostatic_delta_p_pa = p_bot - p_top; rep.theoretical_rho_g_dh_pa = pr.density_kg_m3 * g_mag * sub_depth_m;
  rep.dome_superior_expansion_mm = dome_exp_m * 1000.0f; rep.inferior_wall_sag_mm = inf_sag_m * 1000.0f;
  rep.max_wall_displacement_mm = max_disp_m * 1000.0f;
  rep.mean_hoop_stress_kpa = static_cast<float>((hoop_sum / static_cast<double>(nv_)) * 0.001);
  rep.peak_hoop_stress_kpa = hoop_peak * 0.001f;
  rep.rest_enclosed_volume_ml = rest_mesh_volume_ml_;
  rep.deformed_enclosed_volume_ml = static_cast<float>(def_vol_m3 * 1.0e6);
  rep.step_wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  last_report_ = rep; return rep;
}

OrganHydrostaticFsiReport OrganHydrostaticFsiSolver::solve_equilibrium(
    bs::anatomy::ProceduralBoneMesh& organ_mesh, float fluid_volume_ml, float external_lumen_pressure_pa) {
  return evaluate_internal(organ_mesh, fluid_volume_ml, external_lumen_pressure_pa, 1.0f);
}

OrganHydrostaticFsiReport OrganHydrostaticFsiSolver::step(
    bs::anatomy::ProceduralBoneMesh& organ_mesh, float fluid_volume_ml, float dt_s, float external_lumen_pressure_pa) {
  const float alpha = 1.0f - std::exp(-clampf(dt_s, 1.0e-4f, 0.50f) / clampf(cfg_.viscoelastic_tau_s, 0.01f, 2.0f));
  return evaluate_internal(organ_mesh, fluid_volume_ml, external_lumen_pressure_pa, alpha);
}

float OrganHydrostaticFsiSolver::apply_visceral_load_to_adjacent_tissue(
    bs::anatomy::ProceduralBoneMesh& adjacent_mesh, const bs::anatomy::ProceduralBoneMesh& adjacent_rest_mesh,
    float adjacent_modulus_kpa, float coupling_radius_m) const {
  if (!initialized_) return 0.0f;
  const size_t nva = adjacent_rest_mesh.positions.size() / 3u;
  if (nva == 0u || adjacent_mesh.positions.size() != nva * 3u) return 0.0f;
  const float f_weight = std::max(0.0f, last_report_.fluid_weight_n), e_pa = clampf(adjacent_modulus_kpa, 6.0f, 150.0f) * 1000.0f;
  const float a_c = clampf(coupling_radius_m, 0.015f, 0.150f);
  const V3 g_hat = safe_norm3(to_v3(cfg_.gravity_m_s2), {0.0f, -1.0f, 0.0f}), anchor = to_v3(inferior_anchor_);
  constexpr float kNu = 0.48f, kOneMinusNu2 = 1.0f - kNu * kNu;
  std::vector<float> sag_v(nva, 0.0f);
  dispatch_parallel_range(cfg_.thread_count, 0u, nva, [&](size_t vb, size_t ve) {
    for (size_t i = vb; i < ve; ++i) {
      const V3 pr{adjacent_rest_mesh.positions[i * 3u], adjacent_rest_mesh.positions[i * 3u + 1u], adjacent_rest_mesh.positions[i * 3u + 2u]};
      const float u_sag = (f_weight > 1.0e-5f) ? clampf(boussinesq_kernel_m_per_n(len3(pr - anchor), a_c, kOneMinusNu2, e_pa, false, kNu) * f_weight, 0.0f, 0.018f) : 0.0f;
      sag_v[i] = u_sag;
      const V3 pd = pr + g_hat * u_sag;
      adjacent_mesh.positions[i * 3u] = pd.x; adjacent_mesh.positions[i * 3u + 1u] = pd.y; adjacent_mesh.positions[i * 3u + 2u] = pd.z;
    }
  }, 2048u);
  float max_sag = 0.0f;
  for (float s : sag_v) max_sag = std::max(max_sag, s);
  return max_sag * 1000.0f;
}

// ============================================================================
// 4. Unified Two-Way Fluid-Structure Interaction Coordinator
// ============================================================================

void TwoWayFluidTissueFsi::set_thread_count(uint32_t threads) noexcept {
  thread_count_ = threads; skin_solver_.set_thread_count(threads);
  perineal_coupler_.set_thread_count(threads); organ_solver_.set_thread_count(threads);
}

TwoWayFsiTickReport TwoWayFluidTissueFsi::step_urinary_voiding_fsi(
    UrinaryFlowEngine& urinary_engine, float dt_s, bs::anatomy::ProceduralBoneMesh* bladder_mesh,
    bs::anatomy::ProceduralBoneMesh* perineal_mesh, PerinealSoftTissueXpbdSolver* perineal_xpbd,
    const PerinealPhysicsParams* perineal_xpbd_params, bs::anatomy::ProceduralBoneMesh* skin_mesh,
    const SkinTissueComplianceParams* skin_params, uint32_t skin_surface_id) {
  const auto t0 = std::chrono::steady_clock::now();
  TwoWayFsiTickReport out{}; const UrodynamicStepState& st = urinary_engine.state();
  if (bladder_mesh != nullptr && organ_solver_.is_initialized()) {
    out.organ_report = organ_solver_.step(*bladder_mesh, st.bladder_volume_ml, dt_s, std::max(0.0f, st.p_ves_cmh2o) * 98.0665f);
  }
  if (perineal_mesh != nullptr && perineal_coupler_.is_initialized()) {
    out.perineal_report = perineal_coupler_.step(*perineal_mesh, urinary_engine, dt_s, perineal_xpbd, perineal_xpbd_params, skin_surface_id);
  }
  if (skin_mesh != nullptr && skin_solver_.is_initialized()) {
    SkinTissueComplianceParams sp = (skin_params != nullptr) ? *skin_params : SkinTissueComplianceParams{};
    if (sp.thread_count == 0u) sp.thread_count = thread_count_;
    out.skin_report = skin_solver_.step(*skin_mesh, sp, &urinary_engine.solver(), skin_surface_id, dt_s);
  }
  out.total_wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return out;
}

}  // namespace bs::physics
