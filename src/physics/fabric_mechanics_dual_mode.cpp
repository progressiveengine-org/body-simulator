// SPDX-License-Identifier: AGPL-3.0-only
#include "physics/fabric_mechanics_dual_mode.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <unordered_map>

#include "core/parallel_for.h"

namespace bs::physics {

namespace {

constexpr float kPi = 3.14159265358979323846f;

[[nodiscard]] inline float clampf(float v, float lo, float hi) noexcept { return std::clamp(v, lo, hi); }
[[nodiscard]] inline bool is_finite3(const V3& v) noexcept {
  return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}
[[nodiscard]] inline V3 load_v3(const std::vector<float>& buf, size_t idx) noexcept {
  const size_t o = idx * 3u;
  return {buf[o], buf[o + 1u], buf[o + 2u]};
}
[[nodiscard]] inline uint64_t make_edge_key(uint32_t a, uint32_t b) noexcept {
  return (static_cast<uint64_t>(std::min(a, b)) << 32) | static_cast<uint64_t>(std::max(a, b));
}

/// Exact closest point on triangle (a, b, c) with barycentric weights (Ericson Voronoi regions).
inline V3 closest_point_on_triangle(
    const V3& p, const V3& a, const V3& b, const V3& c,
    float& w0, float& w1, float& w2) noexcept {
  const V3 ab = b - a, ac = c - a, ap = p - a;
  const float d1 = dot3(ab, ap), d2 = dot3(ac, ap);
  if (d1 <= 0.0f && d2 <= 0.0f) { w0 = 1.0f; w1 = 0.0f; w2 = 0.0f; return a; }
  const V3 bp = p - b;
  const float d3 = dot3(ab, bp), d4 = dot3(ac, bp);
  if (d3 >= 0.0f && d4 <= d3) { w0 = 0.0f; w1 = 1.0f; w2 = 0.0f; return b; }
  const float vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
    const float v = (std::fabs(d1 - d3) > 1.0e-12f) ? (d1 / (d1 - d3)) : 0.0f;
    w0 = 1.0f - v; w1 = v; w2 = 0.0f;
    return a + ab * v;
  }
  const V3 cp = p - c;
  const float d5 = dot3(ab, cp), d6 = dot3(ac, cp);
  if (d6 >= 0.0f && d5 <= d6) { w0 = 0.0f; w1 = 0.0f; w2 = 1.0f; return c; }
  const float vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
    const float w = (std::fabs(d2 - d6) > 1.0e-12f) ? (d2 / (d2 - d6)) : 0.0f;
    w0 = 1.0f - w; w1 = 0.0f; w2 = w;
    return a + ac * w;
  }
  const float va = d3 * d6 - d5 * d4;
  if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
    const float den = (d4 - d3) + (d5 - d6);
    const float w = (std::fabs(den) > 1.0e-12f) ? ((d4 - d3) / den) : 0.0f;
    w0 = 0.0f; w1 = 1.0f - w; w2 = w;
    return b + (c - b) * w;
  }
  const float den = va + vb + vc;
  if (std::fabs(den) <= 1.0e-12f) { w0 = w1 = w2 = 1.0f / 3.0f; return (a + b + c) * (1.0f / 3.0f); }
  const float inv_d = 1.0f / den;
  const float v = vb * inv_d, w = vc * inv_d;
  w0 = 1.0f - v - w; w1 = v; w2 = w;
  return a + ab * v + ac * w;
}

/// C1-smooth Hencky logarithmic stretch with linear floor continuation below 0.25.
inline float safe_hencky_strain(float lam, float& out_d_eta_d_lam) noexcept {
  constexpr float kFloor = 0.25f;
  if (lam >= kFloor) { out_d_eta_d_lam = 1.0f / lam; return std::log(lam); }
  out_d_eta_d_lam = 1.0f / kFloor;
  return std::log(kFloor) + (lam - kFloor) / kFloor;
}

/// Fast C1 Holzapfel-Ogden / polynomial J-curve yarn-jamming stress & tangent.
inline void eval_j_curve_axial(
    float lam, float k_axis, float lock_strain, float power, float gain,
    float& out_stress, float& out_tangent) noexcept {
  const float e = lam - 1.0f;
  if (e <= 0.0f || lock_strain <= 1.0e-4f || gain <= 0.0f) {
    out_stress = 0.0f; out_tangent = 0.0f; return;
  }
  const float p = clampf(power, 1.5f, 6.0f);
  const float r = e / lock_strain;
  constexpr float kRatioCap = 1.65f;
  const float r_eval = std::min(r, kRatioCap);
  float rp_m1 = 0.0f;
  if (std::fabs(p - 4.0f) < 1.0e-4f) {
    rp_m1 = r_eval * r_eval * r_eval;
  } else if (std::fabs(p - 3.5f) < 1.0e-4f) {
    rp_m1 = r_eval * r_eval * std::sqrt(r_eval);
  } else if (std::fabs(p - 3.0f) < 1.0e-4f) {
    rp_m1 = r_eval * r_eval;
  } else {
    rp_m1 = std::pow(r_eval, p - 1.0f);
  }
  const float t_eval = k_axis * gain * p * rp_m1;
  out_stress = k_axis * lock_strain * gain * (rp_m1 * r_eval) +
               ((r > kRatioCap) ? (t_eval * (e - kRatioCap * lock_strain)) : 0.0f);
  out_tangent = t_eval;
}

/// Calibrated post-buckling retention, bias-shear buckling/locking & viscoelastic hysteresis profile.
struct FabricHysteresisProfile {
  float comp_retention = 0.35f;    // Post-buckled compressive tangent retention [0.15..0.65]
  float shear_lock_cos = 0.68f;    // |cos(shear)| yarn-crossing trellising jam onset
  float shear_buckle_cos = 0.28f;  // |cos(shear)| diagonal bias-shear buckling onset
  float bend_bias_soft = 0.14f;    // Fractional bending compliance softness on 45-deg bias
  float bend_hyst_rad = 0.020f;    // Kawabata KES-FB2 frictional bending hysteresis angle (rad)
  float bend_rayleigh_s = 0.0014f; // Kelvin-Voigt viscoelastic bending rate damping (s)
  float tensile_hyst_01 = 0.08f;   // Cyclic unloading hysteresis energy dissipation [0..0.25]
};

[[nodiscard]] inline FabricHysteresisProfile eval_fabric_hysteresis_profile(
    AnisotropicFabricPreset preset) noexcept {
  switch (preset) {
    case AnisotropicFabricPreset::ElastaneSwimsuit:
      return {0.38f, 0.72f, 0.34f, 0.08f, 0.008f, 0.0010f, 0.03f};
    case AnisotropicFabricPreset::GymnasticsLeotard:
      return {0.40f, 0.70f, 0.32f, 0.08f, 0.010f, 0.0011f, 0.04f};
    case AnisotropicFabricPreset::CottonJersey:
      return {0.30f, 0.65f, 0.25f, 0.14f, 0.024f, 0.0018f, 0.11f};
    case AnisotropicFabricPreset::LinenWoven:
      return {0.26f, 0.48f, 0.18f, 0.22f, 0.052f, 0.0016f, 0.16f};
    case AnisotropicFabricPreset::DenimTwill:
      return {0.46f, 0.50f, 0.21f, 0.20f, 0.072f, 0.0024f, 0.20f};
    case AnisotropicFabricPreset::SilkSatin:
      return {0.18f, 0.52f, 0.17f, 0.24f, 0.016f, 0.0009f, 0.07f};
    case AnisotropicFabricPreset::TerryTowel:  // Thick plush / quilted duvet loft mechanics
      return {0.62f, 0.58f, 0.28f, 0.12f, 0.044f, 0.0032f, 0.16f};
  }
  return {0.38f, 0.72f, 0.34f, 0.08f, 0.008f, 0.0010f, 0.03f};
}

/// Smooth C1 tension-field post-buckling membrane relaxation (active strictly under net compression).
inline void apply_compressive_buckling_relaxation(
    float lam, float threshold, float retention, float& io_stress, float& io_tangent) noexcept {
  if (io_stress >= 0.0f) return;
  const float e_comp = 1.0f - lam;
  if (e_comp <= threshold) return;
  const float span = std::max(0.015f, threshold * 3.0f);
  const float t = clampf((e_comp - threshold) / span, 0.0f, 1.0f);
  const float sm = t * t * (3.0f - 2.0f * t);
  const float scale = 1.0f - (1.0f - retention) * sm;
  io_stress *= scale;
  io_tangent *= std::max(retention, scale);
}

inline void compute_orthotropic_c(
    const AnisotropicFabricSpec& spec, float& c11, float& c22, float& c12) noexcept {
  const float kw = std::max(1.0f, spec.k_warp_n_m), kf = std::max(1.0f, spec.k_weft_n_m);
  const float nu_uv = clampf(spec.poisson_nu, 0.0f, 0.48f);
  const float nu_vu = clampf(nu_uv * (kf / kw), 0.0f, 0.48f);
  const float denom = std::max(0.15f, 1.0f - nu_uv * nu_vu);
  c11 = kw / denom; c22 = kf / denom;
  c12 = std::min(nu_uv * kf, nu_vu * kw) / denom;
}

/// Analytical Cerda-Mahadevan buckling wavelength (m) and arc-length amplitude (m).
inline void eval_buckling_wavelength_and_amp(
    float bend_rigidity_n_m, float char_len_m, float sigma_eff_n_m,
    float eps2_comp, float threshold, float& out_lambda_m, float& out_amp_m) noexcept {
  const float excess = (eps2_comp * -1.0f) - threshold;
  if (excess <= 0.0f) { out_lambda_m = 0.0f; out_amp_m = 0.0f; return; }
  const float b_eff = std::max(1.0e-7f, bend_rigidity_n_m);
  const float l_eff = clampf(char_len_m, 0.08f, 0.60f);
  const float sig = std::max(4.0f, sigma_eff_n_m);
  const float raw_lam = 2.0f * kPi * std::sqrt(std::sqrt((b_eff * l_eff * l_eff) / sig));
  out_lambda_m = clampf(raw_lam, 0.018f, 0.068f);
  out_amp_m = clampf((out_lambda_m / kPi) * std::sqrt(excess), 0.0f, 0.0085f);
}

// Adaptive parallel_for thresholds prevent futex contention on small test/patch meshes
// while scaling deterministically across all cores on high-resolution studio garments.
constexpr size_t kParVertChunk = 1536u;
constexpr size_t kParElemChunk = 2560u;
constexpr size_t kParContactChunk = 1024u;

inline float chebyshev_weight(uint32_t iter, float rho2, float prev_w) noexcept {
  if (iter == 0u) return 1.0f;
  if (iter == 1u) return clampf(2.0f / std::max(0.25f, 2.0f - rho2), 1.0f, 1.85f);
  return clampf(4.0f / std::max(0.25f, 4.0f - rho2 * prev_w), 1.0f, 1.85f);
}

}  // namespace

// ============================================================================
// 1. Material Preset Catalog & Solver Mode Profiles
// ============================================================================

AnisotropicFabricSpec make_anisotropic_fabric_spec(AnisotropicFabricPreset preset) noexcept {
  auto row = [](AnisotropicFabricPreset p, float mass, float thick, float kw, float kf,
                float ks, float nu, float lock_e, float jpow, float jgain, float bend,
                float mu, float pret, float wmass, float wsoft, float bthr, float beta) {
    AnisotropicFabricSpec s{};
    s.preset = p; s.areal_mass_kg_m2 = mass; s.thickness_m = thick;
    s.k_warp_n_m = kw; s.k_weft_n_m = kf; s.k_shear_n_m = ks; s.poisson_nu = nu;
    s.j_curve_lock_strain = lock_e; s.j_curve_power = jpow; s.j_curve_gain = jgain;
    s.bending_rigidity_n_m = bend; s.friction_skin_mu = mu; s.pre_tension_strain_01 = pret;
    s.wet_mass_multiplier = wmass; s.wet_bend_softening_01 = wsoft;
    s.buckling_strain_threshold = bthr; s.rayleigh_damping_s = beta;
    return s;
  };
  switch (preset) {
    case AnisotropicFabricPreset::ElastaneSwimsuit:
      return row(preset, 0.210f, 0.00055f, 280.0f, 240.0f, 56.0f, 0.42f, 0.85f, 4.0f, 2.8f, 1.8e-5f, 0.62f, 0.10f, 2.35f, 0.32f, 0.012f, 0.0016f);
    case AnisotropicFabricPreset::GymnasticsLeotard:
      return row(preset, 0.235f, 0.00060f, 340.0f, 290.0f, 68.0f, 0.40f, 0.80f, 4.2f, 3.1f, 2.4e-5f, 0.65f, 0.12f, 2.25f, 0.28f, 0.012f, 0.0018f);
    case AnisotropicFabricPreset::CottonJersey:
      return row(preset, 0.175f, 0.00075f, 650.0f, 420.0f, 120.0f, 0.34f, 0.38f, 3.5f, 2.5f, 4.2e-5f, 0.55f, 0.02f, 3.10f, 0.42f, 0.010f, 0.0020f);
    case AnisotropicFabricPreset::LinenWoven:
      return row(preset, 0.195f, 0.00065f, 7500.0f, 6200.0f, 130.0f, 0.22f, 0.035f, 4.0f, 2.6f, 1.6e-4f, 0.48f, 0.00f, 2.85f, 0.35f, 0.008f, 0.0014f);
    case AnisotropicFabricPreset::DenimTwill:
      return row(preset, 0.410f, 0.00145f, 8500.0f, 6800.0f, 420.0f, 0.25f, 0.060f, 3.8f, 2.8f, 6.5e-4f, 0.60f, 0.00f, 2.60f, 0.25f, 0.010f, 0.0022f);
    case AnisotropicFabricPreset::SilkSatin:
      return row(preset, 0.085f, 0.00025f, 4200.0f, 3600.0f, 90.0f, 0.28f, 0.080f, 3.5f, 2.4f, 4.5e-6f, 0.24f, 0.00f, 2.40f, 0.48f, 0.006f, 0.0012f);
    case AnisotropicFabricPreset::TerryTowel:
      return row(preset, 0.480f, 0.00320f, 1800.0f, 1450.0f, 260.0f, 0.26f, 0.140f, 3.2f, 2.2f, 1.1e-3f, 0.72f, 0.00f, 4.40f, 0.22f, 0.015f, 0.0028f);
  }
  return row(AnisotropicFabricPreset::ElastaneSwimsuit, 0.210f, 0.00055f, 280.0f, 240.0f, 56.0f, 0.42f, 0.85f, 4.0f, 2.8f, 1.8e-5f, 0.62f, 0.10f, 2.35f, 0.32f, 0.012f, 0.0016f);
}

AnisotropicFabricSpec make_anisotropic_fabric_spec_from_material(anatomy::BoneMaterialKind mat) noexcept {
  using anatomy::BoneMaterialKind;
  switch (mat) {
    case BoneMaterialKind::ModestyGarment: return make_anisotropic_fabric_spec(AnisotropicFabricPreset::ElastaneSwimsuit);
    case BoneMaterialKind::ClothLayer2Trousers: return make_anisotropic_fabric_spec(AnisotropicFabricPreset::DenimTwill);
    case BoneMaterialKind::ClothLayer0Heavy: return make_anisotropic_fabric_spec(AnisotropicFabricPreset::TerryTowel);
    case BoneMaterialKind::ClothLayer1Shirt: return make_anisotropic_fabric_spec(AnisotropicFabricPreset::LinenWoven);
    case BoneMaterialKind::ClothLayer3Accent: return make_anisotropic_fabric_spec(AnisotropicFabricPreset::SilkSatin);
    default: return make_anisotropic_fabric_spec(AnisotropicFabricPreset::CottonJersey);
  }
}

const char* fabric_preset_name(AnisotropicFabricPreset preset) noexcept {
  switch (preset) {
    case AnisotropicFabricPreset::ElastaneSwimsuit: return "ElastaneSwimsuit";
    case AnisotropicFabricPreset::GymnasticsLeotard: return "GymnasticsLeotard";
    case AnisotropicFabricPreset::CottonJersey: return "CottonJersey";
    case AnisotropicFabricPreset::LinenWoven: return "LinenWoven";
    case AnisotropicFabricPreset::DenimTwill: return "DenimTwill";
    case AnisotropicFabricPreset::SilkSatin: return "SilkSatin";
    case AnisotropicFabricPreset::TerryTowel: return "TerryTowel";
  }
  return "UnknownFabric";
}

const char* fidelity_mode_name(SimulationFidelityMode mode) noexcept {
  return (mode == SimulationFidelityMode::RealtimeApprox) ? "RealtimeApprox" : "OfflineExact";
}

FabricSolverConfig make_fabric_solver_config(SimulationFidelityMode mode) noexcept {
  FabricSolverConfig cfg{};
  if (mode == SimulationFidelityMode::RealtimeApprox) {
    cfg.substeps = 3u; cfg.constraint_iters = 5u; cfg.jacobi_relaxation = 0.78f;
    cfg.chebyshev_rho = 0.86f; cfg.air_drag_inv_s = 14.0f; cfg.contact_clearance_scale = 1.05f;
    cfg.buckling_seed_mm = 0.0f; cfg.static_friction_ratio = 1.25f;
    cfg.enable_chebyshev = true; cfg.enable_koiter_bending = false;
    cfg.enable_analytical_wrinkle_synthesis = true; cfg.apply_analytical_wrinkle_normals = true;
  } else {
    cfg.substeps = 24u; cfg.constraint_iters = 5u; cfg.jacobi_relaxation = 0.72f;
    cfg.chebyshev_rho = 0.88f; cfg.air_drag_inv_s = 2.4f; cfg.contact_clearance_scale = 1.05f;
    cfg.buckling_seed_mm = 0.22f; cfg.static_friction_ratio = 1.35f;
    cfg.enable_chebyshev = true; cfg.enable_koiter_bending = true;
    cfg.enable_analytical_wrinkle_synthesis = false; cfg.apply_analytical_wrinkle_normals = false;
  }
  return cfg;
}

// ============================================================================
// 2. Fast CSR 3D Spatial-Hash Body Contact Grid
// ============================================================================

void FabricMechanicsSolver::BodyContactGrid::build(const anatomy::ProceduralBoneMesh& body_mesh) {
  tris.clear(); cell_offsets.clear(); cell_tris.clear(); nx = ny = nz = 0;
  const size_t nv = body_mesh.positions.size() / 3u, nt = body_mesh.indices.size() / 3u;
  if (nv == 0u || nt == 0u) return;

  std::vector<V3> v_nrm(nv, V3{0.0f, 0.0f, 0.0f});
  const bool has_src_nrm = (body_mesh.normals.size() == nv * 3u);
  if (has_src_nrm) {
    for (size_t i = 0u; i < nv; ++i) v_nrm[i] = norm3(load_v3(body_mesh.normals, i));
  } else {
    for (size_t t = 0u; t < nt; ++t) {
      const uint32_t i0 = body_mesh.indices[t * 3u], i1 = body_mesh.indices[t * 3u + 1u], i2 = body_mesh.indices[t * 3u + 2u];
      if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
      const V3 fn = cross3(load_v3(body_mesh.positions, i1) - load_v3(body_mesh.positions, i0),
                           load_v3(body_mesh.positions, i2) - load_v3(body_mesh.positions, i0));
      v_nrm[i0] = v_nrm[i0] + fn; v_nrm[i1] = v_nrm[i1] + fn; v_nrm[i2] = v_nrm[i2] + fn;
    }
    for (size_t i = 0u; i < nv; ++i) v_nrm[i] = norm3(v_nrm[i]);
  }

  auto make_collider_tri = [&](size_t t, BodyColliderTri& tri) noexcept -> bool {
    const uint32_t i0 = body_mesh.indices[t * 3u], i1 = body_mesh.indices[t * 3u + 1u], i2 = body_mesh.indices[t * 3u + 2u];
    if (i0 >= nv || i1 >= nv || i2 >= nv) return false;
    tri.a = load_v3(body_mesh.positions, i0);
    tri.b = load_v3(body_mesh.positions, i1);
    tri.c = load_v3(body_mesh.positions, i2);
    const V3 raw_n = cross3(tri.b - tri.a, tri.c - tri.a);
    const float raw_l = len3(raw_n);
    if (raw_l < 1.0e-10f) return false;
    tri.n = raw_n * (1.0f / raw_l);
    tri.na = v_nrm[i0]; tri.nb = v_nrm[i1]; tri.nc = v_nrm[i2];
    if (has_src_nrm && dot3(tri.n, tri.na + tri.nb + tri.nc) < 0.0f) tri.n = neg3(tri.n);
    tri.ctr = (tri.a + tri.b + tri.c) * (1.0f / 3.0f);
    tri.r = std::sqrt(std::max(0.0f, std::max({len2_3(tri.a - tri.ctr), len2_3(tri.b - tri.ctr), len2_3(tri.c - tri.ctr)})));
    return true;
  };
  tris.reserve(nt);
  bmin = V3{1.0e9f, 1.0e9f, 1.0e9f}; bmax = V3{-1.0e9f, -1.0e9f, -1.0e9f};
  auto push_tri = [&](const BodyColliderTri& tri) {
    tris.push_back(tri);
    for (const V3& pt : {tri.a, tri.b, tri.c}) {
      bmin.x = std::min(bmin.x, pt.x); bmin.y = std::min(bmin.y, pt.y); bmin.z = std::min(bmin.z, pt.z);
      bmax.x = std::max(bmax.x, pt.x); bmax.y = std::max(bmax.y, pt.y); bmax.z = std::max(bmax.z, pt.z);
    }
  };
  if (nt >= kParElemChunk) {
    std::vector<BodyColliderTri> cand(nt);
    std::vector<uint8_t> valid(nt, 0u);
    bs::parallel_for_range(0u, nt, [&](size_t b, size_t e) {
      for (size_t t = b; t < e; ++t) valid[t] = make_collider_tri(t, cand[t]) ? 1u : 0u;
    }, kParElemChunk);
    for (size_t t = 0u; t < nt; ++t) if (valid[t] != 0u) push_tri(cand[t]);
  } else {
    BodyColliderTri tri{};
    for (size_t t = 0u; t < nt; ++t) if (make_collider_tri(t, tri)) push_tri(tri);
  }
  if (tris.empty()) return;

  margin = 0.0035f;
  bmin = bmin - V3{margin, margin, margin}; bmax = bmax + V3{margin, margin, margin};
  const V3 ext = bmax - bmin;
  cell_size = std::max(0.012f, std::max({ext.x, ext.y, ext.z, 0.05f}) / 42.0f);
  inv_cell = 1.0f / cell_size;
  nx = std::clamp(static_cast<int>(std::ceil(ext.x * inv_cell)), 1, 48);
  ny = std::clamp(static_cast<int>(std::ceil(ext.y * inv_cell)), 1, 48);
  nz = std::clamp(static_cast<int>(std::ceil(ext.z * inv_cell)), 1, 48);
  const size_t num_cells = static_cast<size_t>(nx) * static_cast<size_t>(ny) * static_cast<size_t>(nz);
  cell_offsets.assign(num_cells + 1u, 0u);

  auto visit_tri_cells = [&](const BodyColliderTri& tri, auto&& fn) {
    const int x0 = std::clamp(static_cast<int>(std::floor((std::min({tri.a.x, tri.b.x, tri.c.x}) - margin - bmin.x) * inv_cell)), 0, nx - 1);
    const int x1 = std::clamp(static_cast<int>(std::floor((std::max({tri.a.x, tri.b.x, tri.c.x}) + margin - bmin.x) * inv_cell)), 0, nx - 1);
    const int y0 = std::clamp(static_cast<int>(std::floor((std::min({tri.a.y, tri.b.y, tri.c.y}) - margin - bmin.y) * inv_cell)), 0, ny - 1);
    const int y1 = std::clamp(static_cast<int>(std::floor((std::max({tri.a.y, tri.b.y, tri.c.y}) + margin - bmin.y) * inv_cell)), 0, ny - 1);
    const int z0 = std::clamp(static_cast<int>(std::floor((std::min({tri.a.z, tri.b.z, tri.c.z}) - margin - bmin.z) * inv_cell)), 0, nz - 1);
    const int z1 = std::clamp(static_cast<int>(std::floor((std::max({tri.a.z, tri.b.z, tri.c.z}) + margin - bmin.z) * inv_cell)), 0, nz - 1);
    for (int iz = z0; iz <= z1; ++iz)
      for (int iy = y0; iy <= y1; ++iy) {
        const size_t base = (static_cast<size_t>(iz) * static_cast<size_t>(ny) + static_cast<size_t>(iy)) * static_cast<size_t>(nx);
        for (int ix = x0; ix <= x1; ++ix) fn(base + static_cast<size_t>(ix));
      }
  };
  for (const BodyColliderTri& tri : tris) visit_tri_cells(tri, [&](size_t ci) { cell_offsets[ci + 1u] += 1u; });
  for (size_t c = 1u; c <= num_cells; ++c) cell_offsets[c] += cell_offsets[c - 1u];
  cell_tris.assign(cell_offsets[num_cells], 0u);
  std::vector<uint32_t> write_ptr = cell_offsets;
  for (size_t ti = 0u; ti < tris.size(); ++ti) {
    visit_tri_cells(tris[ti], [&](size_t ci) { cell_tris[write_ptr[ci]++] = static_cast<uint32_t>(ti); });
  }
}

bool FabricMechanicsSolver::BodyContactGrid::query_closest(
    const V3& p, V3& out_q, V3& out_n, float& out_signed_dist) const noexcept {
  if (tris.empty() || nx <= 0 || ny <= 0 || nz <= 0) return false;
  const int ix = std::clamp(static_cast<int>(std::floor((p.x - bmin.x) * inv_cell)), 0, nx - 1);
  const int iy = std::clamp(static_cast<int>(std::floor((p.y - bmin.y) * inv_cell)), 0, ny - 1);
  const int iz = std::clamp(static_cast<int>(std::floor((p.z - bmin.z) * inv_cell)), 0, nz - 1);
  const size_t ci = (static_cast<size_t>(iz) * static_cast<size_t>(ny) + static_cast<size_t>(iy)) *
                        static_cast<size_t>(nx) + static_cast<size_t>(ix);

  float best_d2 = std::numeric_limits<float>::max(), best_d = 1.0e9f, best_sd = 0.0f;
  V3 best_q{}, best_n{0.0f, 1.0f, 0.0f};
  bool found = false;

  auto test_tri = [&](const BodyColliderTri& tri) noexcept {
    if (found) {
      const float bound = best_d + tri.r;
      if (len2_3(p - tri.ctr) > bound * bound) return;
    }
    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f;
    const V3 q = closest_point_on_triangle(p, tri.a, tri.b, tri.c, w0, w1, w2);
    const V3 diff = p - q;
    const float d2 = len2_3(diff);
    if (found && d2 > best_d2 + 1.0e-11f) return;
    const bool interior = (w0 > 1.0e-4f && w1 > 1.0e-4f && w2 > 1.0e-4f);
    const V3 n_ps = interior ? tri.n : norm3(tri.na * w0 + tri.nb * w1 + tri.nc * w2);
    const float sd = dot3(diff, n_ps);
    if (!found || d2 < best_d2 - 1.0e-11f || sd > best_sd) {
      best_d2 = d2; best_d = std::sqrt(std::max(0.0f, d2));
      best_q = q; best_n = n_ps; best_sd = sd; found = true;
    }
  };

  for (uint32_t k = cell_offsets[ci]; k < cell_offsets[ci + 1u]; ++k) test_tri(tris[cell_tris[k]]);
  // Exact 1-cell certificate: any triangle within `margin` of `p` is guaranteed to lie in cell `ci`.
  if (!found || best_d > margin) {
    for (int gz = std::max(0, iz - 1); gz <= std::min(nz - 1, iz + 1); ++gz)
      for (int gy = std::max(0, iy - 1); gy <= std::min(ny - 1, iy + 1); ++gy) {
        const size_t base = (static_cast<size_t>(gz) * static_cast<size_t>(ny) + static_cast<size_t>(gy)) * static_cast<size_t>(nx);
        for (int gx = std::max(0, ix - 1); gx <= std::min(nx - 1, ix + 1); ++gx) {
          if (gx == ix && gy == iy && gz == iz) continue;
          const size_t nci = base + static_cast<size_t>(gx);
          for (uint32_t k = cell_offsets[nci]; k < cell_offsets[nci + 1u]; ++k) test_tri(tris[cell_tris[k]]);
        }
      }
  }
  if (!found) { for (const BodyColliderTri& tri : tris) test_tri(tri); }
  if (!found) return false;
  out_q = best_q; out_n = best_n; out_signed_dist = best_sd;
  return true;
}

// ============================================================================
// 3. Initialization, Rest Material Frames, CSR Topology & Body Binding
// ============================================================================

bool FabricMechanicsSolver::initialize(
    const anatomy::ProceduralBoneMesh& rest_mesh,
    const AnisotropicFabricSpec& spec,
    SimulationFidelityMode mode) {
  initialized_ = false;
  const size_t nv = rest_mesh.positions.size() / 3u, nt = rest_mesh.indices.size() / 3u;
  if (nv < 3u || nt < 1u) return false;

  spec_ = spec; mode_ = mode; config_ = make_fabric_solver_config(mode);
  indices_ = rest_mesh.indices; rest_uv_ = rest_mesh.vertex_uv;
  rest_pos_.resize(nv);
  V3 bmin{1.0e9f, 1.0e9f, 1.0e9f}, bmax{-1.0e9f, -1.0e9f, -1.0e9f};
  for (size_t i = 0u; i < nv; ++i) {
    const V3 p = load_v3(rest_mesh.positions, i);
    rest_pos_[i] = p;
    bmin.x = std::min(bmin.x, p.x); bmin.y = std::min(bmin.y, p.y); bmin.z = std::min(bmin.z, p.z);
    bmax.x = std::max(bmax.x, p.x); bmax.y = std::max(bmax.y, p.y); bmax.z = std::max(bmax.z, p.z);
  }
  char_length_m_ = clampf(std::max({bmax.x - bmin.x, bmax.y - bmin.y, bmax.z - bmin.z}), 0.08f, 0.80f);

  pos_ = rest_pos_; prev_pos_ = rest_pos_;
  vel_.assign(nv, V3{}); normals_.assign(nv, V3{0.0f, 1.0f, 0.0f});
  wetness_01_.assign(nv, 0.0f);
  rest_body_gap_m_.assign(nv, std::max(0.0005f, spec_.thickness_m));
  buckling_phase_seed_.resize(nv);
  for (size_t i = 0u; i < nv; ++i) {
    buckling_phase_seed_[i] = std::sin(rest_pos_[i].x * 131.7f + rest_pos_[i].y * 271.3f + rest_pos_[i].z * 193.1f);
  }
  has_body_binding_ = false; bound_body_tri_count_ = 0u; body_bindings_.clear();
  has_last_body_grid_ = false; last_wall_time_ms_ = 0.0;

  rebuild_rest_metrics();
  if (tris_.empty()) return false;
  build_csr_adjacency();

  tri_forces_.assign(tris_.size(), {}); tri_diag_h_.assign(tris_.size(), {});
  hinge_forces_.assign(hinges_.size(), {}); hinge_diag_h_.assign(hinges_.size(), {});
  pred_pos_.resize(nv); iter_prev_pos_.resize(nv); iter_next_pos_.resize(nv);
  last_elastic_forces_.assign(nv, V3{}); vert_diag_h_.assign(nv, 0.0f);

  field_.triangles.assign(tris_.size(), {});
  field_.vertex_principal_strain_1.assign(nv, 0.0f);
  field_.vertex_principal_strain_2.assign(nv, 0.0f);
  field_.vertex_principal_tension_dir.assign(nv, V3{0.0f, 1.0f, 0.0f});
  field_.vertex_wrinkle_wavelength_m.assign(nv, 0.0f);
  field_.vertex_wrinkle_amplitude_m.assign(nv, 0.0f);
  field_.vertex_geometric_wrinkle_amp_m.assign(nv, 0.0f);
  field_.vertex_analytical_wrinkle_amp_m.assign(nv, 0.0f);
  field_.vertex_normal_curvature_inv_m.assign(nv, 0.0f);
  field_.vertex_laplacian_relief_m.assign(nv, 0.0f);
  field_.vertex_contact_pressure_kpa.assign(nv, 0.0f);
  field_.vertex_penetration_mm.assign(nv, 0.0f);
  field_.vertex_in_contact.assign(nv, 0u);
  field_.vertex_is_wrinkled.assign(nv, 0u);

  recompute_vertex_normals();
  rest_normals_ = normals_;
  evaluate_strain_wrinkle_and_pressure(nullptr);
  initialized_ = true;
  return true;
}

void FabricMechanicsSolver::rebuild_rest_metrics() {
  const size_t nv = rest_pos_.size(), nt = indices_.size() / 3u;
  tris_.clear(); tris_.reserve(nt);
  vertex_area_.assign(nv, 0.0f); dry_mass_.assign(nv, 0.0f);

  const bool has_uv = (rest_uv_.size() == nv * 2u);
  const float pre_scale = 1.0f / (1.0f + std::max(0.0f, spec_.pre_tension_strain_01));
  const float cos_g = std::cos(spec_.grain_angle_rad), sin_g = std::sin(spec_.grain_angle_rad);

  for (size_t t = 0u; t < nt; ++t) {
    const uint32_t i0 = indices_[t * 3u], i1 = indices_[t * 3u + 1u], i2 = indices_[t * 3u + 2u];
    if (i0 >= nv || i1 >= nv || i2 >= nv || i0 == i1 || i1 == i2 || i2 == i0) continue;
    const V3 e1 = rest_pos_[i1] - rest_pos_[i0], e2 = rest_pos_[i2] - rest_pos_[i0];
    const V3 cr = cross3(e1, e2);
    const float dbl_area = len3(cr);
    if (dbl_area < 1.0e-10f) continue;

    const V3 n0 = cr * (1.0f / dbl_area);
    V3 u_dir{0.0f, 1.0f, 0.0f};
    bool uv_ok = false;
    if (has_uv) {
      const float du1 = rest_uv_[i1 * 2u] - rest_uv_[i0 * 2u], dv1 = rest_uv_[i1 * 2u + 1u] - rest_uv_[i0 * 2u + 1u];
      const float du2 = rest_uv_[i2 * 2u] - rest_uv_[i0 * 2u], dv2 = rest_uv_[i2 * 2u + 1u] - rest_uv_[i0 * 2u + 1u];
      const float det_uv = du1 * dv2 - du2 * dv1;
      if (std::fabs(det_uv) > 1.0e-10f) {
        const float inv_det = 1.0f / det_uv;
        const V3 raw_w = config_.uv_warp_along_u ? ((e1 * dv2 - e2 * dv1) * inv_det) : ((e2 * du1 - e1 * du2) * inv_det);
        const V3 proj = raw_w - n0 * dot3(raw_w, n0);
        if (len3(proj) > 1.0e-6f) { u_dir = norm3(proj); uv_ok = true; }
      }
    }
    if (!uv_ok) {
      const V3 ref_up = (std::fabs(n0.y) > 0.92f) ? V3{0.0f, 0.0f, 1.0f} : V3{0.0f, 1.0f, 0.0f};
      u_dir = norm3(ref_up - n0 * dot3(ref_up, n0));
    }
    const V3 v_dir = norm3(cross3(n0, u_dir));
    const V3 u_rot = norm3(u_dir * cos_g + v_dir * sin_g);
    const V3 v_rot = norm3(v_dir * cos_g - u_dir * sin_g);

    const float u1 = dot3(e1, u_rot) * pre_scale, v1 = dot3(e1, v_rot) * pre_scale;
    const float u2 = dot3(e2, u_rot) * pre_scale, v2 = dot3(e2, v_rot) * pre_scale;
    const float det = u1 * v2 - u2 * v1;
    if (std::fabs(det) < 1.0e-12f) continue;

    const float inv_det = 1.0f / det;
    const float rest_area = 0.5f * std::fabs(det);
    tris_.push_back(RestTriangle{i0, i1, i2, rest_area, v2 * inv_det, (u2 * -1.0f) * inv_det,
                                 (v1 * -1.0f) * inv_det, u1 * inv_det, u_rot, v_rot});
    const float third = rest_area * (1.0f / 3.0f);
    vertex_area_[i0] += third; vertex_area_[i1] += third; vertex_area_[i2] += third;
  }

  float mean_area = 0.0f;
  for (float a : vertex_area_) mean_area += a;
  mean_area = (nv > 0u) ? std::max(1.0e-6f, mean_area / static_cast<float>(nv)) : 1.0e-5f;
  const float min_mass = std::max(1.0e-6f, spec_.areal_mass_kg_m2 * mean_area * 0.25f);
  for (size_t i = 0u; i < nv; ++i) dry_mass_[i] = std::max(min_mass, spec_.areal_mass_kg_m2 * vertex_area_[i]);
}

void FabricMechanicsSolver::build_csr_adjacency() {
  const size_t nv = rest_pos_.size(), nt = tris_.size();

  auto build_elem_csr = [&](size_t n_elems, uint8_t arity, auto&& get_v,
                            std::vector<uint32_t>& offs, std::vector<uint32_t>& ids, std::vector<uint8_t>& slots) {
    offs.assign(nv + 1u, 0u);
    for (size_t e = 0u; e < n_elems; ++e)
      for (uint8_t s = 0u; s < arity; ++s) offs[get_v(e, s) + 1u] += 1u;
    for (size_t i = 1u; i <= nv; ++i) offs[i] += offs[i - 1u];
    ids.assign(offs[nv], 0u); slots.assign(offs[nv], 0u);
    std::vector<uint32_t> wp = offs;
    for (size_t e = 0u; e < n_elems; ++e)
      for (uint8_t s = 0u; s < arity; ++s) {
        const uint32_t dst = wp[get_v(e, s)]++;
        ids[dst] = static_cast<uint32_t>(e); slots[dst] = s;
      }
  };

  build_elem_csr(nt, 3u, [&](size_t t, uint8_t s) {
    return (s == 0u) ? tris_[t].i0 : ((s == 1u) ? tris_[t].i1 : tris_[t].i2);
  }, vert_tri_offsets_, vert_tri_ids_, vert_tri_local_slot_);

  struct EdgeRec { uint32_t a, b, opp; float area; };
  std::unordered_map<uint64_t, EdgeRec> edge_map;
  edge_map.reserve(nt * 2u);
  hinges_.clear(); hinges_.reserve(nt);
  std::vector<std::vector<uint32_t>> nbrs(nv);
  auto add_nbr = [&](uint32_t u, uint32_t v) {
    if (std::find(nbrs[u].begin(), nbrs[u].end(), v) == nbrs[u].end()) nbrs[u].push_back(v);
  };

  for (size_t t = 0u; t < nt; ++t) {
    const uint32_t v[3] = {tris_[t].i0, tris_[t].i1, tris_[t].i2};
    add_nbr(v[0], v[1]); add_nbr(v[1], v[0]); add_nbr(v[1], v[2]);
    add_nbr(v[2], v[1]); add_nbr(v[2], v[0]); add_nbr(v[0], v[2]);
    for (int e = 0; e < 3; ++e) {
      const uint32_t ea = v[e], eb = v[(e + 1) % 3], ec = v[(e + 2) % 3];
      const uint64_t key = make_edge_key(ea, eb);
      auto it = edge_map.find(key);
      if (it == edge_map.end()) {
        edge_map.emplace(key, EdgeRec{ea, eb, ec, tris_[t].rest_area});
      } else if (it->second.opp != ec) {
        const EdgeRec& f = it->second;
        const float el2 = len2_3(rest_pos_[f.b] - rest_pos_[f.a]);
        hinges_.push_back(BendingHinge{f.a, f.b, f.opp, ec, 0.0f, 3.0f * el2 / std::max(1.0e-8f, f.area + tris_[t].rest_area)});
      }
    }
  }

  build_elem_csr(hinges_.size(), 4u, [&](size_t h, uint8_t s) {
    return (s == 0u) ? hinges_[h].a : ((s == 1u) ? hinges_[h].b : ((s == 2u) ? hinges_[h].c : hinges_[h].d));
  }, vert_hinge_offsets_, vert_hinge_ids_, vert_hinge_local_slot_);

  vert_nbr_offsets_.assign(nv + 1u, 0u);
  for (size_t i = 0u; i < nv; ++i) vert_nbr_offsets_[i + 1u] = vert_nbr_offsets_[i] + static_cast<uint32_t>(nbrs[i].size());
  vert_nbr_ids_.clear(); vert_nbr_ids_.reserve(vert_nbr_offsets_[nv]);
  for (size_t i = 0u; i < nv; ++i) vert_nbr_ids_.insert(vert_nbr_ids_.end(), nbrs[i].begin(), nbrs[i].end());
}

void FabricMechanicsSolver::set_fidelity_mode(SimulationFidelityMode mode) noexcept {
  if (mode_ == mode) return;
  mode_ = mode;
  const bool prev_u = config_.uv_warp_along_u;
  config_ = make_fabric_solver_config(mode);
  config_.uv_warp_along_u = prev_u;
}
void FabricMechanicsSolver::set_fabric_spec(const AnisotropicFabricSpec& spec) {
  spec_ = spec; if (initialized_) rebuild_rest_metrics();
}
void FabricMechanicsSolver::reset_to_rest() {
  if (!initialized_) return;
  pos_ = rest_pos_; prev_pos_ = rest_pos_;
  std::fill(vel_.begin(), vel_.end(), V3{});
  recompute_vertex_normals(); evaluate_strain_wrinkle_and_pressure(nullptr);
}
void FabricMechanicsSolver::set_vertex_wetness_01(const std::vector<float>& w) {
  if (!initialized_ || w.size() != pos_.size()) return;
  for (size_t i = 0u; i < pos_.size(); ++i) wetness_01_[i] = clampf(w[i], 0.0f, 1.0f);
}
void FabricMechanicsSolver::set_uniform_wetness_01(float w) {
  if (initialized_) std::fill(wetness_01_.begin(), wetness_01_.end(), clampf(w, 0.0f, 1.0f));
}
bool FabricMechanicsSolver::set_vertex_positions(const std::vector<V3>& positions, bool reset_vel) {
  if (!initialized_ || positions.size() != pos_.size()) return false;
  pos_ = positions; prev_pos_ = positions;
  if (reset_vel) std::fill(vel_.begin(), vel_.end(), V3{});
  recompute_vertex_normals();
  return true;
}

bool FabricMechanicsSolver::bind_rest_body(const anatomy::ProceduralBoneMesh& rest_body_mesh) {
  if (!initialized_) return false;
  const size_t bnv = rest_body_mesh.positions.size() / 3u, bnt = rest_body_mesh.indices.size() / 3u;
  if (bnv < 3u || bnt < 1u) return false;

  const size_t nv = rest_pos_.size();
  body_bindings_.assign(nv, BodyAttachment{});
  bound_body_tri_count_ = bnt;
  const bool has_body_nrm = (rest_body_mesh.normals.size() == bnv * 3u);
  const float min_clear = std::max(0.0004f, spec_.thickness_m * config_.contact_clearance_scale);

  bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      const V3 p = rest_pos_[i];
      float best_d2 = std::numeric_limits<float>::max();
      BodyAttachment att{};
      for (size_t ti = 0u; ti < bnt; ++ti) {
        const uint32_t i0 = rest_body_mesh.indices[ti * 3u], i1 = rest_body_mesh.indices[ti * 3u + 1u], i2 = rest_body_mesh.indices[ti * 3u + 2u];
        if (i0 >= bnv || i1 >= bnv || i2 >= bnv) continue;
        const V3 a = load_v3(rest_body_mesh.positions, i0), bv = load_v3(rest_body_mesh.positions, i1), c = load_v3(rest_body_mesh.positions, i2);
        float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f;
        const V3 q = closest_point_on_triangle(p, a, bv, c, w0, w1, w2);
        const float d2 = len2_3(p - q);
        if (d2 < best_d2) {
          best_d2 = d2;
          V3 fn = norm3(cross3(bv - a, c - a));
          if (has_body_nrm) {
            const V3 vn = load_v3(rest_body_mesh.normals, i0) + load_v3(rest_body_mesh.normals, i1) + load_v3(rest_body_mesh.normals, i2);
            if (dot3(fn, vn) < 0.0f) fn = neg3(fn);
          }
          att = BodyAttachment{static_cast<uint32_t>(ti), w0, w1, w2, std::max(min_clear, dot3(p - q, fn)), 1u};
        }
      }
      body_bindings_[i] = att;
      if (att.valid) rest_body_gap_m_[i] = std::max(min_clear, att.normal_offset_m);
    }
  }, kParContactChunk);
  has_body_binding_ = true;
  return true;
}

// ============================================================================
// 4. Parallel Nonlinear Anisotropic Continuum FEM + Koiter Dihedral Bending
// ============================================================================

void FabricMechanicsSolver::compute_membrane_and_bending(
    const std::vector<V3>& x_cur, const std::vector<V3>& x_prev,
    float inv_dt_s, bool include_damping, bool include_bending) {
  const size_t nv = pos_.size(), nt = tris_.size(), nh = hinges_.size();
  float c11 = 0.0f, c22 = 0.0f, c12 = 0.0f;
  compute_orthotropic_c(spec_, c11, c22, c12);
  const float k_warp = std::max(1.0f, spec_.k_warp_n_m), k_weft = std::max(1.0f, spec_.k_weft_n_m);
  const float k_shear = std::max(0.5f, spec_.k_shear_n_m);
  const float lock_e = spec_.j_curve_lock_strain, j_pow = spec_.j_curve_power, j_gain = spec_.j_curve_gain;
  const float beta_r = include_damping ? std::max(0.0f, spec_.rayleigh_damping_s) : 0.0f;
  const float buckle_thr = std::max(0.002f, spec_.buckling_strain_threshold);
  const FabricHysteresisProfile hp = eval_fabric_hysteresis_profile(spec_.preset);

  const bool direct_inline = (nt < kParElemChunk && (!include_bending || nh < kParElemChunk));
  if (direct_inline) {
    std::fill(last_elastic_forces_.begin(), last_elastic_forces_.end(), V3{});
    std::fill(vert_diag_h_.begin(), vert_diag_h_.end(), 0.0f);
  }
  auto eval_tri = [&](size_t ti) noexcept {
      const RestTriangle& rt = tris_[ti];
      const V3 x0 = x_cur[rt.i0], x1 = x_cur[rt.i1], x2 = x_cur[rt.i2];
      const V3 e1 = x1 - x0, e2 = x2 - x0;
      const V3 fu = e1 * rt.b00 + e2 * rt.b10, fv = e1 * rt.b01 + e2 * rt.b11;

      const float lam_u = std::max(1.0e-5f, len3(fu)), lam_v = std::max(1.0e-5f, len3(fv));
      const V3 u_hat = fu * (1.0f / lam_u), v_hat = fv * (1.0f / lam_v);

      float d_eta_u = 0.0f, d_eta_v = 0.0f;
      const float eta_u = safe_hencky_strain(lam_u, d_eta_u);
      const float eta_v = safe_hencky_strain(lam_v, d_eta_v);
      float sj_u = 0.0f, tj_u = 0.0f, sj_v = 0.0f, tj_v = 0.0f;
      eval_j_curve_axial(lam_u, k_warp, lock_e, j_pow, j_gain, sj_u, tj_u);
      eval_j_curve_axial(lam_v, k_weft, lock_e, j_pow, j_gain, sj_v, tj_v);

      float s_u = (c11 * eta_u + c12 * eta_v) * d_eta_u + sj_u;
      float s_v = (c12 * eta_u + c22 * eta_v) * d_eta_v + sj_v;
      float kt_u = c11 * d_eta_u * d_eta_u + tj_u;
      float kt_v = c22 * d_eta_v * d_eta_v + tj_v;
      if (include_bending) {
        apply_compressive_buckling_relaxation(lam_u, buckle_thr, hp.comp_retention, s_u, kt_u);
        apply_compressive_buckling_relaxation(lam_v, buckle_thr, hp.comp_retention, s_v, kt_v);
      }

      const float guv = dot3(fu, fv);
      const float abs_cos_sh = std::fabs(guv / std::max(0.05f, lam_u * lam_v));
      float k_sh = k_shear;
      if (abs_cos_sh > hp.shear_lock_cos) {
        const float ex = abs_cos_sh - hp.shear_lock_cos;
        k_sh = k_shear * (1.0f + 72.0f * ex * ex);
      } else if (abs_cos_sh > hp.shear_buckle_cos && (lam_u < 1.0f || lam_v < 1.0f)) {
        const float sh_t = clampf((abs_cos_sh - hp.shear_buckle_cos) /
                                      std::max(0.08f, hp.shear_lock_cos - hp.shear_buckle_cos), 0.0f, 1.0f);
        k_sh = k_shear * (1.0f - 0.18f * sh_t);
      }

      float damp_scale = 0.0f;
      V3 pu{}, pv{};
      if (beta_r > 0.0f && inv_dt_s > 0.0f) {
        const V3 de1 = (x1 - x_prev[rt.i1]) - (x0 - x_prev[rt.i0]);
        const V3 de2 = (x2 - x_prev[rt.i2]) - (x0 - x_prev[rt.i0]);
        const V3 dfu = (de1 * rt.b00 + de2 * rt.b10) * inv_dt_s;
        const V3 dfv = (de1 * rt.b01 + de2 * rt.b11) * inv_dt_s;
        const float dlu = dot3(dfu, u_hat), dlv = dot3(dfv, v_hat), dguv = dot3(dfu, fv) + dot3(fu, dfv);
        if (s_u > 0.0f && dlu < 0.0f) s_u *= (1.0f - hp.tensile_hyst_01 * clampf((dlu * -0.10f), 0.0f, 1.0f));
        if (s_v > 0.0f && dlv < 0.0f) s_v *= (1.0f - hp.tensile_hyst_01 * clampf((dlv * -0.10f), 0.0f, 1.0f));
        pu = u_hat * (s_u + beta_r * (c11 * dlu + c12 * dlv) * d_eta_u * d_eta_u) +
             fv * (k_sh * guv + beta_r * k_shear * dguv);
        pv = v_hat * (s_v + beta_r * (c12 * dlu + c22 * dlv) * d_eta_v * d_eta_v) +
             fu * (k_sh * guv + beta_r * k_shear * dguv);
        damp_scale = beta_r * inv_dt_s;
      } else {
        pu = u_hat * s_u + fv * (k_sh * guv);
        pv = v_hat * s_v + fu * (k_sh * guv);
      }

      const float neg_area = rt.rest_area * -1.0f;
      const V3 f1 = (pu * rt.b00 + pv * rt.b01) * neg_area;
      const V3 f2 = (pu * rt.b10 + pv * rt.b11) * neg_area;
      const V3 f0 = neg3(f1 + f2);

      const float ku = kt_u * (1.0f + damp_scale) + std::fabs(s_u) / std::max(0.25f, lam_u);
      const float kv = kt_v * (1.0f + damp_scale) + std::fabs(s_v) / std::max(0.25f, lam_v);
      const float ks = k_sh * (lam_u * lam_u + lam_v * lam_v) * (1.0f + damp_scale);
      const float c12e = std::fabs(c12) * d_eta_u * d_eta_v * (1.0f + damp_scale);
      auto vh = [&](float bu, float bv) noexcept {
        return rt.rest_area * (bu * bu * ku + bv * bv * kv + (bu * bu + bv * bv) * ks + 2.0f * std::fabs(bu * bv) * c12e);
      };
      const float h0 = vh((rt.b00 + rt.b10) * -1.0f, (rt.b01 + rt.b11) * -1.0f);
      const float h1 = vh(rt.b00, rt.b01), h2 = vh(rt.b10, rt.b11);
      if (direct_inline) {
        last_elastic_forces_[rt.i0] = last_elastic_forces_[rt.i0] + f0;
        last_elastic_forces_[rt.i1] = last_elastic_forces_[rt.i1] + f1;
        last_elastic_forces_[rt.i2] = last_elastic_forces_[rt.i2] + f2;
        vert_diag_h_[rt.i0] += h0; vert_diag_h_[rt.i1] += h1; vert_diag_h_[rt.i2] += h2;
      } else {
        tri_forces_[ti] = {f0, f1, f2};
        tri_diag_h_[ti] = {h0, h1, h2};
      }
  };
  if (direct_inline) {
    for (size_t ti = 0u; ti < nt; ++ti) eval_tri(ti);
  } else {
    bs::parallel_for_range(0u, nt, [&](size_t b, size_t e) {
      for (size_t ti = b; ti < e; ++ti) eval_tri(ti);
    }, kParElemChunk);
  }

  if (include_bending && nh > 0u) {
    const float b_base = std::max(0.0f, spec_.bending_rigidity_n_m);
    const float wet_soft = clampf(spec_.wet_bend_softening_01, 0.0f, 0.85f);
    const float k_avg = 0.5f * (k_warp + k_weft);
    const float b_warp_ratio = clampf(std::sqrt(k_warp / std::max(1.0f, k_avg)), 0.72f, 1.32f);
    const float b_weft_ratio = clampf(std::sqrt(k_weft / std::max(1.0f, k_avg)), 0.72f, 1.32f);
    const float beta_b = include_damping ? hp.bend_rayleigh_s : 0.0f;
    const float hyst_b = (include_damping && inv_dt_s > 0.0f) ? hp.bend_hyst_rad : 0.0f;
    auto eval_hinge = [&](size_t hi) noexcept {
        const BendingHinge& h = hinges_[hi];
        const V3 xa = x_cur[h.a], xb = x_cur[h.b], xc = x_cur[h.c], xd = x_cur[h.d];
        const V3 ev = xb - xa;
        const float elen = len3(ev);
        const V3 n1r = cross3(ev, xc - xa), n2r = cross3(xd - xa, ev);
        const float n1l = len3(n1r), n2l = len3(n2r);
        if (elen < 1.0e-6f || n1l < 1.0e-8f || n2l < 1.0e-8f) {
          if (!direct_inline) { hinge_forces_[hi] = {}; hinge_diag_h_[hi] = {}; }
          return;
        }
        const V3 e_hat = ev * (1.0f / elen), n1 = n1r * (1.0f / n1l), n2 = n2r * (1.0f / n2l);
        const float dtheta = std::atan2(dot3(cross3(n1, n2), e_hat), clampf(dot3(n1, n2), -1.0f, 1.0f)) - h.rest_angle_rad;
        const float inv_e2 = 1.0f / (elen * elen);
        const float p1 = dot3(xc - xa, ev) * inv_e2, p2 = dot3(xd - xa, ev) * inv_e2;
        const V3 g1 = n1 * (elen / n1l), g2 = n2 * (elen / n2l);
        const V3 ga = g1 * (1.0f - p1) + g2 * (1.0f - p2), gb = g1 * p1 + g2 * p2, gc = neg3(g1), gd = neg3(g2);

        float aniso_b = 1.0f;
        if (vert_tri_offsets_[h.a] < vert_tri_offsets_[h.a + 1u]) {
          const RestTriangle& ref_rt = tris_[vert_tri_ids_[vert_tri_offsets_[h.a]]];
          const V3 e0_hat = norm3(rest_pos_[h.b] - rest_pos_[h.a]);
          const float cu = dot3(e0_hat, ref_rt.rest_u_dir), cv = dot3(e0_hat, ref_rt.rest_v_dir);
          const float cu2 = cu * cu, cv2 = cv * cv, sum2 = cu2 + cv2;
          if (sum2 > 1.0e-5f) {
            const float inv_s2 = 1.0f / sum2;
            const float wu = cu2 * inv_s2, wv = cv2 * inv_s2;
            aniso_b = (wv * b_warp_ratio + wu * b_weft_ratio) * (1.0f - hp.bend_bias_soft * (4.0f * wu * wv));
          }
        }
        const float w_avg = 0.25f * (wetness_01_[h.a] + wetness_01_[h.b] + wetness_01_[h.c] + wetness_01_[h.d]);
        const float kb = b_base * aniso_b * (1.0f - wet_soft * w_avg) * h.geom_coeff;

        float torque = kb * dtheta;
        float kb_h = kb;
        if ((beta_b > 0.0f || hyst_b > 0.0f) && inv_dt_s > 0.0f) {
          const float dtheta_dt = (dot3(ga, xa - x_prev[h.a]) + dot3(gb, xb - x_prev[h.b]) +
                                   dot3(gc, xc - x_prev[h.c]) + dot3(gd, xd - x_prev[h.d])) * inv_dt_s;
          const float th_arg = clampf(dtheta_dt * 0.25f, -6.0f, 6.0f);
          const float th_val = std::tanh(th_arg);
          torque += kb * (beta_b * dtheta_dt + hyst_b * th_val);
          kb_h += kb * (beta_b + hyst_b * 0.25f * (1.0f - th_val * th_val)) * inv_dt_s;
        }
        const float sc = torque * -1.0f;
        if (direct_inline) {
          last_elastic_forces_[h.a] = last_elastic_forces_[h.a] + ga * sc;
          last_elastic_forces_[h.b] = last_elastic_forces_[h.b] + gb * sc;
          last_elastic_forces_[h.c] = last_elastic_forces_[h.c] + gc * sc;
          last_elastic_forces_[h.d] = last_elastic_forces_[h.d] + gd * sc;
          vert_diag_h_[h.a] += kb_h * len2_3(ga); vert_diag_h_[h.b] += kb_h * len2_3(gb);
          vert_diag_h_[h.c] += kb_h * len2_3(gc); vert_diag_h_[h.d] += kb_h * len2_3(gd);
        } else {
          hinge_forces_[hi] = {ga * sc, gb * sc, gc * sc, gd * sc};
          hinge_diag_h_[hi] = {kb_h * len2_3(ga), kb_h * len2_3(gb), kb_h * len2_3(gc), kb_h * len2_3(gd)};
        }
    };
    if (direct_inline) {
      for (size_t hi = 0u; hi < nh; ++hi) eval_hinge(hi);
    } else {
      bs::parallel_for_range(0u, nh, [&](size_t b, size_t e) {
        for (size_t hi = b; hi < e; ++hi) eval_hinge(hi);
      }, kParElemChunk);
    }
  }
  if (direct_inline) return;

  bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      V3 fsum{}; float hsum = 0.0f;
      for (uint32_t k = vert_tri_offsets_[i]; k < vert_tri_offsets_[i + 1u]; ++k) {
        fsum = fsum + tri_forces_[vert_tri_ids_[k]][vert_tri_local_slot_[k]];
        hsum += tri_diag_h_[vert_tri_ids_[k]][vert_tri_local_slot_[k]];
      }
      if (include_bending && nh > 0u) {
        for (uint32_t k = vert_hinge_offsets_[i]; k < vert_hinge_offsets_[i + 1u]; ++k) {
          fsum = fsum + hinge_forces_[vert_hinge_ids_[k]][vert_hinge_local_slot_[k]];
          hsum += hinge_diag_h_[vert_hinge_ids_[k]][vert_hinge_local_slot_[k]];
        }
      }
      last_elastic_forces_[i] = fsum;
      vert_diag_h_[i] = hsum;
    }
  }, kParVertChunk);
}

void FabricMechanicsSolver::run_implicit_jacobi_iters(
    uint32_t iters, float inv_sub_dt, float inv_dt2,
    const std::vector<uint8_t>* pin_mask, const V3& implicit_gravity,
    const std::vector<V3>* ext_forces, bool apply_laplacian_fallback) {
  const size_t nv = pos_.size();
  const bool has_pins = (pin_mask != nullptr && pin_mask->size() == nv);
  const bool has_ext = (ext_forces != nullptr && ext_forces->size() == nv);
  const float omega = clampf(config_.jacobi_relaxation, 0.25f, 0.90f);
  const float rho2 = config_.chebyshev_rho * config_.chebyshev_rho;
  const float wet_mass_extra = std::max(0.0f, spec_.wet_mass_multiplier - 1.0f);
  const float lap_w = clampf(spec_.bending_rigidity_n_m * 180.0f, 0.01f, 0.14f);
  float w_cheb = 1.0f;

  for (uint32_t it = 0u; it < iters; ++it) {
    compute_membrane_and_bending(
        pos_, prev_pos_, inv_sub_dt,
        mode_ == SimulationFidelityMode::OfflineExact, config_.enable_koiter_bending);
    w_cheb = config_.enable_chebyshev ? chebyshev_weight(it, rho2, w_cheb) : 1.0f;

    bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
      for (size_t i = b; i < e; ++i) {
        if (has_pins && (*pin_mask)[i] != 0u) { iter_next_pos_[i] = pos_[i]; continue; }
        const float mass_i = dry_mass_[i] * (1.0f + wet_mass_extra * wetness_01_[i]);
        const float m_dt2 = mass_i * inv_dt2;
        V3 f_tot = last_elastic_forces_[i] + implicit_gravity * mass_i;
        if (has_ext) f_tot = f_tot + (*ext_forces)[i];
        const V3 residual = (pos_[i] - pred_pos_[i]) * m_dt2 - f_tot;
        const float denom = m_dt2 + 1.35f * vert_diag_h_[i] + 1.0e-8f;
        V3 dx = residual * ((omega / denom) * -1.0f);
        const float dl = len3(dx);
        if (dl > 0.014f) dx = dx * (0.014f / dl);
        V3 x_jac = pos_[i] + dx;

        if (apply_laplacian_fallback && !config_.enable_koiter_bending) {
          const uint32_t nb_b = vert_nbr_offsets_[i], nb_e = vert_nbr_offsets_[i + 1u];
          if (nb_e > nb_b) {
            V3 avg{};
            for (uint32_t k = nb_b; k < nb_e; ++k) avg = avg + pos_[vert_nbr_ids_[k]];
            avg = avg * (1.0f / static_cast<float>(nb_e - nb_b));
            x_jac = x_jac + (avg - x_jac) * lap_w;
          }
        }
        if (config_.enable_chebyshev && it >= 1u) {
          x_jac = iter_prev_pos_[i] + (x_jac - iter_prev_pos_[i]) * w_cheb;
        }
        iter_next_pos_[i] = x_jac;
      }
    }, kParVertChunk);

    iter_prev_pos_.swap(pos_);
    pos_.swap(iter_next_pos_);
  }
}

void FabricMechanicsSolver::recompute_vertex_normals() {
  const size_t nv = pos_.size(), nt = tris_.size();
  std::vector<V3> tri_n(nt, V3{0.0f, 1.0f, 0.0f});
  bs::parallel_for_range(0u, nt, [&](size_t b, size_t e) {
    for (size_t ti = b; ti < e; ++ti) {
      tri_n[ti] = cross3(pos_[tris_[ti].i1] - pos_[tris_[ti].i0], pos_[tris_[ti].i2] - pos_[tris_[ti].i0]);
    }
  }, kParElemChunk);
  bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      V3 acc{};
      for (uint32_t k = vert_tri_offsets_[i]; k < vert_tri_offsets_[i + 1u]; ++k) acc = acc + tri_n[vert_tri_ids_[k]];
      const float l = len3(acc);
      normals_[i] = (l > 1.0e-10f && is_finite3(acc)) ? (acc * (1.0f / l)) : V3{0.0f, 1.0f, 0.0f};
    }
  }, kParVertChunk);
}

// ============================================================================
// 5. Uniaxial & Biaxial Tensile / Shear Load Solver
// ============================================================================

FabricLoadResult FabricMechanicsSolver::step_uniaxial_or_biaxial_load(const FabricLoadConfig& load) {
  FabricLoadResult result{};
  if (!initialized_) return result;
  const auto t_start = std::chrono::steady_clock::now();

  const size_t nv = pos_.size();
  const uint32_t macro_steps = std::max<uint32_t>(1u, load.settle_steps);
  const float dt = clampf(load.dt_s, 1.0e-4f, 0.1f);
  const bool has_pins = (load.pin_mask.size() == nv);
  const bool has_targets = (load.pin_target_positions.size() == nv);
  const bool has_ext = (load.external_vertex_forces.size() == nv);
  if (load.wetness_01 >= 0.0f) set_uniform_wetness_01(load.wetness_01);

  const uint32_t substeps = std::max<uint32_t>(1u, config_.substeps);
  const uint32_t iters = std::max<uint32_t>(1u, config_.constraint_iters);
  const float sub_dt = dt / static_cast<float>(substeps);
  const float inv_sub_dt = 1.0f / sub_dt, inv_dt2 = inv_sub_dt * inv_sub_dt;
  const float drag = std::exp((config_.air_drag_inv_s * sub_dt) * -1.0f);

  for (uint32_t ms = 0u; ms < macro_steps; ++ms) {
    for (uint32_t ss = 0u; ss < substeps; ++ss) {
      bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
        for (size_t i = b; i < e; ++i) {
          prev_pos_[i] = pos_[i];
          if (has_pins && load.pin_mask[i] != 0u) {
            const V3 tgt = has_targets ? load.pin_target_positions[i] : pos_[i];
            pos_[i] = tgt; pred_pos_[i] = tgt; vel_[i] = V3{};
          } else {
            const V3 xp = pos_[i] + vel_[i] * sub_dt;
            pred_pos_[i] = xp; pos_[i] = xp;
          }
        }
      }, kParVertChunk);

      run_implicit_jacobi_iters(
          iters, inv_sub_dt, inv_dt2, has_pins ? &load.pin_mask : nullptr,
          load.gravity, has_ext ? &load.external_vertex_forces : nullptr, false);

      bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
        for (size_t i = b; i < e; ++i) {
          vel_[i] = (has_pins && load.pin_mask[i] != 0u) ? V3{} : ((pos_[i] - prev_pos_[i]) * (inv_sub_dt * drag));
        }
      }, kParVertChunk);
    }
  }

  compute_membrane_and_bending(pos_, pos_, 0.0f, false, config_.enable_koiter_bending);
  recompute_vertex_normals();
  evaluate_strain_wrinkle_and_pressure(nullptr);

  V3 net_pin_react{}; double pin_abs_sum = 0.0; float max_free_res = 0.0f;
  const float wet_mass_extra = std::max(0.0f, spec_.wet_mass_multiplier - 1.0f);
  for (size_t i = 0u; i < nv; ++i) {
    if (has_pins && load.pin_mask[i] != 0u) {
      const V3 react = neg3(last_elastic_forces_[i]);
      net_pin_react = net_pin_react + react;
      pin_abs_sum += static_cast<double>(len3(react));
    } else {
      const float mi = dry_mass_[i] * (1.0f + wet_mass_extra * wetness_01_[i]);
      V3 ft = last_elastic_forces_[i] + load.gravity * mi;
      if (has_ext) ft = ft + load.external_vertex_forces[i];
      max_free_res = std::max(max_free_res, len3(ft));
    }
  }

  double sum_warp = 0.0, sum_weft = 0.0, sum_area = 0.0;
  for (size_t ti = 0u; ti < tris_.size(); ++ti) {
    const double a = static_cast<double>(tris_[ti].rest_area);
    sum_warp += static_cast<double>(field_.triangles[ti].warp_stretch - 1.0f) * a;
    sum_weft += static_cast<double>(field_.triangles[ti].weft_stretch - 1.0f) * a;
    sum_area += a;
  }

  last_wall_time_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
  const FabricMechanicsReport diag = evaluate_diagnostics();
  result.net_pin_reaction_force_n = net_pin_react;
  result.tensile_force_magnitude_n = static_cast<float>(0.5 * pin_abs_sum);
  result.max_free_residual_force_n = max_free_res;
  result.mean_warp_strain = (sum_area > 1.0e-12) ? static_cast<float>(sum_warp / sum_area) : 0.0f;
  result.mean_weft_strain = (sum_area > 1.0e-12) ? static_cast<float>(sum_weft / sum_area) : 0.0f;
  result.measured_poisson_ratio = diag.measured_poisson_ratio;
  result.wall_time_ms = last_wall_time_ms_;
  return result;
}

// ============================================================================
// 6. Bent-Body Draping, Compressive Buckling & Unilateral Contact Solver
// ============================================================================

void FabricMechanicsSolver::step_on_body_bend(
    float dt_s, const anatomy::ProceduralBoneMesh& deformed_body_mesh,
    const std::vector<uint8_t>& pin_mask, const V3& gravity,
    const std::vector<V3>* optional_pin_targets, float wetness_01) {
  if (!initialized_) return;
  const auto t_start = std::chrono::steady_clock::now();

  const size_t nv = pos_.size();
  const float dt = clampf(dt_s, 1.0e-4f, 0.1f);
  if (wetness_01 >= 0.0f) set_uniform_wetness_01(wetness_01);

  body_grid_.build(deformed_body_mesh);
  has_last_body_grid_ = !body_grid_.tris.empty();

  const bool has_pins = (pin_mask.size() == nv);
  const bool use_explicit = (optional_pin_targets != nullptr && optional_pin_targets->size() == nv);
  const size_t bnv = deformed_body_mesh.positions.size() / 3u, bnt = deformed_body_mesh.indices.size() / 3u;
  const bool use_binding = (!use_explicit && has_body_binding_ && bnt == bound_body_tri_count_ && bnv >= 3u);
  const bool has_body_nrm = (deformed_body_mesh.normals.size() == bnv * 3u);
  const float min_clear = std::max(0.0004f, spec_.thickness_m * config_.contact_clearance_scale);

  std::vector<V3> pin_targets(nv);
  bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      if (!has_pins || pin_mask[i] == 0u) { pin_targets[i] = pos_[i]; continue; }
      if (use_explicit) {
        pin_targets[i] = (*optional_pin_targets)[i];
      } else if (use_binding && body_bindings_[i].valid != 0u) {
        const BodyAttachment& att = body_bindings_[i];
        const uint32_t i0 = deformed_body_mesh.indices[att.tri_idx * 3u],
                       i1 = deformed_body_mesh.indices[att.tri_idx * 3u + 1u],
                       i2 = deformed_body_mesh.indices[att.tri_idx * 3u + 2u];
        const V3 a = load_v3(deformed_body_mesh.positions, i0), bv = load_v3(deformed_body_mesh.positions, i1), c = load_v3(deformed_body_mesh.positions, i2);
        V3 fn = norm3(cross3(bv - a, c - a));
        if (has_body_nrm) {
          const V3 vn = load_v3(deformed_body_mesh.normals, i0) * att.w0 +
                        load_v3(deformed_body_mesh.normals, i1) * att.w1 +
                        load_v3(deformed_body_mesh.normals, i2) * att.w2;
          if (len3(vn) > 1.0e-6f) fn = norm3(vn);
        }
        V3 tgt = (a * att.w0 + bv * att.w1 + c * att.w2) + fn * std::max(min_clear, att.normal_offset_m);
        if (has_last_body_grid_) {
          V3 bq{}, bn{}; float sd = 0.0f;
          if (body_grid_.query_closest(tgt, bq, bn, sd) && sd < min_clear) tgt = bq + bn * min_clear;
        }
        pin_targets[i] = tgt;
      } else {
        pin_targets[i] = pos_[i];
      }
    }
  }, kParContactChunk);

  const std::vector<V3> pin_start = pos_;
  const uint32_t substeps = std::max<uint32_t>(1u, config_.substeps);
  const uint32_t iters = std::max<uint32_t>(1u, config_.constraint_iters);
  const float sub_dt = dt / static_cast<float>(substeps);
  const float inv_sub_dt = 1.0f / sub_dt, inv_dt2 = inv_sub_dt * inv_sub_dt;
  const float drag = std::exp((config_.air_drag_inv_s * sub_dt) * -1.0f);
  const float mu_kin = clampf(spec_.friction_skin_mu, 0.0f, 1.5f);
  const float mu_stat = mu_kin * std::max(1.0f, config_.static_friction_ratio);

  const bool need_buckle_seed =
      (mode_ == SimulationFidelityMode::OfflineExact && config_.buckling_seed_mm > 0.0f && has_last_body_grid_);
  std::vector<float> tri_eps2, tri_lam_w;
  std::vector<V3> tri_comp_r;
  if (need_buckle_seed) {
    tri_eps2.assign(tris_.size(), 0.0f);
    tri_lam_w.assign(tris_.size(), 0.045f);
    tri_comp_r.assign(tris_.size(), V3{0.0f, 1.0f, 0.0f});
  }

  for (uint32_t ss = 0u; ss < substeps; ++ss) {
    const float alpha_pin = static_cast<float>(ss + 1u) / static_cast<float>(substeps);
    bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
      for (size_t i = b; i < e; ++i) {
        prev_pos_[i] = pos_[i];
        if (has_pins && pin_mask[i] != 0u) {
          const V3 pt = pin_start[i] + (pin_targets[i] - pin_start[i]) * alpha_pin;
          pos_[i] = pt; pred_pos_[i] = pt; vel_[i] = V3{};
        } else {
          const V3 xp = pos_[i] + vel_[i] * sub_dt + gravity * (sub_dt * sub_dt);
          pred_pos_[i] = xp; pos_[i] = xp;
        }
      }
    }, kParVertChunk);

    // OfflineExact: orthotropic Euler-Koiter snap-through buckling bifurcation seed on compressed regions.
    if (need_buckle_seed && (ss % 4u == 0u)) {
      const float wet_soft = clampf(spec_.wet_bend_softening_01, 0.0f, 0.85f);
      const float k_avg = 0.5f * (std::max(1.0f, spec_.k_warp_n_m) + std::max(1.0f, spec_.k_weft_n_m));
      const float b_wr = clampf(std::sqrt(std::max(1.0f, spec_.k_warp_n_m) / k_avg), 0.72f, 1.32f);
      const float b_fr = clampf(std::sqrt(std::max(1.0f, spec_.k_weft_n_m) / k_avg), 0.72f, 1.32f);
      const FabricHysteresisProfile hp_b = eval_fabric_hysteresis_profile(spec_.preset);
      bs::parallel_for_range(0u, tris_.size(), [&](size_t b, size_t e) {
        for (size_t ti = b; ti < e; ++ti) {
          const RestTriangle& rt = tris_[ti];
          const V3 e1 = pos_[rt.i1] - pos_[rt.i0], e2 = pos_[rt.i2] - pos_[rt.i0];
          const V3 fu = e1 * rt.b00 + e2 * rt.b10, fv = e1 * rt.b01 + e2 * rt.b11;
          const float euu = 0.5f * (dot3(fu, fu) - 1.0f), evv = 0.5f * (dot3(fv, fv) - 1.0f), euv = 0.5f * dot3(fu, fv);
          const float eps2 = 0.5f * (euu + evv) - std::sqrt(0.25f * (euu - evv) * (euu - evv) + euv * euv);
          tri_eps2[ti] = eps2;
          if (eps2 < (spec_.buckling_strain_threshold * -1.0f)) {
            const float ang = 0.5f * std::atan2(2.0f * euv, euu - evv);
            const float sa = std::sin(ang), ca = std::cos(ang);
            const float wu = sa * sa, wv = ca * ca;
            tri_comp_r[ti] = norm3(rt.rest_u_dir * (sa * -1.0f) + rt.rest_v_dir * ca);
            const float wt = (wetness_01_[rt.i0] + wetness_01_[rt.i1] + wetness_01_[rt.i2]) * (1.0f / 3.0f);
            const float k_dir = wu * spec_.k_warp_n_m + wv * spec_.k_weft_n_m + 2.0f * wu * wv * spec_.k_shear_n_m;
            const float b_dir = spec_.bending_rigidity_n_m * (wu * b_wr + wv * b_fr) *
                                (1.0f - hp_b.bend_bias_soft * (4.0f * wu * wv)) * (1.0f - wet_soft * wt);
            float lw = 0.045f, aw = 0.0f;
            eval_buckling_wavelength_and_amp(b_dir, char_length_m_,
                                             std::max(10.0f, k_dir * std::fabs(eps2)),
                                             eps2, spec_.buckling_strain_threshold, lw, aw);
            tri_lam_w[ti] = lw;
          }
        }
      }, kParElemChunk);

      const float seed_amp = config_.buckling_seed_mm * 1.0e-3f;
      bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
        for (size_t i = b; i < e; ++i) {
          if (has_pins && pin_mask[i] != 0u) continue;
          float eps2_sum = 0.0f, lw_sum = 0.0f, w_sum = 0.0f;
          V3 c_axis{};
          for (uint32_t k = vert_tri_offsets_[i]; k < vert_tri_offsets_[i + 1u]; ++k) {
            const uint32_t tid = vert_tri_ids_[k];
            const float a = tris_[tid].rest_area;
            eps2_sum += tri_eps2[tid] * a; lw_sum += tri_lam_w[tid] * a; w_sum += a;
            if (tri_eps2[tid] < (spec_.buckling_strain_threshold * -1.0f)) {
              V3 ca = tri_comp_r[tid];
              if (dot3(ca, c_axis) < 0.0f) ca = neg3(ca);
              c_axis = c_axis + ca * a;
            }
          }
          const float exc = ((w_sum > 1.0e-10f) ? (eps2_sum / w_sum) : 0.0f) * -1.0f - spec_.buckling_strain_threshold;
          if (exc <= 0.0f) continue;
          V3 bq{}, bn{}; float sd = 0.0f;
          if (!body_grid_.query_closest(pos_[i], bq, bn, sd) || (sd - min_clear) >= 0.0018f) continue;
          const float lw_v = clampf((w_sum > 1.0e-10f) ? (lw_sum / w_sum) : 0.045f, 0.022f, 0.068f);
          const V3 ax = (len3(c_axis) > 1.0e-6f) ? norm3(c_axis) : V3{0.0f, 1.0f, 0.0f};
          const float wave = std::cos(((2.0f * kPi) / lw_v) * dot3(rest_pos_[i], ax) + 0.12f * buckling_phase_seed_[i]);
          if (wave > 0.0f) {
            const float kick = seed_amp * clampf(exc * 6.0f, 0.0f, 1.0f) * wave;
            pos_[i] = pos_[i] + bn * kick;
            pred_pos_[i] = pred_pos_[i] + bn * (kick * 0.65f);
          }
        }
      }, kParContactChunk);
    }

    run_implicit_jacobi_iters(
        iters, inv_sub_dt, inv_dt2, has_pins ? &pin_mask : nullptr, V3{}, nullptr, true);

    if (has_last_body_grid_) {
      bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
        for (size_t i = b; i < e; ++i) {
          if (has_pins && pin_mask[i] != 0u) continue;
          V3 bq{}, bn{}; float sd = 0.0f;
          if (body_grid_.query_closest(pos_[i], bq, bn, sd) && sd < min_clear) {
            const float pen = min_clear - sd;
            V3 p_proj = bq + bn * min_clear;
            const V3 disp = p_proj - prev_pos_[i];
            const V3 tang = disp - bn * dot3(disp, bn);
            const float tlen = len3(tang);
            if (tlen > 1.0e-6f && mu_kin > 0.0f) {
              p_proj = (tlen <= mu_stat * pen)
                           ? (p_proj - tang)
                           : (p_proj - tang * (std::min(tlen, mu_kin * pen) / tlen));
              V3 bq2{}, bn2{}; float sd2 = 0.0f;
              if (body_grid_.query_closest(p_proj, bq2, bn2, sd2) && sd2 < min_clear) p_proj = bq2 + bn2 * min_clear;
            }
            pos_[i] = p_proj;
          }
        }
      }, kParContactChunk);
    }

    bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
      for (size_t i = b; i < e; ++i) {
        vel_[i] = (has_pins && pin_mask[i] != 0u) ? V3{} : ((pos_[i] - prev_pos_[i]) * (inv_sub_dt * drag));
      }
    }, kParVertChunk);
  }

  recompute_vertex_normals();
  evaluate_strain_wrinkle_and_pressure(has_last_body_grid_ ? &body_grid_ : nullptr);

  if (config_.enable_analytical_wrinkle_synthesis && config_.apply_analytical_wrinkle_normals) {
    bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
      for (size_t i = b; i < e; ++i) {
        const float amp = field_.vertex_analytical_wrinkle_amp_m[i], lw = field_.vertex_wrinkle_wavelength_m[i];
        if (amp <= 1.0e-5f || lw <= 1.0e-4f) continue;
        const V3 n = normals_[i], comp_dir = norm3(cross3(n, field_.vertex_principal_tension_dir[i]));
        const float kw = (2.0f * kPi) / lw;
        const float slope = clampf((amp * kw * std::sin(kw * dot3(rest_pos_[i], comp_dir))) * -1.0f, -0.65f, 0.65f);
        normals_[i] = norm3(n - comp_dir * slope);
      }
    }, kParVertChunk);
  }

  last_wall_time_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
}

// ============================================================================
// 7. Triangle Strain Tensor, Wrinkle Field & Laplace Contact Pressure
// ============================================================================

void FabricMechanicsSolver::evaluate_strain_wrinkle_and_pressure(const BodyContactGrid* body_grid) {
  const size_t nv = pos_.size(), nt = tris_.size();
  float c11 = 0.0f, c22 = 0.0f, c12 = 0.0f;
  compute_orthotropic_c(spec_, c11, c22, c12);
  const float k_warp = std::max(1.0f, spec_.k_warp_n_m), k_weft = std::max(1.0f, spec_.k_weft_n_m);
  const float k_shear = std::max(0.5f, spec_.k_shear_n_m);
  const float wet_soft = clampf(spec_.wet_bend_softening_01, 0.0f, 0.85f);
  const float min_clear = std::max(0.0004f, spec_.thickness_m * config_.contact_clearance_scale);

  bs::parallel_for_range(0u, nt, [&](size_t b, size_t e) {
    for (size_t ti = b; ti < e; ++ti) {
      const RestTriangle& rt = tris_[ti];
      const V3 e1 = pos_[rt.i1] - pos_[rt.i0], e2 = pos_[rt.i2] - pos_[rt.i0];
      const V3 fu = e1 * rt.b00 + e2 * rt.b10, fv = e1 * rt.b01 + e2 * rt.b11;
      const float cuu = dot3(fu, fu), cvv = dot3(fv, fv), cuv = dot3(fu, fv);
      const float euu = 0.5f * (cuu - 1.0f), evv = 0.5f * (cvv - 1.0f), euv = 0.5f * cuv;
      const float lam_u = std::sqrt(std::max(1.0e-8f, cuu)), lam_v = std::sqrt(std::max(1.0e-8f, cvv));

      const float tr_h = 0.5f * (euu + evv), df_h = 0.5f * (euu - evv);
      const float rad = std::sqrt(df_h * df_h + euv * euv);
      const float eps1 = tr_h + rad, eps2 = tr_h - rad;
      const float theta = 0.5f * std::atan2(2.0f * euv, euu - evv);
      const float c1 = std::cos(theta), s1 = std::sin(theta);

      float deu = 0.0f, dev = 0.0f, sju = 0.0f, tju = 0.0f, sjv = 0.0f, tjv = 0.0f;
      const float etau = safe_hencky_strain(lam_u, deu), etav = safe_hencky_strain(lam_v, dev);
      eval_j_curve_axial(lam_u, k_warp, spec_.j_curve_lock_strain, spec_.j_curve_power, spec_.j_curve_gain, sju, tju);
      eval_j_curve_axial(lam_v, k_weft, spec_.j_curve_lock_strain, spec_.j_curve_power, spec_.j_curve_gain, sjv, tjv);
      const float suu = (c11 * etau + c12 * etav) * deu + sju, svv = (c12 * etau + c22 * etav) * dev + sjv;
      const float suv = k_shear * cuv;
      const float savg = 0.5f * (suu + svv), sdf = 0.5f * (suu - svv), srad = std::sqrt(sdf * sdf + suv * suv);
      const float t1 = savg + srad, t2 = savg - srad;

      const float wt = (wetness_01_[rt.i0] + wetness_01_[rt.i1] + wetness_01_[rt.i2]) * (1.0f / 3.0f);
      const float k_avg_b = 0.5f * (k_warp + k_weft);
      const float b_wr = clampf(std::sqrt(k_warp / k_avg_b), 0.72f, 1.32f);
      const float b_fr = clampf(std::sqrt(k_weft / k_avg_b), 0.72f, 1.32f);
      const float wu_c = s1 * s1, wv_c = c1 * c1;
      const FabricHysteresisProfile hp_d = eval_fabric_hysteresis_profile(spec_.preset);
      const float b_eff_dir = spec_.bending_rigidity_n_m * (wu_c * b_wr + wv_c * b_fr) *
                              (1.0f - hp_d.bend_bias_soft * (4.0f * wu_c * wv_c)) * (1.0f - wet_soft * wt);
      float lam_w = 0.0f, amp_w = 0.0f;
      eval_buckling_wavelength_and_amp(b_eff_dir, char_length_m_,
                                       std::max({std::fabs(t1), std::fabs(t2), 4.0f}), eps2,
                                       spec_.buckling_strain_threshold, lam_w, amp_w);

      TriangleStrainSample ts{};
      ts.e_uu = euu; ts.e_vv = evv; ts.e_uv = euv;
      ts.warp_stretch = lam_u; ts.weft_stretch = lam_v;
      ts.principal_strain_1 = eps1; ts.principal_strain_2 = eps2;
      ts.principal_tension_dir = norm3(fu * c1 + fv * s1);
      ts.principal_compression_dir = norm3(fv * c1 - fu * s1);
      ts.tension_1_n_m = t1; ts.tension_2_n_m = t2;
      ts.area_ratio = (rt.rest_area > 1.0e-10f) ? (0.5f * len3(cross3(e1, e2)) / rt.rest_area) : 1.0f;
      ts.wrinkle_wavelength_m = lam_w; ts.predicted_wrinkle_amp_m = amp_w;
      ts.is_buckled = (eps2 < (spec_.buckling_strain_threshold * -1.0f)) ? 1u : 0u;
      field_.triangles[ti] = ts;
    }
  }, kParElemChunk);

  bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      float ws = 0.0f, e1s = 0.0f, e2s = 0.0f, t1s = 0.0f, t2s = 0.0f, lws = 0.0f, lww = 0.0f, aws = 0.0f;
      V3 d1_acc{}; uint8_t buckled = 0u;
      for (uint32_t k = vert_tri_offsets_[i]; k < vert_tri_offsets_[i + 1u]; ++k) {
        const uint32_t tid = vert_tri_ids_[k];
        const float a = tris_[tid].rest_area;
        const TriangleStrainSample& ts = field_.triangles[tid];
        ws += a; e1s += ts.principal_strain_1 * a; e2s += ts.principal_strain_2 * a;
        t1s += ts.tension_1_n_m * a; t2s += ts.tension_2_n_m * a; aws += ts.predicted_wrinkle_amp_m * a;
        if (ts.is_buckled != 0u) { buckled = 1u; lws += ts.wrinkle_wavelength_m * a; lww += a; }
        V3 d1 = ts.principal_tension_dir;
        if (dot3(d1, d1_acc) < 0.0f) d1 = neg3(d1);
        d1_acc = d1_acc + d1 * a;
      }
      const float inv_w = (ws > 1.0e-10f) ? (1.0f / ws) : 0.0f;
      const V3 n_i = normals_[i];
      const V3 d1_raw = (len3(d1_acc) > 1.0e-6f) ? d1_acc : V3{0.0f, 1.0f, 0.0f};
      const V3 d1_tan = norm3(d1_raw - n_i * dot3(d1_raw, n_i)), d2_tan = norm3(cross3(n_i, d1_tan));

      const uint32_t nb_b = vert_nbr_offsets_[i], nb_e = vert_nbr_offsets_[i + 1u];
      float k1n = 0.0f, k1d = 0.0f, k2n = 0.0f, k2d = 0.0f, kmn = 0.0f, kmd = 0.0f;
      V3 navg{};
      for (uint32_t k = nb_b; k < nb_e; ++k) {
        const V3 pj = pos_[vert_nbr_ids_[k]]; navg = navg + pj;
        const V3 eij = pj - pos_[i];
        const float l2 = len2_3(eij);
        if (l2 < 1.0e-10f) continue;
        const float kap = ((2.0f * dot3(eij, n_i)) / l2) * -1.0f;
        const V3 tg = eij - n_i * dot3(eij, n_i);
        const float tl = len3(tg);
        if (tl > 1.0e-7f) {
          const V3 th = tg * (1.0f / tl);
          const float w1 = dot3(th, d1_tan) * dot3(th, d1_tan), w2 = dot3(th, d2_tan) * dot3(th, d2_tan);
          k1n += w1 * kap; k1d += w1; k2n += w2 * kap; k2d += w2;
        }
        kmn += kap; kmd += 1.0f;
      }
      const float k1 = (k1d > 1.0e-6f) ? (k1n / k1d) : 0.0f, k2 = (k2d > 1.0e-6f) ? (k2n / k2d) : 0.0f;
      const float lap_rel = (nb_e > nb_b) ? dot3(pos_[i] - navg * (1.0f / static_cast<float>(nb_e - nb_b)), n_i) : 0.0f;

      float pen_mm = 0.0f, geom_lift = 0.0f;
      uint8_t in_contact = 0u;
      if (body_grid != nullptr) {
        V3 bq{}, bn{}; float sd = 0.0f;
        if (body_grid->query_closest(pos_[i], bq, bn, sd)) {
          if (sd < min_clear) pen_mm = (min_clear - sd) * 1000.0f;
          const float rg = std::max(min_clear, rest_body_gap_m_[i]);
          geom_lift = std::max(0.0f, sd - rg);
          if (sd <= rg + 0.0045f) in_contact = 1u;
        }
      } else {
        geom_lift = std::fabs(lap_rel);
      }

      float p_kpa = 0.0f;
      if (body_grid == nullptr || in_contact != 0u) {
        p_kpa = std::max(0.0f, std::max(0.0f, t1s * inv_w) * k1 + std::max(0.0f, t2s * inv_w) * k2) * 1.0e-3f;
      }
      const float aw_ana = aws * inv_w;
      const float active_amp = (mode_ == SimulationFidelityMode::OfflineExact) ? geom_lift : aw_ana;
      const bool wrk = (mode_ == SimulationFidelityMode::OfflineExact)
                           ? (geom_lift > 0.0005f || (buckled != 0u && std::fabs(lap_rel) > 0.00025f))
                           : (buckled != 0u && aw_ana > 0.0004f);

      field_.vertex_principal_strain_1[i] = e1s * inv_w;
      field_.vertex_principal_strain_2[i] = e2s * inv_w;
      field_.vertex_principal_tension_dir[i] = d1_tan;
      field_.vertex_wrinkle_wavelength_m[i] = (lww > 1.0e-10f) ? (lws / lww) : 0.0f;
      field_.vertex_wrinkle_amplitude_m[i] = active_amp;
      field_.vertex_geometric_wrinkle_amp_m[i] = geom_lift;
      field_.vertex_analytical_wrinkle_amp_m[i] = aw_ana;
      field_.vertex_normal_curvature_inv_m[i] = (kmd > 0.0f) ? (kmn / kmd) : 0.0f;
      field_.vertex_laplacian_relief_m[i] = lap_rel;
      field_.vertex_contact_pressure_kpa[i] = p_kpa;
      field_.vertex_penetration_mm[i] = pen_mm;
      field_.vertex_in_contact[i] = in_contact;
      field_.vertex_is_wrinkled[i] = wrk ? 1u : 0u;
    }
  }, kParContactChunk);
}

// ============================================================================
// 8. Summary Diagnostics Report & Mesh Export
// ============================================================================

FabricMechanicsReport FabricMechanicsSolver::evaluate_diagnostics() const noexcept {
  FabricMechanicsReport rep{};
  rep.mode = mode_; rep.wall_time_ms = last_wall_time_ms_;
  if (!initialized_) return rep;

  const size_t nv = pos_.size(), nt = tris_.size();
  double tot_a = 0.0, comp_a = 0.0, nu_num = 0.0, nu_den = 0.0;
  for (size_t ti = 0u; ti < nt; ++ti) {
    const TriangleStrainSample& ts = field_.triangles[ti];
    const double a = static_cast<double>(tris_[ti].rest_area);
    tot_a += a;
    rep.max_warp_strain = std::max(rep.max_warp_strain, ts.warp_stretch - 1.0f);
    rep.max_weft_strain = std::max(rep.max_weft_strain, ts.weft_stretch - 1.0f);
    rep.max_shear_strain = std::max(rep.max_shear_strain, std::fabs(ts.e_uv));
    rep.max_principal_strain_1 = std::max(rep.max_principal_strain_1, ts.principal_strain_1);
    rep.min_principal_strain_2 = std::min(rep.min_principal_strain_2, ts.principal_strain_2);
    if (ts.is_buckled != 0u) comp_a += a;
    auto acc_nu = [&](float la, float lt) noexcept {
      if (la > 1.02f && lt < 0.995f && lt > 0.25f) {
        const float nl = (std::log(lt) / std::log(la)) * -1.0f;
        if (std::isfinite(nl) && nl > 0.0f && nl < 1.0f) { nu_num += static_cast<double>(nl) * a; nu_den += a; }
      }
    };
    acc_nu(ts.warp_stretch, ts.weft_stretch);
    acc_nu(ts.weft_stretch, ts.warp_stretch);
  }
  rep.compressed_area_fraction = (tot_a > 1.0e-12) ? static_cast<float>(comp_a / tot_a) : 0.0f;
  rep.measured_poisson_ratio = (nu_den > 1.0e-12) ? static_cast<float>(nu_num / nu_den) : 0.0f;

  double wrk_sum = 0.0, lam_sum = 0.0, p_sum = 0.0, pen_sum = 0.0;
  uint32_t lam_cnt = 0u, p_cnt = 0u;
  for (size_t i = 0u; i < nv; ++i) {
    if (!is_finite3(pos_[i])) rep.non_finite_vertex_count += 1u;
    if (!is_finite3(normals_[i]) || std::fabs(len3(normals_[i]) - 1.0f) > 1.0e-3f) rep.invalid_normal_count += 1u;
    const float amp_mm = field_.vertex_wrinkle_amplitude_m[i] * 1000.0f;
    rep.peak_wrinkle_amplitude_mm = std::max(rep.peak_wrinkle_amplitude_mm, amp_mm);
    rep.peak_geometric_wrinkle_mm = std::max(rep.peak_geometric_wrinkle_mm, field_.vertex_geometric_wrinkle_amp_m[i] * 1000.0f);
    if (field_.vertex_is_wrinkled[i] != 0u) {
      rep.wrinkle_vertex_count += 1u; wrk_sum += static_cast<double>(amp_mm);
      if (field_.vertex_wrinkle_wavelength_m[i] > 1.0e-4f) {
        lam_sum += static_cast<double>(field_.vertex_wrinkle_wavelength_m[i] * 1000.0f); lam_cnt += 1u;
      }
    }
    const float pk = field_.vertex_contact_pressure_kpa[i];
    if (field_.vertex_in_contact[i] != 0u || (!has_last_body_grid_ && pk > 0.0f)) {
      p_sum += static_cast<double>(pk); p_cnt += 1u;
      rep.peak_contact_pressure_kpa = std::max(rep.peak_contact_pressure_kpa, pk);
    }
    rep.max_penetration_mm = std::max(rep.max_penetration_mm, field_.vertex_penetration_mm[i]);
    pen_sum += static_cast<double>(field_.vertex_penetration_mm[i]);
  }
  rep.mean_wrinkle_amplitude_mm = (rep.wrinkle_vertex_count > 0u) ? static_cast<float>(wrk_sum / rep.wrinkle_vertex_count) : 0.0f;
  rep.mean_wrinkle_wavelength_mm = (lam_cnt > 0u) ? static_cast<float>(lam_sum / lam_cnt) : 0.0f;
  rep.mean_contact_pressure_kpa = (p_cnt > 0u) ? static_cast<float>(p_sum / p_cnt) : 0.0f;
  rep.mean_penetration_mm = (nv > 0u) ? static_cast<float>(pen_sum / static_cast<double>(nv)) : 0.0f;
  return rep;
}

bool FabricMechanicsSolver::export_deformed_mesh(anatomy::ProceduralBoneMesh& out_mesh) const {
  if (!initialized_) return false;
  const size_t nv = pos_.size();
  out_mesh.positions.resize(nv * 3u); out_mesh.normals.resize(nv * 3u);
  for (size_t i = 0u; i < nv; ++i) {
    out_mesh.positions[i * 3u] = pos_[i].x; out_mesh.positions[i * 3u + 1u] = pos_[i].y; out_mesh.positions[i * 3u + 2u] = pos_[i].z;
    out_mesh.normals[i * 3u] = normals_[i].x; out_mesh.normals[i * 3u + 1u] = normals_[i].y; out_mesh.normals[i * 3u + 2u] = normals_[i].z;
  }
  out_mesh.indices = indices_;
  if (!rest_uv_.empty()) out_mesh.vertex_uv = rest_uv_;
  return true;
}

}  // namespace bs::physics
