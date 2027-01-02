// SPDX-License-Identifier: AGPL-3.0-only
#include "physics/cloth_wetting_solver.h"

#include <algorithm>
#include <array>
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
constexpr float kDeg2Rad = kPi / 180.0f;
constexpr uint32_t kTriHashSize = 2048u;
constexpr uint32_t kTriHashMask = kTriHashSize - 1u;

struct V3 { float x = 0.0f, y = 0.0f, z = 0.0f; };
inline V3 to_v3(const std::array<float, 3>& a) noexcept { return {a[0], a[1], a[2]}; }
inline std::array<float, 3> to_a3(const V3& v) noexcept { return {v.x, v.y, v.z}; }
inline V3 operator+(const V3& a, const V3& b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 operator-(const V3& a, const V3& b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 operator*(const V3& a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
inline V3 neg3(const V3& v) noexcept { return {-v.x, -v.y, -v.z}; }
inline float dot3(const V3& a, const V3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross3(const V3& a, const V3& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float len2_3(const V3& a) noexcept { return std::max(0.0f, dot3(a, a)); }
inline float len3(const V3& a) noexcept { return std::sqrt(len2_3(a)); }
inline V3 safe_norm3(const V3& a, const V3& fb) noexcept {
  const float l = len3(a);
  if (l > 1e-7f && std::isfinite(l)) return a * (1.0f / l);
  const float lf = len3(fb);
  return (lf > 1e-7f && std::isfinite(lf)) ? (fb * (1.0f / lf)) : V3{0.0f, 1.0f, 0.0f};
}
inline float clampf(float v, float lo, float hi) noexcept { return std::isfinite(v) ? std::clamp(v, lo, hi) : lo; }
inline float clamp01(float v) noexcept { return clampf(v, 0.0f, 1.0f); }
inline float lerpf(float a, float b, float t) noexcept { return a + (b - a) * clamp01(t); }
inline float smoothstep01(float e0, float e1, float x) noexcept {
  const float t = clamp01((x - e0) / std::max(1e-6f, e1 - e0));
  return t * t * (3.0f - 2.0f * t);
}
inline float sphere_vol(float r) noexcept { const float rc = std::max(0.0f, r); return (4.0f / 3.0f) * kPi * rc * rc * rc; }
inline float sphere_rad(float v) noexcept { return std::cbrt(std::max(0.0f, v) * 3.0f / (4.0f * kPi)); }
inline uint8_t to_u8(float x) noexcept { return static_cast<uint8_t>(std::clamp(std::lround(clamp01(x) * 255.0f), 0L, 255L)); }

inline std::array<int32_t, 3> cell_coord(const V3& p, float ic) noexcept {
  return {static_cast<int32_t>(std::floor(p.x * ic)),
          static_cast<int32_t>(std::floor(p.y * ic)),
          static_cast<int32_t>(std::floor(p.z * ic))};
}
inline uint32_t hash_cell(int32_t x, int32_t y, int32_t z, uint32_t mask) noexcept {
  return ((static_cast<uint32_t>(x) * 73856093u) ^ (static_cast<uint32_t>(y) * 19349663u) ^
          (static_cast<uint32_t>(z) * 83492791u)) & mask;
}

V3 closest_pt_tri(const V3& p, const V3& a, const V3& b, const V3& c, std::array<float, 3>& bary) noexcept {
  const V3 ab = b - a, ac = c - a, ap = p - a;
  const float d1 = dot3(ab, ap), d2 = dot3(ac, ap);
  if (d1 <= 0.0f && d2 <= 0.0f) { bary = {1.0f, 0.0f, 0.0f}; return a; }
  const V3 bp = p - b; const float d3 = dot3(ab, bp), d4 = dot3(ac, bp);
  if (d3 >= 0.0f && d4 <= d3) { bary = {0.0f, 1.0f, 0.0f}; return b; }
  const float vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
    const float v = d1 / std::max(1e-12f, d1 - d3); bary = {1.0f - v, v, 0.0f}; return a + ab * v;
  }
  const V3 cp = p - c; const float d5 = dot3(ab, cp), d6 = dot3(ac, cp);
  if (d6 >= 0.0f && d5 <= d6) { bary = {0.0f, 0.0f, 1.0f}; return c; }
  const float vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
    const float w = d2 / std::max(1e-12f, d2 - d6); bary = {1.0f - w, 0.0f, w}; return a + ac * w;
  }
  const float va = d3 * d6 - d5 * d4;
  if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
    const float w = (d4 - d3) / std::max(1e-12f, (d4 - d3) + (d5 - d6));
    bary = {0.0f, 1.0f - w, w}; return b + (c - b) * w;
  }
  const float inv = 1.0f / std::max(1e-12f, va + vb + vc), v = vb * inv, w = vc * inv;
  bary = {std::max(0.0f, 1.0f - v - w), std::max(0.0f, v), std::max(0.0f, w)};
  return a + ab * v + ac * w;
}

/// Smooth van Genuchten-Kirchhoff capillary imbibition potential Phi_c(S).
inline float capillary_potential(float sat) noexcept {
  const float s = clamp01(sat);
  return s * std::sqrt(s) * (0.90f + 0.55f * s);
}

/// Finite-slab Kubelka-Munk reflectance R(d) and transmittance T(d).
inline void evaluate_km_slab(float sigma_s, float sigma_k, float d, float& out_r, float& out_t) noexcept {
  const float s_d = std::max(0.0f, sigma_s * d);
  if (s_d <= 1e-7f) { out_r = 0.0f; out_t = std::exp(-std::max(0.0f, sigma_k * d)); return; }
  const float a = 1.0f + std::max(0.0f, sigma_k) / std::max(sigma_s, 1e-6f);
  const float b = std::sqrt(std::max(0.0f, a * a - 1.0f)), x = b * s_d;
  if (x < 1e-3f) { const float dn = 1.0f + s_d; out_r = s_d / dn; out_t = 1.0f / dn; return; }
  if (x > 36.0f) { out_r = clamp01(a - b); out_t = 0.0f; return; }
  const float sh = std::sinh(x), ch = std::cosh(x), dn = std::max(1e-12f, a * sh + b * ch);
  out_r = clamp01(sh / dn); out_t = clamp01(b / dn);
}

struct BodyTriGrid {
  float cell_size = 0.02f;
  std::vector<uint32_t> cell_start, cell_end, tri_ids, large_tris;
  std::vector<std::array<int32_t, 3>> cell_coords;
};

BodyTriGrid build_body_tri_grid(const BioFluidSurfaceMesh& mesh) {
  BodyTriGrid g{};
  const size_t nv = mesh.positions.size(), nt = mesh.indices.size() / 3u;
  g.cell_start.assign(kTriHashSize, 0u); g.cell_end.assign(kTriHashSize, 0u);
  if (nv == 0u || nt == 0u) return g;
  double esum = 0.0; size_t valid = 0u;
  for (size_t t = 0u; t < nt; ++t) {
    const uint32_t i0 = mesh.indices[t * 3u], i1 = mesh.indices[t * 3u + 1u], i2 = mesh.indices[t * 3u + 2u];
    if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
    const V3 p0 = to_v3(mesh.positions[i0]), p1 = to_v3(mesh.positions[i1]), p2 = to_v3(mesh.positions[i2]);
    esum += std::max({std::max({p0.x, p1.x, p2.x}) - std::min({p0.x, p1.x, p2.x}),
                      std::max({p0.y, p1.y, p2.y}) - std::min({p0.y, p1.y, p2.y}),
                      std::max({p0.z, p1.z, p2.z}) - std::min({p0.z, p1.z, p2.z})});
    ++valid;
  }
  g.cell_size = clampf(((valid > 0u) ? static_cast<float>(esum / static_cast<double>(valid)) : 0.015f) * 1.6f, 0.010f, 0.080f);
  const float ic = 1.0f / g.cell_size;
  struct Ref { uint32_t h, tid; std::array<int32_t, 3> cc; };
  std::vector<Ref> refs; refs.reserve(nt * 2u);
  for (size_t t = 0u; t < nt; ++t) {
    const uint32_t i0 = mesh.indices[t * 3u], i1 = mesh.indices[t * 3u + 1u], i2 = mesh.indices[t * 3u + 2u];
    if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
    const V3 p0 = to_v3(mesh.positions[i0]), p1 = to_v3(mesh.positions[i1]), p2 = to_v3(mesh.positions[i2]);
    const auto c0 = cell_coord({std::min({p0.x, p1.x, p2.x}), std::min({p0.y, p1.y, p2.y}), std::min({p0.z, p1.z, p2.z})}, ic);
    const auto c1 = cell_coord({std::max({p0.x, p1.x, p2.x}), std::max({p0.y, p1.y, p2.y}), std::max({p0.z, p1.z, p2.z})}, ic);
    if (static_cast<int64_t>(c1[0] - c0[0] + 1) * (c1[1] - c0[1] + 1) * (c1[2] - c0[2] + 1) > 64) {
      g.large_tris.push_back(static_cast<uint32_t>(t)); continue;
    }
    for (int32_t x = c0[0]; x <= c1[0]; ++x)
      for (int32_t y = c0[1]; y <= c1[1]; ++y)
        for (int32_t z = c0[2]; z <= c1[2]; ++z)
          refs.push_back({hash_cell(x, y, z, kTriHashMask), static_cast<uint32_t>(t), {x, y, z}});
  }
  std::vector<uint32_t> cnt(kTriHashSize, 0u);
  for (const auto& r : refs) cnt[r.h] += 1u;
  uint32_t run = 0u;
  for (uint32_t h = 0u; h < kTriHashSize; ++h) { g.cell_start[h] = run; run += cnt[h]; g.cell_end[h] = run; }
  g.tri_ids.resize(refs.size()); g.cell_coords.resize(refs.size());
  std::vector<uint32_t> cur = g.cell_start;
  for (const auto& r : refs) { const uint32_t p = cur[r.h]++; g.tri_ids[p] = r.tid; g.cell_coords[p] = r.cc; }
  return g;
}

const BioFluidSurfaceMesh* find_surface_mesh(const BioFluidSolver& solver, uint32_t sid) noexcept {
  for (const auto& s : solver.surfaces()) if (s.surface_id == sid) return &s;
  return nullptr;
}

inline void sync_vertex_vol(
    size_t i,
    double total_v,
    const std::vector<float>& vmax_arr,
    std::vector<double>& pore_d,
    std::vector<double>& ov_d,
    std::vector<float>& pore_f,
    std::vector<float>& ov_f,
    std::vector<float>& sat_f) noexcept {
  const double vmax = static_cast<double>(vmax_arr[i]);
  const double clamped = std::max(0.0, total_v);
  pore_d[i] = std::min(clamped, vmax);
  ov_d[i] = std::max(0.0, clamped - vmax);
  pore_f[i] = static_cast<float>(pore_d[i]);
  ov_f[i] = static_cast<float>(ov_d[i]);
  sat_f[i] = clamp01(static_cast<float>(pore_d[i] / vmax));
}

}  // namespace

// 1. Textile Presets, Catalog Rheology Bridge & Standalone Evaluators

TextileWettingMaterial make_textile_wetting_material(TextilePresetKind preset) noexcept {
  static constexpr TextileWettingMaterial kPresets[6] = {
      {TextilePresetKind::ElastaneSwimsuit, 0.190f, 0.00045f, 0.48f, 0.38f, 2.6e-5f, 54.0f,
       2.2e-11f, 1.6e-11f, 0.70f, 0.85f, 0.32f, 1.54f, 10500.0f, {0.92f, 0.93f, 0.95f}, 0.68f, 0.09f, 0.68f, 0.74f},
      {TextilePresetKind::CottonJersey,     0.180f, 0.00055f, 0.68f, 0.95f, 3.2e-5f, 28.0f,
       5.4e-11f, 4.5e-11f, 0.78f, 1.35f, 0.55f, 1.55f, 16000.0f, {0.82f, 0.80f, 0.78f}, 0.78f, 0.13f, 0.50f, 0.46f},
      {TextilePresetKind::LinenWoven,       0.210f, 0.00060f, 0.60f, 0.72f, 3.8e-5f, 32.0f,
       5.6e-11f, 3.5e-11f, 0.74f, 1.15f, 0.42f, 1.55f, 15000.0f, {0.84f, 0.79f, 0.70f}, 0.80f, 0.15f, 0.28f, 0.50f},
      {TextilePresetKind::DenimTwill,       0.410f, 0.00145f, 0.44f, 1.15f, 1.8e-5f, 42.0f,
       1.1e-11f, 8.5e-12f, 0.84f, 0.42f, 0.25f, 1.55f, 32000.0f, {0.16f, 0.24f, 0.38f}, 0.84f, 0.22f, 0.03f, 0.42f},
      {TextilePresetKind::MedicalGauze,     0.095f, 0.00080f, 0.84f, 1.40f, 5.5e-5f, 18.0f,
       1.4e-10f, 1.2e-10f, 0.82f, 2.40f, 0.65f, 1.54f,  9500.0f, {0.96f, 0.96f, 0.95f}, 0.82f, 0.14f, 0.55f, 0.55f},
      {TextilePresetKind::SilkSatin,        0.075f, 0.00022f, 0.36f, 0.18f, 1.5e-5f, 36.0f,
       1.9e-11f, 1.35e-11f, 0.62f, 1.05f, 0.60f, 1.54f, 12000.0f, {0.94f, 0.90f, 0.86f}, 0.34f, 0.06f, 0.78f, 0.66f},
  };
  const uint32_t idx = static_cast<uint32_t>(preset);
  return (idx < 6u) ? kPresets[idx] : kPresets[0];
}

BioFluidRheology make_biofluid_rheology_from_props(const bs::BioFluidMaterialProps& props, uint32_t species_id) noexcept {
  BioFluidRheology r{};
  r.species_id = (species_id != 0u) ? species_id : (100u + static_cast<uint32_t>(props.kind));
  r.rest_density_kg_m3 = clampf(props.density_kg_m3, 800.0f, 1500.0f);
  r.viscosity_zero_pa_s = clampf(props.zero_shear_viscosity_pa_s, 1e-4f, 200.0f);
  r.viscosity_inf_pa_s = clampf(props.inf_shear_viscosity_pa_s, 1e-4f, r.viscosity_zero_pa_s);
  r.carreau_lambda_s = clampf(props.carreau_relaxation_s, 0.0f, 60.0f);
  r.carreau_power_n = clampf(props.power_law_index_n, 0.1f, 1.2f);
  r.carreau_yasuda_a = clampf(props.yasuda_exponent_a, 0.2f, 6.0f);
  r.surface_tension_n_m = clampf(props.surface_tension_n_m, 0.015f, 0.12f);
  r.contact_angle_deg = clampf(props.skin_contact_angle_deg, 8.0f, 150.0f);
  const bool visco = (props.elastic_modulus_pa > 0.05f && props.spinnbarkeit_m > 0.008f);
  r.max_filament_length_m = visco ? clampf(props.spinnbarkeit_m, 0.005f, 0.30f) : 0.0f;
  r.extensional_relaxation_s = visco ? clampf(0.06f + 0.18f * props.carreau_relaxation_s + 2.8f * props.spinnbarkeit_m, 0.015f, 1.20f) : 0.0f;
  r.evaporation_rate_m_s = clampf(props.evaporation_rate_01 * 1.6e-7f, 0.0f, 5.0e-7f);
  return r;
}

BioFluidRheology make_biofluid_rheology_from_kind(
    bs::BioFluidKind kind, uint32_t species_id, const bs::BioFluidStateMod& mod) noexcept {
  return make_biofluid_rheology_from_props(bs::evaluate_biofluid_material(kind, mod), species_id);
}

ClothWetOpticsSample evaluate_wet_cloth_optics(
    const TextileWettingMaterial& mat, float saturation_01, float overflow_thickness_m,
    const ClothLiquidOpticsProps& liq) noexcept {
  ClothWetOpticsSample out{};
  const float sat = clamp01(saturation_01), h_ov = std::max(0.0f, overflow_thickness_m);
  const float n_f = clampf(mat.fiber_ior, 1.25f, 1.80f), n_l = clampf(liq.ior, 1.15f, n_f - 0.02f);
  const float num = n_f - n_l, den = std::max(0.05f, n_f - 1.0f);
  out.sigma_s_ratio = clampf((num * num) / (den * den), 0.02f, 1.0f);

  const float ss_dry = std::max(100.0f, mat.dry_scattering_sigma_s);
  const float ss_wet = ss_dry * (1.0f - sat * (1.0f - out.sigma_s_ratio));
  out.effective_sigma_s = ss_wet;

  const float y_dry = clampf(0.2126f * mat.dry_albedo_rgb[0] + 0.7152f * mat.dry_albedo_rgb[1] + 0.0722f * mat.dry_albedo_rgb[2], 0.04f, 0.98f);
  const float sigma_k = ss_dry * (((1.0f - y_dry) * (1.0f - y_dry)) / std::max(0.08f, 2.0f * y_dry));
  const float d = std::max(5.0e-5f, mat.thickness_m);

  float r_dry = 0.0f, t_dry = 0.0f, r_wet = 0.0f, t_wet = 0.0f;
  evaluate_km_slab(ss_dry, sigma_k, d, r_dry, t_dry);
  evaluate_km_slab(ss_wet, sigma_k, d, r_wet, t_wet);

  // Twomey TIR darkening + index-matched white-cotton pearlescent reflectance & optical transmission gain.
  const float r_int = sat * clampf(1.0f - 1.0f / (n_l * n_l), 0.0f, 0.65f);
  const float r_tw = ((1.0f - 0.04f * sat) * (1.0f - r_int) * r_wet) / std::max(0.15f, 1.0f - r_int * r_wet);
  const float raw_sc = clampf(r_tw / std::max(0.05f, r_dry), 0.25f, 1.0f);
  const float sat_dark = std::pow(sat, 0.75f);
  const float white_w = smoothstep01(0.85f, 0.94f, y_dry);
  const float clear_w = smoothstep01(0.76f, 0.92f, std::min(liq.tint_rgb[0], std::min(liq.tint_rgb[1], liq.tint_rgb[2])));
  const float base_dark = std::max(clampf(mat.wet_albedo_darkening_min, 0.30f, 0.95f), lerpf(mat.wet_albedo_darkening_min, raw_sc, 0.55f));
  const float target_dark = clampf(base_dark + 0.11f * white_w * clear_w, 0.30f, 0.88f);
  out.wet_albedo_scale = lerpf(1.0f, target_dark, sat_dark);

  const float tint_blend = 0.92f * sat_dark;
  for (size_t c = 0u; c < 3u; ++c) {
    out.wet_albedo_rgb[c] = clamp01(mat.dry_albedo_rgb[c] * out.wet_albedo_scale * lerpf(1.0f, clampf(liq.tint_rgb[c], 0.02f, 1.0f), tint_blend));
  }
  const float t_gain = std::max(0.0f, t_wet - t_dry);
  out.wet_translucency_01 = clampf((t_wet + 0.38f * white_w * t_gain) * lerpf(0.12f, 1.22f, std::pow(sat, 1.15f)), 0.0f, clamp01(mat.translucency_wet_max));

  const float ov_film = clamp01(h_ov / 0.00025f);
  const float gloss_t = clamp01(smoothstep01(0.15f, 0.90f, sat) + 0.25f * ov_film);
  out.wet_roughness = lerpf(clampf(mat.dry_roughness, 0.05f, 1.0f), clampf(mat.wet_roughness_min, 0.03f, mat.dry_roughness), gloss_t);
  out.wet_clearcoat_01 = clamp01(0.68f * smoothstep01(0.32f, 0.98f, sat) + 0.32f * ov_film);
  return out;
}

float evaluate_laplace_cling_pressure_pa(
    const TextileWettingMaterial& mat, const BioFluidRheology& rheo, float sat_01,
    float gap_m, float min_gap_m, float rupture_gap_m) noexcept {
  const float sat = clamp01(sat_01), h_rup = std::max(min_gap_m * 2.0f, rupture_gap_m);
  if (sat <= 1e-6f || gap_m >= h_rup) return 0.0f;
  const float cos_eff = std::max(0.0f, 0.5f * (std::cos(clampf(mat.fiber_contact_angle_deg, 0.0f, 180.0f) * kDeg2Rad) +
                                               std::cos(clampf(rheo.contact_angle_deg, 0.0f, 180.0f) * kDeg2Rad)));
  if (cos_eff <= 1e-5f) return 0.0f;
  const float p = (2.0f * std::max(0.0f, rheo.surface_tension_n_m) * cos_eff / std::max(std::max(1e-5f, min_gap_m), gap_m)) * sat;
  return p * ((gap_m <= 0.002f) ? 1.0f : clamp01(1.0f - smoothstep01(0.002f, h_rup, gap_m)));
}

// 2. ClothWettingSolver Lifecycle, Registration & Topology Build

ClothWettingSolver::ClothWettingSolver(const ClothWettingConfig& config)
    : config_(config), material_(make_textile_wetting_material(TextilePresetKind::ElastaneSwimsuit)) {
  fallback_species_ = {make_aqueous_rheology(), {1.333f, {0.96f, 0.985f, 1.00f}}};
  static constexpr ClothLiquidOpticsProps kPresetOpt[6] = {
      {1.333f, {0.96f, 0.985f, 1.00f}}, {1.345f, {0.96f, 0.92f, 0.74f}},
      {1.390f, {0.52f, 0.040f, 0.04f}}, {1.342f, {0.95f, 0.96f, 0.98f}},
      {1.345f, {0.95f, 0.960f, 0.98f}}, {1.375f, {0.72f, 0.60f, 0.36f}},
  };
  for (uint32_t id = 1u; id <= 6u; ++id) {
    register_rheology(make_biofluid_rheology(static_cast<BioFluidPreset>(id)), kPresetOpt[id - 1u]);
  }
}

template <typename RangeFn>
void ClothWettingSolver::run_parallel_range(size_t b, size_t e, RangeFn&& fn, size_t min_chunk) const {
  if (e <= b) return;
  if (thread_count_ == 1u || (e - b) <= min_chunk) { fn(b, e); return; }
  bs::parallel_for_range(b, e, std::forward<RangeFn>(fn), min_chunk);
}

void ClothWettingSolver::set_material(const TextileWettingMaterial& material) {
  material_ = material;
  const float h_max = material_.max_liquid_depth_m();
  for (size_t i = 0u; i < nv_; ++i) {
    max_pore_volume_m3_[i] = std::max(1e-11f, vertex_area_m2_[i] * h_max);
    dry_mass_kg_[i] = material_.dry_areal_mass_kg_m2 * vertex_area_m2_[i];
    sync_vertex_vol(i, liquid_vol_d_[i] + overflow_vol_d_[i], max_pore_volume_m3_,
                    liquid_vol_d_, overflow_vol_d_, liquid_volume_m3_, overflow_volume_m3_, saturation_01_);
  }
  rebuild_edge_permeabilities();
  refresh_mechanics_and_optics();
}

void ClothWettingSolver::register_rheology(const BioFluidRheology& rheology, const ClothLiquidOpticsProps& optics) {
  for (auto& e : species_table_) if (e.rheology.species_id == rheology.species_id) { e = {rheology, optics}; return; }
  species_table_.push_back({rheology, optics});
}

uint32_t ClothWettingSolver::register_fluid_kind(
    bs::BioFluidKind kind, uint32_t species_id, const bs::BioFluidStateMod& mod, BioFluidSolver* fluid_solver) {
  const bs::BioFluidMaterialProps props = bs::evaluate_biofluid_material(kind, mod);
  const BioFluidRheology rheo = make_biofluid_rheology_from_props(props, species_id);
  register_rheology(rheo, {props.ior, props.base_tint_rgb});
  if (fluid_solver != nullptr) fluid_solver->register_rheology(rheo);
  return rheo.species_id;
}

const BioFluidRheology& ClothWettingSolver::get_rheology(uint32_t species_id) const noexcept {
  for (const auto& e : species_table_) if (e.rheology.species_id == species_id) return e.rheology;
  return fallback_species_.rheology;
}
const ClothLiquidOpticsProps& ClothWettingSolver::get_liquid_optics(uint32_t species_id) const noexcept {
  for (const auto& e : species_table_) if (e.rheology.species_id == species_id) return e.optics;
  return fallback_species_.optics;
}

bool ClothWettingSolver::attach_cloth_mesh(
    const bs::anatomy::ProceduralBoneMesh& cloth_mesh, const TextileWettingMaterial& material) {
  const size_t nv = cloth_mesh.positions.size() / 3u, nt = cloth_mesh.indices.size() / 3u;
  if (nv == 0u || nt == 0u || cloth_mesh.positions.size() != nv * 3u) return false;
  material_ = material; nv_ = nv; indices_ = cloth_mesh.indices;

  rest_positions_.resize(nv); positions_.resize(nv); prev_positions_.resize(nv);
  velocities_.assign(nv, {0.0f, 0.0f, 0.0f}); normals_.resize(nv);
  warp_dirs_.assign(nv, {0.0f, 1.0f, 0.0f}); weft_dirs_.assign(nv, {1.0f, 0.0f, 0.0f});
  for (size_t i = 0u; i < nv; ++i) {
    rest_positions_[i] = positions_[i] = prev_positions_[i] = {
        cloth_mesh.positions[i * 3u], cloth_mesh.positions[i * 3u + 1u], cloth_mesh.positions[i * 3u + 2u]};
  }
  base_vertex_ao_ = (cloth_mesh.vertex_ao.size() == nv) ? cloth_mesh.vertex_ao : std::vector<uint8_t>(nv, 255u);

  vertex_area_m2_.assign(nv, 0.0f);
  std::vector<V3> nacc(nv, {0.0f, 0.0f, 0.0f}), wacc(nv, {0.0f, 0.0f, 0.0f}), facc(nv, {0.0f, 0.0f, 0.0f});
  const bool has_uv = (cloth_mesh.vertex_uv.size() == nv * 2u), has_nrm = (cloth_mesh.normals.size() == nv * 3u);
  struct UEdge { uint64_t key; float half_cot; };
  std::vector<UEdge> raw_edges; raw_edges.reserve(nt * 3u);

  for (size_t t = 0u; t < nt; ++t) {
    const uint32_t i0 = indices_[t * 3u], i1 = indices_[t * 3u + 1u], i2 = indices_[t * 3u + 2u];
    if (i0 >= nv || i1 >= nv || i2 >= nv || i0 == i1 || i1 == i2 || i2 == i0) continue;
    const V3 p0 = to_v3(positions_[i0]), p1 = to_v3(positions_[i1]), p2 = to_v3(positions_[i2]);
    const V3 e01 = p1 - p0, e02 = p2 - p0, cr = cross3(e01, e02);
    const float da = len3(cr), a3 = (0.5f * da) / 3.0f;
    vertex_area_m2_[i0] += a3; vertex_area_m2_[i1] += a3; vertex_area_m2_[i2] += a3;
    nacc[i0] = nacc[i0] + cr; nacc[i1] = nacc[i1] + cr; nacc[i2] = nacc[i2] + cr;
    if (has_uv) {
      const float u0 = cloth_mesh.vertex_uv[i0 * 2u], v0 = cloth_mesh.vertex_uv[i0 * 2u + 1u];
      const float du1 = cloth_mesh.vertex_uv[i1 * 2u] - u0, dv1 = cloth_mesh.vertex_uv[i1 * 2u + 1u] - v0;
      const float du2 = cloth_mesh.vertex_uv[i2 * 2u] - u0, dv2 = cloth_mesh.vertex_uv[i2 * 2u + 1u] - v0;
      const float det = du1 * dv2 - du2 * dv1;
      if (std::fabs(det) > 1e-10f) {
        const float id = 1.0f / det, wt = std::max(1e-8f, 0.5f * da);
        const V3 dp_du = (e01 * dv2 - e02 * dv1) * id, dp_dv = (e02 * du1 - e01 * du2) * id;
        const V3 wn = safe_norm3(config_.uv_warp_along_u ? dp_du : dp_dv, {0.0f, 1.0f, 0.0f}) * wt;
        const V3 fn = safe_norm3(config_.uv_warp_along_u ? dp_dv : dp_du, {1.0f, 0.0f, 0.0f}) * wt;
        wacc[i0] = wacc[i0] + wn; wacc[i1] = wacc[i1] + wn; wacc[i2] = wacc[i2] + wn;
        facc[i0] = facc[i0] + fn; facc[i1] = facc[i1] + fn; facc[i2] = facc[i2] + fn;
      }
    }
    auto pe = [&](uint32_t a, uint32_t b, const V3& pa, const V3& pb, const V3& pc) {
      const V3 ca = pa - pc, cb = pb - pc;
      const float sl = len3(cross3(ca, cb));
      const float hc = 0.5f * clampf((sl > 1e-10f) ? (dot3(ca, cb) / sl) : 0.0f, 0.0f, 12.0f);
      raw_edges.push_back({(static_cast<uint64_t>(std::min(a, b)) << 32u) | std::max(a, b), hc});
    };
    pe(i0, i1, p0, p1, p2); pe(i1, i2, p1, p2, p0); pe(i2, i0, p2, p0, p1);
  }

  const V3 def_w = safe_norm3(to_v3(config_.default_warp_axis), {0.0f, 1.0f, 0.0f});
  for (size_t i = 0u; i < nv; ++i) {
    vertex_area_m2_[i] = std::max(vertex_area_m2_[i], 1e-8f);
    const V3 n = safe_norm3(
        has_nrm ? V3{cloth_mesh.normals[i * 3u], cloth_mesh.normals[i * 3u + 1u], cloth_mesh.normals[i * 3u + 2u]} : nacc[i],
        {0.0f, 1.0f, 0.0f});
    normals_[i] = to_a3(n);
    V3 w = wacc[i];
    if (!has_uv || len2_3(w) < 1e-12f) {
      w = def_w - n * dot3(def_w, n);
      if (len2_3(w) < 1e-4f) w = V3{1.0f, 0.0f, 0.0f} - n * n.x;
      if (len2_3(w) < 1e-4f) w = V3{0.0f, 0.0f, 1.0f} - n * n.z;
    } else {
      w = w - n * dot3(w, n);
    }
    const V3 wu = safe_norm3(w, {1.0f, 0.0f, 0.0f});
    V3 fu = safe_norm3(cross3(n, wu), {0.0f, 0.0f, 1.0f});
    if (has_uv && len2_3(facc[i]) > 1e-12f && dot3(fu, facc[i]) < 0.0f) fu = neg3(fu);
    warp_dirs_[i] = to_a3(wu); weft_dirs_[i] = to_a3(fu);
  }

  std::sort(raw_edges.begin(), raw_edges.end(), [](const UEdge& a, const UEdge& b) { return a.key < b.key; });
  struct DEdge { uint64_t key; float csum; };
  std::vector<DEdge> dir_edges; dir_edges.reserve(raw_edges.size() * 2u);
  std::vector<uint32_t> comp(nv);
  for (uint32_t i = 0u; i < static_cast<uint32_t>(nv); ++i) comp[i] = i;
  auto find_c = [&](uint32_t x) noexcept { while (comp[x] != x) { comp[x] = comp[comp[x]]; x = comp[x]; } return x; };
  is_boundary_.assign(nv, 0u);
  for (size_t i = 0u; i < raw_edges.size(); ) {
    const uint64_t k = raw_edges[i].key; float cs = 0.0f; uint32_t inc = 0u;
    while (i < raw_edges.size() && raw_edges[i].key == k) { cs += raw_edges[i].half_cot; ++inc; ++i; }
    const uint32_t u = static_cast<uint32_t>(k >> 32u), v = static_cast<uint32_t>(k & 0xFFFFFFFFu);
    if (inc == 1u) { is_boundary_[u] = 1u; is_boundary_[v] = 1u; }
    const uint32_t ru = find_c(u), rv = find_c(v); if (ru != rv) comp[ru] = rv;
    dir_edges.push_back({(static_cast<uint64_t>(u) << 32u) | v, cs});
    dir_edges.push_back({(static_cast<uint64_t>(v) << 32u) | u, cs});
  }
  if (nv >= 16u && nv <= 24000u) {
    constexpr float kIpc = 1.0f / 0.0025f; std::vector<std::vector<uint32_t>> pg(kTriHashSize); std::vector<uint64_t> pk;
    for (size_t i = 0u; i < nv; ++i) { const auto c = cell_coord(to_v3(positions_[i]), kIpc); pg[hash_cell(c[0], c[1], c[2], kTriHashMask)].push_back(static_cast<uint32_t>(i)); }
    for (uint32_t u = 0u; u < static_cast<uint32_t>(nv); ++u) {
      const uint32_t cu = find_c(u); const V3 pu = to_v3(positions_[u]), nu = to_v3(normals_[u]); const auto cc = cell_coord(pu, kIpc); uint32_t bv = u; float bd2 = 4.84e-6f;
      for (int32_t dx = -1; dx <= 1; ++dx) for (int32_t dy = -1; dy <= 1; ++dy) for (int32_t dz = -1; dz <= 1; ++dz)
        for (uint32_t v : pg[hash_cell(cc[0] + dx, cc[1] + dy, cc[2] + dz, kTriHashMask)]) if (find_c(v) != cu) { const float d2 = len2_3(to_v3(positions_[v]) - pu); if (d2 > 2.5e-9f && d2 < bd2 && dot3(nu, to_v3(normals_[v])) > 0.35f) { bd2 = d2; bv = v; } }
      if (bv != u) pk.push_back((static_cast<uint64_t>(std::min(u, bv)) << 32u) | std::max(u, bv));
    }
    std::sort(pk.begin(), pk.end()); pk.erase(std::unique(pk.begin(), pk.end()), pk.end());
    for (uint64_t k : pk) { const uint32_t u = static_cast<uint32_t>(k >> 32u), v = static_cast<uint32_t>(k & 0xFFFFFFFFu); dir_edges.push_back({(static_cast<uint64_t>(u) << 32u) | v, 0.35f}); dir_edges.push_back({(static_cast<uint64_t>(v) << 32u) | u, 0.35f}); }
  }
  std::sort(dir_edges.begin(), dir_edges.end(), [](const DEdge& a, const DEdge& b) { return a.key < b.key; });

  adj_offsets_.assign(nv + 1u, 0u);
  for (const auto& e : dir_edges) adj_offsets_[static_cast<uint32_t>(e.key >> 32u) + 1u] += 1u;
  for (size_t i = 0u; i < nv; ++i) adj_offsets_[i + 1u] += adj_offsets_[i];
  const size_t ne = dir_edges.size();
  adj_neighbors_.resize(ne); adj_rev_slot_.assign(ne, 0u);
  adj_edge_len_.resize(ne); adj_edge_width_.resize(ne); adj_k_eff_m2_.resize(ne);
  std::vector<uint32_t> wp = adj_offsets_;
  for (const auto& e : dir_edges) {
    const uint32_t u = static_cast<uint32_t>(e.key >> 32u), v = static_cast<uint32_t>(e.key & 0xFFFFFFFFu), sl = wp[u]++;
    adj_neighbors_[sl] = v;
    const float d = std::max(1e-5f, len3(to_v3(positions_[v]) - to_v3(positions_[u])));
    adj_edge_len_[sl] = d; adj_edge_width_[sl] = clampf(e.csum * d, 0.0f, d * 2.5f);
  }
  for (uint32_t u = 0u; u < static_cast<uint32_t>(nv); ++u) {
    for (uint32_t sl = adj_offsets_[u]; sl < adj_offsets_[u + 1u]; ++sl) {
      const uint32_t v = adj_neighbors_[sl];
      const auto it = std::lower_bound(adj_neighbors_.begin() + static_cast<ptrdiff_t>(adj_offsets_[v]),
                                       adj_neighbors_.begin() + static_cast<ptrdiff_t>(adj_offsets_[v + 1u]), u);
      adj_rev_slot_[sl] = static_cast<uint32_t>(std::distance(adj_neighbors_.begin(), it));
    }
  }
  for (uint32_t u = 0u; u < static_cast<uint32_t>(nv); ++u) {
    float ws = 0.0f;
    for (uint32_t sl = adj_offsets_[u]; sl < adj_offsets_[u + 1u]; ++sl) ws += adj_edge_width_[sl];
    if (ws < 1e-8f) {
      for (uint32_t sl = adj_offsets_[u]; sl < adj_offsets_[u + 1u]; ++sl) {
        const float wfb = clampf(0.5f * (vertex_area_m2_[u] + vertex_area_m2_[adj_neighbors_[sl]]) / adj_edge_len_[sl], 1e-5f, adj_edge_len_[sl] * 1.5f);
        adj_edge_width_[sl] = adj_edge_width_[adj_rev_slot_[sl]] = wfb;
      }
    }
  }

  // Default top-edge waistband pinning along -g_hat.
  is_pinned_.assign(nv, 0u);
  const V3 up_hat = neg3(safe_norm3(to_v3(config_.gravity_m_s2), {0.0f, -1.0f, 0.0f}));
  float min_h = std::numeric_limits<float>::max(), max_h = -std::numeric_limits<float>::max();
  for (size_t i = 0u; i < nv; ++i) { const float h = dot3(to_v3(positions_[i]), up_hat); min_h = std::min(min_h, h); max_h = std::max(max_h, h); }
  const float span_h = max_h - min_h;
  for (size_t i = 0u; i < nv; ++i) {
    if (is_boundary_[i] != 0u && (span_h <= 0.005f || dot3(to_v3(positions_[i]), up_hat) >= max_h - 0.08f * span_h)) is_pinned_[i] = 1u;
  }

  const float h_max = material_.max_liquid_depth_m();
  max_pore_volume_m3_.resize(nv); dry_mass_kg_.resize(nv);
  for (size_t i = 0u; i < nv; ++i) {
    max_pore_volume_m3_[i] = std::max(1e-11f, vertex_area_m2_[i] * h_max);
    dry_mass_kg_[i] = material_.dry_areal_mass_kg_m2 * vertex_area_m2_[i];
  }
  liquid_vol_d_.assign(nv, 0.0); overflow_vol_d_.assign(nv, 0.0);
  liquid_volume_m3_.assign(nv, 0.0f); overflow_volume_m3_.assign(nv, 0.0f);
  saturation_01_.assign(nv, 0.0f); absorbed_species_id_.assign(nv, 0u); hem_drip_cooldown_s_.assign(nv, 0.0f);
  added_mass_kg_.assign(nv, 0.0f); cling_adhesion_pa_.assign(nv, 0.0f); cling_force_n_.assign(nv, 0.0f);
  effective_bend_scale_.assign(nv, 1.0f); gravity_sag_m_.assign(nv, {0.0f, 0.0f, 0.0f});
  skin_gap_m_.assign(nv, config_.resting_skin_gap_m); prev_skin_gap_m_.assign(nv, config_.resting_skin_gap_m);
  nearest_body_vertex_.assign(nv, 0u); was_in_skin_contact_.assign(nv, 0u); filament_spawned_vertex_.assign(nv, 0u);
  wet_albedo_scale_.assign(nv, 1.0f); wet_albedo_rgb_.assign(nv, material_.dry_albedo_rgb);
  wet_translucency_01_.assign(nv, 0.0f); wet_roughness_.assign(nv, material_.dry_roughness); wet_clearcoat_01_.assign(nv, 0.0f);
  flux_out_d_.assign(ne, 0.0); total_out_d_.assign(nv, 0.0); next_total_vol_d_.assign(nv, 0.0);
  next_species_.assign(nv, 0u); sag_buf_a_.assign(nv, 0.0f); sag_buf_b_.assign(nv, 0.0f);
  filament_anchors_.clear(); anchor_surface_positions_.clear(); anchor_surface_registered_ = false; has_skin_proximity_ = false;

  rebuild_edge_permeabilities();
  reset_wetting_state();
  return true;
}

void ClothWettingSolver::rebuild_edge_permeabilities() {
  const float kw = std::max(1e-14f, material_.permeability_warp_m2), kf = std::max(1e-14f, material_.permeability_weft_m2);
  for (uint32_t u = 0u; u < static_cast<uint32_t>(nv_); ++u) {
    const V3 pu = to_v3(positions_[u]), wu = to_v3(warp_dirs_[u]), fu = to_v3(weft_dirs_[u]);
    for (uint32_t sl = adj_offsets_[u]; sl < adj_offsets_[u + 1u]; ++sl) {
      const uint32_t v = adj_neighbors_[sl];
      const V3 eh = safe_norm3(to_v3(positions_[v]) - pu, wu);
      const float cuw = dot3(eh, wu), cuf = dot3(eh, fu);
      const float ku = (kw * cuw * cuw + kf * cuf * cuf) / std::max(1e-6f, cuw * cuw + cuf * cuf);
      const float cvw = dot3(eh, to_v3(warp_dirs_[v])), cvf = dot3(eh, to_v3(weft_dirs_[v]));
      const float kv = (kw * cvw * cvw + kf * cvf * cvf) / std::max(1e-6f, cvw * cvw + cvf * cvf);
      adj_k_eff_m2_[sl] = 0.5f * (ku + kv);
    }
  }
}

void ClothWettingSolver::reset_wetting_state() {
  sim_time_s_ = 0.0;
  std::fill(liquid_vol_d_.begin(), liquid_vol_d_.end(), 0.0);
  std::fill(overflow_vol_d_.begin(), overflow_vol_d_.end(), 0.0);
  std::fill(liquid_volume_m3_.begin(), liquid_volume_m3_.end(), 0.0f);
  std::fill(overflow_volume_m3_.begin(), overflow_volume_m3_.end(), 0.0f);
  std::fill(saturation_01_.begin(), saturation_01_.end(), 0.0f);
  std::fill(absorbed_species_id_.begin(), absorbed_species_id_.end(), 0u);
  std::fill(hem_drip_cooldown_s_.begin(), hem_drip_cooldown_s_.end(), 0.0f);
  std::fill(added_mass_kg_.begin(), added_mass_kg_.end(), 0.0f);
  std::fill(cling_adhesion_pa_.begin(), cling_adhesion_pa_.end(), 0.0f);
  std::fill(cling_force_n_.begin(), cling_force_n_.end(), 0.0f);
  std::fill(effective_bend_scale_.begin(), effective_bend_scale_.end(), 1.0f);
  std::fill(gravity_sag_m_.begin(), gravity_sag_m_.end(), std::array<float, 3>{0.0f, 0.0f, 0.0f});
  std::fill(skin_gap_m_.begin(), skin_gap_m_.end(), config_.resting_skin_gap_m);
  std::fill(prev_skin_gap_m_.begin(), prev_skin_gap_m_.end(), config_.resting_skin_gap_m);
  std::fill(was_in_skin_contact_.begin(), was_in_skin_contact_.end(), 0u);
  std::fill(filament_spawned_vertex_.begin(), filament_spawned_vertex_.end(), 0u);
  has_skin_proximity_ = false;
  for (auto& a : filament_anchors_) a.occupied = false;
  total_injected_volume_m3_ = total_transferred_to_skin_m3_ = total_dripped_to_solver_m3_ = 0.0;
  total_filament_volume_spawned_m3_ = total_evaporated_volume_m3_ = 0.0;
  total_hem_drops_shed_ = total_filaments_spawned_ = 0u;
  refresh_mechanics_and_optics();
}

void ClothWettingSolver::recompute_normals() {
  const size_t nt = indices_.size() / 3u;
  std::vector<V3> nacc(nv_, {0.0f, 0.0f, 0.0f});
  for (size_t t = 0u; t < nt; ++t) {
    const uint32_t i0 = indices_[t * 3u], i1 = indices_[t * 3u + 1u], i2 = indices_[t * 3u + 2u];
    if (i0 >= nv_ || i1 >= nv_ || i2 >= nv_) continue;
    const V3 cr = cross3(to_v3(positions_[i1]) - to_v3(positions_[i0]), to_v3(positions_[i2]) - to_v3(positions_[i0]));
    nacc[i0] = nacc[i0] + cr; nacc[i1] = nacc[i1] + cr; nacc[i2] = nacc[i2] + cr;
  }
  for (size_t i = 0u; i < nv_; ++i) normals_[i] = to_a3(safe_norm3(nacc[i], to_v3(normals_[i])));
  for (size_t u = 0u; u < nv_; ++u) {
    const V3 pu = to_v3(positions_[u]);
    for (uint32_t sl = adj_offsets_[u]; sl < adj_offsets_[u + 1u]; ++sl)
      adj_edge_len_[sl] = std::max(1e-5f, len3(to_v3(positions_[adj_neighbors_[sl]]) - pu));
  }
}

bool ClothWettingSolver::update_cloth_positions(const std::vector<float>& positions_xyz, float dt_s) {
  if (positions_xyz.size() != nv_ * 3u) return false;
  const float inv_dt = (dt_s > 1e-6f) ? (1.0f / dt_s) : 0.0f;
  for (size_t i = 0u; i < nv_; ++i) {
    prev_positions_[i] = positions_[i];
    positions_[i] = {positions_xyz[i * 3u], positions_xyz[i * 3u + 1u], positions_xyz[i * 3u + 2u]};
    velocities_[i] = (inv_dt > 0.0f) ? to_a3((to_v3(positions_[i]) - to_v3(prev_positions_[i])) * inv_dt)
                                     : std::array<float, 3>{0.0f, 0.0f, 0.0f};
  }
  recompute_normals();
  return true;
}
bool ClothWettingSolver::update_cloth_positions(const bs::anatomy::ProceduralBoneMesh& m, float dt_s) {
  return update_cloth_positions(m.positions, dt_s);
}
bool ClothWettingSolver::set_pinned_vertices(const std::vector<uint8_t>& pinned_mask) {
  if (pinned_mask.size() != nv_) return false;
  is_pinned_ = pinned_mask; update_sag_displacement(); return true;
}

// 3. Deposition & Sources

bool ClothWettingSolver::deposit_vertex_volume(uint32_t vi, float volume_m3, uint32_t species_id) {
  if (vi >= nv_ || !(volume_m3 > 0.0f) || !std::isfinite(volume_m3)) return false;
  const uint32_t sp = (species_id != 0u) ? species_id : 1u;
  const double cur = liquid_vol_d_[vi] + overflow_vol_d_[vi], dv = static_cast<double>(volume_m3);
  if (absorbed_species_id_[vi] == 0u || dv >= cur * 0.5) absorbed_species_id_[vi] = sp;
  sync_vertex_vol(vi, cur + dv, max_pore_volume_m3_, liquid_vol_d_, overflow_vol_d_,
                  liquid_volume_m3_, overflow_volume_m3_, saturation_01_);
  total_injected_volume_m3_ += dv;
  return true;
}

bool ClothWettingSolver::deposit_at_point(
    const std::array<float, 3>& center_m, float radius_m, float volume_m3, uint32_t species_id) {
  if (nv_ == 0u || !(volume_m3 > 0.0f) || !std::isfinite(volume_m3)) return false;
  const V3 c = to_v3(center_m);
  const float rad = std::max(radius_m, 1e-4f), rad2 = rad * rad;
  std::vector<uint32_t> hits; std::vector<double> ws;
  double wsum = 0.0; float best_d2 = std::numeric_limits<float>::max(); uint32_t best_v = 0u;
  for (size_t i = 0u; i < nv_; ++i) {
    const float d2 = len2_3(to_v3(positions_[i]) - c);
    if (d2 < best_d2) { best_d2 = d2; best_v = static_cast<uint32_t>(i); }
    if (d2 <= rad2) {
      const double w = std::max(0.05, 1.0 - std::sqrt(static_cast<double>(d2)) / static_cast<double>(rad));
      hits.push_back(static_cast<uint32_t>(i)); ws.push_back(w); wsum += w;
    }
  }
  if (hits.empty()) { hits.push_back(best_v); ws.push_back(1.0); wsum = 1.0; }
  const uint32_t sp = (species_id != 0u) ? species_id : 1u;
  double rem = static_cast<double>(volume_m3);
  for (size_t k = 0u; k < hits.size(); ++k) {
    const double dv = (k + 1u == hits.size()) ? std::max(0.0, rem) : static_cast<double>(volume_m3) * (ws[k] / wsum);
    rem -= dv; if (dv <= 0.0) continue;
    const uint32_t vi = hits[k];
    const double cur = liquid_vol_d_[vi] + overflow_vol_d_[vi];
    if (absorbed_species_id_[vi] == 0u || dv >= cur * 0.5) absorbed_species_id_[vi] = sp;
    sync_vertex_vol(vi, cur + dv, max_pore_volume_m3_, liquid_vol_d_, overflow_vol_d_,
                    liquid_volume_m3_, overflow_volume_m3_, saturation_01_);
  }
  total_injected_volume_m3_ += static_cast<double>(volume_m3);
  return true;
}

double ClothWettingSolver::saturate_patch(
    const std::array<float, 3>& center_m, float radius_m, float target_sat, uint32_t species_id) {
  if (nv_ == 0u) return 0.0;
  const float tgt = clamp01(target_sat), rad2 = std::max(radius_m, 1e-4f) * std::max(radius_m, 1e-4f);
  const V3 c = to_v3(center_m); const uint32_t sp = (species_id != 0u) ? species_id : 1u;
  double added = 0.0;
  for (size_t i = 0u; i < nv_; ++i) {
    if (len2_3(to_v3(positions_[i]) - c) > rad2) continue;
    const double des = static_cast<double>(tgt) * static_cast<double>(max_pore_volume_m3_[i]);
    if (des > liquid_vol_d_[i]) {
      added += (des - liquid_vol_d_[i]);
      liquid_vol_d_[i] = des; liquid_volume_m3_[i] = static_cast<float>(des);
      saturation_01_[i] = clamp01(liquid_volume_m3_[i] / max_pore_volume_m3_[i]);
      absorbed_species_id_[i] = sp;
    }
  }
  total_injected_volume_m3_ += added;
  refresh_mechanics_and_optics();
  return added;
}

uint32_t ClothWettingSolver::add_liquid_source(ClothLiquidSource source) {
  source.source_id = (source.source_id == 0u) ? next_source_id_++ : source.source_id;
  next_source_id_ = std::max(next_source_id_, source.source_id + 1u);
  source.radius_m = std::max(1e-4f, source.radius_m);
  sources_.push_back(source);
  return source.source_id;
}
bool ClothWettingSolver::set_liquid_source_active(uint32_t sid, bool active) noexcept {
  for (auto& s : sources_) if (s.source_id == sid) { s.active = active; return true; }
  return false;
}
void ClothWettingSolver::apply_sources_step(float dt_s) {
  if (!(dt_s > 0.0f)) return;
  for (const auto& s : sources_) {
    if (!s.active || !(s.flow_rate_ml_s > 0.0f)) continue;
    const float vol = s.flow_rate_ml_s * 1e-6f * dt_s;
    if (vol > 0.0f) (void)deposit_at_point(s.position_m, s.radius_m, vol, s.species_id);
  }
}

// 4. Multi-Threaded Two-Pass Anisotropic Capillary Wicking & Gravity Drainage

void ClothWettingSolver::step_porous_transport(float dt_s) {
  if (nv_ == 0u || !(dt_s > 0.0f)) return;
  const V3 grav = to_v3(config_.gravity_m_s2);
  const float g_mag = len3(grav);
  const float cos_f = std::max(0.0f, std::cos(clampf(material_.fiber_contact_angle_deg, 0.0f, 180.0f) * kDeg2Rad));
  const float r_pore = std::max(2.0e-6f, material_.pore_radius_m), h_thick = std::max(5.0e-5f, material_.thickness_m);
  const float s_hold = clampf(material_.holding_saturation_01, 0.15f, 0.98f);
  const float inv_hspan = 1.0f / std::max(0.05f, 1.0f - s_hold), wick_sc = std::max(0.0f, material_.wicking_rate_scale);

  // Pass 1 (parallel): compute non-negative conservative outgoing edge fluxes per vertex.
  run_parallel_range(0u, nv_, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      const uint32_t eb = adj_offsets_[i], ee = adj_offsets_[i + 1u];
      const double v_pore = liquid_vol_d_[i], v_ov = overflow_vol_d_[i], v_tot = v_pore + v_ov;
      if (v_tot <= 1e-22) {
        for (uint32_t sl = eb; sl < ee; ++sl) flux_out_d_[sl] = 0.0;
        total_out_d_[i] = 0.0; continue;
      }
      const uint32_t sp = (absorbed_species_id_[i] != 0u) ? absorbed_species_id_[i] : 1u;
      const auto& rheo = get_rheology(sp);
      const float s_i = saturation_01_[i], phi_i = capillary_potential(s_i);
      const float p_c0 = (2.0f * std::max(0.005f, rheo.surface_tension_n_m) * cos_f) / r_pore;
      const float s_ex = std::max(0.0f, s_i - s_hold);
      const float h_ov_i = static_cast<float>(v_ov / static_cast<double>(vertex_area_m2_[i]));
      const float sn = clampf(s_ex * inv_hspan, 0.0f, 1.5f), kr_dr = 8.0f * sn * sn;
      const V3 pi = to_v3(positions_[i]);

      double sum_q = 0.0;
      for (uint32_t sl = eb; sl < ee; ++sl) {
        const uint32_t j = adj_neighbors_[sl];
        const float w_ij = adj_edge_width_[sl], el = adj_edge_len_[sl];
        if (w_ij <= 1e-12f || el <= 1e-7f) { flux_out_d_[sl] = 0.0; continue; }
        const float k_e = adj_k_eff_m2_[sl];
        double q_edge = 0.0;

        // (a) Anisotropic Washburn / Darcy + van Genuchten capillary imbibition flux
        const float s_j = saturation_01_[j];
        if (cos_f > 1e-5f && wick_sc > 0.0f && s_i > s_j + 1e-6f && s_j < 0.9999f) {
          const float dphi = std::max(0.0f, phi_i - capillary_potential(s_j));
          const float u_est = (k_e * p_c0 * dphi) / std::max(1e-6f, rheo.viscosity_zero_pa_s * el);
          const float mu_c = std::max(1e-5f, evaluate_carreau_yasuda_viscosity(rheo, clampf((4.0f * u_est) / r_pore, 0.0f, 12.0f)));
          q_edge += static_cast<double>(wick_sc) * static_cast<double>(k_e * h_thick / mu_c) *
                    static_cast<double>(w_ij / el) * static_cast<double>(p_c0 * dphi) * static_cast<double>(dt_s);
        }

        // (b) Gravity Darcy drainage (above holding capacity) + saturated Nusselt surface overflow
        if (s_ex > 1e-5f || h_ov_i > 1e-8f) {
          const float g_dir = dot3(grav, (to_v3(positions_[j]) - pi) * (1.0f / el));
          const float h_ov_j = static_cast<float>(overflow_vol_d_[j] / static_cast<double>(vertex_area_m2_[j]));
          const float g_eff = std::max(0.0f, g_dir) + ((h_ov_i > 1e-7f) ? (0.35f * g_mag * std::max(0.0f, h_ov_i - h_ov_j) / el) : 0.0f);
          if (g_eff > 1e-5f) {
            const float gd_dr = clampf((rheo.rest_density_kg_m3 * g_eff * std::max(h_ov_i, r_pore)) / std::max(rheo.viscosity_zero_pa_s, 1e-4f), 0.0f, 120.0f);
            const float mu_dr = std::max(1e-5f, evaluate_carreau_yasuda_viscosity(rheo, gd_dr));
            const float u_d = (g_dir > 0.0f && kr_dr > 0.0f) ? ((k_e * kr_dr * rheo.rest_density_kg_m3 * g_dir) / mu_dr) : 0.0f;
            const float u_f = (h_ov_i > 1e-8f) ? std::min(0.85f, (rheo.rest_density_kg_m3 * g_eff * h_ov_i * h_ov_i) / (3.0f * mu_dr)) : 0.0f;
            q_edge += static_cast<double>(u_d * h_thick + u_f * h_ov_i) * static_cast<double>(w_ij) * static_cast<double>(dt_s);
          }
        }
        flux_out_d_[sl] = q_edge; sum_q += q_edge;
      }

      const double max_out = 0.45 * v_tot;
      if (sum_q > max_out && sum_q > 1e-28) {
        const double sc = max_out / sum_q; double es = 0.0;
        for (uint32_t sl = eb; sl < ee; ++sl) { flux_out_d_[sl] *= sc; es += flux_out_d_[sl]; }
        total_out_d_[i] = es;
      } else {
        total_out_d_[i] = sum_q;
      }
    }
  }, 256u);

  // Pass 2 (parallel): conservatively gather incoming reverse-edge fluxes into each vertex.
  run_parallel_range(0u, nv_, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      const double stay = std::max(0.0, (liquid_vol_d_[i] + overflow_vol_d_[i]) - total_out_d_[i]);
      double acc = stay, best_c = stay; uint32_t best_sp = absorbed_species_id_[i];
      for (uint32_t sl = adj_offsets_[i]; sl < adj_offsets_[i + 1u]; ++sl) {
        const double iq = flux_out_d_[adj_rev_slot_[sl]];
        if (iq <= 0.0) continue;
        acc += iq;
        const uint32_t nb = adj_neighbors_[sl];
        if (iq > best_c && absorbed_species_id_[nb] != 0u) { best_c = iq; best_sp = absorbed_species_id_[nb]; }
      }
      next_total_vol_d_[i] = acc; next_species_[i] = (acc > 1e-22) ? best_sp : 0u;
    }
  }, 256u);

  const float dry_dr = std::max(0.0f, 1.0f - clamp01(config_.ambient_humidity_01)) * std::max(0.0f, config_.evaporation_scale);
  for (size_t i = 0u; i < nv_; ++i) {
    double vol = next_total_vol_d_[i]; const uint32_t sp = next_species_[i];
    if (config_.enable_evaporation && dry_dr > 0.0f && vol > 1e-22 && sp != 0u) {
      const auto& rheo = get_rheology(sp);
      if (rheo.evaporation_rate_m_s > 0.0f) {
        const float se = clamp01(static_cast<float>(vol / static_cast<double>(max_pore_volume_m3_[i])));
        const double ev = std::min(vol, static_cast<double>(vertex_area_m2_[i]) * static_cast<double>(rheo.evaporation_rate_m_s * dry_dr) *
                                        static_cast<double>(0.25f + 0.75f * se) * static_cast<double>(dt_s));
        vol = std::max(0.0, vol - ev); total_evaporated_volume_m3_ += ev;
      }
    }
    sync_vertex_vol(i, vol, max_pore_volume_m3_, liquid_vol_d_, overflow_vol_d_,
                    liquid_volume_m3_, overflow_volume_m3_, saturation_01_);
    absorbed_species_id_[i] = (vol > 1e-22) ? sp : 0u;
    if (hem_drip_cooldown_s_[i] > 0.0f) hem_drip_cooldown_s_[i] = std::max(0.0f, hem_drip_cooldown_s_[i] - dt_s);
  }
}

// 5. Skin Proximity, Overflow Transfer & Saturated Hem Dripping

void ClothWettingSolver::update_skin_proximity(const BioFluidSolver& fluid_solver, uint32_t body_surface_id) {
  const BioFluidSurfaceMesh* body = find_surface_mesh(fluid_solver, body_surface_id);
  if (body == nullptr || body->positions.empty() || body->indices.size() < 3u || nv_ == 0u) {
    has_skin_proximity_ = false; return;
  }
  const BodyTriGrid grid = build_body_tri_grid(*body);
  const float ic = 1.0f / grid.cell_size;
  const size_t bnv = body->positions.size(), bnt = body->indices.size() / 3u;

  run_parallel_range(0u, nv_, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      const V3 p = to_v3(positions_[i]); const auto cc = cell_coord(p, ic);
      float bd2 = std::numeric_limits<float>::max(); uint32_t bbv = 0u; bool found = false;
      auto test_tri = [&](uint32_t ti) {
        const uint32_t i0 = body->indices[ti * 3u], i1 = body->indices[ti * 3u + 1u], i2 = body->indices[ti * 3u + 2u];
        if (i0 >= bnv || i1 >= bnv || i2 >= bnv) return;
        std::array<float, 3> bary{};
        const V3 cp = closest_pt_tri(p, to_v3(body->positions[i0]), to_v3(body->positions[i1]), to_v3(body->positions[i2]), bary);
        const float d2 = len2_3(p - cp);
        if (d2 < bd2) {
          bd2 = d2; const uint32_t tv[3] = {i0, i1, i2};
          size_t km = (bary[1] > bary[0]) ? 1u : 0u; if (bary[2] > bary[km]) km = 2u;
          bbv = tv[km]; found = true;
        }
      };
      for (uint32_t lt : grid.large_tris) test_tri(lt);
      for (int32_t dx = -1; dx <= 1; ++dx)
        for (int32_t dy = -1; dy <= 1; ++dy)
          for (int32_t dz = -1; dz <= 1; ++dz) {
            const int32_t nx = cc[0] + dx, ny = cc[1] + dy, nz = cc[2] + dz;
            const uint32_t hk = hash_cell(nx, ny, nz, kTriHashMask);
            for (uint32_t s = grid.cell_start[hk]; s < grid.cell_end[hk]; ++s)
              if (grid.cell_coords[s][0] == nx && grid.cell_coords[s][1] == ny && grid.cell_coords[s][2] == nz) test_tri(grid.tri_ids[s]);
          }
      if (!found) for (size_t t = 0u; t < bnt; ++t) test_tri(static_cast<uint32_t>(t));
      skin_gap_m_[i] = found ? std::sqrt(bd2) : config_.resting_skin_gap_m;
      nearest_body_vertex_[i] = bbv;
    }
  }, 64u);
  has_skin_proximity_ = true;
}

double ClothWettingSolver::transfer_excess_to_skin(float dt_s, BioFluidSolver& fluid_solver, uint32_t body_surface_id) {
  if (!has_skin_proximity_ || body_surface_id == 0u || !(dt_s > 0.0f)) return 0.0;
  const float glim = std::max(0.001f, config_.skin_contact_gap_m);
  const float s_spill = lerpf(clampf(material_.holding_saturation_01, 0.15f, 0.98f), 1.0f, 0.55f);
  double total_x = 0.0;
  for (size_t i = 0u; i < nv_; ++i) {
    if (skin_gap_m_[i] > glim) continue;
    const double v_ov = overflow_vol_d_[i];
    const double v_pex = std::max(0.0, liquid_vol_d_[i] - static_cast<double>(s_spill) * static_cast<double>(max_pore_volume_m3_[i]));
    const double v_ex = v_ov + v_pex;
    if (v_ex <= 1e-16) continue;
    const uint32_t sp = (absorbed_species_id_[i] != 0u) ? absorbed_species_id_[i] : 1u;
    const float cw = clamp01(1.0f - skin_gap_m_[i] / glim);
    const float vf = 1.0f / (1.0f + 1.8f * std::sqrt(std::max(get_rheology(sp).viscosity_zero_pa_s, 0.001f)));
    const double xfer = std::min(v_ex, v_ov * static_cast<double>(1.0f - std::exp(-config_.skin_transfer_rate_inv_s * (1.5f + 1.5f * cw) * vf * dt_s)) +
                                       v_pex * static_cast<double>(1.0f - std::exp(-config_.skin_transfer_rate_inv_s * 0.55f * (0.4f + 0.6f * cw) * vf * dt_s)));
    const float act_f = static_cast<float>(xfer); const double act = static_cast<double>(act_f);
    if (act <= 1e-16) continue;
    if (fluid_solver.deposit_surface_vertex_volume(body_surface_id, nearest_body_vertex_[i], act_f, sp)) {
      sync_vertex_vol(i, (liquid_vol_d_[i] + overflow_vol_d_[i]) - act, max_pore_volume_m3_,
                      liquid_vol_d_, overflow_vol_d_, liquid_volume_m3_, overflow_volume_m3_, saturation_01_);
      if (liquid_vol_d_[i] + overflow_vol_d_[i] <= 1e-22) absorbed_species_id_[i] = 0u;
      total_x += act; total_transferred_to_skin_m3_ += act;
    }
  }
  return total_x;
}

double ClothWettingSolver::shed_hem_pendant_drops(float dt_s, BioFluidSolver& fluid_solver, uint32_t* drops_out) {
  (void)dt_s; if (drops_out != nullptr) *drops_out = 0u;
  const V3 grav = to_v3(config_.gravity_m_s2); const float gm = len3(grav);
  if (nv_ == 0u || gm < 0.05f) return 0.0;
  const V3 g_hat = grav * (1.0f / gm);
  const float s_hold = clampf(material_.holding_saturation_01, 0.15f, 0.98f);
  const float v_tgt = sphere_vol(std::max(0.0008f, config_.hem_drip_radius_m)), v_min = 0.22f * v_tgt;
  struct DC { float ex; uint32_t v; };
  std::vector<DC> cands; cands.reserve(nv_ / 4u + 8u);
  for (size_t i = 0u; i < nv_; ++i) {
    if (hem_drip_cooldown_s_[i] > 0.0f) continue;
    const float ex = overflow_volume_m3_[i] + std::max(0.0f, liquid_volume_m3_[i] - s_hold * max_pore_volume_m3_[i]);
    if (ex <= 1e-13f) continue;
    const V3 pi = to_v3(positions_[i]); float md = -1.0f;
    for (uint32_t sl = adj_offsets_[i]; sl < adj_offsets_[i + 1u]; ++sl)
      md = std::max(md, dot3((to_v3(positions_[adj_neighbors_[sl]]) - pi) * (1.0f / adj_edge_len_[sl]), g_hat));
    const bool free_h = (!has_skin_proximity_ || skin_gap_m_[i] > config_.skin_contact_gap_m) &&
                        (overflow_volume_m3_[i] > 1e-12f || saturation_01_[i] > 0.85f);
    if ((is_boundary_[i] != 0u && md < 0.30f) || md <= 0.06f || free_h) cands.push_back({ex, static_cast<uint32_t>(i)});
  }
  std::sort(cands.begin(), cands.end(), [](const DC& a, const DC& b) { return (a.ex != b.ex) ? (a.ex > b.ex) : (a.v < b.v); });

  auto vex = [&](uint32_t vi) noexcept -> double {
    return overflow_vol_d_[vi] + std::max(0.0, liquid_vol_d_[vi] - static_cast<double>(s_hold) * static_cast<double>(max_pore_volume_m3_[vi]));
  };
  auto take_v = [&](uint32_t vi, double amt) noexcept -> double {
    const double av = overflow_vol_d_[vi] + std::max(0.0, liquid_vol_d_[vi] - static_cast<double>(s_hold * 0.85f) * static_cast<double>(max_pore_volume_m3_[vi]));
    const double tk = std::min(amt, av); if (tk <= 0.0) return 0.0;
    sync_vertex_vol(vi, (liquid_vol_d_[vi] + overflow_vol_d_[vi]) - tk, max_pore_volume_m3_,
                    liquid_vol_d_, overflow_vol_d_, liquid_volume_m3_, overflow_volume_m3_, saturation_01_);
    if (liquid_vol_d_[vi] + overflow_vol_d_[vi] <= 1e-22) absorbed_species_id_[vi] = 0u;
    return tk;
  };
  double tot_d = 0.0; uint32_t cnt = 0u;
  for (const auto& c : cands) {
    const double sx = vex(c.v); if (sx <= 1e-13) continue;
    double nbx = 0.0;
    for (uint32_t sl = adj_offsets_[c.v]; sl < adj_offsets_[c.v + 1u]; ++sl) nbx += 0.5 * vex(adj_neighbors_[sl]);
    const double want = std::min(static_cast<double>(v_tgt), sx + nbx);
    if (want < static_cast<double>(v_min)) continue;
    const uint32_t sp = (absorbed_species_id_[c.v] != 0u) ? absorbed_species_id_[c.v] : 1u;
    double dr = take_v(c.v, std::min(want, sx));
    if (want - dr > 1e-14 && nbx > 1e-14) {
      const double fr = std::clamp((want - dr) / nbx, 0.0, 1.0);
      for (uint32_t sl = adj_offsets_[c.v]; sl < adj_offsets_[c.v + 1u]; ++sl) {
        const double tk = 0.5 * vex(adj_neighbors_[sl]) * fr;
        if (tk > 0.0) dr += take_v(adj_neighbors_[sl], tk);
      }
    }
    if (dr <= 1e-13) continue;
    hem_drip_cooldown_s_[c.v] = std::max(0.01f, config_.hem_drip_cooldown_s);
    const float rd = clampf(sphere_rad(static_cast<float>(dr)), 0.0004f, 0.012f);
    (void)fluid_solver.add_particle(to_a3(to_v3(positions_[c.v]) + g_hat * (rd + 0.002f)),
                                    to_a3(to_v3(velocities_[c.v]) + g_hat * 0.03f), static_cast<float>(dr), sp);
    tot_d += dr; total_dripped_to_solver_m3_ += dr; ++total_hem_drops_shed_; ++cnt;
  }
  if (drops_out != nullptr) *drops_out = cnt;
  return tot_d;
}

// 6. Real-Time Stepping & Fast-Forward Quasi-Steady Accumulation

void ClothWettingSolver::step(float dt_s, BioFluidSolver* fluid_solver, uint32_t body_surface_id) {
  if (nv_ == 0u || !(dt_s > 0.0f) || !std::isfinite(dt_s)) return;
  if (fluid_solver != nullptr && body_surface_id != 0u) update_skin_proximity(*fluid_solver, body_surface_id);
  const int n_sub = std::max(1, static_cast<int>(std::ceil(dt_s / std::max(1e-4f, config_.max_substep_dt_s))));
  const float sub_dt = dt_s / static_cast<float>(n_sub);
  for (int s = 0; s < n_sub; ++s) {
    apply_sources_step(sub_dt);
    step_porous_transport(sub_dt);
    if (fluid_solver != nullptr) {
      if (body_surface_id != 0u) (void)transfer_excess_to_skin(sub_dt, *fluid_solver, body_surface_id);
      (void)shed_hem_pendant_drops(sub_dt, *fluid_solver);
    }
    sim_time_s_ += static_cast<double>(sub_dt);
  }
  refresh_mechanics_and_optics(fluid_solver, body_surface_id);
}

FastForwardReport ClothWettingSolver::fast_forward_accumulation(
    float duration_s, BioFluidSolver* fluid_solver, uint32_t body_surface_id, uint32_t max_macro_steps) {
  FastForwardReport rep{};
  if (nv_ == 0u || !(duration_s > 0.0f) || !std::isfinite(duration_s)) return rep;
  if (fluid_solver != nullptr && body_surface_id != 0u) update_skin_proximity(*fluid_solver, body_surface_id);

  const double inj0 = total_injected_volume_m3_, evap0 = total_evaporated_volume_m3_;
  float min_len = 1.0f;
  for (float el : adj_edge_len_) if (el > 1e-5f) min_len = std::min(min_len, el);
  if (min_len > 0.5f) min_len = 0.01f;
  float min_mu = 0.05f;
  for (const auto& s : sources_) if (s.active && s.flow_rate_ml_s > 0.0f)
    min_mu = std::min(min_mu, std::max(1e-4f, get_rheology(s.species_id).viscosity_zero_pa_s));
  const float d_est = (std::max(material_.permeability_warp_m2, material_.permeability_weft_m2) *
                       (0.144f / std::max(2.0e-6f, material_.pore_radius_m)) * std::max(0.1f, material_.wicking_rate_scale)) / std::max(1e-4f, min_mu);
  const float dt_cfl = (0.25f * min_len * min_len) / std::max(1e-12f, d_est);
  const uint32_t n_steps = std::clamp(static_cast<uint32_t>(std::ceil(duration_s / std::max(0.05f, dt_cfl))),
                                      24u, std::clamp(max_macro_steps, 16u, 128u));
  const float macro_dt = duration_s / static_cast<float>(n_steps);

  // Precompute static cloth source vertex stencils once to eliminate redundant per-step scans.
  struct SrcStencil { std::vector<uint32_t> verts; std::vector<double> weights; float rate_m3_s; uint32_t sp; };
  std::vector<SrcStencil> stencils;
  for (const auto& src : sources_) {
    if (!src.active || !(src.flow_rate_ml_s > 0.0f)) continue;
    SrcStencil st{}; st.rate_m3_s = src.flow_rate_ml_s * 1e-6f; st.sp = (src.species_id != 0u) ? src.species_id : 1u;
    const V3 c = to_v3(src.position_m); const float r = std::max(1e-4f, src.radius_m), r2 = r * r;
    double wsum = 0.0; float bd2 = std::numeric_limits<float>::max(); uint32_t bv = 0u;
    for (size_t i = 0u; i < nv_; ++i) {
      const float d2 = len2_3(to_v3(positions_[i]) - c);
      if (d2 < bd2) { bd2 = d2; bv = static_cast<uint32_t>(i); }
      if (d2 <= r2) { const double w = std::max(0.05, 1.0 - std::sqrt(static_cast<double>(d2)) / r); st.verts.push_back(static_cast<uint32_t>(i)); st.weights.push_back(w); wsum += w; }
    }
    if (st.verts.empty()) { st.verts.push_back(bv); st.weights.push_back(1.0); wsum = 1.0; }
    for (double& w : st.weights) w /= wsum;
    stencils.push_back(std::move(st));
  }

  const BioFluidSurfaceMesh* body = (fluid_solver != nullptr && body_surface_id != 0u) ? find_surface_mesh(*fluid_solver, body_surface_id) : nullptr;
  const size_t bnv = (body != nullptr) ? body->positions.size() : 0u;
  std::vector<double> skin_acc(bnv, 0.0), hem_acc(nv_, 0.0);
  std::vector<uint32_t> skin_sp(bnv, 0u), hem_sp(nv_, 0u);
  const float glim = std::max(0.001f, config_.skin_contact_gap_m);
  const float s_spill = lerpf(clampf(material_.holding_saturation_01, 0.15f, 0.98f), 1.0f, 0.55f);
  const V3 grav = to_v3(config_.gravity_m_s2); const float gm = len3(grav);
  const V3 g_hat = safe_norm3(grav, {0.0f, -1.0f, 0.0f});

  std::vector<uint8_t> is_exit(nv_, 0u);
  for (size_t i = 0u; i < nv_; ++i) {
    const V3 pi = to_v3(positions_[i]); float md = -1.0f;
    for (uint32_t sl = adj_offsets_[i]; sl < adj_offsets_[i + 1u]; ++sl)
      md = std::max(md, dot3((to_v3(positions_[adj_neighbors_[sl]]) - pi) * (1.0f / adj_edge_len_[sl]), g_hat));
    if ((is_boundary_[i] != 0u && md < 0.30f) || md <= 0.06f) is_exit[i] = 1u;
  }

  for (uint32_t k = 0u; k < n_steps; ++k) {
    for (const auto& st : stencils) {
      const double vol = static_cast<double>(st.rate_m3_s) * static_cast<double>(macro_dt);
      double rem = vol;
      for (size_t m = 0u; m < st.verts.size(); ++m) {
        const double dv = (m + 1u == st.verts.size()) ? std::max(0.0, rem) : (vol * st.weights[m]);
        rem -= dv; if (dv <= 0.0) continue;
        const uint32_t vi = st.verts[m];
        const double cur = liquid_vol_d_[vi] + overflow_vol_d_[vi];
        if (absorbed_species_id_[vi] == 0u || dv >= cur * 0.5) absorbed_species_id_[vi] = st.sp;
        sync_vertex_vol(vi, cur + dv, max_pore_volume_m3_, liquid_vol_d_, overflow_vol_d_,
                        liquid_volume_m3_, overflow_volume_m3_, saturation_01_);
      }
      total_injected_volume_m3_ += vol;
    }
    step_porous_transport(macro_dt);

    for (size_t i = 0u; i < nv_; ++i) {
      const double v_ov = overflow_vol_d_[i];
      const double v_pex = std::max(0.0, liquid_vol_d_[i] - static_cast<double>(s_spill) * static_cast<double>(max_pore_volume_m3_[i]));
      const double v_ex = v_ov + v_pex;
      if (v_ex <= 1e-16) continue;
      const uint32_t sp = (absorbed_species_id_[i] != 0u) ? absorbed_species_id_[i] : 1u;
      if (body != nullptr && has_skin_proximity_ && skin_gap_m_[i] <= glim) {
        const float vf = 1.0f / (1.0f + 1.5f * std::sqrt(std::max(get_rheology(sp).viscosity_zero_pa_s, 0.001f)));
        const double tk = std::min(v_ex, v_ov * static_cast<double>(1.0f - std::exp(-config_.skin_transfer_rate_inv_s * vf * macro_dt)) +
                                         v_pex * static_cast<double>(1.0f - std::exp(-0.35f * config_.skin_transfer_rate_inv_s * vf * macro_dt)));
        if (tk > 1e-16) {
          sync_vertex_vol(i, (liquid_vol_d_[i] + overflow_vol_d_[i]) - tk, max_pore_volume_m3_,
                          liquid_vol_d_, overflow_vol_d_, liquid_volume_m3_, overflow_volume_m3_, saturation_01_);
          const uint32_t bv = nearest_body_vertex_[i];
          if (bv < bnv) { skin_acc[bv] += tk; skin_sp[bv] = sp; }
        }
      } else if (is_exit[i] != 0u && gm > 0.05f && v_ov > 1e-16) {
        const double tk = v_ov * 0.90;
        sync_vertex_vol(i, (liquid_vol_d_[i] + overflow_vol_d_[i]) - tk, max_pore_volume_m3_,
                        liquid_vol_d_, overflow_vol_d_, liquid_volume_m3_, overflow_volume_m3_, saturation_01_);
        hem_acc[i] += tk; hem_sp[i] = sp;
      }
    }
    sim_time_s_ += static_cast<double>(macro_dt);
  }

  double skin_dep = 0.0, floor_drp = 0.0;
  if (fluid_solver != nullptr) {
    struct FSite { std::array<float, 3> pos; double vol; uint32_t sp; };
    std::vector<FSite> fsites;
    if (body != nullptr && bnv > 0u) {
      std::vector<std::vector<uint32_t>> badj(bnv);
      for (size_t t = 0u; t < body->indices.size() / 3u; ++t) {
        const uint32_t a = body->indices[t * 3u], b = body->indices[t * 3u + 1u], c = body->indices[t * 3u + 2u];
        if (a < bnv && b < bnv && c < bnv) {
          badj[a].push_back(b); badj[a].push_back(c); badj[b].push_back(a); badj[b].push_back(c);
          badj[c].push_back(a); badj[c].push_back(b);
        }
      }
      const SurfaceWetnessField* bf = fluid_solver->find_surface_field(body_surface_id);
      for (size_t bv = 0u; bv < bnv; ++bv) {
        double rem = skin_acc[bv]; if (rem <= 1e-15) continue;
        const uint32_t sp = (skin_sp[bv] != 0u) ? skin_sp[bv] : 1u;
        uint32_t cur = static_cast<uint32_t>(bv);
        for (int hops = 0; hops < 64 && rem > 1e-15; ++hops) {
          const double ac = (bf != nullptr && cur < bf->vertex_area_m2.size()) ? static_cast<double>(bf->vertex_area_m2[cur]) : 1.0e-4;
          const double cv = (bf != nullptr && cur < bf->volume_m3.size()) ? static_cast<double>(bf->volume_m3[cur]) : 0.0;
          const double dep = std::min(rem, std::max(0.0, ac * 0.00038 - cv));
          if (dep > 1e-15 && fluid_solver->deposit_surface_vertex_volume(body_surface_id, cur, static_cast<float>(dep), sp)) {
            rem -= dep; skin_dep += dep; total_transferred_to_skin_m3_ += dep;
          }
          uint32_t bnb = cur; float bdr = 0.0f; const V3 pc = to_v3(body->positions[cur]);
          for (uint32_t nb : badj[cur]) { const float dr = dot3(to_v3(body->positions[nb]) - pc, g_hat); if (dr > bdr) { bdr = dr; bnb = nb; } }
          if (bnb == cur) break;
          cur = bnb;
        }
        if (rem > 1e-15) fsites.push_back({body->positions[cur], rem, sp});
      }
    }
    for (size_t i = 0u; i < nv_; ++i) if (hem_acc[i] > 1e-15) fsites.push_back({positions_[i], hem_acc[i], (hem_sp[i] != 0u) ? hem_sp[i] : 1u});
    if (!fsites.empty()) {
      const float fy = fluid_solver->config().floor_y_m; const bool hf = fluid_solver->config().enable_floor;
      std::vector<FSite> merged;
      for (const auto& s : fsites) {
        bool ok = false;
        for (auto& m : merged) {
          const float dx = s.pos[0] - m.pos[0], dz = s.pos[2] - m.pos[2];
          if (dx * dx + dz * dz < 0.04f * 0.04f && m.sp == s.sp) {
            const double nv_s = m.vol + s.vol;
            m.pos[0] = static_cast<float>((m.pos[0] * m.vol + s.pos[0] * s.vol) / nv_s);
            m.pos[1] = std::min(m.pos[1], s.pos[1]);
            m.pos[2] = static_cast<float>((m.pos[2] * m.vol + s.pos[2] * s.vol) / nv_s);
            m.vol = nv_s; ok = true; break;
          }
        }
        if (!ok) merged.push_back(s);
      }
      for (const auto& m : merged) {
        const float re = clampf(sphere_rad(static_cast<float>(m.vol)), 0.001f, 0.015f);
        const std::array<float, 3> pd = hf ? std::array<float, 3>{m.pos[0], fy + re * 0.85f, m.pos[2]}
                                           : std::array<float, 3>{m.pos[0], m.pos[1] - 0.005f, m.pos[2]};
        (void)fluid_solver->add_particle(pd, {0.0f, -0.55f, 0.0f}, static_cast<float>(m.vol), m.sp);
        floor_drp += m.vol; total_dripped_to_solver_m3_ += m.vol; ++total_hem_drops_shed_;
      }
      fluid_solver->step(0.02f);
    } else if (skin_dep > 0.0) {
      fluid_solver->step(0.01f);
    }
  } else {
    for (size_t i = 0u; i < nv_; ++i) if (hem_acc[i] > 1e-15) { floor_drp += hem_acc[i]; total_dripped_to_solver_m3_ += hem_acc[i]; }
  }

  refresh_mechanics_and_optics(fluid_solver, body_surface_id);
  const ClothWettingStats st = compute_stats();
  rep.simulated_duration_s = duration_s; rep.macro_steps_executed = n_steps;
  rep.injected_volume_m3 = total_injected_volume_m3_ - inj0; rep.cloth_held_volume_m3 = st.total_cloth_volume_m3;
  rep.transferred_to_skin_m3 = skin_dep; rep.dripped_to_floor_m3 = floor_drp;
  rep.evaporated_volume_m3 = total_evaporated_volume_m3_ - evap0;
  rep.max_saturation_01 = st.max_saturation_01; rep.soaked_patch_radius_m = st.equivalent_soaked_radius_m;
  rep.conservation_error_m3 = st.conservation_error_m3;
  return rep;
}

// 7. Garment Peeling FSI & Live Viscoelastic Filament Spawning

void ClothWettingSolver::ensure_cloth_anchor_surface(BioFluidSolver& fluid_solver) {
  const uint32_t psz = std::max<uint32_t>(4u, config_.max_cloth_filament_anchors);
  if (find_surface_mesh(fluid_solver, config_.cloth_anchor_surface_id) != nullptr &&
      anchor_surface_registered_ && filament_anchors_.size() == psz) return;
  filament_anchors_.assign(psz, ClothFilamentAnchor{});
  anchor_surface_positions_.assign(psz, (nv_ > 0u) ? positions_[0] : std::array<float, 3>{0.0f, 0.0f, 0.0f});
  if (find_surface_mesh(fluid_solver, config_.cloth_anchor_surface_id) == nullptr) {
    BioFluidSurfaceMesh am{}; am.surface_id = config_.cloth_anchor_surface_id;
    am.positions = anchor_surface_positions_; am.wettability_01 = 0.85f; am.porosity_01 = 0.0f;
    (void)fluid_solver.add_surface_mesh(std::move(am));
  }
  anchor_surface_registered_ = true;
}

void ClothWettingSolver::sync_cloth_anchor_surface(BioFluidSolver& fluid_solver, float dt_s) {
  if (!anchor_surface_registered_ || filament_anchors_.empty()) return;
  for (size_t s = 0u; s < filament_anchors_.size(); ++s)
    if (filament_anchors_[s].occupied && filament_anchors_[s].cloth_vertex < nv_)
      anchor_surface_positions_[s] = positions_[filament_anchors_[s].cloth_vertex];
  (void)fluid_solver.update_surface_mesh_positions(config_.cloth_anchor_surface_id, anchor_surface_positions_, dt_s);
}

GarmentPeelStepReport ClothWettingSolver::step_garment_peel_and_transfer(
    float dt_s, const GarmentPeelConfig& peel_cfg, BioFluidSolver& fluid_solver,
    bs::anatomy::ProceduralBoneMesh* cloth_mesh_out) {
  GarmentPeelStepReport rep{};
  if (nv_ == 0u || !(dt_s > 0.0f) || !std::isfinite(dt_s)) return rep;

  ensure_cloth_anchor_surface(fluid_solver);
  if (!has_skin_proximity_) {
    update_skin_proximity(fluid_solver, peel_cfg.body_surface_id);
    prev_skin_gap_m_ = skin_gap_m_;
    for (size_t i = 0u; i < nv_; ++i) if (skin_gap_m_[i] <= peel_cfg.filament_gap_max_m) was_in_skin_contact_[i] = 1u;
  } else {
    prev_skin_gap_m_ = skin_gap_m_;
  }

  const V3 pdir = safe_norm3(to_v3(peel_cfg.peel_direction), {0.0f, -0.7f, 0.714f});
  const float prog = clamp01(peel_cfg.peel_progress_01), wave = clampf(peel_cfg.peel_wave_spread_01, 0.0f, 0.75f);
  const float mdisp = std::max(0.0f, peel_cfg.max_peel_displacement_m), inv_dt = 1.0f / std::max(dt_s, 1e-6f);

  float min_p = std::numeric_limits<float>::max(), max_p = -std::numeric_limits<float>::max();
  std::vector<float> pvals(nv_, 0.0f);
  for (size_t i = 0u; i < nv_; ++i) {
    const V3 pr = to_v3(rest_positions_[i]);
    pvals[i] = peel_cfg.use_custom_peel_origin ? len3(pr - to_v3(peel_cfg.peel_origin)) : dot3(pr, neg3(pdir));
    min_p = std::min(min_p, pvals[i]); max_p = std::max(max_p, pvals[i]);
  }
  const float pspan = std::max(1e-5f, max_p - min_p);
  for (size_t i = 0u; i < nv_; ++i) {
    const float u = peel_cfg.use_custom_peel_origin ? clamp01((pvals[i] - min_p) / pspan) : clamp01((max_p - pvals[i]) / pspan);
    const float lp = smoothstep01(u * wave, u * wave + std::max(0.05f, 1.0f - wave), prog);
    const float ep = clamp01(lp - 0.10f * saturation_01_[i] * (4.0f * lp * (1.0f - lp)) * (1.0f - prog));
    prev_positions_[i] = positions_[i];
    const V3 pn = to_v3(rest_positions_[i]) + pdir * (ep * mdisp + std::sin(kPi * ep) * peel_cfg.peel_normal_lift_m) + to_v3(gravity_sag_m_[i]);
    positions_[i] = to_a3(pn); velocities_[i] = to_a3((pn - to_v3(prev_positions_[i])) * inv_dt);
  }
  recompute_normals();
  update_skin_proximity(fluid_solver, peel_cfg.body_surface_id);

  // Laplace cling + Stefan viscous separation resistance.
  const float h_min = std::max(1e-5f, config_.cling_min_gap_m), h_rup = std::max(h_min * 2.0f, config_.cling_rupture_gap_m);
  double gap_sum = 0.0, lap_sum = 0.0, stef_sum = 0.0; float max_gap = 0.0f;
  for (size_t i = 0u; i < nv_; ++i) {
    const float g = skin_gap_m_[i]; gap_sum += g; max_gap = std::max(max_gap, g);
    if (g <= peel_cfg.filament_gap_min_m * 0.9f) { was_in_skin_contact_[i] = 1u; filament_spawned_vertex_[i] = 0u; }
    else if (prev_skin_gap_m_[i] <= peel_cfg.filament_gap_max_m * 0.75f && filament_spawned_vertex_[i] == 0u) was_in_skin_contact_[i] = 1u;
    const float sat = saturation_01_[i];
    if (sat <= 1e-5f || g >= h_rup) continue;
    const auto& rheo = get_rheology((absorbed_species_id_[i] != 0u) ? absorbed_species_id_[i] : 1u);
    const float p_lap = evaluate_laplace_cling_pressure_pa(material_, rheo, sat, g, h_min, h_rup);
    const float vs = std::max(0.0f, std::max((g - prev_skin_gap_m_[i]) * inv_dt, (prog > 0.001f && prog < 0.999f) ? (peel_cfg.peel_speed_m_s * 0.5f) : 0.0f));
    const float he = std::max(g, h_min), re = std::sqrt(vertex_area_m2_[i] / kPi);
    const float mu = evaluate_carreau_yasuda_viscosity(rheo, clampf(vs / he, 0.0f, 100.0f));
    const float att = (g <= 0.002f) ? 1.0f : clamp01(1.0f - smoothstep01(0.002f, h_rup, g));
    const float p_st = clampf((1.5f * mu * re * re * vs) / (he * he * he) * sat * att, 0.0f, 25000.0f);
    lap_sum += static_cast<double>(p_lap * vertex_area_m2_[i]); stef_sum += static_cast<double>(p_st * vertex_area_m2_[i]);
  }

  // Reap snapped anchors & collect separating viscoelastic bridge candidates.
  uint32_t act_slots = 0u;
  for (auto& a : filament_anchors_) {
    if (!a.occupied) continue;
    bool alive = false;
    for (const auto& f : fluid_solver.filaments()) if (f.active && f.filament_id == a.filament_id) { alive = true; break; }
    if (!alive) { a.occupied = false; a.filament_id = 0u; } else ++act_slots;
  }

  struct BC { float sat; uint32_t v; };
  std::vector<BC> bcands;
  for (size_t i = 0u; i < nv_; ++i) {
    if (was_in_skin_contact_[i] == 0u || filament_spawned_vertex_[i] != 0u || saturation_01_[i] <= peel_cfg.filament_spawn_sat_min) continue;
    const float g = skin_gap_m_[i];
    if (g < peel_cfg.filament_gap_min_m || g > peel_cfg.filament_gap_max_m || g <= prev_skin_gap_m_[i] + 1e-6f) continue;
    const uint32_t sp = absorbed_species_id_[i]; if (sp == 0u) continue;
    const auto& r = get_rheology(sp);
    if (r.extensional_relaxation_s > 1e-4f && r.max_filament_length_m > 1e-3f) bcands.push_back({saturation_01_[i], static_cast<uint32_t>(i)});
  }
  std::sort(bcands.begin(), bcands.end(), [](const BC& a, const BC& b) { return (a.sat != b.sat) ? (a.sat > b.sat) : (a.v < b.v); });

  struct PSpawn { uint32_t slot, cv, bv, sp; float vol; };
  std::vector<PSpawn> spawns;
  const uint32_t max_act = std::min<uint32_t>(peel_cfg.max_active_cloth_filaments, static_cast<uint32_t>(filament_anchors_.size()));
  const float sp2 = peel_cfg.min_filament_spacing_m * peel_cfg.min_filament_spacing_m;
  auto take_br = [&](uint32_t vi, double tgt) noexcept -> double {
    double dr = 0.0;
    auto p1 = [&](uint32_t idx, double w) noexcept -> double {
      const double tk = std::min(w, overflow_vol_d_[idx] + liquid_vol_d_[idx] * 0.65);
      if (tk <= 0.0) return 0.0;
      sync_vertex_vol(idx, (liquid_vol_d_[idx] + overflow_vol_d_[idx]) - tk, max_pore_volume_m3_,
                      liquid_vol_d_, overflow_vol_d_, liquid_volume_m3_, overflow_volume_m3_, saturation_01_);
      return tk;
    };
    dr += p1(vi, tgt);
    for (uint32_t sl = adj_offsets_[vi]; sl < adj_offsets_[vi + 1u] && dr < tgt; ++sl) dr += p1(adj_neighbors_[sl], tgt - dr);
    return dr;
  };

  for (const auto& c : bcands) {
    if (act_slots + static_cast<uint32_t>(spawns.size()) >= max_act) break;
    const V3 pc = to_v3(positions_[c.v]); bool near = false;
    for (const auto& a : filament_anchors_) if (a.occupied && len2_3(pc - to_v3(positions_[a.cloth_vertex])) < sp2) { near = true; break; }
    for (const auto& ps : spawns) if (len2_3(pc - to_v3(positions_[ps.cv])) < sp2) { near = true; break; }
    if (near) continue;
    uint32_t fslot = static_cast<uint32_t>(filament_anchors_.size());
    for (uint32_t s = 0u; s < static_cast<uint32_t>(filament_anchors_.size()); ++s) {
      if (filament_anchors_[s].occupied) continue;
      bool res = false; for (const auto& ps : spawns) if (ps.slot == s) { res = true; break; }
      if (!res) { fslot = s; break; }
    }
    if (fslot >= filament_anchors_.size()) break;
    const uint32_t sp = absorbed_species_id_[c.v];
    const double dr = take_br(c.v, 2.0e-8); if (dr <= 1e-10) continue;
    double fvol = dr; const uint32_t bv = nearest_body_vertex_[c.v];
    const SurfaceWetnessField* bf = fluid_solver.find_surface_field(peel_cfg.body_surface_id);
    if (bf != nullptr && bv < bf->volume_m3.size() && bf->volume_m3[bv] <= 1e-11f) {
      const double pr = dr * 0.12;
      if (fluid_solver.deposit_surface_vertex_volume(peel_cfg.body_surface_id, bv, static_cast<float>(pr), sp)) {
        total_transferred_to_skin_m3_ += pr; rep.transferred_to_skin_m3 += pr; fvol -= pr;
      }
    }
    anchor_surface_positions_[fslot] = positions_[c.v];
    spawns.push_back({fslot, c.v, bv, sp, static_cast<float>(fvol)});
  }

  sync_cloth_anchor_surface(fluid_solver, dt_s);
  for (const auto& ps : spawns) {
    const uint32_t fid = fluid_solver.spawn_surface_filament(
        peel_cfg.body_surface_id, ps.bv, config_.cloth_anchor_surface_id, ps.slot, ps.vol, ps.sp);
    if (fid != 0u) {
      filament_anchors_[ps.slot] = {ps.cv, ps.bv, fid, true};
      filament_spawned_vertex_[ps.cv] = 1u;
      total_filament_volume_spawned_m3_ += static_cast<double>(ps.vol);
      ++total_filaments_spawned_; ++rep.filaments_spawned_this_step;
    } else {
      sync_vertex_vol(ps.cv, liquid_vol_d_[ps.cv] + overflow_vol_d_[ps.cv] + static_cast<double>(ps.vol),
                      max_pore_volume_m3_, liquid_vol_d_, overflow_vol_d_, liquid_volume_m3_, overflow_volume_m3_, saturation_01_);
    }
  }

  apply_sources_step(dt_s);
  step_porous_transport(dt_s);
  if (peel_cfg.enable_skin_transfer) rep.transferred_to_skin_m3 += transfer_excess_to_skin(dt_s, fluid_solver, peel_cfg.body_surface_id);
  if (peel_cfg.enable_hem_dripping) rep.dripped_hem_volume_m3 = shed_hem_pendant_drops(dt_s, fluid_solver, &rep.hem_drops_spawned_this_step);
  if (peel_cfg.step_fluid_solver) fluid_solver.step(dt_s);
  sim_time_s_ += static_cast<double>(dt_s);
  refresh_mechanics_and_optics(&fluid_solver, peel_cfg.body_surface_id);
  if (cloth_mesh_out != nullptr) { (void)sync_positions_to_mesh(*cloth_mesh_out); (void)apply_wet_cloth_visual_attributes(*cloth_mesh_out); }

  uint32_t alive = 0u; float max_fl = 0.0f;
  for (auto& a : filament_anchors_) {
    if (!a.occupied) continue;
    bool ok = false;
    for (const auto& f : fluid_solver.filaments()) if (f.active && f.filament_id == a.filament_id) { ok = true; max_fl = std::max(max_fl, f.current_length_m); break; }
    if (!ok) { a.occupied = false; a.filament_id = 0u; } else ++alive;
  }
  rep.peel_progress_01 = prog; rep.mean_gap_m = static_cast<float>(gap_sum / static_cast<double>(nv_)); rep.max_gap_m = max_gap;
  rep.total_laplace_cling_force_n = static_cast<float>(lap_sum); rep.total_stefan_viscous_force_n = static_cast<float>(stef_sum);
  rep.total_peel_resistance_n = static_cast<float>(lap_sum + stef_sum);
  rep.active_cloth_filaments = alive; rep.total_cloth_filaments_spawned = total_filaments_spawned_; rep.max_active_filament_length_m = max_fl;
  return rep;
}

// 8. Wet-Cloth Mechanics, Kubelka-Munk Optics & Visual Attribute Export

void ClothWettingSolver::update_sag_displacement() {
  if (nv_ == 0u) return;
  const V3 grav = to_v3(config_.gravity_m_s2); const float gm = len3(grav);
  if (gm < 0.05f) { std::fill(gravity_sag_m_.begin(), gravity_sag_m_.end(), std::array<float, 3>{0.0f, 0.0f, 0.0f}); return; }
  const V3 g_hat = grav * (1.0f / gm);
  const float ssc = std::max(0.0f, config_.sag_compliance_scale), msag = std::max(0.0f, config_.max_sag_displacement_m);

  run_parallel_range(0u, nv_, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      if (is_pinned_[i] != 0u) { sag_buf_a_[i] = 0.0f; continue; }
      const float wr = added_mass_kg_[i] / std::max(1e-8f, dry_mass_kg_[i]);
      const float sup = (has_skin_proximity_ && skin_gap_m_[i] < 0.0012f) ? 0.35f : 1.0f;
      sag_buf_a_[i] = clampf(ssc * sup * (0.0004f + 0.0065f * wr / std::max(0.20f, effective_bend_scale_[i])) * (gm / 9.81f), 0.0f, msag);
    }
  }, 256u);

  for (int it = 0; it < 4; ++it) {
    run_parallel_range(0u, nv_, [&](size_t b, size_t e) {
      for (size_t i = b; i < e; ++i) {
        if (is_pinned_[i] != 0u) { sag_buf_b_[i] = 0.0f; continue; }
        const uint32_t eb = adj_offsets_[i], ee = adj_offsets_[i + 1u];
        if (ee <= eb) { sag_buf_b_[i] = sag_buf_a_[i]; continue; }
        float ns = 0.0f; for (uint32_t sl = eb; sl < ee; ++sl) ns += sag_buf_a_[adj_neighbors_[sl]];
        sag_buf_b_[i] = clampf(0.45f * sag_buf_a_[i] + 0.55f * (ns / static_cast<float>(ee - eb)), 0.0f, msag);
      }
    }, 256u);
    sag_buf_a_.swap(sag_buf_b_);
  }
  run_parallel_range(0u, nv_, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) gravity_sag_m_[i] = to_a3(g_hat * sag_buf_a_[i]);
  }, 256u);
}

void ClothWettingSolver::refresh_mechanics_and_optics(const BioFluidSolver* fluid_solver, uint32_t body_surface_id) {
  if (nv_ == 0u) return;
  if (fluid_solver != nullptr && body_surface_id != 0u) update_skin_proximity(*fluid_solver, body_surface_id);
  const float h_min = std::max(1e-5f, config_.cling_min_gap_m), h_rup = std::max(h_min * 2.0f, config_.cling_rupture_gap_m);
  const float soft_m = clampf(material_.wet_bend_softening_01, 0.0f, 0.85f);
  run_parallel_range(0u, nv_, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      const float sat = clamp01(saturation_01_[i]), vt = liquid_volume_m3_[i] + overflow_volume_m3_[i];
      const uint32_t sp = (absorbed_species_id_[i] != 0u) ? absorbed_species_id_[i] : 1u;
      const auto& rheo = get_rheology(sp); const auto& lopt = get_liquid_optics(sp);
      added_mass_kg_[i] = (vt > 0.0f) ? (vt * rheo.rest_density_kg_m3) : 0.0f;
      effective_bend_scale_[i] = clampf(1.0f - soft_m * std::pow(sat, 0.85f), 0.15f, 1.0f);
      const float p_c = evaluate_laplace_cling_pressure_pa(material_, rheo, sat, has_skin_proximity_ ? skin_gap_m_[i] : config_.resting_skin_gap_m, h_min, h_rup);
      cling_adhesion_pa_[i] = p_c; cling_force_n_[i] = p_c * vertex_area_m2_[i];
      const ClothWetOpticsSample opt = evaluate_wet_cloth_optics(material_, sat, overflow_volume_m3_[i] / vertex_area_m2_[i], lopt);
      wet_albedo_scale_[i] = opt.wet_albedo_scale; wet_albedo_rgb_[i] = opt.wet_albedo_rgb;
      wet_translucency_01_[i] = opt.wet_translucency_01; wet_roughness_[i] = opt.wet_roughness; wet_clearcoat_01_[i] = opt.wet_clearcoat_01;
    }
  }, 256u);
  update_sag_displacement();
}

bool ClothWettingSolver::sync_positions_to_mesh(bs::anatomy::ProceduralBoneMesh& m) const {
  if (nv_ == 0u || m.positions.size() != nv_ * 3u) return false;
  if (m.normals.size() != nv_ * 3u) m.normals.resize(nv_ * 3u);
  for (size_t i = 0u; i < nv_; ++i) {
    m.positions[i * 3u] = positions_[i][0]; m.positions[i * 3u + 1u] = positions_[i][1]; m.positions[i * 3u + 2u] = positions_[i][2];
    m.normals[i * 3u] = normals_[i][0]; m.normals[i * 3u + 1u] = normals_[i][1]; m.normals[i * 3u + 2u] = normals_[i][2];
  }
  return true;
}

bool ClothWettingSolver::apply_wet_cloth_visual_attributes(bs::anatomy::ProceduralBoneMesh& m) const {
  if (nv_ == 0u || m.positions.size() != nv_ * 3u) return false;
  m.vertex_ao.resize(nv_);
  const bool fill_f = m.vertex_fiber_oct.empty();
  if (fill_f) m.vertex_fiber_oct.resize(nv_ * 2u);

  auto classify_fluid_tint = [](const ClothLiquidOpticsProps& lopt) noexcept -> float {
    const float r = clamp01(lopt.tint_rgb[0]), g = clamp01(lopt.tint_rgb[1]), b = clamp01(lopt.tint_rgb[2]);
    if (r > std::max(g, b) * 2.2f && g < 0.24f && b < 0.24f) return 1.0f;
    const float yel = std::min(r, g) - b;
    if (yel > 0.16f) return -clampf((yel - 0.16f) / 0.40f, 0.25f, 1.0f);
    return 0.0f;
  };
  const float y_dry_m = clampf(0.2126f * material_.dry_albedo_rgb[0] + 0.7152f * material_.dry_albedo_rgb[1] + 0.0722f * material_.dry_albedo_rgb[2], 0.04f, 0.98f);
  const float white_m = smoothstep01(0.85f, 0.94f, y_dry_m);

  bool any_wet = false;
  std::vector<float> tint_a(nv_, 0.0f);
  std::vector<uint8_t> has_tint(nv_, 0u);
  double tint_wsum = 0.0, tint_vsum = 0.0;
  for (size_t i = 0u; i < nv_; ++i) {
    const float sat = clamp01(saturation_01_[i]);
    float tc = 0.0f;
    if (sat > 1e-4f) {
      any_wet = true;
      const uint32_t sp = (absorbed_species_id_[i] != 0u) ? absorbed_species_id_[i] : 1u;
      tc = classify_fluid_tint(get_liquid_optics(sp));
      tint_a[i] = tc; has_tint[i] = 1u;
      tint_vsum += static_cast<double>(tc) * static_cast<double>(sat);
      tint_wsum += static_cast<double>(sat);
    }
    const float ao_sc = (white_m > 0.0f && tc == 0.0f) ? lerpf(wet_albedo_scale_[i], std::max(wet_albedo_scale_[i], 0.86f), white_m) : wet_albedo_scale_[i];
    m.vertex_ao[i] = to_u8((static_cast<float>(base_vertex_ao_[i]) / 255.0f) * ao_sc);
    if (fill_f) {
      const auto enc = bs::anatomy::encode_oct_fiber_i8(warp_dirs_[i][0], warp_dirs_[i][1], warp_dirs_[i][2]);
      m.vertex_fiber_oct[i * 2u] = enc[0]; m.vertex_fiber_oct[i * 2u + 1u] = enc[1];
    }
  }
  if (any_wet) {
    // Propagate dominant fluid tint across dry border rings so barycentric interpolation never spawns false rim hues.
    std::vector<float> tint_b = tint_a;
    std::vector<uint8_t> has_b = has_tint;
    for (int pass = 0; pass < 3; ++pass) {
      for (size_t i = 0u; i < nv_; ++i) {
        if (has_tint[i] != 0u) continue;
        float acc = 0.0f; uint32_t cnt = 0u;
        for (uint32_t sl = adj_offsets_[i]; sl < adj_offsets_[i + 1u]; ++sl) {
          const uint32_t nb = adj_neighbors_[sl];
          if (has_tint[nb] != 0u) { acc += tint_a[nb]; ++cnt; }
        }
        if (cnt > 0u) { tint_b[i] = acc / static_cast<float>(cnt); has_b[i] = 1u; }
      }
      tint_a.swap(tint_b); has_tint.swap(has_b);
    }
    const float dom_tint = (tint_wsum > 1e-9) ? static_cast<float>(tint_vsum / tint_wsum) : 0.0f;
    // Two-pass soft capillary wicking halo across CSR neighbors so damp edges feather smoothly without hard rings.
    std::vector<float> sat_opt(nv_, 0.0f), sat_nxt(nv_, 0.0f);
    for (size_t i = 0u; i < nv_; ++i) sat_opt[i] = clamp01(saturation_01_[i]);
    for (int fp = 0; fp < 2; ++fp) {
      sat_nxt = sat_opt;
      const float bw = (fp == 0) ? 0.34f : 0.24f;
      for (size_t i = 0u; i < nv_; ++i) {
        if (sat_opt[i] >= 0.22f) continue;
        float nbs = 0.0f, nbm = 0.0f; uint32_t nbc = 0u;
        for (uint32_t sl = adj_offsets_[i]; sl < adj_offsets_[i + 1u]; ++sl) { const float sn = sat_opt[adj_neighbors_[sl]]; if (sn > 0.06f) { nbs += sn; nbm = std::max(nbm, sn); ++nbc; } }
        if (nbc > 0u) sat_nxt[i] = std::max(sat_opt[i], clamp01(bw * (nbs / static_cast<float>(nbc)) + 0.06f * nbm));
      }
      sat_opt.swap(sat_nxt);
    }
    m.vertex_uv.resize(nv_ * 2u);
    for (size_t i = 0u; i < nv_; ++i) {
      m.vertex_uv[i * 2u + 0u] = 2.0f + sat_opt[i]; m.vertex_uv[i * 2u + 1u] = (has_tint[i] != 0u) ? tint_a[i] : dom_tint;
    }
  }
  if (m.normals.size() == nv_ * 3u) {
    for (size_t i = 0u; i < nv_; ++i) {
      m.normals[i * 3u] = normals_[i][0]; m.normals[i * 3u + 1u] = normals_[i][1]; m.normals[i * 3u + 2u] = normals_[i][2];
    }
  }
  return true;
}

ClothWetnessRenderAttributes ClothWettingSolver::extract_wet_cloth_render_attributes() const {
  ClothWetnessRenderAttributes out{};
  out.saturation_01 = saturation_01_; out.wet_albedo_scale = wet_albedo_scale_; out.wet_albedo_rgb = wet_albedo_rgb_;
  out.wet_translucency_01 = wet_translucency_01_; out.wet_roughness = wet_roughness_; out.wet_clearcoat_01 = wet_clearcoat_01_;
  out.packed_rgba8.resize(nv_);
  for (size_t i = 0u; i < nv_; ++i)
    out.packed_rgba8[i] = {to_u8(saturation_01_[i]), to_u8(wet_albedo_scale_[i]), to_u8(wet_translucency_01_[i]), to_u8(wet_clearcoat_01_[i])};
  return out;
}

ClothWettingStats ClothWettingSolver::compute_stats() const noexcept {
  ClothWettingStats st{}; double sa = 0.0, ta = 0.0, ska = 0.0, cl = 0.0;
  for (size_t i = 0u; i < nv_; ++i) {
    const double ai = static_cast<double>(vertex_area_m2_[i]);
    st.pore_liquid_volume_m3 += liquid_vol_d_[i]; st.overflow_volume_m3 += overflow_vol_d_[i];
    st.total_dry_mass_kg += static_cast<double>(dry_mass_kg_[i]); st.total_added_mass_kg += static_cast<double>(added_mass_kg_[i]);
    st.max_saturation_01 = std::max(st.max_saturation_01, saturation_01_[i]);
    sa += static_cast<double>(saturation_01_[i]) * ai; ta += ai;
    if (saturation_01_[i] >= 0.05f) ska += ai;
    st.max_sag_displacement_m = std::max(st.max_sag_displacement_m, len3(to_v3(gravity_sag_m_[i])));
    cl += static_cast<double>(cling_force_n_[i]);
  }
  st.total_cloth_volume_m3 = st.pore_liquid_volume_m3 + st.overflow_volume_m3;
  st.transferred_to_skin_m3 = total_transferred_to_skin_m3_; st.dripped_to_solver_m3 = total_dripped_to_solver_m3_;
  st.spawned_in_filaments_m3 = total_filament_volume_spawned_m3_; st.evaporated_volume_m3 = total_evaporated_volume_m3_;
  st.total_accounted_volume_m3 = st.total_cloth_volume_m3 + st.transferred_to_skin_m3 + st.dripped_to_solver_m3 + st.spawned_in_filaments_m3 + st.evaporated_volume_m3;
  st.total_injected_volume_m3 = total_injected_volume_m3_;
  st.conservation_error_m3 = std::fabs(st.total_accounted_volume_m3 - st.total_injected_volume_m3);
  st.total_wet_mass_kg = st.total_dry_mass_kg + st.total_added_mass_kg;
  st.mean_saturation_01 = (ta > 1e-12) ? static_cast<float>(sa / ta) : 0.0f;
  st.soaked_area_m2 = static_cast<float>(ska);
  st.equivalent_soaked_radius_m = static_cast<float>(std::sqrt(ska / static_cast<double>(kPi)));
  st.total_cling_force_n = static_cast<float>(cl);
  st.total_hem_drops_shed = total_hem_drops_shed_; st.total_filaments_spawned = total_filaments_spawned_;
  return st;
}

ClothVertexWettingSample ClothWettingSolver::sample_vertex(uint32_t i) const noexcept {
  ClothVertexWettingSample s{};
  if (i >= nv_) return s;
  s.vertex_area_m2 = vertex_area_m2_[i]; s.liquid_volume_m3 = liquid_volume_m3_[i]; s.overflow_volume_m3 = overflow_volume_m3_[i];
  s.saturation_01 = saturation_01_[i]; s.absorbed_species_id = absorbed_species_id_[i];
  s.dry_mass_kg = dry_mass_kg_[i]; s.added_mass_kg = added_mass_kg_[i];
  s.cling_adhesion_pa = cling_adhesion_pa_[i]; s.cling_force_n = cling_force_n_[i];
  s.effective_bend_scale = effective_bend_scale_[i]; s.gravity_sag_displacement_m = gravity_sag_m_[i];
  s.wet_albedo_scale = wet_albedo_scale_[i]; s.wet_albedo_rgb = wet_albedo_rgb_[i];
  s.wet_translucency_01 = wet_translucency_01_[i]; s.wet_roughness = wet_roughness_[i]; s.wet_clearcoat_01 = wet_clearcoat_01_[i];
  return s;
}

}  // namespace bs::physics
