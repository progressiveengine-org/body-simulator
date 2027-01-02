// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/oral_saliva_system.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "anatomy/skeleton_rig.h"
#include "core/parallel_for.h"

namespace bs::anatomy {
namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 2.0f * kPi;
constexpr float kDeg2Rad = kPi / 180.0f;
constexpr float kMlToM3 = 1.0e-6f;
constexpr float kM3ToMl = 1.0e6f;
constexpr float kGravityMag = 9.81f;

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
inline float len2_3(const V3& v) noexcept { return std::max(0.0f, dot3(v, v)); }
inline float len3(const V3& v) noexcept { return std::sqrt(len2_3(v)); }
inline bool is_fin3(const V3& v) noexcept { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }
inline V3 safe_norm3(const V3& v, const V3& fb) noexcept {
  const float l = len3(v);
  if (l > 1e-7f && std::isfinite(l)) return v * (1.0f / l);
  const float lf = len3(fb);
  return (lf > 1e-7f && std::isfinite(lf)) ? (fb * (1.0f / lf)) : V3{0.0f, 1.0f, 0.0f};
}
inline float clampf(float v, float lo, float hi) noexcept { return std::isfinite(v) ? std::clamp(v, lo, hi) : lo; }
inline float clamp01(float v) noexcept { return clampf(v, 0.0f, 1.0f); }
inline float lerpf(float a, float b, float t) noexcept { return a + (b - a) * clamp01(t); }
inline float smoothstep01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-7f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}
inline void ortho_basis(const V3& ax, V3& u, V3& v) noexcept {
  const V3 h = (std::fabs(ax.y) < 0.85f) ? V3{0.0f, 1.0f, 0.0f} : V3{1.0f, 0.0f, 0.0f};
  u = safe_norm3(cross3(h, ax), {1.0f, 0.0f, 0.0f});
  v = safe_norm3(cross3(ax, u), {0.0f, 0.0f, 1.0f});
}
inline V3 rotate_x_about(const V3& p, const V3& piv, float rad) noexcept {
  const float dy = p.y - piv.y, dz = p.z - piv.z, c = std::cos(rad), s = std::sin(rad);
  return {p.x, piv.y + dy * c - dz * s, piv.z + dy * s + dz * c};
}
inline V3 rotate_roll_pitch_dir(const V3& d, float roll_rad, float pitch_rad) noexcept {
  const float cr = std::cos(roll_rad), sr = std::sin(roll_rad), cp = std::cos(pitch_rad), sp = std::sin(pitch_rad);
  const float xr = d.x * cr + d.y * sr, yr = -d.x * sr + d.y * cr;
  return {xr, yr * cp - d.z * sp, yr * sp + d.z * cp};
}
inline V3 inv_rotate_roll_pitch_dir(const V3& d, float roll_rad, float pitch_rad) noexcept {
  const float cp = std::cos(pitch_rad), sp = std::sin(pitch_rad), cr = std::cos(roll_rad), sr = std::sin(roll_rad);
  const float y1 = d.y * cp + d.z * sp, z1 = -d.y * sp + d.z * cp;
  return {d.x * cr - y1 * sr, d.x * sr + y1 * cr, z1};
}
inline void bbox_of_mesh(const ProceduralBoneMesh& m, V3& mn, V3& mx) noexcept {
  mn = {1e9f, 1e9f, 1e9f}; mx = {-1e9f, -1e9f, -1e9f};
  for (size_t i = 0u; i + 2u < m.positions.size(); i += 3u) {
    mn.x = std::min(mn.x, m.positions[i]);      mx.x = std::max(mx.x, m.positions[i]);
    mn.y = std::min(mn.y, m.positions[i + 1u]); mx.y = std::max(mx.y, m.positions[i + 1u]);
    mn.z = std::min(mn.z, m.positions[i + 2u]); mx.z = std::max(mx.z, m.positions[i + 2u]);
  }
}

struct BasinGeom {
  V3 bc{};
  float rx = 0.02f, rz = 0.02f, depth = 0.0115f, base_y = 0.595f, hs = 1.0f, floor_jaw_rad = 0.0f, glide = 0.0f;
  static float wall_r_scale(float th) noexcept {
    const float post = std::max(0.0f, -std::sin(th));
    return 1.0f - 0.14f * post * post;
  }
  bool inside(float xr, float zr, float shrink = 1.0f) const noexcept {
    const float nx = xr / std::max(rx * shrink, 1e-5f), nz = zr / std::max(rz * shrink, 1e-5f);
    const float rlim = wall_r_scale(std::atan2(nz, nx));
    return (nx * nx + nz * nz) <= (rlim * rlim);
  }
  float floor_y(float xr, float zr) const noexcept {
    const float nx = xr / std::max(rx, 1e-5f), nz = zr / std::max(rz, 1e-5f);
    const float rlim = std::max(0.5f, wall_r_scale(std::atan2(nz, nx)));
    const float q = std::min(1.4f, (nx * nx + nz * nz) / (rlim * rlim));
    // Midline lingual frenulum crest plus bilateral sublingual plicae / Wharton caruncle folds.
    const float fren = 0.0010f * hs * std::exp(-(nx * nx) / 0.045f) *
                       std::exp(-((nz - 0.32f) * (nz - 0.32f)) / 0.14f);
    const float plica_r = std::exp(-((std::fabs(nx) - 0.34f) * (std::fabs(nx) - 0.34f)) / 0.055f) *
                          std::exp(-((nz - 0.18f) * (nz - 0.18f)) / 0.16f);
    const float plica = 0.00042f * hs * plica_r;
    return base_y + depth * (0.62f * q + 0.38f * q * q) + fren + plica;
  }
};

inline BasinGeom make_basin_geom(const OralSalivaLandmarks& lm, float jaw_deg) noexcept {
  BasinGeom g{};
  g.hs = lm.height_scale;
  g.bc = to_v3(lm.sublingual_basin_center);
  g.rx = clampf(lm.lower_arch_rx * 0.80f, 0.015f * g.hs, 0.026f * g.hs);
  g.rz = clampf(lm.lower_arch_rz * 0.68f, 0.015f * g.hs, 0.026f * g.hs);
  g.depth = 0.0115f * g.hs;
  g.base_y = g.bc.y - 0.0030f * g.hs;
  g.floor_jaw_rad = 0.70f * jaw_deg * kDeg2Rad;
  g.glide = 0.0055f * g.hs * (jaw_deg / 42.0f) * 0.70f;
  return g;
}

inline void eval_chin_profile(float v, float hs, float& out_dy, float& out_dz) noexcept {
  static constexpr int kN = 6;
  static constexpr float kV[kN] = {0.00f, 0.14f, 0.35f, 0.62f, 0.82f, 1.00f};
  static constexpr float kDy[kN] = {-0.0020f, -0.0046f, -0.0148f, -0.0295f, -0.0378f, -0.0412f};
  static constexpr float kDz[kN] = {-0.0026f, +0.0026f, -0.0012f, +0.0032f, -0.0048f, -0.0160f};
  const float vc = clamp01(v);
  int seg = 0;
  while (seg + 2 < kN && vc > kV[seg + 1]) ++seg;
  const float v0 = kV[seg], v1 = kV[seg + 1], h = v1 - v0;
  const float t = clamp01((vc - v0) / std::max(1e-5f, h)), t2 = t * t, t3 = t2 * t;
  auto slp = [&](const float a[kN], int i) -> float {
    if (i <= 0) return (a[1] - a[0]) / (kV[1] - kV[0]);
    if (i >= kN - 1) return (a[kN - 1] - a[kN - 2]) / (kV[kN - 1] - kV[kN - 2]);
    return (a[i + 1] - a[i - 1]) / (kV[i + 1] - kV[i - 1]);
  };
  const float h00 = 2.0f * t3 - 3.0f * t2 + 1.0f, h10 = t3 - 2.0f * t2 + t;
  const float h01 = -2.0f * t3 + 3.0f * t2, h11 = t3 - t2;
  out_dy = (h00 * kDy[seg] + h10 * h * slp(kDy, seg) + h01 * kDy[seg + 1] + h11 * h * slp(kDy, seg + 1)) * hs;
  out_dz = (h00 * kDz[seg] + h10 * h * slp(kDz, seg) + h01 * kDz[seg + 1] + h11 * h * slp(kDz, seg + 1)) * hs;
}

inline void populate_lip_and_parotid_landmarks(OralSalivaLandmarks& lm, const V3& mc, float lip_hw) noexcept {
  const float hs = lm.height_scale;
  lm.commissure_left = {mc.x + lip_hw, mc.y - 0.0010f * hs, mc.z - 0.0115f * hs};
  lm.commissure_right = {mc.x - lip_hw, mc.y - 0.0010f * hs, mc.z - 0.0115f * hs};
  static constexpr float kLf[5] = {-0.72f, -0.36f, 0.0f, 0.36f, 0.72f};
  for (size_t i = 0u; i < 5u; ++i) {
    const float u = kLf[i], x = mc.x + u * lip_hw, z = mc.z - (0.0025f + 0.0095f * u * u) * hs;
    lm.upper_lip_wet_stations[i] = {x, mc.y + 0.0003f * hs, z};
    lm.lower_lip_wet_stations[i] = {x, mc.y - 0.0003f * hs, z};
  }
  lm.parotid_papilla_left = {mc.x + lm.lower_arch_rx * 1.12f, mc.y + 0.012f * hs, mc.z - 0.043f * hs};
  lm.parotid_papilla_right = {mc.x - lm.lower_arch_rx * 1.12f, mc.y + 0.012f * hs, mc.z - 0.043f * hs};
}

inline void init_saliva_bone_mesh_header(ProceduralBoneMesh& m, const char* name, const char* fma_id) {
  m.name = name; m.fma_id = fma_id;
  m.material = BoneMaterialKind::TearDropletRefractive;
  m.hounsfield_units = 6.0f; m.represented_bone_count = 0u;
}

}  // namespace

// --- 1. 3-Gland Salivary Secretion & MUC5B/MUC7 Mucin Rheology ---

SalivaryGlandState evaluate_salivary_gland_state(const OralSalivaConfig& config) noexcept {
  SalivaryGlandState st{};
  const float stim = clamp01(config.stimulation_01), hyd = clamp01(config.hydration_01);
  const float age_01 = smoothstep01(40.0f, 92.0f, clampf(config.age_years, 18.0f, 95.0f));
  const float mucin_cfg = clamp01(config.mucin_richness_01);

  // Nonlinear plasma-osmolarity xerostomia / dehydration curve (Ship & Fischer; Dawes).
  // Serous acinar water flux drops steeply below hyd < 0.45, while mucous acini lose
  // water faster than MUC5B exocytosis, concentrating dry-mouth salivary mucins.
  const float h2 = hyd * hyd;
  const float h_hill = (1.16f * h2) / (0.16f + h2);
  const float hyd_flow_serous = clampf(0.18f + 0.82f * h_hill, 0.16f, 1.0f);
  const float hyd_flow_mucous = clampf(0.14f + 0.86f * std::pow(h_hill, 1.15f), 0.12f, 1.0f);
  const float age_par = 1.0f - 0.10f * age_01, age_muc = 1.0f - 0.22f * age_01;

  // Autonomic Hill-sigmoidal gland recruitment:
  // Basal ~0.35 mL/min (Submandibular ~65%, Parotid ~20%, Sublingual ~8%, Minor ~7%);
  // Stimulated ~4.50 mL/min (Parotid ~53% via CN IX reflex, Submandibular ~38% via CN VII).
  const float par_s = std::pow(stim, 1.65f);
  const float par_rec = (1.42f * par_s) / (0.42f + par_s);
  const float sm_s = std::pow(stim, 1.10f);
  const float sm_rec = (1.28f * sm_s) / (0.28f + sm_s);
  const float sl_s = std::pow(stim, 0.90f);
  const float sl_rec = (1.22f * sl_s) / (0.22f + sl_s);

  st.parotid_ml_per_min = lerpf(0.070f, 2.420f, par_rec) * age_par * clampf(config.parotid_scale, 0.0f, 6.0f) * hyd_flow_serous;
  st.submandibular_ml_per_min = lerpf(0.228f, 1.720f, sm_rec) * age_muc * clampf(config.submandibular_scale, 0.0f, 6.0f) *
                                lerpf(hyd_flow_mucous, hyd_flow_serous, 0.55f);
  st.sublingual_ml_per_min = lerpf(0.028f, 0.240f, sl_rec) * age_muc * clampf(config.sublingual_scale, 0.0f, 6.0f) * hyd_flow_mucous;
  st.minor_labial_buccal_ml_per_min = lerpf(0.024f, 0.150f, sl_rec) * age_muc * clampf(config.minor_gland_scale, 0.0f, 6.0f) * hyd_flow_mucous;

  st.total_secretion_ml_per_min = st.parotid_ml_per_min + st.submandibular_ml_per_min +
                                  st.sublingual_ml_per_min + st.minor_labial_buccal_ml_per_min;
  st.total_secretion_ml_per_s = st.total_secretion_ml_per_min / 60.0f;
  if (st.total_secretion_ml_per_min > 1e-6f) {
    const float inv_t = 1.0f / st.total_secretion_ml_per_min;
    st.parotid_fraction_01 = st.parotid_ml_per_min * inv_t;
    st.submandibular_fraction_01 = st.submandibular_ml_per_min * inv_t;
    st.sublingual_fraction_01 = st.sublingual_ml_per_min * inv_t;
    st.minor_fraction_01 = st.minor_labial_buccal_ml_per_min * inv_t;
  } else {
    st.parotid_fraction_01 = 0.20f; st.submandibular_fraction_01 = 0.65f;
    st.sublingual_fraction_01 = 0.08f; st.minor_fraction_01 = 0.07f;
  }

  // Polymeric MUC5B (gel-forming viscoelastic network) + MUC7 mucin weighting per gland.
  // Dehydration reduces ductal water volume disproportionately, concentrating mucin chains.
  const float muc5b_base = clamp01(0.02f * st.parotid_fraction_01 + 0.36f * st.submandibular_fraction_01 +
                                   0.98f * st.sublingual_fraction_01 + 0.88f * st.minor_fraction_01);
  const float muc7_base = clamp01(0.06f * st.parotid_fraction_01 + 0.44f * st.submandibular_fraction_01 +
                                  0.84f * st.sublingual_fraction_01 + 0.72f * st.minor_fraction_01);
  const float gland_mucin = clamp01(0.76f * muc5b_base + 0.24f * muc7_base);
  const float xerostomia_01 = clamp01((0.72f - hyd) / 0.62f);
  const float dehyd_conc = 1.0f + 0.24f * xerostomia_01 + 0.52f * xerostomia_01 * xerostomia_01;
  st.mucin_fraction_01 = clamp01(gland_mucin * (0.45f + 1.15f * mucin_cfg) * dehyd_conc);

  bs::BioFluidStateMod mod{}; mod.hydration_01 = hyd;
  bs::BioFluidMaterialProps cat = bs::evaluate_biofluid_material(bs::BioFluidKind::Saliva, mod);

  // MUC5B entanglement governs spinnbarkeit & extensional relaxation; severe dry-mouth
  // desiccation (hyd < 0.22) shifts gel from supple extensible strands toward tacky brittle film.
  const float dry_brittle = 1.0f - 0.16f * smoothstep01(0.24f, 0.04f, hyd);
  const float muc_pow = std::pow(st.mucin_fraction_01, 0.94f);
  st.effective_spinnbarkeit_m = clampf((0.0145f + 0.0405f * muc_pow) * dry_brittle, 0.015f, 0.055f);
  st.extensional_relaxation_s = clampf(
      (0.072f + 0.43f * st.mucin_fraction_01 + 0.095f * st.mucin_fraction_01 * st.mucin_fraction_01) *
          (1.0f + 0.12f * xerostomia_01),
      0.06f, 0.60f);

  // Exponential dry-mouth MUC5B entanglement viscosity curve (ropey xerostomia saliva).
  const float dry_visc_exp = std::exp(1.10f * xerostomia_01 * (0.40f + 0.60f * st.mucin_fraction_01));
  st.zero_shear_viscosity_pa_s = clampf(
      cat.zero_shear_viscosity_pa_s * (0.34f + 1.85f * st.mucin_fraction_01) * dry_visc_exp, 0.008f, 0.18f);
  st.inf_shear_viscosity_pa_s = clampf(
      cat.inf_shear_viscosity_pa_s * (0.78f + 0.56f * st.mucin_fraction_01) * (1.0f + 0.35f * xerostomia_01),
      0.0010f, 0.0055f);
  st.surface_tension_n_m = clampf(0.0615f - 0.0135f * st.mucin_fraction_01 - 0.0020f * xerostomia_01, 0.044f, 0.064f);

  // Thaysen two-stage ductal bicarbonate model: stimulated flow outpaces striated-duct
  // HCO3- reabsorption, driving Henderson-Hasselbalch pH from ~6.65 basal to ~7.35 stimulated.
  const float q_tot = st.total_secretion_ml_per_min;
  const float hco3_mmol = 2.0f + 48.0f * (q_tot / (q_tot + 1.65f)) * (0.75f + 0.25f * hyd);
  st.ph = clampf(6.10f + 0.96f * std::log10(std::max(1.2f, hco3_mmol / 2.2f)) - 0.12f * xerostomia_01, 6.20f, 7.50f);

  cat.zero_shear_viscosity_pa_s = st.zero_shear_viscosity_pa_s; cat.inf_shear_viscosity_pa_s = st.inf_shear_viscosity_pa_s;
  cat.surface_tension_n_m = st.surface_tension_n_m; cat.spinnbarkeit_m = st.effective_spinnbarkeit_m; cat.pH = st.ph;
  cat.elastic_modulus_pa = clampf(0.30f + 1.65f * st.mucin_fraction_01 * dry_visc_exp, 0.20f, 4.50f);
  cat.adhesion_01 = clampf(0.48f + 0.24f * st.mucin_fraction_01 + 0.18f * xerostomia_01, 0.35f, 0.92f);
  cat.cohesion_01 = clampf(0.52f + 0.34f * st.mucin_fraction_01, 0.40f, 0.92f);
  cat.water_fraction_01 = clampf(0.994f - 0.008f * st.mucin_fraction_01 - 0.012f * xerostomia_01, 0.965f, 0.996f);
  cat.solid_particulate_01 = clampf(0.003f + 0.007f * st.mucin_fraction_01 + 0.008f * xerostomia_01, 0.002f, 0.025f);
  st.catalog_props = cat;

  bs::physics::BioFluidRheology rheo{};
  rheo.species_id = 101u; rheo.rest_density_kg_m3 = cat.density_kg_m3;
  rheo.viscosity_zero_pa_s = st.zero_shear_viscosity_pa_s; rheo.viscosity_inf_pa_s = st.inf_shear_viscosity_pa_s;
  rheo.carreau_lambda_s = clampf(1.15f + 1.35f * st.mucin_fraction_01 + 0.45f * xerostomia_01, 0.60f, 3.40f);
  rheo.carreau_power_n = clampf(0.56f - 0.14f * st.mucin_fraction_01 - 0.05f * xerostomia_01, 0.34f, 0.65f);
  rheo.carreau_yasuda_a = 2.0f; rheo.surface_tension_n_m = st.surface_tension_n_m;
  rheo.extensional_relaxation_s = st.extensional_relaxation_s; rheo.max_filament_length_m = st.effective_spinnbarkeit_m;
  rheo.contact_angle_deg = clampf(44.0f - 8.5f * st.mucin_fraction_01 + 6.5f * xerostomia_01, 28.0f, 56.0f);
  st.solver_rheology = rheo;
  st.optical_kind = bs::render::BioFluidOpticalKind::Saliva;
  st.optical_turbidity_mod_01 = clamp01(0.10f + 0.52f * st.mucin_fraction_01 + 0.24f * xerostomia_01);
  return st;
}

// --- 2. Anatomical Oral Landmarks Extraction ---

OralSalivaLandmarks make_default_oral_saliva_landmarks(float height_scale, float floor_y_m) noexcept {
  OralSalivaLandmarks lm{};
  const float hs = clampf(height_scale, 0.72f, 1.35f);
  lm.height_scale = hs; lm.floor_y_m = std::isfinite(floor_y_m) ? floor_y_m : -0.91f;
  lm.mouth_center = {0.0f, 0.618f * hs, 0.095f * hs};
  lm.tmj_pivot = {0.0f, 0.668f * hs, 0.008f * hs};
  lm.head_pivot = {0.0f, 0.595f * hs, -0.018f * hs};
  lm.lower_arch_rx = 0.0265f * hs; lm.lower_arch_rz = 0.0300f * hs;

  const V3 mc = to_v3(lm.mouth_center);
  populate_lip_and_parotid_landmarks(lm, mc, 0.0245f * hs);
  static constexpr float kTx[4] = {-0.0145f, -0.0042f, 0.0042f, 0.0145f}, kTz[4] = {0.0715f, 0.0765f, 0.0765f, 0.0715f};
  for (size_t i = 0u; i < 4u; ++i) {
    lm.upper_dental_cusps[i] = {mc.x + kTx[i] * hs, mc.y + 0.00035f * hs, kTz[i] * hs};
    lm.lower_dental_cusps[i] = {mc.x + kTx[i] * hs, mc.y - 0.00035f * hs, kTz[i] * hs};
  }
  static constexpr float kPz[3] = {0.068f, 0.056f, 0.044f}, kPy[3] = {0.635f, 0.642f, 0.644f};
  for (size_t i = 0u; i < 3u; ++i) {
    lm.hard_palate_rugae_stations[i] = {mc.x, kPy[i] * hs, kPz[i] * hs};
    lm.tongue_dorsum_stations[i] = {mc.x, (kPy[i] - 0.0008f) * hs, kPz[i] * hs};
  }
  lm.sublingual_caruncle_left = {mc.x + 0.0045f * hs, mc.y - 0.018f * hs, mc.z - 0.027f * hs};
  lm.sublingual_caruncle_right = {mc.x - 0.0045f * hs, mc.y - 0.018f * hs, mc.z - 0.027f * hs};
  lm.sublingual_basin_center = {mc.x, mc.y - 0.020f * hs, mc.z - 0.039f * hs};
  lm.chin_prominence = {mc.x, mc.y - 0.042f * hs, mc.z - 0.004f * hs};
  return lm;
}

OralSalivaLandmarks extract_oral_saliva_landmarks(const ProceduralSkeleton& skel, float height_scale_fallback) {
  const float hs = (skel.landmarks.height_scale > 0.5f && skel.landmarks.height_scale < 1.6f)
                       ? skel.landmarks.height_scale : height_scale_fallback;
  OralSalivaLandmarks lm = make_default_oral_saliva_landmarks(hs, skel.landmarks.standing_floor_y);
  lm.head_pivot = skel.landmarks.foramen_magnum_center;

  const ProceduralBoneMesh *jaw = nullptr, *up_t = nullptr, *lo_t = nullptr, *tongue = nullptr, *palate = nullptr;
  for (const auto& p : skel.parts) {
    if (p.positions.empty()) continue;
    if (p.name == "Jaw") jaw = &p;
    else if (p.name == "UpperDentition16") up_t = &p;
    else if (p.name == "LowerDentition16") lo_t = &p;
    else if (p.name == "Oral_TongueBody") tongue = &p;
    else if (p.name == "Oral_PalateGingivaUvula") palate = &p;
  }

  bool any_found = false;
  V3 mc = to_v3(lm.mouth_center);
  if (up_t && lo_t) {
    V3 umn{}, umx{}, lmn{}, lmx{};
    bbox_of_mesh(*up_t, umn, umx); bbox_of_mesh(*lo_t, lmn, lmx); any_found = true;
    const float cx = 0.5f * (lmn.x + lmx.x), cy = 0.5f * (umn.y + lmx.y), fz = std::max(umx.z, lmx.z);
    mc = {cx, cy, fz + 0.009f * hs}; lm.mouth_center = to_a3(mc);
    lm.lower_arch_rx = clampf(0.5f * (lmx.x - lmn.x) * 0.94f, 0.018f * hs, 0.035f * hs);
    lm.lower_arch_rz = clampf((lmx.z - lmn.z) * 0.92f, 0.020f * hs, 0.040f * hs);
    static constexpr float kTx[4] = {-0.54f, -0.16f, 0.16f, 0.54f};
    for (size_t i = 0u; i < 4u; ++i) {
      const float x = cx + kTx[i] * lm.lower_arch_rx, z = fz - 0.005f * hs * (kTx[i] * kTx[i]);
      lm.upper_dental_cusps[i] = {x, cy + 0.00035f * hs, z};
      lm.lower_dental_cusps[i] = {x, cy - 0.00035f * hs, z};
    }
    for (size_t i = 0u; i < 3u; ++i) {
      const float z = fz - (0.008f + 0.012f * static_cast<float>(i)) * hs;
      const float y = umx.y + (0.0075f + 0.003f * static_cast<float>(i)) * hs;
      lm.hard_palate_rugae_stations[i] = {cx, y, z};
      lm.tongue_dorsum_stations[i] = {cx, y - 0.0008f * hs, z};
    }
    lm.sublingual_basin_center = {cx, lmn.y - 0.003f * hs, 0.5f * (lmn.z + lmx.z) + 0.004f * hs};
    lm.sublingual_caruncle_left = {cx + 0.0045f * hs, lmn.y - 0.001f * hs, lmx.z - 0.008f * hs};
    lm.sublingual_caruncle_right = {cx - 0.0045f * hs, lmn.y - 0.001f * hs, lmx.z - 0.008f * hs};
  }
  if (jaw) {
    V3 jmn{}, jmx{}; bbox_of_mesh(*jaw, jmn, jmx); any_found = true;
    const float jcx = 0.5f * (jmn.x + jmx.x);
    lm.tmj_pivot = {jcx, jmx.y - 0.006f * hs, jmn.z + 0.010f * hs};
    lm.chin_prominence = {jcx, jmn.y + 0.008f * hs, jmx.z + 0.005f * hs};
    if (!up_t || !lo_t) {
      mc = {jcx, jmn.y + 0.042f * hs, jmx.z + 0.010f * hs}; lm.mouth_center = to_a3(mc);
      lm.sublingual_basin_center = {jcx, jmn.y + 0.018f * hs, jmx.z - 0.025f * hs};
    }
  }
  if (tongue) {
    V3 tmn{}, tmx{}; bbox_of_mesh(*tongue, tmn, tmx); any_found = true;
    const float tcx = 0.5f * (tmn.x + tmx.x), y = tmx.y - 0.0015f * hs;
    for (size_t i = 0u; i < 3u; ++i) {
      const float z = lerpf(tmn.z, tmx.z, 0.85f - 0.28f * static_cast<float>(i));
      lm.tongue_dorsum_stations[i] = {tcx, y, z};
      if (!palate) lm.hard_palate_rugae_stations[i] = {tcx, y + 0.0008f * hs, z};
    }
    lm.sublingual_basin_center = {tcx, tmn.y + 0.002f * hs, lerpf(tmn.z, tmx.z, 0.62f)};
  }
  if (palate) {
    V3 pmn{}, pmx{}; bbox_of_mesh(*palate, pmn, pmx); any_found = true;
    const float pcx = 0.5f * (pmn.x + pmx.x), py = lerpf(pmn.y, pmx.y, 0.72f);
    for (size_t i = 0u; i < 3u; ++i) {
      const float z = lerpf(pmn.z, pmx.z, 0.82f - 0.24f * static_cast<float>(i));
      lm.hard_palate_rugae_stations[i] = {pcx, py, z};
      if (!tongue) lm.tongue_dorsum_stations[i] = {pcx, py - 0.0008f * hs, z};
    }
  }
  if (any_found) populate_lip_and_parotid_landmarks(lm, mc, clampf(lm.lower_arch_rx * 0.92f, 0.019f * hs, 0.030f * hs));
  lm.attached_to_skeleton = any_found;
  return lm;
}

void attach_oral_saliva_meshes_to_skeleton(ProceduralSkeleton& skel, const OralSalivaMeshes& meshes) {
  auto upsert = [&](const ProceduralBoneMesh& m) {
    if (m.positions.empty() || m.indices.empty()) return;
    for (auto& ex : skel.parts) if (ex.name == m.name) { ex = m; return; }
    skel.parts.push_back(m);
  };
  upsert(meshes.sublingual_pool); upsert(meshes.saliva_strands);
  upsert(meshes.micro_bubbles); upsert(meshes.drool_flow);
}

// --- 3. OralSalivaSystem Core Lifecycle & Kinematics ---

template <typename RangeFn>
void OralSalivaSystem::run_parallel_range(size_t b, size_t e, RangeFn&& fn, size_t min_chunk) const {
  if (e <= b) return;
  if (config_.thread_count == 1u || (e - b) <= min_chunk) { fn(b, e); return; }
  bs::parallel_for_range(b, e, std::forward<RangeFn>(fn), min_chunk);
}

OralSalivaSystem::OralSalivaSystem(const OralSalivaConfig& config)
    : config_(config), landmarks_(make_default_oral_saliva_landmarks(1.0f, config.floor_y_m)),
      strand_solver_(), drool_solver_() {
  sanitize_config(); gland_state_ = evaluate_salivary_gland_state(config_);
  initialize_solvers(); reset(config_.residual_film_ml);
}

OralSalivaSystem::OralSalivaSystem(const OralSalivaConfig& config, const ProceduralSkeleton& skeleton)
    : config_(config), landmarks_(extract_oral_saliva_landmarks(skeleton, 1.0f)),
      strand_solver_(), drool_solver_() {
  config_.floor_y_m = landmarks_.floor_y_m;
  sanitize_config(); gland_state_ = evaluate_salivary_gland_state(config_);
  initialize_solvers(); reset(config_.residual_film_ml);
}

void OralSalivaSystem::sanitize_config() noexcept {
  config_.stimulation_01 = clamp01(config_.stimulation_01);
  config_.hydration_01 = clamp01(config_.hydration_01);
  config_.age_years = clampf(config_.age_years, 18.0f, 95.0f);
  config_.mucin_richness_01 = clamp01(config_.mucin_richness_01);
  config_.parotid_scale = clampf(config_.parotid_scale, 0.0f, 6.0f);
  config_.submandibular_scale = clampf(config_.submandibular_scale, 0.0f, 6.0f);
  config_.sublingual_scale = clampf(config_.sublingual_scale, 0.0f, 6.0f);
  config_.minor_gland_scale = clampf(config_.minor_gland_scale, 0.0f, 6.0f);
  config_.jaw_open_deg = clampf(config_.jaw_open_deg, 0.0f, 42.0f);
  config_.lip_parting_mm = clampf(config_.lip_parting_mm, 0.0f, 38.0f);
  config_.tongue_protrusion_01 = clamp01(config_.tongue_protrusion_01);
  config_.tongue_palate_gap_mm = clampf(config_.tongue_palate_gap_mm, 0.0f, 25.0f);
  config_.head_pitch_deg = clampf(config_.head_pitch_deg, -45.0f, 60.0f);
  config_.head_roll_deg = clampf(config_.head_roll_deg, -45.0f, 45.0f);
  config_.residual_film_ml = clampf(config_.residual_film_ml, 0.05f, 0.80f);
  config_.swallow_threshold_ml = clampf(config_.swallow_threshold_ml, config_.residual_film_ml + 0.15f, 4.50f);
  config_.swallow_duration_s = clampf(config_.swallow_duration_s, 0.25f, 2.50f);
  config_.chin_wettability_01 = clampf(config_.chin_wettability_01, 0.15f, 0.98f);
  if (!std::isfinite(config_.floor_y_m)) config_.floor_y_m = -0.91f;
}

void OralSalivaSystem::attach_skeleton(const ProceduralSkeleton& skel) {
  landmarks_ = extract_oral_saliva_landmarks(skel, landmarks_.height_scale);
  config_.floor_y_m = landmarks_.floor_y_m; initialize_solvers(); reset(pool_volume_ml_);
}
void OralSalivaSystem::set_landmarks(const OralSalivaLandmarks& lm) {
  landmarks_ = lm; config_.floor_y_m = landmarks_.floor_y_m; initialize_solvers(); reset(pool_volume_ml_);
}
void OralSalivaSystem::set_thread_count(uint32_t threads) noexcept {
  config_.thread_count = threads; strand_solver_.set_thread_count(threads); drool_solver_.set_thread_count(threads);
}

void OralSalivaSystem::set_config(const OralSalivaConfig& config) {
  const float prev_floor = config_.floor_y_m;
  config_ = config; sanitize_config();
  gland_state_ = evaluate_salivary_gland_state(config_);
  strand_solver_.set_thread_count(config_.thread_count); drool_solver_.set_thread_count(config_.thread_count);
  if (std::fabs(config_.floor_y_m - prev_floor) > 1e-5f) {
    auto dcfg = drool_solver_.config(); dcfg.floor_y_m = config_.floor_y_m; drool_solver_.set_config(dcfg);
    auto scfg = strand_solver_.config(); scfg.floor_y_m = config_.floor_y_m; strand_solver_.set_config(scfg);
  }
  sync_rheology_to_solvers();
  update_posed_landmarks_and_surfaces(0.0f, false);
  solve_sublingual_pool_surface();
  refresh_bubble_world_poses();
}

void OralSalivaSystem::initialize_solvers() {
  bs::physics::BioFluidSolverConfig scfg{};
  scfg.gravity_m_s2 = {0.0f, -kGravityMag, 0.0f}; scfg.particle_radius_m = 0.0014f; scfg.smoothing_radius_m = 0.0048f;
  scfg.max_substep_dt_s = 0.005f; scfg.floor_y_m = config_.floor_y_m; scfg.enable_floor = true;
  scfg.enable_overhang_dripping = false; scfg.enable_filaments = true;
  scfg.enable_evaporation = false; scfg.enable_absorption = false; scfg.filament_node_count = 11u;
  strand_solver_ = bs::physics::BioFluidSolver(scfg); strand_solver_.set_thread_count(config_.thread_count);

  bs::physics::BioFluidSolverConfig dcfg = scfg;
  dcfg.particle_radius_m = 0.0017f; dcfg.smoothing_radius_m = 0.0056f; dcfg.floor_wettability_01 = 0.68f;
  dcfg.enable_overhang_dripping = true; dcfg.rivulet_bead_threshold_m = 0.00020f;
  drool_solver_ = bs::physics::BioFluidSolver(dcfg); drool_solver_.set_thread_count(config_.thread_count);
  sync_rheology_to_solvers(); rebuild_solver_meshes();
}

void OralSalivaSystem::sync_rheology_to_solvers() {
  bs::physics::BioFluidRheology r = gland_state_.solver_rheology; r.species_id = kSalivaSpeciesId;
  strand_solver_.register_rheology(r); drool_solver_.register_rheology(r);
}

void OralSalivaSystem::rebuild_solver_meshes() {
  for (size_t k = 0u; k < kStrandSlotCount; ++k) {
    StrandSlot& sl = strand_slots_[k]; sl = StrandSlot{};
    if (k == 0u) { sl.site = SalivaStrandSite::CommissureLeft; sl.station_index = 0u; }
    else if (k == 1u) { sl.site = SalivaStrandSite::CommissureRight; sl.station_index = 1u; }
    else if (k < 7u) { sl.site = SalivaStrandSite::InterLabial; sl.station_index = static_cast<uint32_t>(k - 2u); }
    else if (k < 11u) { sl.site = SalivaStrandSite::InterDental; sl.station_index = static_cast<uint32_t>(k - 7u); }
    else { sl.site = SalivaStrandSite::TonguePalate; sl.station_index = static_cast<uint32_t>(k - 11u); }
    sl.upper_vertex = sl.lower_vertex = static_cast<uint32_t>(k * 3u);
  }

  std::array<std::array<float, 3>, kStrandSlotCount> up_w{}, lo_w{};
  compute_posed_strand_anchors(up_w, lo_w);
  auto mk_anchor = [&](uint32_t sid, const std::array<std::array<float, 3>, kStrandSlotCount>& pts, float ys) {
    bs::physics::BioFluidSurfaceMesh sm{}; sm.surface_id = sid; sm.wettability_01 = 0.90f;
    sm.positions.reserve(kStrandSlotCount * 3u); sm.indices.reserve(kStrandSlotCount * 3u);
    for (size_t k = 0u; k < kStrandSlotCount; ++k) {
      const uint32_t b = static_cast<uint32_t>(sm.positions.size()); const V3 p = to_v3(pts[k]);
      sm.positions.push_back(to_a3(p));
      sm.positions.push_back(to_a3(p + V3{0.0009f, ys * 0.0002f, 0.0f}));
      sm.positions.push_back(to_a3(p + V3{0.0f, ys * 0.0002f, 0.0009f}));
      sm.indices.push_back(b); sm.indices.push_back(b + 1u); sm.indices.push_back(b + 2u);
    }
    return sm;
  };
  strand_solver_.add_surface_mesh(mk_anchor(kUpperOralSurfaceId, up_w, 1.0f));
  strand_solver_.add_surface_mesh(mk_anchor(kLowerOralSurfaceId, lo_w, -1.0f));

  bs::physics::BioFluidSurfaceMesh chin{};
  chin.surface_id = kChinSurfaceId; chin.wettability_01 = config_.chin_wettability_01;
  build_chin_vertex_positions(chin.positions, &chin_v_coords_);
  chin_u_coords_.clear(); chin_u_coords_.reserve(chin.positions.size());
  for (int j = 0; j <= kChinGridV; ++j)
    for (int i = 0; i <= kChinGridU; ++i)
      chin_u_coords_.push_back(2.0f * (static_cast<float>(i) / static_cast<float>(kChinGridU)) - 1.0f);

  chin_indices_.clear(); chin_indices_.reserve(static_cast<size_t>(kChinGridU * kChinGridV * 6));
  const int stride = kChinGridU + 1;
  for (int j = 0; j < kChinGridV; ++j)
    for (int i = 0; i < kChinGridU; ++i) {
      const uint32_t a = static_cast<uint32_t>(j * stride + i), b = a + 1u, c = a + static_cast<uint32_t>(stride), d = c + 1u;
      chin_indices_.push_back(a); chin_indices_.push_back(c); chin_indices_.push_back(d);
      chin_indices_.push_back(a); chin_indices_.push_back(d); chin_indices_.push_back(b);
    }
  chin.indices = chin_indices_;
  drool_solver_.add_surface_mesh(std::move(chin));

  const size_t ov_vi = static_cast<size_t>(((kChinGridV * 4) / 5) * stride + (kChinGridU / 2));
  drool_probe_pos_ = drool_solver_.surfaces()[0].positions[ov_vi];
  bs::physics::BioFluidContactProbe probe{};
  probe.position = probe.prev_position = drool_probe_pos_;
  probe.radius_m = 0.0022f; probe.wettability_01 = 0.58f; probe.active = true;
  drool_probe_id_ = drool_solver_.add_contact_probe(probe);

  cached_jaw_deg_ = config_.jaw_open_deg; cached_lip_mm_ = config_.lip_parting_mm;
  cached_tongue_prot_ = config_.tongue_protrusion_01; cached_tongue_gap_ = config_.tongue_palate_gap_mm;
  cached_pitch_deg_ = config_.head_pitch_deg; cached_roll_deg_ = config_.head_roll_deg;
}

void OralSalivaSystem::reset(float initial_pool_ml) {
  sanitize_config(); gland_state_ = evaluate_salivary_gland_state(config_); sync_rheology_to_solvers();
  strand_solver_.reset_fluid_state(); drool_solver_.reset_fluid_state();
  const float iv = (initial_pool_ml >= 0.0f && std::isfinite(initial_pool_ml)) ? clampf(initial_pool_ml, 0.0f, 5.5f) : config_.residual_film_ml;
  pool_volume_ml_ = iv; initial_pool_volume_ml_ = static_cast<double>(iv);
  total_secreted_ml_ = total_swallowed_ml_ = total_overflow_ml_ = 0.0; sim_time_s_ = 0.0;
  prev_jaw_open_deg_ = config_.jaw_open_deg; last_overflow_rate_ml_s_ = 0.0f;
  swallow_active_ = false; swallow_elapsed_s_ = swallow_target_excess_ml_ = swallow_prev_progress_ = 0.0f; swallow_count_ = 0u;
  total_strands_spawned_ = total_strands_snapped_ = 0u; max_observed_strand_age_s_ = max_observed_strand_length_m_ = 0.0f;
  active_strands_.clear(); next_bubble_id_ = 1u; bubbles_popped_ = bubbles_formed_ = 0u;
  rng_state_ = (config_.seed != 0u) ? config_.seed : 202607u;
  drool_probe_falling_ = false; drool_probe_fall_vy_ = drool_probe_fall_time_s_ = drool_probe_return_t_ = 0.0f;
  prev_overhang_drops_ = 0u;

  update_posed_landmarks_and_surfaces(0.0f, true);
  std::array<std::array<float, 3>, kStrandSlotCount> up_w{}, lo_w{};
  compute_posed_strand_anchors(up_w, lo_w);
  for (size_t k = 0u; k < kStrandSlotCount; ++k) {
    const float g = len3(to_v3(up_w[k]) - to_v3(lo_w[k]));
    strand_slots_[k].active_filament_id = 0u; strand_slots_[k].prev_gap_m = g;
    strand_slots_[k].cooldown_s = 0.0f; strand_slots_[k].was_close = (g <= 0.0028f);
  }
  solve_sublingual_pool_surface(); seed_initial_micro_bubbles(); refresh_bubble_world_poses();
}

void OralSalivaSystem::set_pool_volume_ml(float volume_ml) noexcept {
  const float c = clampf(volume_ml, 0.0f, 6.0f);
  initial_pool_volume_ml_ += static_cast<double>(c) - static_cast<double>(pool_volume_ml_);
  pool_volume_ml_ = c; solve_sublingual_pool_surface(); refresh_bubble_world_poses();
}

bool OralSalivaSystem::trigger_swallow() noexcept {
  if (swallow_active_ || (pool_volume_ml_ - config_.residual_film_ml) <= 0.02f) return false;
  swallow_active_ = true; swallow_elapsed_s_ = 0.0f;
  swallow_target_excess_ml_ = pool_volume_ml_ - config_.residual_film_ml;
  swallow_prev_progress_ = 0.0f; ++swallow_count_;
  return true;
}

float OralSalivaSystem::compute_effective_lip_parting_mm() const noexcept {
  return config_.couple_lips_to_jaw
             ? std::max(config_.lip_parting_mm, config_.jaw_open_deg * 1.12f * landmarks_.height_scale)
             : config_.lip_parting_mm;
}

float OralSalivaSystem::compute_lip_dam_capacity_ml() const noexcept {
  const float open_f = smoothstep01(1.5f, 16.0f, compute_effective_lip_parting_mm());
  const float tilt = clamp01(std::max(smoothstep01(3.0f, 28.0f, config_.head_pitch_deg),
                                      0.72f * smoothstep01(10.0f, 38.0f, std::fabs(config_.head_roll_deg))));
  return clampf(4.80f - 1.50f * open_f - 1.35f * tilt - 1.58f * open_f * tilt, 0.36f, 5.00f);
}

std::array<float, 3> OralSalivaSystem::pose_mandible_local(const std::array<float, 3>& p_rest) const noexcept {
  V3 p = rotate_x_about(to_v3(p_rest), to_v3(landmarks_.tmj_pivot), config_.jaw_open_deg * kDeg2Rad);
  p.z += 0.0055f * landmarks_.height_scale * (config_.jaw_open_deg / 42.0f);
  return to_a3(p);
}
std::array<float, 3> OralSalivaSystem::pose_head_local_to_world(const std::array<float, 3>& p_loc) const noexcept {
  const V3 piv = to_v3(landmarks_.head_pivot);
  return to_a3(piv + rotate_roll_pitch_dir(to_v3(p_loc) - piv, config_.head_roll_deg * kDeg2Rad, config_.head_pitch_deg * kDeg2Rad));
}
std::array<float, 3> OralSalivaSystem::pose_dir_local_to_world(const std::array<float, 3>& d_loc) const noexcept {
  return to_a3(safe_norm3(rotate_roll_pitch_dir(to_v3(d_loc), config_.head_roll_deg * kDeg2Rad, config_.head_pitch_deg * kDeg2Rad), {0.0f, 1.0f, 0.0f}));
}
std::array<float, 3> OralSalivaSystem::world_dir_to_head_local(const std::array<float, 3>& d_w) const noexcept {
  return to_a3(safe_norm3(inv_rotate_roll_pitch_dir(to_v3(d_w), config_.head_roll_deg * kDeg2Rad, config_.head_pitch_deg * kDeg2Rad), {0.0f, -1.0f, 0.0f}));
}

void OralSalivaSystem::compute_posed_strand_anchors(
    std::array<std::array<float, 3>, kStrandSlotCount>& up_w,
    std::array<std::array<float, 3>, kStrandSlotCount>& lo_w) const noexcept {
  const float hs = landmarks_.height_scale, eff_lip_m = compute_effective_lip_parting_mm() * 0.001f;
  const float jaw_rad = config_.jaw_open_deg * kDeg2Rad, tg_m = config_.tongue_palate_gap_mm * 0.001f;
  const float tp_m = config_.tongue_protrusion_01 * 0.018f * hs, cgap = 0.0006f * hs + 0.52f * eff_lip_m;

  for (size_t s = 0u; s < 2u; ++s) {
    const V3 c = to_v3((s == 0u) ? landmarks_.commissure_left : landmarks_.commissure_right);
    up_w[s] = pose_head_local_to_world(to_a3(c + V3{0.0f, 0.28f * cgap, 0.0f}));
    lo_w[s] = pose_head_local_to_world(to_a3(c + V3{0.0f, -0.72f * cgap, -0.08f * cgap}));
  }
  static constexpr float kLw[5] = {0.62f, 0.86f, 1.00f, 0.86f, 0.62f};
  for (size_t i = 0u; i < 5u; ++i) {
    const V3 ur = to_v3(landmarks_.upper_lip_wet_stations[i]), lr = to_v3(landmarks_.lower_lip_wet_stations[i]);
    const float w = kLw[i];
    const V3 lj = to_v3(pose_mandible_local(to_a3(lr)));
    const V3 le = lr + V3{0.0f, -0.80f * eff_lip_m * w, -0.10f * eff_lip_m * w};
    up_w[2u + i] = pose_head_local_to_world(to_a3(ur + V3{0.0f, 0.20f * eff_lip_m * w, 0.0f}));
    lo_w[2u + i] = pose_head_local_to_world(to_a3(((lr.y - lj.y) >= (lr.y - le.y)) ? (lr + (lj - lr) * w) : le));
  }
  for (size_t i = 0u; i < 4u; ++i) {
    up_w[7u + i] = pose_head_local_to_world(landmarks_.upper_dental_cusps[i]);
    lo_w[7u + i] = pose_head_local_to_world(pose_mandible_local(landmarks_.lower_dental_cusps[i]));
  }
  for (size_t i = 0u; i < 3u; ++i) {
    const V3 tj = rotate_x_about(to_v3(landmarks_.tongue_dorsum_stations[i]), to_v3(landmarks_.tmj_pivot), 0.55f * jaw_rad);
    const float sw = 1.0f - 0.14f * static_cast<float>(i);
    up_w[11u + i] = pose_head_local_to_world(landmarks_.hard_palate_rugae_stations[i]);
    lo_w[11u + i] = pose_head_local_to_world(to_a3(tj + V3{0.0f, -tg_m * sw, tp_m * sw}));
  }
}

void OralSalivaSystem::build_chin_vertex_positions(
    std::vector<std::array<float, 3>>& out_pos, std::vector<float>* out_v) const {
  const float hs = landmarks_.height_scale, hw = 0.028f * hs;
  const V3 mc = to_v3(landmarks_.mouth_center);
  const float ldrop = std::max(0.0f, config_.lip_parting_mm * 0.001f - config_.jaw_open_deg * 0.00085f * hs);
  const size_t nv = static_cast<size_t>((kChinGridU + 1) * (kChinGridV + 1));
  out_pos.resize(nv); if (out_v) out_v->resize(nv);
  size_t idx = 0u;
  for (int j = 0; j <= kChinGridV; ++j) {
    const float v = static_cast<float>(j) / static_cast<float>(kChinGridV);
    float dy = 0.0f, dz = 0.0f; eval_chin_profile(v, hs, dy, dz);
    for (int i = 0; i <= kChinGridU; ++i) {
      const float u = 2.0f * (static_cast<float>(i) / static_cast<float>(kChinGridU)) - 1.0f;
      const float lm = (1.0f - smoothstep01(0.0f, 0.45f, v)) * (1.0f - 0.55f * u * u);
      const V3 pm{mc.x + u * hw * (1.0f - 0.18f * v * v), mc.y + dy - ldrop * 0.55f * lm, mc.z + dz - 0.0135f * hs * (u * u)};
      out_pos[idx] = pose_head_local_to_world(pose_mandible_local(to_a3(pm)));
      if (out_v) (*out_v)[idx] = v;
      ++idx;
    }
  }
}

void OralSalivaSystem::update_posed_landmarks_and_surfaces(float dt_s, bool force_update) {
  const bool dirty = force_update || std::fabs(config_.jaw_open_deg - cached_jaw_deg_) > 1e-4f ||
                     std::fabs(config_.lip_parting_mm - cached_lip_mm_) > 1e-4f ||
                     std::fabs(config_.tongue_protrusion_01 - cached_tongue_prot_) > 1e-4f ||
                     std::fabs(config_.tongue_palate_gap_mm - cached_tongue_gap_) > 1e-4f ||
                     std::fabs(config_.head_pitch_deg - cached_pitch_deg_) > 1e-4f ||
                     std::fabs(config_.head_roll_deg - cached_roll_deg_) > 1e-4f;
  if (!dirty) return;
  std::array<std::array<float, 3>, kStrandSlotCount> up_w{}, lo_w{};
  compute_posed_strand_anchors(up_w, lo_w);
  std::vector<std::array<float, 3>> up_p(kStrandSlotCount * 3u), lo_p(kStrandSlotCount * 3u);
  for (size_t k = 0u; k < kStrandSlotCount; ++k) {
    const V3 pu = to_v3(up_w[k]), pl = to_v3(lo_w[k]);
    up_p[k * 3u] = to_a3(pu); up_p[k * 3u + 1u] = to_a3(pu + V3{0.0009f, 0.0002f, 0.0f}); up_p[k * 3u + 2u] = to_a3(pu + V3{0.0f, 0.0002f, 0.0009f});
    lo_p[k * 3u] = to_a3(pl); lo_p[k * 3u + 1u] = to_a3(pl + V3{0.0009f, -0.0002f, 0.0f}); lo_p[k * 3u + 2u] = to_a3(pl + V3{0.0f, -0.0002f, 0.0009f});
  }
  strand_solver_.update_surface_mesh_positions(kUpperOralSurfaceId, up_p, dt_s);
  strand_solver_.update_surface_mesh_positions(kLowerOralSurfaceId, lo_p, dt_s);
  std::vector<std::array<float, 3>> cp; build_chin_vertex_positions(cp, nullptr);
  drool_solver_.update_surface_mesh_positions(kChinSurfaceId, cp, dt_s);
  cached_jaw_deg_ = config_.jaw_open_deg; cached_lip_mm_ = config_.lip_parting_mm;
  cached_tongue_prot_ = config_.tongue_protrusion_01; cached_tongue_gap_ = config_.tongue_palate_gap_mm;
  cached_pitch_deg_ = config_.head_pitch_deg; cached_roll_deg_ = config_.head_roll_deg;
}

// --- 4. Gravity-Aligned Sublingual Pool & Concave Capillary Meniscus Solver ---

void OralSalivaSystem::solve_sublingual_pool_surface() {
  pool_sol_ = PoolSurfaceSolution{};
  const BasinGeom bg = make_basin_geom(landmarks_, config_.jaw_open_deg);
  const V3 g_head = to_v3(world_dir_to_head_local({0.0f, -1.0f, 0.0f}));
  const V3 up_loc = neg3(safe_norm3(rotate_x_about(g_head, {0.0f, 0.0f, 0.0f}, -bg.floor_jaw_rad), {0.0f, -1.0f, 0.0f}));
  pool_sol_.up_local = to_a3(up_loc);
  auto to_w = [&](const V3& pb) -> V3 {
    return to_v3(pose_head_local_to_world(to_a3(rotate_x_about(pb, to_v3(landmarks_.tmj_pivot), bg.floor_jaw_rad) + V3{0.0f, 0.0f, bg.glide})));
  };
  if (pool_volume_ml_ <= 1e-4f) {
    pool_sol_.centroid_local = to_a3(bg.bc); pool_sol_.centroid_world = to_a3(to_w(bg.bc)); return;
  }

  const float up_y = std::max(0.22f, up_loc.y), sx = up_loc.x / up_y, sz = up_loc.z / up_y;
  auto phi = [&](float xr, float zr) noexcept { return bg.floor_y(xr, zr) + sx * xr + sz * zr; };
  float best_phi = std::numeric_limits<float>::max(), max_phi = -std::numeric_limits<float>::max(), dx = 0.0f, dz = 0.0f;
  for (int ix = -8; ix <= 8; ++ix) {
    const float xr = (static_cast<float>(ix) / 8.0f) * bg.rx * 0.92f;
    for (int iz = -8; iz <= 8; ++iz) {
      const float zr = (static_cast<float>(iz) / 8.0f) * bg.rz * 0.92f;
      if (!bg.inside(xr, zr)) continue;
      const float pv = phi(xr, zr);
      if (pv < best_phi) { best_phi = pv; dx = xr; dz = zr; }
      if (pv > max_phi) max_phi = pv;
    }
  }
  float stp = 0.06f * std::min(bg.rx, bg.rz);
  for (int it = 0; it < 5; ++it, stp *= 0.5f) {
    static constexpr float kD[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
    for (int d = 0; d < 4; ++d) {
      const float nx = dx + kD[d][0] * stp, nz = dz + kD[d][1] * stp;
      if (bg.inside(nx, nz, 0.96f)) { const float pv = phi(nx, nz); if (pv < best_phi) { best_phi = pv; dx = nx; dz = nz; } }
    }
  }

  std::array<float, kPoolAzimuthSegs> r_wall{}, c_th{}, s_th{};
  const float max_rb = 2.2f * std::max(bg.rx, bg.rz), dth = kTwoPi / static_cast<float>(kPoolAzimuthSegs);
  for (int j = 0; j < kPoolAzimuthSegs; ++j) {
    const size_t ju = static_cast<size_t>(j);
    const float th = dth * static_cast<float>(j); c_th[ju] = std::cos(th); s_th[ju] = std::sin(th);
    float lo = 0.0f, hi = max_rb;
    for (int b = 0; b < 18; ++b) { const float m = 0.5f * (lo + hi); if (bg.inside(dx + m * c_th[ju], dz + m * s_th[ju])) lo = m; else hi = m; }
    r_wall[ju] = std::max(0.0012f * bg.hs, lo);
  }

  auto eval_vol = [&](float c_val, std::array<float, kPoolAzimuthSegs>& orw, std::array<bool, kPoolAzimuthSegs>& owc) noexcept {
    float vol = 0.0f;
    for (int j = 0; j < kPoolAzimuthSegs; ++j) {
      const size_t ju = static_cast<size_t>(j);
      float rw = r_wall[ju]; bool wc = true;
      if (phi(dx + rw * c_th[ju], dz + rw * s_th[ju]) > c_val) {
        wc = false; float lo = 0.0f, hi = rw;
        for (int b = 0; b < 14; ++b) { const float m = 0.5f * (lo + hi); if (phi(dx + m * c_th[ju], dz + m * s_th[ju]) <= c_val) lo = m; else hi = m; }
        rw = std::max(0.0008f * bg.hs, lo);
      }
      orw[ju] = rw; owc[ju] = wc;
      const float dr = rw / 6.0f;
      for (int q = 0; q < 6; ++q) {
        const float rm = (static_cast<float>(q) + 0.5f) * dr;
        vol += std::max(0.0f, c_val - phi(dx + rm * c_th[ju], dz + rm * s_th[ju])) * rm * dr * dth;
      }
    }
    return vol;
  };

  float c_lo = best_phi, c_hi = max_phi + 0.025f * bg.hs;
  std::array<float, kPoolAzimuthSegs> rw_t{}; std::array<bool, kPoolAzimuthSegs> wc_t{};
  for (int it = 0; it < 22; ++it) {
    const float cm = 0.5f * (c_lo + c_hi);
    if (eval_vol(cm, rw_t, wc_t) < pool_volume_ml_ * kMlToM3) c_lo = cm; else c_hi = cm;
  }
  const float c_sol = 0.5f * (c_lo + c_hi);
  (void)eval_vol(c_sol, pool_sol_.r_wet, pool_sol_.wall_contact);

  // Young-Laplace / Jurin concave capillary wall meniscus: h_men ~ l_c * sqrt(2 * (1 - sin(theta_c))).
  const float l_cap = std::sqrt(std::max(0.01f, gland_state_.surface_tension_n_m) /
                                (std::max(500.0f, gland_state_.catalog_props.density_kg_m3) * kGravityMag));
  const float sin_tc = std::sin(clampf(gland_state_.solver_rheology.contact_angle_deg, 24.0f, 60.0f) * kDeg2Rad);
  const float jurin_m = l_cap * std::sqrt(std::max(0.05f, 2.0f * (1.0f - sin_tc)));
  const float h_men = clampf(0.42f * jurin_m * (0.82f + 0.36f * gland_state_.mucin_fraction_01), 0.00050f, 0.00150f) *
                      smoothstep01(0.04f, 0.35f, pool_volume_ml_);
  pool_sol_.valid = true; pool_sol_.plane_c = c_sol; pool_sol_.deep_x = dx; pool_sol_.deep_z = dz; pool_sol_.meniscus_height_m = h_men;

  double sv = 0.0, cx = 0.0, cy = 0.0, cz = 0.0;
  for (int j = 0; j < kPoolAzimuthSegs; ++j) {
    const size_t ju = static_cast<size_t>(j);
    const float rw = pool_sol_.r_wet[ju], dr = rw / 6.0f;
    for (int q = 0; q < 6; ++q) {
      const float rm = (static_cast<float>(q) + 0.5f) * dr, xr = dx + rm * c_th[ju], zr = dz + rm * s_th[ju];
      const float yf = bg.floor_y(xr, zr), dh = std::max(0.0f, (c_sol - sx * xr - sz * zr) - yf);
      const double dv = static_cast<double>(dh * rm * dr * dth);
      if (dv > 0.0) { sv += dv; cx += dv * (bg.bc.x + xr); cy += dv * (yf + 0.5f * dh); cz += dv * (bg.bc.z + zr); }
    }
    const float rxr = dx + rw * c_th[ju], rzr = dz + rw * s_th[ju], yfr = bg.floor_y(rxr, rzr);
    const V3 rl{bg.bc.x + rxr, std::max(yfr + 0.00025f, (c_sol - sx * rxr - sz * rzr) + h_men * (pool_sol_.wall_contact[ju] ? 1.0f : 0.45f)), bg.bc.z + rzr};
    pool_sol_.rim_local[ju] = to_a3(rl); pool_sol_.rim_world[ju] = to_a3(to_w(rl));
  }
  const V3 cl = (sv > 1e-14) ? V3{static_cast<float>(cx / sv), static_cast<float>(cy / sv), static_cast<float>(cz / sv)}
                             : V3{bg.bc.x + dx, bg.base_y + 0.001f, bg.bc.z + dz};
  pool_sol_.centroid_local = to_a3(cl); pool_sol_.centroid_world = to_a3(to_w(cl));
}

// --- 5. Simulation Step: Secretion, Swallowing, Strands, Micro-Bubbles & Drool ---

void OralSalivaSystem::step_swallow_cycle(float dt_s) {
  if (config_.auto_swallow_enabled && !swallow_active_ && pool_volume_ml_ >= config_.swallow_threshold_ml) (void)trigger_swallow();
  if (!swallow_active_) return;
  swallow_elapsed_s_ += dt_s;
  const float u = clamp01(swallow_elapsed_s_ / std::max(0.15f, config_.swallow_duration_s));
  // Tri-phasic deglutition bolus clearance (Logemann / Dodds):
  //   [0.00..0.22] oral preparatory tongue-tip seal (~10% early bolus gathering),
  //   [0.22..0.72] oral propulsive peristaltic wave (~76% rapid bolus sweep, viscosity-damped),
  //   [0.72..1.00] pharyngeal stripping & residual mucosal pellicle equilibration (~14%).
  const float visc_lag = clampf(std::pow(std::max(0.008f, gland_state_.zero_shear_viscosity_pa_s) / 0.040f, 0.14f), 0.90f, 1.18f);
  const float u_eff = clamp01(std::pow(u, visc_lag));
  float prog = 0.0f;
  if (u_eff < 0.22f) {
    prog = 0.10f * smoothstep01(0.0f, 0.22f, u_eff);
  } else if (u_eff < 0.72f) {
    prog = 0.10f + 0.76f * smoothstep01(0.22f, 0.72f, u_eff);
  } else {
    prog = 0.86f + 0.14f * smoothstep01(0.72f, 1.00f, u_eff);
  }
  const float dprog = std::max(0.0f, prog - swallow_prev_progress_);
  swallow_prev_progress_ = prog;
  const float avail = std::max(0.0f, pool_volume_ml_ - config_.residual_film_ml);
  float clr = (u >= 0.999f) ? avail : (swallow_target_excess_ml_ * dprog + gland_state_.total_secretion_ml_per_s * dt_s * (0.35f + 0.65f * prog));
  clr = std::min(avail, std::max(0.0f, clr));
  pool_volume_ml_ = std::max(0.0f, pool_volume_ml_ - clr);
  total_swallowed_ml_ += static_cast<double>(clr);
  if (u >= 1.0f) { swallow_active_ = false; swallow_elapsed_s_ = swallow_target_excess_ml_ = swallow_prev_progress_ = 0.0f; }
}

void OralSalivaSystem::step_oral_strands(float dt_s) {
  std::array<std::array<float, 3>, kStrandSlotCount> up_w{}, lo_w{};
  compute_posed_strand_anchors(up_w, lo_w);
  const float spawn_max = clampf(gland_state_.effective_spinnbarkeit_m * 0.78f, 0.006f, 0.022f);
  const bool wet_ok = (pool_volume_ml_ > 0.04f && config_.hydration_01 > 0.08f);
  const float sw_phase = swallow_active_ ? clamp01(swallow_elapsed_s_ / std::max(0.15f, config_.swallow_duration_s)) : 0.0f;
  const bool tongue_palate_sealed = swallow_active_ && (sw_phase >= 0.18f && sw_phase <= 0.85f);

  auto sync_slots = [&]() {
    for (auto& sl : strand_slots_) {
      if (sl.active_filament_id == 0u) continue;
      bool alive = false;
      for (const auto& f : strand_solver_.filaments()) {
        if (f.active && f.filament_id == sl.active_filament_id) {
          alive = true;
          max_observed_strand_age_s_ = std::max(max_observed_strand_age_s_, f.age_s);
          max_observed_strand_length_m_ = std::max(max_observed_strand_length_m_, f.current_length_m);
          break;
        }
      }
      if (!alive) { sl.active_filament_id = 0u; sl.cooldown_s = 0.20f; ++total_strands_snapped_; }
    }
  };
  sync_slots();

  for (size_t k = 0u; k < kStrandSlotCount; ++k) {
    StrandSlot& sl = strand_slots_[k];
    if (sl.cooldown_s > 0.0f) sl.cooldown_s = std::max(0.0f, sl.cooldown_s - dt_s);
    const float gap = len3(to_v3(up_w[k]) - to_v3(lo_w[k]));
    if (gap <= 0.0014f) sl.was_close = true;
    const bool opening = (gap >= 0.0015f) && (gap <= spawn_max) && (gap > sl.prev_gap_m + 1e-5f || sl.was_close);
    const bool site_blocked = (sl.site == SalivaStrandSite::TonguePalate && tongue_palate_sealed);
    if (wet_ok && !site_blocked && sl.was_close && opening && sl.active_filament_id == 0u && sl.cooldown_s <= 0.0f) {
      // Site-specific MUC5B film thickness & Entov-Hinch Weissenberg coil-stretch recruitment:
      // Wi = (dL/dt / L) * tau_E; above Wi ~ 0.5, MUC5B chains stiffen extensionally and
      // entrain a thicker capillary bridge between separating mucosal surfaces.
      const float open_vel = std::max(0.0f, (gap - sl.prev_gap_m) / std::max(dt_s, 1e-4f));
      const float eps_dot = open_vel / std::max(gap, 0.0015f);
      const float wi = eps_dot * gland_state_.extensional_relaxation_s;
      const float wi_recruit = 0.84f + 0.34f * smoothstep01(0.15f, 1.35f, wi);
      float bv = 0.0032f;
      if (sl.site == SalivaStrandSite::CommissureLeft || sl.site == SalivaStrandSite::CommissureRight) bv = 0.0026f;
      else if (sl.site == SalivaStrandSite::InterDental) bv = 0.0031f;
      else if (sl.site == SalivaStrandSite::TonguePalate) bv = 0.0049f;
      const float hyd_wet = 0.72f + 0.28f * smoothstep01(0.10f, 0.85f, config_.hydration_01);
      const float v_ml = std::min(
          bv * wi_recruit * hyd_wet * (0.72f + 0.54f * gland_state_.mucin_fraction_01),
          std::max(0.0f, pool_volume_ml_ * 0.08f));
      if (v_ml > 1e-4f) {
        const uint32_t fid = strand_solver_.spawn_surface_filament(
            kUpperOralSurfaceId, sl.upper_vertex, kLowerOralSurfaceId, sl.lower_vertex, v_ml * kMlToM3, kSalivaSpeciesId);
        if (fid != 0u) { pool_volume_ml_ = std::max(0.0f, pool_volume_ml_ - v_ml); sl.active_filament_id = fid; sl.was_close = false; ++total_strands_spawned_; }
      }
    }
    sl.prev_gap_m = gap;
  }
  strand_solver_.step(dt_s); sync_slots(); refresh_active_strand_info();
}

void OralSalivaSystem::refresh_active_strand_info() {
  active_strands_.clear();
  for (const auto& f : strand_solver_.filaments()) {
    if (!f.active) continue;
    OralSalivaStrandInfo info{}; info.filament_id = f.filament_id; info.active = true;
    for (const auto& sl : strand_slots_) if (sl.active_filament_id == f.filament_id) { info.site = sl.site; info.station_index = sl.station_index; break; }
    info.anchor_a_pos = f.anchor_a_pos; info.anchor_b_pos = f.anchor_b_pos;
    info.initial_length_m = f.initial_length_m; info.current_length_m = f.current_length_m;
    info.initial_mid_radius_m = f.initial_mid_radius_m; info.mid_radius_m = f.mid_radius_m;
    info.max_length_m = f.max_length_m; info.age_s = f.age_s;
    active_strands_.push_back(info);
  }
}

void OralSalivaSystem::step_lip_overflow_and_drool(float dt_s) {
  last_overflow_rate_ml_s_ = 0.0f;
  if (!config_.enable_drool_pbf) return;

  const float cap_ml = compute_lip_dam_capacity_ml();
  if (pool_volume_ml_ > cap_ml && compute_effective_lip_parting_mm() > 1.0f && !drool_solver_.surfaces().empty()) {
    const float excess = pool_volume_ml_ - cap_ml;
    // Nusselt thin-film viscosity scaling: thicker dry-mouth/mucin saliva drains slower over lower lip.
    const float visc_scale = clampf(std::pow(std::max(0.008f, gland_state_.zero_shear_viscosity_pa_s) / 0.042f, 0.25f), 0.78f, 1.48f);
    const float tau = clampf((0.45f * visc_scale) / (1.0f + 1.4f * smoothstep01(5.0f, 35.0f, config_.head_pitch_deg)), 0.14f, 0.75f);
    const float spill = std::min(excess, excess * (1.0f - std::exp(-dt_s / tau)));
    if (spill > 1e-6f) {
      pool_volume_ml_ = std::max(0.0f, pool_volume_ml_ - spill);
      total_overflow_ml_ += static_cast<double>(spill); last_overflow_rate_ml_s_ = spill / std::max(dt_s, 1e-5f);
      const float ub = clampf(std::sin(config_.head_roll_deg * kDeg2Rad) * 1.45f, -0.78f, 0.78f);
      const int col = std::clamp(static_cast<int>(std::lround(0.5f * (ub + 1.0f) * static_cast<float>(kChinGridU))), 1, kChinGridU - 1);
      const int row = std::clamp(static_cast<int>(std::lround(0.16f * static_cast<float>(kChinGridV))), 1, kChinGridV - 2);
      const size_t vi = static_cast<size_t>(row * (kChinGridU + 1) + col);
      (void)drool_solver_.deposit_surface_film(
          kChinSurfaceId, drool_solver_.surfaces()[0].positions[vi], 0.0052f * landmarks_.height_scale, spill * kMlToM3, kSalivaSpeciesId);
    }
  }

  const auto* cf = drool_solver_.find_surface_field(kChinSurfaceId);
  if (cf && !drool_solver_.surfaces().empty() && drool_probe_id_ != 0u) {
    const auto& cm = drool_solver_.surfaces()[0];
    size_t best_ov = static_cast<size_t>(((kChinGridV * 4) / 5) * (kChinGridU + 1) + (kChinGridU / 2));
    float best_h = -1.0f;
    for (size_t v = 0u; v < cm.positions.size(); ++v) {
      if (v >= chin_v_coords_.size() || chin_v_coords_[v] < 0.58f) continue;
      if (dot3(to_v3(cm.normals[v]), {0.0f, -1.0f, 0.0f}) <= 0.25f) continue;
      if (cf->thickness_m[v] > best_h) { best_h = cf->thickness_m[v]; best_ov = v; }
    }
    const std::array<float, 3> ov_pos = cm.positions[best_ov];
    const auto pre_st = drool_solver_.compute_volume_stats();
    const bool new_drop = (pre_st.total_overhang_drops > prev_overhang_drops_);
    prev_overhang_drops_ = pre_st.total_overhang_drops;
    if (drool_probe_return_t_ > 0.0f) drool_probe_return_t_ = std::max(0.0f, drool_probe_return_t_ - dt_s);
    if (!drool_probe_falling_) {
      drool_probe_pos_ = ov_pos;
      if (drool_probe_return_t_ <= 0.0f && gland_state_.extensional_relaxation_s > 0.02f && (new_drop || best_h > 0.00042f)) {
        drool_probe_falling_ = true; drool_probe_fall_vy_ = -0.15f; drool_probe_fall_time_s_ = 0.0f;
      }
    } else {
      drool_probe_fall_time_s_ += dt_s;
      drool_probe_fall_vy_ = std::max(-0.55f, drool_probe_fall_vy_ - 1.80f * dt_s);
      drool_probe_pos_[1] = std::max(config_.floor_y_m + 0.004f, drool_probe_pos_[1] + drool_probe_fall_vy_ * dt_s);
      if ((drool_probe_fall_time_s_ > 0.14f && pre_st.active_filament_count == 0u) ||
          drool_probe_fall_time_s_ > 0.55f || drool_probe_pos_[1] <= config_.floor_y_m + 0.005f) {
        drool_probe_falling_ = false; drool_probe_return_t_ = 0.20f; drool_probe_pos_ = ov_pos;
      }
    }
    drool_solver_.set_contact_probe_pose(drool_probe_id_, drool_probe_pos_);
  }
  drool_solver_.step(dt_s);
  prev_overhang_drops_ = std::max(prev_overhang_drops_, drool_solver_.compute_volume_stats().total_overhang_drops);
}

// --- 6. Salivary Micro-Bubbles & Commissure Froth ---

uint32_t OralSalivaSystem::next_rng_u32() noexcept {
  uint32_t x = rng_state_; x ^= x << 13u; x ^= x >> 17u; x ^= x << 5u;
  rng_state_ = (x != 0u) ? x : 2463534242u; return rng_state_;
}
float OralSalivaSystem::next_rng_01() noexcept {
  return static_cast<float>(next_rng_u32() & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
}

void OralSalivaSystem::seed_initial_micro_bubbles() {
  bubble_seeds_.clear(); bubbles_.clear();
  if (!config_.enable_micro_bubbles || config_.hydration_01 <= 0.06f) return;
  const float mucin = gland_state_.mucin_fraction_01;
  auto add = [&](MicroBubbleZone z, int count) {
    const float zs = (z == MicroBubbleZone::SublingualMeniscusRim) ? 1.08f : 0.92f;
    for (int i = 0; i < count; ++i) {
      BubbleSeed bs{}; bs.bubble_id = next_bubble_id_++; bs.zone = z;
      bs.param_a = next_rng_01(); bs.param_b = next_rng_01();
      bs.radius_m = clampf(lerpf(0.00028f, 0.00142f, std::pow(next_rng_01(), 1.35f)) * zs * (0.85f + 0.30f * mucin), 0.00025f, 0.00160f);
      bs.stability_01 = clamp01(0.42f + 0.48f * mucin + 0.10f * next_rng_01());
      bs.lifetime_s = lerpf(2.2f, 9.5f, bs.stability_01) * (0.70f + 0.60f * next_rng_01());
      bs.age_s = bs.lifetime_s * 0.40f * next_rng_01(); bs.active = true;
      bubble_seeds_.push_back(bs); ++bubbles_formed_;
    }
  };
  add(MicroBubbleZone::CommissureLeft, 6); add(MicroBubbleZone::CommissureRight, 6);
  add(MicroBubbleZone::SublingualMeniscusRim, 14); add(MicroBubbleZone::TongueGingivaSulcus, 8);
}

void OralSalivaSystem::step_micro_bubbles(float dt_s, float jaw_rate_deg_s) {
  if (!config_.enable_micro_bubbles) { bubble_seeds_.clear(); bubbles_.clear(); return; }
  const float mucin = gland_state_.mucin_fraction_01, jaw_sh = smoothstep01(10.0f, 55.0f, std::fabs(jaw_rate_deg_s));
  const float stretch = smoothstep01(12.0f, 34.0f, compute_effective_lip_parting_mm());
  for (auto& bs : bubble_seeds_) {
    if (!bs.active) continue;
    bs.age_s += dt_s;
    float haz = (bs.age_s >= bs.lifetime_s) ? 10.0f : (0.06f * (1.1f - bs.stability_01));
    if (bs.zone == MicroBubbleZone::CommissureLeft || bs.zone == MicroBubbleZone::CommissureRight) haz += 0.95f * jaw_sh + 0.35f * stretch;
    else if (swallow_active_) haz += 2.20f;
    if (next_rng_01() < (1.0f - std::exp(-haz * dt_s))) { bs.active = false; ++bubbles_popped_; }
  }
  if (pool_volume_ml_ > 0.08f && config_.hydration_01 > 0.10f) {
    const float rprob = 1.0f - std::exp(-(0.65f + 1.25f * mucin + 0.40f * jaw_sh) * (swallow_active_ ? 0.25f : 1.0f) * dt_s);
    for (auto& bs : bubble_seeds_) {
      if (bs.active || next_rng_01() >= rprob) continue;
      bs.bubble_id = next_bubble_id_++; bs.param_a = next_rng_01(); bs.param_b = next_rng_01();
      bs.radius_m = clampf(lerpf(0.00028f, 0.00142f, std::pow(next_rng_01(), 1.35f)) * (0.85f + 0.30f * mucin), 0.00025f, 0.00160f);
      bs.stability_01 = clamp01(0.42f + 0.48f * mucin + 0.10f * next_rng_01());
      bs.lifetime_s = lerpf(2.2f, 9.5f, bs.stability_01) * (0.70f + 0.60f * next_rng_01());
      bs.age_s = 0.0f; bs.active = true; ++bubbles_formed_;
    }
  }
  refresh_bubble_world_poses();
}

void OralSalivaSystem::refresh_bubble_world_poses() {
  bubbles_.clear();
  if (!config_.enable_micro_bubbles) return;
  const float hs = landmarks_.height_scale, lip_m = compute_effective_lip_parting_mm() * 0.001f, jrad = config_.jaw_open_deg * kDeg2Rad;
  bubbles_.reserve(bubble_seeds_.size());
  for (const auto& bs : bubble_seeds_) {
    if (!bs.active) continue;
    SalivaMicroBubble b{}; b.bubble_id = bs.bubble_id; b.zone = bs.zone;
    b.radius_m = clampf(bs.radius_m, 0.00025f, 0.00160f); b.age_s = bs.age_s; b.lifetime_s = bs.lifetime_s;
    b.surface_tension_stability_01 = bs.stability_01; b.active = true;
    if (bs.zone == MicroBubbleZone::CommissureLeft || bs.zone == MicroBubbleZone::CommissureRight) {
      const float sgn = (bs.zone == MicroBubbleZone::CommissureLeft) ? 1.0f : -1.0f;
      const V3 base = to_v3((sgn > 0.0f) ? landmarks_.commissure_left : landmarks_.commissure_right);
      b.world_position_m = pose_head_local_to_world(to_a3(base + V3{-sgn * (0.0008f + 0.0038f * bs.param_a) * hs,
          (bs.param_b - 0.5f) * (0.0022f * hs + 0.25f * lip_m), (0.0010f + 0.0024f * bs.param_a) * hs}));
      b.surface_normal = pose_dir_local_to_world({sgn * 0.25f, 0.15f, 0.95f});
    } else if (bs.zone == MicroBubbleZone::SublingualMeniscusRim && pool_sol_.valid) {
      const float fi = bs.param_a * static_cast<float>(kPoolAzimuthSegs);
      const size_t i0 = static_cast<size_t>(std::floor(fi)) % static_cast<size_t>(kPoolAzimuthSegs), i1 = (i0 + 1u) % static_cast<size_t>(kPoolAzimuthSegs);
      const V3 p0 = to_v3(pool_sol_.rim_world[i0]), p1 = to_v3(pool_sol_.rim_world[i1]);
      b.world_position_m = to_a3(p0 + (p1 - p0) * (fi - std::floor(fi)) + V3{0.0f, 0.45f * b.radius_m, 0.0f});
      b.surface_normal = {0.0f, 1.0f, 0.0f};
    } else {
      const float th = lerpf(-0.42f * kPi, 1.42f * kPi, bs.param_a);
      const V3 bc = to_v3(landmarks_.sublingual_basin_center);
      const V3 loc{bc.x + landmarks_.lower_arch_rx * 0.72f * std::cos(th), bc.y + (0.0025f + 0.0020f * bs.param_b) * hs,
                   bc.z + landmarks_.lower_arch_rz * 0.62f * std::sin(th)};
      b.world_position_m = pose_head_local_to_world(to_a3(rotate_x_about(loc, to_v3(landmarks_.tmj_pivot), 0.70f * jrad)));
      b.surface_normal = pose_dir_local_to_world({-0.35f * std::cos(th), 0.88f, -0.35f * std::sin(th)});
    }
    bubbles_.push_back(b);
  }
}

void OralSalivaSystem::step(float dt_s) {
  if (!(dt_s > 0.0f) || !std::isfinite(dt_s)) return;
  const int n_chunks = std::max(1, static_cast<int>(std::ceil(dt_s / 0.04f)));
  const float h_dt = dt_s / static_cast<float>(n_chunks);
  for (int c = 0; c < n_chunks; ++c) {
    const float jr = (config_.jaw_open_deg - prev_jaw_open_deg_) / std::max(h_dt, 1e-4f);
    prev_jaw_open_deg_ = config_.jaw_open_deg;
    update_posed_landmarks_and_surfaces(h_dt, false);
    const float dv = gland_state_.total_secretion_ml_per_s * h_dt;
    pool_volume_ml_ += dv; total_secreted_ml_ += static_cast<double>(dv);
    step_swallow_cycle(h_dt); step_oral_strands(h_dt); step_lip_overflow_and_drool(h_dt);
    solve_sublingual_pool_surface(); step_micro_bubbles(h_dt, jr);
    sim_time_s_ += static_cast<double>(h_dt);
  }
}

// --- 7. Wet-Dry Line Gloss Mask & Renderable 3D Geometry Export ---

OralWetnessProfile OralSalivaSystem::evaluate_wetness_profile() const {
  OralWetnessProfile prof{};
  const float hyd = config_.hydration_01;
  const float xerostomia_01 = clamp01((0.68f - hyd) / 0.58f);
  const float bw = clamp01(0.32f + 0.68f * hyd * (0.45f + 0.55f * smoothstep01(0.05f, 0.45f, pool_volume_ml_)));
  prof.inner_lip_wetness_01 = clamp01(0.94f * bw * (1.0f - 0.18f * xerostomia_01));
  prof.outer_lip_wetness_01 = clamp01(0.24f * hyd * (1.0f - 0.30f * xerostomia_01));
  prof.wet_dry_line_sharpness = lerpf(16.0f, 11.5f, xerostomia_01);
  prof.tongue_dorsum_gloss_01 = clamp01(0.90f * bw * (1.0f - 0.20f * xerostomia_01));
  prof.dental_enamel_gloss_01 = clamp01(0.92f * (0.50f + 0.50f * bw));
  prof.sublingual_mucosa_gloss_01 = clamp01(0.97f * bw * (1.0f - 0.12f * xerostomia_01));
  prof.recommended_clearcoat_weight = clampf(0.86f + 0.11f * bw - 0.18f * xerostomia_01, 0.42f, 0.98f);
  prof.recommended_roughness = lerpf(0.036f, 0.012f, hyd) + 0.008f * xerostomia_01 * gland_state_.mucin_fraction_01;
  prof.saliva_ior = gland_state_.catalog_props.ior;

  const auto* cf = drool_solver_.find_surface_field(kChinSurfaceId);
  prof.lower_lip_chin_wetness_01.resize(chin_v_coords_.size(), 0.0f);
  float cmax = 0.0f;
  for (size_t i = 0u; i < chin_v_coords_.size(); ++i) {
    const float v = chin_v_coords_[i], lt = 1.0f / (1.0f + std::exp(prof.wet_dry_line_sharpness * (v - 0.12f)));
    const float lo = (v < 0.24f) ? (prof.outer_lip_wetness_01 * (1.0f - smoothstep01(0.14f, 0.24f, v))) : 0.0f;
    const float dw = (cf && i < cf->wetness_01.size()) ? cf->wetness_01[i] : 0.0f;
    if (v > 0.20f) cmax = std::max(cmax, dw);
    prof.lower_lip_chin_wetness_01[i] = clamp01(std::max(std::max(prof.inner_lip_wetness_01 * lt, lo), dw));
  }
  prof.chin_wet_trail_max_01 = cmax;

  prof.upper_lip_wetness_01.resize(16u); prof.tongue_dorsum_wetness_01.resize(16u); prof.enamel_wetness_01.resize(16u);
  for (size_t i = 0u; i < 16u; ++i) {
    const float s = static_cast<float>(i) / 15.0f;
    prof.upper_lip_wetness_01[i] = lerpf(prof.outer_lip_wetness_01, prof.inner_lip_wetness_01,
                                         1.0f / (1.0f + std::exp(prof.wet_dry_line_sharpness * (s - 0.45f))));
    prof.tongue_dorsum_wetness_01[i] = clamp01(prof.tongue_dorsum_gloss_01 * (0.92f + 0.08f * s));
    prof.enamel_wetness_01[i] = clamp01(prof.dental_enamel_gloss_01 * (0.94f + 0.06f * (1.0f - s)));
  }
  return prof;
}

std::vector<float> OralSalivaSystem::evaluate_mesh_wetness_mask(const ProceduralBoneMesh& target_mesh) const {
  const size_t nv = target_mesh.positions.size() / 3u;
  std::vector<float> out(nv, 0.0f);
  if (nv == 0u) return out;
  const OralWetnessProfile prof = evaluate_wetness_profile();
  const V3 mc_w = to_v3(pose_head_local_to_world(landmarks_.mouth_center));
  const V3 fwd_w = to_v3(pose_dir_local_to_world({0.0f, 0.0f, 1.0f}));
  const float hs = landmarks_.height_scale;
  const auto* cf = drool_solver_.find_surface_field(kChinSurfaceId);
  const auto* cm = drool_solver_.surfaces().empty() ? nullptr : &drool_solver_.surfaces()[0];

  run_parallel_range(0u, nv, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      const BoneMaterialKind mk = (i < target_mesh.vertex_material.size())
                                      ? static_cast<BoneMaterialKind>(target_mesh.vertex_material[i]) : target_mesh.material;
      const V3 p{target_mesh.positions[i * 3u], target_mesh.positions[i * 3u + 1u], target_mesh.positions[i * 3u + 2u]};
      float w = 0.0f;
      if (mk == BoneMaterialKind::TongueDorsumMucosa) w = prof.tongue_dorsum_gloss_01;
      else if (mk == BoneMaterialKind::TongueVentralMucosa || mk == BoneMaterialKind::OralPalateGingiva) w = prof.sublingual_mucosa_gloss_01;
      else if (mk == BoneMaterialKind::DentalEnamel) w = prof.dental_enamel_gloss_01;
      else if (mk == BoneMaterialKind::LipMucosa) {
        const float za = dot3(p - mc_w, fwd_w) / std::max(0.0022f * hs, 1e-4f);
        w = lerpf(prof.outer_lip_wetness_01, prof.inner_lip_wetness_01, 1.0f / (1.0f + std::exp(3.2f * za)));
      }
      if (cf && cm && (mk == BoneMaterialKind::HumanSkin || mk == BoneMaterialKind::LipMucosa)) {
        float bd2 = (0.0075f * hs) * (0.0075f * hs), cw = 0.0f;
        for (size_t ci = 0u; ci < cm->positions.size(); ++ci) {
          if (cf->wetness_01[ci] <= 1e-4f) continue;
          const float d2 = len2_3(p - to_v3(cm->positions[ci]));
          if (d2 < bd2) { bd2 = d2; cw = cf->wetness_01[ci]; }
        }
        w = std::max(w, cw);
      }
      out[i] = clamp01(w);
    }
  }, 64u);
  return out;
}

ProceduralBoneMesh OralSalivaSystem::build_sublingual_pool_mesh() const {
  ProceduralBoneMesh m{};
  init_saliva_bone_mesh_header(m, "BioFluid_OralSublingualPool", "FMA:BioFluid_OralSublingualPool");
  if (!pool_sol_.valid || pool_volume_ml_ <= 1e-4f) return m;

  const BasinGeom bg = make_basin_geom(landmarks_, config_.jaw_open_deg);
  const V3 up_loc = to_v3(pool_sol_.up_local);
  const float up_y = std::max(0.22f, up_loc.y), sx = up_loc.x / up_y, sz = up_loc.z / up_y;
  const float l_cap = std::sqrt(std::max(0.01f, gland_state_.surface_tension_n_m) /
                                (std::max(500.0f, gland_state_.catalog_props.density_kg_m3) * kGravityMag));
  auto to_w = [&](const V3& pl) -> V3 {
    return to_v3(pose_head_local_to_world(to_a3(rotate_x_about(pl, to_v3(landmarks_.tmj_pivot), bg.floor_jaw_rad) + V3{0.0f, 0.0f, bg.glide})));
  };

  static constexpr float kRho[kPoolRadialRings] = {0.20f, 0.40f, 0.60f, 0.78f, 0.92f, 1.00f};
  constexpr uint32_t kSeg = static_cast<uint32_t>(kPoolAzimuthSegs), kRng = static_cast<uint32_t>(kPoolRadialRings);
  const uint32_t top_n = 1u + kRng * kSeg, total_v = top_n * 2u;
  std::vector<V3> verts(total_v);
  const float yfc = bg.floor_y(pool_sol_.deep_x, pool_sol_.deep_z);
  const float ypc = pool_sol_.plane_c - sx * pool_sol_.deep_x - sz * pool_sol_.deep_z;
  verts[0] = to_w({bg.bc.x + pool_sol_.deep_x, std::max(yfc + 0.00025f, ypc), bg.bc.z + pool_sol_.deep_z});
  verts[top_n] = to_w({bg.bc.x + pool_sol_.deep_x, yfc, bg.bc.z + pool_sol_.deep_z});

  run_parallel_range(0u, kSeg, [&](size_t b, size_t e) {
    for (size_t s = b; s < e; ++s) {
      const float th = kTwoPi * static_cast<float>(s) / static_cast<float>(kSeg), ct = std::cos(th), st = std::sin(th);
      const float rw = pool_sol_.r_wet[s], wm = pool_sol_.wall_contact[s] ? 1.0f : 0.45f;
      for (uint32_t r = 0u; r < kRng; ++r) {
        const float rho = kRho[r], xr = pool_sol_.deep_x + rw * rho * ct, zr = pool_sol_.deep_z + rw * rho * st;
        const float yf = bg.floor_y(xr, zr), yp = pool_sol_.plane_c - sx * xr - sz * zr;
        const float dh = pool_sol_.meniscus_height_m * wm * std::exp(-((1.0f - rho) * rw) / std::max(l_cap, 1e-4f)) * smoothstep01(0.12f, 0.88f, rho);
        verts[1u + r * kSeg + static_cast<uint32_t>(s)] = to_w({bg.bc.x + xr, std::max(yf + 0.00022f, yp + dh), bg.bc.z + zr});
        verts[top_n + 1u + r * kSeg + static_cast<uint32_t>(s)] = to_w({bg.bc.x + xr, yf, bg.bc.z + zr});
      }
    }
  }, 8u);

  m.indices.reserve(static_cast<size_t>((kSeg + (kRng - 1u) * kSeg * 2u + kSeg) * 6u));
  auto pt = [&](uint32_t a, uint32_t b, uint32_t c) { m.indices.push_back(a); m.indices.push_back(b); m.indices.push_back(c); };
  for (uint32_t s = 0u; s < kSeg; ++s) {
    const uint32_t s1 = (s + 1u) % kSeg;
    pt(0u, 1u + s1, 1u + s); pt(top_n, top_n + 1u + s, top_n + 1u + s1);
  }
  for (uint32_t r = 0u; r + 1u < kRng; ++r) {
    const uint32_t tr0 = 1u + r * kSeg, tr1 = tr0 + kSeg, br0 = top_n + tr0, br1 = top_n + tr1;
    for (uint32_t s = 0u; s < kSeg; ++s) {
      const uint32_t s1 = (s + 1u) % kSeg;
      pt(tr0 + s, tr1 + s1, tr1 + s); pt(tr0 + s, tr0 + s1, tr1 + s1);
      pt(br0 + s, br1 + s, br1 + s1); pt(br0 + s, br1 + s1, br0 + s1);
    }
  }
  const uint32_t trim = 1u + (kRng - 1u) * kSeg, brim = top_n + trim;
  for (uint32_t s = 0u; s < kSeg; ++s) {
    const uint32_t s1 = (s + 1u) % kSeg;
    pt(trim + s, trim + s1, brim + s1); pt(trim + s, brim + s1, brim + s);
  }

  std::vector<V3> nacc(total_v, {0.0f, 0.0f, 0.0f});
  for (size_t t = 0u; t + 2u < m.indices.size(); t += 3u) {
    const uint32_t a = m.indices[t], b = m.indices[t + 1u], c = m.indices[t + 2u];
    const V3 cr = cross3(verts[b] - verts[a], verts[c] - verts[a]);
    nacc[a] = nacc[a] + cr; nacc[b] = nacc[b] + cr; nacc[c] = nacc[c] + cr;
  }
  m.positions.resize(static_cast<size_t>(total_v) * 3u); m.normals.resize(static_cast<size_t>(total_v) * 3u);
  m.vertex_ao.assign(total_v, 232u); m.vertex_uv.resize(static_cast<size_t>(total_v) * 2u, 0.5f);
  m.vertex_joint_id.assign(total_v, static_cast<uint8_t>(RigJointId::Mandible));
  m.vertex_joint_id_b.assign(total_v, static_cast<uint8_t>(RigJointId::Cranium));
  m.vertex_joint_w_a.assign(total_v, 0.75f);
  run_parallel_range(0u, total_v, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      const V3 n = safe_norm3(nacc[i], (i < top_n) ? V3{0.0f, 1.0f, 0.0f} : V3{0.0f, -1.0f, 0.0f});
      m.positions[i * 3u] = verts[i].x; m.positions[i * 3u + 1u] = verts[i].y; m.positions[i * 3u + 2u] = verts[i].z;
      m.normals[i * 3u] = n.x; m.normals[i * 3u + 1u] = n.y; m.normals[i * 3u + 2u] = n.z;
    }
  }, 32u);
  return m;
}

ProceduralBoneMesh OralSalivaSystem::build_micro_bubbles_mesh() const {
  ProceduralBoneMesh m{};
  init_saliva_bone_mesh_header(m, "BioFluid_OralMicroBubbles", "FMA:BioFluid_OralMicroBubbles");
  if (bubbles_.empty()) return m;

  constexpr uint32_t kLat = 5u, kLon = 10u, kBV = 2u + (kLat - 1u) * kLon, kBT = 2u * kLon + (kLat - 2u) * kLon * 2u;
  const size_t nb = bubbles_.size(), tv = nb * kBV;
  m.positions.resize(tv * 3u); m.normals.resize(tv * 3u); m.vertex_uv.resize(tv * 2u);
  m.vertex_ao.assign(tv, 248u); m.indices.resize(nb * kBT * 3u);
  m.vertex_joint_id.assign(tv, static_cast<uint8_t>(RigJointId::Mandible));
  m.vertex_joint_id_b.assign(tv, static_cast<uint8_t>(RigJointId::Cranium));
  m.vertex_joint_w_a.assign(tv, 0.50f);

  run_parallel_range(0u, nb, [&](size_t b, size_t e) {
    for (size_t bi = b; bi < e; ++bi) {
      const auto& bub = bubbles_[bi];
      const V3 ctr = to_v3(bub.world_position_m), ax = safe_norm3(to_v3(bub.surface_normal), {0.0f, 1.0f, 0.0f});
      V3 tu{}, tv_a{}; ortho_basis(ax, tu, tv_a);
      const float r = clampf(bub.radius_m, 0.00025f, 0.00160f);
      const uint32_t vb = static_cast<uint32_t>(bi) * kBV;
      uint32_t vc = vb, ic = static_cast<uint32_t>(bi) * kBT * 3u;
      auto pv = [&](const V3& pos, const V3& nrm, float u, float v) {
        const V3 nn = safe_norm3(nrm, ax);
        m.positions[static_cast<size_t>(vc) * 3u] = pos.x; m.positions[static_cast<size_t>(vc) * 3u + 1u] = pos.y; m.positions[static_cast<size_t>(vc) * 3u + 2u] = pos.z;
        m.normals[static_cast<size_t>(vc) * 3u] = nn.x; m.normals[static_cast<size_t>(vc) * 3u + 1u] = nn.y; m.normals[static_cast<size_t>(vc) * 3u + 2u] = nn.z;
        m.vertex_uv[static_cast<size_t>(vc) * 2u] = u; m.vertex_uv[static_cast<size_t>(vc) * 2u + 1u] = v; ++vc;
      };
      auto pt = [&](uint32_t a, uint32_t c0, uint32_t c1) { m.indices[ic++] = a; m.indices[ic++] = c0; m.indices[ic++] = c1; };

      const uint32_t top = vc; pv(ctr + ax * r, ax, 0.5f, 0.0f);
      for (uint32_t lr = 1u; lr < kLat; ++lr) {
        const float phi = kPi * static_cast<float>(lr) / static_cast<float>(kLat), cp = std::cos(phi), sp = std::sin(phi), zs = (cp < 0.0f) ? 0.72f : 1.0f;
        for (uint32_t s = 0u; s < kLon; ++s) {
          const float th = kTwoPi * static_cast<float>(s) / static_cast<float>(kLon);
          const V3 rad = tu * std::cos(th) + tv_a * std::sin(th);
          pv(ctr + ax * (r * cp * zs) + rad * (r * sp), ax * (cp / zs) + rad * sp,
             static_cast<float>(s) / static_cast<float>(kLon), static_cast<float>(lr) / static_cast<float>(kLat));
        }
      }
      const uint32_t bot = vc; pv(ctr + neg3(ax) * (r * 0.72f), neg3(ax), 0.5f, 1.0f);
      for (uint32_t s = 0u; s < kLon; ++s) pt(top, vb + 1u + s, vb + 1u + (s + 1u) % kLon);
      for (uint32_t lr = 0u; lr + 2u < kLat; ++lr) {
        const uint32_t r0 = vb + 1u + lr * kLon, r1 = r0 + kLon;
        for (uint32_t s = 0u; s < kLon; ++s) { const uint32_t s1 = (s + 1u) % kLon; pt(r0 + s, r1 + s, r1 + s1); pt(r0 + s, r1 + s1, r0 + s1); }
      }
      const uint32_t lring = vb + 1u + (kLat - 2u) * kLon;
      for (uint32_t s = 0u; s < kLon; ++s) pt(bot, lring + (s + 1u) % kLon, lring + s);
    }
  }, 8u);
  return m;
}

ProceduralBoneMesh OralSalivaSystem::convert_render_mesh_to_bone_mesh(
    const bs::physics::BioFluidRenderMesh& src, const char* name, const char* fma_id,
    bool include_filaments, bool include_drool_elements) const {
  ProceduralBoneMesh m{}; init_saliva_bone_mesh_header(m, name, fma_id);
  const size_t nv = src.positions.size();
  if (nv == 0u || src.indices.empty()) return m;
  constexpr uint32_t kInv = std::numeric_limits<uint32_t>::max();
  std::vector<uint32_t> remap(nv, kInv), kept; kept.reserve(nv);
  for (size_t i = 0u; i < nv; ++i) {
    const auto k = static_cast<bs::physics::BioFluidMeshElementKind>((i < src.vertex_element_kind.size()) ? src.vertex_element_kind[i] : 0u);
    if ((k == bs::physics::BioFluidMeshElementKind::Filament) ? include_filaments : include_drool_elements) {
      remap[i] = static_cast<uint32_t>(kept.size()); kept.push_back(static_cast<uint32_t>(i));
    }
  }
  if (kept.empty()) return m;
  m.indices.reserve(src.indices.size());
  for (size_t t = 0u; t + 2u < src.indices.size(); t += 3u) {
    const uint32_t a = src.indices[t], b = src.indices[t + 1u], c = src.indices[t + 2u];
    if (a < nv && b < nv && c < nv && remap[a] != kInv && remap[b] != kInv && remap[c] != kInv) {
      m.indices.push_back(remap[a]); m.indices.push_back(remap[b]); m.indices.push_back(remap[c]);
    }
  }
  if (m.indices.empty()) return m;

  const size_t kn = kept.size();
  m.positions.resize(kn * 3u); m.normals.resize(kn * 3u); m.vertex_uv.resize(kn * 2u); m.vertex_ao.resize(kn);
  m.vertex_joint_id.assign(kn, static_cast<uint8_t>(RigJointId::Mandible));
  m.vertex_joint_id_b.assign(kn, static_cast<uint8_t>(RigJointId::Cranium));
  m.vertex_joint_w_a.assign(kn, 0.50f);
  run_parallel_range(0u, kn, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      const uint32_t si = kept[i];
      const V3 p = to_v3(src.positions[si]), n = safe_norm3(to_v3(src.normals[si]), {0.0f, 1.0f, 0.0f});
      m.positions[i * 3u] = is_fin3(p) ? p.x : 0.0f; m.positions[i * 3u + 1u] = is_fin3(p) ? p.y : 0.0f; m.positions[i * 3u + 2u] = is_fin3(p) ? p.z : 0.0f;
      m.normals[i * 3u] = n.x; m.normals[i * 3u + 1u] = n.y; m.normals[i * 3u + 2u] = n.z;
      m.vertex_uv[i * 2u] = (si < src.uvs.size()) ? src.uvs[si][0] : 0.5f;
      m.vertex_uv[i * 2u + 1u] = (si < src.uvs.size()) ? src.uvs[si][1] : 0.5f;
      const float th = (si < src.vertex_thickness_m.size()) ? src.vertex_thickness_m[si] : 0.001f;
      m.vertex_ao[i] = static_cast<uint8_t>(std::lround(clamp01(0.75f + 0.25f * smoothstep01(0.0001f, 0.0025f, th)) * 255.0f));
    }
  }, 64u);
  return m;
}

OralSalivaMeshes OralSalivaSystem::extract_oral_saliva_meshes() const {
  OralSalivaMeshes out{};
  out.sublingual_pool = build_sublingual_pool_mesh();
  out.saliva_strands = convert_render_mesh_to_bone_mesh(
      strand_solver_.extract_fluid_geometry(), "BioFluid_OralSalivaStrands", "FMA:BioFluid_OralSalivaStrands", true, false);
  out.micro_bubbles = build_micro_bubbles_mesh();
  out.drool_flow = convert_render_mesh_to_bone_mesh(
      drool_solver_.extract_fluid_geometry(), "BioFluid_OralDroolFlow", "FMA:BioFluid_OralDroolFlow", true, true);
  return out;
}

// --- 8. Telemetry & Exact Mass/Volume Conservation Audit ---

OralSalivaTelemetry OralSalivaSystem::telemetry() const noexcept {
  OralSalivaTelemetry t{};
  t.sim_time_s = sim_time_s_; t.pool_volume_ml = pool_volume_ml_;
  t.lip_dam_capacity_ml = compute_lip_dam_capacity_ml(); t.effective_lip_parting_mm = compute_effective_lip_parting_mm();
  t.meniscus_height_mm = pool_sol_.meniscus_height_m * 1000.0f;
  t.pool_centroid_local_m = pool_sol_.centroid_local; t.pool_centroid_world_m = pool_sol_.centroid_world;
  t.swallow_active = swallow_active_; t.swallow_count = swallow_count_;
  t.swallow_phase_01 = swallow_active_ ? clamp01(swallow_elapsed_s_ / std::max(0.15f, config_.swallow_duration_s)) : 0.0f;

  t.active_strand_count = active_strands_.size();
  for (const auto& s : active_strands_) {
    if (s.site == SalivaStrandSite::CommissureLeft || s.site == SalivaStrandSite::CommissureRight) ++t.active_commissure_strands;
    else if (s.site == SalivaStrandSite::InterLabial) ++t.active_interlabial_strands;
    else if (s.site == SalivaStrandSite::InterDental) ++t.active_interdental_strands;
    else if (s.site == SalivaStrandSite::TonguePalate) ++t.active_tongue_palate_strands;
  }
  t.total_strands_spawned = total_strands_spawned_; t.total_strands_snapped = total_strands_snapped_;
  t.max_observed_strand_age_s = max_observed_strand_age_s_; t.max_observed_strand_length_m = max_observed_strand_length_m_;

  t.active_bubble_count = bubbles_.size();
  for (const auto& b : bubbles_) {
    if (b.zone == MicroBubbleZone::CommissureLeft || b.zone == MicroBubbleZone::CommissureRight) ++t.commissure_bubble_count;
    else if (b.zone == MicroBubbleZone::SublingualMeniscusRim) ++t.meniscus_bubble_count;
    else if (b.zone == MicroBubbleZone::TongueGingivaSulcus) ++t.sulcus_bubble_count;
  }
  t.bubbles_popped = bubbles_popped_; t.bubbles_formed = bubbles_formed_; t.overflow_rate_ml_s = last_overflow_rate_ml_s_;

  const auto ss = strand_solver_.compute_volume_stats(), ds = drool_solver_.compute_volume_stats();
  t.chin_film_volume_ml = ds.surface_films_volume_m3 * static_cast<double>(kM3ToMl);
  t.drool_droplet_volume_ml = ds.particles_volume_m3 * static_cast<double>(kM3ToMl);
  t.drool_filament_volume_ml = ds.filaments_volume_m3 * static_cast<double>(kM3ToMl);
  t.floor_puddle_volume_ml = ds.floor_puddles_volume_m3 * static_cast<double>(kM3ToMl);
  t.active_drool_particles = ds.active_particle_count; t.active_drool_filaments = ds.active_filament_count;
  t.active_floor_puddles = ds.active_puddle_count;
  t.total_drool_overhang_drops = ds.total_overhang_drops; t.total_drool_filaments_spawned = ds.total_filaments_spawned;

  if (const auto* cf = drool_solver_.find_surface_field(kChinSurfaceId)) {
    t.chin_max_thickness_mm = cf->max_thickness_m() * 1000.0f;
    for (size_t i = 0u; i < cf->wetness_01.size(); ++i) {
      if (cf->wetness_01[i] > 0.05f) ++t.chin_wet_vertex_count;
      t.chin_rivulet_max_speed_m_s = std::max(t.chin_rivulet_max_speed_m_s, len3(to_v3(cf->rivulet_velocity[i])));
    }
  }
  t.initial_pool_volume_ml = initial_pool_volume_ml_; t.total_secreted_ml = total_secreted_ml_;
  t.total_swallowed_ml = total_swallowed_ml_; t.total_overflow_ml = total_overflow_ml_;
  t.total_strand_solver_ml = ss.total_accounted_volume_m3 * static_cast<double>(kM3ToMl);
  t.total_drool_solver_ml = ds.total_accounted_volume_m3 * static_cast<double>(kM3ToMl);
  t.total_source_ml = t.initial_pool_volume_ml + t.total_secreted_ml;
  t.total_accounted_ml = static_cast<double>(t.pool_volume_ml) + t.total_swallowed_ml + t.total_strand_solver_ml + t.total_drool_solver_ml;
  t.conservation_error_ml = std::fabs(t.total_accounted_ml - t.total_source_ml);
  return t;
}

}  // namespace bs::anatomy
