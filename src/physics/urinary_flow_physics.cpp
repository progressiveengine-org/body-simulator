// SPDX-License-Identifier: AGPL-3.0-only
#include "physics/urinary_flow_physics.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "core/parallel_for.h"

namespace bs::physics {
namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 2.0f * kPi;
constexpr float kGoldenAngleRad = 2.39996322972865332f;
constexpr float kCmH2OToPa = 98.0665f;
constexpr float kPaToCmH2O = 1.0f / kCmH2OToPa;
constexpr float kAirDensity = 1.225f;
constexpr float kJetAirDragCd = 0.045f;
constexpr double kMlToM3 = 1.0e-6;
constexpr double kM3ToMl = 1.0e6;
constexpr double kMinParticleVolM3 = 1.0e-11;  // Matches BioFluidSolver::add_particle floor

// Local 3D vector helper (strictly avoids unary operator- per repository safety rules).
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
inline V3 neg3(const V3& v) noexcept { return {0.0f - v.x, 0.0f - v.y, 0.0f - v.z}; }
inline float dot3(const V3& a, const V3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross3(const V3& a, const V3& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float len2_3(const V3& v) noexcept { return std::max(0.0f, dot3(v, v)); }
inline float len3(const V3& v) noexcept { return std::sqrt(len2_3(v)); }
inline bool is_fin3(const V3& v) noexcept {
  return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}
inline V3 safe_norm3(const V3& v, const V3& fb) noexcept {
  if (is_fin3(v)) {
    const float l = len3(v);
    if (l > 1e-7f && std::isfinite(l)) return v * (1.0f / l);
  }
  const float lf = len3(fb);
  return (lf > 1e-7f && std::isfinite(lf)) ? (fb * (1.0f / lf)) : V3{0.0f, -1.0f, 0.0f};
}
inline float clampf(float v, float lo, float hi) noexcept {
  return std::isfinite(v) ? std::clamp(v, lo, hi) : lo;
}
inline float clamp01(float v) noexcept { return clampf(v, 0.0f, 1.0f); }
inline float clamp_adult_age(float age_years) noexcept { return clampf(age_years, 18.0f, 95.0f); }

inline void build_jet_frame(const V3& tangent, const V3& hint, V3& u_major, V3& v_minor) noexcept {
  const V3 t = safe_norm3(tangent, {0.0f, -1.0f, 0.0f});
  V3 proj = hint - t * dot3(hint, t);
  if (len2_3(proj) < 1e-6f) {
    const V3 alt = (std::fabs(t.x) < 0.85f) ? V3{1.0f, 0.0f, 0.0f} : V3{0.0f, 0.0f, 1.0f};
    proj = alt - t * dot3(alt, t);
  }
  u_major = safe_norm3(proj, {1.0f, 0.0f, 0.0f});
  // Right-handed frame satisfying cross(u_major, v_minor) == +tangent.
  v_minor = safe_norm3(cross3(t, u_major), {0.0f, 0.0f, 1.0f});
}

inline void parallel_transport_frame(
    const V3& prev_u,
    const V3& new_t,
    V3& out_u,
    V3& out_v) noexcept {
  V3 proj = prev_u - new_t * dot3(prev_u, new_t);
  if (len2_3(proj) < 1e-6f) {
    build_jet_frame(new_t, {1.0f, 0.0f, 0.0f}, out_u, out_v);
    return;
  }
  out_u = safe_norm3(proj, {1.0f, 0.0f, 0.0f});
  out_v = safe_norm3(cross3(new_t, out_u), {0.0f, 0.0f, 1.0f});
}

inline float deterministic_hash01(uint64_t seq) noexcept {
  uint64_t x = seq + 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
  x = x ^ (x >> 31u);
  return static_cast<float>((x >> 40u) & 0xFFFFFFULL) * (1.0f / 16777216.0f);
}

inline float sphere_volume_m3(float radius_m) noexcept {
  const float r = std::max(0.0f, radius_m);
  return (4.0f / 3.0f) * kPi * r * r * r;
}

inline BioFluidRheology urine_material_to_rheology(const bs::BioFluidMaterialProps& mat) noexcept {
  BioFluidRheology r{};
  r.species_id = kUrinarySpeciesId;
  r.rest_density_kg_m3 = clampf(mat.density_kg_m3, 995.0f, 1050.0f);
  r.viscosity_zero_pa_s = clampf(mat.zero_shear_viscosity_pa_s, 0.0005f, 0.005f);
  r.viscosity_inf_pa_s = clampf(mat.inf_shear_viscosity_pa_s, 0.0005f, r.viscosity_zero_pa_s);
  r.carreau_lambda_s = 0.0f;
  r.carreau_power_n = 1.0f;
  r.carreau_yasuda_a = 2.0f;
  r.surface_tension_n_m = clampf(mat.surface_tension_n_m, 0.045f, 0.075f);
  r.extensional_relaxation_s = 0.0f;
  r.max_filament_length_m = 0.0f;
  r.contact_angle_deg = clampf(mat.skin_contact_angle_deg, 30.0f, 95.0f);
  r.evaporation_rate_m_s = 0.0f;
  r.porosity_absorption_rate = 0.0f;
  return r;
}

inline float darcy_friction_turbulent(float re) noexcept {
  // Smooth transition from laminar (handled by Poiseuille term) to Blasius turbulent drag.
  if (re <= 1600.0f) return 0.0f;
  const float blend = clamp01((re - 1600.0f) / 1400.0f);
  const float blasius = 0.3164f * std::pow(std::max(re, 2300.0f), -0.25f);
  return blend * blasius;
}

inline float bladder_volume_contractility(float volume_ml) noexcept {
  // Stretch-receptor length-tension + active terminal squeeze curve:
  // produces authentic ICS bell-shaped uroflowmetry (Q_avg / Q_max ~ 0.60-0.66)
  // while enabling near-complete emptying (PVR < 10 mL) in unobstructed bladders.
  const float v = std::max(0.0f, volume_ml);
  if (v <= 1e-4f) return 0.0f;
  const float primary = v / (v + 165.0f);
  const float terminal_squeeze = 0.095f * clamp01(v / 9.0f);
  return clamp01(primary + terminal_squeeze);
}

inline void apply_posture_pose_defaults(UrodynamicConfig& cfg) noexcept {
  const bool is_male = (cfg.sex == bs::BiologicalSex::Male);
  switch (cfg.posture) {
    case VoidingPosture::Standing:
      cfg.meatus_position_m = is_male ? std::array<float, 3>{0.0f, 0.86f, 0.11f}
                                      : std::array<float, 3>{0.0f, 0.82f, 0.03f};
      cfg.meatus_direction = is_male ? std::array<float, 3>{0.0f, -0.58f, 0.814f}
                                     : std::array<float, 3>{0.0f, -0.94f, 0.341f};
      cfg.meatus_major_axis_hint = is_male ? std::array<float, 3>{0.0f, 1.0f, 0.0f}
                                           : std::array<float, 3>{0.0f, 0.0f, 1.0f};
      break;
    case VoidingPosture::Seated:
      cfg.meatus_position_m = is_male ? std::array<float, 3>{0.0f, 0.44f, 0.12f}
                                      : std::array<float, 3>{0.0f, 0.43f, 0.04f};
      cfg.meatus_direction = is_male ? std::array<float, 3>{0.0f, -0.90f, 0.436f}
                                     : std::array<float, 3>{0.0f, -0.97f, 0.243f};
      cfg.meatus_major_axis_hint = is_male ? std::array<float, 3>{0.0f, 1.0f, 0.0f}
                                           : std::array<float, 3>{0.0f, 0.0f, 1.0f};
      break;
    case VoidingPosture::Squatting:
      cfg.meatus_position_m = {0.0f, 0.30f, 0.04f};
      cfg.meatus_direction = {0.0f, -0.96f, 0.28f};
      cfg.meatus_major_axis_hint = {0.0f, 0.0f, 1.0f};
      break;
    case VoidingPosture::Supine:
      cfg.meatus_position_m = {0.0f, 0.22f, 0.05f};
      cfg.meatus_direction = {0.0f, 0.35f, 0.937f};
      cfg.meatus_major_axis_hint = {1.0f, 0.0f, 0.0f};
      break;
  }
}

}  // namespace

UrodynamicConfig make_healthy_female_urodynamic_config(
    float age_years,
    float initial_bladder_ml,
    VoidingPosture posture) noexcept {
  UrodynamicConfig cfg{};
  cfg.sex = bs::BiologicalSex::Female;
  cfg.age_years = clamp_adult_age(age_years);
  cfg.initial_bladder_ml = clampf(initial_bladder_ml, 50.0f, 600.0f);
  cfg.bladder_capacity_ml = std::max(500.0f, cfg.initial_bladder_ml * 1.15f);
  cfg.obstruction_index_01 = 0.0f;
  cfg.detrusor_contractility_scale = 1.0f;
  cfg.abdominal_valsalva_cmh2o = 0.0f;
  cfg.urine_osmolarity_mosm_kg = 560.0f;
  cfg.posture = posture;
  apply_posture_pose_defaults(cfg);
  return cfg;
}

UrodynamicConfig make_healthy_male_urodynamic_config(
    float age_years,
    float initial_bladder_ml,
    VoidingPosture posture) noexcept {
  UrodynamicConfig cfg{};
  cfg.sex = bs::BiologicalSex::Male;
  cfg.age_years = clamp_adult_age(age_years);
  cfg.initial_bladder_ml = clampf(initial_bladder_ml, 50.0f, 600.0f);
  cfg.bladder_capacity_ml = std::max(500.0f, cfg.initial_bladder_ml * 1.15f);
  cfg.obstruction_index_01 = 0.0f;
  cfg.detrusor_contractility_scale = 1.0f;
  cfg.abdominal_valsalva_cmh2o = 0.0f;
  cfg.urine_osmolarity_mosm_kg = 600.0f;
  cfg.posture = posture;
  apply_posture_pose_defaults(cfg);
  return cfg;
}

UrodynamicConfig make_bph_elderly_male_urodynamic_config(
    float age_years,
    float obstruction_index_01,
    float initial_bladder_ml,
    VoidingPosture posture) noexcept {
  UrodynamicConfig cfg = make_healthy_male_urodynamic_config(
      clamp_adult_age(age_years), initial_bladder_ml, posture);
  cfg.obstruction_index_01 = clamp01(obstruction_index_01);
  cfg.urine_osmolarity_mosm_kg = 680.0f;
  return cfg;
}

UrodynamicConfig make_posture_urodynamic_config(
    const UrinaryPostureControl& posture_ctrl, float initial_bladder_ml) noexcept {
  const VoidingPosture vp = urinary_posture_to_voiding_posture(posture_ctrl.kind);
  UrodynamicConfig cfg = (posture_ctrl.sex == bs::BiologicalSex::Male)
                             ? make_healthy_male_urodynamic_config(posture_ctrl.age_years, initial_bladder_ml, vp)
                             : make_healthy_female_urodynamic_config(posture_ctrl.age_years, initial_bladder_ml, vp);
  cfg.use_posture_biomechanics = true;
  cfg.posture_control = posture_ctrl;
  cfg.posture_control.age_years = cfg.age_years;
  const UrinaryPostureSolution sol = evaluate_urinary_posture_biomechanics(cfg.posture_control);
  cfg.meatus_position_m = sol.ballistic.meatus_position_m;
  cfg.meatus_direction = sol.ballistic.meatus_direction;
  cfg.meatus_major_axis_hint = sol.meatus_major_axis_hint;
  cfg.floor_y_m = sol.target_floor_y_m;
  return cfg;
}

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
void apply_female_perineal_landmarks(
    UrodynamicConfig& cfg, const bs::anatomy::PerinealFluidLandmarks& landmarks, float floor_y_m) noexcept {
  cfg.sex = bs::BiologicalSex::Female;
  cfg.floor_y_m = std::isfinite(floor_y_m) ? floor_y_m : 0.0f;
  if (!landmarks.valid) return;
  const V3 pos = to_v3(landmarks.skene_urethral_pos);
  if (is_fin3(pos)) cfg.meatus_position_m = to_a3(pos);
  cfg.meatus_direction = to_a3(safe_norm3(to_v3(landmarks.skene_urethral_normal), {0.0f, -0.94f, 0.34f}));
  cfg.meatus_major_axis_hint = {0.0f, 0.0f, 1.0f};
}

PerinealPostureFsiBridgeState apply_posture_perineal_fsi_steering(
    UrodynamicConfig& cfg, const UrinaryPostureControl& posture_ctrl,
    const bs::anatomy::PerinealFluidLandmarks& landmarks, float live_labial_aperture_mm) noexcept {
  const PerinealPostureFsiBridgeState br = evaluate_perineal_posture_fsi_bridge(posture_ctrl, landmarks, live_labial_aperture_mm);
  cfg.sex = bs::BiologicalSex::Female; cfg.use_posture_biomechanics = true;
  cfg.posture_control = posture_ctrl; cfg.posture_control.sex = bs::BiologicalSex::Female;
  if (br.applied) {
    if (is_fin3(to_v3(br.aligned_meatus_pos_m))) cfg.meatus_position_m = br.aligned_meatus_pos_m;
    cfg.meatus_direction = br.steered_meatus_dir;
    cfg.preserve_custom_meatus_pose = true;
    cfg.coanda_geometry_coupling_01 = clamp01(0.90f - 0.80f * br.fsi_coanda_reduction_01);
  }
  return br;
}
#else
PerinealPostureFsiBridgeState apply_posture_perineal_fsi_steering(
    UrodynamicConfig& cfg, const UrinaryPostureControl& posture_ctrl, float live_labial_aperture_mm) noexcept {
  cfg.use_posture_biomechanics = true; cfg.posture_control = posture_ctrl;
  return evaluate_perineal_posture_fsi_bridge(posture_ctrl, live_labial_aperture_mm);
}
#endif

bs::anatomy::ProceduralBoneMesh urinary_render_mesh_to_bone_mesh(
    const BioFluidRenderMesh& render_mesh,
    const bs::BioFluidMaterialProps& urine_mat,
    const std::string& part_name) {
  bs::anatomy::ProceduralBoneMesh out{};
  out.name = part_name.empty() ? "BioFluid_UrinaryStream" : part_name;
  out.fma_id = "FMA:12274";  // Canonical FMA ID for human urine
  out.material = bs::anatomy::BoneMaterialKind::ReproductiveFollicleFluid;
  out.hounsfield_units = clampf(6.0f + (urine_mat.density_kg_m3 - 1000.0f) * 0.25f, 4.0f, 18.0f);
  out.represented_bone_count = 0u;

  const size_t nv = render_mesh.positions.size();
  const size_t ni = render_mesh.indices.size();
  out.positions.resize(nv * 3u, 0.0f);
  out.normals.resize(nv * 3u, 0.0f);
  out.vertex_uv.resize(nv * 2u, 0.0f);
  out.vertex_ao.resize(nv, 255u);
  out.indices.resize(ni, 0u);

  for (size_t i = 0u; i < nv; ++i) {
    const V3 p = to_v3(render_mesh.positions[i]);
    const V3 n = (i < render_mesh.normals.size())
                     ? safe_norm3(to_v3(render_mesh.normals[i]), {0.0f, 1.0f, 0.0f})
                     : V3{0.0f, 1.0f, 0.0f};
    out.positions[i * 3u + 0u] = std::isfinite(p.x) ? p.x : 0.0f;
    out.positions[i * 3u + 1u] = std::isfinite(p.y) ? p.y : 0.0f;
    out.positions[i * 3u + 2u] = std::isfinite(p.z) ? p.z : 0.0f;
    out.normals[i * 3u + 0u] = n.x;
    out.normals[i * 3u + 1u] = n.y;
    out.normals[i * 3u + 2u] = n.z;
    if (i < render_mesh.uvs.size()) {
      out.vertex_uv[i * 2u + 0u] = render_mesh.uvs[i][0];
      out.vertex_uv[i * 2u + 1u] = render_mesh.uvs[i][1];
    }
    const float thick = (i < render_mesh.vertex_thickness_m.size())
                            ? clamp01(render_mesh.vertex_thickness_m[i] / 0.008f)
                            : 0.5f;
    out.vertex_ao[i] = static_cast<uint8_t>(std::lround(165.0f + 90.0f * thick));
  }
  std::copy(render_mesh.indices.begin(), render_mesh.indices.end(), out.indices.begin());
  return out;
}

template <typename RangeFn>
void UrinaryFlowEngine::run_parallel_range(
    size_t begin,
    size_t end,
    RangeFn&& fn,
    size_t min_chunk) const {
  if (end <= begin) return;
  if (config_.thread_count == 1u || (end - begin) <= min_chunk) {
    fn(begin, end);
    return;
  }
  bs::parallel_for_range(begin, end, std::forward<RangeFn>(fn), min_chunk);
}

UrinaryFlowEngine::UrinaryFlowEngine(const UrodynamicConfig& config) {
  reset(config);
}

void UrinaryFlowEngine::set_thread_count(uint32_t threads) noexcept {
  config_.thread_count = threads;
  solver_.set_thread_count(threads);
}

void UrinaryFlowEngine::sanitize_and_calibrate() {
  config_.age_years = clamp_adult_age(config_.age_years);
  config_.initial_bladder_ml = clampf(config_.initial_bladder_ml, 50.0f, 600.0f);
  config_.bladder_capacity_ml = clampf(
      std::max(config_.bladder_capacity_ml, config_.initial_bladder_ml),
      config_.initial_bladder_ml, 900.0f);
  config_.obstruction_index_01 = clamp01(config_.obstruction_index_01);
  config_.detrusor_contractility_scale = clampf(config_.detrusor_contractility_scale, 0.35f, 1.60f);
  config_.abdominal_valsalva_cmh2o = clampf(config_.abdominal_valsalva_cmh2o, 0.0f, 60.0f);
  config_.urine_osmolarity_mosm_kg = clampf(config_.urine_osmolarity_mosm_kg, 80.0f, 1200.0f);
  config_.rayleigh_plateau_const = clampf(config_.rayleigh_plateau_const, 3.0f, 18.0f);
  config_.coanda_weber_threshold = clampf(config_.coanda_weber_threshold, 1.5f, 40.0f);
  config_.coanda_patch_radius_m = clampf(config_.coanda_patch_radius_m, 0.004f, 0.050f);
  config_.floor_wettability_01 = clamp01(config_.floor_wettability_01);
  config_.jet_polyline_max_nodes = std::clamp(config_.jet_polyline_max_nodes, 8u, 128u);
  config_.jet_radial_segments = std::clamp(config_.jet_radial_segments, 8u, 32u);

  if (!is_fin3(to_v3(config_.meatus_position_m))) {
    config_.meatus_position_m = {0.0f, 0.85f, 0.05f};
  }
  config_.meatus_direction = to_a3(safe_norm3(to_v3(config_.meatus_direction), {0.0f, -0.84f, 0.54f}));
  if (!is_fin3(to_v3(config_.gravity_m_s2)) || len3(to_v3(config_.gravity_m_s2)) < 0.1f) {
    config_.gravity_m_s2 = {0.0f, -9.81f, 0.0f};
  }

  const bool is_male = (config_.sex == bs::BiologicalSex::Male);
  anat_.age_years = config_.age_years;
  anat_.age_frac = clamp01((anat_.age_years - 40.0f) / 55.0f);
  anat_.obstruction_01 = config_.obstruction_index_01;

  anat_.urethra_length_m = (config_.urethra_length_m > 0.0f)
                               ? clampf(config_.urethra_length_m, 0.020f, 0.280f)
                               : (is_male ? 0.190f : 0.040f);
  anat_.urethra_diameter_m = (config_.urethra_diameter_m > 0.0f)
                                 ? clampf(config_.urethra_diameter_m, 0.0025f, 0.0110f)
                                 : (is_male ? 0.0062f : 0.0060f);
  anat_.meatus_diameter_m = (config_.meatus_diameter_m > 0.0f)
                                ? clampf(config_.meatus_diameter_m, 0.0020f, 0.0080f)
                                : (is_male ? 0.0040f : 0.0042f);
  anat_.meatus_aspect_ratio = (config_.meatus_aspect_ratio >= 1.0f)
                                  ? clampf(config_.meatus_aspect_ratio, 1.0f, 3.5f)
                                  : (is_male ? 1.85f : 1.45f);

  const float age_contractility = (1.0f - 0.14f * anat_.age_frac) * config_.detrusor_contractility_scale;
  const float obs = anat_.obstruction_01;

  if (is_male) {
    // Healthy adult male: P_det@Qmax ~38-46 cmH2O, Q_max ~20-25 mL/s, P_muo ~9.0 cmH2O.
    // Elderly BPH obstruction: compensatory hypertrophy pressure + narrowed prostatic lumen ->
    // flattened plateau Q_max ~7-10 mL/s, voiding time >42 s, elevated PVR ~55-95 mL.
    anat_.detrusor_peak_scale_cmh2o = (69.0f + 46.0f * obs) * age_contractility;
    anat_.p_muo_base_cmh2o = 9.0f + 31.0f * obs + 2.0f * anat_.age_frac;
    anat_.minor_loss_k = 1.40f + 0.25f * anat_.age_frac;
    anat_.exit_loss_k = 1.25f;
    anat_.prostatic_length_m = 0.036f;
    anat_.prostatic_diameter_m = anat_.urethra_diameter_m * (1.0f - 0.68f * obs);
    anat_.prostatic_loss_k = 6.2f * obs * obs;
  } else {
    // Healthy adult female: short compliant urethra -> crisp ICS bell curve,
    // Q_max ~24-30 mL/s, Q_avg ~15-19 mL/s, voiding time ~18-24 s, PVR < 10 mL.
    anat_.detrusor_peak_scale_cmh2o = (54.0f + 30.0f * obs) * age_contractility;
    anat_.p_muo_base_cmh2o = 5.5f + 24.0f * obs + 1.8f * anat_.age_frac;
    anat_.minor_loss_k = 0.45f + 0.15f * anat_.age_frac;
    anat_.exit_loss_k = 1.15f;
    anat_.prostatic_length_m = 0.015f;
    anat_.prostatic_diameter_m = anat_.urethra_diameter_m * (1.0f - 0.62f * obs);
    anat_.prostatic_loss_k = 5.4f * obs * obs;
  }

  if (config_.coanda_geometry_coupling_01 >= 0.0f) {
    anat_.coanda_coupling_01 = clamp01(config_.coanda_geometry_coupling_01);
  } else {
    const float base_c = is_male ? 0.35f : 0.85f;
    const float posture_mod = (config_.posture == VoidingPosture::Supine) ? 0.15f : 0.0f;
    anat_.coanda_coupling_01 = clamp01(base_c + posture_mod);
  }

  if (config_.use_posture_biomechanics) {
    config_.posture_control.sex = config_.sex;
    config_.posture_control.age_years = config_.age_years;
    config_.posture = urinary_posture_to_voiding_posture(config_.posture_control.kind);
    posture_sol_ = evaluate_urinary_posture_biomechanics(config_.posture_control);
    if (!config_.preserve_custom_meatus_pose) {
      config_.meatus_position_m = posture_sol_.ballistic.meatus_position_m;
      config_.meatus_direction = posture_sol_.ballistic.meatus_direction;
      config_.meatus_major_axis_hint = posture_sol_.meatus_major_axis_hint;
    }
    config_.floor_y_m = posture_sol_.target_floor_y_m;
    anat_.p_muo_base_cmh2o = std::max(2.0f, anat_.p_muo_base_cmh2o + posture_sol_.p_muo_posture_delta_cmh2o);
    if (config_.coanda_geometry_coupling_01 < 0.0f) {
      anat_.coanda_coupling_01 = posture_sol_.ballistic.coanda_coupling_01;
    }
    // Couple physical labial finger-traction opening aperture directly into exit Coanda suppression.
    if (posture_sol_.finger_traction.active && config_.coanda_geometry_coupling_01 < 0.0f) {
      const float ap_clear = clamp01((posture_sol_.finger_traction.labial_opening_aperture_mm - 5.2f) / 11.5f);
      anat_.coanda_coupling_01 = clampf(anat_.coanda_coupling_01 * (1.0f - 0.35f * ap_clear), 0.05f, 0.95f);
    }
    live_ballistic_ = posture_sol_.ballistic;
  } else {
    posture_sol_ = UrinaryPostureSolution{};
    live_ballistic_ = BallisticTargetTelemetry{};
  }
}

void UrinaryFlowEngine::refresh_urine_material_and_rheology() {
  bs::BioFluidStateMod mod{};
  mod.urine_osmolarity_mosm_kg = config_.urine_osmolarity_mosm_kg;
  mod.hydration_01 = clamp01(1.0f - (config_.urine_osmolarity_mosm_kg - 80.0f) / 1120.0f);
  urine_mat_ = bs::evaluate_biofluid_material(bs::BioFluidKind::Urine, mod);
  solver_.register_rheology(urine_material_to_rheology(urine_mat_));

  state_.urine_density_kg_m3 = urine_mat_.density_kg_m3;
  state_.urine_viscosity_pa_s = urine_mat_.zero_shear_viscosity_pa_s;
  state_.urine_surface_tension_n_m = urine_mat_.surface_tension_n_m;
  state_.urine_tint_rgb = urine_mat_.base_tint_rgb;
  sync_posture_state_telemetry();
}

void UrinaryFlowEngine::reset_internal_dynamics() {
  sim_time_s_ = 0.0;
  initial_bladder_m3_ = static_cast<double>(config_.initial_bladder_ml) * kMlToM3;
  bladder_volume_m3_ = initial_bladder_m3_;
  total_voided_m3_ = 0.0;
  coherent_column_m3_ = 0.0;
  breakup_accum_m3_ = 0.0;
  splash_accum_m3_ = 0.0;
  coanda_deposited_m3_ = 0.0;
  dispatched_to_solver_m3_ = 0.0;

  voiding_command_ = false;
  voiding_complete_ = false;
  neural_drive_01_ = 0.0f;
  detrusor_act_01_ = 0.0f;
  sphincter_open_01_ = 0.0f;
  detrusor_fatigue_01_ = 0.0f;
  low_flow_timer_s_ = 0.0f;
  voiding_elapsed_s_ = 0.0f;
  ever_exceeded_flow_ = false;

  breakup_droplets_spawned_ = 0u;
  splash_droplets_spawned_ = 0u;
  rng_seq_ = 0u;
  jet_nodes_.clear();

  state_ = UrodynamicStepState{};
  state_.bladder_volume_ml = config_.initial_bladder_ml;
  state_.bladder_fill_01 = clamp01(config_.initial_bladder_ml / config_.bladder_capacity_ml);
  state_.p_abd_cmh2o = config_.abdominal_valsalva_cmh2o;
  state_.p_muo_cmh2o = anat_.p_muo_base_cmh2o;
  state_.urine_density_kg_m3 = urine_mat_.density_kg_m3;
  state_.urine_viscosity_pa_s = urine_mat_.zero_shear_viscosity_pa_s;
  state_.urine_surface_tension_n_m = urine_mat_.surface_tension_n_m;
  state_.urine_tint_rgb = urine_mat_.base_tint_rgb;
  sync_posture_state_telemetry();
}

void UrinaryFlowEngine::reset(const UrodynamicConfig& config) {
  config_ = config;
  sanitize_and_calibrate();

  BioFluidSolverConfig scfg{};
  scfg.gravity_m_s2 = config_.gravity_m_s2;
  scfg.particle_radius_m = 0.0024f;
  scfg.smoothing_radius_m = 0.0072f;
  scfg.pbf_iterations = 2u;
  scfg.max_substep_dt_s = 0.005f;
  scfg.air_drag_coeff = config_.enable_air_drag ? 0.45f : 0.0f;
  scfg.floor_y_m = config_.floor_y_m;
  scfg.floor_wettability_01 = config_.floor_wettability_01;
  scfg.enable_floor = true;
  scfg.enable_overhang_dripping = true;
  scfg.enable_filaments = false;
  scfg.enable_evaporation = false;
  scfg.enable_absorption = false;
  scfg.max_particles = 16384u;

  solver_ = BioFluidSolver(scfg);
  solver_.set_thread_count(config_.thread_count);
  has_coanda_surface_ = false;
  coanda_surface_id_ = 0u;
  coanda_anchor_m_ = config_.meatus_position_m;
  coanda_patch_radius_m_ = config_.coanda_patch_radius_m;

  refresh_urine_material_and_rheology();
  reset_internal_dynamics();
}

void UrinaryFlowEngine::reset() {
  sanitize_and_calibrate();
  BioFluidSolverConfig scfg = solver_.config();
  scfg.gravity_m_s2 = config_.gravity_m_s2;
  scfg.floor_y_m = config_.floor_y_m;
  scfg.floor_wettability_01 = config_.floor_wettability_01;
  scfg.air_drag_coeff = config_.enable_air_drag ? 0.45f : 0.0f;
  solver_.set_config(scfg);
  solver_.set_thread_count(config_.thread_count);
  solver_.reset_fluid_state();
  refresh_urine_material_and_rheology();
  reset_internal_dynamics();
}

void UrinaryFlowEngine::start_voiding() noexcept {
  if (bladder_volume_m3_ > 1.0e-7) {
    voiding_command_ = true;
    voiding_complete_ = false;
    low_flow_timer_s_ = 0.0f;
  }
}

void UrinaryFlowEngine::stop_voiding() noexcept {
  voiding_command_ = false;
}

void UrinaryFlowEngine::set_abdominal_valsalva(float p_abd_cmh2o) noexcept {
  config_.abdominal_valsalva_cmh2o = clampf(p_abd_cmh2o, 0.0f, 60.0f);
}

void UrinaryFlowEngine::set_meatus_pose(
    const std::array<float, 3>& position_m,
    const std::array<float, 3>& direction) noexcept {
  if (is_fin3(to_v3(position_m))) config_.meatus_position_m = position_m;
  config_.meatus_direction = to_a3(safe_norm3(to_v3(direction), to_v3(config_.meatus_direction)));
}

void UrinaryFlowEngine::set_urine_osmolarity(float osmolarity_mosm_kg) noexcept {
  config_.urine_osmolarity_mosm_kg = clampf(osmolarity_mosm_kg, 80.0f, 1200.0f);
  refresh_urine_material_and_rheology();
}

void UrinaryFlowEngine::set_urinary_posture(const UrinaryPostureControl& posture_ctrl) noexcept {
  config_.use_posture_biomechanics = true;
  config_.preserve_custom_meatus_pose = false;
  config_.posture_control = posture_ctrl;
  config_.sex = posture_ctrl.sex;
  config_.age_years = clamp_adult_age(posture_ctrl.age_years);
  sanitize_and_calibrate();
  BioFluidSolverConfig scfg = solver_.config();
  scfg.floor_y_m = config_.floor_y_m;
  solver_.set_config(scfg);
}

size_t UrinaryFlowEngine::add_adjacent_skin_surface(
    BioFluidSurfaceMesh mesh,
    const std::array<float, 3>& coanda_anchor_m,
    float patch_radius_m) {
  const uint32_t sid = mesh.surface_id;
  const size_t idx = solver_.add_surface_mesh(std::move(mesh));
  bind_coanda_surface(sid, coanda_anchor_m, patch_radius_m);
  return idx;
}

void UrinaryFlowEngine::bind_coanda_surface(
    uint32_t surface_id,
    const std::array<float, 3>& coanda_anchor_m,
    float patch_radius_m) noexcept {
  has_coanda_surface_ = (solver_.find_surface_field(surface_id) != nullptr);
  coanda_surface_id_ = surface_id;
  if (is_fin3(to_v3(coanda_anchor_m))) coanda_anchor_m_ = coanda_anchor_m;
  coanda_patch_radius_m_ = clampf(patch_radius_m, 0.004f, 0.050f);
}

void UrinaryFlowEngine::sync_bladder_cavity_spec(bs::anatomy::CavityFluidSpec& spec) const noexcept {
  spec.bladder_fill_01 = clamp01(
      static_cast<float>((bladder_volume_m3_ * kM3ToMl) /
                         std::max(static_cast<double>(config_.bladder_capacity_ml), 1.0)));
  spec.urine_osmolarity_mosm_kg = config_.urine_osmolarity_mosm_kg;
}

float UrinaryFlowEngine::solve_urethral_flow_m3_s(
    float delta_p_pa,
    float sphincter_open_01,
    float& out_res_cmh2o_s2_ml2) const noexcept {
  out_res_cmh2o_s2_ml2 = 0.0f;
  if (!(delta_p_pa > 1.0f) || sphincter_open_01 <= 0.02f) return 0.0f;

  const float rho = std::max(990.0f, urine_mat_.density_kg_m3);
  const float mu = std::max(0.0005f, urine_mat_.zero_shear_viscosity_pa_s);
  const float open_f = 0.20f + 0.80f * clamp01(sphincter_open_01);

  // Subtle distensible wall compliance: urethra expands slightly with transmural pressure.
  const float comp = 1.0f + 0.04f * clamp01(delta_p_pa / 3500.0f) * (1.0f - 0.7f * anat_.obstruction_01);
  const float d_u = std::max(0.0012f, anat_.urethra_diameter_m * open_f * comp);
  const float d_m = std::max(0.0010f, anat_.meatus_diameter_m * (0.35f + 0.65f * clamp01(sphincter_open_01)));
  const float d_p = std::max(0.0010f, anat_.prostatic_diameter_m * open_f);

  const float d_u4 = d_u * d_u * d_u * d_u;
  const float d_m4 = d_m * d_m * d_m * d_m;
  const float d_p4 = d_p * d_p * d_p * d_p;

  // Hagen-Poiseuille laminar viscous resistance A (Pa * s / m^3).
  const float r_lam_u = (128.0f * mu * anat_.urethra_length_m) / (kPi * d_u4);
  const float r_lam_p = (anat_.obstruction_01 > 1e-4f)
                            ? ((128.0f * mu * anat_.prostatic_length_m) / (kPi * d_p4)) * anat_.obstruction_01
                            : 0.0f;
  const float a_coeff = r_lam_u + r_lam_p;

  // 3 fixed-point Picard iterations updating turbulent Darcy-Weisbach friction f_D(Re).
  const float k_quad_base = (8.0f * rho) / (kPi * kPi);
  float q = 0.0f;
  float b_coeff = 1.0f;
  for (int iter = 0; iter < 3; ++iter) {
    const float re_u = (4.0f * rho * q) / (kPi * mu * d_u);
    const float f_d = darcy_friction_turbulent(re_u);
    const float b_u = k_quad_base * (anat_.minor_loss_k + f_d * (anat_.urethra_length_m / d_u)) / d_u4;
    const float b_m = k_quad_base * anat_.exit_loss_k / d_m4;
    const float b_p = k_quad_base * anat_.prostatic_loss_k / d_p4;
    b_coeff = std::max(1.0f, b_u + b_m + b_p);
    const float disc = a_coeff * a_coeff + 4.0f * b_coeff * delta_p_pa;
    q = (-a_coeff + std::sqrt(std::max(0.0f, disc))) / (2.0f * b_coeff);
  }

  // Clinical urethral resistance factor R = delta_P_cmH2O / Q_ml_s^2.
  const float q_ml_s = q * 1.0e6f;
  if (q_ml_s > 0.05f) {
    out_res_cmh2o_s2_ml2 = (delta_p_pa * kPaToCmH2O) / (q_ml_s * q_ml_s);
  }
  return std::max(0.0f, q);
}

UrinaryFlowEngine::ImpactTransfer UrinaryFlowEngine::trace_coherent_jet(
    float flow_jet_m3_s,
    float exit_speed_m_s,
    float exit_diam_m,
    float breakup_len_m) {
  jet_nodes_.clear();
  ImpactTransfer xfer{};
  xfer.end_pos_m = config_.meatus_position_m;
  xfer.impact_pos_m = {config_.meatus_position_m[0], config_.floor_y_m, config_.meatus_position_m[2]};
  xfer.end_vel_m_s = to_a3(to_v3(config_.meatus_direction) * exit_speed_m_s);

  if (flow_jet_m3_s <= 1e-10f || exit_speed_m_s <= 0.02f || exit_diam_m <= 1e-4f) {
    return xfer;
  }

  const float rho = std::max(990.0f, urine_mat_.density_kg_m3);
  const float mu = std::max(0.0005f, urine_mat_.zero_shear_viscosity_pa_s);
  const float gamma = std::max(0.045f, urine_mat_.surface_tension_n_m);
  const V3 grav = to_v3(config_.gravity_m_s2);
  const float r0 = std::max(0.0003f, std::sqrt(flow_jet_m3_s / (kPi * exit_speed_m_s)));
  const float alpha0 = std::max(1.0f, anat_.meatus_aspect_ratio);
  const float eps0 = 0.5f * std::log(alpha0);

  const uint32_t max_nodes = config_.jet_polyline_max_nodes;
  jet_nodes_.reserve(max_nodes);

  V3 pos = to_v3(config_.meatus_position_m);
  const V3 dir0 = safe_norm3(to_v3(config_.meatus_direction), {0.0f, -0.84f, 0.54f});
  V3 vel = dir0 * exit_speed_m_s;
  V3 u_ax{}, v_ax{};
  build_jet_frame(dir0, to_v3(config_.meatus_major_axis_hint), u_ax, v_ax);

  // Choose integration substep ds so coherent column reaches min(breakup, floor) smoothly.
  const float max_arc = std::clamp(breakup_len_m, 0.015f, 2.2f);
  const float dt_step = std::clamp((max_arc / std::max(exit_speed_m_s, 0.25f)) /
                                       static_cast<float>(std::max(12u, max_nodes - 2u)),
                                   0.0012f, 0.015f);

  float s_arc = 0.0f;
  float t_flight = 0.0f;
  float axis_phase = 0.0f;
  const float floor_y = config_.floor_y_m;

  auto push_node = [&](const V3& p_cur, const V3& v_cur, float s_cur, float t_cur,
                       float phase_cur, const V3& u_cur, const V3& v_m_cur) {
    const float spd = std::max(len3(v_cur), 0.15f * exit_speed_m_s);
    const float r_eq = clampf(r0 * std::sqrt(exit_speed_m_s / spd), 0.00025f, r0 * 1.45f);
    const float beta2 = (4.0f * mu) / std::max(1e-8f, rho * r_eq * r_eq);
    const float damp = std::exp(-beta2 * t_cur);
    const float prog = clamp01(s_cur / std::max(breakup_len_m, 0.005f));

    // Rayleigh-Plateau terminal varicose undulation near pinch-off (prog > 0.65).
    const float rp_env = (prog > 0.65f) ? ((prog - 0.65f) / 0.35f) : 0.0f;
    const float k_rp = kTwoPi / std::max(0.004f, 9.016f * r_eq);
    const float rp_mod = 1.0f + 0.14f * rp_env * rp_env *
                                    std::sin(k_rp * s_cur - static_cast<float>(sim_time_s_) * 38.0f);
    const float r_mod = std::max(0.0002f, r_eq * rp_mod);

    // Exact area-preserving elliptical axis-switching: a(s) * b(s) == r_mod^2.
    const float eps = eps0 * damp * std::cos(phase_cur);
    const float a_semi = r_mod * std::exp(eps);
    const float b_semi = r_mod * std::exp(-eps);
    const float asp = std::max(a_semi, b_semi) / std::max(1e-6f, std::min(a_semi, b_semi));

    UrinaryJetNode node{};
    node.position_m = to_a3(p_cur);
    node.velocity_m_s = to_a3(v_cur);
    node.tangent = to_a3(safe_norm3(v_cur, dir0));
    node.major_axis = to_a3(u_cur);
    node.minor_axis = to_a3(v_m_cur);
    node.arc_length_m = s_cur;
    node.time_of_flight_s = t_cur;
    node.eq_radius_m = r_eq;
    node.semi_axis_a_m = a_semi;
    node.semi_axis_b_m = b_semi;
    node.axis_phase_rad = phase_cur;
    node.aspect_ratio = asp;
    node.local_weber = (rho * spd * spd * (2.0f * r_eq)) / gamma;
    node.breakup_progress_01 = prog;
    jet_nodes_.push_back(node);
  };

  push_node(pos, vel, 0.0f, 0.0f, 0.0f, u_ax, v_ax);

  bool hit_floor_coh = false;
  bool hit_breakup = false;

  for (uint32_t step_i = 1u; step_i < max_nodes; ++step_i) {
    const float spd = std::max(len3(vel), 0.15f * exit_speed_m_s);
    const float r_eq = clampf(r0 * std::sqrt(exit_speed_m_s / spd), 0.00025f, r0 * 1.45f);
    V3 acc = grav;
    if (config_.enable_air_drag) {
      const float k_drag = (kJetAirDragCd * kAirDensity) / (2.0f * rho * std::max(r_eq, 0.0004f));
      acc = acc - vel * (k_drag * spd);
    }

    const V3 next_vel = vel + acc * dt_step;
    const V3 mid_vel = (vel + next_vel) * 0.5f;
    const V3 next_pos = pos + mid_vel * dt_step;
    const float ds = len3(next_pos - pos);

    // Bohr-Rayleigh quadrupolar oscillation frequency omega_2 = sqrt(6 * gamma / (rho * r^3)).
    const float omega2 = std::sqrt((6.0f * gamma) / std::max(1e-12f, rho * r_eq * r_eq * r_eq));

    float frac = 1.0f;
    if (next_pos.y <= floor_y && pos.y > floor_y) {
      const float f_fl = clamp01((pos.y - floor_y) / std::max(1e-6f, pos.y - next_pos.y));
      if (f_fl < frac) {
        frac = f_fl;
        hit_floor_coh = true;
        hit_breakup = false;
      }
    }
    if (s_arc + ds >= breakup_len_m && ds > 1e-6f) {
      const float f_br = clamp01((breakup_len_m - s_arc) / ds);
      if (f_br < frac) {
        frac = f_br;
        hit_breakup = true;
        hit_floor_coh = false;
      }
    }

    const float eff_dt = dt_step * frac;
    vel = vel + acc * eff_dt;
    pos = pos + mid_vel * eff_dt;
    if (hit_floor_coh) pos.y = floor_y;
    s_arc += ds * frac;
    t_flight += eff_dt;
    axis_phase += omega2 * eff_dt;

    const V3 new_t = safe_norm3(vel, dir0);
    parallel_transport_frame(u_ax, new_t, u_ax, v_ax);
    push_node(pos, vel, s_arc, t_flight, axis_phase, u_ax, v_ax);

    if (hit_floor_coh || hit_breakup) break;
  }

  const auto& last = jet_nodes_.back();
  xfer.end_pos_m = last.position_m;
  xfer.end_vel_m_s = last.velocity_m_s;
  xfer.end_eq_radius_m = last.eq_radius_m;
  xfer.coherent_flight_s = last.time_of_flight_s;
  xfer.coherent_length_m = last.arc_length_m;
  xfer.reached_breakup = hit_breakup;
  xfer.hit_floor = hit_floor_coh;

  // Continue ballistic trajectory from breakup tip down to floor_y to predict impact point & We_impact.
  V3 imp_p = to_v3(last.position_m);
  V3 imp_v = to_v3(last.velocity_m_s);
  float imp_t = last.time_of_flight_s;
  if (!hit_floor_coh && imp_p.y > floor_y) {
    const float r_drop = clampf(1.89f * last.eq_radius_m, 0.0008f, 0.0055f);
    const float k_drop = config_.enable_air_drag
                             ? ((3.0f * kAirDensity * 0.45f) / (8.0f * rho * r_drop))
                             : 0.0f;
    for (int k = 0; k < 120 && imp_p.y > floor_y; ++k) {
      constexpr float kDtB = 0.008f;
      const float sp = len3(imp_v);
      const V3 a = grav - imp_v * (k_drop * sp);
      const V3 nv = imp_v + a * kDtB;
      const V3 np = imp_p + (imp_v + nv) * (0.5f * kDtB);
      if (np.y <= floor_y) {
        const float f = clamp01((imp_p.y - floor_y) / std::max(1e-6f, imp_p.y - np.y));
        imp_v = imp_v + a * (kDtB * f);
        imp_p = imp_p + (imp_v) * (kDtB * f);
        imp_p.y = floor_y;
        imp_t += kDtB * f;
        break;
      }
      imp_v = nv;
      imp_p = np;
      imp_t += kDtB;
    }
  }

  xfer.impact_pos_m = {imp_p.x, floor_y, imp_p.z};
  xfer.total_flight_to_floor_s = imp_t;
  xfer.impact_speed_m_s = len3(imp_v);
  const float d_imp = hit_floor_coh ? (2.0f * last.eq_radius_m) : (2.0f * clampf(1.89f * last.eq_radius_m, 0.0008f, 0.0050f));
  xfer.impact_weber = (rho * xfer.impact_speed_m_s * xfer.impact_speed_m_s * d_imp) / gamma;
  return xfer;
}

void UrinaryFlowEngine::emit_breakup_and_splash(
    double out_vol_m3,
    const ImpactTransfer& xfer,
    float exit_speed_m_s) {
  if (out_vol_m3 <= 0.0) return;

  // Weber-scaled splash crown fraction (Mundo/Cossali threshold We_impact > 55).
  float splash_frac = 0.0f;
  if (config_.enable_splash_crown && xfer.impact_weber > 55.0f) {
    splash_frac = clampf(0.009f * std::log(xfer.impact_weber / 55.0f), 0.0f, 0.032f);
  }
  const double dv_splash = out_vol_m3 * static_cast<double>(splash_frac);
  const double dv_main = out_vol_m3 - dv_splash;

  // 1. Spawn Weber-scaled micro-splash crown droplets around the floor impact footprint.
  if (dv_splash > 0.0) {
    splash_accum_m3_ += dv_splash;
    const float r_sp_base = clampf(0.00115f + 0.00035f * clamp01(xfer.impact_weber / 1200.0f),
                                   0.00105f, 0.00160f);
    const double v_sp_base = static_cast<double>(sphere_volume_m3(r_sp_base));
    while (splash_accum_m3_ >= v_sp_base) {
      const uint64_t seq = ++rng_seq_;
      const float jitter = 0.88f + 0.24f * deterministic_hash01(seq);
      const float v_drop_f = static_cast<float>(
          std::min(splash_accum_m3_, std::max(kMinParticleVolM3, v_sp_base * jitter)));
      const double v_drop = static_cast<double>(v_drop_f);
      splash_accum_m3_ = std::max(0.0, splash_accum_m3_ - v_drop);

      const float ang = static_cast<float>(seq) * kGoldenAngleRad;
      const float cs = std::cos(ang);
      const float sn = std::sin(ang);
      const float crown_r = 0.006f + 0.010f * deterministic_hash01(seq + 17u);
      const float v_crown = clampf(0.28f * xfer.impact_speed_m_s *
                                       (0.65f + 0.55f * deterministic_hash01(seq + 31u)),
                                   0.35f, 2.2f);
      const float elev = 0.55f + 0.45f * deterministic_hash01(seq + 53u);
      const float horiz = std::sqrt(std::max(0.05f, 1.0f - elev * elev));

      const std::array<float, 3> sp_pos{
          xfer.impact_pos_m[0] + cs * crown_r,
          config_.floor_y_m + 0.0045f,
          xfer.impact_pos_m[2] + sn * crown_r};
      const std::array<float, 3> sp_vel{cs * v_crown * horiz, v_crown * elev, sn * v_crown * horiz};
      solver_.add_particle(sp_pos, sp_vel, v_drop_f, kUrinarySpeciesId);
      dispatched_to_solver_m3_ += v_drop;
      ++splash_droplets_spawned_;
    }
  }

  // 2. Main stream transfer: either direct coherent floor puddle absorption OR Rayleigh-Plateau drops.
  if (xfer.hit_floor) {
    if (dv_main >= kMinParticleVolM3) {
      // Inject directly below floor_y_m with downward velocity so BioFluidSolver absorbs it
      // immediately into FloorPuddle on substep 1 without perturbing airborne splash droplets.
      const std::array<float, 3> absorb_pos{
          xfer.impact_pos_m[0], config_.floor_y_m - 0.012f, xfer.impact_pos_m[2]};
      const std::array<float, 3> absorb_vel{0.0f, -3.5f, 0.0f};
      const float dv_main_f = static_cast<float>(dv_main);
      const double dv_main_exact = static_cast<double>(dv_main_f);
      const double rem_trunc = std::max(0.0, dv_main - dv_main_exact);
      breakup_accum_m3_ += rem_trunc;
      solver_.add_particle(absorb_pos, absorb_vel, dv_main_f, kUrinarySpeciesId);
      dispatched_to_solver_m3_ += dv_main_exact;
    } else {
      breakup_accum_m3_ += dv_main;
    }
    return;
  }

  // Rayleigh-Plateau droplet pinch-off downstream of L_breakup: r_drop ~ 1.89 * r_eq.
  breakup_accum_m3_ += dv_main;
  const float r_rp = clampf(1.89f * std::max(0.0007f, xfer.end_eq_radius_m), 0.0014f, 0.0036f);
  const double v_rp_base = std::max(kMinParticleVolM3 * 10.0, static_cast<double>(sphere_volume_m3(r_rp)));

  const V3 end_p = to_v3(xfer.end_pos_m);
  const V3 end_v = to_v3(xfer.end_vel_m_s);
  const V3 t_dir = safe_norm3(end_v, {0.0f, -1.0f, 0.0f});
  V3 u_d{}, v_d{};
  build_jet_frame(t_dir, {1.0f, 0.0f, 0.0f}, u_d, v_d);

  while (breakup_accum_m3_ >= v_rp_base) {
    const uint64_t seq = ++rng_seq_;
    // Mild deterministic primary/satellite droplet size dispersion eliminates float32 bias.
    const float jitter = 0.86f + 0.28f * deterministic_hash01(seq);
    const float v_drop_f = static_cast<float>(
        std::min(breakup_accum_m3_, std::max(kMinParticleVolM3, v_rp_base * jitter)));
    const double v_drop = static_cast<double>(v_drop_f);
    breakup_accum_m3_ = std::max(0.0, breakup_accum_m3_ - v_drop);

    const float ang = static_cast<float>(seq) * kGoldenAngleRad;
    const float radial_off = 0.45f * xfer.end_eq_radius_m * (0.25f + 0.75f * deterministic_hash01(seq + 7u));
    float v_pert = clampf(0.035f * std::max(exit_speed_m_s, 0.4f), 0.015f, 0.09f);
    if (config_.use_posture_biomechanics) {
      const float disp_tan = std::tan(posture_sol_.ballistic.jet_dispersion_half_angle_deg * (kPi / 180.0f));
      v_pert = std::max(v_pert, clampf(0.45f * disp_tan * exit_speed_m_s, 0.015f, 0.48f));
    }
    const V3 radial_dir = u_d * std::cos(ang) + v_d * std::sin(ang);
    V3 drop_pos = end_p + radial_dir * radial_off;
    drop_pos.y = std::max(drop_pos.y, config_.floor_y_m + 0.005f);
    const V3 drop_vel = end_v + radial_dir * v_pert;

    solver_.add_particle(to_a3(drop_pos), to_a3(drop_vel), v_drop_f, kUrinarySpeciesId);
    dispatched_to_solver_m3_ += v_drop;
    ++breakup_droplets_spawned_;
  }
}

void UrinaryFlowEngine::flush_pending_accumulators(const ImpactTransfer& xfer) {
  if (breakup_accum_m3_ >= kMinParticleVolM3) {
    const double dv = breakup_accum_m3_;
    breakup_accum_m3_ = 0.0;
    const std::array<float, 3> pos{
        xfer.impact_pos_m[0], config_.floor_y_m - 0.012f, xfer.impact_pos_m[2]};
    solver_.add_particle(pos, {0.0f, -3.5f, 0.0f}, static_cast<float>(dv), kUrinarySpeciesId);
    dispatched_to_solver_m3_ += dv;
  }
  if (splash_accum_m3_ >= kMinParticleVolM3) {
    const double dv = splash_accum_m3_;
    splash_accum_m3_ = 0.0;
    const std::array<float, 3> pos{
        xfer.impact_pos_m[0], config_.floor_y_m - 0.012f, xfer.impact_pos_m[2]};
    solver_.add_particle(pos, {0.0f, -3.5f, 0.0f}, static_cast<float>(dv), kUrinarySpeciesId);
    dispatched_to_solver_m3_ += dv;
  }
}

void UrinaryFlowEngine::sync_posture_state_telemetry() noexcept {
  if (!config_.use_posture_biomechanics) return;
  state_.posture_kind = posture_sol_.kind;
  state_.rim_contact_force_n = posture_sol_.seat_contact.rim_contact_force_n;
  state_.rim_clearance_m = posture_sol_.seat_contact.rim_clearance_m;
  state_.gluteal_flattening_mm = posture_sol_.seat_contact.gluteal_flattening_mm;
  state_.jet_dispersion_half_angle_deg = live_ballistic_.jet_dispersion_half_angle_deg;
  state_.bowl_miss_distance_mm = live_ballistic_.bowl_miss_distance_mm;
  state_.splash_radius_mm = live_ballistic_.splash_radius_mm;
  state_.skin_wetting_fraction_01 = live_ballistic_.skin_wetting_fraction_01;
  state_.hit_bowl_rate_01 = live_ballistic_.hit_bowl_rate_01;
  state_.hit_inside_bowl = live_ballistic_.hit_inside_bowl;
  state_.ballistic_hit_pos_m = live_ballistic_.hit_pos_m;
}

void UrinaryFlowEngine::update_conservation_telemetry() {
  const BioFluidVolumeStats vst = solver_.compute_volume_stats();
  const double in_flight_col = coherent_column_m3_ + breakup_accum_m3_ + splash_accum_m3_;
  const double solver_active = vst.total_active_volume_m3 + vst.evaporated_volume_m3 + vst.absorbed_volume_m3;
  const double total_accounted = bladder_volume_m3_ + in_flight_col + solver_active;

  state_.bladder_volume_ml = static_cast<float>(bladder_volume_m3_ * kM3ToMl);
  state_.bladder_fill_01 = clamp01(state_.bladder_volume_ml / std::max(config_.bladder_capacity_ml, 1.0f));
  state_.total_voided_ml = static_cast<float>(total_voided_m3_ * kM3ToMl);
  state_.coherent_column_volume_ml = static_cast<float>(in_flight_col * kM3ToMl);
  state_.airborne_droplets_volume_ml = static_cast<float>(vst.particles_volume_m3 * kM3ToMl);
  state_.coanda_skin_film_volume_ml = static_cast<float>(vst.surface_films_volume_m3 * kM3ToMl);
  state_.floor_puddle_volume_ml = static_cast<float>(vst.floor_puddles_volume_m3 * kM3ToMl);
  state_.volume_conservation_error_ml = std::fabs(total_accounted - initial_bladder_m3_) * kM3ToMl;
}

UrodynamicStepState UrinaryFlowEngine::step(float dt_s) {
  if (!(dt_s > 0.0f) || !std::isfinite(dt_s)) {
    update_conservation_telemetry();
    return state_;
  }
  const float dt = clampf(dt_s, 1e-4f, 0.05f);

  // 1. Parasympathetic muscarinic detrusor & external urethral sphincter ODE update.
  const float cur_bladder_ml = static_cast<float>(bladder_volume_m3_ * kM3ToMl);
  const bool active_drive = voiding_command_ && !voiding_complete_ && (cur_bladder_ml > 0.25f);

  const float tau_neural = 2.10f;
  const float tau_det = active_drive ? 2.85f : 0.85f;
  const float tau_sph = active_drive ? (0.48f + 0.30f * anat_.obstruction_01) : 0.45f;

  const float target_drive = active_drive ? 1.0f : 0.0f;
  neural_drive_01_ += (target_drive - neural_drive_01_) * (1.0f - std::exp(-dt / tau_neural));
  detrusor_act_01_ += (neural_drive_01_ - detrusor_act_01_) * (1.0f - std::exp(-dt / tau_det));
  sphincter_open_01_ += (target_drive - sphincter_open_01_) * (1.0f - std::exp(-dt / tau_sph));

  if (active_drive) {
    voiding_elapsed_s_ += dt;
  }

  // 2. Evaluate vesical & detrusor pressures (cmH2O).
  const float vol_contract = bladder_volume_contractility(cur_bladder_ml);
  const float p_det_raw = anat_.detrusor_peak_scale_cmh2o * detrusor_act_01_ * vol_contract *
                          (1.0f - detrusor_fatigue_01_);
  const float p_det = std::max(0.0f, p_det_raw);

  // High-pressure sustained contraction induces gradual metabolic detrusor fatigue (BPH decompensation).
  if (active_drive && p_det > 38.0f) {
    const float excess = (p_det - 38.0f) / 25.0f;
    const float fat_rate = (0.0038f + 0.0022f * anat_.age_frac) * detrusor_act_01_ * excess;
    detrusor_fatigue_01_ = clampf(detrusor_fatigue_01_ + fat_rate * dt, 0.0f, 0.45f);
  } else if (!active_drive && detrusor_fatigue_01_ > 0.0f) {
    detrusor_fatigue_01_ = std::max(0.0f, detrusor_fatigue_01_ - 0.02f * dt);
  }

  const float posture_hydro_scale = (config_.posture == VoidingPosture::Supine) ? 0.35f : 1.0f;
  const float p_hydro = 2.0f * clamp01(cur_bladder_ml / 400.0f) * posture_hydro_scale;
  const float p_abd = config_.abdominal_valsalva_cmh2o;
  const float p_ves = p_det + p_abd + p_hydro;

  // Dynamic sphincter closure elevates effective opening pressure when sphincter is closed.
  const float p_muo_eff = anat_.p_muo_base_cmh2o + (1.0f - sphincter_open_01_) * 28.0f;
  const float delta_p_pa = std::max(0.0f, (p_ves - p_muo_eff) * kCmH2OToPa);

  // 3. Solve coupled Hagen-Poiseuille + turbulent Darcy-Weisbach + prostatic resistance flow.
  float res_cmh2o_s2_ml2 = 0.0f;
  float q_m3_s = solve_urethral_flow_m3_s(delta_p_pa, sphincter_open_01_, res_cmh2o_s2_ml2);

  // Clamp volume drained in this step to remaining bladder volume.
  double dv_step_m3 = static_cast<double>(q_m3_s) * static_cast<double>(dt);
  if (dv_step_m3 > bladder_volume_m3_) {
    dv_step_m3 = bladder_volume_m3_;
    q_m3_s = static_cast<float>(dv_step_m3 / static_cast<double>(dt));
  }
  bladder_volume_m3_ = std::max(0.0, bladder_volume_m3_ - dv_step_m3);
  total_voided_m3_ += dv_step_m3;

  const float q_ml_s = q_m3_s * 1.0e6f;
  if (q_ml_s > 0.8f) {
    ever_exceeded_flow_ = true;
  }

  // Pontine micturition reflex termination once emptying finishes or P_ves falls below P_muo.
  // Allow physiological initiation hesitancy (up to 12 s) before terminating if flow has not started.
  const bool can_terminate =
      (ever_exceeded_flow_ && voiding_elapsed_s_ > 2.5f) || (voiding_elapsed_s_ > 12.0f);
  if (active_drive && can_terminate &&
      (q_ml_s < 0.12f || bladder_volume_m3_ <= 0.35e-6)) {
    low_flow_timer_s_ += dt;
    if (low_flow_timer_s_ >= 0.45f || bladder_volume_m3_ <= 0.25e-6) {
      voiding_complete_ = true;
      voiding_command_ = false;
    }
  } else {
    low_flow_timer_s_ = 0.0f;
  }

  // 4. Exit jet dimensionless hydrodynamics (Re, We, Oh, Fr) & Rayleigh-Plateau breakup length.
  const float rho = std::max(990.0f, urine_mat_.density_kg_m3);
  const float mu = std::max(0.0005f, urine_mat_.zero_shear_viscosity_pa_s);
  const float gamma = std::max(0.045f, urine_mat_.surface_tension_n_m);
  const float g_mag = std::max(0.1f, len3(to_v3(config_.gravity_m_s2)));

  // Gentle meatal elastic opening compliance (strictly preserves monotonic We(Q) and L_breakup(Q)).
  const float d_exit = anat_.meatus_diameter_m * (0.82f + 0.18f * clamp01(q_ml_s / 15.0f));
  const float a_exit = 0.25f * kPi * d_exit * d_exit;
  const float v_exit = (q_m3_s > 1e-12f) ? (q_m3_s / std::max(a_exit, 1e-9f)) : 0.0f;

  const float re_num = (rho * v_exit * d_exit) / mu;
  const float we_num = (rho * v_exit * v_exit * d_exit) / gamma;
  const float oh_num = mu / std::sqrt(rho * gamma * d_exit);
  const float fr_num = v_exit / std::sqrt(g_mag * d_exit);

  // Exact Rayleigh-Plateau breakup length: L_breakup = C_RP * d0 * (sqrt(We) + 3 * We / Re),
  // using algebraic identity We / Re == Oh * sqrt(We) to stay strictly finite as v -> 0.
  const float sqrt_we = std::sqrt(std::max(0.0f, we_num));
  const float breakup_len_m =
      (q_m3_s > 1e-11f)
          ? (config_.rayleigh_plateau_const * d_exit * (sqrt_we + 3.0f * oh_num * sqrt_we))
          : 0.0f;

  // Bohr-Rayleigh capillary axis-switching wavelength at meatus exit.
  const float r_exit = 0.5f * d_exit;
  const float omega2_exit = std::sqrt((6.0f * gamma) / std::max(1e-12f, rho * r_exit * r_exit * r_exit));
  const float axis_wavelength_m = (v_exit > 0.02f) ? ((kTwoPi * v_exit) / omega2_exit) : 0.0f;

  // 5. Low-Weber Coanda skin-attachment fraction.
  float coanda_frac = 0.0f;
  if (config_.enable_coanda_attachment && q_m3_s > 1e-12f) {
    const float x_we = we_num / std::max(config_.coanda_weber_threshold, 0.5f);
    const float we_cling = 1.0f / (1.0f + x_we * x_we * x_we);
    coanda_frac = clamp01(we_cling * anat_.coanda_coupling_01);
  }

  double dv_coanda_m3 = 0.0;
  double dv_jet_in_m3 = dv_step_m3;
  if (has_coanda_surface_ && coanda_frac > 1e-5f && dv_step_m3 > 0.0) {
    const float dv_coanda_f = static_cast<float>(dv_step_m3 * static_cast<double>(coanda_frac));
    dv_coanda_m3 = static_cast<double>(dv_coanda_f);
    dv_jet_in_m3 = std::max(0.0, dv_step_m3 - dv_coanda_m3);
    if (dv_coanda_f > 0.0f) {
      const bool ok = solver_.deposit_surface_film(
          coanda_surface_id_,
          coanda_anchor_m_,
          coanda_patch_radius_m_,
          dv_coanda_f,
          kUrinarySpeciesId);
      if (ok) {
        coanda_deposited_m3_ += dv_coanda_m3;
        dispatched_to_solver_m3_ += dv_coanda_m3;
      } else {
        dv_jet_in_m3 += dv_coanda_m3;
        dv_coanda_m3 = 0.0;
      }
    }
  }

  const float q_jet_m3_s = static_cast<float>(dv_jet_in_m3 / static_cast<double>(dt));
  const float q_coanda_ml_s = static_cast<float>((dv_coanda_m3 / static_cast<double>(dt)) * kM3ToMl);

  // 6. Trace coherent elliptical parabolic jet and apply exact integral column mass conservation.
  const float v_jet_eff = config_.use_posture_biomechanics
                              ? (v_exit * posture_sol_.ballistic.exit_speed_retention_01)
                              : v_exit;
  const ImpactTransfer xfer = trace_coherent_jet(q_jet_m3_s, v_jet_eff, d_exit, breakup_len_m);
  const double v_col_target_m3 =
      (q_jet_m3_s > 1e-10f)
          ? (static_cast<double>(q_jet_m3_s) * static_cast<double>(xfer.coherent_flight_s))
          : 0.0;
  const double avail_col_m3 = coherent_column_m3_ + dv_jet_in_m3;
  const double dv_out_m3 = std::clamp(avail_col_m3 - v_col_target_m3, 0.0, avail_col_m3);
  coherent_column_m3_ = std::max(0.0, avail_col_m3 - dv_out_m3);

  emit_breakup_and_splash(dv_out_m3, xfer, v_jet_eff);

  if (q_jet_m3_s <= 1e-10f && coherent_column_m3_ <= 1e-12) {
    flush_pending_accumulators(xfer);
  }

  // 7. Advance coupled BioFluidSolver (droplets, Coanda thin-film rivulets, overhang drips, puddles).
  solver_.step(dt);
  sim_time_s_ += static_cast<double>(dt);

  // 8. Populate live step telemetry.
  state_.time_s = static_cast<float>(sim_time_s_);
  state_.voiding_active = active_drive || (q_ml_s > 0.05f);
  state_.voiding_complete = voiding_complete_;
  state_.flow_rate_ml_s = q_ml_s;
  state_.airborne_flow_rate_ml_s = q_jet_m3_s * 1.0e6f;
  state_.coanda_flow_rate_ml_s = q_coanda_ml_s;
  state_.p_det_cmh2o = p_det;
  state_.p_abd_cmh2o = p_abd;
  state_.p_ves_cmh2o = p_ves;
  state_.p_muo_cmh2o = p_muo_eff;
  state_.detrusor_activation_01 = detrusor_act_01_;
  state_.sphincter_open_01 = sphincter_open_01_;
  state_.detrusor_fatigue_01 = detrusor_fatigue_01_;
  state_.urethral_resistance_cmh2o_s2_ml2 = res_cmh2o_s2_ml2;

  state_.exit_speed_m_s = v_exit;
  state_.exit_diameter_m = d_exit;
  state_.reynolds_number = re_num;
  state_.weber_number = we_num;
  state_.ohnesorge_number = oh_num;
  state_.froude_number = fr_num;
  state_.breakup_length_m = breakup_len_m;
  state_.axis_switch_wavelength_m = axis_wavelength_m;
  state_.coherent_length_m = xfer.coherent_length_m;
  state_.jet_reached_breakup = xfer.reached_breakup;
  state_.jet_hit_floor = xfer.hit_floor;
  state_.impact_speed_m_s = xfer.impact_speed_m_s;
  state_.impact_weber = xfer.impact_weber;
  state_.floor_impact_pos_m = xfer.impact_pos_m;
  state_.coanda_cling_fraction_01 = coanda_frac;

  if (q_ml_s <= 0.02f) {
    state_.regime = JetFlowRegime::Inactive;
  } else if (coanda_frac >= 0.40f) {
    state_.regime = JetFlowRegime::CoandaDribble;
  } else if (xfer.reached_breakup) {
    state_.regime = JetFlowRegime::RayleighBreakup;
  } else if (anat_.meatus_aspect_ratio > 1.08f && we_num >= 20.0f) {
    state_.regime = JetFlowRegime::CapillaryBraided;
  } else {
    state_.regime = JetFlowRegime::LaminarCoherent;
  }

  if (config_.use_posture_biomechanics) {
    live_ballistic_ = evaluate_ballistic_target_telemetry(
        config_.posture_control.toilet, posture_sol_.ballistic.uses_toilet_target,
        config_.meatus_position_m, config_.meatus_direction, v_jet_eff,
        posture_sol_.ballistic.jet_dispersion_half_angle_deg, anat_.coanda_coupling_01,
        posture_sol_.ballistic.exit_speed_retention_01, posture_sol_.ballistic.labial_deflection_deg,
        coanda_frac, config_.enable_air_drag);
    sync_posture_state_telemetry();
  }

  update_conservation_telemetry();
  return state_;
}

UroflowBenchmarkReport UrinaryFlowEngine::run_uroflowmetry_benchmark(
    float dt_s,
    float max_duration_s,
    float settle_after_stop_s) {
  const auto wall_t0 = std::chrono::steady_clock::now();
  const float dt = clampf(dt_s, 0.002f, 0.04f);
  const float max_dur = clampf(max_duration_s, 5.0f, 300.0f);
  const float settle_dur = clampf(settle_after_stop_s, 0.2f, 8.0f);

  reset();
  start_voiding();

  UroflowBenchmarkReport rep{};
  rep.min_breakup_length_m = std::numeric_limits<float>::max();
  rep.curve.reserve(static_cast<size_t>(max_dur / dt) + 32u);

  constexpr float kFlowOnsetThreshMlS = 0.25f;
  bool flow_started = false;
  float flow_start_s = 0.0f;
  float flow_end_s = 0.0f;
  float settle_elapsed_s = 0.0f;

  const uint32_t max_steps = static_cast<uint32_t>(std::ceil((max_dur + settle_dur) / dt));
  for (uint32_t s = 0u; s < max_steps; ++s) {
    const UrodynamicStepState st = step(dt);
    ++rep.steps_executed;

    rep.curve.push_back({
        st.time_s,
        st.flow_rate_ml_s,
        st.p_det_cmh2o,
        st.p_ves_cmh2o,
        st.bladder_volume_ml,
        st.weber_number,
        st.breakup_length_m,
        st.coanda_cling_fraction_01,
    });

    if (st.flow_rate_ml_s >= kFlowOnsetThreshMlS) {
      if (!flow_started) {
        flow_started = true;
        flow_start_s = st.time_s;
      }
      flow_end_s = st.time_s;
    }

    if (st.flow_rate_ml_s > rep.q_max_ml_s) {
      rep.q_max_ml_s = st.flow_rate_ml_s;
      rep.time_to_qmax_s = flow_started ? (st.time_s - flow_start_s) : st.time_s;
      rep.p_det_at_qmax_cmh2o = st.p_det_cmh2o;
      rep.peak_qmax_ballistic_fraction_01 = 1.0f - st.coanda_cling_fraction_01;
    }
    rep.peak_p_det_cmh2o = std::max(rep.peak_p_det_cmh2o, st.p_det_cmh2o);
    rep.peak_reynolds = std::max(rep.peak_reynolds, st.reynolds_number);
    rep.peak_weber = std::max(rep.peak_weber, st.weber_number);
    rep.peak_jet_speed_m_s = std::max(rep.peak_jet_speed_m_s, st.exit_speed_m_s);
    rep.peak_axis_switch_wavelength_m =
        std::max(rep.peak_axis_switch_wavelength_m, st.axis_switch_wavelength_m);

    if (st.flow_rate_ml_s >= 1.0f && st.breakup_length_m > 0.0f) {
      rep.min_breakup_length_m = std::min(rep.min_breakup_length_m, st.breakup_length_m);
      rep.peak_breakup_length_m = std::max(rep.peak_breakup_length_m, st.breakup_length_m);
    }

    if (st.voiding_complete) {
      settle_elapsed_s += dt;
      if (settle_elapsed_s >= settle_dur && solver_.particles().empty()) {
        rep.completed = true;
        break;
      }
      if (settle_elapsed_s >= settle_dur + 1.0f) {
        rep.completed = true;
        break;
      }
    } else if (st.time_s >= max_dur) {
      stop_voiding();
      voiding_complete_ = true;
    }
  }

  if (rep.min_breakup_length_m == std::numeric_limits<float>::max()) {
    rep.min_breakup_length_m = 0.0f;
  }

  const UrodynamicStepState& fin = state_;
  rep.total_voided_ml = fin.total_voided_ml;
  rep.post_void_residual_ml = fin.bladder_volume_ml;
  rep.voiding_time_s = flow_started ? std::max(dt, flow_end_s - flow_start_s) : 0.0f;
  rep.q_avg_ml_s = (rep.voiding_time_s > 1e-4f) ? (rep.total_voided_ml / rep.voiding_time_s) : 0.0f;
  rep.booi_cmh2o = rep.p_det_at_qmax_cmh2o - 2.0f * rep.q_max_ml_s;
  rep.coanda_skin_volume_ml = static_cast<float>(coanda_deposited_m3_ * kM3ToMl);
  rep.puddle_volume_ml = fin.floor_puddle_volume_ml;
  rep.in_flight_volume_ml = fin.coherent_column_volume_ml + fin.airborne_droplets_volume_ml;
  rep.breakup_droplets_spawned = breakup_droplets_spawned_;
  rep.splash_droplets_spawned = splash_droplets_spawned_;
  rep.volume_conservation_error_ml = fin.volume_conservation_error_ml;

  const auto wall_t1 = std::chrono::steady_clock::now();
  rep.wall_time_ms = std::chrono::duration<double, std::milli>(wall_t1 - wall_t0).count();
  return rep;
}

BioFluidRenderMesh UrinaryFlowEngine::extract_urinary_stream_mesh() const {
  BioFluidRenderMesh out = solver_.extract_fluid_geometry();
  const size_t nn = jet_nodes_.size();
  if (nn < 2u || state_.airborne_flow_rate_ml_s <= 0.02f) {
    return out;
  }

  const uint32_t segs = config_.jet_radial_segments;
  const uint32_t base_v = static_cast<uint32_t>(out.positions.size());
  const uint32_t base_i = static_cast<uint32_t>(out.indices.size());

  const uint32_t ring_verts = static_cast<uint32_t>(nn) * segs;
  const uint32_t add_v = 2u + ring_verts;
  const uint32_t add_tris = 2u * segs + static_cast<uint32_t>(nn - 1u) * segs * 2u;
  const uint32_t add_i = add_tris * 3u;

  out.positions.resize(base_v + add_v);
  out.normals.resize(base_v + add_v);
  out.uvs.resize(base_v + add_v);
  out.vertex_species_id.resize(base_v + add_v, kUrinarySpeciesId);
  out.vertex_thickness_m.resize(base_v + add_v, 0.004f);
  out.vertex_element_kind.resize(base_v + add_v, static_cast<uint8_t>(BioFluidMeshElementKind::Filament));
  out.indices.resize(base_i + add_i);
  out.filament_meshes += 1u;

  // Start cap pole at meatus exit (normal points upstream = -tangent).
  const uint32_t start_pole = base_v;
  {
    const auto& n0 = jet_nodes_.front();
    const V3 nrm0 = neg3(safe_norm3(to_v3(n0.tangent), {0.0f, -1.0f, 0.0f}));
    out.positions[start_pole] = n0.position_m;
    out.normals[start_pole] = to_a3(nrm0);
    out.uvs[start_pole] = {0.5f, 0.0f};
    out.vertex_thickness_m[start_pole] = 2.0f * n0.eq_radius_m;
  }

  // End cap pole at breakup pinch-off or floor contact (normal points downstream = +tangent).
  const uint32_t end_pole = base_v + 1u + ring_verts;
  {
    const auto& nlast = jet_nodes_.back();
    const V3 t_last = safe_norm3(to_v3(nlast.tangent), {0.0f, -1.0f, 0.0f});
    const float tip_ext = nlast.breakup_progress_01 >= 0.95f ? (0.65f * nlast.eq_radius_m) : 0.0f;
    out.positions[end_pole] = to_a3(to_v3(nlast.position_m) + t_last * tip_ext);
    out.normals[end_pole] = to_a3(t_last);
    out.uvs[end_pole] = {0.5f, 1.0f};
    out.vertex_thickness_m[end_pole] = 2.0f * nlast.eq_radius_m;
  }

  const float inv_nm1 = 1.0f / static_cast<float>(nn - 1u);
  const float inv_segs = 1.0f / static_cast<float>(segs);

  // Parallel generation of axis-switching elliptical cross-section rings.
  run_parallel_range(
      0u, nn,
      [&](size_t b, size_t e) {
        for (size_t k = b; k < e; ++k) {
          const auto& nd = jet_nodes_[k];
          const V3 ctr = to_v3(nd.position_m);
          const V3 t_ax = safe_norm3(to_v3(nd.tangent), {0.0f, -1.0f, 0.0f});
          const V3 u_ax = safe_norm3(to_v3(nd.major_axis), {1.0f, 0.0f, 0.0f});
          const V3 v_ax = safe_norm3(to_v3(nd.minor_axis), {0.0f, 0.0f, 1.0f});
          const float a = std::max(0.00015f, nd.semi_axis_a_m);
          const float b_s = std::max(0.00015f, nd.semi_axis_b_m);

          float dr_ds = 0.0f;
          if (k > 0u && k + 1u < nn) {
            const float ds_loc = std::max(1e-5f, jet_nodes_[k + 1u].arc_length_m - jet_nodes_[k - 1u].arc_length_m);
            dr_ds = (jet_nodes_[k + 1u].eq_radius_m - jet_nodes_[k - 1u].eq_radius_m) / ds_loc;
          }
          dr_ds = clampf(dr_ds, -0.6f, 0.6f);

          const float v_coord = static_cast<float>(k) * inv_nm1;
          const uint32_t ring_base = base_v + 1u + static_cast<uint32_t>(k) * segs;
          for (uint32_t s = 0u; s < segs; ++s) {
            const float th = kTwoPi * static_cast<float>(s) * inv_segs;
            const float cs = std::cos(th);
            const float sn = std::sin(th);
            const V3 p_ring = ctr + u_ax * (a * cs) + v_ax * (b_s * sn);
            const V3 n_raw = u_ax * (cs / a) + v_ax * (sn / b_s) - t_ax * (dr_ds / std::max(nd.eq_radius_m, 1e-4f));
            const V3 n_unit = safe_norm3(n_raw, u_ax * cs + v_ax * sn);
            const uint32_t vi = ring_base + s;
            out.positions[vi] = to_a3(p_ring);
            out.normals[vi] = to_a3(n_unit);
            out.uvs[vi] = {static_cast<float>(s) * inv_segs, v_coord};
            out.vertex_thickness_m[vi] = 2.0f * nd.eq_radius_m;
          }
        }
      },
      4u);

  // Start cap fan (outward winding -> -tangent).
  uint32_t ic = base_i;
  const uint32_t first_ring = base_v + 1u;
  for (uint32_t s = 0u; s < segs; ++s) {
    const uint32_t s1 = (s + 1u) % segs;
    out.indices[ic++] = start_pole;
    out.indices[ic++] = first_ring + s1;
    out.indices[ic++] = first_ring + s;
  }

  // Side cylindrical/braided quads (parallel per segment strip; outward winding).
  const uint32_t quad_idx_base = base_i + segs * 3u;
  run_parallel_range(
      0u, nn - 1u,
      [&](size_t b, size_t e) {
        for (size_t k = b; k < e; ++k) {
          const uint32_t r0 = first_ring + static_cast<uint32_t>(k) * segs;
          const uint32_t r1 = r0 + segs;
          uint32_t li = quad_idx_base + static_cast<uint32_t>(k) * segs * 6u;
          for (uint32_t s = 0u; s < segs; ++s) {
            const uint32_t s1 = (s + 1u) % segs;
            out.indices[li++] = r0 + s;
            out.indices[li++] = r0 + s1;
            out.indices[li++] = r1 + s;
            out.indices[li++] = r0 + s1;
            out.indices[li++] = r1 + s1;
            out.indices[li++] = r1 + s;
          }
        }
      },
      4u);

  // End cap fan (outward winding -> +tangent).
  uint32_t end_ic = quad_idx_base + static_cast<uint32_t>(nn - 1u) * segs * 6u;
  const uint32_t last_ring = first_ring + static_cast<uint32_t>(nn - 1u) * segs;
  for (uint32_t s = 0u; s < segs; ++s) {
    const uint32_t s1 = (s + 1u) % segs;
    out.indices[end_ic++] = end_pole;
    out.indices[end_ic++] = last_ring + s;
    out.indices[end_ic++] = last_ring + s1;
  }

  return out;
}

bs::anatomy::ProceduralBoneMesh UrinaryFlowEngine::extract_urinary_stream_bone_mesh(
    const std::string& part_name) const {
  return urinary_render_mesh_to_bone_mesh(extract_urinary_stream_mesh(), urine_mat_, part_name);
}

UroflowBenchmarkReport run_uroflowmetry_benchmark(
    const UrodynamicConfig& config,
    float dt_s,
    float max_duration_s,
    float settle_after_stop_s) {
  UrinaryFlowEngine engine(config);
  return engine.run_uroflowmetry_benchmark(dt_s, max_duration_s, settle_after_stop_s);
}

}  // namespace bs::physics
