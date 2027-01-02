// SPDX-License-Identifier: AGPL-3.0-only
#include "scene/apartment_life_interactions.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace bs::scene {
namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kDegToRad = kPi / 180.0f;
constexpr float kRadToDeg = 180.0f / kPi;
constexpr double kLn2 = 0.69314718055994530942;
constexpr float kWaterRefViscosityPaS = 0.00089f;
constexpr double kMlToM3 = 1.0e-6;

constexpr uint32_t kWaterSpeciesId = 100u + static_cast<uint32_t>(bs::BioFluidKind::Water);
constexpr uint32_t kFecalSpeciesId = 100u + static_cast<uint32_t>(bs::BioFluidKind::FecalSlurryDiarrhea);
constexpr std::array<float, 3> kCleanBowlWaterRgb{0.94f, 0.98f, 1.00f};

inline float clampf(float v, float lo, float hi) noexcept { return std::isfinite(v) ? std::clamp(v, lo, hi) : lo; }
inline float clamp01(float v) noexcept { return clampf(v, 0.0f, 1.0f); }
inline double clampd(double v, double lo, double hi) noexcept { return std::isfinite(v) ? std::clamp(v, lo, hi) : lo; }
inline float lerpf(float a, float b, float t) noexcept { return a + (b - a) * clamp01(t); }

inline std::array<float, 3> lerp_rgb(const std::array<float, 3>& a, const std::array<float, 3>& b, float t) noexcept {
  const float u = clamp01(t);
  return {a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u, a[2] + (b[2] - a[2]) * u};
}

inline float clamp_adult_age_f(double age_years) noexcept {
  return static_cast<float>(std::clamp(std::isfinite(age_years) ? age_years : 23.0, 18.0, 95.0));
}

inline float deterministic_hash01(uint64_t seq) noexcept {
  uint64_t x = seq + 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
  x = x ^ (x >> 31u);
  return static_cast<float>((x >> 40u) & 0xFFFFFFULL) * (1.0f / 16777216.0f);
}

inline bs::physics::BioFluidRheology material_to_solver_rheology(
    uint32_t species_id, const bs::BioFluidMaterialProps& mat) noexcept {
  bs::physics::BioFluidRheology r{};
  r.species_id = species_id;
  r.rest_density_kg_m3 = clampf(mat.density_kg_m3, 900.0f, 1150.0f);
  r.viscosity_zero_pa_s = clampf(mat.zero_shear_viscosity_pa_s, 0.0005f, 100.0f);
  r.viscosity_inf_pa_s = clampf(mat.inf_shear_viscosity_pa_s, 0.0005f, r.viscosity_zero_pa_s);
  r.carreau_lambda_s = std::max(0.0f, mat.carreau_relaxation_s);
  r.carreau_power_n = clampf(mat.power_law_index_n, 0.15f, 1.0f);
  r.carreau_yasuda_a = clampf(mat.yasuda_exponent_a, 0.5f, 4.0f);
  r.surface_tension_n_m = clampf(mat.surface_tension_n_m, 0.030f, 0.075f);
  r.contact_angle_deg = clampf(mat.skin_contact_angle_deg, 25.0f, 95.0f);
  return r;
}

inline float compute_adult_bsa_m2(const bs::BodyGenome& genome) noexcept {
  const float h_m = clampf(static_cast<float>(genome.height_m), 1.35f, 2.25f);
  const float smmi = clampf(static_cast<float>(genome.metabolic.skeletal_muscle_mass_index), 4.5f, 14.5f);
  const float fat_f = clampf(static_cast<float>(genome.metabolic.body_fat_fraction), 0.06f, 0.55f);
  const float est_mass_kg = clampf((smmi * h_m * h_m * 1.95f) / std::max(0.42f, 1.0f - fat_f), 42.0f, 155.0f);
  return clampf(0.007184f * std::pow(est_mass_kg, 0.425f) * std::pow(h_m * 100.0f, 0.725f), 1.30f, 2.65f);
}

inline float compute_adh_target_from_water_load(double water_load_ml, bool sleeping) noexcept {
  // Verney osmoreceptor curve: 0 mL -> 0.48 (580 mOsm/kg); +90 mL -> ~0.045 (water diuresis).
  const double load_u = clampd(water_load_ml / 85.0, -4.0, 4.0);
  double adh = (load_u >= 0.0) ? (0.48 * std::exp(-2.55 * load_u))
                               : (0.48 + 0.52 * (1.0 - std::exp(1.35 * load_u)));
  if (sleeping) adh = std::min(1.0, adh + 0.12);
  return clampf(static_cast<float>(adh), 0.02f, 1.0f);
}

inline bs::physics::UrinaryPostureControl build_toilet_posture_control(
    const bs::BodyGenome& genome,
    const LivingCharacterState& ch,
    const ApartmentFixtureLayout& fixtures,
    const ToiletInteractionSession& toilet) noexcept {
  bs::physics::UrinaryPostureControl pc{};
  const bool is_male = (genome.sex == bs::BiologicalSex::Male);
  if (toilet.toilet_seat_down) {
    pc.kind = toilet.footstool_squat_assist
        ? bs::physics::UrinaryPostureKind::DeepFloorSquat
        : bs::physics::UrinaryPostureKind::SeatedToiletContact;
  } else if (toilet.footstool_squat_assist) {
    pc.kind = bs::physics::UrinaryPostureKind::ToiletRimPerchSquat;
  } else {
    pc.kind = is_male
        ? bs::physics::UrinaryPostureKind::StandingForwardAimed
        : bs::physics::UrinaryPostureKind::SeatedToiletHover;
  }
  pc.sex = genome.sex;
  pc.age_years = ch.age_years;
  pc.stature_m = ch.height_m;
  const float smmi = clampf(static_cast<float>(genome.metabolic.skeletal_muscle_mass_index), 4.5f, 14.5f);
  const float fat_f = clampf(static_cast<float>(genome.metabolic.body_fat_fraction), 0.08f, 0.50f);
  pc.body_fat_01 = fat_f;
  pc.body_mass_kg = clampf((smmi * ch.height_m * ch.height_m * 1.95f) / std::max(0.42f, 1.0f - fat_f), 42.0f, 155.0f);
  pc.toilet.bowl_center_xz_m = {toilet.bowl_center_world_m[0], toilet.bowl_center_world_m[2]};
  pc.toilet.floor_y_m = fixtures.floor_y_m;
  pc.toilet.seat_height_m = clampf(fixtures.toilet.surface_height_m, fixtures.floor_y_m + 0.28f, fixtures.floor_y_m + 0.60f);
  pc.toilet.rim_height_m = std::max(fixtures.floor_y_m + 0.25f, pc.toilet.seat_height_m - 0.015f);
  pc.toilet.bowl_water_y_m = clampf(fixtures.toilet_water_surface_y_m, fixtures.floor_y_m + 0.05f, pc.toilet.rim_height_m - 0.04f);
  return pc;
}

inline FixturePose sanitize_fixture_pose(const FixturePose& raw) noexcept {
  FixturePose p = raw;
  for (float& c : p.position_m) c = std::isfinite(c) ? clampf(c, -25.0f, 25.0f) : 0.0f;
  float len = std::sqrt(p.forward_dir[0] * p.forward_dir[0] + p.forward_dir[1] * p.forward_dir[1] +
                        p.forward_dir[2] * p.forward_dir[2]);
  if (!std::isfinite(len) || len < 1.0e-5f) {
    p.forward_dir = {0.0f, 0.0f, 1.0f};
  } else {
    p.forward_dir = {p.forward_dir[0] / len, p.forward_dir[1] / len, p.forward_dir[2] / len};
  }
  p.surface_height_m = clampf(p.surface_height_m, 0.0f, 3.0f);
  p.basin_radius_m = clampf(p.basin_radius_m, 0.04f, 1.50f);
  return p;
}

inline ApartmentFixtureLayout sanitize_fixture_layout(const ApartmentFixtureLayout& raw) noexcept {
  ApartmentFixtureLayout l = raw;
  l.kitchen_sink = sanitize_fixture_pose(l.kitchen_sink);
  l.dining_table = sanitize_fixture_pose(l.dining_table);
  l.toilet = sanitize_fixture_pose(l.toilet);
  l.bathroom_sink = sanitize_fixture_pose(l.bathroom_sink);
  l.shower_nozzle = sanitize_fixture_pose(l.shower_nozzle);
  l.bath_towel_hook = sanitize_fixture_pose(l.bath_towel_hook);
  l.bed = sanitize_fixture_pose(l.bed);
  l.yoga_mat = sanitize_fixture_pose(l.yoga_mat);
  l.floor_y_m = clampf(l.floor_y_m, -2.0f, 2.0f);
  l.toilet_water_surface_y_m = clampf(l.toilet_water_surface_y_m, l.floor_y_m + 0.05f, l.floor_y_m + 0.45f);
  return l;
}

inline float compute_urine_osmolarity_from_adh(float adh_01, float age_01) noexcept {
  const float max_conc = 1190.0f - 210.0f * clamp01(age_01);
  return clampf(65.0f + (max_conc - 65.0f) * std::pow(clamp01(adh_01), 1.06f), 55.0f, 1200.0f);
}

inline float compute_urine_production_rate_ml_min(float adh_01, float urine_osm_mosm, float age_01) noexcept {
  const float gfr_scale = clampf(1.0f - 0.35f * clamp01(age_01), 0.50f, 1.05f);
  const float basal_ml_min = (472.0f * gfr_scale) / std::max(70.0f, urine_osm_mosm);
  const float diuresis_drive = clamp01((0.40f - clamp01(adh_01)) / 0.38f);
  return clampf(basal_ml_min + 3.90f * gfr_scale * diuresis_drive, 0.35f, 8.50f);
}

}  // namespace

float compute_glass_spill_angle_deg(const GlassDrinkState& glass) noexcept {
  const float cap = clampf(glass.capacity_ml, 50.0f, 1000.0f);
  const float fill_01 = clamp01(clampf(glass.current_volume_ml, 0.0f, cap) / cap);
  // 10% rim headspace keeps a nominally full glass dry at upright 0 deg tilt.
  const float f_eff = 0.90f * fill_01;
  const float h_over_r = clampf(glass.glass_height_m / std::max(0.012f, glass.glass_radius_m), 0.5f, 8.0f);
  const float tan_theta = (f_eff >= 0.5f)
      ? (h_over_r * (1.0f - f_eff))
      : (h_over_r / (2.0f * std::sqrt(std::max(1.0e-4f, 2.0f * f_eff))));
  return clampf(std::atan(tan_theta) * kRadToDeg, 4.0f, 94.0f);
}

float compute_glass_pour_rate_ml_s(const GlassDrinkState& glass, float tilt_angle_deg) noexcept {
  if (glass.current_volume_ml <= 1.0e-6f || !std::isfinite(tilt_angle_deg)) return 0.0f;
  const float spill_deg = compute_glass_spill_angle_deg(glass);
  const float clamped_tilt = clampf(tilt_angle_deg, 0.0f, 135.0f);
  if (clamped_tilt <= spill_deg) return 0.0f;

  // Gravity-driven lip overflow (~35 mL/s for water at 22 deg excess tilt) modulated by viscosity.
  const float excess_rad = clampf((clamped_tilt - spill_deg) * kDegToRad, 0.0f, 1.45f);
  const float inviscid_rate_ml_s = 134.0f * std::pow(std::sin(excess_rad), 1.35f);
  const float mu = std::max(kWaterRefViscosityPaS,
                            std::isfinite(glass.liquid_viscosity_pa_s) ? glass.liquid_viscosity_pa_s
                                                                       : kWaterRefViscosityPaS);
  const float visc_ratio = mu / kWaterRefViscosityPaS;
  const float visc_atten = 1.0f / (1.0f + 0.42f * std::pow(std::max(0.0f, visc_ratio - 1.0f), 0.38f));
  return clampf(inviscid_rate_ml_s * visc_atten, 0.0f, 180.0f);
}

ApartmentLifeController::ApartmentLifeController(const ApartmentLifeConfig& config) { reset(config); }

void ApartmentLifeController::reset(const ApartmentLifeConfig& config) {
  genome_ = config.genome;
  const float age = clamp_adult_age_f(genome_.age_years);
  genome_.age_years = static_cast<double>(age);
  const float h_m = clampf(static_cast<float>(genome_.height_m), 1.35f, 2.25f);
  genome_.height_m = static_cast<double>(h_m);

  fixtures_ = sanitize_fixture_layout(config.fixtures);
  ambient_temp_c_ = clampf(config.ambient_temp_c, 5.0f, 45.0f);
  enable_pbf_splashes_ = config.enable_pbf_splashes;
  solver_threads_ = config.solver_threads;

  const bool is_male = (genome_.sex == bs::BiologicalSex::Male);
  const float age_01 = clamp01((age - 23.0f) / 62.0f);
  const float h_ratio = h_m / (is_male ? 1.78f : 1.74f);
  const float bsa_m2 = compute_adult_bsa_m2(genome_);

  character_ = LivingCharacterState{};
  character_.age_years = age;
  character_.height_m = h_m;
  character_.sex = genome_.sex;
  character_.body_surface_area_m2 = bsa_m2;

  // Hydration, renal ADH osmoregulation, and urinary bladder baseline.
  character_.hydration_01 = clamp01(config.initial_hydration_01);
  water_load_ml_d_ = static_cast<double>(character_.hydration_01 - 0.60f) * 1100.0;
  character_.adh_level_01 = compute_adh_target_from_water_load(water_load_ml_d_, false);
  character_.urine_osmolarity_mosm = compute_urine_osmolarity_from_adh(character_.adh_level_01, age_01);
  character_.urine_production_rate_ml_min =
      compute_urine_production_rate_ml_min(character_.adh_level_01, character_.urine_osmolarity_mosm, age_01);

  const float base_blad_cap = is_male ? 490.0f : 445.0f;
  character_.bladder_capacity_ml =
      clampf(base_blad_cap * (0.88f + 0.12f * h_ratio) * (1.0f - 0.16f * age_01), 320.0f, 560.0f);
  bladder_vol_ml_d_ = clampd(static_cast<double>(config.initial_bladder_volume_ml),
                             0.0, static_cast<double>(character_.bladder_capacity_ml) * 1.10);
  character_.bladder_volume_ml = static_cast<float>(bladder_vol_ml_d_);

  // Gastrointestinal and colonic/rectal baseline coupled to gi_physiology.
  character_.bristol_scale_1to7 = clampf(config.initial_bristol_scale_1to7, 1.0f, 7.0f);
  character_.diarrhea_severity_01 = clamp01(config.initial_diarrhea_severity_01);
  character_.rectal_capacity_ml = clampf(250.0f * (0.90f + 0.10f * h_ratio), 200.0f, 320.0f);
  rectal_stool_ml_d_ = clampd(static_cast<double>(config.initial_rectal_stool_ml),
                              0.0, static_cast<double>(character_.rectal_capacity_ml) * 1.40);
  character_.rectal_stool_volume_ml = static_cast<float>(rectal_stool_ml_d_);
  refresh_gi_physiology();
  character_.gastric_resting_fluid_ml = gi_state_.gastric_resting_volume_ml;
  character_.gastric_capacity_ml = gi_state_.gastric_max_capacity_ml;
  character_.stomach_fluid_ml = character_.gastric_resting_fluid_ml;

  // Skin surface film, sebum, and bath towel bridges.
  skin_ = SkinSurfaceBridgeState{};
  skin_.skin_max_water_ml = clampf(bsa_m2 * 52.0f, 65.0f, 130.0f);
  skin_.hair_max_water_ml = 110.0f;
  skin_.skin_sebum_ug_cm2 = clampf(config.initial_skin_sebum_ug_cm2, 5.0f, 350.0f);
  skin_.baseline_sebum_ug_cm2 = skin_.skin_sebum_ug_cm2;
  skin_water_ml_d_ = 0.0;
  hair_water_ml_d_ = 0.0;
  reset_bath_towel();
  sync_skin_to_character();

  // Oral saliva and handheld drinking glass defaults.
  oral_saliva_ = OralSalivaBridgeState{};
  oral_bolus_ml_d_ = 0.0;
  glass_ = GlassDrinkState{};
  fill_glass(300.0f, bs::BioFluidKind::Water, -1.0f, 16.0f, 0.0f);

  // Autonomic & posture defaults.
  character_.fatigue_01 = clamp01(config.initial_fatigue_01);
  character_.world_position_m = {0.0f, fixtures_.floor_y_m, 0.0f};
  character_.gravity_dir = {0.0f, -1.0f, 0.0f};

  // Toilet bowl & interaction session defaults.
  toilet_ = ToiletInteractionSession{};
  toilet_.bowl_center_world_m = {
      fixtures_.toilet.position_m[0], fixtures_.toilet_water_surface_y_m, fixtures_.toilet.position_m[2]};
  toilet_.pelvis_world_pos_m = {
      fixtures_.toilet.position_m[0], fixtures_.toilet.surface_height_m, fixtures_.toilet.position_m[2]};
  bowl_clean_water_ml_d_ = static_cast<double>(toilet_.bowl.clean_water_baseline_ml);
  bowl_urine_ml_d_ = 0.0;
  bowl_stool_ml_d_ = 0.0;
  bowl_solid_g_d_ = 0.0;
  urinary_bout_initialized_ = false;
  urine_bout_start_bladder_ml_d_ = bladder_vol_ml_d_;
  urine_bout_prev_voided_ml_d_ = 0.0;
  urine_prev_splash_count_ = 0u;
  stool_session_start_rectal_ml_d_ = rectal_stool_ml_d_;
  stool_session_start_bowl_ml_d_ = 0.0;
  pellet_extrusion_accum_ml_d_ = 0.0;
  splash_rng_seq_ = 0u;

  // Lightweight apartment BioFluidSolver for bowl/spill splash droplets.
  bs::physics::BioFluidSolverConfig scfg{};
  scfg.floor_y_m = fixtures_.floor_y_m;
  scfg.pbf_iterations = 2u;
  scfg.enable_overhang_dripping = false;
  scfg.enable_filaments = false;
  scfg.max_particles = 4096u;
  fluid_solver_ = bs::physics::BioFluidSolver(scfg);
  fluid_solver_.set_thread_count(solver_threads_);

  const bs::BioFluidStateMod mod = export_biofluid_state_mod();
  fluid_solver_.register_rheology(material_to_solver_rheology(
      kWaterSpeciesId, bs::evaluate_biofluid_material(bs::BioFluidKind::Water, mod)));
  fluid_solver_.register_rheology(material_to_solver_rheology(
      bs::physics::kUrinarySpeciesId, bs::evaluate_biofluid_material(bs::BioFluidKind::Urine, mod)));
  fluid_solver_.register_rheology(material_to_solver_rheology(
      kFecalSpeciesId, bs::evaluate_biofluid_material(bs::BioFluidKind::FecalSlurryDiarrhea, mod)));

  bs::physics::UrodynamicConfig ucfg = is_male
      ? bs::physics::make_healthy_male_urodynamic_config(
            age, clampf(character_.bladder_volume_ml, 50.0f, 600.0f), bs::physics::VoidingPosture::Seated)
      : bs::physics::make_healthy_female_urodynamic_config(
            age, clampf(character_.bladder_volume_ml, 50.0f, 600.0f), bs::physics::VoidingPosture::Seated);
  ucfg.urine_osmolarity_mosm_kg = character_.urine_osmolarity_mosm;
  ucfg.floor_y_m = fixtures_.toilet_water_surface_y_m;
  ucfg.thread_count = solver_threads_;
  urinary_engine_.reset(ucfg);

  refresh_urges_and_optics();
  update_bowl_water_optics();
}

void ApartmentLifeController::set_fixture_layout(const ApartmentFixtureLayout& layout) noexcept {
  fixtures_ = sanitize_fixture_layout(layout);
  toilet_.bowl_center_world_m = {
      fixtures_.toilet.position_m[0], fixtures_.toilet_water_surface_y_m, fixtures_.toilet.position_m[2]};
  if (toilet_.seated_on_toilet) {
    const float seat_y = fixtures_.toilet.surface_height_m - (toilet_.footstool_squat_assist ? 0.018f : 0.0f);
    toilet_.pelvis_world_pos_m = {fixtures_.toilet.position_m[0], seat_y, fixtures_.toilet.position_m[2]};
    toilet_.pelvic_alignment_error_m = 0.0f;
  }
}

void ApartmentLifeController::fill_glass(
    float volume_ml,
    bs::BioFluidKind kind,
    float custom_viscosity_pa_s,
    float liquid_temp_c,
    float caloric_kcal_ml) noexcept {
  const float cap = clampf(glass_.capacity_ml, 50.0f, 1000.0f);
  const float vol = clampf(volume_ml, 0.0f, cap);
  const bs::BioFluidMaterialProps mat = bs::evaluate_biofluid_material(kind, export_biofluid_state_mod());

  finish_oral_swallow();
  glass_.capacity_ml = cap;
  glass_.liquid_kind = kind;
  glass_.liquid_density_kg_m3 = mat.density_kg_m3;
  glass_.liquid_viscosity_pa_s = (custom_viscosity_pa_s > 0.0f && std::isfinite(custom_viscosity_pa_s))
      ? clampf(custom_viscosity_pa_s, 0.0005f, 50.0f)
      : std::max(0.0005f, mat.zero_shear_viscosity_pa_s);
  glass_.liquid_temp_c = clampf(liquid_temp_c, 0.0f, 75.0f);
  glass_.liquid_caloric_kcal_ml = clampf(caloric_kcal_ml, 0.0f, 3.0f);
  glass_.tilt_angle_deg = 0.0f;

  glass_vol_ml_d_ = static_cast<double>(vol);
  glass_.current_volume_ml = vol;
  glass_.initial_volume_ml = glass_vol_ml_d_;
  glass_.total_poured_ml = 0.0;
  glass_.total_swallowed_ml = 0.0;
  glass_.total_spilled_ml = 0.0;
  glass_.current_pour_rate_ml_s = 0.0f;
  glass_.last_swallow_bolus_ml = 0.0f;
  glass_.conservation_error_ml = 0.0;
  glass_.current_spill_angle_deg = compute_glass_spill_angle_deg(glass_);
}

void ApartmentLifeController::step_drinking(float dt_s, float tilt_angle_deg, bool lips_sealed_on_rim) {
  if (!(dt_s > 0.0f) || !std::isfinite(dt_s)) return;
  const float total_dt = clampf(dt_s, 1.0e-4f, 30.0f);
  const float tilt = clampf(tilt_angle_deg, 0.0f, 135.0f);
  glass_.tilt_angle_deg = tilt;
  glass_.lips_sealed_on_rim = lips_sealed_on_rim;
  character_.activity = ActivityMode::Drinking;
  character_.gravity_dir = {0.0f, -1.0f, 0.0f};

  // Natural adult swallow pulse target (~18..25 mL/swallow; smaller careful sips for viscous or hot liquids).
  const float visc_decade = clamp01(std::log10(std::max(1.0f, glass_.liquid_viscosity_pa_s / kWaterRefViscosityPaS)) / 3.0f);
  const float hot_sip_atten = clamp01((glass_.liquid_temp_c - 48.0f) / 24.0f);
  const float target_bolus_ml = clampf(21.5f - 2.5f * visc_decade - 4.5f * hot_sip_atten, 15.0f, 25.0f);
  const float swallow_pause_s = 0.42f + 0.16f * visc_decade + 0.24f * hot_sip_atten;
  oral_saliva_.swallow_bolus_target_ml = target_bolus_ml;

  // Gustatory & thermal oral-salivary stimulation during active drinking.
  const float gustatory_drive = 0.28f + 0.42f * clamp01(glass_.liquid_caloric_kcal_ml) + 0.18f * visc_decade;
  const float target_saliva_flow = clampf(
      (0.45f + 1.10f * gustatory_drive) * (0.50f + 0.50f * character_.hydration_01), 0.25f, 2.40f);
  oral_saliva_.saliva_flow_ml_min +=
      (target_saliva_flow - oral_saliva_.saliva_flow_ml_min) * (1.0f - std::exp(-total_dt / 4.0f));

  const uint32_t substeps = std::max(1u, static_cast<uint32_t>(std::ceil(total_dt / 0.025f)));
  const float sub_dt = total_dt / static_cast<float>(substeps);

  for (uint32_t s = 0u; s < substeps; ++s) {
    glass_.current_volume_ml = static_cast<float>(glass_vol_ml_d_);
    glass_.current_spill_angle_deg = compute_glass_spill_angle_deg(glass_);
    const float pour_rate = compute_glass_pour_rate_ml_s(glass_, tilt);
    glass_.current_pour_rate_ml_s = pour_rate;
    oral_saliva_.swallow_cooldown_s = std::max(0.0f, oral_saliva_.swallow_cooldown_s - sub_dt);
    oral_saliva_.saliva_volume_ml = clampf(
        oral_saliva_.saliva_volume_ml + (oral_saliva_.saliva_flow_ml_min / 60.0f) * sub_dt, 0.35f, 2.40f);

    const double dv_ml = std::min(glass_vol_ml_d_, static_cast<double>(pour_rate) * static_cast<double>(sub_dt));
    if (dv_ml > 0.0) {
      glass_vol_ml_d_ = std::max(0.0, glass_vol_ml_d_ - dv_ml);
      glass_.total_poured_ml += dv_ml;
      if (lips_sealed_on_rim) {
        oral_bolus_ml_d_ += dv_ml;
        oral_saliva_.oral_hydration_01 = clamp01(oral_saliva_.oral_hydration_01 + 0.005f * static_cast<float>(dv_ml));
      } else {
        glass_.total_spilled_ml += dv_ml;
        if (enable_pbf_splashes_ && dv_ml >= 0.05) {
          const uint64_t seq = ++splash_rng_seq_;
          const float ang = static_cast<float>(seq) * 2.3999632297f;
          const float spread = 0.012f * deterministic_hash01(seq + 5u);
          const std::array<float, 3> spill_pos{
              character_.world_position_m[0] + 0.18f + std::cos(ang) * spread,
              fixtures_.floor_y_m + 0.95f,
              character_.world_position_m[2] + 0.22f + std::sin(ang) * spread};
          fluid_solver_.add_particle(
              spill_pos, {0.08f + 0.06f * std::cos(ang), -0.45f, 0.12f + 0.06f * std::sin(ang)},
              static_cast<float>(dv_ml * kMlToM3), kWaterSpeciesId);
        }
      }
    }

    const bool ready = (oral_saliva_.swallow_cooldown_s <= 0.0f);
    if (ready && oral_bolus_ml_d_ >= static_cast<double>(target_bolus_ml)) {
      const double swallow_ml = std::min(oral_bolus_ml_d_, 25.0);
      oral_bolus_ml_d_ = std::max(0.0, oral_bolus_ml_d_ - swallow_ml);
      glass_.total_swallowed_ml += swallow_ml;
      character_.stomach_fluid_ml += static_cast<float>(swallow_ml);
      glass_.last_swallow_bolus_ml = static_cast<float>(swallow_ml);
      ++oral_saliva_.swallow_count;
      oral_saliva_.swallow_cooldown_s = swallow_pause_s;
      oral_saliva_.saliva_volume_ml = clampf(oral_saliva_.saliva_volume_ml * 0.76f, 0.45f, 2.20f);
      // Mild thermal & vagal deglutition reflex from swallowing cool or warm beverages.
      const float temp_delta = clampf((glass_.liquid_temp_c - 34.0f) / 30.0f, -0.8f, 1.0f);
      skin_.skin_temp_c = clampf(skin_.skin_temp_c + 0.014f * temp_delta * static_cast<float>(swallow_ml / 20.0), 28.0f, 38.5f);
      character_.vagal_tone_01 = clamp01(character_.vagal_tone_01 + 0.004f);
    } else if (ready && pour_rate <= 1.0e-4f && oral_bolus_ml_d_ > 1.0e-6) {
      const double swallow_ml = oral_bolus_ml_d_;
      oral_bolus_ml_d_ = 0.0;
      glass_.total_swallowed_ml += swallow_ml;
      character_.stomach_fluid_ml += static_cast<float>(swallow_ml);
      glass_.last_swallow_bolus_ml = static_cast<float>(swallow_ml);
      ++oral_saliva_.swallow_count;
      oral_saliva_.swallow_cooldown_s = 0.30f;
      oral_saliva_.saliva_volume_ml = clampf(oral_saliva_.saliva_volume_ml * 0.82f, 0.45f, 2.20f);
    }

    character_.sim_time_s += static_cast<double>(sub_dt);
    if (enable_pbf_splashes_ && !fluid_solver_.particles().empty()) fluid_solver_.step(sub_dt);
  }

  glass_.current_volume_ml = static_cast<float>(glass_vol_ml_d_);
  glass_.current_spill_angle_deg = compute_glass_spill_angle_deg(glass_);
  oral_saliva_.oral_bolus_ml = static_cast<float>(oral_bolus_ml_d_);
  const double accounted = glass_vol_ml_d_ + oral_bolus_ml_d_ + glass_.total_swallowed_ml + glass_.total_spilled_ml;
  glass_.conservation_error_ml = std::fabs(accounted - glass_.initial_volume_ml);
  sync_skin_to_character();
  refresh_gi_physiology();
  refresh_urges_and_optics();
}

void ApartmentLifeController::finish_oral_swallow() noexcept {
  if (oral_bolus_ml_d_ > 0.0) {
    const double swallow_ml = oral_bolus_ml_d_;
    oral_bolus_ml_d_ = 0.0;
    glass_.total_swallowed_ml += swallow_ml;
    character_.stomach_fluid_ml += static_cast<float>(swallow_ml);
    glass_.last_swallow_bolus_ml = static_cast<float>(swallow_ml);
    ++oral_saliva_.swallow_count;
  }
  oral_saliva_.oral_bolus_ml = 0.0f;
  oral_saliva_.swallow_cooldown_s = 0.0f;
  glass_.current_volume_ml = static_cast<float>(glass_vol_ml_d_);
  const double accounted = glass_vol_ml_d_ + oral_bolus_ml_d_ + glass_.total_swallowed_ml + glass_.total_spilled_ml;
  glass_.conservation_error_ml = std::fabs(accounted - glass_.initial_volume_ml);
}

float ApartmentLifeController::drink_target_volume_ml(float target_ml, float dt_s) {
  const double want_ml = clampd(static_cast<double>(target_ml), 0.0, glass_vol_ml_d_);
  if (want_ml <= 1.0e-9) {
    finish_oral_swallow();
    return 0.0f;
  }

  const float step_dt = clampf(dt_s, 0.005f, 0.05f);
  const double start_total = glass_.total_swallowed_ml + oral_bolus_ml_d_;
  const double target_rem = std::max(0.0, glass_vol_ml_d_ - want_ml);

  for (int iter = 0; iter < 4000 && glass_vol_ml_d_ > target_rem + 1.0e-9; ++iter) {
    glass_.current_volume_ml = static_cast<float>(glass_vol_ml_d_);
    const float drink_tilt = clampf(compute_glass_spill_angle_deg(glass_) + 22.0f, 10.0f, 118.0f);
    const float rate = compute_glass_pour_rate_ml_s(glass_, drink_tilt);
    if (rate <= 1.0e-5f) break;

    const double rem = glass_vol_ml_d_ - target_rem;
    float eff_dt = step_dt;
    if (static_cast<double>(rate) * static_cast<double>(step_dt) > rem) {
      eff_dt = std::max(1.0e-5f, static_cast<float>(rem / static_cast<double>(rate)));
    }
    step_drinking(eff_dt, drink_tilt, true);

    if (glass_vol_ml_d_ > target_rem && (glass_vol_ml_d_ - target_rem) < 0.02) {
      const double tiny = glass_vol_ml_d_ - target_rem;
      glass_vol_ml_d_ -= tiny;
      glass_.total_poured_ml += tiny;
      oral_bolus_ml_d_ += tiny;
      break;
    }
  }

  glass_.tilt_angle_deg = 0.0f;
  glass_.current_pour_rate_ml_s = 0.0f;
  finish_oral_swallow();
  refresh_gi_physiology();
  refresh_urges_and_optics();
  return static_cast<float>(glass_.total_swallowed_ml - start_total);
}

void ApartmentLifeController::perform_eat_food(const MealSpec& meal) {
  const float solid_g = clampf(meal.solid_mass_g, 0.0f, 1500.0f);
  const float fluid_ml = clampf(meal.fluid_volume_ml, 0.0f, 1000.0f);
  const float fat_f = clamp01(meal.fat_fraction_01);
  const float fiber_f = clamp01(meal.fiber_fraction_01);
  const float irritant = clamp01(meal.osmotic_irritant_01);

  const float prev_mass = std::max(0.0f, character_.stomach_food_g);
  const float new_mass = clampf(prev_mass + solid_g, 0.0f, 1500.0f);
  character_.meal_fat_fraction_01 =
      (new_mass > 1.0f) ? ((prev_mass * character_.meal_fat_fraction_01 + solid_g * fat_f) / new_mass) : fat_f;
  character_.stomach_food_g = new_mass;
  character_.stomach_fluid_ml =
      clampf(character_.stomach_fluid_ml + fluid_ml, character_.gastric_resting_fluid_ml, character_.gastric_capacity_ml);
  character_.prandial_state_01 = clamp01((new_mass + fluid_ml * 0.5f) / 480.0f);
  character_.time_since_meal_min = 0.0f;
  character_.activity = ActivityMode::Eating;
  character_.vagal_tone_01 = clamp01(character_.vagal_tone_01 + 0.10f);

  if (irritant > 0.05f) {
    character_.diarrhea_severity_01 = clamp01(std::max(character_.diarrhea_severity_01, irritant * 0.85f));
  } else if (fiber_f > 0.15f) {
    character_.bristol_scale_1to7 = lerpf(character_.bristol_scale_1to7, 4.0f, 0.18f * fiber_f);
  }

  oral_saliva_.saliva_flow_ml_min = clampf(0.45f + 1.85f * character_.prandial_state_01, 0.25f, 3.2f);
  oral_saliva_.saliva_volume_ml = clampf(1.0f + 0.9f * character_.prandial_state_01, 0.5f, 2.5f);
  refresh_gi_physiology();
  refresh_urges_and_optics();
}

void ApartmentLifeController::set_bowel_state(
    float rectal_stool_volume_ml, float bristol_scale_1to7, float diarrhea_severity_01) {
  rectal_stool_ml_d_ = clampd(static_cast<double>(rectal_stool_volume_ml),
                              0.0, static_cast<double>(character_.rectal_capacity_ml) * 2.0);
  character_.rectal_stool_volume_ml = static_cast<float>(rectal_stool_ml_d_);
  character_.bristol_scale_1to7 = clampf(bristol_scale_1to7, 1.0f, 7.0f);
  character_.diarrhea_severity_01 = (diarrhea_severity_01 >= 0.0f)
      ? clamp01(diarrhea_severity_01)
      : clamp01((character_.bristol_scale_1to7 - 4.0f) / 3.0f);

  stool_session_start_rectal_ml_d_ = rectal_stool_ml_d_;
  stool_session_start_bowl_ml_d_ = bowl_stool_ml_d_;
  pellet_extrusion_accum_ml_d_ = 0.0;
  toilet_.session_stool_evacuated_ml = 0.0f;
  toilet_.session_stool_evacuated_g = 0.0f;
  toilet_.stool_peak_flow_ml_s = 0.0f;
  toilet_.stool_flow_rate_ml_s = 0.0f;
  toilet_.pellets_evacuated_count = 0u;
  toilet_.stool_conservation_error_ml = 0.0;
  refresh_gi_physiology();
  refresh_urges_and_optics();
}

void ApartmentLifeController::set_bladder_state(float bladder_volume_ml, float urine_osmolarity_mosm) noexcept {
  bladder_vol_ml_d_ = clampd(static_cast<double>(bladder_volume_ml),
                             0.0, static_cast<double>(character_.bladder_capacity_ml) * 1.20);
  character_.bladder_volume_ml = static_cast<float>(bladder_vol_ml_d_);
  if (urine_osmolarity_mosm > 0.0f && std::isfinite(urine_osmolarity_mosm)) {
    character_.urine_osmolarity_mosm = clampf(urine_osmolarity_mosm, 55.0f, 1200.0f);
  }
  urinary_bout_initialized_ = false;
  urine_bout_start_bladder_ml_d_ = bladder_vol_ml_d_;
  urine_bout_prev_voided_ml_d_ = 0.0;
  toilet_.urinary_voiding_active = false;
  toilet_.urinary_voiding_complete = false;
  toilet_.session_urine_voided_ml = 0.0f;
  toilet_.urine_flow_rate_ml_s = 0.0f;
  toilet_.urine_peak_flow_ml_s = 0.0f;
  toilet_.urine_conservation_error_ml = 0.0;
  refresh_urges_and_optics();
}

void ApartmentLifeController::advance_metabolic_time_minutes(float minutes) {
  if (!(minutes > 0.0f) || !std::isfinite(minutes)) return;
  const float total_min = clampf(minutes, 1.0e-4f, 1440.0f);
  const float age_01 = clamp01((character_.age_years - 23.0f) / 62.0f);
  const bool sleeping = (character_.activity == ActivityMode::Sleeping);

  const uint32_t substeps = std::max(1u, static_cast<uint32_t>(std::ceil(total_min / 0.25f)));
  const double sub_min = static_cast<double>(total_min) / static_cast<double>(substeps);

  for (uint32_t i = 0u; i < substeps; ++i) {
    // 1. Exponential gastric emptying (t1/2 ~ 15 min for plain water; slowed by solid meal/fat).
    const double excess_fluid = std::max(
        0.0, static_cast<double>(character_.stomach_fluid_ml - character_.gastric_resting_fluid_ml));
    const double solid_delay = 1.0 + 0.0022 * static_cast<double>(character_.stomach_food_g) +
        0.60 * static_cast<double>(character_.meal_fat_fraction_01 * clamp01(character_.stomach_food_g / 150.0f));
    const double temp_delay = (glass_.liquid_temp_c < 8.0f || glass_.liquid_temp_c > 52.0f) ? 1.12 : 1.0;
    const double t50_water = 15.0 * solid_delay * temp_delay * (1.0 + 0.55 * static_cast<double>(glass_.liquid_caloric_kcal_ml));
    const double dv_emp = excess_fluid * (1.0 - std::exp((-kLn2 * sub_min) / t50_water));
    character_.stomach_fluid_ml = static_cast<float>(std::max(
        static_cast<double>(character_.gastric_resting_fluid_ml), static_cast<double>(character_.stomach_fluid_ml) - dv_emp));
    character_.small_intestine_water_ml += static_cast<float>(dv_emp);

    // 2. Solid meal digestion -> small intestine chyme -> colonic/rectal stool accumulation.
    if (character_.stomach_food_g > 0.01f) {
      const double t50_solid = std::max(45.0, static_cast<double>(gi_state_.gastric_emptying_t50_min));
      const double dm_emp = static_cast<double>(character_.stomach_food_g) * (1.0 - std::exp((-kLn2 * sub_min) / t50_solid));
      character_.stomach_food_g = static_cast<float>(std::max(0.0, static_cast<double>(character_.stomach_food_g) - dm_emp));
      character_.small_intestine_chyme_ml = clampf(character_.small_intestine_chyme_ml + static_cast<float>(dm_emp * 1.15), 60.0f, 950.0f);
    }

    const double transit_tau = std::max(90.0, static_cast<double>(gi_state_.colonic_transit_hr) * 12.0);
    const double d_chyme = std::max(0.0, static_cast<double>(character_.small_intestine_chyme_ml - 140.0f)) *
                           (1.0 - std::exp(-sub_min / transit_tau));
    character_.small_intestine_chyme_ml = static_cast<float>(
        std::max(100.0, static_cast<double>(character_.small_intestine_chyme_ml) - d_chyme));
    const double stool_gain = d_chyme * (0.28 + 0.42 * static_cast<double>(gi_state_.luminal_water_fraction_01)) +
                              (static_cast<double>(gi_state_.stool_water_output_ml_day) / 1440.0) * sub_min;
    rectal_stool_ml_d_ = clampd(rectal_stool_ml_d_ + stool_gain, 0.0, static_cast<double>(character_.rectal_capacity_ml) * 1.85);
    character_.rectal_stool_volume_ml = static_cast<float>(rectal_stool_ml_d_);

    // 3. Rapid intestinal water absorption (t1/2 ~ 5.5 min) -> systemic hydration & ADH osmoregulation.
    const double dv_abs = static_cast<double>(character_.small_intestine_water_ml) * (1.0 - std::exp((-kLn2 * sub_min) / 5.5));
    character_.small_intestine_water_ml = static_cast<float>(
        std::max(0.0, static_cast<double>(character_.small_intestine_water_ml) - dv_abs));

    const double loss_ml = (0.35 + static_cast<double>(character_.sweat_rate_ml_min) +
        ((character_.diarrhea_severity_01 > 0.05f) ? 1.25 * std::pow(static_cast<double>(character_.diarrhea_severity_01), 1.4) : 0.0)) *
        sub_min;

    const float adh_target = compute_adh_target_from_water_load(water_load_ml_d_, sleeping);
    character_.adh_level_01 = clampf(
        character_.adh_level_01 + (adh_target - character_.adh_level_01) * static_cast<float>(1.0 - std::exp(-sub_min / 7.0)),
        0.02f, 1.0f);
    character_.urine_osmolarity_mosm = compute_urine_osmolarity_from_adh(character_.adh_level_01, age_01);
    character_.urine_production_rate_ml_min =
        compute_urine_production_rate_ml_min(character_.adh_level_01, character_.urine_osmolarity_mosm, age_01);

    bladder_vol_ml_d_ = clampd(bladder_vol_ml_d_ + static_cast<double>(character_.urine_production_rate_ml_min) * sub_min,
                               0.0, static_cast<double>(character_.bladder_capacity_ml) * 1.15);
    character_.bladder_volume_ml = static_cast<float>(bladder_vol_ml_d_);

    const double free_water_cleared =
        0.52 * std::max(0.0, static_cast<double>(character_.urine_production_rate_ml_min) - 0.82) * sub_min;
    water_load_ml_d_ = clampd(water_load_ml_d_ + dv_abs - loss_ml - free_water_cleared, -1200.0, 1200.0);
    character_.hydration_01 = clamp01(0.60f + static_cast<float>(water_load_ml_d_ / 1100.0));

    // Gradual cutaneous sebum replenishment back toward adult baseline.
    if (skin_.skin_sebum_ug_cm2 < skin_.baseline_sebum_ug_cm2) {
      skin_.skin_sebum_ug_cm2 = std::min(
          skin_.baseline_sebum_ug_cm2, skin_.skin_sebum_ug_cm2 + 0.16f * (1.0f - 0.40f * age_01) * static_cast<float>(sub_min));
    }

    character_.time_since_meal_min = std::min(480.0f, character_.time_since_meal_min + static_cast<float>(sub_min));
    character_.prandial_state_01 = clamp01(
        (character_.stomach_food_g + std::max(0.0f, character_.stomach_fluid_ml - character_.gastric_resting_fluid_ml) * 0.35f) / 420.0f);
    character_.metabolic_time_min += sub_min;
    character_.sim_time_s += sub_min * 60.0;
  }

  const float saliva_sleep_scale = sleeping ? 0.42f : 1.0f;
  const float oral_target = clamp01(character_.hydration_01 + (sleeping ? -0.06f : 0.12f));
  oral_saliva_.oral_hydration_01 = clamp01(lerpf(oral_saliva_.oral_hydration_01, oral_target, 0.35f));
  oral_saliva_.saliva_flow_ml_min = clampf(
      (0.36f + 1.60f * character_.prandial_state_01) * saliva_sleep_scale * (0.45f + 0.55f * character_.hydration_01),
      0.10f, 3.20f);
  oral_saliva_.saliva_volume_ml = clampf(
      lerpf(oral_saliva_.saliva_volume_ml, 0.65f + 0.55f * oral_saliva_.oral_hydration_01, 0.25f), 0.35f, 2.50f);

  if (!toilet_.urinary_voiding_active) {
    urinary_bout_initialized_ = false;
    urine_bout_start_bladder_ml_d_ = bladder_vol_ml_d_;
    urine_bout_prev_voided_ml_d_ = 0.0;
  }

  sync_skin_to_character();
  refresh_gi_physiology();
  refresh_urges_and_optics();
}

void ApartmentLifeController::sit_on_toilet(
    bool lower_garment, bool open_lid, bool seat_down, bool footstool_squat) noexcept {
  toilet_.seated_on_toilet = true;
  toilet_.garment_lowered = lower_garment;
  toilet_.toilet_lid_open = open_lid;
  toilet_.toilet_seat_down = seat_down;
  toilet_.footstool_squat_assist = footstool_squat;

  toilet_.bowl_center_world_m = {
      fixtures_.toilet.position_m[0], fixtures_.toilet_water_surface_y_m, fixtures_.toilet.position_m[2]};
  const float pelvis_y = seat_down
      ? (fixtures_.toilet.surface_height_m - (footstool_squat ? 0.018f : 0.0f))
      : (fixtures_.toilet.surface_height_m + (footstool_squat ? 0.025f : 0.055f));
  toilet_.pelvis_world_pos_m = {fixtures_.toilet.position_m[0], pelvis_y, fixtures_.toilet.position_m[2]};
  const float dx = toilet_.pelvis_world_pos_m[0] - toilet_.bowl_center_world_m[0];
  const float dz = toilet_.pelvis_world_pos_m[2] - toilet_.bowl_center_world_m[2];
  toilet_.pelvic_alignment_error_m = std::sqrt(dx * dx + dz * dz);

  toilet_.strain_effort_01 = 0.0f;
  toilet_.p_abd_cmh2o = 0.0f;
  toilet_.relax_urinary_sphincter = false;
  toilet_.relax_anal_sphincter = false;
  toilet_.puborectalis_relaxation_01 = footstool_squat ? 0.36f : (seat_down ? 0.18f : 0.24f);
  toilet_.anorectal_angle_deg = 92.0f + 44.0f * toilet_.puborectalis_relaxation_01;

  urinary_bout_initialized_ = false;
  urine_bout_start_bladder_ml_d_ = bladder_vol_ml_d_;
  urine_bout_prev_voided_ml_d_ = 0.0;
  urine_prev_splash_count_ = 0u;
  toilet_.urinary_voiding_active = false;
  toilet_.urinary_voiding_complete = false;
  toilet_.urine_flow_rate_ml_s = 0.0f;
  toilet_.urine_peak_flow_ml_s = 0.0f;
  toilet_.session_urine_voided_ml = 0.0f;
  toilet_.urine_conservation_error_ml = 0.0;

  stool_session_start_rectal_ml_d_ = rectal_stool_ml_d_;
  stool_session_start_bowl_ml_d_ = bowl_stool_ml_d_;
  pellet_extrusion_accum_ml_d_ = 0.0;
  toilet_.bowel_evacuation_active = false;
  toilet_.stool_flow_rate_ml_s = 0.0f;
  toilet_.stool_peak_flow_ml_s = 0.0f;
  toilet_.session_stool_evacuated_ml = 0.0f;
  toilet_.session_stool_evacuated_g = 0.0f;
  toilet_.pellets_evacuated_count = 0u;
  toilet_.stool_conservation_error_ml = 0.0;

  character_.activity = ActivityMode::ToiletSeated;
  character_.world_position_m = toilet_.pelvis_world_pos_m;
  character_.gravity_dir = {0.0f, -1.0f, 0.0f};
}

void ApartmentLifeController::stand_up_from_toilet() noexcept {
  toilet_.seated_on_toilet = false;
  toilet_.garment_lowered = false;
  toilet_.strain_effort_01 = 0.0f;
  toilet_.relax_urinary_sphincter = false;
  toilet_.relax_anal_sphincter = false;
  toilet_.p_abd_cmh2o = 0.0f;
  toilet_.puborectalis_relaxation_01 = 0.0f;
  toilet_.anorectal_angle_deg = 92.0f;
  toilet_.urinary_voiding_active = false;
  toilet_.bowel_evacuation_active = false;
  toilet_.urine_flow_rate_ml_s = 0.0f;
  toilet_.stool_flow_rate_ml_s = 0.0f;
  urinary_engine_.stop_voiding();
  urinary_bout_initialized_ = false;
  character_.activity = ActivityMode::IdleStanding;
  character_.heart_rate_bpm = 66.0f;
}

void ApartmentLifeController::init_urinary_voiding_bout() {
  const bool is_male = (genome_.sex == bs::BiologicalSex::Male);
  const float start_ml = clampf(static_cast<float>(bladder_vol_ml_d_), 50.0f, 600.0f);
  const bs::physics::UrinaryPostureControl posture_ctrl =
      build_toilet_posture_control(genome_, character_, fixtures_, toilet_);
  const bs::physics::VoidingPosture vp = bs::physics::urinary_posture_to_voiding_posture(posture_ctrl.kind);
  bs::physics::UrodynamicConfig ucfg = is_male
      ? bs::physics::make_healthy_male_urodynamic_config(character_.age_years, start_ml, vp)
      : bs::physics::make_healthy_female_urodynamic_config(character_.age_years, start_ml, vp);

  ucfg.bladder_capacity_ml = std::max(character_.bladder_capacity_ml, start_ml);
  ucfg.urine_osmolarity_mosm_kg = clampf(character_.urine_osmolarity_mosm, 80.0f, 1200.0f);
  ucfg.abdominal_valsalva_cmh2o = clampf(toilet_.p_abd_cmh2o, 0.0f, 60.0f);
  ucfg.floor_y_m = fixtures_.toilet_water_surface_y_m;
  ucfg.use_posture_biomechanics = true;
  ucfg.preserve_custom_meatus_pose = true;
  ucfg.posture_control = posture_ctrl;
  const float meatus_y = toilet_.pelvis_world_pos_m[1] + (toilet_.toilet_seat_down ? 0.01f : 0.03f);
  ucfg.meatus_position_m = {toilet_.bowl_center_world_m[0], meatus_y, toilet_.bowl_center_world_m[2] - 0.02f};
  ucfg.meatus_direction = toilet_.footstool_squat_assist
      ? std::array<float, 3>{0.0f, -0.99f, 0.14f}
      : std::array<float, 3>{0.0f, -0.97f, 0.24f};
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  ucfg.coanda_geometry_coupling_01 = is_male ? 0.28f : (toilet_.footstool_squat_assist ? 0.42f : 0.55f);
#endif
  ucfg.enable_coanda_attachment = false;
  ucfg.enable_splash_crown = enable_pbf_splashes_;
  ucfg.thread_count = solver_threads_;

  urinary_engine_.reset(ucfg);
  urinary_engine_.start_voiding();
  urinary_bout_initialized_ = true;
  urine_bout_start_bladder_ml_d_ = bladder_vol_ml_d_;
  urine_bout_prev_voided_ml_d_ = 0.0;
  urine_prev_splash_count_ = 0u;
  toilet_.urinary_voiding_complete = false;
}

void ApartmentLifeController::step_urinary_voiding_substep(float sub_dt, bool relax_urinary_sphincter) {
  if (!urinary_bout_initialized_) {
    toilet_.urinary_voiding_active = false;
    toilet_.urine_flow_rate_ml_s = 0.0f;
    return;
  }

  urinary_engine_.set_abdominal_valsalva(clampf(toilet_.p_abd_cmh2o, 0.0f, 60.0f));
  urinary_engine_.set_urine_osmolarity(clampf(character_.urine_osmolarity_mosm, 80.0f, 1200.0f));
  if (relax_urinary_sphincter && !urinary_engine_.state().voiding_complete) {
    urinary_engine_.start_voiding();
  } else {
    urinary_engine_.stop_voiding();
  }

  const bs::physics::UrodynamicStepState ustep = urinary_engine_.step(sub_dt);
  const double cur_voided_ml = std::min(urine_bout_start_bladder_ml_d_, static_cast<double>(ustep.total_voided_ml));
  const double dv_ml = std::max(0.0, cur_voided_ml - urine_bout_prev_voided_ml_d_);
  urine_bout_prev_voided_ml_d_ = cur_voided_ml;

  bladder_vol_ml_d_ = std::max(0.0, urine_bout_start_bladder_ml_d_ - cur_voided_ml);
  bowl_urine_ml_d_ += dv_ml;

  character_.bladder_volume_ml = static_cast<float>(bladder_vol_ml_d_);
  toilet_.urinary_voiding_active = ustep.voiding_active;
  toilet_.urinary_voiding_complete = ustep.voiding_complete;
  toilet_.urine_flow_rate_ml_s = ustep.flow_rate_ml_s;
  toilet_.urine_peak_flow_ml_s = std::max(toilet_.urine_peak_flow_ml_s, ustep.flow_rate_ml_s);
  toilet_.urine_p_det_cmh2o = ustep.p_det_cmh2o;
  toilet_.urine_p_ves_cmh2o = ustep.p_ves_cmh2o;
  toilet_.session_urine_voided_ml = static_cast<float>(cur_voided_ml);
  toilet_.urine_conservation_error_ml = std::max(
      std::fabs((bladder_vol_ml_d_ + cur_voided_ml) - urine_bout_start_bladder_ml_d_), ustep.volume_conservation_error_ml);

  const uint64_t total_sp = urinary_engine_.splash_droplets_spawned();
  if (total_sp > urine_prev_splash_count_) {
    const uint64_t delta_sp = total_sp - urine_prev_splash_count_;
    urine_prev_splash_count_ = total_sp;
    toilet_.bowl.splash_impulses += static_cast<uint32_t>(std::min<uint64_t>(delta_sp, 64u));
    toilet_.bowl.surface_ripple_energy_01 =
        clamp01(toilet_.bowl.surface_ripple_energy_01 + 0.04f * static_cast<float>(std::min<uint64_t>(delta_sp, 10u)));
    toilet_.bowl.last_splash_impulse_n_s =
        std::max(toilet_.bowl.last_splash_impulse_n_s, 0.0025f * clamp01(ustep.flow_rate_ml_s / 25.0f));
  } else if (ustep.flow_rate_ml_s > 2.0f) {
    toilet_.bowl.surface_ripple_energy_01 =
        clamp01(toilet_.bowl.surface_ripple_energy_01 + 0.15f * sub_dt * clamp01(ustep.flow_rate_ml_s / 25.0f));
  }
}

void ApartmentLifeController::step_bowel_evacuation_substep(float sub_dt, bool relax_anal_sphincter) {
  const float bristol = gi_state_.bristol_scale_1to7;
  const float mu_colon = std::max(0.01f, gi_state_.colonic_fluid_viscosity_pa_s);
  const float rect_fill_01 = clamp01(static_cast<float>(rectal_stool_ml_d_) / std::max(100.0f, character_.rectal_capacity_ml));

  const float p_peristalsis =
      (rectal_stool_ml_d_ > 0.1) ? (10.0f + 16.0f * rect_fill_01 + 22.0f * gi_state_.diarrhea_severity_01) : 0.0f;
  const float p_total = p_peristalsis + toilet_.p_abd_cmh2o;

  // Bingham yield pressure coupled directly to evaluate_gi_physiology colonic viscosity:
  //   Bristol 1 (68 Pa*s -> ~60.7 cmH2O), Bristol 4 (6.9 Pa*s -> ~27.8 cmH2O), Bristol 7 (0.025 Pa*s -> ~6.8 cmH2O).
  const float kink_penalty = 35.0f * clamp01((126.0f - toilet_.anorectal_angle_deg) / 34.0f);
  const float p_yield = 4.0f + 11.4f * std::pow(mu_colon, 0.38f) + kink_penalty + (relax_anal_sphincter ? 0.0f : 80.0f);
  toilet_.p_rectal_peristalsis_cmh2o = p_peristalsis;
  toilet_.p_rectal_total_cmh2o = p_total;
  toilet_.anal_yield_pressure_cmh2o = p_yield;

  const float p_excess = std::max(0.0f, p_total - p_yield);
  if (!relax_anal_sphincter || rectal_stool_ml_d_ <= 1.0e-6 || p_excess <= 0.0f) {
    toilet_.bowel_evacuation_active = false;
    toilet_.stool_flow_rate_ml_s = 0.0f;
    const double evac = bowl_stool_ml_d_ - stool_session_start_bowl_ml_d_;
    toilet_.stool_conservation_error_ml = std::fabs((rectal_stool_ml_d_ + evac) - stool_session_start_rectal_ml_d_);
    return;
  }

  const float angle_open = clamp01((toilet_.anorectal_angle_deg - 98.0f) / 28.0f);
  const float flow_ml_s = clampf(
      3.20f * (p_excess / (0.28f + std::pow(mu_colon, 0.34f))) * (0.25f + 0.75f * angle_open), 0.0f, 118.0f);
  toilet_.bowel_evacuation_active = (flow_ml_s > 0.05f);
  toilet_.stool_flow_rate_ml_s = flow_ml_s;
  toilet_.stool_peak_flow_ml_s = std::max(toilet_.stool_peak_flow_ml_s, flow_ml_s);

  const bs::BioFluidMaterialProps fecal_mat =
      bs::evaluate_biofluid_material(bs::BioFluidKind::FecalSlurryDiarrhea, export_biofluid_state_mod());
  const double density_g_ml = static_cast<double>(fecal_mat.density_kg_m3) * 0.001;
  const double dv_step_ml = static_cast<double>(flow_ml_s) * static_cast<double>(sub_dt);

  if (bristol <= 2.4f) {
    // Bristol 1-2 discrete hard pellets transfer atomically on detachment for exact conservation.
    const double pellet_size_ml = lerpf(13.5f, 18.0f, clamp01((bristol - 1.0f) / 1.4f));
    pellet_extrusion_accum_ml_d_ += dv_step_ml;
    while (rectal_stool_ml_d_ > 1.0e-6 &&
           (pellet_extrusion_accum_ml_d_ >= pellet_size_ml || pellet_extrusion_accum_ml_d_ >= rectal_stool_ml_d_)) {
      const double pellet_ml = std::min(rectal_stool_ml_d_, pellet_size_ml);
      pellet_extrusion_accum_ml_d_ = std::max(0.0, pellet_extrusion_accum_ml_d_ - pellet_ml);
      rectal_stool_ml_d_ = std::max(0.0, rectal_stool_ml_d_ - pellet_ml);
      bowl_stool_ml_d_ += pellet_ml;
      const double pellet_g = pellet_ml * density_g_ml;
      bowl_solid_g_d_ += pellet_g;
      ++toilet_.pellets_evacuated_count;
      ++toilet_.bowl.splash_impulses;
      const float h_drop = std::max(0.10f, fixtures_.toilet.surface_height_m - fixtures_.toilet_water_surface_y_m);
      toilet_.bowl.last_splash_impulse_n_s = static_cast<float>(pellet_g * 0.001) * std::sqrt(2.0f * 9.81f * h_drop);
      toilet_.bowl.surface_ripple_energy_01 = clamp01(toilet_.bowl.surface_ripple_energy_01 + 0.34f);
      spawn_bowl_splash_particles(0.55f, kWaterSpeciesId, 4u);
    }
  } else {
    const double dv_evac = std::min(rectal_stool_ml_d_, dv_step_ml);
    rectal_stool_ml_d_ = std::max(0.0, rectal_stool_ml_d_ - dv_evac);
    bowl_stool_ml_d_ += dv_evac;
    bowl_solid_g_d_ += dv_evac * density_g_ml;

    const bool is_watery = (bristol >= 6.0f);
    const float splash_drive = is_watery ? clamp01(flow_ml_s / 55.0f) : clamp01(flow_ml_s / 80.0f);
    toilet_.bowl.surface_ripple_energy_01 =
        clamp01(toilet_.bowl.surface_ripple_energy_01 + (is_watery ? 0.90f : 0.35f) * splash_drive * sub_dt);
    pellet_extrusion_accum_ml_d_ += dv_evac;
    const double chunk_ml = is_watery ? 14.0 : 42.0;
    while (pellet_extrusion_accum_ml_d_ >= chunk_ml) {
      pellet_extrusion_accum_ml_d_ -= chunk_ml;
      ++toilet_.bowl.splash_impulses;
      toilet_.bowl.last_splash_impulse_n_s = is_watery ? 0.048f : 0.032f;
      spawn_bowl_splash_particles(is_watery ? 0.85f : 0.35f,
                                  is_watery ? kFecalSpeciesId : kWaterSpeciesId, is_watery ? 5u : 2u);
    }
  }

  character_.rectal_stool_volume_ml = static_cast<float>(rectal_stool_ml_d_);
  const double session_evac = std::max(0.0, bowl_stool_ml_d_ - stool_session_start_bowl_ml_d_);
  toilet_.session_stool_evacuated_ml = static_cast<float>(session_evac);
  toilet_.session_stool_evacuated_g = static_cast<float>(session_evac * density_g_ml);
  toilet_.stool_conservation_error_ml =
      std::fabs((rectal_stool_ml_d_ + session_evac) - stool_session_start_rectal_ml_d_);
}

void ApartmentLifeController::spawn_bowl_splash_particles(
    float impulse_strength_01, uint32_t species_id, uint32_t count) {
  if (!enable_pbf_splashes_ || count == 0u) return;
  const float strength = clamp01(impulse_strength_01);
  const float water_y = fixtures_.toilet_water_surface_y_m;
  for (uint32_t i = 0u; i < count; ++i) {
    const uint64_t seq = ++splash_rng_seq_;
    const float ang = static_cast<float>(seq) * 2.3999632297f;
    const float rad = 0.015f + 0.035f * deterministic_hash01(seq + 11u);
    const float v_up = 0.55f + 1.35f * strength * (0.65f + 0.35f * deterministic_hash01(seq + 29u));
    const float v_rad = 0.22f + 0.45f * strength;
    fluid_solver_.add_particle(
        {toilet_.bowl_center_world_m[0] + std::cos(ang) * rad, water_y + 0.008f,
         toilet_.bowl_center_world_m[2] + std::sin(ang) * rad},
        {std::cos(ang) * v_rad, v_up, std::sin(ang) * v_rad}, 1.2e-8f, species_id);
  }
}

void ApartmentLifeController::step_toilet_straining(
    float dt_s, float strain_effort_01, bool relax_urinary_sphincter, bool relax_anal_sphincter) {
  if (!(dt_s > 0.0f) || !std::isfinite(dt_s)) return;
  const float total_dt = clampf(dt_s, 1.0e-4f, 30.0f);
  const float effort = clamp01(strain_effort_01);
  toilet_.strain_effort_01 = effort;
  toilet_.relax_urinary_sphincter = relax_urinary_sphincter;
  toilet_.relax_anal_sphincter = relax_anal_sphincter;

  const bool can_urinate = toilet_.seated_on_toilet && toilet_.garment_lowered && toilet_.toilet_lid_open;
  const bool can_defecate = can_urinate && (toilet_.toilet_seat_down || toilet_.footstool_squat_assist);
  const uint32_t substeps = std::max(1u, static_cast<uint32_t>(std::ceil(total_dt / 0.025f)));
  const float sub_dt = total_dt / static_cast<float>(substeps);

  for (uint32_t s = 0u; s < substeps; ++s) {
    const float p_abd_target = toilet_.seated_on_toilet ? (85.0f * std::pow(effort, 1.05f)) : 0.0f;
    toilet_.p_abd_cmh2o += (p_abd_target - toilet_.p_abd_cmh2o) * (1.0f - std::exp(-sub_dt / 0.16f));

    float pubo_target = 0.0f;
    if (toilet_.seated_on_toilet) {
      pubo_target = relax_anal_sphincter
          ? clamp01(0.78f + 0.22f * clamp01(effort * 1.35f + (toilet_.footstool_squat_assist ? 0.45f : 0.0f)))
          : (toilet_.footstool_squat_assist ? 0.36f : (toilet_.toilet_seat_down ? 0.18f : 0.24f));
    }
    toilet_.puborectalis_relaxation_01 +=
        (pubo_target - toilet_.puborectalis_relaxation_01) * (1.0f - std::exp(-sub_dt / 0.22f));
    toilet_.anorectal_angle_deg = 92.0f + 44.0f * toilet_.puborectalis_relaxation_01;

    if (can_urinate && relax_urinary_sphincter && !urinary_bout_initialized_ && bladder_vol_ml_d_ >= 50.0) {
      init_urinary_voiding_bout();
    }
    step_urinary_voiding_substep(sub_dt, can_urinate && relax_urinary_sphincter);
    step_bowel_evacuation_substep(sub_dt, can_defecate && relax_anal_sphincter);

    toilet_.bowl.surface_ripple_energy_01 *= std::exp(-sub_dt / 1.4f);
    if (toilet_.bowl.flush_active) step_flush(sub_dt);
    character_.sim_time_s += static_cast<double>(sub_dt);
    if (enable_pbf_splashes_ && !fluid_solver_.particles().empty()) fluid_solver_.step(sub_dt);
  }

  // Valsalva phase II cardiovascular pressor response + parasympathetic emptying relief.
  const float pressor_bpm = (toilet_.seated_on_toilet ? 1.0f : 0.0f) * (16.0f * clamp01(toilet_.p_abd_cmh2o / 85.0f));
  const float relief_dip = (toilet_.urinary_voiding_active || toilet_.bowel_evacuation_active) ? 3.5f : 0.0f;
  character_.heart_rate_bpm = clampf(66.0f + pressor_bpm - relief_dip, 54.0f, 110.0f);
  character_.vagal_tone_01 = clamp01(0.74f - 0.24f * effort + (relief_dip > 0.0f ? 0.08f : 0.0f));
  if (toilet_.seated_on_toilet && effort > 0.55f) {
    skin_.surface_sweat_residue_01 = clamp01(skin_.surface_sweat_residue_01 + 0.002f * (effort - 0.55f) * total_dt);
    sync_skin_to_character();
  }
  refresh_urges_and_optics();
  update_bowl_water_optics();
}

void ApartmentLifeController::trigger_toilet_flush() noexcept {
  toilet_.bowl.flush_active = true;
  toilet_.bowl.flush_elapsed_s = 0.0f;
  toilet_.bowl.flush_duration_s = 3.5f;
  toilet_.bowl.flush_rinse_water_added_ml = 0.0f;
  toilet_.bowl.flush_vortex_omega_rad_s = 2.0f;
  toilet_.bowl.surface_ripple_energy_01 = 1.0f;
}

void ApartmentLifeController::step_flush(float dt_s) noexcept {
  if (!toilet_.bowl.flush_active || !(dt_s > 0.0f) || !std::isfinite(dt_s)) return;
  const float total_dt = clampf(dt_s, 1.0e-4f, 15.0f);
  const uint32_t substeps = std::max(1u, static_cast<uint32_t>(std::ceil(total_dt / 0.05f)));
  const float sub_dt = total_dt / static_cast<float>(substeps);
  const float dur = std::max(0.5f, toilet_.bowl.flush_duration_s);

  for (uint32_t i = 0u; i < substeps && toilet_.bowl.flush_active; ++i) {
    toilet_.bowl.flush_elapsed_s += sub_dt;
    const float u = clamp01(toilet_.bowl.flush_elapsed_s / dur);
    const float vortex_env = std::sin(u * kPi);
    toilet_.bowl.flush_vortex_omega_rad_s = 16.5f * vortex_env;
    toilet_.bowl.surface_ripple_energy_01 = clamp01(0.25f + 0.75f * vortex_env);
    toilet_.bowl.flush_rinse_water_added_ml += ((u < 0.85f) ? 1600.0f : 420.0f) * sub_dt;

    const double wash_rate = (u < 0.20f) ? 1.4 : ((u < 0.80f) ? 4.8 : 6.5);
    const double decay = std::exp(-wash_rate * static_cast<double>(sub_dt));
    bowl_urine_ml_d_ *= decay;
    bowl_stool_ml_d_ *= decay;
    bowl_solid_g_d_ *= decay;

    const double base_ml = static_cast<double>(toilet_.bowl.clean_water_baseline_ml);
    bowl_clean_water_ml_d_ = base_ml + std::max(0.0, 620.0 * std::sin(std::min(1.0f, u * 1.15f) * kPi));

    if (toilet_.bowl.flush_elapsed_s >= dur) {
      toilet_.bowl.flush_active = false;
      toilet_.bowl.flush_elapsed_s = dur;
      toilet_.bowl.flush_vortex_omega_rad_s = 0.0f;
      toilet_.bowl.surface_ripple_energy_01 = 0.0f;
      bowl_clean_water_ml_d_ = base_ml;
      bowl_urine_ml_d_ = 0.0;
      bowl_stool_ml_d_ = 0.0;
      bowl_solid_g_d_ = 0.0;
      stool_session_start_bowl_ml_d_ = 0.0;
      ++toilet_.bowl.total_flushes;
    }
  }
  update_bowl_water_optics();
}

void ApartmentLifeController::set_skin_surface_state(const SkinSurfaceBridgeState& skin) noexcept {
  skin_ = skin;
  skin_.skin_max_water_ml = clampf(skin_.skin_max_water_ml, 40.0f, 180.0f);
  skin_.hair_max_water_ml = clampf(skin_.hair_max_water_ml, 40.0f, 220.0f);
  skin_water_ml_d_ = clampd(
      (skin_.skin_water_ml > 0.0f) ? static_cast<double>(skin_.skin_water_ml)
                                   : static_cast<double>(clamp01(skin_.skin_wetness_01) * skin_.skin_max_water_ml),
      0.0, static_cast<double>(skin_.skin_max_water_ml));
  hair_water_ml_d_ = clampd(
      (skin_.hair_water_ml > 0.0f) ? static_cast<double>(skin_.hair_water_ml)
                                   : static_cast<double>(clamp01(skin_.hair_wetness_01) * skin_.hair_max_water_ml),
      0.0, static_cast<double>(skin_.hair_max_water_ml));
  skin_.skin_water_ml = static_cast<float>(skin_water_ml_d_);
  skin_.hair_water_ml = static_cast<float>(hair_water_ml_d_);
  skin_.skin_wetness_01 = clamp01(skin_.skin_water_ml / skin_.skin_max_water_ml);
  skin_.hair_wetness_01 = clamp01(skin_.hair_water_ml / skin_.hair_max_water_ml);
  skin_.skin_sebum_ug_cm2 = clampf(skin_.skin_sebum_ug_cm2, 0.0f, 400.0f);
  skin_.baseline_sebum_ug_cm2 = std::max(skin_.skin_sebum_ug_cm2, clampf(skin_.baseline_sebum_ug_cm2, 20.0f, 400.0f));
  skin_.surface_sweat_residue_01 = clamp01(skin_.surface_sweat_residue_01);
  skin_.surface_blood_residue_01 = clamp01(skin_.surface_blood_residue_01);
  skin_.surface_dandruff_residue_01 = clamp01(skin_.surface_dandruff_residue_01);
  skin_.skin_temp_c = clampf(skin_.skin_temp_c, 18.0f, 42.0f);
  hygiene_towel_tracking_active_ = false;
  sync_skin_to_character();
}

void ApartmentLifeController::reset_bath_towel() noexcept {
  towel_ = BathTowelState{};
  towel_water_ml_d_ = 0.0;
  towel_skin_ml_d_ = 0.0;
  towel_hair_ml_d_ = 0.0;
  hygiene_towel_tracking_active_ = false;
  hygiene_initial_total_water_ml_d_ = 0.0;
}

HygieneStepTelemetry ApartmentLifeController::step_shower_and_hygiene(
    float dt_s, const ShowerHygieneControls& controls) {
  HygieneStepTelemetry tel{};
  if (!(dt_s > 0.0f) || !std::isfinite(dt_s)) return tel;
  const float total_dt = clampf(dt_s, 1.0e-4f, 600.0f);
  const float sebum_before = skin_.skin_sebum_ug_cm2;
  const uint32_t substeps = std::max(1u, static_cast<uint32_t>(std::ceil(total_dt / 0.10f)));
  const float sub_dt = total_dt / static_cast<float>(substeps);

  for (uint32_t s = 0u; s < substeps; ++s) {
    if (controls.shower_on) {
      hygiene_towel_tracking_active_ = false;
      character_.activity = ActivityMode::Showering;
      character_.world_position_m = {
          fixtures_.shower_nozzle.position_m[0], fixtures_.floor_y_m, fixtures_.shower_nozzle.position_m[2]};
      character_.gravity_dir = {0.0f, -1.0f, 0.0f};

      const float emitted_ml = clampf(controls.shower_flow_l_min, 2.0f, 20.0f) * (1000.0f / 60.0f) * sub_dt;
      tel.shower_water_emitted_ml += emitted_ml;

      const double skin_cap = static_cast<double>(skin_.skin_max_water_ml);
      const double hair_cap = static_cast<double>(skin_.hair_max_water_ml);
      const double d_skin = (skin_cap - skin_water_ml_d_) * (1.0 - std::exp(-static_cast<double>(sub_dt) / 3.2));
      const double d_hair = (hair_cap - hair_water_ml_d_) * (1.0 - std::exp(-static_cast<double>(sub_dt) / 4.2));
      const double captured = std::min(static_cast<double>(emitted_ml), d_skin + d_hair);
      const double scale = (d_skin + d_hair > 1.0e-9) ? (captured / (d_skin + d_hair)) : 0.0;
      skin_water_ml_d_ = std::min(skin_cap, skin_water_ml_d_ + d_skin * scale);
      hair_water_ml_d_ = std::min(hair_cap, hair_water_ml_d_ + d_hair * scale);
      tel.shower_water_drained_ml += static_cast<float>(std::max(0.0, static_cast<double>(emitted_ml) - captured));

      const float water_temp = clampf(controls.shower_water_temp_c, 10.0f, 46.0f);
      const float temp_target = clampf(lerpf(33.5f, water_temp, 0.78f), 20.0f, 41.2f);
      skin_.skin_temp_c += (temp_target - skin_.skin_temp_c) * (1.0f - std::exp(-sub_dt / 14.0f));

      // Lipophilic sebum wash-down: water only ~22%; soap surfactant up to 88%.
      const float temp_emul = clampf((water_temp - 18.0f) / 22.0f, 0.35f, 1.15f);
      const float sebum_floor = skin_.baseline_sebum_ug_cm2 * (controls.soap_applied ? 0.12f : 0.78f);
      const float tau_sebum = (controls.soap_applied ? 9.5f : 32.0f) / temp_emul;
      if (skin_.skin_sebum_ug_cm2 > sebum_floor) {
        skin_.skin_sebum_ug_cm2 = sebum_floor + (skin_.skin_sebum_ug_cm2 - sebum_floor) * std::exp(-sub_dt / tau_sebum);
      }

      skin_.surface_sweat_residue_01 *= std::exp(-sub_dt / (controls.soap_applied ? 2.2f : 5.0f));
      skin_.surface_blood_residue_01 *= std::exp(-sub_dt / (controls.soap_applied ? 3.5f : 9.5f));
      skin_.surface_dandruff_residue_01 *=
          std::exp(-sub_dt / ((controls.shampoo_applied || controls.soap_applied) ? 5.5f : 18.0f));

      // Hydrotherapy autonomic & steam-humidity feedback (warm vasodilation vs cool invigorating splash).
      const float warm_u = clamp01((water_temp - 33.0f) / 8.0f);
      const float cold_u = clamp01((26.0f - water_temp) / 14.0f);
      const float hr_tgt = 66.0f + 7.5f * warm_u + 12.0f * cold_u;
      const float vagal_tgt = clamp01(0.72f + 0.14f * warm_u - 0.18f * cold_u);
      character_.heart_rate_bpm += (hr_tgt - character_.heart_rate_bpm) * (1.0f - std::exp(-sub_dt / 12.0f));
      character_.vagal_tone_01 += (vagal_tgt - character_.vagal_tone_01) * (1.0f - std::exp(-sub_dt / 12.0f));
      if (warm_u > 0.2f) {
        character_.fatigue_01 = clamp01(character_.fatigue_01 - 0.00045f * warm_u * sub_dt);
        oral_saliva_.oral_hydration_01 = clamp01(oral_saliva_.oral_hydration_01 + 0.0025f * warm_u * sub_dt);
      }
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
      // FULL-edition warm intimate/perineal mucosal clearance acceleration under running shower water.
      if (water_temp >= 34.0f) {
        skin_.surface_sweat_residue_01 *= std::exp(-sub_dt / 16.0f);
      }
#endif
    } else if (controls.sink_wash_on) {
      hygiene_towel_tracking_active_ = false;
      character_.activity = ActivityMode::SinkWashing;
      character_.world_position_m = {
          fixtures_.bathroom_sink.position_m[0], fixtures_.floor_y_m, fixtures_.bathroom_sink.position_m[2]};
      const double local_target = static_cast<double>(skin_.skin_max_water_ml) * 0.22;
      if (skin_water_ml_d_ < local_target) {
        skin_water_ml_d_ += (local_target - skin_water_ml_d_) * (1.0 - std::exp(-static_cast<double>(sub_dt) / 2.5));
      }
      const float sink_temp = clampf(controls.sink_water_temp_c, 8.0f, 44.0f);
      const float sink_emul = clampf((sink_temp - 14.0f) / 22.0f, 0.45f, 1.15f);
      const float sink_skin_tgt = clampf(lerpf(skin_.skin_temp_c, sink_temp, 0.30f), 24.0f, 38.5f);
      skin_.skin_temp_c += (sink_skin_tgt - skin_.skin_temp_c) * (1.0f - std::exp(-sub_dt / 10.0f));
      const float sink_floor = skin_.baseline_sebum_ug_cm2 * (controls.soap_applied ? 0.62f : 0.90f);
      if (skin_.skin_sebum_ug_cm2 > sink_floor) {
        skin_.skin_sebum_ug_cm2 = sink_floor + (skin_.skin_sebum_ug_cm2 - sink_floor) * std::exp(-sub_dt / (12.0f / sink_emul));
      }
      skin_.surface_sweat_residue_01 *= std::exp(-sub_dt / (controls.soap_applied ? 6.0f : 14.0f));
      skin_.surface_blood_residue_01 *= std::exp(-sub_dt / (controls.soap_applied ? 5.0f : 12.0f));
      // Sink oral rinse / brushing teeth salivary moisture + trigeminal cold-water vagal diving reflex.
      oral_saliva_.oral_hydration_01 = clamp01(oral_saliva_.oral_hydration_01 + 0.006f * sub_dt);
      oral_saliva_.saliva_flow_ml_min = clampf(oral_saliva_.saliva_flow_ml_min + 0.02f * sub_dt, 0.25f, 2.20f);
      if (sink_temp < 22.0f) {
        const float dive_u = clamp01((22.0f - sink_temp) / 12.0f);
        character_.heart_rate_bpm = clampf(character_.heart_rate_bpm - 0.35f * dive_u * sub_dt, 52.0f, 140.0f);
        character_.vagal_tone_01 = clamp01(character_.vagal_tone_01 + 0.012f * dive_u * sub_dt);
      }
    } else if (controls.towel_drying_active) {
      character_.activity = ActivityMode::TowelDrying;
      character_.world_position_m = {
          fixtures_.bath_towel_hook.position_m[0], fixtures_.floor_y_m, fixtures_.bath_towel_hook.position_m[2]};
      character_.gravity_dir = {0.0f, -1.0f, 0.0f};
      if (!hygiene_towel_tracking_active_) {
        hygiene_towel_tracking_active_ = true;
        hygiene_initial_total_water_ml_d_ = skin_water_ml_d_ + hair_water_ml_d_ + towel_water_ml_d_;
      }

      const double max_cap = static_cast<double>(towel_.max_water_capacity_ml);
      const double sat_01 = clampd(towel_water_ml_d_ / std::max(1.0, max_cap), 0.0, 1.0);
      const double wick_drive = static_cast<double>(clamp01(controls.towel_wipe_effort_01)) * (1.0 - 0.65 * sat_01);

      const double skin_wet = skin_water_ml_d_ / std::max(1.0, static_cast<double>(skin_.skin_max_water_ml));
      const double skin_rate = static_cast<double>(towel_.capillary_wicking_rate_ml_s) * wick_drive * (0.15 + 0.85 * skin_wet);
      const double dv_skin = std::min(skin_water_ml_d_, std::min(std::max(0.0, max_cap - towel_water_ml_d_),
                                                                 skin_rate * static_cast<double>(sub_dt)));
      skin_water_ml_d_ = std::max(0.0, skin_water_ml_d_ - dv_skin);
      towel_water_ml_d_ += dv_skin;
      towel_skin_ml_d_ += dv_skin;
      tel.skin_water_transferred_to_towel_ml += static_cast<float>(dv_skin);

      if (controls.dry_hair_with_towel && hair_water_ml_d_ > 0.0) {
        const double hair_wet = hair_water_ml_d_ / std::max(1.0, static_cast<double>(skin_.hair_max_water_ml));
        const double hair_rate = static_cast<double>(towel_.capillary_wicking_rate_ml_s) * 0.72 * wick_drive * (0.15 + 0.85 * hair_wet);
        const double dv_hair = std::min(hair_water_ml_d_, std::min(std::max(0.0, max_cap - towel_water_ml_d_),
                                                                   hair_rate * static_cast<double>(sub_dt)));
        hair_water_ml_d_ = std::max(0.0, hair_water_ml_d_ - dv_hair);
        towel_water_ml_d_ += dv_hair;
        towel_hair_ml_d_ += dv_hair;
        tel.hair_water_transferred_to_towel_ml += static_cast<float>(dv_hair);
      }

      const float dry_temp = clampf(33.2f + 0.12f * (ambient_temp_c_ - 22.0f), 28.0f, 36.0f);
      skin_.skin_temp_c += (dry_temp - skin_.skin_temp_c) * (1.0f - std::exp(-sub_dt / 45.0f));
    }
    character_.sim_time_s += static_cast<double>(sub_dt);
  }

  skin_.skin_water_ml = static_cast<float>(skin_water_ml_d_);
  skin_.hair_water_ml = static_cast<float>(hair_water_ml_d_);
  skin_.skin_wetness_01 = clamp01(skin_.skin_water_ml / std::max(1.0f, skin_.skin_max_water_ml));
  skin_.hair_wetness_01 = clamp01(skin_.hair_water_ml / std::max(1.0f, skin_.hair_max_water_ml));
  towel_.absorbed_water_ml = static_cast<float>(towel_water_ml_d_);
  towel_.water_from_skin_ml = static_cast<float>(towel_skin_ml_d_);
  towel_.water_from_hair_ml = static_cast<float>(towel_hair_ml_d_);
  towel_.saturation_01 = clamp01(towel_.absorbed_water_ml / std::max(1.0f, towel_.max_water_capacity_ml));
  tel.sebum_removed_ug_cm2 = std::max(0.0f, sebum_before - skin_.skin_sebum_ug_cm2);
  if (hygiene_towel_tracking_active_) {
    tel.towel_conservation_error_ml = std::fabs((skin_water_ml_d_ + hair_water_ml_d_ + towel_water_ml_d_) - hygiene_initial_total_water_ml_d_);
  }
  sync_skin_to_character();
  return tel;
}

void ApartmentLifeController::step_rest_sleep_or_yoga(float dt_min, ActivityMode mode, float intensity_01) {
  if (!(dt_min > 0.0f) || !std::isfinite(dt_min)) return;
  const float dur_min = clampf(dt_min, 1.0e-3f, 720.0f);
  const float intensity = clamp01(intensity_01);

  if (mode == ActivityMode::RestingBed || mode == ActivityMode::Sleeping) {
    const bool sleeping = (mode == ActivityMode::Sleeping);
    character_.activity = mode;
    character_.world_position_m = {fixtures_.bed.position_m[0], fixtures_.bed.surface_height_m, fixtures_.bed.position_m[2]};
    character_.gravity_dir = {0.0f, 0.0f, -1.0f};
    const float floor_f = sleeping ? 0.04f : 0.14f;
    character_.fatigue_01 = floor_f + (character_.fatigue_01 - floor_f) * std::exp(-dur_min / (sleeping ? 65.0f : 130.0f));
    character_.heart_rate_bpm = sleeping ? 54.0f : 61.0f;
    character_.vagal_tone_01 = sleeping ? 0.90f : 0.82f;
    character_.sweat_rate_ml_min = sleeping ? 0.22f : 0.30f;
    // Bedroom duvet micro-climate stabilizes skin thermoneutrally and passively dries residual moisture.
    const float duvet_temp = sleeping ? 34.0f : 33.6f;
    skin_.skin_temp_c += (duvet_temp - skin_.skin_temp_c) * (1.0f - std::exp(-dur_min / 25.0f));
    skin_water_ml_d_ *= std::exp(-static_cast<double>(dur_min) / 14.0);
    hair_water_ml_d_ *= std::exp(-static_cast<double>(dur_min) / 38.0);
    skin_.skin_water_ml = static_cast<float>(skin_water_ml_d_);
    skin_.hair_water_ml = static_cast<float>(hair_water_ml_d_);
    skin_.skin_wetness_01 = clamp01(skin_.skin_water_ml / std::max(1.0f, skin_.skin_max_water_ml));
    skin_.hair_wetness_01 = clamp01(skin_.hair_water_ml / std::max(1.0f, skin_.hair_max_water_ml));
  } else if (mode == ActivityMode::YogaExercise) {
    character_.activity = ActivityMode::YogaExercise;
    character_.world_position_m = {
        fixtures_.yoga_mat.position_m[0], fixtures_.yoga_mat.surface_height_m, fixtures_.yoga_mat.position_m[2]};
    character_.gravity_dir = {0.0f, -1.0f, 0.0f};
    character_.heart_rate_bpm = 78.0f + 54.0f * intensity;
    character_.vagal_tone_01 = clamp01(0.68f - 0.38f * intensity);
    character_.fatigue_01 = clamp01(character_.fatigue_01 + 0.0065f * (0.35f + 0.65f * intensity) * dur_min);
    character_.sweat_rate_ml_min = 0.60f + 8.50f * intensity * (0.45f + 0.55f * character_.hydration_01);

    const double sweat_add = std::min(static_cast<double>(skin_.skin_max_water_ml) * 0.45 - skin_water_ml_d_,
                                      static_cast<double>(character_.sweat_rate_ml_min * dur_min) * 0.14);
    if (sweat_add > 0.0) {
      skin_water_ml_d_ += sweat_add;
      skin_.skin_water_ml = static_cast<float>(skin_water_ml_d_);
      skin_.skin_wetness_01 = clamp01(skin_.skin_water_ml / std::max(1.0f, skin_.skin_max_water_ml));
    }
    skin_.surface_sweat_residue_01 = clamp01(skin_.surface_sweat_residue_01 + 0.015f * intensity * dur_min);
    skin_.skin_temp_c = clampf(skin_.skin_temp_c + 0.04f * intensity * std::min(dur_min, 30.0f), 32.0f, 36.8f);
    // Exercise hyperpnea gently dries oral mucosa, priming post-workout thirst.
    oral_saliva_.oral_hydration_01 = clamp01(oral_saliva_.oral_hydration_01 - 0.0045f * intensity * dur_min);
  } else {
    character_.activity = ActivityMode::IdleStanding;
    character_.gravity_dir = {0.0f, -1.0f, 0.0f};
    character_.heart_rate_bpm = 66.0f;
    character_.vagal_tone_01 = 0.72f;
    character_.sweat_rate_ml_min = 0.35f;
    // Ambient room/entry micro-climate: cooler draft near North stairwell threshold (z < 0.35 m in Unit 3A/3B world).
    const bool near_stairwell_entry =
        (character_.world_position_m[0] >= 5.2f && character_.world_position_m[0] <= 11.6f &&
         character_.world_position_m[2] < 0.35f);
    const float local_ambient_c = ambient_temp_c_ - (near_stairwell_entry ? 2.4f : 0.0f);
    const float eq_skin_c = clampf(33.2f + 0.14f * (local_ambient_c - 22.0f), 28.0f, 36.2f);
    skin_.skin_temp_c += (eq_skin_c - skin_.skin_temp_c) * (1.0f - std::exp(-dur_min / 35.0f));
    skin_water_ml_d_ *= std::exp(-static_cast<double>(dur_min) / 18.0);
    hair_water_ml_d_ *= std::exp(-static_cast<double>(dur_min) / 45.0);
    skin_.skin_water_ml = static_cast<float>(skin_water_ml_d_);
    skin_.hair_water_ml = static_cast<float>(hair_water_ml_d_);
    skin_.skin_wetness_01 = clamp01(skin_.skin_water_ml / std::max(1.0f, skin_.skin_max_water_ml));
    skin_.hair_wetness_01 = clamp01(skin_.hair_water_ml / std::max(1.0f, skin_.hair_max_water_ml));
  }
  advance_metabolic_time_minutes(dur_min);
}

bs::anatomy::CavityFluidSpec ApartmentLifeController::export_cavity_fluid_spec() const noexcept {
  bs::anatomy::CavityFluidSpec spec{};
  spec.gravity_dir = character_.gravity_dir;
  spec.gastric_fill_01 = clamp01((character_.stomach_fluid_ml + character_.stomach_food_g * 0.92f) /
                                 std::max(250.0f, character_.gastric_capacity_ml));
  spec.gastric_ph = clampf(character_.gastric_ph, 1.2f, 6.5f);
  spec.bladder_fill_01 = clamp01(character_.bladder_volume_ml / std::max(150.0f, character_.bladder_capacity_ml));
  spec.urine_osmolarity_mosm_kg = clampf(character_.urine_osmolarity_mosm, 50.0f, 1200.0f);
  spec.gallbladder_fill_01 = clamp01(0.75f - 0.50f * character_.prandial_state_01 * (0.45f + 0.55f * character_.meal_fat_fraction_01));
  spec.bristol_scale_1to7 = clampf(character_.bristol_scale_1to7, 1.0f, 7.0f);
  spec.small_intestine_fill_01 = clamp01(character_.small_intestine_chyme_ml / 550.0f);
  spec.large_intestine_fill_01 = clamp01((120.0f + character_.rectal_stool_volume_ml) / 480.0f);
  spec.peristalsis_phase_01 = static_cast<float>(std::fmod(character_.sim_time_s * 0.05, 1.0));
  spec.oral_hydration_01 = clamp01(oral_saliva_.oral_hydration_01);
  spec.ripple_time_s = static_cast<float>(std::fmod(character_.sim_time_s, 3600.0));
  return spec;
}

bs::BioFluidStateMod ApartmentLifeController::export_biofluid_state_mod() const noexcept {
  bs::BioFluidStateMod mod{};
  mod.urine_osmolarity_mosm_kg = clampf(character_.urine_osmolarity_mosm, 50.0f, 1200.0f);
  mod.gastric_ph = clampf(character_.gastric_ph, 1.2f, 5.5f);
  mod.bristol_scale_1to7 = clampf(character_.bristol_scale_1to7, 1.0f, 7.0f);
  mod.hydration_01 = clamp01(character_.hydration_01);
  mod.chyle_opacity_01 = clamp01(0.15f + 0.80f * character_.prandial_state_01 * character_.meal_fat_fraction_01);
  return mod;
}

void ApartmentLifeController::refresh_gi_physiology() noexcept {
  bs::physiology::GiPhysiologyInput gi_in{};
  gi_in.prandial_state_01 = character_.prandial_state_01;
  gi_in.meal_volume_ml = std::max(
      0.0f, (character_.stomach_fluid_ml - character_.gastric_resting_fluid_ml) + character_.stomach_food_g);
  gi_in.meal_fat_fraction_01 = character_.meal_fat_fraction_01;
  gi_in.time_since_meal_min = character_.time_since_meal_min;
  gi_in.peristalsis_phase_01 = static_cast<float>(std::fmod(character_.sim_time_s * 0.05, 1.0));
  gi_in.vagal_tone_01 = character_.vagal_tone_01;
  gi_in.cardiac_output_l_min = clampf(4.8f + (character_.heart_rate_bpm - 60.0f) * 0.08f, 3.5f, 18.0f);
  gi_in.bristol_scale_1to7 = character_.bristol_scale_1to7;
  gi_in.diarrhea_severity_01 = character_.diarrhea_severity_01;

  gi_state_ = bs::physiology::evaluate_gi_physiology(genome_, gi_in);
  character_.gastric_ph = gi_state_.gastric_ph;
  character_.bristol_scale_1to7 = gi_state_.bristol_scale_1to7;
  character_.diarrhea_severity_01 = gi_state_.diarrhea_severity_01;
  character_.colonic_viscosity_pa_s = gi_state_.colonic_fluid_viscosity_pa_s;
  character_.luminal_water_fraction_01 = gi_state_.luminal_water_fraction_01;
}

void ApartmentLifeController::refresh_urges_and_optics() noexcept {
  const float b_fill = clamp01(character_.bladder_volume_ml / std::max(150.0f, character_.bladder_capacity_ml));
  character_.bladder_urge_01 = clamp01(std::pow(b_fill, 1.25f) * 1.12f);
  const float r_fill = clamp01(character_.rectal_stool_volume_ml / std::max(100.0f, character_.rectal_capacity_ml));
  character_.bowel_urge_01 = clamp01(std::pow(r_fill, 1.10f) * (1.0f + 0.65f * character_.diarrhea_severity_01));
}

void ApartmentLifeController::update_bowl_water_optics() noexcept {
  const double liquid_stool_ml = bowl_stool_ml_d_ * static_cast<double>(gi_state_.luminal_water_fraction_01);
  toilet_.bowl.bowl_water_ml = static_cast<float>(bowl_clean_water_ml_d_ + bowl_urine_ml_d_ + liquid_stool_ml);
  toilet_.bowl.bowl_urine_ml = static_cast<float>(bowl_urine_ml_d_);
  toilet_.bowl.bowl_stool_volume_ml = static_cast<float>(bowl_stool_ml_d_);
  toilet_.bowl.bowl_solid_mass_g = static_cast<float>(bowl_solid_g_d_);

  if (bowl_urine_ml_d_ <= 1.0e-5 && bowl_stool_ml_d_ <= 1.0e-5) {
    toilet_.bowl.bowl_turbidity_01 = 0.0f;
    toilet_.bowl.bowl_water_rgb = kCleanBowlWaterRgb;
    return;
  }

  const bs::BioFluidStateMod mod = export_biofluid_state_mod();
  const bs::BioFluidMaterialProps urine_mat = bs::evaluate_biofluid_material(bs::BioFluidKind::Urine, mod);
  const bs::BioFluidMaterialProps fecal_mat = bs::evaluate_biofluid_material(bs::BioFluidKind::FecalSlurryDiarrhea, mod);

  const float denom_ml = std::max(500.0f, static_cast<float>(bowl_clean_water_ml_d_));
  const float conc_u = clamp01((character_.urine_osmolarity_mosm - 50.0f) / 1150.0f);
  const float urine_ratio = static_cast<float>(bowl_urine_ml_d_) / denom_ml;
  const float urine_w = 1.0f - std::exp(-4.2f * urine_ratio * (0.40f + 1.25f * conc_u));
  std::array<float, 3> rgb = lerp_rgb(kCleanBowlWaterRgb, urine_mat.base_tint_rgb, urine_w);

  const float b_u = clamp01((character_.bristol_scale_1to7 - 1.0f) / 6.0f);
  const float dispersion = 0.14f + 0.86f * std::pow(b_u, 1.85f);
  const float stool_ratio = static_cast<float>(bowl_stool_ml_d_) / denom_ml;
  rgb = lerp_rgb(rgb, fecal_mat.base_tint_rgb, 1.0f - std::exp(-9.5f * stool_ratio * dispersion));

  const float urine_turb = clamp01(urine_ratio * (0.12f + 0.30f * conc_u));
  const float stool_turb = 1.0f - std::exp(-12.5f * stool_ratio * dispersion);
  toilet_.bowl.bowl_turbidity_01 = clamp01(std::max(urine_turb, stool_turb));
  toilet_.bowl.bowl_water_rgb = rgb;
}

void ApartmentLifeController::sync_skin_to_character() noexcept {
  character_.skin_wetness_01 = skin_.skin_wetness_01;
  character_.hair_wetness_01 = skin_.hair_wetness_01;
  character_.skin_sebum_ug_cm2 = skin_.skin_sebum_ug_cm2;
  character_.skin_temp_c = skin_.skin_temp_c;
}

}  // namespace bs::scene
