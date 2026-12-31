// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Whole-Body Autonomic Vasomotor, Mammary/Nipple Erectile Reflex, Thoracic Skin Flush,
 * and Pelvic/Vaginal Hemodynamic Physiology Engine (`bs::physiology`, strictly adults 18-95y).
 *
 * Biophysical & clinical calibration:
 *   - Masters & Johnson (1966): cardiovascular HR/BP/RR escalation, anterior thoracic/decolletage
 *     maculopapular vasomotor flush, mammary venous engorgement (+10..18%), nipple-areolar smooth
 *     muscle erection & areolar corrugation, and (under BS_EDITION_FULL == 1) proximal vaginal
 *     tenting/ballooning, uterine elevation, and distal 1/3 orgasmic platform vasocongestion.
 *   - Levin (2003, Int J Impot Res) & Barnhart et al. (2006, Fertil Steril): vaginal mucosal
 *     perfusion surge, Starling plasma transudation coupling, and pelvic morphometry.
 *   - Burger et al. (2002): adult menopausal estradiol transition (~51y) modulating estrogen-
 *     sensitive mammary & pelvic vascular reactivity across adult ages 18..95 years.
 *
 * Strict edition boundary:
 *   - Non-reproductive autonomic & thermoregulatory pathways (cold piloerection, cold/tactile
 *     nipple-areolar smooth muscle reflex, cardiovascular HR/BP/RR, cutaneous vasomotor flush,
 *     sweat boost, and thoracic/mammary 3D mesh response) operate cleanly in BOTH editions.
 *   - All sexual-arousal-specific pelvic, labial, clitoral, and internal vaginal vasocongestion,
 *     tenting, orgasmic platform, and vaginal mesh deformation models are strictly compiled and
 *     active ONLY under `#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)`, returning
 *     clean zeroed/inactive defaults and no-ops when `BS_EDITION_FULL == 0`.
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "anatomy/reproductive/female_external_perineal_anatomy.h"
#include "anatomy/skeleton_mesh.h"
#include "core/body_params.h"
#include "physiology/biofluid_secretion_physiology.h"
#include "physiology/systemic_hemodynamics.h"

namespace bs::physiology {

/// Compile-time / runtime query indicating whether FULL-edition pelvic & vaginal arousal models are active.
[[nodiscard]] constexpr bool is_pelvic_arousal_physiology_enabled() noexcept {
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  return true;
#else
  return false;
#endif
}

/// Unified physiological & environmental input driving autonomic vasomotor, mammary, and pelvic state.
struct AutonomicArousalInput {
  float arousal_01 = 0.0f;                  // [0..1] autonomic sexual arousal drive
  float arousal_duration_s = 0.0f;          // [0..7200 s] sustained excitation/plateau duration (1h+ supported)
  float post_stimulus_decay_s = 0.0f;       // [0..7200 s] optional post-stimulus resolution/detumescence time
  float ambient_temp_c = 22.0f;             // [5..40 C] ambient air temperature (<21 C drives cold reflex)
  float tactile_nipple_stimulus_01 = 0.0f;  // [0..1] local mechanical/tactile nipple-areolar stimulus
  float age_years = 23.0f;                  // Strictly clamped to [18.0, 95.0] adult years
  float estrogen_level_01 = -1.0f;          // <0: auto-derived from adult age/menopause/sex; >=0: [0..1]
  float hydration_01 = 0.70f;               // [0..1] systemic hydration modulating venous & mucosal perfusion
  BiologicalSex sex = BiologicalSex::Female;
};

/// Systemic cardiovascular excitation & regional cutaneous vasomotor flush response (BOTH editions).
struct VasomotorFlushState {
  float hr_delta_bpm = 0.0f;                 // [+0..+55 bpm] heart rate elevation
  float systolic_delta_mmhg = 0.0f;          // [+0..+40 mmHg] systolic blood pressure elevation
  float diastolic_delta_mmhg = 0.0f;         // [+0..+22 mmHg] diastolic blood pressure elevation
  float respiratory_rate_delta_bpm = 0.0f;   // [+0..+14 /min] respiratory rate elevation
  float skin_temp_delta_c = 0.0f;            // [+0..+0.9 C] hyperemic cutaneous surface warming delta
  float eccrine_sweat_boost_01 = 0.0f;       // [0..1] autonomic cholinergic sudomotor boost
  float cold_piloerection_01 = 0.0f;         // [0..1] ambient cold arrector pili goosebumps reflex
  float cutaneous_vasoconstriction_01 = 0.0f;// [0..1] cold peripheral sympathetic vasoconstriction
  float chest_decolletage_flush_01 = 0.0f;   // [0..1] anterior thoracic maculopapular blush mask
  float neck_flush_01 = 0.0f;                // [0..1] anterior/lateral neck blush mask
  float cheek_facial_flush_01 = 0.0f;        // [0..1] malar/facial cutaneous blush mask
  float areola_hyperemia_01 = 0.0f;          // [0..1] subareolar capillary hyperemia mask
};

/// Dual-pathway nipple-areolar smooth-muscle reflex & sustained mammary venous engorgement (BOTH editions).
struct MammaryAutonomicState {
  float nipple_erection_01 = 0.0f;               // [0..1] combined cold/tactile/arousal erection index
  float nipple_projection_delta_mm = 0.0f;       // [+0..+5.5 mm] outward papilla projection gain
  float nipple_diameter_scale = 1.0f;            // [0.88..1.02] radial papilla firming & venous fullness
  float areola_diameter_scale = 1.0f;            // [0.85..1.00] radial smooth-muscle areolar contraction
  float areola_corrugation_01 = 0.0f;            // [0..1] concentric/radial areolar skin puckering
  float montgomery_tubercle_prominence_01 = 0.0f;// [0..1] glands of Montgomery elevation
  float nipple_stiffness_scale = 1.0f;           // [1.0..2.8x] contracted smooth-muscle tangent stiffness
  float breast_volume_gain_01 = 0.0f;            // [+0..+0.18] sustained venous mammary engorgement fraction
  float breast_turgor_scale = 1.0f;              // [1.0..1.45x] lobular venous turgor firmness multiplier
  float superficial_vein_visibility_01 = 0.0f;   // [0..1] engorged subdermal mammary venous plexus visibility
};

/// Internal vaginal canal hemodynamics, proximal tenting & distal orgasmic platform.
/// Strictly populated ONLY when `BS_EDITION_FULL == 1` (zeroed with `active == false` in CENSORED).
struct InternalVaginalArousalState {
  bool active = false;

  // Proximal 2/3 vaginal tenting / ballooning:
  float canal_length_gain_01 = 0.0f;             // [+0..+0.28] relative longitudinal elongation
  float proximal_fornix_width_gain_01 = 0.0f;    // [+0..+0.35] relative proximal vault transverse expansion
  float uterine_cervix_elevation_mm = 0.0f;      // [+0..+24.0 mm] cranial-posterior cervical elevation

  // Distal 1/3 orgasmic platform (circumvaginal venous plexus & bulbospongiosus engorgement):
  float distal_wall_swelling_mm = 0.0f;          // [+0..+5.5 mm] distal mural vascular engorgement thickness
  float distal_lumen_constriction_01 = 0.0f;     // [0..0.32] relative outer-third luminal narrowing
  float rugae_engorgement_01 = 0.0f;             // [0..1] mucosal rugae fold vascular turgor

  // Mucosal hemodynamics, color shift, Starling transudation & pelvic floor tone:
  float wall_perfusion_multiplier = 0.0f;        // 0.0 when disabled; [1.0..4.2x] active female wall flow
  float mucosal_temp_delta_c = 0.0f;             // [+0..+0.7 C] mucosal temperature elevation
  std::array<float, 3> mucosal_color_rgb{0.0f, 0.0f, 0.0f}; // Pale rose -> deep venous burgundy-crimson
  float capillary_transudate_drive_01 = 0.0f;    // [0..1] plasma filtration drive into BioFluid physiology
  float pelvic_floor_rhythmic_tone_01 = 0.0f;    // [0..1] pubococcygeus / bulbospongiosus myotonic tone
};

/// External perineal & labial vasocongestion state mappable to PerinealAnatomy & PerinealSoftTissueXpbd.
/// Strictly populated ONLY when `BS_EDITION_FULL == 1` (zeroed with `active == false` in CENSORED).
struct ExternalPerinealArousalState {
  bool active = false;
  float labia_majora_parting_mm = 0.0f;          // [+0..+8.0 mm] lateral parting exposing vestibule
  float labia_majora_flattening_01 = 0.0f;       // [0..1] superior-lateral flattening & elevation
  float labia_minora_thickness_gain_01 = 0.0f;   // [+0..+0.65] relative minora vascular thickening
  std::array<float, 3> labia_minora_vascular_rgb{0.0f, 0.0f, 0.0f}; // Rose -> vivid wine-crimson shift
  float clitoral_glans_tumescence_01 = 0.0f;     // [0..1] erectile glans vascular tumescence
  float clitoral_hood_retraction_01 = 0.0f;      // [0..1] cranial prepuce hood gliding retraction
  float perineal_turgor_multiplier = 0.0f;       // 0.0 when disabled; [1.0..2.5x] active female tissue turgor
};

/// Coupling hint struct mappable 1:1 into `bs::physics::PerinealPhysicsParams` without layer inversion.
struct PerinealXpbdCouplingHint {
  bool active = false;
  float effective_arousal_01 = 0.0f;
  float perineal_turgor_multiplier = 0.0f;
  float clitoral_hood_retraction_01 = 0.0f;
  float labia_majora_parting_mm = 0.0f;
  float mucosal_wetness_drive_01 = 0.0f;
  float pelvic_floor_tone_01 = 0.0f;
};

/// Complete evaluated snapshot of whole-body autonomic, vasomotor, mammary, and pelvic physiology.
struct AutonomicArousalSnapshot {
  float evaluated_age_years = 23.0f;
  float resolved_estrogen_01 = 0.85f;
  float menopausal_index_01 = 0.0f;
  float effective_hydration_01 = 0.70f;
  bool pelvic_physiology_enabled = false;

  VasomotorFlushState vasomotor{};
  MammaryAutonomicState mammary{};
  InternalVaginalArousalState vaginal{};
  ExternalPerinealArousalState perineal{};
};

/// Stateful continuous-time ODE integrator for autonomic excitation, plateau & resolution detumescence.
/// Uses unconditionally stable exact exponential integration with distinct onset/decay time constants.
class AutonomicArousalPhysiology {
 public:
  AutonomicArousalPhysiology() noexcept = default;

  /// Resets all internal physiological compartment integrators back to resting neutral baseline.
  void reset() noexcept;

  /// Advances physiological state by `dt_s` seconds under `in` and returns the updated snapshot.
  const AutonomicArousalSnapshot& step(const AutonomicArousalInput& in, float dt_s) noexcept;

  /// Genome-coupled overload honoring adult sex and age from `genome`.
  const AutonomicArousalSnapshot& step(
      const BodyGenome& genome,
      const AutonomicArousalInput& in,
      float dt_s) noexcept;

  /// Returns the most recently evaluated physiological snapshot.
  [[nodiscard]] const AutonomicArousalSnapshot& state() const noexcept { return state_; }

  /// Total accumulated simulation time (s) since construction or last `reset()`.
  [[nodiscard]] float elapsed_time_s() const noexcept { return elapsed_s_; }

 private:
  // Internal normalized [0..1] exponential filter states (fast/slow two-compartment kinetics)
  float cold_reflex_ = 0.0f;
  float tactile_reflex_ = 0.0f;
  float arousal_nipple_ = 0.0f;
  float cardio_fast_ = 0.0f;
  float cardio_slow_ = 0.0f;
  float flush_fast_ = 0.0f;
  float flush_slow_ = 0.0f;
  float mammary_fast_ = 0.0f;
  float mammary_slow_ = 0.0f;
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  float pelvic_fast_ = 0.0f;
  float pelvic_slow_ = 0.0f;
#endif
  float elapsed_s_ = 0.0f;
  AutonomicArousalSnapshot state_{};
};

/// Evaluates the exact analytical excitation/plateau/detumescence snapshot at `in.arousal_duration_s`
/// (and optional `in.post_stimulus_decay_s`), strictly clamping adult age to `[18.0, 95.0]`.
[[nodiscard]] AutonomicArousalSnapshot evaluate_autonomic_arousal_physiology(
    const AutonomicArousalInput& in) noexcept;

/// Genome-coupled analytical evaluator honoring `genome.sex` and adult `genome.age_years`.
[[nodiscard]] AutonomicArousalSnapshot evaluate_autonomic_arousal_physiology(
    const BodyGenome& genome,
    const AutonomicArousalInput& in = {}) noexcept;

/// Maps autonomic vasomotor & pelvic capillary transudation drive seamlessly into `BioFluidPhysiologyInput`.
[[nodiscard]] BioFluidPhysiologyInput couple_to_biofluid_input(
    const AutonomicArousalInput& arousal_in,
    const AutonomicArousalSnapshot& snap,
    const BioFluidPhysiologyInput& base = {}) noexcept;

/// Superposes autonomic cardiovascular deltas & hyperemic redistribution onto `SystemicVascularState`.
void apply_to_systemic_hemodynamics(
    const AutonomicArousalSnapshot& snap,
    SystemicVascularState& vascular) noexcept;

/// Maps FULL-edition `ExternalPerinealArousalState` onto `FemalePerinealOptions` (no-op in CENSORED).
void couple_to_perineal_options(
    const AutonomicArousalSnapshot& snap,
    anatomy::FemalePerinealOptions& opt) noexcept;

/// Extracts a 1:1 coupling hint for `PerinealSoftTissueXpbdSolver` (zeroed/inactive in CENSORED).
[[nodiscard]] PerinealXpbdCouplingHint build_perineal_xpbd_coupling_hint(
    const AutonomicArousalSnapshot& snap) noexcept;

/// Optional geometric configuration for `apply_mammary_and_flush_response_to_skeleton`.
struct MammaryMorphConfig {
  bool use_explicit_anchors = false;
  std::array<float, 3> left_nipple_apex_m{0.088f, 1.242f, 0.145f};
  std::array<float, 3> right_nipple_apex_m{-0.088f, 1.242f, 0.145f};
  std::array<float, 3> left_nipple_axis{0.12f, -0.04f, 0.992f};
  std::array<float, 3> right_nipple_axis{-0.12f, -0.04f, 0.992f};
  float nipple_radius_m = 0.006f;   // 6 mm papilla radius (~12 mm diameter)
  float areola_radius_m = 0.021f;   // 21 mm areola radius (~42 mm diameter)
  float breast_radius_m = 0.075f;   // 75 mm mammary base radius
  float chest_base_z_m = 0.085f;    // Anterior chest wall base Z behind breast mound (used if explicit)
  bool recompute_normals = true;
  bool modulate_vertex_ao = true;
};

/// Per-part vertex vascular blush & erythema shading field produced by the 3D morph applicator.
struct SkinFlushPartField {
  std::string part_name;
  std::vector<float> vertex_erythema_01;              // 1:1 with part vertices [0..1]
  std::vector<std::array<float, 3>> vertex_blush_rgb; // 1:1 multiplicative RGB vascular tint
};

/// Collection of per-part vascular blush fields across modified thoracic/mammary/facial meshes.
struct SkinFlushVertexField {
  std::vector<SkinFlushPartField> parts;
};

/// Quantitative geometric & shading verification report for `apply_mammary_and_flush_response_to_skeleton`.
struct MammaryFlushMorphReport {
  bool applied = false;
  size_t parts_modified = 0u;
  size_t vertices_displaced = 0u;
  size_t non_finite_count = 0u;
  float measured_nipple_projection_mm = 0.0f;
  float measured_areola_radius_scale = 1.0f;
  float measured_breast_volume_gain_01 = 0.0f;
  float max_vertex_erythema_01 = 0.0f;
  float mean_thoracic_flush_01 = 0.0f;
};

/// Applies physical nipple projection, radial areolar contraction, subtle breast venous engorgement,
/// and thoracic/areolar vascular blush modulation directly onto a live `ProceduralSkeleton`.
/// Recognizes `Subcutaneous_Body_Envelope`, `Skin_IntegumentTorso`, `Adipose_TorsoSubcutaneous`,
/// `Adipose_Mammary*`, `Nipple_*`, `Areola_*`, and `Skin_HeadFace` parts.
/// Parallelized with `bs::parallel_for_range`; preserves unit outward normals and zero self-intersection.
[[nodiscard]] MammaryFlushMorphReport apply_mammary_and_flush_response_to_skeleton(
    anatomy::ProceduralSkeleton& skel,
    const AutonomicArousalSnapshot& snap,
    const MammaryMorphConfig& cfg = {},
    SkinFlushVertexField* out_flush_field = nullptr);

/// Optional configuration for `apply_internal_vaginal_tenting_to_mesh`.
struct VaginalTentingMeshConfig {
  bool use_explicit_bounds = false;
  float introitus_y_m = 0.0f;
  float fornix_y_m = 0.085f;
  bool recompute_normals = true;
};

/// Quantitative geometric verification report for `apply_internal_vaginal_tenting_to_mesh`.
struct VaginalTentingMeshReport {
  bool applied = false;
  size_t vertices_modified = 0u;
  size_t non_finite_count = 0u;
  float initial_length_mm = 0.0f;
  float deformed_length_mm = 0.0f;
  float measured_length_gain_01 = 0.0f;
  float initial_proximal_radius_mm = 0.0f;
  float deformed_proximal_radius_mm = 0.0f;
  float measured_proximal_width_gain_01 = 0.0f;
  float initial_distal_lumen_radius_mm = 0.0f;
  float deformed_distal_lumen_radius_mm = 0.0f;
  float measured_distal_lumen_constriction_01 = 0.0f;
  float measured_distal_wall_swelling_mm = 0.0f;
};

/// Physically applies proximal 2/3 vaginal tenting/ballooning & elongation plus distal 1/3 orgasmic-
/// platform swelling/lumen constriction onto an `Organ_Vagina` or `Organ_ReproductiveFemale` mesh.
/// Strictly active ONLY under `BS_EDITION_FULL == 1` (zero-cost no-op when `BS_EDITION_FULL == 0`).
[[nodiscard]] VaginalTentingMeshReport apply_internal_vaginal_tenting_to_mesh(
    anatomy::ProceduralBoneMesh& vagina_mesh,
    const InternalVaginalArousalState& state,
    const VaginalTentingMeshConfig& cfg = {});

}  // namespace bs::physiology
