// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Physiological Hemostasis, Vascular Bleeding Dynamics, Coagulation Cascade,
 * and Wound-to-BioFluid Coupling Engine (`bs::physiology`, C++20).
 *
 * Self-contained physiological solver modeling:
 *   1. Vessel-specific Hagen-Poiseuille hemodynamic bleeding (`Capillary`, `Venule`, `Arteriole`)
 *      with Wiggers/Windkessel cardiac pulsatile arterial waveform (systolic upstroke,
 *      dicrotic incisura & reflection wave, diastolic runoff), Fahraeus-Lindqvist blood
 *      viscosity, orthostatic hydrostatic gravity column, Starling compliant-vein collapse,
 *      and direct manual tamponade / compression.
 *   2. Multi-stage continuous hemostasis and coagulation cascade (0 s -> 3600+ s):
 *      - Phase 1: Reflex myogenic/endothelin vasoconstriction (0..60 s).
 *      - Phase 2: Primary hemostasis platelet adhesion & white thrombus plug (15..240 s).
 *      - Phase 3: Secondary hemostasis thrombin/fibrin polymerization & viscosity gelation
 *                 (90..600 s), with shear-washout resistance on large high-pressure arterioles
 *                 and coagulopathy / anticoagulant modulation (`coagulation_factor`).
 *      - Phase 4: Clot retraction with pale-amber serous plasma exudate weeping, ambient-humidity
 *                 scab desiccation, and periwound inflammatory erythema/edema maturation.
 *      - Mechanical clot disruption (`apply_mechanical_disruption`) with tensile-strength
 *        thresholding and re-bleeding -> secondary re-clotting dynamics.
 *   3. Baroreceptor hemorrhagic compensation (tachycardia & hypotension feedback past 10% TBV).
 *   4. Per-vessel emission packets (`WoundFluidEmissionPacket`) and wound coagulum summaries
 *      (`WoundCoagulumState`) ready for BioFluid PBF emitter coupling and PBR optical shading.
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace bs::physiology {

/// Anatomical vessel class of a transected bleeding site on a wound wall.
enum class BleederVesselKind : uint8_t {
  Capillary = 0u,  // Dermal papillary/subpapillary plexus microvessels (gentle weeping ooze)
  Venule = 1u,     // Post-capillary venule / superficial vein (steady dark maroon flow)
  Arteriole = 2u,  // Cutaneous/subcutaneous arteriole (pulsatile bright crimson jet)
};

/// Fluid species emitted from a bleeding or healing wound site.
enum class WoundFluidKind : uint8_t {
  ArterialBlood = 0u,   // Bright oxygenated crimson pulsatile blood (SpO2 ~ 0.97)
  VenousBlood = 1u,     // Dark deoxygenated maroon steady blood (SpO2 ~ 0.68)
  CapillaryBlood = 2u,  // Mixed dermal plexus blood ooze (SpO2 ~ 0.84)
  ClottingBlood = 3u,   // Viscoelastic tacky fibrin-rich blood / coagulating gel
  SerousExudate = 4u,   // Clear pale-amber plasma/serum expressed during clot retraction
};

/// Macroscopic wound hemostasis lifecycle stage.
enum class HemostasisStage : uint8_t {
  ActiveBleeding = 0u,      // Fresh injury with unimpeded flow
  Vasoconstriction = 1u,    // Phase 1 reflex smooth-muscle lumen narrowing
  PlateletPlug = 2u,        // Phase 2 primary hemostasis platelet aggregation
  FibrinClotting = 3u,      // Phase 3 secondary hemostasis fibrin polymerization & gelation
  HemostasisAchieved = 4u,  // Active hemorrhagic lumens sealed
  ScabMaturing = 5u,        // Phase 4 clot retraction, serous weeping, desiccation & erythema
  Rebleeding = 6u,          // Mechanical clot fracture re-opening hemorrhagic flow
};

/// Returns canonical ASCII name for a `BleederVesselKind`.
[[nodiscard]] const char* bleeder_vessel_kind_name(BleederVesselKind kind) noexcept;

/// Returns canonical ASCII name for a `WoundFluidKind`.
[[nodiscard]] const char* wound_fluid_kind_name(WoundFluidKind kind) noexcept;

/// Returns canonical ASCII name for a `HemostasisStage`.
[[nodiscard]] const char* hemostasis_stage_name(HemostasisStage stage) noexcept;

/// POD specification of one transected vessel site on a wound wall or cavity floor.
struct BleederSiteInput {
  uint32_t site_id = 0u;                           // 0 = auto-assigned sequentially on registration
  BleederVesselKind vessel_kind = BleederVesselKind::Capillary;
  std::array<float, 3> position{0.0f, 0.0f, 0.0f};        // World-space orifice coordinates (m)
  std::array<float, 3> exit_direction{0.0f, 0.0f, 1.0f};  // Outward exit direction (auto-normalized)
  float vessel_radius_mm = 0.03f;                  // Resting uninjured lumen radius r_0 (mm)
  float segment_length_mm = 3.0f;                  // Effective proximal resistance segment L_seg (mm)
  uint32_t microvessel_count = 1u;                 // Parallel vessel cluster multiplier (>= 1)
  float local_perfusion_scale = 1.0f;              // Regional vascularity multiplier [0.2..2.5]
  float elevation_above_heart_m = 0.0f;            // +above heart (m), -below heart (m)
  float arterial_pressure_ratio = 0.72f;           // Fraction of aortic BP reaching local arteriole
  float venous_pressure_mmhg = 12.0f;              // Heart-level baseline venular pressure (mmHg)
  float capillary_pressure_mmhg = 24.0f;           // Heart-level baseline capillary pressure (mmHg)
  float tissue_depth_mm = 1.5f;                    // Depth below epidermis (mm)
};

/// Systemic hemodynamic, coagulation, environmental, and intervention parameters.
struct WoundHemostasisConfig {
  // Cardiovascular baseline (compatible with bs::physiology::SystemicVascularState)
  float heart_rate_bpm = 70.0f;
  float systolic_mmhg = 118.0f;
  float diastolic_mmhg = 74.0f;
  float map_mmhg = 88.7f;                          // If <= 0, derived as DBP + (SBP - DBP) / 3
  float central_venous_pressure_mmhg = 4.5f;
  float total_blood_volume_ml = 4800.0f;           // Adult TBV (~4500 F, ~5200 M)
  float hematocrit_01 = 0.42f;                     // [0.20..0.60] modulates baseline whole-blood viscosity
  float arterial_spo2_01 = 0.97f;                  // Systemic arterial hemoglobin O2 saturation
  float venous_spo2_01 = 0.68f;                    // Local cutaneous venous O2 saturation
  float core_temp_c = 37.0f;                       // Hypothermia (<35 C) impairs enzymatic coagulation

  // Hemostatic & coagulation cascade competence
  float platelet_competency = 1.0f;                // [0.1..1.5] primary hemostasis competence
  float coagulation_factor = 1.0f;                 // [0.1..1.5] secondary cascade (<0.5 = anticoagulated/hemophilic)
  float vasoconstriction_reactivity = 1.0f;        // [0.2..1.5] myogenic/endothelin reflex gain

  // Wound geometry & microclimate
  float wound_cavity_volume_ml = 0.65f;            // Nominal open wound cavity volume (mL)
  float wound_surface_area_cm2 = 2.5f;             // Air-exposed surface area (cm^2)
  float ambient_humidity = 0.45f;                  // [0.05..1.0] controls surface scab desiccation rate
  float ambient_temp_c = 22.0f;                    // Ambient air temperature (C)
  float gravity_g = 1.0f;                          // [0.0..3.0] 0-G eliminates hydrostatic head
  bool supine_posture = false;                     // True removes vertical hydrostatic column

  // Dynamic external interventions
  float external_compression_mmhg = 0.0f;          // Direct manual tamponade / dressing pressure (mmHg)
  float elevation_offset_m = 0.0f;                 // Global limb elevation offset added to site elevation (m)
  float max_substep_dt_s = 0.20f;                  // Internal ODE integration substep limit (s)
};

/// Real-time per-site fluid emission packet for BioFluid PBF coupling and PBR optical shading.
struct WoundFluidEmissionPacket {
  uint32_t site_id = 0u;
  BleederVesselKind vessel_kind = BleederVesselKind::Capillary;
  std::array<float, 3> position{0.0f, 0.0f, 0.0f};
  std::array<float, 3> exit_direction{0.0f, 0.0f, 1.0f};
  float orifice_radius_m = 0.0f;                   // Instantaneous effective lumen radius (m)
  float flow_rate_ml_s = 0.0f;                     // Instantaneous volumetric flow Q(t) (mL/s)
  float exit_speed_m_s = 0.0f;                     // Jet / ooze exit velocity (m/s)
  WoundFluidKind fluid_kind = WoundFluidKind::CapillaryBlood;
  float effective_viscosity_pa_s = 0.0039f;        // Liquid ~0.004 -> fibrin gel 0.5..30 Pa*s; serum ~0.0013
  float extensional_relaxation_s = 0.004f;         // Viscoelastic relaxation tau_E (s) for tacky stringing
  float oxygenation_spo2 = 0.84f;                  // ~0.97 arterial, ~0.68 venous, ~0.35 aged clot
  std::array<float, 3> linear_albedo_rgb{0.28f, 0.015f, 0.015f};
  float optical_roughness = 0.04f;                 // ~0.04 wet blood -> ~0.16 fibrin gel -> ~0.68 matte scab
  float driving_pressure_mmhg = 0.0f;              // Effective transmural driving pressure delta_P_eff (mmHg)
  bool bleeding_stopped = false;                   // True once active red-blood lumen is sealed
  bool is_serous_exudate = false;                  // True when packet represents retraction serous weeping
};

/// Read-only per-vessel internal hemostasis diagnostics snapshot.
struct VesselHemostasisSnapshot {
  uint32_t site_id = 0u;
  BleederVesselKind vessel_kind = BleederVesselKind::Capillary;
  float vasoconstriction_01 = 0.0f;
  float platelet_plug_01 = 0.0f;
  float thrombin_activity_01 = 0.0f;
  float fibrin_network_01 = 0.0f;
  float effective_occlusion_01 = 0.0f;
  float clot_tensile_strength_01 = 0.0f;
  float shear_washout_01 = 0.0f;
  float effective_radius_mm = 0.0f;
  float flow_rate_ml_s = 0.0f;
  bool bleeding_stopped = false;
  bool rebleeding_active = false;
};

/// Wound-wide coagulum, healing maturation, optical surface, and baroreflex telemetry summary.
struct WoundCoagulumState {
  float total_blood_loss_ml = 0.0f;
  float instantaneous_flow_ml_s = 0.0f;            // Active hemorrhagic blood flow (excludes serous exudate)
  float serous_exudate_flow_ml_s = 0.0f;           // Clear plasma/serum micro-weeping rate (mL/s)
  float total_serous_exudate_ml = 0.0f;            // Cumulative serous exudate expressed (mL)
  float clot_volume_ml = 0.0f;                     // Coagulum volume retained inside wound cavity (mL)
  float clot_fill_fraction = 0.0f;                 // [0..1] wound cavity fill ratio
  float fibrin_maturity = 0.0f;                    // [0..1] secondary fibrin cross-linking maturity
  float clot_retraction_01 = 0.0f;                 // [0..1] actin-myosin clot retraction progress
  float clot_tensile_strength_01 = 0.0f;           // [0..1] resistance to mechanical disruption
  float scab_dryness = 0.0f;                       // [0..1] 0 = wet glossy blood, 1 = matte dry crust
  float periwound_erythema = 0.0f;                 // [0..1] inflammatory hyperemic margin halo
  float periwound_edema_mm = 0.0f;                 // Local margin swelling elevation (mm)
  float pool_viscosity_pa_s = 0.0039f;             // Effective dynamic viscosity of wound pool (Pa*s)
  float pool_extensional_relaxation_s = 0.004f;    // Viscoelastic stringing relaxation of wound pool (s)
  std::array<float, 3> coagulum_albedo_rgb{0.18f, 0.013f, 0.014f};
  float coagulum_roughness = 0.04f;                // ~0.04 wet -> ~0.16 fibrin gel -> ~0.68 dried scab
  HemostasisStage hemostasis_stage = HemostasisStage::ActiveBleeding;

  // Baroreceptor systemic compensation & live cardiovascular operating point
  float hemodynamic_hr_delta_bpm = 0.0f;           // Reflex tachycardia when blood loss > 10% TBV
  float hemodynamic_map_delta_mmhg = 0.0f;         // MAP drop under uncompensated hemorrhage
  float effective_heart_rate_bpm = 70.0f;
  float effective_systolic_mmhg = 118.0f;
  float effective_diastolic_mmhg = 74.0f;
  float effective_map_mmhg = 88.7f;
  float blood_loss_fraction_01 = 0.0f;
  bool all_vessels_sealed = false;
};

/// Complete single-frame output coupling physiology to BioFluid PBF and rendering.
struct WoundHemostasisFrame {
  float simulation_time_s = 0.0f;
  float cardiac_phase_01 = 0.0f;
  float arterial_pulse_01 = 0.0f;
  WoundCoagulumState coagulum{};
  std::vector<WoundFluidEmissionPacket> emissions;
};

/// Evaluates normalized Wiggers/Windkessel arterial pressure pulse contour w(phi) in [0, 1].
/// Features steep systolic upstroke (peak at phi ~ 0.16), dicrotic incisura (phi ~ 0.34),
/// reflected dicrotic wave (phi ~ 0.39), and exponential diastolic runoff (mean ~ 0.34).
[[nodiscard]] float evaluate_arterial_pulse_waveform(float cardiac_phase_01) noexcept;

/// Evaluates whole-blood dynamic viscosity (Pa*s) incorporating hematocrit, core temperature,
/// and the microvascular Fahraeus-Lindqvist reduction for narrow vessel lumens.
[[nodiscard]] float evaluate_blood_viscosity_pa_s(
    float hematocrit_01,
    float core_temp_c,
    float vessel_radius_mm) noexcept;

/// Computes exact laminar Hagen-Poiseuille volumetric flow rate Q (mL/s):
///   Q = (pi * delta_P * r^4) / (8 * mu * L)
[[nodiscard]] float evaluate_hagen_poiseuille_flow_ml_s(
    float delta_p_mmhg,
    float radius_mm,
    float viscosity_pa_s,
    float length_mm) noexcept;

/// Constructs a physiologically calibrated `BleederSiteInput` with realistic defaults for `kind`.
[[nodiscard]] BleederSiteInput make_default_bleeder_site(
    BleederVesselKind kind,
    const std::array<float, 3>& position = {0.0f, 0.0f, 0.0f},
    const std::array<float, 3>& exit_direction = {0.0f, 0.0f, 1.0f},
    float elevation_above_heart_m = 0.0f) noexcept;

/// Stateful multi-vessel vascular bleeding, coagulation cascade, and wound maturation solver.
class WoundHemostasisSolver {
 public:
  explicit WoundHemostasisSolver(const WoundHemostasisConfig& config = {}) noexcept;

  /// Replaces global physiological/environmental configuration (sanitizes ranges safely).
  void set_config(const WoundHemostasisConfig& config) noexcept;
  [[nodiscard]] const WoundHemostasisConfig& config() const noexcept { return config_; }

  /// Dynamic mid-simulation intervention and systemic parameter updates.
  void set_external_compression_mmhg(float pressure_mmhg) noexcept;
  void set_elevation_offset_m(float delta_h_m) noexcept;
  void set_systemic_hemodynamics(
      float heart_rate_bpm,
      float systolic_mmhg,
      float diastolic_mmhg,
      float cvp_mmhg = 4.5f) noexcept;
  void set_coagulation_profile(float platelet_competency, float coagulation_factor) noexcept;
  void set_ambient_environment(float ambient_humidity, float ambient_temp_c = 22.0f) noexcept;

  /// Registers a transected bleeding site and returns its assigned `site_id`.
  uint32_t add_bleeder_site(const BleederSiteInput& site);

  /// Removes all registered bleeder sites and resets wound simulation state.
  void clear_bleeder_sites() noexcept;

  /// Resets elapsed time, coagulation states, and cumulative blood loss while keeping sites/config.
  void reset_simulation() noexcept;

  /// Advances hemostasis, coagulation, clot retraction, scab drying, and baroreflex by `dt_s` (s).
  /// When `dt_s <= 0`, evaluates and returns the instantaneous frame without advancing time.
  [[nodiscard]] WoundHemostasisFrame step(float dt_s);

  /// Evaluates the current instantaneous output frame without advancing simulation time.
  [[nodiscard]] WoundHemostasisFrame evaluate_current_frame() const;

  /// Applies mechanical joint stretch or wiping stress (`strain_or_wipe_intensity` in [0..1+]).
  /// Fractures immature/weaker platelet-fibrin plugs and re-initiates active bleeding (`Rebleeding`)
  /// when applied stress exceeds the clot's current tensile resistance.
  /// Returns true if at least one vessel clot was disrupted into active re-bleeding.
  bool apply_mechanical_disruption(float strain_or_wipe_intensity) noexcept;

  [[nodiscard]] size_t bleeder_count() const noexcept { return vessels_.size(); }
  [[nodiscard]] float simulation_time_s() const noexcept { return sim_time_s_; }
  [[nodiscard]] float cardiac_phase_01() const noexcept { return cardiac_phase_01_; }
  [[nodiscard]] const WoundCoagulumState& coagulum_state() const noexcept { return coagulum_; }
  [[nodiscard]] std::vector<VesselHemostasisSnapshot> vessel_snapshots() const;

 private:
  struct VesselState {
    BleederSiteInput spec{};
    float injury_age_s = 0.0f;
    float vasoconstriction_01 = 0.0f;
    float vc_reflex_gain = 1.0f;
    float platelet_plug_01 = 0.0f;
    float thrombin_activity_01 = 0.0f;
    float fibrin_network_01 = 0.0f;
    float effective_occlusion_01 = 0.0f;
    float clot_tensile_strength_01 = 0.0f;
    float shear_washout_01 = 0.0f;
    float effective_radius_mm = 0.03f;
    float last_driving_pressure_mmhg = 0.0f;
    float last_flow_ml_s = 0.0f;
    float last_exit_speed_m_s = 0.0f;
    float initial_peak_flow_ml_s = 0.0f;
    float rebleed_grace_s = 0.0f;
    bool bleeding_stopped = false;
    bool rebleeding_active = false;
  };

  struct VesselHydraulics {
    float intraluminal_pressure_mmhg = 0.0f;
    float driving_pressure_mmhg = 0.0f;
    float effective_radius_mm = 0.0f;
    float lumen_viscosity_pa_s = 0.0039f;
    float flow_rate_ml_s = 0.0f;
    float exit_speed_m_s = 0.0f;
    float shear_washout_01 = 0.0f;
    float tamponade_boost = 1.0f;
  };

  void sanitize_config() noexcept;
  void update_baroreceptor_hemodynamics() noexcept;
  [[nodiscard]] VesselHydraulics evaluate_vessel_hydraulics(
      const VesselState& v,
      float pulse_01) const noexcept;
  void substep_internal(float dt_s) noexcept;
  void refresh_coagulum_summary(float pulse_01, float serous_flow_ml_s) noexcept;
  [[nodiscard]] WoundFluidEmissionPacket build_emission_packet(
      const VesselState& v,
      float pulse_01,
      float site_serous_ml_s) const noexcept;

  WoundHemostasisConfig config_{};
  std::vector<VesselState> vessels_;
  WoundCoagulumState coagulum_{};
  uint32_t next_site_id_ = 1u;
  float sim_time_s_ = 0.0f;
  float cardiac_phase_01_ = 0.0f;
  float last_serous_flow_ml_s_ = 0.0f;
};

}  // namespace bs::physiology
