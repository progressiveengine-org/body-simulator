// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase 3.3: Adult Human Volumetric Skeletal Muscles, Tendons & Deep Fasciae (`MuscleSystem`).
 *
 * Procedurally synthesizes anatomical volumetric skeletal muscle bellies, glistening Type-I
 * collagen tendons (MTJ transitions), and aponeurotic deep fasciae (Iliotibial band,
 * Thoracolumbar fascia, Linea alba, Plantar aponeurosis) anchored 100% dynamically onto live
 * CT bone surface enthesis projections — zero hardcoded world coordinates and strict `morph=1`
 * fixed topology across adult ages 18-95, sexes, statures, and SMMI body compositions.
 *
 * Biomechanical & Soft-Tissue Dynamics Engine:
 *   - Hill-type 3-element Muscle-Tendon Unit (MTU) force-length-velocity + passive ECM curve
 *     (Zajac 1989; Millard et al. 2013; Lieber & Friden 2000 specific tension ~32 N/cm^2)
 *   - Age-coupled sarcopenia & BodyGenome SMMI PCSA scaling (Lexell 1995; Janssen et al. 2000)
 *   - Constant-volume radial muscle belly bulging during active contraction (`1 / sqrt(L_norm)`)
 *   - Xia & Frey Law (2008) 3-compartment motor-unit fatigue & recovery model (slow vs fast fibers)
 *   - Activation-stiffened 2nd-order Kelvin-Voigt soft-tissue belly jiggle/compliance oscillator
 */
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "anatomy/skeleton_mesh.h"
#include "core/body_params.h"

namespace bs::anatomy {

enum class MuscleRegionMask : uint32_t {
  None      = 0u,
  HeadNeck  = 1u << 0u,  // Temporalis, Masseter, Sternocleidomastoid, Splenius capitis, Scalenes
  TrunkCore = 1u << 1u,  // Pectoralis Major, Serratus Anterior, Rectus Abdominis + Linea Alba, Obliques, Trapezius, Latissimus, Erector Spinae, Thoracolumbar Fascia
  UpperLimb = 1u << 2u,  // Deltoid (3 heads), Rotator Cuff, Teres Major, Biceps (2 heads), Brachialis, Triceps (2 heads), Brachioradialis, Forearm Flexor/Extensor
  HipThigh  = 1u << 3u,  // Gluteus Maximus/Medius, Iliopsoas, TFL + Iliotibial Band, Sartorius, Quadriceps (4 heads), Adductors, Gracilis, Hamstrings
  LowerLeg  = 1u << 4u,  // Gastrocnemius (Med/Lat) + Soleus -> Achilles Tendon, Tibialis Anterior, Fibularis Longus, EDL, Plantar Aponeurosis
  All       = 0x1Fu,
};

[[nodiscard]] inline constexpr MuscleRegionMask operator|(MuscleRegionMask a, MuscleRegionMask b) noexcept {
  return static_cast<MuscleRegionMask>(static_cast<uint32_t>(a) | static_cast<uint32_t>(b));
}
[[nodiscard]] inline constexpr bool has_muscle_region(MuscleRegionMask mask, MuscleRegionMask bit) noexcept {
  return (static_cast<uint32_t>(mask) & static_cast<uint32_t>(bit)) != 0u;
}

enum class MuscleActivationPreset : uint8_t {
  Relaxed = 0,          // Standing postural resting tone (~0.04-0.10 activation)
  BicepCurlFlex = 1,    // Peak right/bilateral Biceps & Brachialis concentric flex + forearm grip
  JawClenchBite = 2,    // Maximal bilateral Masseter + Temporalis jaw clench (~700-950 N bite force!)
  AthleticFullFlex = 3, // Full-body high isometric contraction showing constant-volume belly bulging
  RunningStride = 4,    // Dynamic gait propulsion: Quadriceps, Gluteus Maximus, Gastrocnemius-Soleus peak
  FatiguedStrain = 5,   // Sustained high-load metabolic fatigue (Xia-Frey-Law M_F > 0.65) + hyperemic tissue shift
};

struct MuscleBuildOptions {
  MuscleRegionMask regions = MuscleRegionMask::All;
  MuscleActivationPreset preset = MuscleActivationPreset::Relaxed;
  bool include_fasciae = true;
  float global_activation_override = -1.0f;  // >= 0 overrides preset activation [0.0..1.0]
  float global_fatigue_override = -1.0f;     // >= 0 overrides preset fatigue [0.0..1.0]
  float strain_probe_l_norm = 1.0f;          // Normalized fiber length probe for Hill MTU evaluation [0.55..1.55]
  float velocity_probe_norm = 0.0f;          // Normalized contraction velocity (-1 concentric .. +1 eccentric)
};

/// Quantitative Hill 3-element MTU, Xia-Frey-Law fatigue, and soft-tissue jiggle state for one muscle/aponeurosis.
struct MuscleMechanicalState {
  std::string name;
  std::string ta2_code;
  std::string latin_name;
  std::string bone_origin;
  std::string bone_insertion;
  MuscleRegionMask region = MuscleRegionMask::TrunkCore;
  BoneMaterialKind primary_material = BoneMaterialKind::SkeletalMuscleBelly;
  bool is_aponeurosis = false;

  // Architectural & anatomical parameters
  float rest_mtu_length_mm = 0.0f;         // Total origin-to-insertion path length along bone wrap
  float optimal_fiber_length_mm = 0.0f;    // Optimal sarcomere fiber length (L_opt)
  float tendon_slack_length_mm = 0.0f;     // Series-elastic tendon slack length (L_t0)
  float pennation_angle_deg = 0.0f;        // Muscle fiber pennation angle (alpha)
  float pcsa_cm2 = 0.0f;                   // Effective physiological cross-sectional area after SMMI/age/sex scaling
  float slow_twitch_fraction = 0.50f;      // Type-I oxidative fiber fraction (0..1); higher = slower fatigue

  // Hill 3-element biomechanical state
  float max_isometric_force_n = 0.0f;      // F_max = PCSA * specific_tension * age_quality
  float activation = 0.05f;                // Neural drive a in [0..1]
  float norm_fiber_length = 1.0f;          // L_f / L_opt
  float norm_fiber_velocity = 0.0f;        // v_f / v_max (- concentric shortening, + eccentric lengthening)
  float active_force_n = 0.0f;             // Active cross-bridge contractile force projected through cos(pennation)
  float passive_force_n = 0.0f;            // Passive parallel-elastic (titin + ECM) restoring force
  float total_tendon_force_n = 0.0f;       // Total force transmitted to bony insertion enthesis
  float belly_bulge_ratio = 1.0f;          // Constant-volume radial expansion ratio (~1 / sqrt(L_norm))

  // Xia & Frey Law (2008) 3-compartment motor unit fatigue state (M_R + M_A + M_F = 1.0)
  float compartment_resting = 0.95f;
  float compartment_active = 0.05f;
  float compartment_fatigued = 0.0f;       // Effective fatigue level [0..1]

  // Activation-stiffened Kelvin-Voigt soft-tissue belly jiggle oscillator (normal to fiber axis)
  float belly_mass_kg = 0.25f;
  float jiggle_stiffness_npm = 420.0f;     // Base relaxed transversal tissue stiffness (N/m)
  float jiggle_disp_m = 0.0f;              // Instantaneous soft-tissue displacement (m)
  float jiggle_vel_mps = 0.0f;             // Instantaneous soft-tissue velocity (m/s)
};

/// Full output of `MuscleSystem`: watertight fixed-topology meshes + quantitative MTU diagnostics.
struct MuscleAssemblyResult {
  std::vector<ProceduralBoneMesh> meshes;      // Grouped by anatomical region (fixed morph=1 topology per region!)
  std::vector<MuscleMechanicalState> states;   // Per-muscle quantitative Hill MTU & fatigue diagnostics
  uint32_t total_muscles_built = 0u;
  uint32_t active_muscle_count = 0u;
  uint32_t aponeurosis_count = 0u;
  float smmi_hypertrophy_scale = 1.0f;         // Cross-sectional scale from BodyGenome SMMI
  float age_sarcopenia_factor = 1.0f;          // Lexell/Janssen adult age strength retention (1.0 at 23y -> ~0.62 at 85y)
  float total_muscle_volume_cm3 = 0.0f;        // Estimated modeled skeletal muscle volume
  float bilateral_jaw_bite_force_n = 0.0f;     // Combined bilateral Masseter + Temporalis bite force at current activation
};

/// Evaluates the Hill 3-element MTU force (active + passive, projected through cos(pennation)) in Newtons.
[[nodiscard]] float evaluate_hill_muscle_force_n(
    const MuscleMechanicalState& st,
    float norm_fiber_length,
    float norm_fiber_velocity,
    float activation,
    float ecm_collagen_factor = 1.0f,
    float* out_active_n = nullptr,
    float* out_passive_n = nullptr) noexcept;

/// Advances the Xia & Frey Law (2008) 3-compartment muscle fatigue model by `dt_s` seconds under `target_load` [0..1].
void step_muscle_fatigue(
    MuscleMechanicalState& st, float target_load, float dt_s) noexcept;

/// Advances the activation-stiffened Kelvin-Voigt soft-tissue belly jiggle oscillator by `dt_s` seconds
/// under transverse skeletal acceleration `transverse_accel_mps2`.
void step_muscle_jiggle_dynamics(
    MuscleMechanicalState& st, float transverse_accel_mps2, float dt_s) noexcept;

/// Synthesizes live bone-anchored 3D volumetric skeletal muscles, tendons, and deep fasciae directly onto `skel`
/// (`100% morph=1` topological invariance across all adult morphs, sexes, ages, SMMI, and activation states).
[[nodiscard]] MuscleAssemblyResult build_skeleton_muscles_and_fasciae(
    const ProceduralSkeleton& skel, const BodyGenome& genome, const MuscleBuildOptions& opts = {});

/// Convenience helper: appends all generated muscle/fascia meshes directly into `skel.parts`.
MuscleAssemblyResult attach_muscles_to_skeleton(
    ProceduralSkeleton& skel, const BodyGenome& genome, const MuscleBuildOptions& opts = {});

/// Parses CLI/UI strings ("all", "head", "trunk", "upper", "hip", "lower") into a region mask.
[[nodiscard]] MuscleRegionMask parse_muscle_region_mask(std::string_view token) noexcept;

/// Parses CLI/UI activation preset strings ("relaxed", "bicep_flex", "jaw_clench", "athletic", "running", "fatigued").
[[nodiscard]] MuscleActivationPreset parse_muscle_activation_preset(std::string_view token) noexcept;

}  // namespace bs::anatomy
