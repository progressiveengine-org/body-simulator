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

/// Quantitative audit report of systemic muscle-vs-bone cortical penetration across the skeleton.
struct MuscleBonePenetrationReport {
  size_t total_belly_verts = 0u;        // Mid-belly & aponeurotic vertices audited (excludes tendon entheses)
  size_t penetrating_verts = 0u;        // Vertices intruding below bone cortical clearance
  float max_penetration_mm = 0.0f;      // Worst single-vertex cortical intrusion depth (mm)
  float p99_penetration_mm = 0.0f;      // 99th-percentile intrusion depth among penetrating vertices (mm)
  float worst_component_pen_pct = 0.0f; // Worst localized per-component bone intrusion rate (%)
  size_t flagged_components = 0u;       // Distinct components with localized bone piercing (>18% of >=24 verts)
  std::string worst_muscle_part;        // Region mesh containing worst intrusion
  std::string worst_bone_part;          // Penetrated bone (e.g. "Rib6_L", "Clavicula_R", "Pelvis_R")
  std::array<float, 3> worst_pos_m{};   // World position of worst intrusion (m)
};

/// Quantitative audit report of systemic muscle-vs-muscle & muscle-vs-fascia interpenetration.
struct MuscleMuscleContactReport {
  size_t total_audited_verts = 0u;         // Muscle belly & fascia vertices checked against neighboring components
  size_t interpenetrating_verts = 0u;      // Vertices intruding inside another muscle or piercing overlying fascia
  size_t fascia_pierce_verts = 0u;         // Same-facing muscle vertices poking outward through overlying fascia (e.g. ITB)
  float max_interpenetration_mm = 0.0f;    // Worst inter-muscle or fascia-pierce depth (mm)
  float p99_interpenetration_mm = 0.0f;    // 99th-percentile overlap depth among colliding vertices (mm)
  float worst_component_overlap_pct = 0.0f;// Worst localized per-component overlap rate (%)
  size_t flagged_components = 0u;          // Components with localized high overlap (>30% of >=24 verts)
  size_t distinct_components = 0u;         // Number of distinct connected muscle/fascia bodies audited
  std::string worst_muscle_part;
};

/// Single bilaterally asymmetric muscle component flagged by the symmetry validator.
struct BilateralSymmetryViolation {
  std::string region_part;
  size_t component_verts = 0u;
  float centroid_asym_mm = 0.0f;
  float span_asym_mm = 0.0f;
  std::array<float, 3> centroid_m{};
};

/// Systemic bilateral L/R mirror symmetry audit across facial and perineal musculature.
struct BilateralSymmetryReport {
  size_t audited_paired_components = 0u;
  size_t asymmetric_components = 0u;
  float max_centroid_asym_mm = 0.0f;
  float max_span_asym_mm = 0.0f;
  std::vector<BilateralSymmetryViolation> violations;
};

/// Whole-myology mesh manifold, finite-coordinate, and non-degenerate triangle validator.
struct MeshTopologyAuditReport {
  size_t total_parts = 0u;
  size_t total_verts = 0u;
  size_t total_tris = 0u;
  size_t non_finite_verts = 0u;
  size_t out_of_bounds_indices = 0u;
  size_t degenerate_tris = 0u;
  size_t bad_normal_verts = 0u;
  size_t non_manifold_edges = 0u;
};

/// Single detached, levitating, or unanchored muscle/fascia component flagged by the engine validator.
struct MuscleAttachmentViolation {
  std::string region_part;          // Region mesh containing the component (e.g. "Muscles_HeadNeck")
  size_t component_verts = 0u;      // Vertex count of this connected component
  float origin_gap_mm = 0.0f;       // Distance from proximal end (u<=0.12) to nearest bone or attached muscle
  float insertion_gap_mm = 0.0f;    // Distance from distal end (u>=0.88) to nearest bone or attached muscle
  float p95_support_gap_mm = 0.0f;  // 95th-percentile distance of component to nearest bone/muscle support
  std::array<float, 3> centroid_m{};
};

/// Systemic engine audit verifying EVERY muscle component is anchored at BOTH ends (no levitating sheets!).
struct MuscleAttachmentAuditReport {
  size_t total_components = 0u;
  size_t detached_components = 0u;
  size_t head_detached_components = 0u;
  float max_origin_gap_mm = 0.0f;
  float max_insertion_gap_mm = 0.0f;
  float max_head_p95_float_mm = 0.0f;
  std::vector<MuscleAttachmentViolation> violations;
};

/// Audits all muscle mid-belly & deep-fascia vertices in `skel` against the full live CT bone cortex
/// using true nearest-surface signed distance + per-component localized piercing detection.
[[nodiscard]] MuscleBonePenetrationReport audit_muscle_bone_clearance(
    const ProceduralSkeleton& skel, float clearance_tol_mm = 0.0f, bool emit_stderr_warnings = false);

/// Audits all distinct muscle/fascia components in `skel` for opposing-face volumetric overlap,
/// same-facing fascia piercing (e.g. Vastus Lateralis through Iliotibial Band), and per-component worst overlap.
[[nodiscard]] MuscleMuscleContactReport audit_muscle_muscle_interpenetration(
    const ProceduralSkeleton& skel, float overlap_tol_mm = 1.0f, bool emit_stderr_warnings = false);

/// Audits bilateral L/R mirror symmetry across paired facial (`Muscles_HeadNeck`) and perineal
/// (`Muscles_HipThigh`) muscle components, flagging shifts or asymmetric bone anchors on stderr.
[[nodiscard]] BilateralSymmetryReport audit_bilateral_symmetry(
    const ProceduralSkeleton& skel, float max_asym_mm = 4.5f, bool emit_stderr_warnings = true);

/// Audits finite coordinates, unit normals, valid indices, degenerate triangles, and manifold edge valence
/// across all `Muscles_*` parts in `skel`.
[[nodiscard]] MeshTopologyAuditReport audit_mesh_manifold_topology(
    const ProceduralSkeleton& skel, bool emit_stderr_warnings = true);

/// Systemic hard engine attachment & levitation audit across every connected muscle/fascia component:
/// flags any component whose origin or insertion fails to contact bone or an interdigitating muscle/fascia,
/// or whose facial belly levitates unsupported in mid-air (`emit_stderr_warnings = true` logs hard warnings).
[[nodiscard]] MuscleAttachmentAuditReport audit_muscle_attachments(
    const ProceduralSkeleton& skel,
    float max_endpoint_gap_mm = 4.5f,
    float max_head_float_mm = 7.5f,
    bool emit_stderr_warnings = true);

/// Systemic whole-skeleton cortical clearance resolver: detects any muscle mid-belly or aponeurosis
/// vertex intruding into bone cortex (ribs, sternum, clavicles, scapula, skull, limb shafts) and
/// smoothly lifts it outward along the shortest bone escape direction with Laplacian smoothing.
size_t resolve_muscle_bone_penetrations(
    ProceduralSkeleton& skel, float min_clearance_mm = 1.4f, int iterations = 3);

/// Systemic muscle-vs-muscle fascial contact resolver: detects vertices of distinct muscles
/// interpenetrating each other (from sheet overlap, contraction bulging, or joint flexion) and
/// smoothly separates them onto a clean shared intermuscular fascial plane.
size_t resolve_muscle_muscle_contacts(
    ProceduralSkeleton& skel, float target_gap_mm = 0.5f, int iterations = 2);

/// Convenience helper: appends all generated muscle/fascia meshes directly into `skel.parts`
/// and runs the systemic muscle-vs-bone cortical clearance solver.
MuscleAssemblyResult attach_muscles_to_skeleton(
    ProceduralSkeleton& skel, const BodyGenome& genome, const MuscleBuildOptions& opts = {});

/// Parses CLI/UI strings ("all", "head", "trunk", "upper", "hip", "lower") into a region mask.
[[nodiscard]] MuscleRegionMask parse_muscle_region_mask(std::string_view token) noexcept;

/// Parses CLI/UI activation preset strings ("relaxed", "bicep_flex", "jaw_clench", "athletic", "running", "fatigued").
[[nodiscard]] MuscleActivationPreset parse_muscle_activation_preset(std::string_view token) noexcept;

}  // namespace bs::anatomy
