// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Anatomical Oral Saliva, Sublingual Meniscus, Inter-Labial / Tongue-Palate Viscoelastic
 * Strands, Micro-Bubbles, Oropharyngeal Swallowing & Drool Physics Engine (`bs::anatomy`,
 * C++20/C++23, strictly adults 18-95y).
 *
 * Universal physiological module compiling cleanly in both BS_EDITION_FULL=1 and BS_EDITION_FULL=0.
 *
 * Subsystems implemented:
 *   1. 3-Gland Salivary Secretion & MUC5B/MUC7 Mucin Rheology (`SalivaryGlandState`):
 *      - Parotid (serous, watery, amylase-rich, high stimulated reserve),
 *      - Submandibular (mixed serous-mucous via Wharton's ducts),
 *      - Sublingual (mucin-rich MUC5B/MUC7 governing viscoelastic spinnbarkeit & relaxation),
 *      - Minor labial/buccal glands, coupled directly with `bs::BioFluidKind::Saliva` and
 *        `bs::physics::BioFluidRheology`.
 *   2. Sublingual Floor-of-Mouth Pool & Gravity-Aligned Concave Meniscus:
 *      - Continuous pool volume tracking (`residual_film_ml` to posture-dependent lip-dam cap),
 *      - Watertight 3D horseshoe/sublingual basin pool mesh (`BioFluid_OralSublingualPool`)
 *        with exact gravity-tilted free surface and concave capillary meniscus rim,
 *      - Automatic and manual oropharyngeal swallowing cycle (~0.8 s clearance to residual film).
 *   3. Viscoelastic Inter-Labial, Commissure, Inter-Dental & Tongue-to-Palate Saliva Strands:
 *      - Driven directly by `bs::physics::BioFluidSolver` (`BioFluidFilament`) attached to live
 *        posed `OralSalivaLandmarks` (commissures, inner lip wet border, dental cusps, tongue
 *        tip/dorsum, hard palate rugae),
 *      - Catenary gravity sag, Entov-Hinch elastocapillary waist thinning, and Plateau-Rayleigh
 *        snap-off past mucin-dependent spinnbarkeit (15-55 mm).
 *   4. Salivary Micro-Bubbles & Commissure Froth (`SalivaMicroBubble`):
 *      - Mucin-stabilized translucent micro-bubbles (radius 0.25-1.60 mm) along L/R commissures,
 *        sublingual meniscus rim, and tongue-gingiva sulcus with dynamic pop/reform cycles.
 *   5. Lip Overflow, Chin Rivulets & Pendant Drool Threads (`BioFluidSolver` PBF + thin-film):
 *      - Posture-dependent lower-lip overflow feeding a registered lower-lip/chin skin mesh,
 *      - Downward Nusselt shear-thinning chin rivulets, mental-overhang droplet detachment,
 *        pendant viscoelastic drool filaments, and floor/chest puddles with exact volume balance.
 *   6. Wet Enamel / Tongue / Lip Wet-Dry Line Gloss Mask (`OralWetnessProfile`) & 4 Ready-to-Render
 *      `ProceduralBoneMesh` outputs (`BioFluid_OralSublingualPool`, `BioFluid_OralSalivaStrands`,
 *      `BioFluid_OralMicroBubbles`, `BioFluid_OralDroolFlow`).
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "anatomy/skeleton_mesh.h"
#include "core/biofluid_catalog.h"
#include "physics/biofluid_pbf_solver.h"
#include "render/biofluid_optics.h"

namespace bs::anatomy {

/// Anatomical bridging site for viscoelastic oral saliva strands.
enum class SalivaStrandSite : uint8_t {
  CommissureLeft = 0u,
  CommissureRight = 1u,
  InterLabial = 2u,
  InterDental = 3u,
  TonguePalate = 4u,
};

/// Anatomical distribution zone for mucin-stabilized salivary micro-bubbles.
enum class MicroBubbleZone : uint8_t {
  CommissureLeft = 0u,
  CommissureRight = 1u,
  SublingualMeniscusRim = 2u,
  TongueGingivaSulcus = 3u,
};

/// Physiological, postural, and solver configuration for `OralSalivaSystem`.
struct OralSalivaConfig {
  // Secretory and systemic physiology (strictly adults 18-95y)
  float stimulation_01 = 0.15f;        // [0..1] basal ~0.35 mL/min -> stimulated ~4.5 mL/min
  float hydration_01 = 0.85f;          // [0..1] systemic hydration (0=xerostomia .. 1=euhydrated)
  float age_years = 30.0f;             // Adult age clamped strictly to [18..95] years
  float mucin_richness_01 = 0.50f;     // [0..1] MUC5B/MUC7 concentration & strand elasticity

  // Optional per-gland physiological/clinical scaling multipliers (default 1.0 = normal adult)
  float parotid_scale = 1.0f;          // Serous watery amylase-rich parotid multiplier
  float submandibular_scale = 1.0f;    // Mixed serous-mucous submandibular multiplier
  float sublingual_scale = 1.0f;       // High-mucin viscoelastic sublingual multiplier
  float minor_gland_scale = 1.0f;      // Minor labial/buccal mucosal gland multiplier

  // Oral articulation and head posture
  float jaw_open_deg = 0.0f;           // [0..42] deg mandibular depression about TMJ
  float lip_parting_mm = 0.0f;         // [0..38] mm explicit inter-labial vertical aperture
  bool couple_lips_to_jaw = true;      // Naturally parts lips when jaw opens wide
  float tongue_protrusion_01 = 0.0f;   // [0..1] anterior lingual protrusion
  float tongue_palate_gap_mm = 0.0f;   // [0..25] mm tongue dorsum separation from hard palate
  float head_pitch_deg = 0.0f;         // [-45..60] deg (+ = nodding forward/down -> drool)
  float head_roll_deg = 0.0f;          // [-45..45] deg (+ = tilting toward anatomical Left +X)

  // Swallowing and sublingual pool mechanics
  bool auto_swallow_enabled = true;    // Automatic oropharyngeal swallow above threshold
  float swallow_threshold_ml = 1.35f;  // Spontaneous swallow bolus trigger (mL)
  float residual_film_ml = 0.25f;      // Post-swallow thin residual oral film (mL)
  float swallow_duration_s = 0.80f;    // Oropharyngeal bolus clearance duration (s)

  // Environmental floor and solver options
  float floor_y_m = -0.91f;            // Floor/chest catch plane height (m, Y-up)
  float chin_wettability_01 = 0.76f;   // Lower lip & chin dermal wettability [0..1]
  bool enable_micro_bubbles = true;    // Procedural commissure & meniscus-rim micro-bubbles
  bool enable_drool_pbf = true;        // Coupled BioFluidSolver chin rivulets & floor drool
  uint32_t seed = 202607u;             // Deterministic PRNG seed for micro-bubble lifecycle
  uint32_t thread_count = 0u;          // 0=auto parallel, 1=serial, >1=explicit worker count
};

/// Evaluated 3-gland + minor gland salivary secretion rates and viscoelastic mucin rheology.
struct SalivaryGlandState {
  float parotid_ml_per_min = 0.07f;
  float submandibular_ml_per_min = 0.23f;
  float sublingual_ml_per_min = 0.028f;
  float minor_labial_buccal_ml_per_min = 0.024f;
  float total_secretion_ml_per_min = 0.352f;
  float total_secretion_ml_per_s = 0.00587f;

  float parotid_fraction_01 = 0.20f;
  float submandibular_fraction_01 = 0.65f;
  float sublingual_fraction_01 = 0.08f;
  float minor_fraction_01 = 0.07f;

  float mucin_fraction_01 = 0.35f;          // [0..1] weighted MUC5B/MUC7 fraction
  float effective_spinnbarkeit_m = 0.030f;  // [0.015..0.055] m (15..55 mm) draw-to-break length
  float extensional_relaxation_s = 0.24f;   // [0.05..0.60] s elastocapillary tau_E
  float zero_shear_viscosity_pa_s = 0.042f; // Carreau zero-shear viscosity mu_0 (Pa*s)
  float inf_shear_viscosity_pa_s = 0.0014f; // High-shear asymptotic viscosity mu_inf (Pa*s)
  float surface_tension_n_m = 0.055f;       // Air-saliva surface tension gamma (N/m)
  float ph = 6.85f;                         // Bicarbonate-buffered salivary pH

  bs::BioFluidMaterialProps catalog_props{};
  bs::physics::BioFluidRheology solver_rheology{};
  bs::render::BioFluidOpticalKind optical_kind = bs::render::BioFluidOpticalKind::Saliva;
  float optical_turbidity_mod_01 = 0.12f;   // Clinical optical modulator [0..1] for Saliva BSDF
};

/// Anatomical head-local oral landmarks harvested from `ProceduralSkeleton` or adult defaults.
struct OralSalivaLandmarks {
  std::array<float, 3> mouth_center{0.0f, 0.618f, 0.095f};
  std::array<float, 3> tmj_pivot{0.0f, 0.668f, 0.008f};
  std::array<float, 3> head_pivot{0.0f, 0.595f, -0.018f};
  std::array<float, 3> commissure_left{0.025f, 0.617f, 0.083f};
  std::array<float, 3> commissure_right{-0.025f, 0.617f, 0.083f};

  // 5 paired inner-lip wet-border stations across oral fissure (Right-outer .. Midline .. Left-outer)
  std::array<std::array<float, 3>, 5> upper_lip_wet_stations{};
  std::array<std::array<float, 3>, 5> lower_lip_wet_stations{};

  // 4 paired anterior dental cusps (R canine, R central incisor, L central incisor, L canine)
  std::array<std::array<float, 3>, 4> upper_dental_cusps{};
  std::array<std::array<float, 3>, 4> lower_dental_cusps{};

  // 3 paired tongue-to-hard-palate stations (apex/tip, anterior dorsum, mid dorsum)
  std::array<std::array<float, 3>, 3> tongue_dorsum_stations{};
  std::array<std::array<float, 3>, 3> hard_palate_rugae_stations{};

  // Salivary duct orifices and sublingual basin / chin anchors
  std::array<float, 3> sublingual_caruncle_left{0.0045f, 0.600f, 0.068f};
  std::array<float, 3> sublingual_caruncle_right{-0.0045f, 0.600f, 0.068f};
  std::array<float, 3> parotid_papilla_left{0.029f, 0.630f, 0.052f};
  std::array<float, 3> parotid_papilla_right{-0.029f, 0.630f, 0.052f};
  std::array<float, 3> sublingual_basin_center{0.0f, 0.598f, 0.056f};
  std::array<float, 3> chin_prominence{0.0f, 0.576f, 0.091f};

  float lower_arch_rx = 0.0265f;
  float lower_arch_rz = 0.0300f;
  float height_scale = 1.0f;
  float floor_y_m = -0.91f;
  bool attached_to_skeleton = false;
};

/// Live diagnostic state for one active viscoelastic oral saliva strand.
struct OralSalivaStrandInfo {
  uint32_t filament_id = 0u;
  SalivaStrandSite site = SalivaStrandSite::InterLabial;
  uint32_t station_index = 0u;
  std::array<float, 3> anchor_a_pos{0.0f, 0.0f, 0.0f};
  std::array<float, 3> anchor_b_pos{0.0f, 0.0f, 0.0f};
  float initial_length_m = 0.0f;
  float current_length_m = 0.0f;
  float initial_mid_radius_m = 0.0f;
  float mid_radius_m = 0.0f;
  float max_length_m = 0.0f;
  float age_s = 0.0f;
  bool active = false;
};

/// Translucent salivary micro-bubble along oral commissures, meniscus rim, or lingual sulcus.
struct SalivaMicroBubble {
  uint32_t bubble_id = 0u;
  MicroBubbleZone zone = MicroBubbleZone::SublingualMeniscusRim;
  std::array<float, 3> world_position_m{0.0f, 0.0f, 0.0f};
  std::array<float, 3> surface_normal{0.0f, 1.0f, 0.0f};
  float radius_m = 0.0006f;  // Strictly bounded in [0.00025..0.00160] m (0.25..1.60 mm)
  float age_s = 0.0f;
  float lifetime_s = 4.0f;
  float surface_tension_stability_01 = 0.70f;
  bool active = true;
};

/// Per-region and per-vertex wet-line sheen mask for lips, tongue dorsum, enamel, and chin skin.
struct OralWetnessProfile {
  float inner_lip_wetness_01 = 0.92f;
  float outer_lip_wetness_01 = 0.24f;
  float wet_dry_line_sharpness = 14.0f;
  float tongue_dorsum_gloss_01 = 0.88f;
  float dental_enamel_gloss_01 = 0.90f;
  float sublingual_mucosa_gloss_01 = 0.95f;
  float chin_wet_trail_max_01 = 0.0f;
  float recommended_clearcoat_weight = 0.95f;
  float recommended_roughness = 0.014f;
  float saliva_ior = 1.341f;

  // Per-vertex [0..1] masks aligned with internal lip/chin skin & oral reference arrays
  std::vector<float> lower_lip_chin_wetness_01;
  std::vector<float> upper_lip_wetness_01;
  std::vector<float> tongue_dorsum_wetness_01;
  std::vector<float> enamel_wetness_01;
};

/// Complete 4-layer renderable 3D oral saliva geometry bundle (`BoneMaterialKind::TearDropletRefractive`).
struct OralSalivaMeshes {
  ProceduralBoneMesh sublingual_pool;  // "BioFluid_OralSublingualPool"
  ProceduralBoneMesh saliva_strands;   // "BioFluid_OralSalivaStrands"
  ProceduralBoneMesh micro_bubbles;    // "BioFluid_OralMicroBubbles"
  ProceduralBoneMesh drool_flow;       // "BioFluid_OralDroolFlow"
};

/// Complete physiological, mechanical, micro-bubble, and volume-conservation telemetry.
struct OralSalivaTelemetry {
  double sim_time_s = 0.0;
  float pool_volume_ml = 0.25f;
  float lip_dam_capacity_ml = 4.80f;
  float effective_lip_parting_mm = 0.0f;
  float meniscus_height_mm = 0.0f;
  std::array<float, 3> pool_centroid_local_m{0.0f, 0.0f, 0.0f};
  std::array<float, 3> pool_centroid_world_m{0.0f, 0.0f, 0.0f};

  bool swallow_active = false;
  float swallow_phase_01 = 0.0f;
  uint64_t swallow_count = 0u;

  size_t active_strand_count = 0u;
  size_t active_commissure_strands = 0u;
  size_t active_interlabial_strands = 0u;
  size_t active_interdental_strands = 0u;
  size_t active_tongue_palate_strands = 0u;
  uint64_t total_strands_spawned = 0u;
  uint64_t total_strands_snapped = 0u;
  float max_observed_strand_age_s = 0.0f;
  float max_observed_strand_length_m = 0.0f;

  size_t active_bubble_count = 0u;
  size_t commissure_bubble_count = 0u;
  size_t meniscus_bubble_count = 0u;
  size_t sulcus_bubble_count = 0u;
  uint64_t bubbles_popped = 0u;
  uint64_t bubbles_formed = 0u;

  float overflow_rate_ml_s = 0.0f;
  double chin_film_volume_ml = 0.0;
  float chin_max_thickness_mm = 0.0f;
  size_t chin_wet_vertex_count = 0u;
  float chin_rivulet_max_speed_m_s = 0.0f;
  double drool_droplet_volume_ml = 0.0;
  double drool_filament_volume_ml = 0.0;
  double floor_puddle_volume_ml = 0.0;
  size_t active_drool_particles = 0u;
  size_t active_drool_filaments = 0u;
  size_t active_floor_puddles = 0u;
  uint64_t total_drool_overhang_drops = 0u;
  uint64_t total_drool_filaments_spawned = 0u;

  // Exact mass/volume conservation audit (all volumes in mL)
  double initial_pool_volume_ml = 0.25;
  double total_secreted_ml = 0.0;
  double total_swallowed_ml = 0.0;
  double total_overflow_ml = 0.0;
  double total_strand_solver_ml = 0.0;
  double total_drool_solver_ml = 0.0;
  double total_source_ml = 0.25;
  double total_accounted_ml = 0.25;
  double conservation_error_ml = 0.0;
};

/// Evaluates 3-gland + minor gland salivary flow rates and MUC5B/MUC7 viscoelastic rheology.
[[nodiscard]] SalivaryGlandState evaluate_salivary_gland_state(
    const OralSalivaConfig& config) noexcept;

/// Builds canonical adult oral landmarks calibrated to `height_scale` and `floor_y_m`.
[[nodiscard]] OralSalivaLandmarks make_default_oral_saliva_landmarks(
    float height_scale = 1.0f,
    float floor_y_m = -0.91f) noexcept;

/// Harvests live oral landmarks directly from `ProceduralSkeleton` (`Jaw`, `UpperDentition16`,
/// `LowerDentition16`, `Oral_TongueBody`, `Oral_PalateGingivaUvula`, `Head`).
[[nodiscard]] OralSalivaLandmarks extract_oral_saliva_landmarks(
    const ProceduralSkeleton& skel,
    float height_scale_fallback = 1.0f);

/// Appends any non-empty meshes from `OralSalivaMeshes` onto `skel.parts` (replacing existing
/// layers with matching names if already present).
void attach_oral_saliva_meshes_to_skeleton(
    ProceduralSkeleton& skel,
    const OralSalivaMeshes& meshes);

/// Complete Anatomical Oral Saliva, Sublingual Meniscus, Strands, Micro-Bubbles & Drool Engine.
class OralSalivaSystem {
 public:
  explicit OralSalivaSystem(const OralSalivaConfig& config = {});
  OralSalivaSystem(const OralSalivaConfig& config, const ProceduralSkeleton& skeleton);

  void attach_skeleton(const ProceduralSkeleton& skeleton);
  void set_landmarks(const OralSalivaLandmarks& landmarks);
  void set_config(const OralSalivaConfig& config);
  [[nodiscard]] const OralSalivaConfig& config() const noexcept { return config_; }

  void set_thread_count(uint32_t threads) noexcept;
  [[nodiscard]] uint32_t thread_count() const noexcept { return config_.thread_count; }

  /// Resets pool volume, swallow cycle, strands, micro-bubbles, and drool state.
  /// Passing `initial_pool_ml < 0` resets to `config_.residual_film_ml`.
  void reset(float initial_pool_ml = -1.0f);

  /// Directly sets the current oral pool volume (mL) while updating the conservation baseline.
  void set_pool_volume_ml(float volume_ml) noexcept;

  /// Triggers an oropharyngeal swallow cycle if not already active and excess volume exists.
  bool trigger_swallow() noexcept;

  /// Advances salivary secretion, swallowing, meniscus tilt, viscoelastic strands, micro-bubbles,
  /// lip overflow, chin rivulets, pendant drool threads, and floor puddles by `dt_s` seconds.
  void step(float dt_s);

  [[nodiscard]] const SalivaryGlandState& gland_state() const noexcept { return gland_state_; }
  [[nodiscard]] const OralSalivaLandmarks& landmarks() const noexcept { return landmarks_; }
  [[nodiscard]] std::array<float, 3> posed_mouth_center_world() const noexcept {
    return pose_head_local_to_world(landmarks_.mouth_center);
  }
  [[nodiscard]] std::array<float, 3> posed_head_forward_world() const noexcept {
    return pose_dir_local_to_world({0.0f, 0.0f, 1.0f});
  }
  [[nodiscard]] std::array<float, 3> posed_head_up_world() const noexcept {
    return pose_dir_local_to_world({0.0f, 1.0f, 0.0f});
  }
  [[nodiscard]] const std::vector<OralSalivaStrandInfo>& active_strands() const noexcept {
    return active_strands_;
  }
  [[nodiscard]] const std::vector<SalivaMicroBubble>& micro_bubbles() const noexcept {
    return bubbles_;
  }

  /// Evaluates oral wet-dry lip sheen transition, glossy tongue/enamel & live chin drool masks.
  [[nodiscard]] OralWetnessProfile evaluate_wetness_profile() const;

  /// Evaluates per-vertex [0..1] salivary gloss/wetness mask for any anatomical mesh (lip, tongue,
  /// teeth enamel, palate/gingiva, or facial chin skin) in parallel.
  [[nodiscard]] std::vector<float> evaluate_mesh_wetness_mask(
      const ProceduralBoneMesh& target_mesh) const;

  /// Extracts all 4 watertight, finite-normal 3D `ProceduralBoneMesh` layers.
  [[nodiscard]] OralSalivaMeshes extract_oral_saliva_meshes() const;

  /// Returns complete physiological, mechanical, micro-bubble, and mass-conservation telemetry.
  [[nodiscard]] OralSalivaTelemetry telemetry() const noexcept;

  [[nodiscard]] const bs::physics::BioFluidSolver& strand_solver() const noexcept {
    return strand_solver_;
  }
  [[nodiscard]] const bs::physics::BioFluidSolver& drool_solver() const noexcept {
    return drool_solver_;
  }

 private:
  static constexpr uint32_t kSalivaSpeciesId = 101u;
  static constexpr uint32_t kUpperOralSurfaceId = 1u;
  static constexpr uint32_t kLowerOralSurfaceId = 2u;
  static constexpr uint32_t kChinSurfaceId = 3u;
  static constexpr size_t kStrandSlotCount = 14u;
  static constexpr int kChinGridU = 14;
  static constexpr int kChinGridV = 18;
  static constexpr int kPoolRadialRings = 6;
  static constexpr int kPoolAzimuthSegs = 32;

  struct StrandSlot {
    SalivaStrandSite site = SalivaStrandSite::InterLabial;
    uint32_t station_index = 0u;
    uint32_t upper_vertex = 0u;
    uint32_t lower_vertex = 0u;
    uint32_t active_filament_id = 0u;
    float prev_gap_m = 0.0f;
    float cooldown_s = 0.0f;
    bool was_close = true;
  };

  struct PoolSurfaceSolution {
    bool valid = false;
    float plane_c = 0.0f;
    float deep_x = 0.0f;
    float deep_z = 0.0f;
    float meniscus_height_m = 0.0f;
    std::array<float, 3> up_local{0.0f, 1.0f, 0.0f};
    std::array<float, 3> centroid_local{0.0f, 0.0f, 0.0f};
    std::array<float, 3> centroid_world{0.0f, 0.0f, 0.0f};
    std::array<float, kPoolAzimuthSegs> r_wet{};
    std::array<bool, kPoolAzimuthSegs> wall_contact{};
    std::array<std::array<float, 3>, kPoolAzimuthSegs> rim_local{};
    std::array<std::array<float, 3>, kPoolAzimuthSegs> rim_world{};
  };

  struct BubbleSeed {
    uint32_t bubble_id = 0u;
    MicroBubbleZone zone = MicroBubbleZone::SublingualMeniscusRim;
    float param_a = 0.0f;
    float param_b = 0.0f;
    float radius_m = 0.0006f;
    float age_s = 0.0f;
    float lifetime_s = 4.0f;
    float stability_01 = 0.7f;
    bool active = true;
  };

  template <typename RangeFn>
  void run_parallel_range(size_t begin, size_t end, RangeFn&& fn, size_t min_chunk = 16u) const;

  void sanitize_config() noexcept;
  void initialize_solvers();
  void rebuild_solver_meshes();
  void sync_rheology_to_solvers();
  void update_posed_landmarks_and_surfaces(float dt_s, bool force_update);
  void solve_sublingual_pool_surface();
  void step_swallow_cycle(float dt_s);
  void step_oral_strands(float dt_s);
  void step_lip_overflow_and_drool(float dt_s);
  void seed_initial_micro_bubbles();
  void step_micro_bubbles(float dt_s, float jaw_rate_deg_s);
  void refresh_bubble_world_poses();
  void refresh_active_strand_info();

  float compute_effective_lip_parting_mm() const noexcept;
  float compute_lip_dam_capacity_ml() const noexcept;
  std::array<float, 3> pose_head_local_to_world(const std::array<float, 3>& p_local) const noexcept;
  std::array<float, 3> pose_dir_local_to_world(const std::array<float, 3>& d_local) const noexcept;
  std::array<float, 3> world_dir_to_head_local(const std::array<float, 3>& d_world) const noexcept;
  std::array<float, 3> pose_mandible_local(const std::array<float, 3>& p_rest) const noexcept;
  void compute_posed_strand_anchors(
      std::array<std::array<float, 3>, kStrandSlotCount>& upper_world,
      std::array<std::array<float, 3>, kStrandSlotCount>& lower_world) const noexcept;
  void build_chin_vertex_positions(
      std::vector<std::array<float, 3>>& out_world_positions,
      std::vector<float>* out_v_coords = nullptr) const;
  ProceduralBoneMesh build_sublingual_pool_mesh() const;
  ProceduralBoneMesh build_micro_bubbles_mesh() const;
  ProceduralBoneMesh convert_render_mesh_to_bone_mesh(
      const bs::physics::BioFluidRenderMesh& src,
      const char* name,
      const char* fma_id,
      bool include_filaments,
      bool include_drool_elements) const;

  uint32_t next_rng_u32() noexcept;
  float next_rng_01() noexcept;

  OralSalivaConfig config_{};
  OralSalivaLandmarks landmarks_{};
  SalivaryGlandState gland_state_{};

  bs::physics::BioFluidSolver strand_solver_;
  bs::physics::BioFluidSolver drool_solver_;

  std::array<StrandSlot, kStrandSlotCount> strand_slots_{};
  std::vector<OralSalivaStrandInfo> active_strands_;
  std::vector<BubbleSeed> bubble_seeds_;
  std::vector<SalivaMicroBubble> bubbles_;
  PoolSurfaceSolution pool_sol_{};

  // Cached posed chin skin mesh metadata (v_coord in [0..1]: 0=inner wet lower lip -> 1=submental)
  std::vector<float> chin_v_coords_;
  std::vector<float> chin_u_coords_;
  std::vector<uint32_t> chin_indices_;

  // Pendant drool thread contact probe state inside `drool_solver_`
  uint32_t drool_probe_id_ = 0u;
  bool drool_probe_falling_ = false;
  float drool_probe_fall_vy_ = 0.0f;
  float drool_probe_fall_time_s_ = 0.0f;
  float drool_probe_return_t_ = 0.0f;
  std::array<float, 3> drool_probe_pos_{0.0f, 0.0f, 0.0f};
  uint64_t prev_overhang_drops_ = 0u;

  // Dynamic pool, swallow, and conservation state
  double sim_time_s_ = 0.0;
  float pool_volume_ml_ = 0.25f;
  float prev_jaw_open_deg_ = 0.0f;
  float last_overflow_rate_ml_s_ = 0.0f;

  bool swallow_active_ = false;
  float swallow_elapsed_s_ = 0.0f;
  float swallow_target_excess_ml_ = 0.0f;
  float swallow_prev_progress_ = 0.0f;
  uint64_t swallow_count_ = 0u;

  uint64_t total_strands_spawned_ = 0u;
  uint64_t total_strands_snapped_ = 0u;
  float max_observed_strand_age_s_ = 0.0f;
  float max_observed_strand_length_m_ = 0.0f;

  uint32_t next_bubble_id_ = 1u;
  uint64_t bubbles_popped_ = 0u;
  uint64_t bubbles_formed_ = 0u;
  uint32_t rng_state_ = 202607u;

  double initial_pool_volume_ml_ = 0.25;
  double total_secreted_ml_ = 0.0;
  double total_swallowed_ml_ = 0.0;
  double total_overflow_ml_ = 0.0;

  // Dirty tracking for pose updates
  float cached_jaw_deg_ = -999.0f;
  float cached_lip_mm_ = -999.0f;
  float cached_tongue_prot_ = -999.0f;
  float cached_tongue_gap_ = -999.0f;
  float cached_pitch_deg_ = -999.0f;
  float cached_roll_deg_ = -999.0f;
};

}  // namespace bs::anatomy
