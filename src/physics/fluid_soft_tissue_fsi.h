// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Two-Way Fluid-Structure Interaction (FSI) Engine for Soft Skin, Perineal Mucosa,
 * and Hollow Visceral Organs (`bs::physics`, C++20/C++23, 1:1 SI metric units).
 *
 * Implements physically grounded, deterministic (`1T == 8T` via `bs::parallel_for_range`),
 * two-way fluid-to-soft-tissue coupling across three core biomechanical domains:
 *   1. Fluid Mass & Hydrostatic Weight Indentation on Compliant Skin
 *      (`FluidSkinIndentationSolver`, `apply_fluid_weight_skin_indentation`):
 *      - Computes gravitational normal load `F_n = m_fluid * dot(g, -n_surf)` and droplet
 *        impact momentum impulse `J = (1 + e) * m_p * max(0, dot(v_rel, -n_surf))` across
 *        `BioFluidSolver` free droplets, thin-film surface wetness (`h * rho * A`), resting
 *        puddles, and explicit fluid patches.
 *      - Evaluates smooth Boussinesq/Hertz half-space elastic indentation
 *        `u_n ~ (1 - nu^2) * F_n / (pi * E * a)` with age-modulated dermal elastosis
 *        (strictly adult 18-95y), incompressible rim micro-bulge, 2nd-order damped elastic
 *        wave/ripple propagation, and exact Newton's 3rd-law impulse balance
 *        (`J_tissue_on_fluid == -J_fluid_on_tissue`).
 *   2. Hydrodynamic Urinary Jet & Coanda Soft-Tissue Deflection / Flutter
 *      (`UrinaryPerinealFsiCoupler`, strictly `#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)`
 *      for anatomical perineal labial/vestibular FSI, with clean zero-geometry no-op stubs in
 *      `CENSORED` builds):
 *      - Couples live `UrinaryFlowEngine` jet centerline, speed `v_jet`, Reynolds number `Re`,
 *        dynamic stagnation pressure `q = 0.5 * rho * v^2`, wall-shear traction `tau_w`,
 *        Coanda entrainment suction, and turbulent/Karman flutter (`12-38 Hz`) onto live
 *        `PerinealSoftTissueXpbdSolver` / `FemalePerinealBuildResult` soft tissues
 *        (ultra-compliant labia minora `E ~ 10-18 kPa`, vestibular/introital skin `E ~ 16-24 kPa`,
 *        clitoral frenulum `E ~ 15-22 kPa`).
 *      - Closes the two-way loop by feeding deformed labial aperture width and asymmetry back
 *        into stream dispersion angle, Coanda attachment gain, and jet direction.
 *   3. Internal Hollow Organ Hydrostatic Mass & Wall Distension (`OrganHydrostaticFsiSolver`):
 *      - Evaluates gravity-aligned hydrostatic pressure gradient
 *        `P(h) = P_lumen + rho * g * max(0, h_level - h)` inside fluid-filled hollow organs
 *        (Urinary Bladder `0..550 mL`, Stomach `0..1200 mL`, Uterus, Rectum).
 *      - Applies Laplace-law membrane stress with non-linear Fung/Ogden exponential stiffening,
 *        gravitational downward visceral sag, reversible emptying, and Boussinesq load transfer
 *        onto adjacent pelvic floor or abdominal soft-tissue meshes.
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "anatomy/skeleton_mesh.h"
#include "physics/biofluid_pbf_solver.h"
#include "physics/perineal_soft_tissue_xpbd.h"
#include "physics/urinary_flow_physics.h"

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
#include "anatomy/reproductive/female_external_perineal_anatomy.h"
#endif

namespace bs::physics {

/// Compile-time / runtime query indicating whether FULL-edition urinary perineal FSI is active.
[[nodiscard]] constexpr bool is_urinary_perineal_fsi_enabled() noexcept {
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  return true;
#else
  return false;
#endif
}

// ============================================================================
// 1. Fluid Mass & Hydrostatic Weight Indentation on Compliant Skin
// ============================================================================

/// Biomechanical dermal + subcutaneous adipose compliance parameters (SI units, adults 18-95y).
struct SkinTissueComplianceParams {
  float youngs_modulus_kpa = 28.0f;         // Base dermal + SAT Young's modulus (18..65 kPa nominal)
  float poisson_ratio = 0.48f;              // Near-incompressible soft tissue Poisson's ratio [0.30..0.495]
  float age_years = 30.0f;                  // Strictly adult [18..95]y; drives dermal elastosis modulation
  float regional_softness_scale = 1.0f;     // Regional modulus scale (<1 softer breast/cheek, >1 firmer)
  float tissue_density_kg_m3 = 1020.0f;     // Effective dermal + SAT bulk mass density (kg/m^3)
  float effective_thickness_m = 0.014f;     // Effective compressible soft-tissue layer depth (m)
  float damping_ratio = 0.38f;              // Viscoelastic damping ratio zeta for damped elastic ripples
  float wave_coupling_01 = 0.35f;           // Tangential elastic surface wave propagation gain [0..1]
  float min_contact_radius_m = 0.0040f;     // Minimum Boussinesq footprint regularization radius a_min (m)
  float droplet_restitution = 0.08f;        // Inelastic droplet-on-skin normal restitution [0..0.5]
  float max_indentation_m = 0.0080f;        // Smooth safety bound on normal skin indentation (m)
  std::array<float, 3> gravity_m_s2{0.0f, -9.81f, 0.0f};
  bool enable_dynamic_ripple = true;        // 2nd-order damped spring-mass wave buffer vs quasi-static
  bool enable_incompressible_rim_bulge = true;  // Subtle volume-conserving peripheral rim uplift
  bool recompute_normals = true;            // Recompute deterministic unit normals after deformation
  uint32_t thread_count = 0u;               // 0=auto parallel, 1=deterministic serial, >1=parallel
};

/// Evaluates age- and region-modulated effective dermal + SAT Young's modulus (kPa).
[[nodiscard]] float evaluate_effective_skin_modulus_kpa(
    const SkinTissueComplianceParams& params) noexcept;

/// Explicit localized fluid load patch (sessile droplet, bolus, or localized skin puddle).
struct SkinFluidLoadPatch {
  std::array<float, 3> position_m{0.0f, 0.0f, 0.0f};
  std::array<float, 3> velocity_m_s{0.0f, 0.0f, 0.0f};
  float mass_kg = 0.0f;                     // If <= 0, computed as volume_m3 * density_kg_m3
  float volume_m3 = 0.0f;                   // Fluid volume (m^3) if mass_kg <= 0
  float density_kg_m3 = 998.0f;             // Fluid mass density (kg/m^3)
  float footprint_radius_m = 0.0050f;       // Contact footprint radius a (m)
};

/// Exact Newton's 3rd-law impulse record exchanged between one fluid particle and compliant skin.
struct FluidParticleReactionImpulse {
  size_t particle_index = 0u;
  std::array<float, 3> impulse_fluid_on_tissue_ns{0.0f, 0.0f, 0.0f};
  std::array<float, 3> impulse_tissue_on_fluid_ns{0.0f, 0.0f, 0.0f};
  std::array<float, 3> delta_velocity_m_s{0.0f, 0.0f, 0.0f};
};

/// Quantitative diagnostic telemetry returned by skin fluid-weight indentation updates.
struct SkinFluidIndentationReport {
  bool valid = false;
  size_t vertex_count = 0u;
  size_t active_fluid_loads = 0u;
  size_t non_finite_vertices = 0u;
  float effective_modulus_kpa = 0.0f;
  float total_fluid_mass_g = 0.0f;
  float total_normal_force_n = 0.0f;
  float max_indentation_mm = 0.0f;
  float mean_indentation_mm = 0.0f;
  float max_rim_uplift_mm = 0.0f;
  float ripple_rms_mm = 0.0f;
  float max_ripple_velocity_mm_s = 0.0f;
  std::array<float, 3> net_impulse_fluid_on_tissue_ns{0.0f, 0.0f, 0.0f};
  std::array<float, 3> net_impulse_tissue_on_fluid_ns{0.0f, 0.0f, 0.0f};
  float newton_third_law_error_ns = 0.0f;
  double step_wall_ms = 0.0;
  std::vector<FluidParticleReactionImpulse> particle_impulses;
};

/// Stateful two-way Boussinesq + damped elastic wave FSI solver for compliant skin meshes.
class FluidSkinIndentationSolver {
 public:
  /// Initializes rest mesh geometry, dual areas, CSR vertex adjacency, and compliance weights.
  /// `vertex_compliance_scale`: optional 1:1 per-vertex multiplier (0=pinned anchor, 1=nominal).
  bool initialize(
      const bs::anatomy::ProceduralBoneMesh& rest_mesh,
      const std::vector<float>& vertex_compliance_scale = {});

  /// Resets dynamic indentation and wave velocities back to the initialized rest configuration.
  void reset(bs::anatomy::ProceduralBoneMesh& skin_mesh);

  /// Sets worker thread count (0=auto parallel, 1=deterministic serial, >1=parallel).
  void set_thread_count(uint32_t threads) noexcept { thread_count_ = threads; }
  [[nodiscard]] uint32_t thread_count() const noexcept { return thread_count_; }

  [[nodiscard]] bool is_initialized() const noexcept { return initialized_; }
  [[nodiscard]] size_t vertex_count() const noexcept { return nv_; }
  [[nodiscard]] const std::vector<float>& indentation_m() const noexcept { return u_live_; }
  [[nodiscard]] const std::vector<float>& indentation_velocity_m_s() const noexcept { return v_live_; }

  /// Advances skin fluid-weight Boussinesq indentation and damped elastic ripple dynamics by `dt_s`.
  /// Reads live free droplets, thin-film wetness (`surface_id`), and floor puddles from `fluid_solver`
  /// (when non-null), plus any explicit `extra_loads`. When `mutable_particles` is provided, exact
  /// Newton's 3rd-law reaction impulses are also applied back to particle velocities.
  [[nodiscard]] SkinFluidIndentationReport step(
      bs::anatomy::ProceduralBoneMesh& skin_mesh,
      const SkinTissueComplianceParams& params,
      const BioFluidSolver* fluid_solver,
      uint32_t surface_id = 0u,
      float dt_s = 0.016f,
      const std::vector<SkinFluidLoadPatch>& extra_loads = {},
      std::vector<BioFluidParticle>* mutable_particles = nullptr);

 private:
  bool initialized_ = false;
  uint32_t thread_count_ = 0u;
  size_t nv_ = 0u;
  size_t nt_ = 0u;

  std::vector<std::array<float, 3>> p_rest_;
  std::vector<std::array<float, 3>> n_rest_;
  std::vector<float> area_m2_;
  std::vector<float> compliance_;
  std::vector<uint32_t> adj_offsets_;
  std::vector<uint32_t> adj_neighbors_;
  std::vector<float> adj_inv_len2_;
  std::vector<uint32_t> v2tri_offsets_;
  std::vector<uint32_t> v2tri_list_;
  std::vector<uint32_t> indices_;
  std::array<float, 3> aabb_min_{0.0f, 0.0f, 0.0f};
  std::array<float, 3> aabb_max_{0.0f, 0.0f, 0.0f};
  float mean_edge_len_m_ = 0.004f;

  // Dynamic 2nd-order damped elastic wave state (positive = inward along -n_rest).
  std::vector<float> u_live_;
  std::vector<float> v_live_;
  std::vector<float> u_eq_;
  std::vector<float> u_tmp_;
  std::vector<float> v_kick_;
  std::vector<std::array<float, 3>> tri_normals_scratch_;
};

/// One-shot convenience entry evaluating equilibrium fluid-weight Boussinesq skin indentation.
[[nodiscard]] SkinFluidIndentationReport apply_fluid_weight_skin_indentation(
    bs::anatomy::ProceduralBoneMesh& skin_mesh,
    const SkinTissueComplianceParams& params,
    const BioFluidSolver* fluid_solver,
    uint32_t surface_id = 0u,
    float dt_s = 0.016f,
    const std::vector<SkinFluidLoadPatch>& extra_loads = {});

// ============================================================================
// 2. Hydrodynamic Urinary Jet & Coanda Soft-Tissue Deflection / Flutter
// ============================================================================

/// Configuration for two-way urinary jet <-> perineal soft-tissue hydrodynamic FSI.
struct UrinaryPerinealFsiConfig {
  float age_years = 28.0f;                     // Strictly adult [18..95]y
  float arousal_01 = 0.0f;                     // Vascular turgor [0..1]
  float labia_minora_modulus_kpa = 12.5f;      // Ultra-compliant labia minora (10..18 kPa)
  float vestibule_introitus_modulus_kpa = 19.0f;  // Vestibular & introital skin (16..24 kPa)
  float frenulum_hood_modulus_kpa = 17.5f;     // Clitoral frenulum & anterior fold (15..22 kPa)
  float labia_majora_modulus_kpa = 30.0f;      // Fibro-adipose labia majora pads
  float damping_ratio = 0.34f;                 // Modal damping for 12-38 Hz flutter & clean decay
  float flutter_intensity_scale = 1.0f;        // Karman/turbulent pressure fluctuation scale [0..2]
  float coanda_suction_scale = 1.0f;           // Low-Weber Coanda entrainment suction scale [0..2]
  float bilateral_clearance_m = 0.0006f;       // Minimum positive bilateral clearance between folds (m)
  float max_deflection_m = 0.012f;             // Smooth safety clamp on per-vertex FSI deflection (m)
  std::array<float, 3> bilateral_left_axis{1.0f, 0.0f, 0.0f};
  bool enable_two_way_jet_feedback = true;     // Feed deflected labial aperture back to jet engine
  bool recompute_normals = true;
  uint32_t thread_count = 0u;                  // 0=auto parallel, 1=deterministic serial, >1=parallel
};

/// Closed-loop geometric feedback computed from deformed labial/vestibular anatomy back to jet flow.
struct UrinaryPerinealFeedback {
  bool active = false;
  float rest_labial_aperture_mm = 0.0f;        // Unloaded medial L-R labia minora gap near meatus (mm)
  float live_labial_aperture_mm = 0.0f;        // Live deformed medial L-R gap under urinary flow (mm)
  float aperture_widening_mm = 0.0f;           // live_labial_aperture_mm - rest_labial_aperture_mm
  float labial_asymmetry_mm = 0.0f;            // Signed L-R asymmetry bias (+X = left closer to jet)
  float occlusion_ratio_01 = 0.0f;             // Grazing occlusion fraction when aperture < 1.65*d_jet
  float stream_dispersion_deg = 0.0f;          // Labial-grazing jet fan / dispersion half-angle (deg)
  float coanda_attachment_gain_01 = 0.0f;      // Additional Coanda cling bias from narrow labia [0..1]
  float grazing_drag_factor_01 = 1.0f;         // Effective exit momentum retention factor [0.80..1.0]
  std::array<float, 3> deflected_jet_direction{0.0f, -1.0f, 0.0f};
};

/// Quantitative diagnostic report for one urinary-perineal hydrodynamic FSI tick.
struct UrinaryPerinealFsiReport {
  bool executed = false;
  bool edition_enabled = false;
  size_t vertex_count = 0u;
  size_t non_finite_vertices = 0u;
  float flow_rate_ml_s = 0.0f;
  float jet_speed_m_s = 0.0f;
  float reynolds_number = 0.0f;
  float stagnation_pressure_kpa = 0.0f;
  float peak_wall_shear_pa = 0.0f;
  float coanda_suction_kpa = 0.0f;
  float total_hydrodynamic_force_n = 0.0f;
  float peak_labia_minora_deflection_mm = 0.0f;
  float mean_labia_minora_deflection_mm = 0.0f;
  float peak_introitus_vestibule_deflection_mm = 0.0f;
  float peak_frenulum_deflection_mm = 0.0f;
  float labia_flutter_rms_mm = 0.0f;
  float introitus_flutter_rms_mm = 0.0f;
  float dominant_flutter_hz = 0.0f;
  UrinaryPerinealFeedback feedback{};
  double step_wall_ms = 0.0;
};

/// Two-way hydrodynamic FSI coupler between `UrinaryFlowEngine` and compliant female perineal folds.
/// Strictly active in `BS_EDITION_FULL == 1`; compiles to a zero-cost no-op stub in `CENSORED` builds.
class UrinaryPerinealFsiCoupler {
 public:
  /// Initializes from a rest mesh and per-vertex `PerinealTissueRegion` IDs (compatible with XPBD).
  /// Returns false and performs no work in `CENSORED` builds (`BS_EDITION_FULL == 0`).
  bool initialize(
      const bs::anatomy::ProceduralBoneMesh& rest_mesh,
      const std::vector<uint8_t>& xpbd_regions,
      const UrinaryPerinealFsiConfig& cfg = {});

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  /// Initializes directly from a synthesized `FemalePerinealBuildResult` using all 13 sub-regions
  /// and exact anatomical landmarks (meatus, vaginal introitus, clitoral frenulum, fourchette).
  bool initialize_from_perineal_anatomy(
      const bs::anatomy::FemalePerinealBuildResult& anatomy,
      const UrinaryPerinealFsiConfig& cfg = {});
#endif

  /// Resets live FSI deflection, flutter velocity, and mesh positions back to rest.
  void reset(bs::anatomy::ProceduralBoneMesh& perineal_mesh);

  void set_thread_count(uint32_t threads) noexcept;
  [[nodiscard]] uint32_t thread_count() const noexcept;
  [[nodiscard]] bool is_initialized() const noexcept;
  [[nodiscard]] size_t vertex_count() const noexcept;

  /// Advances coupled two-way urinary jet <-> perineal labial/vestibular FSI against a live
  /// `UrinaryFlowEngine` (and optional `PerinealSoftTissueXpbdSolver`), feeding live labial
  /// aperture deflection and asymmetry back into the urinary engine's jet pose and surface mesh.
  [[nodiscard]] UrinaryPerinealFsiReport step(
      bs::anatomy::ProceduralBoneMesh& perineal_mesh,
      UrinaryFlowEngine& urinary_engine,
      float dt_s,
      PerinealSoftTissueXpbdSolver* xpbd_solver = nullptr,
      const PerinealPhysicsParams* xpbd_params = nullptr,
      uint32_t fluid_surface_id = 0u);

  /// Advances hydrodynamic FSI from an explicit urodynamic jet snapshot (e.g. steady-state or
  /// synthetic uroflow curve testing) without mutating an external `UrinaryFlowEngine`.
  [[nodiscard]] UrinaryPerinealFsiReport step_with_jet_state(
      bs::anatomy::ProceduralBoneMesh& perineal_mesh,
      const UrodynamicStepState& jet_state,
      const std::vector<UrinaryJetNode>& jet_nodes,
      const std::array<float, 3>& meatus_pos_m,
      const std::array<float, 3>& meatus_dir,
      float dt_s,
      PerinealSoftTissueXpbdSolver* xpbd_solver = nullptr,
      const PerinealPhysicsParams* xpbd_params = nullptr);

 private:
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  enum class FsiSubRegion : uint8_t {
    Pinned = 0u,
    Mons = 1u,
    LabiaMajoraL = 2u,
    LabiaMajoraR = 3u,
    LabiaMinoraL = 4u,
    LabiaMinoraR = 5u,
    ClitoralFrenulumHood = 6u,
    ClitoralGlans = 7u,
    VestibuleIntroitus = 8u,
    FourchettePerineal = 9u,
  };

  bool build_topology_and_cache(
      const bs::anatomy::ProceduralBoneMesh& rest_mesh,
      const std::vector<FsiSubRegion>& subregions,
      const UrinaryPerinealFsiConfig& cfg,
      bool has_landmarks,
      const std::array<float, 3>& meatus_ref,
      const std::array<float, 3>& introitus_ref);

  UrinaryPerinealFsiConfig cfg_{};
  bool initialized_ = false;
  size_t nv_ = 0u;
  size_t nt_ = 0u;
  double sim_time_s_ = 0.0;
  float rest_aperture_m_ = 0.008f;
  std::array<float, 3> ref_meatus_m_{0.0f, 0.82f, 0.03f};
  std::array<float, 3> ref_introitus_m_{0.0f, 0.81f, 0.01f};
  std::array<float, 3> midline_origin_m_{0.0f, 0.82f, 0.02f};

  std::vector<std::array<float, 3>> p_rest_;
  std::vector<std::array<float, 3>> p_base_;
  std::vector<std::array<float, 3>> n_rest_;
  std::vector<float> area_m2_;
  std::vector<float> fold_mobility_;
  std::vector<FsiSubRegion> subregions_;
  std::vector<uint32_t> adj_offsets_;
  std::vector<uint32_t> adj_neighbors_;
  std::vector<uint32_t> v2tri_offsets_;
  std::vector<uint32_t> v2tri_list_;
  std::vector<uint32_t> indices_;
  std::vector<uint32_t> active_verts_;
  std::vector<uint32_t> active_tris_;
  std::vector<uint32_t> active_normal_verts_;
  std::vector<uint32_t> corridor_l_verts_;
  std::vector<uint32_t> corridor_r_verts_;
  std::vector<uint8_t> moved_flag_;

  // Dynamic 3D hydrodynamic deflection + low-pass mean tracker for true AC flutter RMS.
  std::vector<std::array<float, 3>> disp_live_;
  std::vector<std::array<float, 3>> disp_mean_;
  std::vector<std::array<float, 3>> vel_live_;
  std::vector<std::array<float, 3>> disp_tmp_;
  std::vector<float> peak_shear_scratch_;
  std::vector<float> peak_force_scratch_;
  std::vector<std::array<float, 3>> tri_normals_scratch_;
#else
  uint32_t thread_count_ = 0u;
#endif
};

// ============================================================================
// 3. Internal Hollow Organ Hydrostatic Mass & Wall Distension
// ============================================================================

/// Supported fluid-filled hollow visceral organ presets.
enum class HollowOrganKind : uint8_t {
  UrinaryBladder = 0u,  // 0..550 mL urine (~1015 kg/m^3), dome distension + pelvic floor sag
  Stomach = 1u,         // 0..1200 mL gastric fluid/chyme (~1030 kg/m^3), antral sag + fundus bulge
  Uterus = 2u,          // Thick myometrial wall, 0..180 mL lumen/effusion (~1045 kg/m^3)
  Rectum = 3u,          // Compliant rectal ampulla, 0..350 mL (~1050 kg/m^3)
};

/// Material and anatomical parameters for hollow visceral organ hydrostatic FSI (SI units).
struct HollowOrganFsiConfig {
  HollowOrganKind kind = HollowOrganKind::UrinaryBladder;
  float age_years = 30.0f;                 // Strictly adult [18..95]y; modulates wall & pelvic support
  float rest_volume_ml = 0.0f;             // <= 0 auto-derived from rest mesh enclosed volume
  float capacity_volume_ml = 0.0f;         // <= 0 auto preset (550 bladder, 1200 stomach, etc.)
  float fluid_density_kg_m3 = 0.0f;        // <= 0 auto preset (1015 bladder, 1030 stomach, etc.)
  float wall_modulus_kpa = 0.0f;           // <= 0 auto preset low-strain modulus E_0 (kPa)
  float fung_stiffening_beta = 0.0f;       // <= 0 auto preset Fung exponential collagen factor beta
  float wall_thickness_m = 0.0f;           // <= 0 auto preset rest wall thickness t_0 (m)
  float suspension_stiffness_n_m = 0.0f;   // <= 0 auto preset visceral/pelvic-floor suspension (N/m)
  float viscoelastic_tau_s = 0.12f;        // Transient wall relaxation time constant (s)
  std::array<float, 3> gravity_m_s2{0.0f, -9.81f, 0.0f};
  bool recompute_normals = true;
  uint32_t thread_count = 0u;              // 0=auto parallel, 1=deterministic serial, >1=parallel
};

/// Quantitative hydrostatic pressure, wall stress, and visceral sag telemetry.
struct OrganHydrostaticFsiReport {
  bool valid = false;
  HollowOrganKind kind = HollowOrganKind::UrinaryBladder;
  size_t vertex_count = 0u;
  size_t non_finite_vertices = 0u;
  float fluid_volume_ml = 0.0f;
  float fluid_mass_kg = 0.0f;
  float fluid_weight_n = 0.0f;
  float fill_fraction_01 = 0.0f;
  float liquid_level_h_m = 0.0f;
  float submerged_depth_m = 0.0f;
  float lumen_basal_pressure_pa = 0.0f;
  float top_pressure_pa = 0.0f;
  float bottom_pressure_pa = 0.0f;
  float hydrostatic_delta_p_pa = 0.0f;     // bottom_pressure_pa - top_pressure_pa
  float theoretical_rho_g_dh_pa = 0.0f;    // rho * |g| * submerged_depth_m
  float dome_superior_expansion_mm = 0.0f; // Superior dome expansion along -gravity_dir (mm)
  float inferior_wall_sag_mm = 0.0f;       // Dependent inferior wall depression along +gravity_dir (mm)
  float max_wall_displacement_mm = 0.0f;
  float mean_hoop_stress_kpa = 0.0f;
  float peak_hoop_stress_kpa = 0.0f;
  float rest_enclosed_volume_ml = 0.0f;
  float deformed_enclosed_volume_ml = 0.0f;
  float adjacent_tissue_max_sag_mm = 0.0f;
  double step_wall_ms = 0.0;
};

/// Gravity-oriented hydrostatic internal-pressure & Fung/Laplace wall distension solver.
class OrganHydrostaticFsiSolver {
 public:
  /// Initializes rest organ mesh, enclosed rest volume, centroid, and regional compliance weights.
  bool initialize(
      const bs::anatomy::ProceduralBoneMesh& rest_organ_mesh,
      const HollowOrganFsiConfig& cfg = {});

  /// Resets deformed organ mesh and viscoelastic wall state back to rest shape.
  void reset(bs::anatomy::ProceduralBoneMesh& organ_mesh);

  void set_thread_count(uint32_t threads) noexcept { cfg_.thread_count = threads; }
  [[nodiscard]] uint32_t thread_count() const noexcept { return cfg_.thread_count; }
  void set_gravity(const std::array<float, 3>& gravity_m_s2) noexcept {
    cfg_.gravity_m_s2 = gravity_m_s2;
  }

  [[nodiscard]] bool is_initialized() const noexcept { return initialized_; }
  [[nodiscard]] size_t vertex_count() const noexcept { return nv_; }
  [[nodiscard]] const std::vector<float>& vertex_pressure_pa() const noexcept { return p_hydro_pa_; }
  [[nodiscard]] const OrganHydrostaticFsiReport& last_report() const noexcept { return last_report_; }

  /// Solves quasi-static hydrostatic equilibrium directly onto `organ_mesh` for `fluid_volume_ml`.
  /// If `external_lumen_pressure_pa >= 0`, uses it as basal lumen pressure (e.g. detrusor P_ves).
  [[nodiscard]] OrganHydrostaticFsiReport solve_equilibrium(
      bs::anatomy::ProceduralBoneMesh& organ_mesh,
      float fluid_volume_ml,
      float external_lumen_pressure_pa = -1.0f);

  /// Advances viscoelastic organ distension / drainage smoothly by `dt_s` toward `fluid_volume_ml`.
  [[nodiscard]] OrganHydrostaticFsiReport step(
      bs::anatomy::ProceduralBoneMesh& organ_mesh,
      float fluid_volume_ml,
      float dt_s,
      float external_lumen_pressure_pa = -1.0f);

  /// Transfers gravitational visceral fluid weight (`m_fluid * g`) onto an adjacent pelvic-floor
  /// or abdominal soft-tissue mesh via a Boussinesq elastic kernel. Returns max depression (mm).
  [[nodiscard]] float apply_visceral_load_to_adjacent_tissue(
      bs::anatomy::ProceduralBoneMesh& adjacent_mesh,
      const bs::anatomy::ProceduralBoneMesh& adjacent_rest_mesh,
      float adjacent_modulus_kpa = 22.0f,
      float coupling_radius_m = 0.065f) const;

 private:
  struct EffectiveOrganProps {
    float rest_vol_ml = 50.0f;
    float cap_vol_ml = 550.0f;
    float density_kg_m3 = 1015.0f;
    float wall_e0_pa = 16000.0f;
    float fung_beta = 3.4f;
    float wall_t0_m = 0.0032f;
    float k_susp_n_m = 520.0f;
  };

  EffectiveOrganProps resolve_props() const noexcept;
  OrganHydrostaticFsiReport evaluate_internal(
      bs::anatomy::ProceduralBoneMesh& organ_mesh,
      float fluid_volume_ml,
      float external_lumen_pressure_pa,
      float blend_alpha);

  HollowOrganFsiConfig cfg_{};
  bool initialized_ = false;
  size_t nv_ = 0u;
  size_t nt_ = 0u;
  float rest_mesh_volume_ml_ = 50.0f;
  float rest_equiv_radius_m_ = 0.023f;
  std::array<float, 3> rest_centroid_{0.0f, 0.0f, 0.0f};
  std::array<float, 3> inferior_anchor_{0.0f, 0.0f, 0.0f};

  std::vector<std::array<float, 3>> p_rest_;
  std::vector<std::array<float, 3>> n_rest_;
  std::vector<std::array<float, 3>> p_live_;
  std::vector<float> p_hydro_pa_;
  std::vector<float> hoop_stress_pa_;
  std::vector<uint32_t> v2tri_offsets_;
  std::vector<uint32_t> v2tri_list_;
  std::vector<uint32_t> indices_;
  std::vector<std::array<float, 3>> tri_normals_scratch_;
  OrganHydrostaticFsiReport last_report_{};
};

// ============================================================================
// 4. Unified Two-Way Fluid-Structure Interaction Coordinator
// ============================================================================

/// Aggregate telemetry for a coupled urinary-bladder + perineal + skin FSI simulation tick.
struct TwoWayFsiTickReport {
  OrganHydrostaticFsiReport organ_report{};
  UrinaryPerinealFsiReport perineal_report{};
  SkinFluidIndentationReport skin_report{};
  double total_wall_ms = 0.0;
};

/// Unified orchestrator coordinating skin weight indentation, urinary perineal flutter, and
/// hollow organ hydrostatic distension with shared deterministic thread-count control.
class TwoWayFluidTissueFsi {
 public:
  void set_thread_count(uint32_t threads) noexcept;
  [[nodiscard]] uint32_t thread_count() const noexcept { return thread_count_; }

  [[nodiscard]] FluidSkinIndentationSolver& skin_solver() noexcept { return skin_solver_; }
  [[nodiscard]] const FluidSkinIndentationSolver& skin_solver() const noexcept {
    return skin_solver_;
  }
  [[nodiscard]] UrinaryPerinealFsiCoupler& perineal_coupler() noexcept { return perineal_coupler_; }
  [[nodiscard]] const UrinaryPerinealFsiCoupler& perineal_coupler() const noexcept {
    return perineal_coupler_;
  }
  [[nodiscard]] OrganHydrostaticFsiSolver& organ_solver() noexcept { return organ_solver_; }
  [[nodiscard]] const OrganHydrostaticFsiSolver& organ_solver() const noexcept {
    return organ_solver_;
  }

  /// Advances one synchronized two-way FSI tick coupling a live `UrinaryFlowEngine` to optional
  /// bladder mesh, perineal mesh (FULL edition), and skin mesh.
  [[nodiscard]] TwoWayFsiTickReport step_urinary_voiding_fsi(
      UrinaryFlowEngine& urinary_engine,
      float dt_s,
      bs::anatomy::ProceduralBoneMesh* bladder_mesh = nullptr,
      bs::anatomy::ProceduralBoneMesh* perineal_mesh = nullptr,
      PerinealSoftTissueXpbdSolver* perineal_xpbd = nullptr,
      const PerinealPhysicsParams* perineal_xpbd_params = nullptr,
      bs::anatomy::ProceduralBoneMesh* skin_mesh = nullptr,
      const SkinTissueComplianceParams* skin_params = nullptr,
      uint32_t skin_surface_id = 0u);

 private:
  uint32_t thread_count_ = 0u;
  FluidSkinIndentationSolver skin_solver_{};
  UrinaryPerinealFsiCoupler perineal_coupler_{};
  OrganHydrostaticFsiSolver organ_solver_{};
};

}  // namespace bs::physics
