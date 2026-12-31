// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Multi-Threaded Perineal and Mucocutaneous Multi-Part Soft-Tissue XPBD Compliance Physics Engine
 * (`bs::physics`, C++23).
 *
 * Strictly guarded under `#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)`.
 * In `CENSORED` builds (`BS_EDITION_FULL == 0`), all internal biomechanical state and solver kernels
 * are compiled out and replaced by zero-cost no-op stubs.
 *
 * Biomechanical model (active in `BS_EDITION_FULL == 1`):
 *   - Per-region Young's modulus, thickness, density, and arousal-driven vascular turgor:
 *       * PubicFasciaAnchor : pinned deep fascial anchor (E ~ 80 kPa)
 *       * MonsPubisAdipose  : soft fibro-adipose pad (E ~ 14 kPa)
 *       * LabiaMajoraL/R    : compliant fibro-adipose folds (E ~ 10 kPa; softens for age > 55y)
 *       * LabiaMinoraL/R    : ultra-soft thin hyperelastic mucosal membranes (E ~ 2.5 kPa)
 *       * ClitoralHood      : sliding thin prepuce cowl (E ~ 3.0 kPa, low cranial slide tether)
 *       * ClitoralGlans     : erectile vascular tissue (E & turgor stiffen smoothly with arousal)
 *       * VestibuleMucosa   : soft compliant introital floor (E ~ 5.5 kPa)
 *   - Multi-threaded XPBD pipeline (`bs::parallel_for` / `bs::parallel_for_range`):
 *       * Anisotropic rest-shape elastic tether + vascular turgor + Neo-Hookean stretch stiffening
 *       * Graph-colored edge stretch/compression and dihedral hinge bending constraints
 *       * Gravity & bilateral thigh abduction posture coupling
 *       * Sphere/capsule external palpation probes (kinematic and force-controlled)
 *       * Wetness-coupled Coulomb stick-slip friction (dry mucosa mu ~ 0.62 -> wet mu ~ 0.045)
 *       * Bilateral self-collision guard (Majora L/R, Minora L/R) & hood-over-glans glide barrier
 *       * Exact `PerinealContactEvent` records for BioFluid PBF lubrication mass transfer
 *       * Curvature-preserving parallel Taubin fairing and race-free parallel normal recomputation
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "anatomy/skeleton_mesh.h"

namespace bs::physics {

/// Compile-time / runtime query indicating whether FULL-edition perineal physics is active.
[[nodiscard]] constexpr bool is_perineal_physics_enabled() noexcept {
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  return true;
#else
  return false;
#endif
}

/// Sentinel probe_id assigned to bilateral tissue-to-tissue self-contact events.
inline constexpr uint32_t kPerinealSelfContactProbeId = 0xFFFFFFFFu;

/// Anatomical perineal and mucocutaneous soft-tissue region identifiers (per-vertex `uint8_t`).
enum class PerinealTissueRegion : uint8_t {
  PubicFasciaAnchor = 0u,  // Pinned / stiff deep fascia anchor (E ~ 80 kPa)
  MonsPubisAdipose = 1u,   // Soft subcutaneous fatty pad (E ~ 14 kPa)
  LabiaMajoraL = 2u,       // Left fibro-adipose fold (E ~ 10 kPa; softens for age > 55y)
  LabiaMajoraR = 3u,       // Right fibro-adipose fold (E ~ 10 kPa; softens for age > 55y)
  LabiaMinoraL = 4u,       // Left ultra-soft thin hyperelastic mucosal membrane (E ~ 2.5 kPa)
  LabiaMinoraR = 5u,       // Right ultra-soft thin hyperelastic mucosal membrane (E ~ 2.5 kPa)
  ClitoralHood = 6u,       // Sliding thin prepuce hood (E ~ 3.0 kPa; smooth cranial glide)
  ClitoralGlans = 7u,      // Erectile vascular tissue (stiffens & swells with arousal_01)
  VestibuleMucosa = 8u,    // Soft compliant introital floor (E ~ 5.5 kPa)
  Count = 9u
};

/// Resolved biomechanical material properties for a tissue region at a physiological state.
struct PerinealRegionMaterial {
  float youngs_modulus_kpa = 0.0f;    // Effective tangent Young's modulus (kPa)
  float turgor_pressure_kpa = 0.0f;   // Internal vascular / interstitial turgor pressure (kPa)
  float thickness_m = 0.0f;           // Anatomical structural sheet/pad thickness (m)
  float density_kg_m3 = 0.0f;         // Tissue bulk mass density (kg/m^3)
  float normal_tether_scale = 0.0f;   // Multiplier on rest-shape normal restoring stiffness
  float tangent_tether_scale = 0.0f;  // Multiplier on rest-shape tangential tether (low for hood glide)
  float dry_friction_mu = 0.0f;       // Boundary Coulomb friction when wetness_01 == 0
  float wet_friction_mu = 0.0f;       // Lubricated Coulomb friction when wetness_01 == 1
  float arousal_swelling_m = 0.0f;    // Outward normal vasocongestive expansion at current arousal (m)
  bool is_pinned = false;             // True for rigid fascial anchor vertices
};

/// Evaluates biomechanical material properties for `region` given adult age and arousal [0..1].
/// Returns zeroed neutral values when `BS_EDITION_FULL == 0`.
[[nodiscard]] PerinealRegionMaterial evaluate_perineal_region_material(
    PerinealTissueRegion region,
    float age_years = 28.0f,
    float arousal_01 = 0.0f) noexcept;

/// Evaluates lubrication-coupled Coulomb friction coefficient mu for `region` at `wetness_01` [0..1].
/// For mucosal regions in FULL builds: dry ~ 0.62 -> lubricated ~ 0.045. Returns 0 in CENSORED builds.
[[nodiscard]] float evaluate_mucocutaneous_friction_mu(
    PerinealTissueRegion region,
    float wetness_01) noexcept;

/// Geometric shape primitive for external palpation or anatomical contact probes.
enum class ContactProbeShape : uint8_t {
  Sphere = 0u,
  Capsule = 1u
};

/// External moving palpation or anatomical contact probe (fingertip, palm, medial thigh, garment).
///
/// Sweep convention during `step(..., dt_s)`:
///   - `position_m` (and `endpoint_b_m` for Capsule) specify the probe pose at the END of `dt_s`.
///   - Across internal substeps, the probe sweeps continuously from `(pos - velocity_mps * dt_s)`
///     to `pos` at constant `velocity_mps`, guaranteeing zero penetration at `position_m` on return.
///   - If `applied_force_n > 0.0f`, the probe operates in force-controlled palpation mode, applying
///     an exact Hertzian-weighted normal force of magnitude `applied_force_n` (N) across contacted
///     vertices along `force_dir` (or probe-to-tissue normal when `force_dir` is zero) while still
///     enforcing non-penetration and wetness-coupled tangential friction.
struct SoftTissueContactProbe {
  uint32_t probe_id = 0u;
  ContactProbeShape shape = ContactProbeShape::Sphere;
  std::array<float, 3> position_m{0.0f, 0.0f, 0.0f};
  std::array<float, 3> endpoint_b_m{0.0f, 0.0f, 0.0f};
  std::array<float, 3> velocity_mps{0.0f, 0.0f, 0.0f};
  float radius_m = 0.008f;
  float wetness_01 = 0.0f;
  float applied_force_n = 0.0f;
  std::array<float, 3> force_dir{0.0f, 0.0f, 0.0f};
  float friction_override = -1.0f;  // < 0 uses wetness-coupled mucocutaneous friction law
  bool active = true;
};

/// Exact surface contact record emitted per contacted vertex for BioFluid PBF lubrication coupling.
struct PerinealContactEvent {
  uint32_t probe_id = 0u;
  uint32_t vertex_index = 0u;
  PerinealTissueRegion region = PerinealTissueRegion::VestibuleMucosa;
  std::array<float, 3> position_m{0.0f, 0.0f, 0.0f};  // Contact point on deformed tissue surface (m)
  std::array<float, 3> normal{0.0f, 1.0f, 0.0f};      // Unit outward tissue normal toward probe
  float pressure_kpa = 0.0f;                          // Local contact normal pressure (kPa)
  float shear_stress_kpa = 0.0f;                      // Local tangential friction shear stress (kPa)
  float contact_area_m2 = 0.0f;                       // Tributary surface patch area (m^2)
  float effective_friction_mu = 0.0f;                 // Active Coulomb friction coefficient
  float effective_wetness_01 = 0.0f;                  // Effective interface wetness [0..1]
  float slip_speed_mps = 0.0f;                        // Relative tangential slip speed (m/s)
  bool is_self_contact = false;                       // True for bilateral fold-to-fold self-contact
};

/// Simulation parameters governing posture, physiology, lubrication, and XPBD numerical settings.
struct PerinealPhysicsParams {
  std::array<float, 3> gravity_mps2{0.0f, -9.81f, 0.0f};
  std::array<float, 3> bilateral_left_axis{1.0f, 0.0f, 0.0f};  // Unit axis pointing anatomically Left (+X)
  std::array<float, 3> cranial_axis{0.0f, 1.0f, 0.0f};         // Unit axis pointing cranially (+Y)
  float age_years = 28.0f;               // Adult age (18..95); postmenopausal softening ramps for age > 55
  float thigh_abduction_deg = 0.0f;      // Bilateral thigh abduction angle [0..75 deg]
  float arousal_01 = 0.0f;               // Vascular arousal / tumescence state [0..1]
  float global_wetness_01 = 0.0f;        // Baseline mucosal lubrication film [0..1]
  float viscoelastic_damping_01 = 0.28f; // Per-frame velocity damping [0..0.95]
  float bilateral_clearance_m = 0.0008f; // Minimum positive clearance between bilateral folds (m)
  float hood_glans_clearance_m = 0.0004f;// Minimum gliding clearance between ClitoralHood and ClitoralGlans (m)
  float max_displacement_m = 0.028f;     // Smooth safety bound on vertex excursion from rest (m)
  int substeps = 10;                     // XPBD substeps per `step()` call [2..32]
  int fairing_iterations = 2;            // Curvature-preserving Taubin fairing iterations [0..6]
  bool enable_gravity = true;
  bool enable_bending = true;
  bool enable_bilateral_self_collision = true;
  bool enable_fairing = true;
  bool recompute_normals = true;
  bool emit_self_contact_events = true;
};

/// Quantitative diagnostic report and contact events returned by each solver step.
struct PerinealXpbdReport {
  bool executed = false;
  size_t vertex_count = 0u;
  size_t edge_count = 0u;
  size_t hinge_count = 0u;
  size_t probe_contacts = 0u;
  size_t bilateral_collisions_resolved = 0u;
  size_t hood_glans_collisions_resolved = 0u;
  size_t non_finite_vertices = 0u;
  float mean_displacement_mm = 0.0f;
  float max_displacement_mm = 0.0f;
  float max_edge_strain_pct = 0.0f;
  float min_bilateral_clearance_mm = 0.0f;
  float max_bilateral_penetration_mm = 0.0f;
  float max_contact_pressure_kpa = 0.0f;
  std::vector<PerinealContactEvent> contact_events;
};

/// Stateful multi-threaded XPBD soft-tissue compliance solver for perineal and mucocutaneous meshes.
/// Operates directly on `anatomy::ProceduralBoneMesh` plus per-vertex `PerinealTissueRegion` IDs.
class PerinealSoftTissueXpbdSolver {
 public:
  PerinealSoftTissueXpbdSolver();
  ~PerinealSoftTissueXpbdSolver();

  PerinealSoftTissueXpbdSolver(PerinealSoftTissueXpbdSolver&& other) noexcept;
  PerinealSoftTissueXpbdSolver& operator=(PerinealSoftTissueXpbdSolver&& other) noexcept;

  PerinealSoftTissueXpbdSolver(const PerinealSoftTissueXpbdSolver&) = delete;
  PerinealSoftTissueXpbdSolver& operator=(const PerinealSoftTissueXpbdSolver&) = delete;

  /// Precomputes rest topology, graph-colored XPBD constraints, CSR adjacency, and bilateral groups.
  /// Returns false and performs no work in CENSORED builds (`BS_EDITION_FULL == 0`).
  bool initialize(
      const anatomy::ProceduralBoneMesh& rest_mesh,
      const std::vector<uint8_t>& vertex_regions);

  /// Resets live positions and velocities back to the initialized rest configuration.
  void reset(anatomy::ProceduralBoneMesh& mesh);

  /// Updates optional per-vertex surface wetness [0..1] (e.g., from BioFluid PBF wetness map).
  void set_vertex_wetness(const std::vector<float>& vertex_wetness_01);

  [[nodiscard]] bool is_initialized() const noexcept;
  [[nodiscard]] size_t vertex_count() const noexcept;

  /// Advances the coupled XPBD compliance physics by `dt_s` seconds in-place on `mesh`.
  /// Strictly a zero-cost no-op returning `executed = false` in CENSORED builds.
  [[nodiscard]] PerinealXpbdReport step(
      anatomy::ProceduralBoneMesh& mesh,
      const PerinealPhysicsParams& params,
      const std::vector<SoftTissueContactProbe>& probes = {},
      float dt_s = 0.016f);

 private:
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  struct Impl;
  std::unique_ptr<Impl> impl_;
#endif
};

/// Convenience one-shot wrapper: initializes a temporary solver and integrates `frames` steps of `dt_s`.
[[nodiscard]] PerinealXpbdReport solve_perineal_soft_tissue_xpbd(
    anatomy::ProceduralBoneMesh& mesh,
    const std::vector<uint8_t>& vertex_regions,
    const PerinealPhysicsParams& params,
    const std::vector<SoftTissueContactProbe>& probes = {},
    int frames = 12,
    float dt_s = 0.016f);

}  // namespace bs::physics
