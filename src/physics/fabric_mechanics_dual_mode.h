// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Dual-Fidelity Anisotropic Fabric Stretch, Poisson Contraction, Compressive
 * Buckling Wrinkles & Garment-Body Pressure Engine (`bs::physics`, C++20/C++23).
 *
 * Implements a universal continuum textile mechanics engine operating seamlessly
 * in both `BS_EDITION_FULL=1` and `BS_EDITION_FULL=0`:
 *   1. Dual Fidelity Modes (`SimulationFidelityMode`):
 *      - `RealtimeApprox`: 60 FPS live approximation (2-4 substeps, fast
 *        anisotropic stretch + Poisson constraint projection, analytical
 *        Cerda-Mahadevan tension-field compressive wrinkle height & normal
 *        synthesis, < 2 ms per garment frame).
 *      - `OfflineExact`: High-accuracy offline solver (24-48 substeps,
 *        triangle-level nonlinear anisotropic Holzapfel-Ogden / Hencky-StVK
 *        continuum FEM with explicit warp/weft/shear stiffness, smooth J-curve
 *        yarn-jamming stiffening, exact Grinspun-Koiter dihedral bending
 *        buckling resolving 3D out-of-plane physical folds directly in mesh
 *        geometry, continuous body-surface non-penetration projection with
 *        Coulomb friction, and viscoelastic Rayleigh damping).
 *   2. Calibrated Anisotropic Fabric Presets (`AnisotropicFabricSpec`):
 *      - `ElastaneSwimsuit`, `GymnasticsLeotard`, `CottonJersey`, `LinenWoven`,
 *        `DenimTwill`, `SilkSatin`, `TerryTowel`.
 *   3. Exact Triangle & Vertex Diagnostics (`FabricStrainWrinkleField`):
 *      - 2D material deformation gradient F = [dx/du, dx/dv], Green-Lagrange
 *        strain E = 0.5 * (F^T F - I), principal strains (eps1, eps2), world
 *        principal tension direction, compressive buckling wavelength &
 *        amplitude, and Laplace inward garment-on-skin contact pressure
 *        P_n = T1 * kappa1 + T2 * kappa2 (kPa).
 *   4. Deterministic CSR scatter-gather parallelization via `bs::parallel_for_range`.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "anatomy/skeleton_mesh.h"

namespace bs::physics {

// ============================================================================
// 1. Lightweight 3D Vector Math (Strictly No Unary -V3)
// ============================================================================

struct V3 {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
};

[[nodiscard]] inline V3 operator+(const V3& a, const V3& b) noexcept {
  return {a.x + b.x, a.y + b.y, a.z + b.z};
}
[[nodiscard]] inline V3 operator-(const V3& a, const V3& b) noexcept {
  return {a.x - b.x, a.y - b.y, a.z - b.z};
}
[[nodiscard]] inline V3 operator*(const V3& a, float s) noexcept {
  return {a.x * s, a.y * s, a.z * s};
}
[[nodiscard]] inline V3 operator*(float s, const V3& a) noexcept {
  return {a.x * s, a.y * s, a.z * s};
}
[[nodiscard]] inline V3 neg3(const V3& a) noexcept {
  return {a.x * -1.0f, a.y * -1.0f, a.z * -1.0f};
}
[[nodiscard]] inline float dot3(const V3& a, const V3& b) noexcept {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}
[[nodiscard]] inline V3 cross3(const V3& a, const V3& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
[[nodiscard]] inline float len2_3(const V3& a) noexcept {
  return dot3(a, a);
}
[[nodiscard]] inline float len3(const V3& a) noexcept {
  return std::sqrt(std::max(0.0f, dot3(a, a)));
}
[[nodiscard]] inline V3 norm3(const V3& a) noexcept {
  const float l = len3(a);
  return (l > 1.0e-8f) ? (a * (1.0f / l)) : V3{0.0f, 1.0f, 0.0f};
}

// ============================================================================
// 2. Fidelity Modes & Anisotropic Fabric Material Specifications
// ============================================================================

/// Dual-fidelity solver operating mode.
enum class SimulationFidelityMode : uint8_t {
  RealtimeApprox = 0u,  // 60 FPS live mode: 2-4 substeps + analytical wrinkle synthesis
  OfflineExact = 1u,    // Offline high-accuracy FEM: 24-48 substeps + real 3D buckling folds
};

/// Physically calibrated anisotropic fabric material presets.
enum class AnisotropicFabricPreset : uint8_t {
  ElastaneSwimsuit = 0u,   // 4-way high-stretch nylon/lycra knit, J-curve lock > 85%, nu=0.42
  GymnasticsLeotard = 1u,  // High-recovery athletic nylon-spandex tricot, snug negative ease
  CottonJersey = 2u,       // Moderate-stretch hydrophilic knit (35-50%), soft wide drapes
  LinenWoven = 3u,         // Stiff warp/weft (<4%), soft 45-deg bias shear, crisp creases
  DenimTwill = 4u,         // Heavy stiff diagonal twill, wide thick buckling folds
  SilkSatin = 5u,          // Ultra-low bending rigidity, fine cascading micro-ripples
  TerryTowel = 6u,         // Thick plush high bending stiffness loop-pile terry cloth
};

/// Physical continuum parameters for an orthotropic nonlinear textile sheet (SI units).
struct AnisotropicFabricSpec {
  AnisotropicFabricPreset preset = AnisotropicFabricPreset::ElastaneSwimsuit;

  // Mass & thickness
  float areal_mass_kg_m2 = 0.210f;        // Dry areal density rho_A (kg/m^2)
  float thickness_m = 0.00055f;           // Single-ply textile thickness t (m)

  // In-plane orthotropic membrane stiffnesses (2D membrane modulus E*t in N/m)
  float k_warp_n_m = 280.0f;              // Warp-axis initial tensile stiffness (N/m)
  float k_weft_n_m = 240.0f;              // Weft-axis initial tensile stiffness (N/m)
  float k_shear_n_m = 60.0f;              // In-plane bias shear stiffness G*t (N/m)
  float poisson_nu = 0.42f;               // In-plane Poisson ratio nu_warp_weft [0..0.48]

  // Nonlinear Holzapfel-Ogden / J-curve yarn-jamming stiffening at high elongation
  float j_curve_lock_strain = 0.85f;      // Characteristic engineering strain where fibers jam
  float j_curve_power = 4.0f;             // Smooth J-curve stiffening exponent
  float j_curve_gain = 2.8f;              // Dimensionless J-curve amplitude at lock strain

  // Out-of-plane shell bending, contact friction, negative ease & wetting coupling
  float bending_rigidity_n_m = 1.8e-5f;   // Koiter flexural rigidity B (N*m)
  float friction_skin_mu = 0.62f;         // Coulomb friction coefficient against human skin
  float pre_tension_strain_01 = 0.10f;    // Negative ease pre-stretch (e.g. snug swimsuits)
  float wet_mass_multiplier = 2.35f;      // Saturated areal mass multiplier at wetness = 1
  float wet_bend_softening_01 = 0.32f;    // Fractional bending rigidity reduction at wetness = 1

  // Buckling & viscoelastic damping controls
  float buckling_strain_threshold = 0.012f; // Compressive strain magnitude onset for buckling
  float rayleigh_damping_s = 0.0016f;       // Strain-rate viscoelastic Rayleigh damping beta (s)
  float grain_angle_rad = 0.0f;             // In-plane rotation of warp/weft grain (rad)
};

/// Returns a physically calibrated anisotropic textile specification.
[[nodiscard]] AnisotropicFabricSpec make_anisotropic_fabric_spec(
    AnisotropicFabricPreset preset) noexcept;

/// Maps an existing `BoneMaterialKind` to the closest anisotropic fabric specification.
[[nodiscard]] AnisotropicFabricSpec make_anisotropic_fabric_spec_from_material(
    anatomy::BoneMaterialKind material) noexcept;

/// Human-readable ASCII name for `AnisotropicFabricPreset`.
[[nodiscard]] const char* fabric_preset_name(AnisotropicFabricPreset preset) noexcept;

/// Human-readable ASCII name for `SimulationFidelityMode`.
[[nodiscard]] const char* fidelity_mode_name(SimulationFidelityMode mode) noexcept;

/// Solver tuning profile derived automatically from `SimulationFidelityMode`.
struct FabricSolverConfig {
  uint32_t substeps = 32u;
  uint32_t constraint_iters = 6u;
  float jacobi_relaxation = 0.72f;
  float chebyshev_rho = 0.92f;
  float air_drag_inv_s = 2.2f;
  float contact_clearance_scale = 1.0f;     // Multiplier on fabric thickness for skin clearance
  float buckling_seed_mm = 0.18f;           // Deterministic micro-imperfection for Euler buckling
  float static_friction_ratio = 1.30f;      // Static-to-kinetic Coulomb friction boost
  bool uv_warp_along_u = false;             // false: UV +V = warp, +U = weft; true: +U = warp
  bool enable_chebyshev = true;
  bool enable_koiter_bending = true;
  bool enable_analytical_wrinkle_synthesis = false;
  bool apply_analytical_wrinkle_normals = true;
};

/// Returns canonical solver configuration for `RealtimeApprox` or `OfflineExact`.
[[nodiscard]] FabricSolverConfig make_fabric_solver_config(
    SimulationFidelityMode mode) noexcept;

// ============================================================================
// 3. Triangle & Vertex Strain Tensor, Wrinkle Field & Contact Pressure
// ============================================================================

/// Per-triangle 2D continuum deformation, strain tensor, tension & buckling record.
struct TriangleStrainSample {
  float e_uu = 0.0f;                    // Green-Lagrange warp strain E_uu
  float e_vv = 0.0f;                    // Green-Lagrange weft strain E_vv
  float e_uv = 0.0f;                    // Green-Lagrange shear strain E_uv
  float warp_stretch = 1.0f;            // Fiber stretch lambda_u = ||dx/du||
  float weft_stretch = 1.0f;            // Fiber stretch lambda_v = ||dx/dv||
  float principal_strain_1 = 0.0f;      // Max principal strain eps1 (tension)
  float principal_strain_2 = 0.0f;      // Min principal strain eps2 (compression when < 0)
  V3 principal_tension_dir{0.0f, 1.0f, 0.0f};      // World unit principal tension axis
  V3 principal_compression_dir{1.0f, 0.0f, 0.0f};  // World unit principal compression axis
  float tension_1_n_m = 0.0f;           // Principal membrane tension T1 (N/m)
  float tension_2_n_m = 0.0f;           // Principal membrane tension T2 (N/m)
  float area_ratio = 1.0f;              // Local deformed/rest area ratio J = A / A0
  float wrinkle_wavelength_m = 0.0f;    // Predicted buckling wavelength lambda_w (m)
  float predicted_wrinkle_amp_m = 0.0f; // Analytical tension-field amplitude A_w (m)
  uint8_t is_buckled = 0u;              // 1 if principal_strain_2 < -buckling_threshold
};

/// Complete triangle-level and vertex-level strain, wrinkle & pressure diagnostics field.
struct FabricStrainWrinkleField {
  std::vector<TriangleStrainSample> triangles;

  // Area-weighted per-vertex fields (size == num_vertices)
  std::vector<float> vertex_principal_strain_1;
  std::vector<float> vertex_principal_strain_2;
  std::vector<V3> vertex_principal_tension_dir;
  std::vector<float> vertex_wrinkle_wavelength_m;
  std::vector<float> vertex_wrinkle_amplitude_m;          // Active mode wrinkle height (m)
  std::vector<float> vertex_geometric_wrinkle_amp_m;      // Direct 3D geometric fold lift (m)
  std::vector<float> vertex_analytical_wrinkle_amp_m;     // Analytical tension-field height (m)
  std::vector<float> vertex_normal_curvature_inv_m;       // Signed discrete curvature (1/m)
  std::vector<float> vertex_laplacian_relief_m;           // Signed 1-ring high-pass relief (m)
  std::vector<float> vertex_contact_pressure_kpa;         // Laplace P_n = T1*k1 + T2*k2 (kPa)
  std::vector<float> vertex_penetration_mm;               // Signed penetration depth (mm, >= 0)
  std::vector<uint8_t> vertex_in_contact;                 // 1 if resting against body surface
  std::vector<uint8_t> vertex_is_wrinkled;                // 1 if actively wrinkled/buckled
};

/// High-level summary diagnostics returned by `FabricMechanicsSolver::evaluate_diagnostics()`.
struct FabricMechanicsReport {
  SimulationFidelityMode mode = SimulationFidelityMode::OfflineExact;
  float max_warp_strain = 0.0f;
  float max_weft_strain = 0.0f;
  float max_shear_strain = 0.0f;
  float max_principal_strain_1 = 0.0f;
  float min_principal_strain_2 = 0.0f;
  float measured_poisson_ratio = 0.0f;
  float compressed_area_fraction = 0.0f;
  uint32_t wrinkle_vertex_count = 0u;
  float peak_wrinkle_amplitude_mm = 0.0f;
  float mean_wrinkle_amplitude_mm = 0.0f;
  float peak_geometric_wrinkle_mm = 0.0f;
  float mean_wrinkle_wavelength_mm = 0.0f;
  float mean_contact_pressure_kpa = 0.0f;
  float peak_contact_pressure_kpa = 0.0f;
  float max_penetration_mm = 0.0f;
  float mean_penetration_mm = 0.0f;
  uint32_t non_finite_vertex_count = 0u;
  uint32_t invalid_normal_count = 0u;
  double wall_time_ms = 0.0;
};

// ============================================================================
// 4. Tensile / Biaxial Loading Configuration & Results
// ============================================================================

/// Boundary-condition & external-load specification for uniaxial/biaxial textile testing.
struct FabricLoadConfig {
  float dt_s = 1.0f / 60.0f;
  uint32_t settle_steps = 1u;             // Number of macro steps to advance
  std::vector<uint8_t> pin_mask;          // 1 = Dirichlet pinned vertex, 0 = free
  std::vector<V3> pin_target_positions;   // Optional prescribed positions for pinned vertices
  std::vector<V3> external_vertex_forces; // Optional per-vertex external load forces (N)
  V3 gravity{0.0f, 0.0f, 0.0f};           // Gravitational acceleration (m/s^2)
  float wetness_01 = 0.0f;                // Uniform moisture saturation [0..1]
};

/// Measured reaction forces & strain equilibrium from `step_uniaxial_or_biaxial_load(...)`.
struct FabricLoadResult {
  V3 net_pin_reaction_force_n{};          // Vector sum of pin reaction forces (N)
  float tensile_force_magnitude_n = 0.0f; // Half-sum of |F_pin| across clamps (N)
  float max_free_residual_force_n = 0.0f; // Peak unbalanced force on free vertices (N)
  float mean_warp_strain = 0.0f;
  float mean_weft_strain = 0.0f;
  float measured_poisson_ratio = 0.0f;
  double wall_time_ms = 0.0;
};

// ============================================================================
// 5. Dual-Fidelity Anisotropic Fabric Mechanics Solver
// ============================================================================

/// Dual-mode continuum textile solver supporting live switching between
/// 60 FPS `RealtimeApprox` and high-accuracy `OfflineExact` nonlinear FEM.
class FabricMechanicsSolver {
 public:
  FabricMechanicsSolver() = default;

  /// Initializes rest topology, physical material frames, CSR scatter-gather maps,
  /// dihedral bending hinges, and vertex masses from `rest_mesh`.
  bool initialize(
      const anatomy::ProceduralBoneMesh& rest_mesh,
      const AnisotropicFabricSpec& spec,
      SimulationFidelityMode mode = SimulationFidelityMode::OfflineExact);

  /// Switches fidelity mode instantaneously without losing current deformed cloth state.
  void set_fidelity_mode(SimulationFidelityMode mode) noexcept;
  [[nodiscard]] SimulationFidelityMode fidelity_mode() const noexcept { return mode_; }

  /// Updates material properties (recomputes rest pre-tension metric and masses if changed).
  void set_fabric_spec(const AnisotropicFabricSpec& spec);
  [[nodiscard]] const AnisotropicFabricSpec& fabric_spec() const noexcept { return spec_; }

  /// Overrides solver parameters explicitly (e.g., custom substeps or UV grain convention).
  void set_solver_config(const FabricSolverConfig& cfg) noexcept { config_ = cfg; }
  [[nodiscard]] const FabricSolverConfig& solver_config() const noexcept { return config_; }

  /// Resets positions and velocities back to the initialized rest garment mesh.
  void reset_to_rest();

  /// Sets per-vertex moisture saturation [0..1] for wet added mass and bend softening.
  void set_vertex_wetness_01(const std::vector<float>& wetness_01);
  void set_uniform_wetness_01(float wetness_01);

  /// Binds every garment vertex to its closest triangle on `rest_body_mesh` so
  /// pinned vertices track body motion automatically during `step_on_body_bend`.
  bool bind_rest_body(const anatomy::ProceduralBoneMesh& rest_body_mesh);

  /// Overwrites current vertex positions (zeros velocities if `reset_vel == true`).
  bool set_vertex_positions(const std::vector<V3>& positions, bool reset_vel = true);

  /// Advances a uniaxial or biaxial tensile/shear load step (displacement- or force-controlled).
  FabricLoadResult step_uniaxial_or_biaxial_load(const FabricLoadConfig& load);

  /// Drapes and solves the garment on a bending/deforming body mesh with unilateral
  /// non-penetration contact, Coulomb skin friction, compressive buckling wrinkles,
  /// and Laplace garment-on-skin contact pressure.
  void step_on_body_bend(
      float dt_s,
      const anatomy::ProceduralBoneMesh& deformed_body_mesh,
      const std::vector<uint8_t>& pin_mask,
      const V3& gravity = V3{0.0f, -9.81f, 0.0f},
      const std::vector<V3>* optional_pin_targets = nullptr,
      float wetness_01 = -1.0f);

  /// Evaluates complete strain, wrinkle, contact pressure, penetration & timing report.
  [[nodiscard]] FabricMechanicsReport evaluate_diagnostics() const noexcept;

  /// Writes deformed positions and shading normals into `out_mesh` (preserving topology/UVs).
  bool export_deformed_mesh(anatomy::ProceduralBoneMesh& out_mesh) const;

  // Read-only state & diagnostics accessors
  [[nodiscard]] bool is_initialized() const noexcept { return initialized_; }
  [[nodiscard]] size_t vertex_count() const noexcept { return pos_.size(); }
  [[nodiscard]] size_t triangle_count() const noexcept { return tris_.size(); }
  [[nodiscard]] size_t hinge_count() const noexcept { return hinges_.size(); }
  [[nodiscard]] const std::vector<V3>& positions() const noexcept { return pos_; }
  [[nodiscard]] const std::vector<V3>& rest_positions() const noexcept { return rest_pos_; }
  [[nodiscard]] const std::vector<V3>& velocities() const noexcept { return vel_; }
  [[nodiscard]] const std::vector<V3>& normals() const noexcept { return normals_; }
  [[nodiscard]] const std::vector<V3>& last_nodal_elastic_forces() const noexcept {
    return last_elastic_forces_;
  }
  [[nodiscard]] const FabricStrainWrinkleField& strain_wrinkle_field() const noexcept {
    return field_;
  }

 private:
  struct RestTriangle {
    uint32_t i0 = 0u;
    uint32_t i1 = 0u;
    uint32_t i2 = 0u;
    float rest_area = 0.0f;
    // Inverse of 2x2 material rest edge matrix D_m = [[u1, u2], [v1, v2]]
    float b00 = 0.0f;
    float b01 = 0.0f;
    float b10 = 0.0f;
    float b11 = 0.0f;
    V3 rest_u_dir{0.0f, 1.0f, 0.0f};
    V3 rest_v_dir{1.0f, 0.0f, 0.0f};
  };

  struct BendingHinge {
    uint32_t a = 0u;  // Shared edge start
    uint32_t b = 0u;  // Shared edge end
    uint32_t c = 0u;  // Opposite vertex on triangle 0
    uint32_t d = 0u;  // Opposite vertex on triangle 1
    float rest_angle_rad = 0.0f;
    float geom_coeff = 0.0f;  // 3 * |e|^2 / (A0 + A1)
  };

  struct BodyAttachment {
    uint32_t tri_idx = 0u;
    float w0 = 1.0f;
    float w1 = 0.0f;
    float w2 = 0.0f;
    float normal_offset_m = 0.0f;
    uint8_t valid = 0u;
  };

  struct BodyColliderTri {
    V3 a{};
    V3 b{};
    V3 c{};
    V3 n{};
    V3 na{};
    V3 nb{};
    V3 nc{};
    V3 ctr{};
    float r = 0.0f;
  };

  struct BodyContactGrid {
    V3 bmin{};
    V3 bmax{};
    float cell_size = 0.020f;
    float inv_cell = 50.0f;
    float margin = 0.024f;
    int nx = 0;
    int ny = 0;
    int nz = 0;
    std::vector<BodyColliderTri> tris;
    std::vector<uint32_t> cell_offsets;
    std::vector<uint32_t> cell_tris;

    void build(const anatomy::ProceduralBoneMesh& body_mesh);
    [[nodiscard]] bool query_closest(
        const V3& p,
        V3& out_q,
        V3& out_n,
        float& out_signed_dist) const noexcept;
  };

  void rebuild_rest_metrics();
  void build_csr_adjacency();
  void recompute_vertex_normals();
  void compute_membrane_and_bending(
      const std::vector<V3>& x_cur,
      const std::vector<V3>& x_prev,
      float inv_dt_s,
      bool include_damping,
      bool include_bending);
  void run_implicit_jacobi_iters(
      uint32_t iters,
      float inv_sub_dt,
      float inv_dt2,
      const std::vector<uint8_t>* pin_mask,
      const V3& implicit_gravity,
      const std::vector<V3>* ext_forces,
      bool apply_laplacian_fallback);
  void evaluate_strain_wrinkle_and_pressure(const BodyContactGrid* body_grid);

  bool initialized_ = false;
  SimulationFidelityMode mode_ = SimulationFidelityMode::OfflineExact;
  AnisotropicFabricSpec spec_{};
  FabricSolverConfig config_{};

  // Cached source UV & topology for fast re-parameterization
  std::vector<float> rest_uv_;
  std::vector<uint32_t> indices_;
  std::vector<V3> rest_pos_;
  std::vector<V3> rest_normals_;

  // Dynamic vertex state
  std::vector<V3> pos_;
  std::vector<V3> prev_pos_;
  std::vector<V3> vel_;
  std::vector<V3> normals_;
  std::vector<float> dry_mass_;
  std::vector<float> vertex_area_;
  std::vector<float> wetness_01_;
  std::vector<float> buckling_phase_seed_;
  std::vector<float> rest_body_gap_m_;
  float char_length_m_ = 0.25f;

  // Continuum elements
  std::vector<RestTriangle> tris_;
  std::vector<BendingHinge> hinges_;

  // Deterministic CSR scatter-gather adjacency (zero-atomic parallel accumulation)
  std::vector<uint32_t> vert_tri_offsets_;
  std::vector<uint32_t> vert_tri_ids_;
  std::vector<uint8_t> vert_tri_local_slot_;

  std::vector<uint32_t> vert_hinge_offsets_;
  std::vector<uint32_t> vert_hinge_ids_;
  std::vector<uint8_t> vert_hinge_local_slot_;

  std::vector<uint32_t> vert_nbr_offsets_;
  std::vector<uint32_t> vert_nbr_ids_;

  // Per-element scratch buffers (parallel write -> parallel vertex gather)
  std::vector<std::array<V3, 3>> tri_forces_;
  std::vector<std::array<float, 3>> tri_diag_h_;
  std::vector<std::array<V3, 4>> hinge_forces_;
  std::vector<std::array<float, 4>> hinge_diag_h_;

  // Solver scratch buffers
  std::vector<V3> pred_pos_;
  std::vector<V3> iter_prev_pos_;
  std::vector<V3> iter_next_pos_;
  std::vector<V3> last_elastic_forces_;
  std::vector<float> vert_diag_h_;

  // Optional body binding & cached body collider grid
  bool has_body_binding_ = false;
  size_t bound_body_tri_count_ = 0u;
  std::vector<BodyAttachment> body_bindings_;
  BodyContactGrid body_grid_;
  bool has_last_body_grid_ = false;

  // Live diagnostics & timing
  FabricStrainWrinkleField field_;
  double last_wall_time_ms_ = 0.0;
};

/// Alias matching engine-level naming conventions.
using FabricMechanicsEngine = FabricMechanicsSolver;

}  // namespace bs::physics
