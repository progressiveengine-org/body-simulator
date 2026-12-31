// SPDX-License-Identifier: AGPL-3.0-only
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "anatomy/skeleton_mesh.h"
#include "physics/fabric_mechanics_dual_mode.h"

namespace {

using bs::anatomy::BoneMaterialKind;
using bs::anatomy::ProceduralBoneMesh;
using bs::physics::AnisotropicFabricPreset;
using bs::physics::AnisotropicFabricSpec;
using bs::physics::FabricLoadConfig;
using bs::physics::FabricLoadResult;
using bs::physics::FabricMechanicsEngine;
using bs::physics::FabricMechanicsReport;
using bs::physics::FabricMechanicsSolver;
using bs::physics::FabricStrainWrinkleField;
using bs::physics::SimulationFidelityMode;
using bs::physics::V3;
using bs::physics::fabric_preset_name;
using bs::physics::fidelity_mode_name;
using bs::physics::make_anisotropic_fabric_spec;
using bs::physics::make_anisotropic_fabric_spec_from_material;

constexpr float kPi = 3.14159265358979323846f;

void require(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] fabric_mechanics_dual_mode_test: %s\n", msg);
    std::exit(1);
  }
}

/// Builds a planar rectangular fabric strip in the XY plane:
/// x in [-width/2, +width/2], y in [0, height], z = 0, UV +V = warp (+Y), +U = weft (+X).
ProceduralBoneMesh make_planar_strip_mesh(float width_m, float height_m, int nx, int ny) {
  ProceduralBoneMesh m{};
  m.name = "TestFabricStrip";
  m.material = BoneMaterialKind::ModestyGarment;

  const size_t nv = static_cast<size_t>((nx + 1) * (ny + 1));
  m.positions.reserve(nv * 3u);
  m.normals.reserve(nv * 3u);
  m.vertex_uv.reserve(nv * 2u);

  for (int j = 0; j <= ny; ++j) {
    const float v = static_cast<float>(j) / static_cast<float>(ny);
    const float y = v * height_m;
    for (int i = 0; i <= nx; ++i) {
      const float u = static_cast<float>(i) / static_cast<float>(nx);
      const float x = (u - 0.5f) * width_m;
      m.positions.push_back(x);
      m.positions.push_back(y);
      m.positions.push_back(0.0f);
      m.normals.push_back(0.0f);
      m.normals.push_back(0.0f);
      m.normals.push_back(1.0f);
      m.vertex_uv.push_back(u);
      m.vertex_uv.push_back(v);
    }
  }

  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      const uint32_t a = static_cast<uint32_t>(j * (nx + 1) + i);
      const uint32_t b = a + 1u;
      const uint32_t c = static_cast<uint32_t>((j + 1) * (nx + 1) + i);
      const uint32_t d = c + 1u;
      // Alternating diagonals keep left-right symmetry exact.
      if (((i + j) & 1) == 0) {
        m.indices.push_back(a);
        m.indices.push_back(b);
        m.indices.push_back(d);
        m.indices.push_back(a);
        m.indices.push_back(d);
        m.indices.push_back(c);
      } else {
        m.indices.push_back(a);
        m.indices.push_back(b);
        m.indices.push_back(c);
        m.indices.push_back(b);
        m.indices.push_back(d);
        m.indices.push_back(c);
      }
    }
  }
  return m;
}

/// Evaluates a smooth bent torso/limb cylinder of radius R and centerline arc-length L.
/// Centerline starts at y=0 (straight along +Y) and bends forward toward +Z by `bend_deg`.
/// At phi=0 (z_rest = +R), the surface is the INNER COMPRESSED bend side.
/// At phi=pi (z_rest = -R), the surface is the OUTER STRETCHED bend side.
ProceduralBoneMesh make_bent_cylinder_mesh(
    float radius_m,
    float length_m,
    int n_circ,
    int n_axial,
    float bend_deg,
    bool closed_caps) {
  ProceduralBoneMesh m{};
  m.name = "BentTorsoCylinder";
  m.material = BoneMaterialKind::HumanSkin;

  const float bend_rad = bend_deg * (kPi / 180.0f);
  const size_t nv = static_cast<size_t>(n_circ * (n_axial + 1));
  m.positions.reserve(nv * 3u + (closed_caps ? 6u : 0u));
  m.normals.reserve(nv * 3u + (closed_caps ? 6u : 0u));
  m.vertex_uv.reserve(nv * 2u + (closed_caps ? 4u : 0u));

  for (int j = 0; j <= n_axial; ++j) {
    const float v = static_cast<float>(j) / static_cast<float>(n_axial);
    const float s = v * length_m;
    // Centerline position (cy, cz), tangent (ty, tz), and forward bend normal (ny_b, nz_b)
    // bending symmetrically around mid-height s = 0.5*L toward +Z.
    const float s_rel = s - 0.5f * length_m;
    float cy = s_rel;
    float cz = 0.0f;
    float alpha = 0.0f;
    if (std::fabs(bend_rad) > 1.0e-5f) {
      const float r_bend = length_m / bend_rad;
      alpha = s_rel / r_bend;  // in [-bend_rad/2, +bend_rad/2]
      cy = r_bend * std::sin(alpha);
      cz = r_bend * (1.0f - std::cos(alpha));
    }
    // Local cross-section frame: ex = (1, 0, 0), ez_in = (0, -sin(alpha), cos(alpha))
    // Points toward +Z (bend center) at alpha=0.
    const float ez_y = std::sin(alpha) * -1.0f;
    const float ez_z = std::cos(alpha);

    for (int i = 0; i < n_circ; ++i) {
      const float u = static_cast<float>(i) / static_cast<float>(n_circ);
      const float phi = u * 2.0f * kPi;
      const float sin_p = std::sin(phi);
      const float cos_p = std::cos(phi);

      const float nx_v = sin_p;
      const float ny_v = cos_p * ez_y;
      const float nz_v = cos_p * ez_z;

      const float px = radius_m * nx_v;
      const float py = cy + radius_m * ny_v;
      const float pz = cz + radius_m * nz_v;

      m.positions.push_back(px);
      m.positions.push_back(py);
      m.positions.push_back(pz);
      m.normals.push_back(nx_v);
      m.normals.push_back(ny_v);
      m.normals.push_back(nz_v);
      m.vertex_uv.push_back(u);
      m.vertex_uv.push_back(v);
    }
  }

  for (int j = 0; j < n_axial; ++j) {
    for (int i = 0; i < n_circ; ++i) {
      const int i_next = (i + 1) % n_circ;
      const uint32_t a = static_cast<uint32_t>(j * n_circ + i);
      const uint32_t b = static_cast<uint32_t>(j * n_circ + i_next);
      const uint32_t c = static_cast<uint32_t>((j + 1) * n_circ + i);
      const uint32_t d = static_cast<uint32_t>((j + 1) * n_circ + i_next);
      // Outward radial winding: (b - a) x (c - a) points outward along +radial normal.
      if (((i + j) & 1) == 0) {
        m.indices.push_back(a);
        m.indices.push_back(b);
        m.indices.push_back(c);
        m.indices.push_back(b);
        m.indices.push_back(d);
        m.indices.push_back(c);
      } else {
        m.indices.push_back(a);
        m.indices.push_back(b);
        m.indices.push_back(d);
        m.indices.push_back(a);
        m.indices.push_back(d);
        m.indices.push_back(c);
      }
    }
  }

  if (closed_caps) {
    // End-cap center vertices prevent any cloth from slipping inside hollow cylinder ends.
    auto add_cap = [&](int ring_j, float sign_dir) {
      V3 ctr{0.0f, 0.0f, 0.0f};
      for (int i = 0; i < n_circ; ++i) {
        const size_t idx = static_cast<size_t>(ring_j * n_circ + i);
        ctr.x += m.positions[idx * 3u + 0u];
        ctr.y += m.positions[idx * 3u + 1u];
        ctr.z += m.positions[idx * 3u + 2u];
      }
      ctr = ctr * (1.0f / static_cast<float>(n_circ));
      const uint32_t c_idx = static_cast<uint32_t>(m.positions.size() / 3u);
      m.positions.push_back(ctr.x);
      m.positions.push_back(ctr.y);
      m.positions.push_back(ctr.z);
      m.normals.push_back(0.0f);
      m.normals.push_back(sign_dir);
      m.normals.push_back(0.0f);
      m.vertex_uv.push_back(0.5f);
      m.vertex_uv.push_back(ring_j == 0 ? 0.0f : 1.0f);
      for (int i = 0; i < n_circ; ++i) {
        const int i_next = (i + 1) % n_circ;
        const uint32_t v0 = static_cast<uint32_t>(ring_j * n_circ + i);
        const uint32_t v1 = static_cast<uint32_t>(ring_j * n_circ + i_next);
        if (sign_dir > 0.0f) {
          m.indices.push_back(c_idx);
          m.indices.push_back(v0);
          m.indices.push_back(v1);
        } else {
          m.indices.push_back(c_idx);
          m.indices.push_back(v1);
          m.indices.push_back(v0);
        }
      }
    };
    add_cap(0, -1.0f);
    add_cap(n_axial, 1.0f);
  }

  return m;
}

/// Measures top-clamp tensile force (N) along +Y from nodal internal elastic forces.
float measure_top_clamp_force_y(
    const FabricMechanicsSolver& solver,
    int nx,
    int ny) {
  const auto& forces = solver.last_nodal_elastic_forces();
  double fy_pull = 0.0;
  for (int i = 0; i <= nx; ++i) {
    const size_t idx = static_cast<size_t>(ny * (nx + 1) + i);
    // Elastic force on top clamp pulls downward (-Y), so reaction force by clamp is -fy.
    fy_pull += static_cast<double>(forces[idx].y * -1.0f);
  }
  return static_cast<float>(fy_pull);
}

// ============================================================================
// TEST 1: Uniaxial Tensile Stretch, J-Curve Nonlinearity & Poisson Narrowing
// ============================================================================

void run_test_uniaxial_jcurve_and_poisson() {
  std::printf("[TEST 1] Uniaxial Tensile Stretch, J-Curve Nonlinearity & Poisson Narrowing...\n");

  constexpr float kWidth = 0.20f;
  constexpr float kHeight = 0.20f;
  constexpr int kNx = 14;
  constexpr int kNy = 14;
  const ProceduralBoneMesh strip = make_planar_strip_mesh(kWidth, kHeight, kNx, kNy);
  const size_t nv = strip.positions.size() / 3u;

  std::vector<uint8_t> pin_mask(nv, 0u);
  for (int i = 0; i <= kNx; ++i) {
    pin_mask[static_cast<size_t>(i)] = 1u;                          // Bottom clamp j=0
    pin_mask[static_cast<size_t>(kNy * (kNx + 1) + i)] = 1u;        // Top clamp j=kNy
  }

  // Stress-free ElastaneSwimsuit lab coupon (pre_tension=0 to isolate exact tensile curve).
  AnisotropicFabricSpec swim_spec =
      make_anisotropic_fabric_spec(AnisotropicFabricPreset::ElastaneSwimsuit);
  swim_spec.pre_tension_strain_01 = 0.0f;

  FabricMechanicsSolver swim_solver;
  require(swim_solver.initialize(strip, swim_spec, SimulationFidelityMode::OfflineExact),
          "ElastaneSwimsuit strip initialization failed");

  auto pull_to_strain = [&](FabricMechanicsSolver& solver, float strain, uint32_t steps) {
    FabricLoadConfig load{};
    load.dt_s = 1.0f / 60.0f;
    load.settle_steps = steps;
    load.pin_mask = pin_mask;
    load.pin_target_positions.resize(nv);
    const auto& rest = solver.rest_positions();
    for (size_t idx = 0u; idx < nv; ++idx) {
      load.pin_target_positions[idx] = rest[idx];
    }
    for (int i = 0; i <= kNx; ++i) {
      const size_t top_idx = static_cast<size_t>(kNy * (kNx + 1) + i);
      load.pin_target_positions[top_idx].y = kHeight * (1.0f + strain);
    }
    return solver.step_uniaxial_or_biaxial_load(load);
  };

  // Pull sequentially to 10%, 20%, 50%, 90% elongation.
  (void)pull_to_strain(swim_solver, 0.10f, 4u);
  const float f_swim_10 = measure_top_clamp_force_y(swim_solver, kNx, kNy);

  (void)pull_to_strain(swim_solver, 0.20f, 5u);
  const float f_swim_20 = measure_top_clamp_force_y(swim_solver, kNx, kNy);
  const float secant_20 = f_swim_20 / (kWidth * 0.20f);

  const FabricLoadResult res_50 = pull_to_strain(swim_solver, 0.50f, 8u);
  const float f_swim_50 = measure_top_clamp_force_y(swim_solver, kNx, kNy);
  const float secant_50 = f_swim_50 / (kWidth * 0.50f);

  // Measure real Poisson transverse waist narrowing at mid-height (j = kNy / 2).
  const auto& pos_50 = swim_solver.positions();
  const size_t mid_left = static_cast<size_t>((kNy / 2) * (kNx + 1) + 0);
  const size_t mid_right = static_cast<size_t>((kNy / 2) * (kNx + 1) + kNx);
  const float mid_width_50 = pos_50[mid_right].x - pos_50[mid_left].x;
  const float narrow_pct_50 = ((kWidth - mid_width_50) / kWidth) * 100.0f;
  const FabricMechanicsReport diag_50 = swim_solver.evaluate_diagnostics();

  (void)pull_to_strain(swim_solver, 0.90f, 8u);
  const float f_swim_90 = measure_top_clamp_force_y(swim_solver, kNx, kNy);
  const float secant_90 = f_swim_90 / (kWidth * 0.90f);
  const FabricMechanicsReport diag_90 = swim_solver.evaluate_diagnostics();

  const float j_ratio = secant_90 / std::max(1.0e-6f, secant_20);

  // DenimTwill tensile stiffness check at 10% strain.
  AnisotropicFabricSpec denim_spec =
      make_anisotropic_fabric_spec(AnisotropicFabricPreset::DenimTwill);
  denim_spec.pre_tension_strain_01 = 0.0f;
  FabricMechanicsSolver denim_solver;
  require(denim_solver.initialize(strip, denim_spec, SimulationFidelityMode::OfflineExact),
          "DenimTwill strip initialization failed");
  (void)pull_to_strain(denim_solver, 0.10f, 8u);
  const float f_denim_10 = measure_top_clamp_force_y(denim_solver, kNx, kNy);
  const float denim_to_swim_ratio = f_denim_10 / std::max(1.0e-6f, f_swim_10);

  std::printf(
      "  ElastaneSwimsuit forces: F10=%.2f N, F20=%.2f N, F50=%.2f N, F90=%.2f N\n"
      "  Secant moduli: E20=%.1f N/m, E50=%.1f N/m, E90=%.1f N/m (E90/E20=%.2fx)\n"
      "  Poisson at 50%% stretch: mid_width=%.4f m (narrowing=%.2f%%), nu_meas=%.3f (spec=%.2f)\n"
      "  DenimTwill vs Elastane at 10%% strain: F_denim=%.1f N vs F_swim=%.2f N (ratio=%.1fx)\n",
      f_swim_10, f_swim_20, f_swim_50, f_swim_90,
      secant_20, secant_50, secant_90, j_ratio,
      mid_width_50, narrow_pct_50, res_50.measured_poisson_ratio, swim_spec.poisson_nu,
      f_denim_10, f_swim_10, denim_to_swim_ratio);

  require(f_swim_20 > 0.0f && f_swim_50 > f_swim_20 && f_swim_90 > f_swim_50,
          "ElastaneSwimsuit tensile force must increase monotonically with elongation");
  require(secant_50 > secant_20 && secant_90 > secant_50,
          "ElastaneSwimsuit secant modulus must stiffen progressively (J-curve)");
  require(j_ratio > 1.8f,
          "ElastaneSwimsuit secant modulus at 90% strain must exceed 1.8x modulus at 20%");
  require(narrow_pct_50 >= 10.0f && narrow_pct_50 <= 35.0f,
          "Poisson mid-width narrowing at 50% stretch must fall within 10..35%");
  require(diag_50.measured_poisson_ratio >= 0.25f && diag_50.measured_poisson_ratio <= 0.55f,
          "Measured continuum Poisson ratio must match elastane physics (~0.42)");
  require(diag_90.non_finite_vertex_count == 0u && diag_90.invalid_normal_count == 0u,
          "90% stretch must produce finite positions and unit normals");
  require(denim_to_swim_ratio > 10.0f,
          "DenimTwill must exert > 10x higher tensile force than ElastaneSwimsuit at 10% strain");
}

// ============================================================================
// Helper: Bent-Cylinder Swimsuit Scenario (Shared by Test 2 & Test 3)
// ============================================================================

struct BentCylinderBenchmarkResult {
  FabricMechanicsReport report{};
  double mean_step_ms = 0.0;
  float inner_peak_amp_mm = 0.0f;
  float inner_mean_amp_mm = 0.0f;
  float outer_peak_amp_mm = 0.0f;
  float outer_mean_amp_mm = 0.0f;
  float inner_geom_peak_mm = 0.0f;
  float inner_fold_osc_rms_mm = 0.0f;
  float outer_mean_eps1 = 0.0f;
  float inner_mean_eps2 = 0.0f;
  int inner_curvature_sign_flips = 0;
  int inner_compressed_verts = 0;
  int outer_tension_verts = 0;
};

BentCylinderBenchmarkResult run_bent_cylinder_scenario(
    SimulationFidelityMode mode,
    FabricMechanicsSolver* out_solver_opt = nullptr) {
  constexpr float kBodyR = 0.075f;
  constexpr float kClothGap = 0.0011f;
  constexpr float kLength = 0.28f;
  constexpr int kCirc = 28;
  constexpr int kAxial = 24;
  constexpr float kMaxBendDeg = 75.0f;
  constexpr int kRampSteps = 25;
  constexpr int kSettleSteps = 8;

  const ProceduralBoneMesh body_rest =
      make_bent_cylinder_mesh(kBodyR, kLength, kCirc, kAxial, 0.0f, true);
  const ProceduralBoneMesh cloth_rest =
      make_bent_cylinder_mesh(kBodyR + kClothGap, kLength, kCirc, kAxial, 0.0f, false);

  const AnisotropicFabricSpec swim_spec =
      make_anisotropic_fabric_spec(AnisotropicFabricPreset::ElastaneSwimsuit);

  FabricMechanicsSolver local_solver;
  FabricMechanicsSolver& solver = (out_solver_opt != nullptr) ? *out_solver_opt : local_solver;
  require(solver.initialize(cloth_rest, swim_spec, mode), "Sleeve solver init failed");
  require(solver.bind_rest_body(body_rest), "Rest body binding failed");

  const size_t nv = cloth_rest.positions.size() / 3u;
  std::vector<uint8_t> pin_mask(nv, 0u);
  for (int i = 0; i < kCirc; ++i) {
    pin_mask[static_cast<size_t>(i)] = 1u;                         // Bottom hem ring
    pin_mask[static_cast<size_t>(kAxial * kCirc + i)] = 1u;        // Top hem ring
  }

  const V3 gravity{0.0f, -9.81f, 0.0f};
  double total_step_ms = 0.0;
  const int total_steps = kRampSteps + kSettleSteps;

  for (int step = 1; step <= total_steps; ++step) {
    const float t = std::min(1.0f, static_cast<float>(step) / static_cast<float>(kRampSteps));
    const float bend_deg = kMaxBendDeg * t;
    const ProceduralBoneMesh body_bent =
        make_bent_cylinder_mesh(kBodyR, kLength, kCirc, kAxial, bend_deg, true);
    solver.step_on_body_bend(1.0f / 60.0f, body_bent, pin_mask, gravity);
    total_step_ms += solver.evaluate_diagnostics().wall_time_ms;
  }

  BentCylinderBenchmarkResult res{};
  res.report = solver.evaluate_diagnostics();
  res.mean_step_ms = total_step_ms / static_cast<double>(total_steps);

  const FabricStrainWrinkleField& field = solver.strain_wrinkle_field();
  const auto& rest = solver.rest_positions();

  double inner_amp_sum = 0.0, outer_amp_sum = 0.0;
  double inner_eps2_sum = 0.0, outer_eps1_sum = 0.0;
  double inner_geom_sum = 0.0, inner_geom_sq = 0.0;
  int inner_cnt = 0, outer_cnt = 0;

  for (int j = 3; j <= kAxial - 3; ++j) {
    for (int i = 0; i < kCirc; ++i) {
      const size_t idx = static_cast<size_t>(j * kCirc + i);
      const float zr = rest[idx].z;
      const float amp_mm = field.vertex_wrinkle_amplitude_m[idx] * 1000.0f;
      const float geom_mm = field.vertex_geometric_wrinkle_amp_m[idx] * 1000.0f;
      const float eps1 = field.vertex_principal_strain_1[idx];
      const float eps2 = field.vertex_principal_strain_2[idx];

      if (zr > 0.55f * kBodyR) {
        // Inner compressed bend side (+Z).
        res.inner_peak_amp_mm = std::max(res.inner_peak_amp_mm, amp_mm);
        res.inner_geom_peak_mm = std::max(res.inner_geom_peak_mm, geom_mm);
        inner_amp_sum += static_cast<double>(amp_mm);
        inner_geom_sum += static_cast<double>(geom_mm);
        inner_geom_sq += static_cast<double>(geom_mm * geom_mm);
        inner_eps2_sum += static_cast<double>(eps2);
        inner_cnt += 1;
        if (eps2 < -0.04f) res.inner_compressed_verts += 1;
      } else if (zr < -0.55f * kBodyR) {
        // Outer stretched bend side (-Z).
        res.outer_peak_amp_mm = std::max(res.outer_peak_amp_mm, amp_mm);
        outer_amp_sum += static_cast<double>(amp_mm);
        outer_eps1_sum += static_cast<double>(eps1);
        outer_cnt += 1;
        if (eps1 > 0.08f) res.outer_tension_verts += 1;
      }
    }
  }

  res.inner_mean_amp_mm = (inner_cnt > 0) ? static_cast<float>(inner_amp_sum / inner_cnt) : 0.0f;
  res.outer_mean_amp_mm = (outer_cnt > 0) ? static_cast<float>(outer_amp_sum / outer_cnt) : 0.0f;
  res.inner_mean_eps2 = (inner_cnt > 0) ? static_cast<float>(inner_eps2_sum / inner_cnt) : 0.0f;
  res.outer_mean_eps1 = (outer_cnt > 0) ? static_cast<float>(outer_eps1_sum / outer_cnt) : 0.0f;
  if (inner_cnt > 0) {
    const double mean_g = inner_geom_sum / static_cast<double>(inner_cnt);
    const double var_g = std::max(0.0, (inner_geom_sq / static_cast<double>(inner_cnt)) - mean_g * mean_g);
    res.inner_fold_osc_rms_mm = static_cast<float>(std::sqrt(var_g));
  }

  // Count curvature / relief sign oscillations along the inner crease centerline (i == 0, phi == 0).
  int prev_sign = 0;
  for (int j = 2; j <= kAxial - 2; ++j) {
    const size_t idx = static_cast<size_t>(j * kCirc + 0);
    const float relief = field.vertex_laplacian_relief_m[idx] * 1000.0f;
    const int sgn = (relief > 0.04f) ? 1 : ((relief < -0.04f) ? -1 : 0);
    if (sgn != 0) {
      if (prev_sign != 0 && sgn != prev_sign) {
        res.inner_curvature_sign_flips += 1;
      }
      prev_sign = sgn;
    }
  }

  return res;
}

// ============================================================================
// TEST 2 & TEST 3: Body-Bend Buckling Wrinkles + Dual-Mode Benchmark
// ============================================================================

void run_tests_body_bend_and_dual_mode() {
  std::printf("[TEST 2] Real Body-Bend Compression Buckling Wrinkles (75 deg Torso/Limb)...\n");
  FabricMechanicsEngine offline_solver;
  const BentCylinderBenchmarkResult off =
      run_bent_cylinder_scenario(SimulationFidelityMode::OfflineExact, &offline_solver);

  std::printf(
      "  OfflineExact: peak_wrinkle=%.2f mm (inner_peak=%.2f mm, inner_mean=%.2f mm, "
      "outer_peak=%.2f mm, outer_mean=%.2f mm)\n"
      "  OfflineExact: wrinkle_verts=%u, curv_flips=%d, fold_osc_rms=%.3f mm, "
      "outer_eps1=%.3f, inner_eps2=%.3f\n"
      "  OfflineExact: max_pen=%.4f mm, mean_P=%.3f kPa (peak=%.3f kPa), mean_step=%.2f ms\n",
      off.report.peak_wrinkle_amplitude_mm, off.inner_peak_amp_mm, off.inner_mean_amp_mm,
      off.outer_peak_amp_mm, off.outer_mean_amp_mm,
      off.report.wrinkle_vertex_count, off.inner_curvature_sign_flips, off.inner_fold_osc_rms_mm,
      off.outer_mean_eps1, off.inner_mean_eps2,
      off.report.max_penetration_mm, off.report.mean_contact_pressure_kpa,
      off.report.peak_contact_pressure_kpa, off.mean_step_ms);

  require(off.report.peak_wrinkle_amplitude_mm > 1.2f && off.inner_peak_amp_mm > 1.2f,
          "Inner compressed bend must form physical 3D buckling wrinkles > 1.2 mm");
  require(off.report.wrinkle_vertex_count > 0u,
          "Wrinkle vertex count must be strictly positive on bent inner sleeve");
  require(off.inner_curvature_sign_flips >= 2,
          "Inner bend fold must exhibit oscillatory curvature (alternating crests & troughs)");
  require(off.outer_mean_eps1 > 0.08f,
          "Stretched outer bend side must exhibit positive axial tension eps1 > 0.08");
  require(off.outer_peak_amp_mm < 0.25f * off.inner_peak_amp_mm &&
              off.outer_mean_amp_mm < 0.25f * off.inner_mean_amp_mm,
          "Stretched outer bend side must stay smooth (< 25% of inner wrinkle amplitude)");
  require(off.report.max_penetration_mm < 0.3f,
          "Body penetration must stay strictly below 0.3 mm");
  require(off.report.mean_contact_pressure_kpa > 0.2f,
          "Laplace inward garment-on-skin contact pressure must exceed 0.2 kPa");
  require(off.report.non_finite_vertex_count == 0u && off.report.invalid_normal_count == 0u,
          "OfflineExact must produce 0 NaNs and strictly unit normals");

  std::printf("[TEST 3] Dual-Mode Benchmark (RealtimeApprox vs OfflineExact)...\n");
  FabricMechanicsEngine rt_solver;
  const BentCylinderBenchmarkResult rt =
      run_bent_cylinder_scenario(SimulationFidelityMode::RealtimeApprox, &rt_solver);

  std::printf(
      "  RealtimeApprox: mean_step=%.2f ms (speedup=%.2fx vs OfflineExact %.2f ms)\n"
      "  RealtimeApprox: peak_ana_wrinkle=%.2f mm, peak_geom_wrinkle=%.2f mm, fold_osc_rms=%.3f mm\n"
      "  RealtimeApprox: outer_eps1=%.3f, inner_eps2=%.3f, comp_area=%.2f (off=%.2f), max_pen=%.4f mm\n",
      rt.mean_step_ms, off.mean_step_ms / std::max(1.0e-4, rt.mean_step_ms), off.mean_step_ms,
      rt.report.peak_wrinkle_amplitude_mm, rt.inner_geom_peak_mm, rt.inner_fold_osc_rms_mm,
      rt.outer_mean_eps1, rt.inner_mean_eps2, rt.report.compressed_area_fraction,
      off.report.compressed_area_fraction, rt.report.max_penetration_mm);

  require(rt.mean_step_ms < 10.0,
          "RealtimeApprox must run well within 10 ms real-time frame budget");
  require(rt.mean_step_ms < off.mean_step_ms * 0.45,
          "RealtimeApprox must be significantly faster than OfflineExact");
  require(off.inner_geom_peak_mm > rt.inner_geom_peak_mm * 1.5f &&
              off.inner_fold_osc_rms_mm > rt.inner_fold_osc_rms_mm * 1.5f,
          "OfflineExact must resolve sharper higher-fidelity 3D geometric buckling folds");
  require(off.report.max_penetration_mm <= rt.report.max_penetration_mm + 0.05f &&
              rt.report.max_penetration_mm < 0.3f,
          "Both modes must prevent body penetration, with OfflineExact at least as tight");
  require(rt.outer_mean_eps1 > 0.08f && rt.inner_mean_eps2 < -0.04f,
          "RealtimeApprox must agree with OfflineExact on stretched outer and compressed inner zones");
  require(rt.report.compressed_area_fraction > 0.15f && off.report.compressed_area_fraction > 0.15f,
          "Both modes must agree on substantial compressed fold area fraction");
  require(rt.report.non_finite_vertex_count == 0u && rt.report.invalid_normal_count == 0u,
          "RealtimeApprox must produce 0 NaNs and strictly unit normals");

  // Verify live fidelity-mode switching and mesh export.
  require(rt_solver.fidelity_mode() == SimulationFidelityMode::RealtimeApprox,
          "Initial mode mismatch");
  rt_solver.set_fidelity_mode(SimulationFidelityMode::OfflineExact);
  require(rt_solver.fidelity_mode() == SimulationFidelityMode::OfflineExact,
          "Live mode switch to OfflineExact failed");
  ProceduralBoneMesh exported{};
  require(offline_solver.export_deformed_mesh(exported), "Mesh export failed");
  require(exported.positions.size() == offline_solver.vertex_count() * 3u &&
              exported.normals.size() == offline_solver.vertex_count() * 3u,
          "Exported mesh buffers must match solver vertex count");
}

// ============================================================================
// TEST 4: Anisotropic Warp vs Weft vs Bias (45 deg) Compliance + Wetting & Presets
// ============================================================================

void run_test_anisotropic_bias_and_wetting() {
  std::printf("[TEST 4] Anisotropic LinenWoven Warp (0 deg) vs Weft (90 deg) vs Bias (45 deg)...\n");

  constexpr float kWidth = 0.20f;
  constexpr float kHeight = 0.20f;
  constexpr int kNx = 12;
  constexpr int kNy = 12;
  constexpr float kTotalLoadN = 42.0f;

  const ProceduralBoneMesh strip = make_planar_strip_mesh(kWidth, kHeight, kNx, kNy);
  const size_t nv = strip.positions.size() / 3u;

  std::vector<uint8_t> pin_mask(nv, 0u);
  for (int i = 0; i <= kNx; ++i) {
    pin_mask[static_cast<size_t>(i)] = 1u;  // Bottom clamp fixed
  }

  std::vector<V3> ext_forces(nv, V3{0.0f, 0.0f, 0.0f});
  const float per_top_vert_f = kTotalLoadN / static_cast<float>(kNx + 1);
  for (int i = 0; i <= kNx; ++i) {
    const size_t top_idx = static_cast<size_t>(kNy * (kNx + 1) + i);
    ext_forces[top_idx] = V3{0.0f, per_top_vert_f, 0.0f};
  }

  auto measure_elongation_for_grain = [&](float grain_deg) -> float {
    AnisotropicFabricSpec spec = make_anisotropic_fabric_spec(AnisotropicFabricPreset::LinenWoven);
    spec.grain_angle_rad = grain_deg * (kPi / 180.0f);
    spec.pre_tension_strain_01 = 0.0f;

    FabricMechanicsSolver solver;
    require(solver.initialize(strip, spec, SimulationFidelityMode::OfflineExact),
            "LinenWoven strip init failed");

    FabricLoadConfig load{};
    load.dt_s = 1.0f / 60.0f;
    load.settle_steps = 12u;
    load.pin_mask = pin_mask;
    load.pin_target_positions = solver.rest_positions();
    load.external_vertex_forces = ext_forces;
    (void)solver.step_uniaxial_or_biaxial_load(load);

    const auto& pos = solver.positions();
    double top_y = 0.0;
    for (int i = 0; i <= kNx; ++i) {
      top_y += static_cast<double>(pos[static_cast<size_t>(kNy * (kNx + 1) + i)].y);
    }
    const float mean_top_y = static_cast<float>(top_y / static_cast<double>(kNx + 1));
    return (mean_top_y - kHeight) / kHeight;
  };

  const float strain_warp_0 = measure_elongation_for_grain(0.0f);
  const float strain_weft_90 = measure_elongation_for_grain(90.0f);
  const float strain_bias_45 = measure_elongation_for_grain(45.0f);
  const float bias_to_warp = strain_bias_45 / std::max(1.0e-6f, strain_warp_0);

  std::printf(
      "  LinenWoven equal-load (%.0f N) strain: warp_0deg=%.4f, weft_90deg=%.4f, "
      "bias_45deg=%.4f (bias/warp=%.2fx)\n",
      kTotalLoadN, strain_warp_0, strain_weft_90, strain_bias_45, bias_to_warp);

  require(strain_warp_0 > 0.002f && strain_weft_90 > strain_warp_0,
          "LinenWoven weft (90 deg) must be slightly more compliant than warp (0 deg)");
  require(bias_to_warp > 3.0f,
          "LinenWoven must stretch > 3x more along 45-deg bias than along 0-deg warp under equal load");

  // Verify wet added-mass gravity sag and bend softening on CottonJersey.
  auto measure_wet_sag = [&](float wetness) -> float {
    const AnisotropicFabricSpec jersey =
        make_anisotropic_fabric_spec(AnisotropicFabricPreset::CottonJersey);
    FabricMechanicsSolver solver;
    require(solver.initialize(strip, jersey, SimulationFidelityMode::OfflineExact),
            "CottonJersey init failed");
    std::vector<uint8_t> top_pin(nv, 0u);
    for (int i = 0; i <= kNx; ++i) {
      top_pin[static_cast<size_t>(kNy * (kNx + 1) + i)] = 1u;  // Hang from top edge
    }
    FabricLoadConfig load{};
    load.dt_s = 1.0f / 60.0f;
    load.settle_steps = 10u;
    load.pin_mask = top_pin;
    load.pin_target_positions = solver.rest_positions();
    load.gravity = V3{0.0f, -9.81f, 0.0f};
    load.wetness_01 = wetness;
    (void)solver.step_uniaxial_or_biaxial_load(load);

    double bot_y = 0.0;
    for (int i = 0; i <= kNx; ++i) {
      bot_y += static_cast<double>(solver.positions()[static_cast<size_t>(i)].y);
    }
    return static_cast<float>(bot_y / static_cast<double>(kNx + 1));
  };

  const float dry_bot_y = measure_wet_sag(0.0f);
  const float wet_bot_y = measure_wet_sag(1.0f);
  std::printf("  CottonJersey gravity hang bottom Y: dry=%.5f m, wet=%.5f m (extra sag=%.3f mm)\n",
              dry_bot_y, wet_bot_y, (dry_bot_y - wet_bot_y) * 1000.0f);
  require(wet_bot_y < dry_bot_y,
          "Saturated wet fabric must sag further under gravity due to wet_mass_multiplier");

  // Validate all 7 material presets and BoneMaterialKind mapping.
  const std::array<AnisotropicFabricPreset, 7> all_presets = {
      AnisotropicFabricPreset::ElastaneSwimsuit,
      AnisotropicFabricPreset::GymnasticsLeotard,
      AnisotropicFabricPreset::CottonJersey,
      AnisotropicFabricPreset::LinenWoven,
      AnisotropicFabricPreset::DenimTwill,
      AnisotropicFabricPreset::SilkSatin,
      AnisotropicFabricPreset::TerryTowel,
  };
  for (AnisotropicFabricPreset p : all_presets) {
    const AnisotropicFabricSpec sp = make_anisotropic_fabric_spec(p);
    require(sp.areal_mass_kg_m2 > 0.05f && sp.thickness_m > 0.0001f, "Invalid preset mass/thickness");
    require(sp.k_warp_n_m > 10.0f && sp.k_weft_n_m > 10.0f && sp.k_shear_n_m > 5.0f,
            "Invalid preset stiffnesses");
    require(sp.poisson_nu > 0.1f && sp.poisson_nu < 0.5f, "Invalid preset Poisson ratio");
    require(sp.bending_rigidity_n_m > 0.0f && sp.wet_mass_multiplier > 1.5f,
            "Invalid preset bending/wetting parameters");
    require(fabric_preset_name(p)[0] != '\0', "Preset name empty");
  }
  require(make_anisotropic_fabric_spec(AnisotropicFabricPreset::DenimTwill).bending_rigidity_n_m >
              10.0f * make_anisotropic_fabric_spec(AnisotropicFabricPreset::ElastaneSwimsuit)
                          .bending_rigidity_n_m,
          "DenimTwill must have much higher bending rigidity than ElastaneSwimsuit");
  require(make_anisotropic_fabric_spec(AnisotropicFabricPreset::TerryTowel).bending_rigidity_n_m >
              100.0f * make_anisotropic_fabric_spec(AnisotropicFabricPreset::SilkSatin)
                           .bending_rigidity_n_m,
          "TerryTowel must have >> SilkSatin bending rigidity");
  require(make_anisotropic_fabric_spec_from_material(BoneMaterialKind::ModestyGarment).preset ==
              AnisotropicFabricPreset::ElastaneSwimsuit,
          "ModestyGarment must map to ElastaneSwimsuit");
  require(fidelity_mode_name(SimulationFidelityMode::RealtimeApprox)[0] != '\0' &&
              fidelity_mode_name(SimulationFidelityMode::OfflineExact)[0] != '\0',
          "Fidelity mode names must be non-empty");
}

}  // namespace

int main() {
  std::printf("=== Dual-Fidelity Anisotropic Fabric Mechanics Benchmark (BS_EDITION_FULL=%d) ===\n",
#ifdef BS_EDITION_FULL
              BS_EDITION_FULL
#else
              -1
#endif
  );

  run_test_uniaxial_jcurve_and_poisson();
  run_tests_body_bend_and_dual_mode();
  run_test_anisotropic_bias_and_wetting();

  std::printf("[PASS] All Dual-Fidelity Anisotropic Fabric Mechanics tests succeeded!\n");
  return 0;
}
