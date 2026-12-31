// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Standalone verification suite for the Multi-Threaded Perineal and Mucocutaneous Soft-Tissue
 * XPBD Compliance Physics Engine (`src/physics/perineal_soft_tissue_xpbd.h/.cpp`).
 *
 * Compiles and passes with zero warnings under BOTH `-DBS_EDITION_FULL=1` and `-DBS_EDITION_FULL=0`.
 */
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

#include "anatomy/skeleton_mesh.h"
#include "physics/perineal_soft_tissue_xpbd.h"

namespace {

int g_failures = 0;

void expect(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] %s\n", msg);
    ++g_failures;
  }
}

using bs::anatomy::ProceduralBoneMesh;
using bs::physics::ContactProbeShape;
using bs::physics::PerinealContactEvent;
using bs::physics::PerinealPhysicsParams;
using bs::physics::PerinealSoftTissueXpbdSolver;
using bs::physics::PerinealTissueRegion;
using bs::physics::PerinealXpbdReport;
using bs::physics::SoftTissueContactProbe;

struct SyntheticPerinealRig {
  ProceduralBoneMesh mesh;
  std::vector<uint8_t> regions;
};

/// Appends a smooth curved rectangular grid patch with outward +Z normal and optional border anchor pinning.
void append_patch(
    SyntheticPerinealRig& rig,
    float cx,
    float cy,
    float cz,
    float width_x,
    float height_y,
    float dome_z,
    int nx,
    int ny,
    PerinealTissueRegion region,
    bool pin_border) {
  const uint32_t base = static_cast<uint32_t>(rig.mesh.positions.size() / 3u);
  for (int iy = 0; iy < ny; ++iy) {
    const float v = static_cast<float>(iy) / static_cast<float>(ny - 1);
    const float y = cy + (v - 0.5f) * height_y;
    const float vy = 2.0f * v - 1.0f;
    for (int ix = 0; ix < nx; ++ix) {
      const float u = static_cast<float>(ix) / static_cast<float>(nx - 1);
      const float x = cx + (u - 0.5f) * width_x;
      const float ux = 2.0f * u - 1.0f;
      const float env = std::max(0.0f, 1.0f - ux * ux) * std::max(0.0f, 1.0f - vy * vy);
      const float z = cz + dome_z * env;
      rig.mesh.positions.push_back(x);
      rig.mesh.positions.push_back(y);
      rig.mesh.positions.push_back(z);
      rig.mesh.normals.push_back(0.0f);
      rig.mesh.normals.push_back(0.0f);
      rig.mesh.normals.push_back(1.0f);
      const bool is_edge = pin_border && (ix == 0 || ix == nx - 1 || iy == 0 || iy == ny - 1);
      rig.regions.push_back(static_cast<uint8_t>(is_edge ? PerinealTissueRegion::PubicFasciaAnchor : region));
    }
  }
  for (int iy = 0; iy + 1 < ny; ++iy) {
    for (int ix = 0; ix + 1 < nx; ++ix) {
      const uint32_t a = base + static_cast<uint32_t>(iy * nx + ix);
      const uint32_t b = a + 1u;
      const uint32_t c = base + static_cast<uint32_t>((iy + 1) * nx + ix);
      const uint32_t d = c + 1u;
      rig.mesh.indices.push_back(a);
      rig.mesh.indices.push_back(b);
      rig.mesh.indices.push_back(d);
      rig.mesh.indices.push_back(a);
      rig.mesh.indices.push_back(d);
      rig.mesh.indices.push_back(c);
    }
  }
}

/// Appends a closed anatomical fold ellipsoid/tube with verified outward CCW normals.
void append_fold_tube(
    SyntheticPerinealRig& rig,
    float cx,
    float cy,
    float cz,
    float rx,
    float ry,
    float rz,
    int nu,
    int nv,
    PerinealTissueRegion region,
    bool pin_poles) {
  constexpr float kPi = 3.14159265358979323846f;
  const uint32_t base = static_cast<uint32_t>(rig.mesh.positions.size() / 3u);
  for (int iu = 0; iu < nu; ++iu) {
    const float u = static_cast<float>(iu) / static_cast<float>(nu - 1);
    const float s_u = std::max(0.0f, std::sin(kPi * u));
    const float ct = 0.28f + 0.72f * std::pow(s_u, 0.65f);
    const float y = cy + (2.0f * u - 1.0f) * ry;
    const float ny_base = (2.0f * u - 1.0f) * 0.45f;
    for (int iv = 0; iv < nv; ++iv) {
      const float phi = 2.0f * kPi * static_cast<float>(iv) / static_cast<float>(nv);
      const float cp = std::cos(phi);
      const float sp = std::sin(phi);
      const float x = cx + rx * ct * cp;
      const float z = cz + rz * ct * sp;
      const float nx = cp / std::max(1e-4f, rx);
      const float ny = ny_base / std::max(1e-4f, ry);
      const float nz = sp / std::max(1e-4f, rz);
      const float nl = std::sqrt(nx * nx + ny * ny + nz * nz);
      rig.mesh.positions.push_back(x);
      rig.mesh.positions.push_back(y);
      rig.mesh.positions.push_back(z);
      rig.mesh.normals.push_back(nx / nl);
      rig.mesh.normals.push_back(ny / nl);
      rig.mesh.normals.push_back(nz / nl);
      const bool is_pole = pin_poles && (iu == 0 || iu == nu - 1);
      rig.regions.push_back(static_cast<uint8_t>(is_pole ? PerinealTissueRegion::PubicFasciaAnchor : region));
    }
  }
  for (int iu = 0; iu + 1 < nu; ++iu) {
    for (int iv = 0; iv < nv; ++iv) {
      const int ivn = (iv + 1) % nv;
      const uint32_t a = base + static_cast<uint32_t>(iu * nv + iv);
      const uint32_t b = base + static_cast<uint32_t>(iu * nv + ivn);
      const uint32_t c = base + static_cast<uint32_t>((iu + 1) * nv + iv);
      const uint32_t d = base + static_cast<uint32_t>((iu + 1) * nv + ivn);
      // Outward CCW winding checked against radial normal: (c - a) x (b - a) points outward
      rig.mesh.indices.push_back(a);
      rig.mesh.indices.push_back(c);
      rig.mesh.indices.push_back(d);
      rig.mesh.indices.push_back(a);
      rig.mesh.indices.push_back(d);
      rig.mesh.indices.push_back(b);
    }
  }
}

/// Builds a complete bilaterally symmetric multi-part anatomical perineal mesh with all 9 regions.
SyntheticPerinealRig build_full_perineal_test_rig() {
  SyntheticPerinealRig rig{};
  rig.mesh.name = "Test_PerinealMucocutaneous";

  // 1. MonsPubisAdipose pad superiorly (y in [+0.028, +0.068])
  append_patch(rig, 0.0f, 0.048f, 0.012f, 0.056f, 0.040f, 0.008f, 11, 9,
               PerinealTissueRegion::MonsPubisAdipose, true);

  // 2. Paired bilateral LabiaMajoraL (+X) and LabiaMajoraR (-X), medial margins at +/-5.5 mm
  append_fold_tube(rig, +0.0120f, -0.005f, 0.006f, 0.0065f, 0.032f, 0.0080f, 15, 16,
                   PerinealTissueRegion::LabiaMajoraL, true);
  append_fold_tube(rig, -0.0120f, -0.005f, 0.006f, 0.0065f, 0.032f, 0.0080f, 15, 16,
                   PerinealTissueRegion::LabiaMajoraR, true);

  // 3. Paired thin bilateral LabiaMinoraL (+X) and LabiaMinoraR (-X), medial margins at +/-1.2 mm
  append_fold_tube(rig, +0.0028f, -0.006f, 0.007f, 0.0016f, 0.024f, 0.0055f, 13, 12,
                   PerinealTissueRegion::LabiaMinoraL, true);
  append_fold_tube(rig, -0.0028f, -0.006f, 0.007f, 0.0016f, 0.024f, 0.0055f, 13, 12,
                   PerinealTissueRegion::LabiaMinoraR, true);

  // 4. ClitoralGlans erectile dome + overlying sliding ClitoralHood cowl
  append_fold_tube(rig, 0.0f, 0.018f, 0.0080f, 0.0030f, 0.0035f, 0.0030f, 9, 12,
                   PerinealTissueRegion::ClitoralGlans, false);
  append_patch(rig, 0.0f, 0.020f, 0.0135f, 0.014f, 0.016f, 0.0022f, 11, 11,
               PerinealTissueRegion::ClitoralHood, false);

  // 5. VestibuleMucosa introital floor recessed cleanly between the folds
  append_patch(rig, 0.0f, -0.008f, -0.0020f, 0.014f, 0.034f, -0.0025f, 9, 11,
               PerinealTissueRegion::VestibuleMucosa, true);

  return rig;
}

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)

float mean_region_axis_shift_mm(
    const ProceduralBoneMesh& rest_mesh,
    const ProceduralBoneMesh& live_mesh,
    const std::vector<uint8_t>& regions,
    PerinealTissueRegion target,
    int axis) {
  const size_t nv = rest_mesh.positions.size() / 3u;
  double sum = 0.0;
  size_t cnt = 0u;
  const uint8_t ru = static_cast<uint8_t>(target);
  for (size_t i = 0u; i < nv; ++i) {
    if (regions[i] != ru) continue;
    sum += static_cast<double>(live_mesh.positions[i * 3u + static_cast<size_t>(axis)] -
                               rest_mesh.positions[i * 3u + static_cast<size_t>(axis)]);
    ++cnt;
  }
  return (cnt > 0u) ? static_cast<float>((sum / static_cast<double>(cnt)) * 1000.0) : 0.0f;
}

float max_region_disp_mm(
    const ProceduralBoneMesh& rest_mesh,
    const ProceduralBoneMesh& live_mesh,
    const std::vector<uint8_t>& regions,
    PerinealTissueRegion target) {
  const size_t nv = rest_mesh.positions.size() / 3u;
  float best = 0.0f;
  const uint8_t ru = static_cast<uint8_t>(target);
  for (size_t i = 0u; i < nv; ++i) {
    if (regions[i] != ru) continue;
    const float dx = live_mesh.positions[i * 3u] - rest_mesh.positions[i * 3u];
    const float dy = live_mesh.positions[i * 3u + 1u] - rest_mesh.positions[i * 3u + 1u];
    const float dz = live_mesh.positions[i * 3u + 2u] - rest_mesh.positions[i * 3u + 2u];
    best = std::max(best, std::sqrt(dx * dx + dy * dy + dz * dz) * 1000.0f);
  }
  return best;
}

/// Measures controlled patch indentation under an identical localized force-controlled probe.
float measure_patch_indentation_mm(
    PerinealTissueRegion region,
    float age_years,
    float arousal_01,
    float force_n,
    PerinealXpbdReport& out_rep) {
  SyntheticPerinealRig rig{};
  rig.mesh.name = "CompliancePatch";
  append_patch(rig, 0.0f, 0.0f, 0.0f, 0.036f, 0.036f, 0.001f, 13, 13, region, true);
  const ProceduralBoneMesh rest = rig.mesh;

  PerinealPhysicsParams params{};
  params.enable_gravity = false;
  params.enable_bilateral_self_collision = false;
  params.enable_fairing = true;
  params.age_years = age_years;
  params.arousal_01 = arousal_01;
  params.substeps = 10;

  SoftTissueContactProbe probe{};
  probe.probe_id = 1u;
  probe.shape = ContactProbeShape::Sphere;
  probe.position_m = {0.0f, 0.0f, 0.0070f};
  probe.radius_m = 0.0060f;
  probe.applied_force_n = force_n;
  probe.force_dir = {0.0f, 0.0f, -1.0f};
  probe.wetness_01 = 0.0f;

  PerinealSoftTissueXpbdSolver solver;
  expect(solver.initialize(rig.mesh, rig.regions), "Compliance patch solver must initialize");
  for (int f = 0; f < 16; ++f) {
    out_rep = solver.step(rig.mesh, params, {probe}, 0.016f);
  }
  // Measure net inward (-Z) indentation at the patch center relative to arousal rest baseline
  SyntheticPerinealRig baseline_rig{};
  baseline_rig.mesh.name = "CompliancePatchBaseline";
  append_patch(baseline_rig, 0.0f, 0.0f, 0.0f, 0.036f, 0.036f, 0.001f, 13, 13, region, true);
  PerinealSoftTissueXpbdSolver base_solver;
  (void)base_solver.initialize(baseline_rig.mesh, baseline_rig.regions);
  for (int f = 0; f < 16; ++f) {
    (void)base_solver.step(baseline_rig.mesh, params, {}, 0.016f);
  }
  // Center vertex is at (6, 6) in 13x13 grid
  const size_t cidx = static_cast<size_t>(6 * 13 + 6);
  const float indent_m = baseline_rig.mesh.positions[cidx * 3u + 2u] - rig.mesh.positions[cidx * 3u + 2u];
  (void)rest;
  return indent_m * 1000.0f;
}

void test_full_compliance_hierarchy() {
  std::printf("[Test 1] Per-structure compliance hierarchy, postmenopausal softening & glans arousal turgor\n");

  const float force_n = 0.22f;
  PerinealXpbdReport rep_min{}, rep_maj{}, rep_maj_old{}, rep_mons{}, rep_vest{}, rep_gl_fl{}, rep_gl_ar{}, rep_pin{};
  const float d_minora = measure_patch_indentation_mm(PerinealTissueRegion::LabiaMinoraL, 28.0f, 0.0f, force_n, rep_min);
  const float d_majora = measure_patch_indentation_mm(PerinealTissueRegion::LabiaMajoraL, 28.0f, 0.0f, force_n, rep_maj);
  const float d_majora_75y = measure_patch_indentation_mm(PerinealTissueRegion::LabiaMajoraL, 75.0f, 0.0f, force_n, rep_maj_old);
  const float d_mons = measure_patch_indentation_mm(PerinealTissueRegion::MonsPubisAdipose, 28.0f, 0.0f, force_n, rep_mons);
  const float d_vest = measure_patch_indentation_mm(PerinealTissueRegion::VestibuleMucosa, 28.0f, 0.0f, force_n, rep_vest);
  const float d_glans_flaccid = measure_patch_indentation_mm(PerinealTissueRegion::ClitoralGlans, 28.0f, 0.0f, force_n, rep_gl_fl);
  const float d_glans_aroused = measure_patch_indentation_mm(PerinealTissueRegion::ClitoralGlans, 28.0f, 1.0f, force_n, rep_gl_ar);
  const float d_anchor = measure_patch_indentation_mm(PerinealTissueRegion::PubicFasciaAnchor, 28.0f, 0.0f, force_n, rep_pin);

  std::printf("  Indent (F=%.2f N): Minora=%.2fmm Vestibule=%.2fmm Majora28y=%.2fmm Majora75y=%.2fmm Mons=%.2fmm\n",
              force_n, d_minora, d_vest, d_majora, d_majora_75y, d_mons);
  std::printf("  Indent Glans: flaccid=%.2fmm vs aroused=%.2fmm | PubicFasciaAnchor=%.4fmm\n",
              d_glans_flaccid, d_glans_aroused, d_anchor);

  expect(rep_min.executed && rep_min.non_finite_vertices == 0u, "Compliance solver must execute with 0 NaNs");
  expect(d_minora > d_majora * 1.65f, "Ultra-soft LabiaMinora must displace substantially more than LabiaMajora");
  expect(d_majora > d_mons * 1.15f, "LabiaMajora (10 kPa) must displace more than firmer MonsPubis (14 kPa)");
  expect(d_minora > d_mons * 2.20f, "LabiaMinora (2.5 kPa) must displace >2.2x more than MonsPubis (14 kPa)");
  expect(d_vest > d_majora, "VestibuleMucosa (5.5 kPa) must be softer than LabiaMajora (10 kPa)");
  expect(d_majora_75y > d_majora * 1.15f, "Postmenopausal LabiaMajora (age 75) must soften vs young adult (age 28)");
  expect(d_glans_flaccid > d_glans_aroused * 2.0f, "Aroused ClitoralGlans turgor must stiffen >2x vs flaccid");
  expect(std::fabs(d_anchor) < 0.01f, "PubicFasciaAnchor must remain rigidly pinned (~0.00 mm)");

  // Verify vascular arousal swelling expands ClitoralGlans outward cleanly
  const auto mat_fl = bs::physics::evaluate_perineal_region_material(PerinealTissueRegion::ClitoralGlans, 28.0f, 0.0f);
  const auto mat_ar = bs::physics::evaluate_perineal_region_material(PerinealTissueRegion::ClitoralGlans, 28.0f, 1.0f);
  expect(mat_ar.youngs_modulus_kpa > mat_fl.youngs_modulus_kpa * 3.0f &&
             mat_ar.turgor_pressure_kpa > mat_fl.turgor_pressure_kpa * 10.0f &&
             mat_ar.arousal_swelling_m > 0.0015f,
         "ClitoralGlans material must increase E, turgor pressure, and radial swelling with arousal_01");
}

void test_full_thigh_abduction_and_gravity() {
  std::printf("[Test 2] Bilateral thigh abduction (0 -> 45 deg) symmetry, cleft parting & stability\n");

  SyntheticPerinealRig rig0 = build_full_perineal_test_rig();
  const ProceduralBoneMesh rest = rig0.mesh;
  SyntheticPerinealRig rig45 = rig0;

  PerinealPhysicsParams p0{};
  p0.thigh_abduction_deg = 0.0f;
  p0.enable_gravity = true;
  p0.gravity_mps2 = {0.0f, -9.81f, 0.0f};
  p0.substeps = 10;

  PerinealPhysicsParams p45 = p0;
  p45.thigh_abduction_deg = 45.0f;

  const auto rep0 = bs::physics::solve_perineal_soft_tissue_xpbd(rig0.mesh, rig0.regions, p0, {}, 14, 0.016f);
  const auto rep45 = bs::physics::solve_perineal_soft_tissue_xpbd(rig45.mesh, rig45.regions, p45, {}, 14, 0.016f);

  const float maj_l_dx = mean_region_axis_shift_mm(rest, rig45.mesh, rig45.regions, PerinealTissueRegion::LabiaMajoraL, 0);
  const float maj_r_dx = mean_region_axis_shift_mm(rest, rig45.mesh, rig45.regions, PerinealTissueRegion::LabiaMajoraR, 0);
  const float min_l_dx = mean_region_axis_shift_mm(rest, rig45.mesh, rig45.regions, PerinealTissueRegion::LabiaMinoraL, 0);
  const float min_r_dx = mean_region_axis_shift_mm(rest, rig45.mesh, rig45.regions, PerinealTissueRegion::LabiaMinoraR, 0);
  const float maj_sym_err = std::fabs(maj_l_dx + maj_r_dx);
  const float min_sym_err = std::fabs(min_l_dx + min_r_dx);
  const float total_cleft_open_mm = (maj_l_dx - maj_r_dx);
  const float total_minora_open_mm = (min_l_dx - min_r_dx);

  std::printf("  Abduction 45 deg: Majora L=%+.2fmm R=%+.2fmm (open=+%.2fmm symErr=%.4fmm) | Minora L=%+.2fmm R=%+.2fmm (open=+%.2fmm symErr=%.4fmm)\n",
              maj_l_dx, maj_r_dx, total_cleft_open_mm, maj_sym_err,
              min_l_dx, min_r_dx, total_minora_open_mm, min_sym_err);
  std::printf("  MinClearance: 0deg=%.2fmm -> 45deg=%.2fmm | maxEdgeStrain=%.2f%% | nonFinite=%zu\n",
              rep0.min_bilateral_clearance_mm, rep45.min_bilateral_clearance_mm,
              rep45.max_edge_strain_pct, rep45.non_finite_vertices);

  expect(rep45.executed && rep45.non_finite_vertices == 0u, "Abduction solve must have 0 NaNs");
  expect(maj_l_dx > 2.5f && maj_r_dx < -2.5f, "45 deg abduction must part LabiaMajora L (+X) and R (-X)");
  expect(min_l_dx > 1.5f && min_r_dx < -1.5f, "45 deg abduction must part LabiaMinora L (+X) and R (-X)");
  expect(maj_sym_err < 0.08f && min_sym_err < 0.08f, "Bilateral abduction parting must be mirror-symmetric");
  expect(total_cleft_open_mm > 5.0f && rep45.min_bilateral_clearance_mm > rep0.min_bilateral_clearance_mm + 0.8f,
         "45 deg abduction must widen the pudendal cleft cleanly");
  expect(rep45.max_edge_strain_pct < 25.0f, "Abduction must not cause edge-strain blowup (< 25%)");
  const float anchor_drift = max_region_disp_mm(rest, rig45.mesh, rig45.regions, PerinealTissueRegion::PubicFasciaAnchor);
  expect(anchor_drift < 0.01f, "PubicFasciaAnchor vertices must stay rigidly anchored during abduction");

  // Gravity posture coupling: standing (-Y) vs supine (-Z) shifts soft folds along world gravity
  SyntheticPerinealRig rig_sup = build_full_perineal_test_rig();
  PerinealPhysicsParams p_sup = p0;
  p_sup.gravity_mps2 = {0.0f, 0.0f, -9.81f};
  const auto rep_sup = bs::physics::solve_perineal_soft_tissue_xpbd(rig_sup.mesh, rig_sup.regions, p_sup, {}, 14, 0.016f);
  const float dz_stand = mean_region_axis_shift_mm(rest, rig0.mesh, rig0.regions, PerinealTissueRegion::LabiaMinoraL, 2);
  const float dz_supine = mean_region_axis_shift_mm(rest, rig_sup.mesh, rig_sup.regions, PerinealTissueRegion::LabiaMinoraL, 2);
  std::printf("  Gravity posture check: standing_dz=%+.3fmm vs supine_dz=%+.3fmm\n", dz_stand, dz_supine);
  expect(rep_sup.non_finite_vertices == 0u && dz_supine < dz_stand - 0.02f,
         "Supine gravity (-Z) must settle soft folds more posteriorly than upright standing (-Y)");
}

void test_full_lubrication_friction_and_hood_glide() {
  std::printf("[Test 3] Lubrication-coupled Coulomb friction (dry=0.0 vs wet=0.95) & ClitoralHood cranial glide\n");

  const float mu_dry = bs::physics::evaluate_mucocutaneous_friction_mu(PerinealTissueRegion::ClitoralHood, 0.0f);
  const float mu_wet95 = bs::physics::evaluate_mucocutaneous_friction_mu(PerinealTissueRegion::ClitoralHood, 0.95f);
  const float mu_wet100 = bs::physics::evaluate_mucocutaneous_friction_mu(PerinealTissueRegion::ClitoralHood, 1.0f);
  std::printf("  Friction curve: mu(0.0)=%.3f, mu(0.95)=%.4f, mu(1.0)=%.3f\n", mu_dry, mu_wet95, mu_wet100);
  expect(std::fabs(mu_dry - 0.62f) < 0.02f, "Dry mucosa friction must be ~0.62");
  expect(std::fabs(mu_wet100 - 0.045f) < 0.01f, "Fully lubricated mucosa friction must be ~0.045");
  expect(mu_wet95 < 0.07f, "Wetness 0.95 mucosa friction must drop below 0.07");

  auto run_hood_slide = [](float wetness_01, float& out_hood_dy_mm, float& out_min_hood_glans_mm,
                           PerinealXpbdReport& out_rep) {
    SyntheticPerinealRig rig = build_full_perineal_test_rig();
    const ProceduralBoneMesh rest = rig.mesh;
    PerinealSoftTissueXpbdSolver solver;
    expect(solver.initialize(rig.mesh, rig.regions), "Hood glide solver must initialize");

    PerinealPhysicsParams params{};
    params.enable_gravity = false;
    params.global_wetness_01 = wetness_01;
    params.substeps = 12;
    params.fairing_iterations = 1;
    params.viscoelastic_damping_01 = 0.25f;

    // Fingertip probe indented 2.5 mm into ClitoralHood (surface at z ~ 0.0157m) sweeping cranially (+Y)
    const float dt = 0.016f;
    const float v_y = 0.036f;  // 36 mm/s cranial stroke (~9.2 mm total travel over 16 frames)
    SoftTissueContactProbe finger{};
    finger.probe_id = 77u;
    finger.shape = ContactProbeShape::Sphere;
    finger.radius_m = 0.0060f;
    finger.position_m = {0.0f, 0.0170f, 0.0190f};  // bottom of sphere at z = 0.0130m (~2.7 mm indentation)
    finger.velocity_mps = {0.0f, v_y, 0.0f};
    finger.wetness_01 = wetness_01;

    // Initial settling contact (2 stationary frames)
    finger.velocity_mps = {0.0f, 0.0f, 0.0f};
    for (int f = 0; f < 3; ++f) {
      out_rep = solver.step(rig.mesh, params, {finger}, dt);
    }
    // Smooth cranial tangential sweep (+Y)
    finger.velocity_mps = {0.0f, v_y, 0.0f};
    for (int f = 0; f < 16; ++f) {
      finger.position_m[1] += v_y * dt;
      out_rep = solver.step(rig.mesh, params, {finger}, dt);
    }

    out_hood_dy_mm = mean_region_axis_shift_mm(rest, rig.mesh, rig.regions, PerinealTissueRegion::ClitoralHood, 1);

    // Verify hood stays clear above glans centroid without clipping through glans dome
    float min_gap_m = std::numeric_limits<float>::max();
    const size_t nv = rig.mesh.positions.size() / 3u;
    for (size_t i = 0u; i < nv; ++i) {
      if (rig.regions[i] != static_cast<uint8_t>(PerinealTissueRegion::ClitoralHood)) continue;
      for (size_t j = 0u; j < nv; ++j) {
        if (rig.regions[j] != static_cast<uint8_t>(PerinealTissueRegion::ClitoralGlans)) continue;
        const float dx = rig.mesh.positions[i * 3u] - rig.mesh.positions[j * 3u];
        const float dy = rig.mesh.positions[i * 3u + 1u] - rig.mesh.positions[j * 3u + 1u];
        const float dz = rig.mesh.positions[i * 3u + 2u] - rig.mesh.positions[j * 3u + 2u];
        min_gap_m = std::min(min_gap_m, std::sqrt(dx * dx + dy * dy + dz * dz));
      }
    }
    out_min_hood_glans_mm = min_gap_m * 1000.0f;
  };

  float dry_dy_mm = 0.0f, wet_dy_mm = 0.0f;
  float dry_hg_mm = 0.0f, wet_hg_mm = 0.0f;
  PerinealXpbdReport dry_rep{}, wet_rep{};
  run_hood_slide(0.0f, dry_dy_mm, dry_hg_mm, dry_rep);
  run_hood_slide(0.95f, wet_dy_mm, wet_hg_mm, wet_rep);

  std::printf("  Hood cranial retraction: dry(w=0.0)=%+.2fmm vs wet(w=0.95)=%+.2fmm (ratio=%.2fx)\n",
              dry_dy_mm, wet_dy_mm, dry_dy_mm / std::max(0.05f, std::fabs(wet_dy_mm)));
  std::printf("  Min hood-glans distance: dry=%.2fmm, wet=%.2fmm | contacts: dry=%zu, wet=%zu\n",
              dry_hg_mm, wet_hg_mm, dry_rep.probe_contacts, wet_rep.probe_contacts);

  expect(dry_rep.non_finite_vertices == 0u && wet_rep.non_finite_vertices == 0u,
         "Tangential friction runs must produce 0 NaNs");
  expect(dry_dy_mm > 2.2f, "Dry tangential finger stroke must smoothly retract ClitoralHood (> 2.2 mm)");
  expect(dry_dy_mm > wet_dy_mm * 2.2f,
         "Dry tangential probe must drag/retract ClitoralHood substantially more (>2.2x) than lubricated probe");
  expect(dry_hg_mm >= 0.30f && wet_hg_mm >= 0.30f,
         "Sliding ClitoralHood must maintain positive clearance over ClitoralGlans without clipping");

  // Also verify Capsule probe entering the midline parts bilateral LabiaMinora L & R cleanly
  SyntheticPerinealRig cap_rig = build_full_perineal_test_rig();
  const ProceduralBoneMesh cap_rest = cap_rig.mesh;
  SoftTissueContactProbe cap{};
  cap.probe_id = 88u;
  cap.shape = ContactProbeShape::Capsule;
  cap.position_m = {0.0f, -0.022f, 0.007f};
  cap.endpoint_b_m = {0.0f, +0.010f, 0.007f};
  cap.radius_m = 0.0075f;
  cap.wetness_01 = 0.85f;
  PerinealPhysicsParams cp{};
  cp.enable_gravity = false;
  cp.substeps = 10;
  const auto crep = bs::physics::solve_perineal_soft_tissue_xpbd(cap_rig.mesh, cap_rig.regions, cp, {cap}, 10, 0.016f);
  const float part_l_dx = mean_region_axis_shift_mm(cap_rest, cap_rig.mesh, cap_rig.regions, PerinealTissueRegion::LabiaMinoraL, 0);
  const float part_r_dx = mean_region_axis_shift_mm(cap_rest, cap_rig.mesh, cap_rig.regions, PerinealTissueRegion::LabiaMinoraR, 0);
  std::printf("  Capsule parting check: LabiaMinora L=%+.2fmm R=%+.2fmm contacts=%zu\n", part_l_dx, part_r_dx, crep.probe_contacts);
  expect(crep.executed && crep.non_finite_vertices == 0u && part_l_dx > 1.5f && part_r_dx < -1.5f && crep.probe_contacts > 0u,
         "Midline capsule probe must part LabiaMinora L (+X) and R (-X) smoothly and emit contact events");
}

void test_full_bilateral_self_collision_and_events() {
  std::printf("[Test 4] Bilateral self-collision guard (penetration <= 0.2 mm) & PerinealContactEvent validation\n");

  SyntheticPerinealRig rig = build_full_perineal_test_rig();
  PerinealSoftTissueXpbdSolver solver;
  expect(solver.initialize(rig.mesh, rig.regions), "Bilateral self-collision solver must initialize");

  PerinealPhysicsParams params{};
  params.enable_gravity = false;
  params.enable_bilateral_self_collision = true;
  params.bilateral_clearance_m = 0.0008f;  // 0.8 mm positive clearance target
  params.emit_self_contact_events = true;
  params.global_wetness_01 = 0.40f;
  params.substeps = 12;

  // Two opposing lateral capsule probes pressing Left (-X) and Right (+X) folds firmly into midline collision
  SoftTissueContactProbe probe_l{};
  probe_l.probe_id = 101u;
  probe_l.shape = ContactProbeShape::Capsule;
  probe_l.radius_m = 0.0080f;
  probe_l.position_m = {+0.0220f, -0.020f, 0.0065f};
  probe_l.endpoint_b_m = {+0.0220f, +0.012f, 0.0065f};
  probe_l.wetness_01 = 0.35f;

  SoftTissueContactProbe probe_r{};
  probe_r.probe_id = 102u;
  probe_r.shape = ContactProbeShape::Capsule;
  probe_r.radius_m = 0.0080f;
  probe_r.position_m = {-0.0220f, -0.020f, 0.0065f};
  probe_r.endpoint_b_m = {-0.0220f, +0.012f, 0.0065f};
  probe_r.wetness_01 = 0.35f;

  // Squeeze inward steadily over 16 frames (inner probe faces advance from +/-14.0mm to +/-0.2mm,
  // driving both LabiaMajora L/R and LabiaMinora L/R into firm active bilateral self-collision!)
  const float dt = 0.016f;
  const float v_sq = 0.054f;  // 54 mm/s inward squeeze (13.8 mm travel per side -> inner faces at +/-0.2mm)
  PerinealXpbdReport rep{};
  for (int f = 0; f < 16; ++f) {
    probe_l.position_m[0] -= v_sq * dt;
    probe_l.endpoint_b_m[0] -= v_sq * dt;
    probe_l.velocity_mps = {-v_sq, 0.0f, 0.0f};
    probe_r.position_m[0] += v_sq * dt;
    probe_r.endpoint_b_m[0] += v_sq * dt;
    probe_r.velocity_mps = {+v_sq, 0.0f, 0.0f};
    rep = solver.step(rig.mesh, params, {probe_l, probe_r}, dt);
  }

  // Validate every single emitted PerinealContactEvent record
  size_t seen_probe_l = 0u, seen_probe_r = 0u, seen_self = 0u, invalid_events = 0u;
  double total_area_mm2 = 0.0;
  for (const PerinealContactEvent& ev : rep.contact_events) {
    const float nlen = std::sqrt(ev.normal[0] * ev.normal[0] +
                                 ev.normal[1] * ev.normal[1] +
                                 ev.normal[2] * ev.normal[2]);
    const bool ok_pos = std::isfinite(ev.position_m[0]) && std::isfinite(ev.position_m[1]) && std::isfinite(ev.position_m[2]);
    const bool ok_nrm = std::isfinite(nlen) && std::fabs(nlen - 1.0f) < 1e-3f;
    const bool ok_val = std::isfinite(ev.pressure_kpa) && ev.pressure_kpa > 0.0f &&
                        std::isfinite(ev.contact_area_m2) && ev.contact_area_m2 > 0.0f &&
                        static_cast<uint8_t>(ev.region) < static_cast<uint8_t>(PerinealTissueRegion::Count) &&
                        ev.effective_wetness_01 >= 0.0f && ev.effective_wetness_01 <= 1.0f &&
                        ev.effective_friction_mu >= 0.03f && ev.effective_friction_mu <= 0.80f;
    if (!ok_pos || !ok_nrm || !ok_val) ++invalid_events;
    if (ev.probe_id == 101u) ++seen_probe_l;
    else if (ev.probe_id == 102u) ++seen_probe_r;
    else if (ev.is_self_contact) ++seen_self;
    total_area_mm2 += static_cast<double>(ev.contact_area_m2) * 1.0e6;
  }

  // Also check explicit direct vertex-X separation between opposing medial surfaces
  float min_maj_l_x = std::numeric_limits<float>::max();
  float max_maj_r_x = -std::numeric_limits<float>::max();
  float min_min_l_x = std::numeric_limits<float>::max();
  float max_min_r_x = -std::numeric_limits<float>::max();
  const size_t nv = rig.mesh.positions.size() / 3u;
  for (size_t i = 0u; i < nv; ++i) {
    const float x = rig.mesh.positions[i * 3u];
    const auto r = static_cast<PerinealTissueRegion>(rig.regions[i]);
    if (r == PerinealTissueRegion::LabiaMajoraL) min_maj_l_x = std::min(min_maj_l_x, x);
    else if (r == PerinealTissueRegion::LabiaMajoraR) max_maj_r_x = std::max(max_maj_r_x, x);
    else if (r == PerinealTissueRegion::LabiaMinoraL) min_min_l_x = std::min(min_min_l_x, x);
    else if (r == PerinealTissueRegion::LabiaMinoraR) max_min_r_x = std::max(max_min_r_x, x);
  }
  const float maj_gap_mm = (min_maj_l_x - max_maj_r_x) * 1000.0f;
  const float min_gap_mm = (min_min_l_x - max_min_r_x) * 1000.0f;

  std::printf("  Bilateral squeeze: reportMinClear=%.3fmm maxPen=%.3fmm | MajoraGap=%.3fmm MinoraGap=%.3fmm\n",
              rep.min_bilateral_clearance_mm, rep.max_bilateral_penetration_mm, maj_gap_mm, min_gap_mm);
  std::printf("  Events: total=%zu (probeL=%zu probeR=%zu self=%zu invalid=%zu) maxP=%.2fkPa area=%.1fmm^2 bilatRes=%zu\n",
              rep.contact_events.size(), seen_probe_l, seen_probe_r, seen_self, invalid_events,
              rep.max_contact_pressure_kpa, total_area_mm2, rep.bilateral_collisions_resolved);

  expect(rep.executed && rep.non_finite_vertices == 0u, "Bilateral squeeze must finish with 0 NaNs");
  expect(rep.max_bilateral_penetration_mm <= 0.2f, "Bilateral self-collision penetration must stay <= 0.2 mm");
  expect(rep.min_bilateral_clearance_mm > 0.0f && maj_gap_mm > 0.0f && min_gap_mm > 0.0f,
         "Pressing L & R folds together must maintain strictly positive bilateral clearance");
  expect(rep.bilateral_collisions_resolved > 0u && seen_self > 0u,
         "Firm bilateral squeeze must actively engage the self-collision guard and emit self-contact events");
  expect(invalid_events == 0u, "Every emitted PerinealContactEvent must pass strict validity checks");
  expect(seen_probe_l > 0u && seen_probe_r > 0u,
         "Both opposing contact probes must emit valid PerinealContactEvent records");
  expect(rep.max_contact_pressure_kpa > 0.1f && total_area_mm2 > 5.0,
         "Emitted contact events must carry realistic positive kPa pressure and contact patch area");
}

#else  // BS_EDITION_FULL == 0 (CENSORED)

void test_censored_noop_stubs() {
  std::printf("[Test CENSORED] Verifying strict zero-cost no-op stubs under BS_EDITION_FULL=0\n");

  expect(!bs::physics::is_perineal_physics_enabled(), "is_perineal_physics_enabled() must be false in CENSORED");
  const auto mat = bs::physics::evaluate_perineal_region_material(PerinealTissueRegion::LabiaMinoraL, 28.0f, 1.0f);
  const float mu = bs::physics::evaluate_mucocutaneous_friction_mu(PerinealTissueRegion::LabiaMinoraL, 0.0f);
  expect(mat.youngs_modulus_kpa == 0.0f && mat.turgor_pressure_kpa == 0.0f && mu == 0.0f,
         "Material and friction queries must return zero defaults in CENSORED");

  SyntheticPerinealRig rig = build_full_perineal_test_rig();
  const std::vector<float> orig_pos = rig.mesh.positions;

  PerinealSoftTissueXpbdSolver solver;
  expect(!solver.initialize(rig.mesh, rig.regions), "initialize() must return false in CENSORED");
  expect(!solver.is_initialized() && solver.vertex_count() == 0u, "Solver must stay uninitialized in CENSORED");

  PerinealPhysicsParams params{};
  params.thigh_abduction_deg = 45.0f;
  params.arousal_01 = 1.0f;
  SoftTissueContactProbe probe{};
  probe.position_m = {0.0f, 0.0f, 0.005f};
  probe.radius_m = 0.010f;
  probe.applied_force_n = 0.50f;

  const auto rep = solver.step(rig.mesh, params, {probe}, 0.016f);
  const auto rep2 = bs::physics::solve_perineal_soft_tissue_xpbd(rig.mesh, rig.regions, params, {probe}, 8, 0.016f);

  expect(!rep.executed && rep.contact_events.empty() && !rep2.executed && rep2.contact_events.empty(),
         "step() and solve wrapper must be clean no-ops in CENSORED");
  expect(rig.mesh.positions == orig_pos, "Mesh positions must be bit-for-bit unchanged in CENSORED");
}

#endif

}  // namespace

int main() {
  std::printf("=== Perineal & Mucocutaneous Multi-Part Soft-Tissue XPBD Physics Test (FULL=%d) ===\n",
              static_cast<int>(bs::physics::is_perineal_physics_enabled()));

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  expect(bs::physics::is_perineal_physics_enabled(), "is_perineal_physics_enabled() must be true in FULL");
  test_full_compliance_hierarchy();
  test_full_thigh_abduction_and_gravity();
  test_full_lubrication_friction_and_hood_glide();
  test_full_bilateral_self_collision_and_events();
#else
  test_censored_noop_stubs();
#endif

  if (g_failures == 0) {
    std::printf("[PASS] All Perineal Soft-Tissue XPBD Physics checks passed (FULL=%d)!\n",
                static_cast<int>(bs::physics::is_perineal_physics_enabled()));
    return 0;
  }
  std::fprintf(stderr, "[SUMMARY] %d failure(s)\n", g_failures);
  return 1;
}
