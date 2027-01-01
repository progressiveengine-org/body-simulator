// SPDX-License-Identifier: AGPL-3.0-only
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

#include "anatomy/skeleton_mesh.h"
#include "core/body_params.h"
#include "physics/breast_bra_support_physics.h"

namespace {

using bs::BodyGenome;
using bs::BiologicalSex;
using bs::anatomy::BoneMaterialKind;
using bs::anatomy::ProceduralBoneMesh;
using bs::anatomy::ProceduralSkeleton;
using bs::physics::BilateralBreastSpec;
using bs::physics::BraAttachmentState;
using bs::physics::BraMechanicsSpec;
using bs::physics::BraSupportPreset;
using bs::physics::BraWearStage;
using bs::physics::BreastBraDeformReport;
using bs::physics::BreastBraMeshDeformConfig;
using bs::physics::BreastBraSolverConfig;
using bs::physics::BreastBraSupportSolver;
using bs::physics::BreastDynamicState;
using bs::physics::BreastSide;
using bs::physics::BreastTissueSpec;
using bs::physics::TorsoMotionInput;
using bs::physics::apply_breast_bra_deformation_to_skeleton;
using bs::physics::bra_support_preset_name;
using bs::physics::bra_wear_stage_name;
using bs::physics::make_bilateral_breast_spec_from_genome;
using bs::physics::make_bra_mechanics_spec;

constexpr float kPi = 3.14159265358979323846f;

void require(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] breast_bra_support_physics_test: %s\n", msg);
    std::exit(1);
  }
}

void recompute_mesh_normals(ProceduralBoneMesh& m) {
  const size_t nv = m.positions.size() / 3u;
  m.normals.assign(nv * 3u, 0.0f);
  for (size_t t = 0u; t + 2u < m.indices.size(); t += 3u) {
    const uint32_t ia = m.indices[t];
    const uint32_t ib = m.indices[t + 1u];
    const uint32_t ic = m.indices[t + 2u];
    const float ax = m.positions[ia * 3u], ay = m.positions[ia * 3u + 1u], az = m.positions[ia * 3u + 2u];
    const float bx = m.positions[ib * 3u], by = m.positions[ib * 3u + 1u], bz = m.positions[ib * 3u + 2u];
    const float cx = m.positions[ic * 3u], cy = m.positions[ic * 3u + 1u], cz = m.positions[ic * 3u + 2u];
    const float ex = bx - ax, ey = by - ay, ez = bz - az;
    const float fx = cx - ax, fy = cy - ay, fz = cz - az;
    const float nx = ey * fz - ez * fy;
    const float ny = ez * fx - ex * fz;
    const float nz = ex * fy - ey * fx;
    for (uint32_t id : {ia, ib, ic}) {
      m.normals[id * 3u] += nx;
      m.normals[id * 3u + 1u] += ny;
      m.normals[id * 3u + 2u] += nz;
    }
  }
  for (size_t i = 0u; i < nv; ++i) {
    const float nx = m.normals[i * 3u];
    const float ny = m.normals[i * 3u + 1u];
    const float nz = m.normals[i * 3u + 2u];
    const float l = std::sqrt(nx * nx + ny * ny + nz * nz);
    if (l > 1.0e-8f) {
      m.normals[i * 3u] = nx / l;
      m.normals[i * 3u + 1u] = ny / l;
      m.normals[i * 3u + 2u] = nz / l;
    } else {
      m.normals[i * 3u] = 0.0f;
      m.normals[i * 3u + 1u] = 0.0f;
      m.normals[i * 3u + 2u] = 1.0f;
    }
  }
}

/// Evaluates a smooth procedural female thoracic + bilateral breast surface point (Y-up, standing bare).
std::array<float, 3> eval_torso_surface_pt(float u_theta, float v_height, float radial_offset_m) {
  const float y_lo = 0.96f;
  const float y_hi = 1.48f;
  const float y = y_lo + v_height * (y_hi - y_lo);
  const float th = u_theta * 2.0f * kPi;
  const float st = std::sin(th);
  const float ct = std::cos(th);

  // Smooth shoulder dome tapering at top (v > 0.88) so shoulder crest normals point upward (+Y).
  const float sh_t = std::clamp((v_height - 0.86f) / 0.14f, 0.0f, 1.0f);
  const float sh_taper = 1.0f - 0.42f * sh_t * sh_t;
  const float waist_cinch = -0.018f * std::exp(-std::pow((v_height - 0.15f) / 0.14f, 2.0f));
  const float rx = (0.148f + waist_cinch) * sh_taper + radial_offset_m;
  const float rz = (0.084f + 0.5f * waist_cinch) * sh_taper + radial_offset_m;

  float x = rx * st;
  float z = rz * ct;

  // Bilateral female breast mounds on anterior chest (ct > 0), centered at x = +/- 0.086 m, y = 1.255 m.
  if (ct > 0.0f) {
    const float ax = std::fabs(x);
    const float dx = (ax - 0.086f) / 0.062f;
    const float dy = (y - 1.255f) / 0.058f;
    const float r2 = dx * dx + dy * dy;
    if (r2 < 2.4f) {
      const float dome = std::exp(-r2 * 1.45f) * std::clamp((ct - 0.05f) / 0.45f, 0.0f, 1.0f);
      z += 0.056f * dome;
    }
  }
  return {x, y, z};
}

/// Builds a synthetic adult female skeleton containing Skin_IntegumentTorso, Adipose_TorsoSubcutaneous,
/// Cloth_Bra_EverydayUnderwire, and a control Bone_Vertebra_T6 part.
ProceduralSkeleton make_synthetic_torso_and_bra_skeleton(
    int n_theta = 48,
    int n_rows = 40,
    float bra_rest_offset_m = 0.0022f) {
  ProceduralSkeleton skel{};

  auto build_shell = [&](const char* name, BoneMaterialKind mat, float offset_m, float v_min, float v_max) {
    ProceduralBoneMesh m{};
    m.name = name;
    m.material = mat;
    const size_t nv = static_cast<size_t>(n_theta * (n_rows + 1));
    m.positions.reserve(nv * 3u);
    for (int r = 0; r <= n_rows; ++r) {
      const float vr = v_min + (v_max - v_min) * (static_cast<float>(r) / static_cast<float>(n_rows));
      for (int c = 0; c < n_theta; ++c) {
        const float u = static_cast<float>(c) / static_cast<float>(n_theta);
        const auto p = eval_torso_surface_pt(u, vr, offset_m);
        m.positions.push_back(p[0]);
        m.positions.push_back(p[1]);
        m.positions.push_back(p[2]);
      }
    }
    m.indices.reserve(static_cast<size_t>(n_rows * n_theta * 6));
    for (int r = 0; r < n_rows; ++r) {
      for (int c = 0; c < n_theta; ++c) {
        const uint32_t c1 = static_cast<uint32_t>((c + 1) % n_theta);
        const uint32_t i00 = static_cast<uint32_t>(r * n_theta + c);
        const uint32_t i10 = static_cast<uint32_t>(r * n_theta + c1);
        const uint32_t i01 = static_cast<uint32_t>((r + 1) * n_theta + c);
        const uint32_t i11 = static_cast<uint32_t>((r + 1) * n_theta + c1);
        // Outward CCW winding on cylinder (x = rx*sin(th), z = rz*cos(th), y up).
        m.indices.push_back(i00);
        m.indices.push_back(i01);
        m.indices.push_back(i10);
        m.indices.push_back(i10);
        m.indices.push_back(i01);
        m.indices.push_back(i11);
      }
    }
    recompute_mesh_normals(m);
    return m;
  };

  skel.parts.push_back(build_shell("Skin_IntegumentTorso", BoneMaterialKind::HumanSkin, 0.0f, 0.0f, 1.0f));
  skel.parts.push_back(build_shell("Adipose_TorsoSubcutaneous", BoneMaterialKind::SubcutaneousAdipose, -0.0030f, 0.0f, 1.0f));
  skel.parts.push_back(build_shell("Cloth_Bra_EverydayUnderwire", BoneMaterialKind::ModestyGarment, bra_rest_offset_m, 0.36f, 0.78f));

  // Control bone mesh containing "bra" substring inside "Vertebra" to guarantee zero accidental matching.
  ProceduralBoneMesh vert{};
  vert.name = "Bone_Vertebra_T6";
  vert.material = BoneMaterialKind::CorticalBone;
  vert.positions = {0.0f, 1.25f, -0.05f, 0.02f, 1.25f, -0.05f, 0.01f, 1.28f, -0.05f};
  vert.normals = {0.0f, 0.0f, -1.0f, 0.0f, 0.0f, -1.0f, 0.0f, 0.0f, -1.0f};
  vert.indices = {0u, 1u, 2u};
  skel.parts.push_back(std::move(vert));

  return skel;
}

// ============================================================================
// TEST 1: Real Putting-On Lift & Unclasping Gravity-Drop Bounce (22y & 75y)
// ============================================================================

void test_put_on_and_unclasp_gravity_drop() {
  std::printf("[TEST 1] Putting-On Lift & Unclasping Gravity-Drop Bounce (22y C-cup & 75y Elderly Ptosis)...\n");

  const auto run_profile = [](float age_years, float cup_ml, float lift_min_mm, float lift_max_mm, const char* label) {
    BilateralBreastSpec spec{};
    spec.left.age_years = age_years;
    spec.left.cup_volume_ml = cup_ml;
    spec.left.parity_count = (age_years > 60.0f) ? 2.0f : 0.0f;
    spec.right = spec.left;

    BreastBraSolverConfig cfg{};
    cfg.put_on_duration_s = 2.0f;
    cfg.unclasp_duration_s = 0.40f;
    BreastBraSupportSolver solver(spec, cfg);
    const TorsoMotionInput stand{};

    require(solver.wear_stage() == BraWearStage::Bare, "Initial stage must be Bare");
    const float y_bare_eq = solver.left().disp_m[1];
    const float x_bare_eq = solver.left().disp_m[0];
    const float cooper_bare = solver.left().cooper_ligament_tension_n;
    require(y_bare_eq < -0.015f, "Bare standing breast must droop below 0-G neutral");
    require(cooper_bare > 2.5f, "Bare Cooper ligament load must balance breast weight");

    // Dynamically put on EverydayUnderwireBra and verify all wear stages!
    solver.begin_put_on(BraSupportPreset::EverydayUnderwireBra, 2.0f);
    bool saw_wrapping = false;
    bool saw_scooping = false;
    float indent_at_wrapping_end_mm = 0.0f;

    const float dt = 1.0f / 120.0f;
    for (int step_i = 0; step_i < 360; ++step_i) {
      solver.step(dt, stand);
      if (solver.wear_stage() == BraWearStage::WrappingBand) {
        saw_wrapping = true;
        indent_at_wrapping_end_mm = std::max(indent_at_wrapping_end_mm, solver.forces().rib_band_indent_mm);
      }
      if (solver.wear_stage() == BraWearStage::SlidingStrapsAndScooping) {
        saw_scooping = true;
      }
    }
    solver.settle_to_equilibrium(stand, 2.0f, dt);

    require(saw_wrapping, "Must transition through WrappingBand stage");
    require(saw_scooping, "Must transition through SlidingStrapsAndScooping stage");
    require(solver.wear_stage() == BraWearStage::FullySupported, "Must reach FullySupported stage");
    require(indent_at_wrapping_end_mm >= 0.45f, "Band indentation must develop during WrappingBand");

    const float y_bra_eq = solver.left().disp_m[1];
    const float lift_mm = (y_bra_eq - y_bare_eq) * 1000.0f;
    const float medial_mm = solver.left().medial_shift_from_bare_m * 1000.0f;
    const auto f = solver.forces();
    const float band_share = f.underband_load_share_01;
    const float strap_share = f.straps_load_share_01;
    const float tension_band_share =
        f.underband_tension_n / std::max(1.0e-5f, f.underband_tension_n + f.left_strap_tension_n + f.right_strap_tension_n);

    std::printf(
        "  [%s] bare_y=%.1fmm -> bra_y=%.1fmm | lift=+%.1fmm | medial=+%.1fmm | "
        "band_share=%.1f%% (T=%.2fN) vs straps=%.1f%% (L=%.2fN R=%.2fN) | indent=%.2fmm | comp=%.1f%%\n",
        label,
        y_bare_eq * 1000.0f,
        y_bra_eq * 1000.0f,
        lift_mm,
        medial_mm,
        band_share * 100.0f,
        f.underband_tension_n,
        strap_share * 100.0f,
        f.left_strap_tension_n,
        f.right_strap_tension_n,
        f.rib_band_indent_mm,
        solver.left().compression_ap_fraction_01 * 100.0f);

    require(lift_mm >= lift_min_mm && lift_mm <= lift_max_mm, "Underwire bra upward lift out of clinical range");
    require(f.underband_tension_n > 2.5f, "Underband tension must be positive when clasped");
    require(band_share >= 0.70f && band_share <= 0.85f, "Underband must carry 70-85% of vertical support load");
    require(strap_share >= 0.15f && strap_share <= 0.30f, "Straps must carry 15-30% of vertical support load");
    require(tension_band_share >= 0.70f && tension_band_share <= 0.86f, "Underband tension share must be ~70-85%");
    require(medial_mm >= 2.5f, "Underwire bra must gently medialize breasts toward sternum");
    require(solver.left().disp_m[0] < x_bare_eq - 0.002f, "Left breast X must move medially (-X)");
    require(solver.left().lower_pole_rounding_01 > 0.65f, "Underwire bra must round lower pole");
    require(solver.left().compression_ap_fraction_01 < 0.06f, "EverydayUnderwireBra must not unnaturally flatten");
    require(f.rib_band_indent_mm >= 0.80f && f.rib_band_indent_mm <= 2.40f, "Rib band indent must be in 0.8..2.4 mm");
    require(solver.left().cooper_ligament_tension_n < cooper_bare * 0.45f, "Bra must offload Cooper's ligaments");

    // Trigger dynamic unclasping & release: verify gravity drop, damped overshoot bounce, settle & indent rebound!
    const float indent_before_unclasp = f.rib_band_indent_mm;
    const float strap_indent_before = f.shoulder_strap_indent_mm;
    solver.begin_unclasp_and_remove(0.40f);
    require(solver.wear_stage() == BraWearStage::UnclaspingAndReleasing, "Must enter UnclaspingAndReleasing");

    float min_y_during_drop = y_bra_eq;
    bool saw_downward_vel = false;
    bool saw_rebound_up_vel = false;
    float max_down_speed = 0.0f;
    for (int step_i = 0; step_i < 420; ++step_i) {
      solver.step(dt, stand);
      const float cur_y = solver.left().disp_m[1];
      const float cur_vy = solver.left().vel_m_s[1];
      if (cur_y < min_y_during_drop) min_y_during_drop = cur_y;
      if (cur_vy < -0.05f) {
        saw_downward_vel = true;
        max_down_speed = std::max(max_down_speed, -cur_vy);
      }
      if (saw_downward_vel && cur_y < y_bare_eq && cur_vy > 0.015f) {
        saw_rebound_up_vel = true;
      }
    }

    const float overshoot_mm = (y_bare_eq - min_y_during_drop) * 1000.0f;
    const float settle_err_mm = std::fabs(solver.left().disp_m[1] - y_bare_eq) * 1000.0f;
    const float indent_after_3_5s = solver.forces().rib_band_indent_mm;
    const float strap_indent_after_3_5s = solver.forces().shoulder_strap_indent_mm;

    // Advance additional 180 s to verify viscoelastic dermal indentation rebounds smoothly back to bare skin!
    for (int k = 0; k < 180; ++k) {
      solver.step(1.0f, stand);
    }
    const float indent_after_180s = solver.forces().rib_band_indent_mm;

    std::printf(
        "  [%s unclasp] max_v=%.3fm/s | overshoot=%.2fmm | settle_err=%.3fmm | "
        "band_indent: %.2f -> %.2f (3.5s) -> %.3fmm (180s) | tau=%.1fs\n",
        label,
        max_down_speed,
        overshoot_mm,
        settle_err_mm,
        indent_before_unclasp,
        indent_after_3_5s,
        indent_after_180s,
        solver.forces().skin_rebound_tau_s);

    require(solver.wear_stage() == BraWearStage::Bare, "Must return to Bare after unclasp");
    require(saw_downward_vel && saw_rebound_up_vel, "Unclasp must show real gravity fall + damped bounce rebound");
    require(overshoot_mm >= 1.5f, "Unclasp gravity drop must physically overshoot bare equilibrium");
    require(settle_err_mm < 0.5f, "Breast must settle back to bare equilibrium within 0.5 mm");
    require(indent_after_3_5s < indent_before_unclasp * 0.55f, "Elastic component of band indent must drop on unclasp");
    require(indent_after_3_5s > 0.05f, "Viscoelastic dermal creep memory should persist briefly after unclasp");
    require(indent_after_180s < indent_after_3_5s * 0.35f, "Band indentation must rebound back toward smooth bare skin");
    require(strap_indent_after_3_5s < strap_indent_before * 0.60f, "Strap indentation must drop and rebound");
    return lift_mm;
  };

  const float lift_22y = run_profile(22.0f, 360.0f, 14.0f, 32.0f, "22y 34C");
  const float lift_75y = run_profile(75.0f, 400.0f, 35.0f, 75.0f, "75y Ptosis");
  require(lift_75y > lift_22y + 15.0f, "75y elderly ptosis must experience substantially larger lift than 22y");
}

// ============================================================================
// TEST 2: Locomotion Bounce Suppression Benchmark (2.8 Hz Running + Jump Impact)
// ============================================================================

void test_locomotion_bounce_suppression() {
  std::printf("[TEST 2] Locomotion Bounce Suppression Benchmark (2.8 Hz Running +/-14 m/s^2 & Jump Impact)...\n");

  const std::array<BraSupportPreset, 6> presets{
      BraSupportPreset::BareUnsupported,
      BraSupportPreset::BikiniTriangleTop,
      BraSupportPreset::SoftBralette,
      BraSupportPreset::WhiteOnePieceSwimsuit,
      BraSupportPreset::EverydayUnderwireBra,
      BraSupportPreset::CompressionSportsBra,
  };

  std::array<float, 6> p2p_y_mm{};
  std::array<float, 6> comp_pct{};
  std::array<float, 6> comp_kpa{};
  std::array<float, 6> lift_mm{};

  BilateralBreastSpec spec{};
  spec.left.age_years = 22.0f;
  spec.left.cup_volume_ml = 360.0f;
  spec.right = spec.left;

  const float dt = 1.0f / 240.0f;
  const float freq_hz = 2.8f;
  const float amp_m_s2 = 14.0f;

  for (size_t pi = 0u; pi < presets.size(); ++pi) {
    BreastBraSupportSolver solver(spec);
    solver.set_bra_preset(presets[pi], presets[pi] != BraSupportPreset::BareUnsupported);
    solver.settle_to_equilibrium(TorsoMotionInput{}, 2.5f, 1.0f / 120.0f);

    lift_mm[pi] = solver.left().delta_from_bare_standing_m[1] * 1000.0f;
    comp_pct[pi] = solver.left().compression_ap_fraction_01 * 100.0f;
    comp_kpa[pi] = solver.forces().anterior_compression_kpa;

    // Warm up 1.5 s of running, then measure steady-state peak-to-peak across 2.0 s.
    float y_min = 1.0e9f;
    float y_max = -1.0e9f;
    const int total_steps = static_cast<int>(3.5f / dt);
    const int measure_start = static_cast<int>(1.5f / dt);
    for (int s = 0; s < total_steps; ++s) {
      const float t = static_cast<float>(s) * dt;
      TorsoMotionInput mot{};
      mot.torso_linear_accel_m_s2 = {
          1.8f * std::sin(2.0f * kPi * (0.5f * freq_hz) * t),
          amp_m_s2 * std::sin(2.0f * kPi * freq_hz * t),
          2.2f * std::cos(2.0f * kPi * freq_hz * t),
      };
      solver.step(dt, mot);
      if (s >= measure_start) {
        const float y = solver.left().disp_m[1];
        y_min = std::min(y_min, y);
        y_max = std::max(y_max, y);
      }
    }
    p2p_y_mm[pi] = (y_max - y_min) * 1000.0f;
    const float red_pct =
        (pi == 0u) ? 0.0f : ((p2p_y_mm[0] - p2p_y_mm[pi]) / std::max(1.0e-3f, p2p_y_mm[0]) * 100.0f);

    std::printf(
        "  %-22s | p2p_Y=%5.1fmm (red=%4.1f%%) | lift=%+5.1fmm | AP_comp=%4.1f%% (%.2fkPa)\n",
        bra_support_preset_name(presets[pi]),
        p2p_y_mm[pi],
        red_pct,
        lift_mm[pi],
        comp_pct[pi],
        comp_kpa[pi]);
  }

  // Strictly monotonic bounce suppression across all 6 support tiers!
  require(p2p_y_mm[0] > 38.0f, "Bare running peak-to-peak vertical bounce must exceed 38 mm");
  for (size_t i = 0u; i + 1u < presets.size(); ++i) {
    require(p2p_y_mm[i] > p2p_y_mm[i + 1u] + 1.5f, "Bounce must drop strictly monotonically across support tiers");
  }
  const float sports_red = (p2p_y_mm[0] - p2p_y_mm[5]) / p2p_y_mm[0];
  require(p2p_y_mm[5] < 12.0f, "CompressionSportsBra running bounce must stay below 12 mm");
  require(sports_red >= 0.70f, "CompressionSportsBra must deliver >= 70% vertical bounce reduction");

  // AP compression vs EverydayUnderwireBra lift-without-flattening check!
  require(comp_pct[5] >= 12.0f && comp_pct[5] <= 25.0f, "CompressionSportsBra must compress AP projection 12..25%");
  require(comp_kpa[5] >= 1.5f, "CompressionSportsBra must generate real anterior compression pressure (kPa)");
  require(lift_mm[5] > 8.0f, "CompressionSportsBra must provide slight upward lift");
  require(comp_pct[4] < 5.0f && lift_mm[4] > 14.0f, "EverydayUnderwireBra must lift cleanly without flattening");
}

// ============================================================================
// TEST 3: Asymmetric Left-Strap Slip Test
// ============================================================================

void test_asymmetric_left_strap_slip() {
  std::printf("[TEST 3] Asymmetric Left-Strap Slip Test...\n");

  BilateralBreastSpec spec{};
  spec.left.age_years = 24.0f;
  spec.left.cup_volume_ml = 380.0f;
  spec.right = spec.left;

  BreastBraSupportSolver solver(spec);
  solver.set_bra_preset(BraSupportPreset::EverydayUnderwireBra, true);
  solver.settle_to_equilibrium(TorsoMotionInput{}, 2.0f);

  const float y_l_before = solver.left().disp_m[1];
  const float y_r_before = solver.right().disp_m[1];
  require(std::fabs(y_l_before - y_r_before) < 1.0e-4f, "Symmetric setup must start bilaterally symmetric");

  // Slip ONLY the left strap off while keeping right strap & band fully engaged!
  solver.set_left_strap_on(0.0f);
  solver.settle_to_equilibrium(TorsoMotionInput{}, 2.0f);

  const float y_l_after = solver.left().disp_m[1];
  const float y_r_after = solver.right().disp_m[1];
  const float drop_diff_mm = (y_r_after - y_l_after) * 1000.0f;
  const float right_drift_mm = std::fabs(y_r_after - y_r_before) * 1000.0f;

  // Run at 2.8 Hz and verify left breast bounces noticeably more than right breast!
  const float dt = 1.0f / 240.0f;
  float yl_min = 1.0e9f, yl_max = -1.0e9f;
  float yr_min = 1.0e9f, yr_max = -1.0e9f;
  for (int s = 0; s < 720; ++s) {
    const float t = static_cast<float>(s) * dt;
    TorsoMotionInput mot{};
    mot.torso_linear_accel_m_s2 = {0.0f, 12.0f * std::sin(2.0f * kPi * 2.8f * t), 0.0f};
    solver.step(dt, mot);
    if (s >= 300) {
      yl_min = std::min(yl_min, solver.left().disp_m[1]);
      yl_max = std::max(yl_max, solver.left().disp_m[1]);
      yr_min = std::min(yr_min, solver.right().disp_m[1]);
      yr_max = std::max(yr_max, solver.right().disp_m[1]);
    }
  }
  const float p2p_l_mm = (yl_max - yl_min) * 1000.0f;
  const float p2p_r_mm = (yr_max - yr_min) * 1000.0f;

  std::printf(
      "  Left strap OFF vs Right strap ON | static drop_diff=%.2fmm (R drift=%.3fmm) | "
      "T_strap L=%.3fN R=%.3fN | bounce L=%.2fmm vs R=%.2fmm (+%.1f%%)\n",
      drop_diff_mm,
      right_drift_mm,
      solver.forces().left_strap_tension_n,
      solver.forces().right_strap_tension_n,
      p2p_l_mm,
      p2p_r_mm,
      ((p2p_l_mm - p2p_r_mm) / std::max(1.0e-3f, p2p_r_mm)) * 100.0f);

  require(solver.forces().left_strap_tension_n < 0.01f, "Slipped left strap must carry ~0 N tension");
  require(solver.forces().right_strap_tension_n > 0.30f, "Engaged right strap must maintain positive tension");
  require(drop_diff_mm > 3.5f, "Left breast must hang visibly lower than right when left strap slips off");
  require(right_drift_mm < 0.30f, "Right breast must stay unaffected when only left strap slips");
  require(p2p_l_mm > p2p_r_mm * 1.25f, "Left breast must bounce noticeably more than right without left strap");
}

// ============================================================================
// TEST 4: Posture Gravity Shift Test (Standing vs Supine vs Leaning Forward vs Inverted Split)
// ============================================================================

void test_posture_gravity_shifts() {
  std::printf("[TEST 4] Posture Gravity Shift Test (Standing vs Supine vs LeaningForward vs InvertedSplit)...\n");

  BilateralBreastSpec spec{};
  spec.left.age_years = 24.0f;
  spec.left.cup_volume_ml = 360.0f;
  spec.right = spec.left;

  auto solve_posture = [&](BraSupportPreset preset, const std::array<float, 3>& g_dir) {
    BreastBraSupportSolver solver(spec);
    solver.set_bra_preset(preset, preset != BraSupportPreset::BareUnsupported);
    TorsoMotionInput mot{};
    mot.gravity_dir = g_dir;
    solver.settle_to_equilibrium(mot, 3.0f);
    return solver.left().disp_m;
  };

  const std::array<float, 3> g_stand{0.0f, -1.0f, 0.0f};
  const std::array<float, 3> g_supine{0.0f, 0.0f, -1.0f};
  const std::array<float, 3> g_lean{0.0f, -0.25f, 0.9682f};
  const std::array<float, 3> g_invert{0.0f, 1.0f, 0.0f};

  const auto b_stand = solve_posture(BraSupportPreset::BareUnsupported, g_stand);
  const auto b_supine = solve_posture(BraSupportPreset::BareUnsupported, g_supine);
  const auto b_lean = solve_posture(BraSupportPreset::BareUnsupported, g_lean);
  const auto b_invert = solve_posture(BraSupportPreset::BareUnsupported, g_invert);

  const auto s_stand = solve_posture(BraSupportPreset::CompressionSportsBra, g_stand);
  const auto s_supine = solve_posture(BraSupportPreset::CompressionSportsBra, g_supine);
  const auto s_lean = solve_posture(BraSupportPreset::CompressionSportsBra, g_lean);
  const auto s_invert = solve_posture(BraSupportPreset::CompressionSportsBra, g_invert);

  const float bare_supine_lat_mm = (b_supine[0] - b_stand[0]) * 1000.0f;
  const float bare_supine_post_mm = (b_stand[2] - b_supine[2]) * 1000.0f;
  const float sports_supine_lat_mm = (s_supine[0] - s_stand[0]) * 1000.0f;
  const float sports_supine_post_mm = (s_stand[2] - s_supine[2]) * 1000.0f;

  const float bare_lean_ant_mm = (b_lean[2] - b_stand[2]) * 1000.0f;
  const float sports_lean_ant_mm = (s_lean[2] - s_stand[2]) * 1000.0f;

  const float bare_invert_sup_mm = (b_invert[1] - b_stand[1]) * 1000.0f;
  const float sports_invert_sup_mm = (s_invert[1] - s_stand[1]) * 1000.0f;

  std::printf(
      "  Supine   | Bare: lat=%+.1fmm, post=%.1fmm | SportsBra: lat=%+.1fmm, post=%.1fmm\n"
      "  LeanFwd  | Bare: ant=%+.1fmm              | SportsBra: ant=%+.1fmm\n"
      "  Inverted | Bare: sup=%+.1fmm              | SportsBra: sup=%+.1fmm\n",
      bare_supine_lat_mm,
      bare_supine_post_mm,
      sports_supine_lat_mm,
      sports_supine_post_mm,
      bare_lean_ant_mm,
      sports_lean_ant_mm,
      bare_invert_sup_mm,
      sports_invert_sup_mm);

  require(bare_supine_lat_mm > 10.0f && bare_supine_post_mm > 12.0f, "Bare supine must splay laterally and flatten posteriorly");
  require(bare_lean_ant_mm > 16.0f, "Bare leaning forward must hang markedly anteriorly");
  require(bare_invert_sup_mm > 34.0f && b_invert[1] > 0.010f, "Bare inverted split must shift strongly superiorly");

  require(sports_supine_lat_mm < bare_supine_lat_mm * 0.35f, "Sports bra must tightly constrain supine lateral splay");
  require(sports_supine_post_mm < bare_supine_post_mm * 0.40f, "Sports bra must tightly constrain supine posterior shift");
  require(sports_lean_ant_mm < bare_lean_ant_mm * 0.35f, "Sports bra must tightly constrain forward-lean hang");
  require(sports_invert_sup_mm < bare_invert_sup_mm * 0.35f, "Sports bra must tightly constrain inverted superior shift");
}

// ============================================================================
// TEST 5: 3D Mesh Deformation Integrity, Zero Clipping, SAT Sync & 1T vs 8T Parity
// ============================================================================

void test_3d_mesh_deformation_and_parallel_parity() {
  std::printf("[TEST 5] 3D Mesh Deformation Integrity, Zero-Clipping & Exact 1T vs 8T Parity...\n");

  BodyGenome genome{};
  genome.age_years = 23.0;
  genome.height_m = 1.74;
  genome.sex = BiologicalSex::Female;
  genome.metabolic.body_fat_fraction = 0.22;

  BreastBraSupportSolver solver(genome, BreastBraSolverConfig{}, 380.0f);
  solver.set_bra_preset(BraSupportPreset::EverydayUnderwireBra, true);
  solver.settle_to_equilibrium(TorsoMotionInput{}, 2.0f);

  // Also create a tight-clearance stress test (bra starts only 0.4 mm from skin!) to prove projector prevents clipping.
  ProceduralSkeleton skel_1t = make_synthetic_torso_and_bra_skeleton(48, 40, 0.0004f);
  ProceduralSkeleton skel_8t = skel_1t;
  const std::vector<float> vertebra_rest = skel_1t.parts[3].positions;

  BreastBraMeshDeformConfig cfg_1t{};
  cfg_1t.min_garment_clearance_m = 0.0020f;
  cfg_1t.thread_count = 1u;

  BreastBraMeshDeformConfig cfg_8t = cfg_1t;
  cfg_8t.thread_count = 8u;

  const BreastBraDeformReport rep_1t = apply_breast_bra_deformation_to_skeleton(skel_1t, solver, cfg_1t);
  const BreastBraDeformReport rep_8t = apply_breast_bra_deformation_to_skeleton(skel_8t, solver, cfg_8t);

  std::printf(
      "  Underwire deform | body_v=%zu sat_v=%zu bra_v=%zu pushed=%zu clipped=%zu | "
      "max_body=%.2fmm max_bra=%.2fmm band_indent=%.2fmm min_clear=%.2fmm\n",
      rep_1t.body_verts_deformed,
      rep_1t.sat_verts_deformed,
      rep_1t.bra_verts_conformed,
      rep_1t.bra_verts_pushed_for_clearance,
      rep_1t.clipped_bra_vertices,
      rep_1t.max_body_disp_mm,
      rep_1t.max_bra_disp_mm,
      rep_1t.max_band_indent_applied_mm,
      rep_1t.min_bra_to_body_clearance_mm);

  require(rep_1t.valid && rep_8t.valid, "Deformation reports must be valid");
  require(rep_1t.body_verts_deformed > 200u, "Skin torso vertices must deform");
  require(rep_1t.sat_verts_deformed > 200u, "Subcutaneous adipose vertices must deform synchronously");
  require(rep_1t.bra_verts_conformed > 200u, "Bra cup vertices must conform");
  require(rep_1t.clipped_bra_vertices == 0u, "Zero breast-through-bra clipping required");
  require(rep_1t.non_finite_vertices == 0u, "Zero non-finite vertices required");
  require(rep_1t.min_bra_to_body_clearance_mm >= 1.85f, "Minimum bra-to-skin clearance must honor >= 2.0 mm target");
  require(rep_1t.max_band_indent_applied_mm >= 0.70f, "Ribcage band indentation must visibly deform skin");

  // Verify Bone_Vertebra_T6 was completely untouched!
  require(skel_1t.parts[3].positions == vertebra_rest, "Control Bone_Vertebra_T6 must never be matched as a bra");

  // Verify finite unit normals & exact bit-identical 1T vs 8T parity across every part!
  float max_pos_diff = 0.0f;
  float max_nrm_diff = 0.0f;
  for (size_t pi = 0u; pi < skel_1t.parts.size(); ++pi) {
    const auto& p1 = skel_1t.parts[pi];
    const auto& p8 = skel_8t.parts[pi];
    require(p1.positions.size() == p8.positions.size(), "1T and 8T position buffers must match in size");
    require(p1.normals.size() == p8.normals.size(), "1T and 8T normal buffers must match in size");
    const size_t nv = p1.positions.size() / 3u;
    for (size_t i = 0u; i < nv; ++i) {
      for (size_t k = 0u; k < 3u; ++k) {
        const float a = p1.positions[i * 3u + k];
        const float b = p8.positions[i * 3u + k];
        require(std::isfinite(a) && std::isfinite(b), "All deformed positions must be finite");
        max_pos_diff = std::max(max_pos_diff, std::fabs(a - b));
      }
      const float nx = p1.normals[i * 3u];
      const float ny = p1.normals[i * 3u + 1u];
      const float nz = p1.normals[i * 3u + 2u];
      require(std::isfinite(nx) && std::isfinite(ny) && std::isfinite(nz), "All normals must be finite");
      const float nl = std::sqrt(nx * nx + ny * ny + nz * nz);
      require(std::fabs(nl - 1.0f) < 1.0e-4f, "All normals must be unit-length");
      for (size_t k = 0u; k < 3u; ++k) {
        max_nrm_diff = std::max(max_nrm_diff, std::fabs(p1.normals[i * 3u + k] - p8.normals[i * 3u + k]));
      }
    }
  }
  std::printf("  1T vs 8T parity  | max_pos_diff=%.9g | max_nrm_diff=%.9g\n", max_pos_diff, max_nrm_diff);
  require(max_pos_diff == 0.0f && max_nrm_diff == 0.0f, "1T vs 8T mesh deformation must be bit-exact");
  require(
      rep_1t.body_verts_deformed == rep_8t.body_verts_deformed &&
          rep_1t.bra_verts_pushed_for_clearance == rep_8t.bra_verts_pushed_for_clearance &&
          rep_1t.clipped_bra_vertices == rep_8t.clipped_bra_vertices,
      "1T and 8T diagnostic reports must be identical");

  // Also test CompressionSportsBra + Supine mesh deformation for zero clipping and stability.
  solver.set_bra_preset(BraSupportPreset::CompressionSportsBra, true);
  TorsoMotionInput supine_mot{};
  supine_mot.gravity_dir = {0.0f, 0.0f, -1.0f};
  solver.settle_to_equilibrium(supine_mot, 2.0f);
  ProceduralSkeleton skel_sp = make_synthetic_torso_and_bra_skeleton(48, 40, 0.0010f);
  const BreastBraDeformReport rep_sp = apply_breast_bra_deformation_to_skeleton(skel_sp, solver, cfg_8t);
  require(rep_sp.valid && rep_sp.clipped_bra_vertices == 0u && rep_sp.non_finite_vertices == 0u,
          "Sports bra supine deformation must have zero clipping and zero NaNs");
}

// ============================================================================
// TEST 6: Adult Age Clamping (18..95), Genome Builder & Robustness Guards
// ============================================================================

void test_adult_age_bounds_and_robustness() {
  std::printf("[TEST 6] Adult Age Bounds [18..95], Genome Derivation & Edge-Case Stability...\n");

  BodyGenome young{};
  young.age_years = 10.0;  // Must strictly clamp to 18.0!
  young.sex = BiologicalSex::Female;
  const BilateralBreastSpec sp_young = make_bilateral_breast_spec_from_genome(young, 360.0f, 0.05f);
  require(std::fabs(sp_young.left.age_years - 18.0f) < 1.0e-5f, "Age below 18 must clamp to 18.0");
  require(sp_young.left.cup_volume_ml > sp_young.right.cup_volume_ml, "Positive asymmetry ratio must enlarge left side");

  BodyGenome elder{};
  elder.age_years = 130.0;  // Must strictly clamp to 95.0!
  elder.sex = BiologicalSex::Female;
  const BilateralBreastSpec sp_elder = make_bilateral_breast_spec_from_genome(elder, 360.0f, 0.0f);
  require(std::fabs(sp_elder.left.age_years - 95.0f) < 1.0e-5f, "Age above 95 must clamp to 95.0");

  BreastBraSupportSolver s18(sp_young);
  BreastBraSupportSolver s95(sp_elder);
  require(s95.left().age_laxity_01 > s18.left().age_laxity_01 + 0.70f, "95y laxity must greatly exceed 18y laxity");

  // Non-finite / negative dt & extreme impulse stability guard.
  s18.step(-0.01f);
  s18.step(0.0f);
  s18.step(std::numeric_limits<float>::quiet_NaN());
  TorsoMotionInput shock{};
  shock.torso_linear_accel_m_s2 = {0.0f, -65.0f, 0.0f};  // Hard jump landing impact!
  shock.torso_angular_vel_rad_s = {0.0f, 6.0f, 0.0f};
  s18.step(0.05f, shock);
  for (size_t k = 0u; k < 3u; ++k) {
    require(std::isfinite(s18.left().disp_m[k]) && std::isfinite(s18.left().vel_m_s[k]),
            "Solver must remain finite under extreme landing impact and invalid dt");
  }

  // Verify edition-independent execution info and name strings.
  require(std::string(bra_support_preset_name(BraSupportPreset::EverydayUnderwireBra)) == "EverydayUnderwireBra",
          "Preset name helper mismatch");
  require(std::string(bra_wear_stage_name(BraWearStage::SlidingStrapsAndScooping)) == "SlidingStrapsAndScooping",
          "Wear stage name helper mismatch");
}

// ============================================================================
// TEST 7: Dynamic Multi-Pose Soft Bralette Support Biomechanics
// (Donning C1 Continuity, 1.8-2.5 G Bounce Damping >= 55%, 45-65 deg Forward-Bend Containment)
// ============================================================================

void test_dynamic_bralette_multi_pose_biomechanics() {
  std::printf("[TEST 7] Dynamic Soft Bralette Support: Donning C1 Continuity, >=55%% Bounce Damping & 45-65 deg Forward Bend...\n");

  BilateralBreastSpec spec{};
  spec.left.age_years = 23.0f;
  spec.left.cup_volume_ml = 360.0f;
  spec.right = spec.left;

  // 1. Dynamic Donning Transition (SoftBralette: 0.0 -> 1.0) C1 Smooth Uplift & Medial Centering
  {
    BreastBraSolverConfig cfg{};
    cfg.put_on_duration_s = 2.4f;
    BreastBraSupportSolver solver(spec, cfg);
    const TorsoMotionInput stand{};

    const float y_bare = solver.left().disp_m[1];
    const float x_bare = solver.left().disp_m[0];
    const float pitch_bare = solver.left().pitch_rad;
    const float roll_bare = solver.left().roll_rad;

    solver.begin_put_on(BraSupportPreset::SoftBralette, 2.4f);
    require(solver.wear_stage() == BraWearStage::WrappingBand, "SoftBralette must start in WrappingBand");

    const float dt = 1.0f / 240.0f;
    float prev_vy = solver.left().vel_m_s[1];
    float prev_prog = 0.0f;
    float max_vy_up = 0.0f;
    float max_vy_jump = 0.0f;
    float max_prog_jump = 0.0f;
    float max_vx_inward = 0.0f;
    float y_at_p30 = y_bare, y_at_p60 = y_bare, y_at_p100 = y_bare;
    bool hit_p30 = false, hit_p60 = false, hit_p100 = false;
    float max_drop_during_puton_mm = 0.0f;

    for (int s = 0; s < 720; ++s) {
      solver.step(dt, stand);
      const float p = solver.wear_progress_01();
      const float cur_y = solver.left().disp_m[1];
      const float cur_vy = solver.left().vel_m_s[1];
      const float cur_vx = solver.left().vel_m_s[0];

      max_vy_up = std::max(max_vy_up, cur_vy);
      max_vy_jump = std::max(max_vy_jump, std::fabs(cur_vy - prev_vy));
      if (solver.wear_stage() != BraWearStage::FullySupported) {
        max_prog_jump = std::max(max_prog_jump, std::fabs(p - prev_prog));
      }
      max_vx_inward = std::max(max_vx_inward, -cur_vx);
      max_drop_during_puton_mm = std::max(max_drop_during_puton_mm, (y_bare - cur_y) * 1000.0f);

      if (!hit_p30 && p >= 0.30f) { y_at_p30 = cur_y; hit_p30 = true; }
      if (!hit_p60 && p >= 0.60f) { y_at_p60 = cur_y; hit_p60 = true; }
      if (!hit_p100 && p >= 0.999f) { y_at_p100 = cur_y; hit_p100 = true; }
      prev_vy = cur_vy;
      prev_prog = p;
    }
    solver.settle_to_equilibrium(stand, 1.5f, dt);

    const float y_bra = solver.left().disp_m[1];
    const float lift_mm = (y_bra - y_bare) * 1000.0f;
    const float medial_mm = solver.left().medial_shift_from_bare_m * 1000.0f;
    const float pitch_bra = solver.left().pitch_rad;
    const float roll_bra = solver.left().roll_rad;
    const float comp_pct = solver.left().compression_ap_fraction_01 * 100.0f;

    std::printf(
        "  [SoftBralette donning] y_bare=%.1fmm -> p30=%.1f -> p60=%.1f -> p100=%.1f -> eq=%.1fmm | "
        "uplift=+%.1fmm | medial=+%.1fmm | AP_comp=%.1f%% | maxVy=%.4fm/s maxDvy=%.4fm/s | "
        "pitch=%.3f->%.3f | indent=%.2fmm\n",
        y_bare * 1000.0f, y_at_p30 * 1000.0f, y_at_p60 * 1000.0f, y_at_p100 * 1000.0f, y_bra * 1000.0f,
        lift_mm, medial_mm, comp_pct, max_vy_up, max_vy_jump, pitch_bare, pitch_bra, solver.forces().rib_band_indent_mm);

    require(solver.wear_stage() == BraWearStage::FullySupported, "SoftBralette donning must finish FullySupported");
    require(hit_p30 && hit_p60 && hit_p100, "Donning must pass p=0.30, 0.60, 1.00 smoothly");
    require(lift_mm >= 6.0f && lift_mm <= 14.5f, "SoftBralette clinical uplift must fall in +6..+14.5 mm");
    require(medial_mm >= 2.0f && medial_mm <= 10.0f, "SoftBralette gentle medial centering in +2..+10 mm");
    require(solver.left().disp_m[0] < x_bare - 0.002f, "SoftBralette must shift left breast medially (-X)");
    require(comp_pct < 8.0f, "SoftBralette must shape gently without aggressive flattening");
    require(std::fabs(pitch_bra) < std::fabs(pitch_bare) * 0.82f, "SoftBralette must reduce pendular sag pitch");
    require(std::fabs(roll_bra) < std::fabs(roll_bare) * 0.85f, "SoftBralette must reduce pendular sag roll");
    require(y_at_p30 > y_bare + 0.001f && y_at_p60 > y_at_p30 + 0.002f &&
                y_at_p100 >= y_at_p60 - 0.0005f && y_at_p100 <= y_bra + 0.0015f,
            "Uplift progression must be smooth and monotonic across band wrap -> scoop -> full support");
    require(max_vy_up > 0.008f && max_vy_up < 0.20f, "Donning velocity must be smooth (no impulsive jump)");
    require(max_vy_jump < 0.025f, "C1 continuity: step-to-step vertical velocity change must stay smooth");
    require(max_prog_jump <= dt / 2.4f + 1.0e-4f, "Donning progress must advance continuously");
    require(max_drop_during_puton_mm < 2.5f, "No downward gravity drop while band/cups engage");
    require(max_vx_inward > 0.002f, "Donning must smoothly gather breast medially");

    // Verify tension equilibrium & bilateral symmetry at steady standing supported state.
    const auto f = solver.forces();
    const float band_share = f.underband_load_share_01;
    const float strap_share = f.straps_load_share_01;
    const float vert_sum_n = f.total_cooper_load_n + f.cup_normal_lift_n;
    std::printf(
        "  [SoftBralette tension] T_band=%.3fN | T_straps L=%.3fN R=%.3fN | shares=%.1f%%/%.1f%% | "
        "coop=%.2fN + cup_lift=%.2fN = %.2fN vs W=%.2fN | band_ind=%.2fmm strap_ind=%.2fmm\n",
        f.underband_tension_n, f.left_strap_tension_n, f.right_strap_tension_n,
        band_share * 100.0f, strap_share * 100.0f, f.total_cooper_load_n, f.cup_normal_lift_n,
        vert_sum_n, f.total_breast_weight_n, f.rib_band_indent_mm, f.shoulder_strap_indent_mm);

    require(f.underband_tension_n > 2.0f, "SoftBralette underband tension must be positive");
    require(f.left_strap_tension_n > 0.08f && f.right_strap_tension_n > 0.08f, "Both straps must maintain positive tension");
    require(std::fabs(f.left_strap_tension_n - f.right_strap_tension_n) < 0.02f, "Bilateral strap tensions must be symmetric");
    require(std::fabs((band_share + strap_share) - 1.0f) < 1.0e-3f, "Band + strap load shares must sum to 1.0");
    require(band_share >= 0.62f && band_share <= 0.75f, "SoftBralette underband carries ~68% vertical support");
    require(strap_share >= 0.25f && strap_share <= 0.38f, "SoftBralette straps carry ~32% vertical support");
    require(vert_sum_n >= f.total_breast_weight_n * 0.98f, "Cooper + cup lift vertical force must balance breast weight");
    require(f.rib_band_indent_mm >= 0.65f && f.rib_band_indent_mm <= 2.25f, "SoftBralette rib band indent in 0.65..2.25 mm");
  }

  // 2. Bounce-Damping Reduction Under 1.8-2.5 G Vertical Acceleration (Bralette & Swimsuit vs Bare)
  {
    const float dt = 1.0f / 240.0f;
    const float freq_hz = 2.6f;
    const float peak_accel_m_s2 = 14.0f;  // 1 G + 14 m/s^2 = 23.81 m/s^2 (~2.43 G) peak landing load!
    const float peak_g = (9.81f + peak_accel_m_s2) / 9.81f;
    require(peak_g >= 1.8f && peak_g <= 2.5f, "Test vertical acceleration peak must sit in 1.8..2.5 G");

    auto measure_run_p2p = [&](BraSupportPreset preset) -> float {
      BreastBraSupportSolver solver(spec);
      solver.set_bra_preset(preset, preset != BraSupportPreset::BareUnsupported);
      solver.settle_to_equilibrium(TorsoMotionInput{}, 2.0f, 1.0f / 120.0f);
      float y_min = 1.0e9f, y_max = -1.0e9f;
      const int n_tot = static_cast<int>(3.2f / dt), n_meas = static_cast<int>(1.4f / dt);
      for (int s = 0; s < n_tot; ++s) {
        const float t = static_cast<float>(s) * dt;
        TorsoMotionInput mot{};
        mot.torso_linear_accel_m_s2 = {
            1.6f * std::sin(2.0f * kPi * 0.5f * freq_hz * t),
            peak_accel_m_s2 * std::sin(2.0f * kPi * freq_hz * t),
            2.0f * std::cos(2.0f * kPi * freq_hz * t),
        };
        solver.step(dt, mot);
        if (s >= n_meas) {
          y_min = std::min(y_min, solver.left().disp_m[1]);
          y_max = std::max(y_max, solver.left().disp_m[1]);
        }
      }
      return (y_max - y_min) * 1000.0f;
    };

    const float p2p_bare = measure_run_p2p(BraSupportPreset::BareUnsupported);
    const float p2p_bral = measure_run_p2p(BraSupportPreset::SoftBralette);
    const float p2p_swim = measure_run_p2p(BraSupportPreset::WhiteOnePieceSwimsuit);
    const float bral_red = (p2p_bare - p2p_bral) / std::max(1.0e-3f, p2p_bare);
    const float swim_red = (p2p_bare - p2p_swim) / std::max(1.0e-3f, p2p_bare);

    std::printf(
        "  [1.8-2.5G bounce] peak=%.2fG | Bare=%.1fmm | SoftBralette=%.1fmm (red=%.1f%%) | WhiteOnePieceSwimsuit=%.1fmm (red=%.1f%%)\n",
        peak_g, p2p_bare, p2p_bral, bral_red * 100.0f, p2p_swim, swim_red * 100.0f);

    require(p2p_bare > 60.0f, "Bare running peak-to-peak bounce must exceed 60 mm at 2.43 G");
    require(bral_red >= 0.55f, "SoftBralette must achieve >= 55% vertical bounce damping vs bare");
    require(swim_red >= 0.62f, "WhiteOnePieceSwimsuit must achieve >= 62% vertical bounce damping vs bare");
    require(p2p_swim < p2p_bral, "Swimsuit must damp bounce more than soft bralette");
  }

  // 3. Forward-Bending (45 deg, 55 deg, 65 deg Torso Pitch) Elastic Cup Containment
  {
    auto solve_pitch = [&](BraSupportPreset preset, float pitch_deg) {
      BreastBraSupportSolver solver(spec);
      solver.set_bra_preset(preset, preset != BraSupportPreset::BareUnsupported);
      TorsoMotionInput mot{};
      const float rad = pitch_deg * (kPi / 180.0f);
      mot.gravity_dir = {0.0f, -std::cos(rad), std::sin(rad)};
      solver.settle_to_equilibrium(mot, 3.5f);
      return solver.left().disp_m;
    };

    const auto b_stand = solve_pitch(BraSupportPreset::BareUnsupported, 0.0f);
    const auto b_45 = solve_pitch(BraSupportPreset::BareUnsupported, 45.0f);
    const auto b_65 = solve_pitch(BraSupportPreset::BareUnsupported, 65.0f);
    const auto s_45 = solve_pitch(BraSupportPreset::SoftBralette, 45.0f);
    const auto s_65 = solve_pitch(BraSupportPreset::SoftBralette, 65.0f);
    const auto w_65 = solve_pitch(BraSupportPreset::WhiteOnePieceSwimsuit, 65.0f);

    const float bare_ant_45 = (b_45[2] - b_stand[2]) * 1000.0f;
    const float bare_ant_65 = (b_65[2] - b_stand[2]) * 1000.0f;
    const float bral_ant_45 = (s_45[2] - b_stand[2]) * 1000.0f;
    const float bral_ant_65 = (s_65[2] - b_stand[2]) * 1000.0f;
    const float swim_ant_65 = (w_65[2] - b_stand[2]) * 1000.0f;
    const float bare_y_65 = (b_65[1] - b_stand[1]) * 1000.0f;
    const float bral_y_65 = (s_65[1] - b_stand[1]) * 1000.0f;

    std::printf(
        "  [ForwardBend] 45deg Bare_ant=%+.1fmm vs Bralette_ant=%+.1fmm | "
        "65deg Bare_ant=%+.1fmm (dy=%.1fmm) vs Bralette_ant=%+.1fmm (dy=%.1fmm) vs Swimsuit_ant=%+.1fmm\n",
        bare_ant_45, bral_ant_45, bare_ant_65, bare_y_65, bral_ant_65, bral_y_65, swim_ant_65);

    require(bare_ant_45 > 30.0f && bare_ant_65 > 38.0f, "Bare breasts must hang strongly anteriorly under 45-65 deg lean");
    require(bare_ant_65 > bare_ant_45 + 5.0f, "Bare anterior hang must grow steadily from 45 to 65 deg lean");
    require(bral_ant_45 < bare_ant_45 * 0.35f, "SoftBralette must contain 45 deg forward-lean gravity hang by >65%");
    require(bral_ant_65 < bare_ant_65 * 0.30f, "SoftBralette must contain 65 deg forward-lean gravity hang by >70%");
    require(swim_ant_65 < bral_ant_65, "WhiteOnePieceSwimsuit must tightly contain forward-bend hang");
    require(bral_ant_65 < bral_ant_45 + 10.0f, "SoftBralette elastic cup must bound forward-bend excursion smoothly");
  }
}

}  // namespace

int main() {
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  std::printf("=== breast_bra_support_physics_test [BS_EDITION_FULL=1] ===\n");
#else
  std::printf("=== breast_bra_support_physics_test [BS_EDITION_FULL=0] ===\n");
#endif
  test_put_on_and_unclasp_gravity_drop();
  test_locomotion_bounce_suppression();
  test_asymmetric_left_strap_slip();
  test_posture_gravity_shifts();
  test_3d_mesh_deformation_and_parallel_parity();
  test_adult_age_bounds_and_robustness();
  test_dynamic_bralette_multi_pose_biomechanics();
  std::printf("=== ALL BREAST-BRA SUPPORT PHYSICS TESTS PASSED! ===\n");
  return 0;
}
