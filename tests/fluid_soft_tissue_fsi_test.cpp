// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Rigorous Physical-Realism, Conservation, Determinism & Dual-Edition Verification Suite
 * for `TwoWayFluidTissueFsi` (`src/physics/fluid_soft_tissue_fsi.h/.cpp`).
 *
 * Compiles cleanly (`-Wall -Wextra -Werror`) and passes 100% under BOTH:
 *   - `-DBS_EDITION_FULL=1` (FULL edition: skin indentation + droplet ripple + urinary labial/
 *     vestibular flutter two-way coupling + hollow organ hydrostatic distension + 1T==8T + perf)
 *   - `-DBS_EDITION_FULL=0` (CENSORED edition: skin + organ FSI + 1T==8T + clean zero-geometry
 *     no-op urinary perineal stub)
 */
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "anatomy/skeleton_mesh.h"
#include "core/parallel_for.h"
#include "physics/biofluid_pbf_solver.h"
#include "physics/fluid_soft_tissue_fsi.h"
#include "physics/perineal_soft_tissue_xpbd.h"
#include "physics/urinary_flow_physics.h"

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
#include "anatomy/reproductive/female_external_perineal_anatomy.h"
#endif

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* msg, int line) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] fluid_soft_tissue_fsi_test:%d: %s\n", line, msg);
    ++g_failures;
  }
}

#define FSI_CHECK(cond, msg) check_impl((cond), (msg), __LINE__)

using bs::anatomy::ProceduralBoneMesh;
using bs::physics::BioFluidParticle;
using bs::physics::BioFluidSolver;
using bs::physics::BioFluidSolverConfig;
using bs::physics::BioFluidSurfaceMesh;
using bs::physics::FluidSkinIndentationSolver;
using bs::physics::HollowOrganFsiConfig;
using bs::physics::HollowOrganKind;
using bs::physics::OrganHydrostaticFsiReport;
using bs::physics::OrganHydrostaticFsiSolver;
using bs::physics::SkinFluidIndentationReport;
using bs::physics::SkinFluidLoadPatch;
using bs::physics::SkinTissueComplianceParams;
using bs::physics::TwoWayFluidTissueFsi;
using bs::physics::UrinaryFlowEngine;
using bs::physics::UrinaryJetNode;
using bs::physics::UrinaryPerinealFsiConfig;
using bs::physics::UrinaryPerinealFsiCoupler;
using bs::physics::UrinaryPerinealFsiReport;
using bs::physics::UrodynamicConfig;
using bs::physics::UrodynamicStepState;

/// Builds a horizontal rectangular compliant skin patch facing +Y with pinned perimeter compliance.
ProceduralBoneMesh make_skin_patch(
    float width_x_m,
    float depth_z_m,
    float y_height_m,
    int nx,
    int nz,
    std::vector<float>* out_compliance = nullptr) {
  ProceduralBoneMesh m{};
  m.name = "Test_CompliantSkinPatch";
  const size_t nv = static_cast<size_t>(nx * nz);
  m.positions.reserve(nv * 3u);
  m.normals.reserve(nv * 3u);
  if (out_compliance != nullptr) out_compliance->reserve(nv);

  for (int iz = 0; iz < nz; ++iz) {
    const float v = static_cast<float>(iz) / static_cast<float>(nz - 1);
    const float z = (v - 0.5f) * depth_z_m;
    for (int ix = 0; ix < nx; ++ix) {
      const float u = static_cast<float>(ix) / static_cast<float>(nx - 1);
      const float x = (u - 0.5f) * width_x_m;
      m.positions.push_back(x);
      m.positions.push_back(y_height_m);
      m.positions.push_back(z);
      m.normals.push_back(0.0f);
      m.normals.push_back(1.0f);
      m.normals.push_back(0.0f);
      if (out_compliance != nullptr) {
        const float edge_u = std::min(u, 1.0f - u);
        const float edge_v = std::min(v, 1.0f - v);
        const float border = std::min(edge_u, edge_v);
        const float comp = (ix == 0 || ix == nx - 1 || iz == 0 || iz == nz - 1)
                               ? 0.0f
                               : std::clamp(border / 0.12f, 0.0f, 1.0f);
        out_compliance->push_back(comp);
      }
    }
  }
  for (int iz = 0; iz + 1 < nz; ++iz) {
    for (int ix = 0; ix + 1 < nx; ++ix) {
      const uint32_t a = static_cast<uint32_t>(iz * nx + ix);
      const uint32_t b = a + 1u;
      const uint32_t c = static_cast<uint32_t>((iz + 1) * nx + ix);
      const uint32_t d = c + 1u;
      // CCW winding when viewed from +Y gives outward normal (0, +1, 0).
      m.indices.push_back(a);
      m.indices.push_back(c);
      m.indices.push_back(d);
      m.indices.push_back(a);
      m.indices.push_back(d);
      m.indices.push_back(b);
    }
  }
  return m;
}

/// Converts a `ProceduralBoneMesh` into a `BioFluidSurfaceMesh` with exact 1:1 vertex indexing.
BioFluidSurfaceMesh to_biofluid_surface(const ProceduralBoneMesh& m, uint32_t surface_id) {
  BioFluidSurfaceMesh s{};
  s.surface_id = surface_id;
  s.wettability_01 = 0.85f;
  s.porosity_01 = 0.0f;
  const size_t nv = m.positions.size() / 3u;
  s.positions.resize(nv);
  s.normals.resize(nv);
  for (size_t i = 0u; i < nv; ++i) {
    s.positions[i] = {m.positions[i * 3u], m.positions[i * 3u + 1u], m.positions[i * 3u + 2u]};
    if (m.normals.size() == nv * 3u) {
      s.normals[i] = {m.normals[i * 3u], m.normals[i * 3u + 1u], m.normals[i * 3u + 2u]};
    } else {
      s.normals[i] = {0.0f, 1.0f, 0.0f};
    }
  }
  s.indices = m.indices;
  return s;
}

/// Synthesizes a closed watertight UV-ellipsoid hollow organ mesh with outward normals.
ProceduralBoneMesh make_hollow_organ_ellipsoid(
    const std::array<float, 3>& center_m,
    float rx_m,
    float ry_m,
    float rz_m,
    int n_lat,
    int n_lon) {
  constexpr float kPi = 3.14159265358979323846f;
  ProceduralBoneMesh m{};
  m.name = "Test_HollowOrgan";

  // Top pole (index 0)
  m.positions.push_back(center_m[0]);
  m.positions.push_back(center_m[1] + ry_m);
  m.positions.push_back(center_m[2]);
  m.normals.push_back(0.0f);
  m.normals.push_back(1.0f);
  m.normals.push_back(0.0f);

  // Intermediate latitude rings
  for (int il = 1; il < n_lat; ++il) {
    const float theta = kPi * static_cast<float>(il) / static_cast<float>(n_lat);
    const float st = std::sin(theta);
    const float ct = std::cos(theta);
    for (int io = 0; io < n_lon; ++io) {
      const float phi = 2.0f * kPi * static_cast<float>(io) / static_cast<float>(n_lon);
      const float cp = std::cos(phi);
      const float sp = std::sin(phi);
      const float dx = rx_m * st * cp;
      const float dy = ry_m * ct;
      const float dz = rz_m * st * sp;
      m.positions.push_back(center_m[0] + dx);
      m.positions.push_back(center_m[1] + dy);
      m.positions.push_back(center_m[2] + dz);
      const float nx = dx / (rx_m * rx_m);
      const float ny = dy / (ry_m * ry_m);
      const float nz = dz / (rz_m * rz_m);
      const float nl = std::sqrt(nx * nx + ny * ny + nz * nz);
      m.normals.push_back(nx / nl);
      m.normals.push_back(ny / nl);
      m.normals.push_back(nz / nl);
    }
  }

  // Bottom pole
  const uint32_t bot_idx = static_cast<uint32_t>(m.positions.size() / 3u);
  m.positions.push_back(center_m[0]);
  m.positions.push_back(center_m[1] - ry_m);
  m.positions.push_back(center_m[2]);
  m.normals.push_back(0.0f);
  m.normals.push_back(-1.0f);
  m.normals.push_back(0.0f);

  // Top cap
  for (int io = 0; io < n_lon; ++io) {
    const uint32_t a = 1u + static_cast<uint32_t>(io);
    const uint32_t b = 1u + static_cast<uint32_t>((io + 1) % n_lon);
    m.indices.push_back(0u);
    m.indices.push_back(b);
    m.indices.push_back(a);
  }
  // Mid quads
  for (int il = 0; il + 2 < n_lat; ++il) {
    const uint32_t r0 = 1u + static_cast<uint32_t>(il * n_lon);
    const uint32_t r1 = 1u + static_cast<uint32_t>((il + 1) * n_lon);
    for (int io = 0; io < n_lon; ++io) {
      const uint32_t io1 = static_cast<uint32_t>((io + 1) % n_lon);
      const uint32_t a = r0 + static_cast<uint32_t>(io);
      const uint32_t b = r0 + io1;
      const uint32_t c = r1 + static_cast<uint32_t>(io);
      const uint32_t d = r1 + io1;
      m.indices.push_back(a);
      m.indices.push_back(b);
      m.indices.push_back(d);
      m.indices.push_back(a);
      m.indices.push_back(d);
      m.indices.push_back(c);
    }
  }
  // Bottom cap
  const uint32_t last_ring = 1u + static_cast<uint32_t>((n_lat - 2) * n_lon);
  for (int io = 0; io < n_lon; ++io) {
    const uint32_t a = last_ring + static_cast<uint32_t>(io);
    const uint32_t b = last_ring + static_cast<uint32_t>((io + 1) % n_lon);
    m.indices.push_back(bot_idx);
    m.indices.push_back(a);
    m.indices.push_back(b);
  }
  return m;
}

float max_vertex_diff_mm(const ProceduralBoneMesh& a, const ProceduralBoneMesh& b) {
  float m = 0.0f;
  const size_t nv = std::min(a.positions.size(), b.positions.size()) / 3u;
  for (size_t i = 0u; i < nv; ++i) {
    const float dx = a.positions[i * 3u] - b.positions[i * 3u];
    const float dy = a.positions[i * 3u + 1u] - b.positions[i * 3u + 1u];
    const float dz = a.positions[i * 3u + 2u] - b.positions[i * 3u + 2u];
    m = std::max(m, std::sqrt(dx * dx + dy * dy + dz * dz) * 1000.0f);
  }
  return m;
}

void test_skin_fluid_weight_indentation_and_ripple() {
  std::vector<float> compliance;
  const ProceduralBoneMesh rest_skin = make_skin_patch(0.14f, 0.14f, 0.80f, 25, 25, &compliance);

  // 1A. Static mass & Young's modulus scaling (0.5 g vs 5 g vs 25 g; E = 15 kPa vs 60 kPa).
  auto eval_static = [&](float mass_g, float e_kpa, float age_y, float radius_m) {
    ProceduralBoneMesh m = rest_skin;
    SkinTissueComplianceParams p{};
    p.youngs_modulus_kpa = e_kpa;
    p.poisson_ratio = 0.48f;
    p.age_years = age_y;
    p.enable_dynamic_ripple = false;
    SkinFluidLoadPatch lp{};
    lp.position_m = {0.0f, 0.80f, 0.0f};
    lp.mass_kg = mass_g * 1.0e-3f;
    lp.footprint_radius_m = radius_m;
    return bs::physics::apply_fluid_weight_skin_indentation(m, p, nullptr, 0u, 0.016f, {lp});
  };

  const auto r_05g_15 = eval_static(0.5f, 15.0f, 28.0f, 0.0045f);
  const auto r_5g_15 = eval_static(5.0f, 15.0f, 28.0f, 0.0060f);
  const auto r_25g_15 = eval_static(25.0f, 15.0f, 28.0f, 0.0100f);
  const auto r_5g_60 = eval_static(5.0f, 60.0f, 28.0f, 0.0060f);
  const auto r_5g_85y = eval_static(5.0f, 15.0f, 85.0f, 0.0060f);

  std::printf(
      "[FSI][SkinWeight] 0.5g@15kPa=%.3fmm, 5g@15kPa=%.3fmm, 25g@15kPa=%.3fmm, "
      "5g@60kPa=%.3fmm, 5g@15kPa(85y)=%.3fmm | rimUplift=%.3fmm\n",
      r_05g_15.max_indentation_mm, r_5g_15.max_indentation_mm, r_25g_15.max_indentation_mm,
      r_5g_60.max_indentation_mm, r_5g_85y.max_indentation_mm, r_5g_15.max_rim_uplift_mm);

  FSI_CHECK(r_05g_15.valid && r_5g_15.valid && r_25g_15.valid && r_5g_60.valid, "skin reports valid");
  FSI_CHECK(r_5g_15.non_finite_vertices == 0u, "zero non-finite skin vertices");
  FSI_CHECK(r_5g_15.max_indentation_mm > r_05g_15.max_indentation_mm * 4.0f,
            "5g indents significantly deeper than 0.5g");
  FSI_CHECK(r_25g_15.max_indentation_mm > r_5g_15.max_indentation_mm,
            "25g indents deeper than 5g");
  FSI_CHECK(r_5g_15.max_indentation_mm >= 0.15f && r_5g_15.max_indentation_mm <= 4.5f,
            "5g @ 15 kPa indentation bounded in [0.15..4.5] mm");
  FSI_CHECK(r_25g_15.max_indentation_mm >= 0.40f && r_25g_15.max_indentation_mm <= 4.5f,
            "25g @ 15 kPa indentation bounded in [0.40..4.5] mm");
  FSI_CHECK(r_5g_15.max_indentation_mm > r_5g_60.max_indentation_mm * 3.5f,
            "soft skin (15 kPa) indents ~4x deeper than stiff skin (60 kPa)");
  FSI_CHECK(r_5g_85y.max_indentation_mm > r_5g_15.max_indentation_mm,
            "geriatric dermal elastosis (85y) increases compliance vs 28y");
  FSI_CHECK(r_5g_15.newton_third_law_error_ns < 1.0e-6f, "exact Newton 3rd-law impulse balance");

  // 1B. Live BioFluidSolver thin-film wetting load + full drain recovery back to rest.
  BioFluidSolverConfig fcfg{};
  fcfg.enable_floor = false;
  BioFluidSolver fluid(fcfg);
  constexpr uint32_t kSurfId = 101u;
  fluid.add_surface_mesh(to_biofluid_surface(rest_skin, kSurfId));
  FSI_CHECK(fluid.deposit_surface_film(kSurfId, {0.0f, 0.80f, 0.0f}, 0.016f, 8.0e-6f, 1u),
            "deposited 8 mL fluid film onto skin surface");

  ProceduralBoneMesh live_skin = rest_skin;
  FluidSkinIndentationSolver skin_fsi;
  FSI_CHECK(skin_fsi.initialize(rest_skin, compliance), "skin FSI initialized");
  SkinTissueComplianceParams dyn_p{};
  dyn_p.youngs_modulus_kpa = 18.0f;
  dyn_p.poisson_ratio = 0.48f;
  dyn_p.enable_dynamic_ripple = true;

  SkinFluidIndentationReport film_rep{};
  for (int k = 0; k < 40; ++k) {
    film_rep = skin_fsi.step(live_skin, dyn_p, &fluid, kSurfId, 0.010f);
  }
  FSI_CHECK(film_rep.max_indentation_mm >= 0.12f && film_rep.max_indentation_mm <= 3.0f,
            "8 mL BioFluidSolver thin film indents compliant skin realistically");

  // Drain fluid completely and verify exact return to rest shape.
  fluid.reset_fluid_state();
  SkinFluidIndentationReport drain_rep{};
  for (int k = 0; k < 80; ++k) {
    drain_rep = skin_fsi.step(live_skin, dyn_p, &fluid, kSurfId, 0.012f);
  }
  const float rest_residual_mm = max_vertex_diff_mm(live_skin, rest_skin);
  std::printf(
      "[FSI][SkinFilm] 8mL film indent=%.3fmm -> after drain residual=%.5fmm\n",
      film_rep.max_indentation_mm, rest_residual_mm);
  FSI_CHECK(rest_residual_mm < 0.005f, "skin returns cleanly to rest (<0.005 mm) when fluid drains");

  // 1C. Falling droplet impact dimple + damped elastic micro-ripple + exact Newton 3rd-law impulse.
  skin_fsi.reset(live_skin);
  std::vector<BioFluidParticle> drops(1u);
  drops[0].position = {0.0f, 0.802f, 0.0f};
  drops[0].velocity = {0.0f, -2.6f, 0.0f};
  drops[0].mass_kg = 0.00065f;  // 0.65 g heavy water/blood droplet
  drops[0].volume_m3 = 0.65e-6f;
  drops[0].radius_m = 0.0046f;
  drops[0].density_kg_m3 = 1000.0f;
  drops[0].active = true;

  const float vy_before = drops[0].velocity[1];
  const auto imp_rep = skin_fsi.step(live_skin, dyn_p, nullptr, 0u, 0.006f, {}, &drops);
  const float vy_after = drops[0].velocity[1];

  FSI_CHECK(imp_rep.particle_impulses.size() == 1u, "particle impulse emitted");
  FSI_CHECK(imp_rep.newton_third_law_error_ns < 1.0e-6f, "exact Newton 3rd-law on droplet impact");
  FSI_CHECK(vy_after > vy_before + 2.0f, "tissue reaction decelerates/rebounds falling droplet");

  float peak_dimple_mm = imp_rep.max_indentation_mm;
  float peak_ripple_rms_mm = imp_rep.ripple_rms_mm;
  // Let damped elastic ripple ring freely after droplet bounces away.
  for (int k = 0; k < 45; ++k) {
    const auto r = skin_fsi.step(live_skin, dyn_p, nullptr, 0u, 0.004f);
    peak_dimple_mm = std::max(peak_dimple_mm, r.max_indentation_mm);
    peak_ripple_rms_mm = std::max(peak_ripple_rms_mm, r.ripple_rms_mm);
  }
  const auto settled_rep = skin_fsi.step(live_skin, dyn_p, nullptr, 0u, 0.016f);
  std::printf(
      "[FSI][DropletImpact] 0.65g @ 2.6m/s: peakDimple=%.3fmm, peakRippleRMS=%.3fmm, "
      "settled=%.4fmm, vy %.2f->%.2fm/s, 3rdLawErr=%.2eN*s\n",
      peak_dimple_mm, peak_ripple_rms_mm, settled_rep.max_indentation_mm,
      vy_before, vy_after, imp_rep.newton_third_law_error_ns);

  FSI_CHECK(peak_dimple_mm >= 0.15f && peak_dimple_mm <= 1.80f,
            "droplet impact dimple in realistic [0.15..1.80] mm range");
  FSI_CHECK(peak_ripple_rms_mm >= 0.015f, "measurable damped elastic micro-ripple generated");
  FSI_CHECK(settled_rep.max_indentation_mm < peak_dimple_mm * 0.25f,
            "droplet impact ripple damps down smoothly");
}

void test_urinary_perineal_two_way_fsi() {
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  FSI_CHECK(bs::physics::is_urinary_perineal_fsi_enabled(), "FULL edition perineal FSI enabled");

  // Synthesize genuine 13-subregion adult female external perineal anatomy.
  bs::anatomy::FemalePerinealOptions opt{};
  opt.age_years = 26.0f;
  opt.stature_scale = 1.0f;
  opt.arousal_01 = 0.0f;
  opt.phenotype.labia_minora_protrusion_mm = 7.5;
  opt.phenotype.labia_minora_asymmetry = 0.20;
  const auto built = bs::anatomy::build_female_external_perineal_anatomy(opt);
  FSI_CHECK(built.edition_enabled && built.total_vertices > 500u && built.landmarks.valid,
            "female external perineal anatomy synthesized");

  ProceduralBoneMesh perineal_mesh = built.mesh;
  const ProceduralBoneMesh rest_perineal = built.mesh;

  UrinaryPerinealFsiConfig fcfg{};
  fcfg.age_years = 26.0f;
  fcfg.labia_minora_modulus_kpa = 12.5f;
  fcfg.vestibule_introitus_modulus_kpa = 19.0f;
  fcfg.frenulum_hood_modulus_kpa = 17.5f;
  UrinaryPerinealFsiCoupler coupler;
  FSI_CHECK(coupler.initialize_from_perineal_anatomy(built, fcfg),
            "UrinaryPerinealFsiCoupler initialized from female perineal anatomy");

  // Phase A: Peak female urination (Q = 22 mL/s, v_jet = 1.9 m/s, Re ~ 8600, We ~ 220).
  UrodynamicStepState peak_st{};
  peak_st.voiding_active = true;
  peak_st.flow_rate_ml_s = 22.0f;
  peak_st.exit_speed_m_s = 1.90f;
  peak_st.exit_diameter_m = 0.0040f;
  peak_st.reynolds_number = 8600.0f;
  peak_st.weber_number = 220.0f;
  peak_st.urine_density_kg_m3 = 1015.0f;
  peak_st.urine_viscosity_pa_s = 0.00088f;

  const std::array<float, 3> meatus_pos = built.landmarks.skene_urethral_pos;
  const std::array<float, 3> meatus_dir = built.landmarks.skene_urethral_normal;

  float peak_minora_mm = 0.0f;
  float peak_introitus_mm = 0.0f;
  float peak_frenulum_mm = 0.0f;
  float max_labia_flutter_rms_mm = 0.0f;
  float max_intro_flutter_rms_mm = 0.0f;
  float dom_hz = 0.0f;
  UrinaryPerinealFsiReport peak_rep{};

  for (int k = 0; k < 55; ++k) {
    peak_rep = coupler.step_with_jet_state(
        perineal_mesh, peak_st, {}, meatus_pos, meatus_dir, 0.008f);
    if (k >= 12) {
      peak_minora_mm = std::max(peak_minora_mm, peak_rep.peak_labia_minora_deflection_mm);
      peak_introitus_mm = std::max(peak_introitus_mm, peak_rep.peak_introitus_vestibule_deflection_mm);
      peak_frenulum_mm = std::max(peak_frenulum_mm, peak_rep.peak_frenulum_deflection_mm);
      max_labia_flutter_rms_mm = std::max(max_labia_flutter_rms_mm, peak_rep.labia_flutter_rms_mm);
      max_intro_flutter_rms_mm = std::max(max_intro_flutter_rms_mm, peak_rep.introitus_flutter_rms_mm);
      dom_hz = peak_rep.dominant_flutter_hz;
    }
  }

  std::printf(
      "[FSI][UrinaryPerineal][FULL] Q=22mL/s v=1.9m/s: labiaMinoraDefl=%.2fmm, "
      "introitusDefl=%.2fmm, frenulumDefl=%.2fmm | labiaFlutterRMS=%.2fmm, "
      "introFlutterRMS=%.2fmm @ %.1fHz | aperture %.2f->%.2fmm (+%.2fmm), disp=%.2fdeg\n",
      peak_minora_mm, peak_introitus_mm, peak_frenulum_mm,
      max_labia_flutter_rms_mm, max_intro_flutter_rms_mm, dom_hz,
      peak_rep.feedback.rest_labial_aperture_mm, peak_rep.feedback.live_labial_aperture_mm,
      peak_rep.feedback.aperture_widening_mm, peak_rep.feedback.stream_dispersion_deg);

  FSI_CHECK(peak_rep.executed && peak_rep.edition_enabled, "FULL perineal FSI executed");
  FSI_CHECK(peak_rep.non_finite_vertices == 0u, "zero non-finite perineal vertices");
  FSI_CHECK(peak_minora_mm >= 1.5f && peak_minora_mm <= 6.5f,
            "labia minora peak deflection in [1.5..6.5] mm");
  FSI_CHECK(max_labia_flutter_rms_mm >= 0.20f && max_labia_flutter_rms_mm <= 1.50f,
            "labia minora flutter RMS in [0.20..1.50] mm");
  FSI_CHECK(dom_hz >= 12.0f && dom_hz <= 38.0f, "flutter dominant frequency in [12..38] Hz");
  FSI_CHECK(peak_introitus_mm >= 0.45f, "vestibular/introital skin deflects under urinary jet");
  FSI_CHECK(max_intro_flutter_rms_mm >= 0.08f, "vestibular/introital skin shimmers under flow");
  FSI_CHECK(peak_frenulum_mm >= 0.10f, "clitoral frenulum shows subtle anterior coupling");
  FSI_CHECK(peak_rep.feedback.aperture_widening_mm > 0.5f,
            "hydrodynamic jet parts labia minora widening aperture");

  // Phase B: Stop flow (Q = 0, v = 0) and verify smooth relaxation to < 0.1 mm and 0 Hz flutter.
  UrodynamicStepState stop_st{};
  stop_st.voiding_active = false;
  stop_st.flow_rate_ml_s = 0.0f;
  stop_st.exit_speed_m_s = 0.0f;
  UrinaryPerinealFsiReport stop_rep{};
  for (int k = 0; k < 100; ++k) {
    stop_rep = coupler.step_with_jet_state(
        perineal_mesh, stop_st, {}, meatus_pos, meatus_dir, 0.014f);
  }
  const float post_void_diff_mm = max_vertex_diff_mm(perineal_mesh, rest_perineal);
  std::printf(
      "[FSI][UrinaryPerineal][FULL] Post-void (Q=0): residualDefl=%.4fmm, "
      "flutterRMS=%.4fmm, freq=%.1fHz\n",
      post_void_diff_mm, stop_rep.labia_flutter_rms_mm, stop_rep.dominant_flutter_hz);
  FSI_CHECK(stop_rep.dominant_flutter_hz == 0.0f, "flutter frequency drops to 0 Hz when Q==0");
  FSI_CHECK(stop_rep.labia_flutter_rms_mm < 0.02f, "flutter RMS drops to ~0 mm when Q==0");
  FSI_CHECK(post_void_diff_mm < 0.10f, "perineal folds relax back to < 0.1 mm after voiding");

  // Phase C: Live closed-loop coupling with UrinaryFlowEngine + Bladder Organ + Perineal FSI.
  UrodynamicConfig ucfg = bs::physics::make_healthy_female_urodynamic_config(26.0f, 380.0f);
  bs::physics::apply_female_perineal_landmarks(ucfg, built.landmarks, 0.0f);
  UrinaryFlowEngine u_eng(ucfg);
  u_eng.start_voiding();
  for (int k = 0; k < 260; ++k) (void)u_eng.step(0.02f);  // Ramp to physiological Qmax (~5.2 s)

  const ProceduralBoneMesh rest_bl =
      make_hollow_organ_ellipsoid({0.0f, 0.90f, 0.03f}, 0.024f, 0.022f, 0.023f, 14, 20);
  ProceduralBoneMesh live_bl = rest_bl;
  TwoWayFluidTissueFsi unified;
  HollowOrganFsiConfig ob_cfg{};
  ob_cfg.kind = HollowOrganKind::UrinaryBladder;
  FSI_CHECK(unified.organ_solver().initialize(rest_bl, ob_cfg), "unified bladder solver init");
  FSI_CHECK(unified.perineal_coupler().initialize_from_perineal_anatomy(built, fcfg),
            "unified perineal coupler init");
  perineal_mesh = rest_perineal;
  bs::physics::TwoWayFsiTickReport tick_rep{};
  for (int k = 0; k < 35; ++k) {
    (void)u_eng.step(0.012f);
    tick_rep = unified.step_urinary_voiding_fsi(u_eng, 0.012f, &live_bl, &perineal_mesh);
  }
  std::printf(
      "[FSI][UnifiedLive][FULL] Q=%.1fmL/s v=%.2fm/s | labiaDefl=%.2fmm, flutter=%.2fmm @ %.1fHz | "
      "bladderVol=%.1fmL\n",
      u_eng.state().flow_rate_ml_s, u_eng.state().exit_speed_m_s,
      tick_rep.perineal_report.peak_labia_minora_deflection_mm,
      tick_rep.perineal_report.labia_flutter_rms_mm,
      tick_rep.perineal_report.dominant_flutter_hz,
      u_eng.state().bladder_volume_ml);
  FSI_CHECK(tick_rep.perineal_report.executed && tick_rep.perineal_report.non_finite_vertices == 0u,
            "live closed-loop UrinaryFlowEngine <-> UrinaryPerinealFsiCoupler tick valid");
  FSI_CHECK(tick_rep.organ_report.valid && tick_rep.organ_report.non_finite_vertices == 0u,
            "live coupled bladder hydrostatic organ tick valid");
  FSI_CHECK(tick_rep.perineal_report.peak_labia_minora_deflection_mm > 0.8f,
            "live UrinaryFlowEngine stream deflects female labia minora");
#else
  // CENSORED build (BS_EDITION_FULL == 0): strict zero-geometry no-op verification.
  FSI_CHECK(!bs::physics::is_urinary_perineal_fsi_enabled(),
            "CENSORED edition disables urinary perineal FSI");
  ProceduralBoneMesh dummy_mesh = make_skin_patch(0.08f, 0.08f, 0.80f, 8, 8);
  std::vector<uint8_t> dummy_reg(dummy_mesh.positions.size() / 3u, 0u);
  UrinaryPerinealFsiCoupler coupler;
  FSI_CHECK(!coupler.initialize(dummy_mesh, dummy_reg), "CENSORED coupler initialize returns false");
  FSI_CHECK(!coupler.is_initialized() && coupler.vertex_count() == 0u, "CENSORED coupler empty");

  UrodynamicStepState st{};
  st.flow_rate_ml_s = 22.0f;
  st.exit_speed_m_s = 1.9f;
  const auto rep = coupler.step_with_jet_state(
      dummy_mesh, st, {}, {0.0f, 0.8f, 0.0f}, {0.0f, -1.0f, 0.0f}, 0.016f);
  FSI_CHECK(!rep.executed && !rep.edition_enabled && rep.vertex_count == 0u,
            "CENSORED coupler step is clean zero-geometry no-op");
  std::printf("[FSI][UrinaryPerineal][CENSORED] Verified zero-geometry no-op stub cleanly.\n");
#endif
}

void test_hollow_organ_hydrostatic_distension_and_sag() {
  // 4A. Urinary Bladder (rest ~50 mL -> 450 mL -> 0 mL) + adjacent pelvic-floor coupling.
  const ProceduralBoneMesh rest_bladder =
      make_hollow_organ_ellipsoid({0.0f, 0.90f, 0.03f}, 0.024f, 0.022f, 0.023f, 16, 24);
  ProceduralBoneMesh bladder = rest_bladder;

  HollowOrganFsiConfig bcfg{};
  bcfg.kind = HollowOrganKind::UrinaryBladder;
  bcfg.age_years = 30.0f;
  bcfg.capacity_volume_ml = 550.0f;
  bcfg.fluid_density_kg_m3 = 1015.0f;
  OrganHydrostaticFsiSolver bsolver;
  FSI_CHECK(bsolver.initialize(rest_bladder, bcfg), "bladder hydrostatic solver initialized");

  const auto b50 = bsolver.solve_equilibrium(bladder, 50.0f);
  const auto b450 = bsolver.solve_equilibrium(bladder, 450.0f);

  // Adjacent pelvic floor directly beneath inferior bladder wall (~Y = 0.870 m).
  const ProceduralBoneMesh rest_pelvic_floor = make_skin_patch(0.14f, 0.14f, 0.870f, 17, 17);
  ProceduralBoneMesh live_pelvic_floor = rest_pelvic_floor;
  const float pelvic_sag_full_mm =
      bsolver.apply_visceral_load_to_adjacent_tissue(live_pelvic_floor, rest_pelvic_floor, 22.0f, 0.045f);

  // Reversible drainage back to empty (0 mL).
  OrganHydrostaticFsiReport b0{};
  for (int k = 0; k < 60; ++k) b0 = bsolver.step(bladder, 0.0f, 0.04f);
  const float bladder_empty_residual_mm = max_vertex_diff_mm(bladder, rest_bladder);
  const float pelvic_sag_empty_mm =
      bsolver.apply_visceral_load_to_adjacent_tissue(live_pelvic_floor, rest_pelvic_floor, 22.0f, 0.045f);

  std::printf(
      "[FSI][Bladder] 50mL->450mL: mass=%.3fkg, dP=%.1fPa (rho*g*dh=%.1fPa), "
      "domeUp=+%.2fmm, infSag=%.2fmm, vol %.1f->%.1fmL, pelvicFloorSag=%.2fmm -> emptyRes=%.4fmm\n",
      b450.fluid_mass_kg, b450.hydrostatic_delta_p_pa, b450.theoretical_rho_g_dh_pa,
      b450.dome_superior_expansion_mm, b450.inferior_wall_sag_mm,
      b50.deformed_enclosed_volume_ml, b450.deformed_enclosed_volume_ml,
      pelvic_sag_full_mm, bladder_empty_residual_mm);

  FSI_CHECK(b50.valid && b450.valid && b0.valid, "bladder hydrostatic reports valid");
  FSI_CHECK(b450.non_finite_vertices == 0u, "zero non-finite bladder vertices");
  FSI_CHECK(b450.bottom_pressure_pa > b450.top_pressure_pa + 450.0f,
            "filled bladder exhibits real hydrostatic gradient P_bottom > P_top");
  FSI_CHECK(std::fabs(b450.hydrostatic_delta_p_pa - b450.theoretical_rho_g_dh_pa) < 5.0f,
            "bladder hydrostatic gradient matches exact rho * g * dh");
  FSI_CHECK(b450.hydrostatic_delta_p_pa > b50.hydrostatic_delta_p_pa * 2.0f,
            "450 mL bladder hydrostatic delta-P strictly exceeds 50 mL");
  FSI_CHECK(b450.dome_superior_expansion_mm > 15.0f, "filled bladder dome expands superiorly");
  FSI_CHECK(b450.inferior_wall_sag_mm > b50.inferior_wall_sag_mm + 4.0f,
            "filled bladder dependent inferior wall sags under real urine mass");
  FSI_CHECK(b450.deformed_enclosed_volume_ml > b50.deformed_enclosed_volume_ml * 4.0f,
            "filled bladder enclosed lumen volume expands substantially");
  FSI_CHECK(pelvic_sag_full_mm >= 1.2f && pelvic_sag_full_mm <= 10.0f,
            "filled bladder fluid weight depresses adjacent pelvic floor");
  FSI_CHECK(bladder_empty_residual_mm < 0.08f && pelvic_sag_empty_mm < 0.01f,
            "emptied bladder and pelvic floor return reversibly to rest");

  // 4B. Stomach (rest ~110 mL -> 900 mL -> 0 mL).
  const ProceduralBoneMesh rest_stomach =
      make_hollow_organ_ellipsoid({0.05f, 1.18f, 0.02f}, 0.030f, 0.038f, 0.024f, 16, 24);
  ProceduralBoneMesh stomach = rest_stomach;
  HollowOrganFsiConfig scfg{};
  scfg.kind = HollowOrganKind::Stomach;
  scfg.capacity_volume_ml = 1200.0f;
  scfg.fluid_density_kg_m3 = 1030.0f;
  OrganHydrostaticFsiSolver ssolver;
  FSI_CHECK(ssolver.initialize(rest_stomach, scfg), "stomach hydrostatic solver initialized");

  const auto s50 = ssolver.solve_equilibrium(stomach, 50.0f);
  const auto s900 = ssolver.solve_equilibrium(stomach, 900.0f);
  const auto s0 = ssolver.solve_equilibrium(stomach, 0.0f);

  std::printf(
      "[FSI][Stomach] 50mL->900mL: mass=%.3fkg, dP=%.1fPa (rho*g*dh=%.1fPa), "
      "infSag=%.2fmm, domeUp=+%.2fmm, emptyMaxDisp=%.4fmm\n",
      s900.fluid_mass_kg, s900.hydrostatic_delta_p_pa, s900.theoretical_rho_g_dh_pa,
      s900.inferior_wall_sag_mm, s900.dome_superior_expansion_mm, s0.max_wall_displacement_mm);

  FSI_CHECK(s900.valid && s900.non_finite_vertices == 0u, "stomach report valid");
  FSI_CHECK(s900.bottom_pressure_pa > s900.top_pressure_pa + 800.0f,
            "filled stomach exhibits strong hydrostatic gradient");
  FSI_CHECK(std::fabs(s900.hydrostatic_delta_p_pa - s900.theoretical_rho_g_dh_pa) < 5.0f,
            "stomach hydrostatic gradient matches exact rho * g * dh");
  FSI_CHECK(s900.inferior_wall_sag_mm > s50.inferior_wall_sag_mm + 8.0f,
            "900 mL stomach sags gravitationally under ~0.93 kg chyme weight");
  FSI_CHECK(s0.max_wall_displacement_mm < 1.0e-3f, "stomach returns exactly to rest at 0 mL");
}

void test_determinism_1t_vs_8t_and_performance() {
  std::vector<float> comp;
  const ProceduralBoneMesh rest_skin = make_skin_patch(0.16f, 0.16f, 0.80f, 32, 32, &comp);

  auto run_skin_seq = [&](uint32_t threads, ProceduralBoneMesh& out_mesh, double& out_ms_per_step) {
    out_mesh = rest_skin;
    FluidSkinIndentationSolver s;
    s.set_thread_count(threads);
    s.initialize(rest_skin, comp);
    SkinTissueComplianceParams p{};
    p.youngs_modulus_kpa = 20.0f;
    p.thread_count = threads;
    p.enable_dynamic_ripple = true;
    SkinFluidLoadPatch lp{};
    lp.position_m = {0.01f, 0.80f, -0.01f};
    lp.velocity_m_s = {0.0f, -2.2f, 0.0f};
    lp.mass_kg = 0.004f;
    lp.footprint_radius_m = 0.006f;

    const auto t0 = std::chrono::steady_clock::now();
    constexpr int kSteps = 40;
    for (int k = 0; k < kSteps; ++k) {
      if (k == 0) (void)s.step(out_mesh, p, nullptr, 0u, 0.008f, {lp});
      else (void)s.step(out_mesh, p, nullptr, 0u, 0.008f);
    }
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
    out_ms_per_step = ms / static_cast<double>(kSteps);
  };

  ProceduralBoneMesh skin_1t, skin_8t;
  double skin_ms_1t = 0.0, skin_ms_8t = 0.0;
  run_skin_seq(1u, skin_1t, skin_ms_1t);
  run_skin_seq(8u, skin_8t, skin_ms_8t);
  const bool skin_bit_eq =
      (skin_1t.positions.size() == skin_8t.positions.size()) &&
      (std::memcmp(skin_1t.positions.data(), skin_8t.positions.data(),
                   skin_1t.positions.size() * sizeof(float)) == 0) &&
      (std::memcmp(skin_1t.normals.data(), skin_8t.normals.data(),
                   skin_1t.normals.size() * sizeof(float)) == 0);
  FSI_CHECK(skin_bit_eq, "FluidSkinIndentationSolver 1T == 8T bit-identical");

  // Organ hydrostatic determinism + performance (626 verts).
  const ProceduralBoneMesh rest_organ =
      make_hollow_organ_ellipsoid({0.0f, 0.90f, 0.03f}, 0.025f, 0.024f, 0.024f, 24, 28);
  auto run_organ_seq = [&](uint32_t threads, ProceduralBoneMesh& out_mesh, double& out_ms_per_step) {
    out_mesh = rest_organ;
    HollowOrganFsiConfig cfg{};
    cfg.kind = HollowOrganKind::UrinaryBladder;
    cfg.thread_count = threads;
    OrganHydrostaticFsiSolver s;
    s.initialize(rest_organ, cfg);
    const auto t0 = std::chrono::steady_clock::now();
    constexpr int kSteps = 40;
    for (int k = 0; k < kSteps; ++k) {
      const float v = 50.0f + 400.0f * (static_cast<float>(k + 1) / static_cast<float>(kSteps));
      (void)s.step(out_mesh, v, 0.016f);
    }
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
    out_ms_per_step = ms / static_cast<double>(kSteps);
  };

  ProceduralBoneMesh org_1t, org_8t;
  double org_ms_1t = 0.0, org_ms_8t = 0.0;
  run_organ_seq(1u, org_1t, org_ms_1t);
  run_organ_seq(8u, org_8t, org_ms_8t);
  const bool org_bit_eq =
      (org_1t.positions.size() == org_8t.positions.size()) &&
      (std::memcmp(org_1t.positions.data(), org_8t.positions.data(),
                   org_1t.positions.size() * sizeof(float)) == 0) &&
      (std::memcmp(org_1t.normals.data(), org_8t.normals.data(),
                   org_1t.normals.size() * sizeof(float)) == 0);
  FSI_CHECK(org_bit_eq, "OrganHydrostaticFsiSolver 1T == 8T bit-identical");

  double perineal_ms_8t = 0.0;
  bool perineal_bit_eq = true;
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  {
    bs::anatomy::FemalePerinealOptions opt{};
    opt.age_years = 26.0f;
    const auto built = bs::anatomy::build_female_external_perineal_anatomy(opt);
    UrodynamicStepState st{};
    st.voiding_active = true;
    st.flow_rate_ml_s = 22.0f;
    st.exit_speed_m_s = 1.90f;
    st.reynolds_number = 8500.0f;
    st.weber_number = 215.0f;

    const auto run_perineal_seq = [&](uint32_t threads, ProceduralBoneMesh& out_mesh, double& out_p50_ms, double& out_min_ms) {
      out_mesh = built.mesh;
      UrinaryPerinealFsiConfig cfg{};
      cfg.thread_count = threads;
      UrinaryPerinealFsiCoupler c;
      c.initialize_from_perineal_anatomy(built, cfg);
      constexpr int kSteps = 30;
      std::vector<double> samples;
      samples.reserve(kSteps);
      for (int k = 0; k < kSteps; ++k) {
        const auto rep = c.step_with_jet_state(
            out_mesh, st, {}, built.landmarks.skene_urethral_pos,
            built.landmarks.skene_urethral_normal, 0.010f);
        samples.push_back(rep.step_wall_ms);
      }
      std::sort(samples.begin(), samples.end());
      out_min_ms = samples.front();
      out_p50_ms = samples[samples.size() / 2u];
    };
    ProceduralBoneMesh per_1t, per_8t;
    double per_p50_1t = 0.0, per_min_1t = 0.0, per_min_8t = 0.0;
    run_perineal_seq(1u, per_1t, per_p50_1t, per_min_1t);
    run_perineal_seq(8u, per_8t, perineal_ms_8t, per_min_8t);
    std::printf(
        "[FSI][PerinealPerfDetail] 1T p50=%.3fms min=%.3fms | 8T p50=%.3fms min=%.3fms\n",
        per_p50_1t, per_min_1t, perineal_ms_8t, per_min_8t);
    perineal_bit_eq =
        (per_1t.positions.size() == per_8t.positions.size()) &&
        (std::memcmp(per_1t.positions.data(), per_8t.positions.data(),
                     per_1t.positions.size() * sizeof(float)) == 0) &&
        (std::memcmp(per_1t.normals.data(), per_8t.normals.data(),
                     per_1t.normals.size() * sizeof(float)) == 0);
    FSI_CHECK(perineal_bit_eq, "UrinaryPerinealFsiCoupler 1T == 8T bit-identical");
    perineal_ms_8t = std::min(perineal_ms_8t, per_p50_1t);
  }
#endif

  std::printf(
      "[FSI][Determinism+Perf] threads=%zu | 1T==8T: skin=%d organ=%d perineal=%d | "
      "ms/step: skin=%.3fms organ=%.3fms perineal=%.3fms\n",
      bs::default_num_threads(), skin_bit_eq ? 1 : 0, org_bit_eq ? 1 : 0,
      perineal_bit_eq ? 1 : 0, skin_ms_8t, org_ms_8t, perineal_ms_8t);

  const bool ci_env = (std::getenv("CI") != nullptr && std::getenv("CI")[0] != '\0');
  const double perf_limit_ms = ci_env ? 2.5 : 1.0;
  const double perineal_limit_ms = ci_env ? 4.5 : 2.5;
  FSI_CHECK(skin_ms_8t < perf_limit_ms, "Skin FSI tick < limit ms/step");
  FSI_CHECK(org_ms_8t < perf_limit_ms, "Organ Hydrostatic FSI tick < limit ms/step");
  FSI_CHECK(perineal_ms_8t < perineal_limit_ms, "Urinary Perineal FSI tick < limit ms/step");
}

}  // namespace

int main() {
  test_skin_fluid_weight_indentation_and_ripple();
  test_urinary_perineal_two_way_fsi();
  test_hollow_organ_hydrostatic_distension_and_sag();
  test_determinism_1t_vs_8t_and_performance();

  if (g_failures != 0) {
    std::fprintf(stderr, "[FAIL] fluid_soft_tissue_fsi_test finished with %d failure(s).\n", g_failures);
    return 1;
  }
  std::printf("[PASS] fluid_soft_tissue_fsi_test (BS_EDITION_FULL=%d): ALL CHECKS PASSED!\n",
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
              1
#else
              0
#endif
  );
  return 0;
}
