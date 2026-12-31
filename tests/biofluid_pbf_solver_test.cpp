// SPDX-License-Identifier: AGPL-3.0-only
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "core/parallel_for.h"
#include "physics/biofluid_pbf_solver.h"

namespace {

using bs::physics::BioFluidContactProbe;
using bs::physics::BioFluidEmitter;
using bs::physics::BioFluidMeshElementKind;
using bs::physics::BioFluidPreset;
using bs::physics::BioFluidRenderMesh;
using bs::physics::BioFluidRheology;
using bs::physics::BioFluidSolver;
using bs::physics::BioFluidSolverConfig;
using bs::physics::BioFluidSurfaceMesh;
using bs::physics::BioFluidVolumeStats;
using bs::physics::SurfaceWetnessField;

void require(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] biofluid_pbf_solver_test: %s\n", msg);
    std::exit(1);
  }
}

/// Builds a curved inclined anatomical-like ramp surface mesh (convex cross-section).
BioFluidSurfaceMesh make_curved_inclined_ramp(
    uint32_t surface_id,
    int nx,
    int ny,
    float width_m,
    float length_m,
    float tilt_deg,
    float base_y_m,
    float x_offset_m = 0.0f) {
  BioFluidSurfaceMesh m{};
  m.surface_id = surface_id;
  m.wettability_01 = 0.78f;
  m.porosity_01 = 0.0f;

  constexpr float kPi = 3.14159265358979323846f;
  const float rad = tilt_deg * (kPi / 180.0f);
  const float cs = std::cos(rad);
  const float sn = std::sin(rad);

  m.positions.reserve(static_cast<size_t>((nx + 1) * (ny + 1)));
  for (int j = 0; j <= ny; ++j) {
    const float v = static_cast<float>(j) / static_cast<float>(ny);  // 0=bottom, 1=top
    const float s = v * length_m;
    for (int i = 0; i <= nx; ++i) {
      const float u = static_cast<float>(i) / static_cast<float>(nx) - 0.5f;  // [-0.5, 0.5]
      const float x = x_offset_m + u * width_m;
      // Gentle convex anatomical contour along lateral axis.
      const float arch = 0.012f * std::cos(u * kPi);
      const float y = base_y_m + s * sn + arch * cs;
      const float z = (length_m - s) * cs + arch * sn;
      m.positions.push_back({x, y, z});
    }
  }

  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      const uint32_t a = static_cast<uint32_t>(j * (nx + 1) + i);
      const uint32_t b = a + 1u;
      const uint32_t c = static_cast<uint32_t>((j + 1) * (nx + 1) + i);
      const uint32_t d = c + 1u;
      // Winding chosen so outward normal points upward (+Y, +Z).
      m.indices.push_back(a);
      m.indices.push_back(b);
      m.indices.push_back(d);
      m.indices.push_back(a);
      m.indices.push_back(d);
      m.indices.push_back(c);
    }
  }
  return m;
}

/// Builds a flat horizontal square patch at height `y_m` with upward (+Y) normals.
BioFluidSurfaceMesh make_horizontal_patch(
    uint32_t surface_id,
    int n,
    float size_m,
    float cx,
    float cy,
    float cz,
    bool downward_overhang = false) {
  BioFluidSurfaceMesh m{};
  m.surface_id = surface_id;
  m.wettability_01 = 0.72f;
  m.porosity_01 = 0.0f;

  for (int j = 0; j <= n; ++j) {
    const float v = static_cast<float>(j) / static_cast<float>(n) - 0.5f;
    for (int i = 0; i <= n; ++i) {
      const float u = static_cast<float>(i) / static_cast<float>(n) - 0.5f;
      const float r2 = u * u + v * v;
      // Downward overhang curves gently downward at center like a chin/brow underside.
      const float droop = downward_overhang ? (-0.018f * std::exp(-r2 * 8.0f)) : 0.0f;
      m.positions.push_back({cx + u * size_m, cy + droop, cz + v * size_m});
    }
  }
  for (int j = 0; j < n; ++j) {
    for (int i = 0; i < n; ++i) {
      const uint32_t a = static_cast<uint32_t>(j * (n + 1) + i);
      const uint32_t b = a + 1u;
      const uint32_t c = static_cast<uint32_t>((j + 1) * (n + 1) + i);
      const uint32_t d = c + 1u;
      if (downward_overhang) {
        // Outward normal points downward (-Y).
        m.indices.push_back(a);
        m.indices.push_back(b);
        m.indices.push_back(d);
        m.indices.push_back(a);
        m.indices.push_back(d);
        m.indices.push_back(c);
      } else {
        // Outward normal points upward (+Y).
        m.indices.push_back(a);
        m.indices.push_back(d);
        m.indices.push_back(b);
        m.indices.push_back(a);
        m.indices.push_back(c);
        m.indices.push_back(d);
      }
    }
  }
  return m;
}

double compute_film_com_y(
    const BioFluidSurfaceMesh& mesh,
    const SurfaceWetnessField& field) {
  double num = 0.0;
  double den = 0.0;
  for (size_t i = 0u; i < mesh.positions.size(); ++i) {
    const double v = static_cast<double>(field.volume_m3[i]);
    if (v > 0.0) {
      num += v * static_cast<double>(mesh.positions[i][1]);
      den += v;
    }
  }
  return (den > 1e-18) ? (num / den) : 0.0;
}

double compute_half_volume(
    const BioFluidSurfaceMesh& mesh,
    const SurfaceWetnessField& field,
    float y_split,
    bool lower_half) {
  double sum = 0.0;
  for (size_t i = 0u; i < mesh.positions.size(); ++i) {
    const bool match = lower_half ? (mesh.positions[i][1] < y_split)
                                  : (mesh.positions[i][1] >= y_split);
    if (match) sum += static_cast<double>(field.volume_m3[i]);
  }
  return sum;
}

void verify_conservation(const BioFluidVolumeStats& st, double max_rel_err, const char* label) {
  require(st.total_injected_volume_m3 > 0.0, label);
  const double rel = st.conservation_error_m3 / st.total_injected_volume_m3;
  if (!(rel <= max_rel_err)) {
    std::fprintf(stderr,
                 "[FAIL] conservation (%s): injected=%.9e accounted=%.9e err=%.3e rel=%.3e\n",
                 label, st.total_injected_volume_m3, st.total_accounted_volume_m3,
                 st.conservation_error_m3, rel);
    std::exit(1);
  }
}

void test_1_emission_wetting_and_rivulet_flow() {
  std::printf("[Test 1] Emission -> surface wetting -> gravity rivulet flow...\n");
  BioFluidSolverConfig cfg{};
  cfg.floor_y_m = 0.0f;
  cfg.enable_evaporation = false;
  cfg.enable_absorption = false;
  BioFluidSolver solver(cfg);

  const auto ramp = make_curved_inclined_ramp(1u, 14, 22, 0.10f, 0.24f, 52.0f, 0.15f);
  solver.add_surface_mesh(ramp);

  // Place emitter slightly above upper portion of the curved ramp.
  const size_t top_mid_idx = static_cast<size_t>(20 * 15 + 7);
  const auto top_pt = ramp.positions[top_mid_idx];
  BioFluidEmitter em{};
  em.position = {top_pt[0], top_pt[1] + 0.015f, top_pt[2]};
  em.direction = {0.0f, -1.0f, 0.0f};
  em.radius_m = 0.004f;
  em.flow_rate_ml_s = 1.6f;
  em.initial_speed_m_s = 0.08f;
  em.species_id = static_cast<uint32_t>(BioFluidPreset::AqueousWater);
  em.active = true;
  const uint32_t em_id = solver.add_emitter(em);

  // Phase A: emit droplets onto upper ramp for 0.45 s.
  for (int k = 0; k < 45; ++k) solver.step(0.01f);
  solver.set_emitter_active(em_id, false);
  // Let final airborne drops settle onto the upper ramp.
  for (int k = 0; k < 10; ++k) solver.step(0.01f);

  const auto* field = solver.find_surface_field(1u);
  require(field != nullptr, "ramp surface field exists");
  const double vol_after_emit = field->total_volume_m3();
  const double com_y_early = compute_film_com_y(solver.surfaces()[0], *field);
  require(vol_after_emit > 2.0e-7, "emitted droplets must wet ramp surface");

  // Phase B: let gravity rivulets flow downhill for 1.10 s.
  for (int k = 0; k < 110; ++k) solver.step(0.01f);

  const double com_y_late = compute_film_com_y(solver.surfaces()[0], *field);
  const float y_mid = 0.15f + 0.12f * std::sin(52.0f * 3.14159265f / 180.0f);
  const double lower_vol = compute_half_volume(solver.surfaces()[0], *field, y_mid, true);
  const auto st = solver.compute_volume_stats();

  std::printf("  emitted=%.3f mL film=%.3f mL com_y: %.4f -> %.4f m (drop=%.1f mm) lower=%.3f mL err=%.2e\n",
              st.total_injected_volume_m3 * 1e6, st.surface_films_volume_m3 * 1e6,
              com_y_early, com_y_late, (com_y_early - com_y_late) * 1000.0,
              lower_vol * 1e6, st.conservation_error_m3);

  require((com_y_early - com_y_late) > 0.025, "rivulet center of mass must move downhill > 25 mm");
  require(lower_vol > 0.05 * st.surface_films_volume_m3, "lower ramp half must gain wet rivulet volume");
  verify_conservation(st, 1e-4, "test_1_rivulet_conservation");
}

void test_2_overhang_detachment_and_floor_puddle() {
  std::printf("[Test 2] Overhang pendant-drop detachment -> free fall -> floor puddle...\n");
  BioFluidSolverConfig cfg{};
  cfg.floor_y_m = 0.0f;
  cfg.enable_floor = true;
  cfg.enable_overhang_dripping = true;
  cfg.enable_evaporation = false;
  BioFluidSolver solver(cfg);

  const auto overhang = make_horizontal_patch(2u, 10, 0.08f, 0.0f, 0.42f, 0.0f, true);
  solver.add_surface_mesh(overhang);

  // Confirm normals point downward (-Y).
  require(solver.surfaces()[0].normals[60][1] < -0.5f, "overhang center normal must point downward");

  // Deposit 0.45 mL onto overhang underside so local thickness exceeds Tate's-law threshold.
  const bool ok = solver.deposit_surface_film(
      2u, {0.0f, 0.402f, 0.0f}, 0.018f, 4.5e-7f,
      static_cast<uint32_t>(BioFluidPreset::AqueousWater));
  require(ok, "deposit_surface_film succeeded");

  size_t max_airborne = 0u;
  float first_puddle_radius = 0.0f;
  bool captured_initial_puddle = false;

  for (int k = 0; k < 140; ++k) {
    solver.step(0.01f);
    const auto st = solver.compute_volume_stats();
    max_airborne = std::max(max_airborne, st.active_particle_count);
    if (!captured_initial_puddle && !solver.floor_puddles().empty()) {
      first_puddle_radius = solver.floor_puddles()[0].radius_m;
      captured_initial_puddle = true;
    }
  }

  const auto st = solver.compute_volume_stats();
  require(st.total_overhang_drops >= 2u, "at least 2 pendant drops must detach from overhang");
  require(max_airborne >= 1u, "detached drops must travel through free fall");
  require(st.active_puddle_count >= 1u, "fallen drops must create floor puddle(s)");
  require(st.floor_puddles_volume_m3 > 5.0e-8, "floor puddle must accumulate fallen volume");

  float final_max_radius = 0.0f;
  for (const auto& pd : solver.floor_puddles()) {
    final_max_radius = std::max(final_max_radius, pd.radius_m);
  }
  std::printf("  drops=%llu max_airborne=%zu puddles=%zu puddle_vol=%.3f mL r: %.2f -> %.2f mm err=%.2e\n",
              static_cast<unsigned long long>(st.total_overhang_drops), max_airborne,
              st.active_puddle_count, st.floor_puddles_volume_m3 * 1e6,
              first_puddle_radius * 1000.0f, final_max_radius * 1000.0f,
              st.conservation_error_m3);

  require(final_max_radius > first_puddle_radius * 1.15f,
          "floor puddle radius must spread toward equilibrium capillary thickness");
  verify_conservation(st, 1e-4, "test_2_overhang_puddle_conservation");
}

void test_3_carreau_yasuda_non_newtonian_flow() {
  std::printf("[Test 3] Carreau-Yasuda shear-thinning & aqueous vs mucinous rivulet speed...\n");
  // Direct rheological monotonicity check for whole blood & high-mucin mucus vs Newtonian water.
  const auto r_water = bs::physics::make_aqueous_rheology();
  const auto r_blood = bs::physics::make_blood_rheology();
  const auto r_mucus = bs::physics::make_high_mucin_rheology();

  const float w_lo = bs::physics::evaluate_carreau_yasuda_viscosity(r_water, 0.01f);
  const float w_hi = bs::physics::evaluate_carreau_yasuda_viscosity(r_water, 500.0f);
  require(std::fabs(w_lo - w_hi) < 1e-6f, "aqueous water must remain Newtonian");

  const float b_lo = bs::physics::evaluate_carreau_yasuda_viscosity(r_blood, 0.01f);
  const float b_mid = bs::physics::evaluate_carreau_yasuda_viscosity(r_blood, 5.0f);
  const float b_hi = bs::physics::evaluate_carreau_yasuda_viscosity(r_blood, 500.0f);
  require(b_lo > b_mid && b_mid > b_hi, "whole blood must shear-thin monotonically");
  require(b_hi < r_blood.viscosity_zero_pa_s * 0.25f, "whole blood high-shear viscosity approaches mu_inf");

  const float m_lo = bs::physics::evaluate_carreau_yasuda_viscosity(r_mucus, 0.01f);
  const float m_hi = bs::physics::evaluate_carreau_yasuda_viscosity(r_mucus, 500.0f);
  require(m_lo > m_hi * 5.0f, "high-mucin mucus must strongly shear-thin");

  // Side-by-side identical inclined curved ramp comparison.
  BioFluidSolverConfig cfg{};
  cfg.enable_evaporation = false;
  BioFluidSolver s_water(cfg);
  BioFluidSolver s_mucus(cfg);

  const auto ramp = make_curved_inclined_ramp(3u, 12, 20, 0.10f, 0.24f, 52.0f, 0.15f);
  s_water.add_surface_mesh(ramp);
  s_mucus.add_surface_mesh(ramp);

  const size_t top_idx = static_cast<size_t>(18 * 13 + 6);
  const auto top_pt = ramp.positions[top_idx];
  require(s_water.deposit_surface_film(3u, top_pt, 0.016f, 3.0e-7f, r_water.species_id),
          "water deposit");
  require(s_mucus.deposit_surface_film(3u, top_pt, 0.016f, 3.0e-7f, r_mucus.species_id),
          "mucus deposit");

  const double com0 = compute_film_com_y(s_water.surfaces()[0], *s_water.find_surface_field(3u));

  for (int k = 0; k < 90; ++k) {
    s_water.step(0.01f);
    s_mucus.step(0.01f);
  }

  const double drop_water =
      com0 - compute_film_com_y(s_water.surfaces()[0], *s_water.find_surface_field(3u));
  const double drop_mucus =
      com0 - compute_film_com_y(s_mucus.surfaces()[0], *s_mucus.find_surface_field(3u));

  std::printf("  blood mu(0.01/5/500)=%.4f/%.4f/%.4f Pa*s | downhill drop: water=%.2f mm vs mucus=%.2f mm\n",
              b_lo, b_mid, b_hi, drop_water * 1000.0, drop_mucus * 1000.0);

  require(drop_water > 0.030, "aqueous water must drain strongly downhill");
  require(drop_water > drop_mucus * 3.0, "aqueous water must drain >3x faster than high-mucin mucus");
  verify_conservation(s_water.compute_volume_stats(), 1e-4, "test_3_water_conservation");
  verify_conservation(s_mucus.compute_volume_stats(), 1e-4, "test_3_mucus_conservation");
}

void test_4_viscoelastic_spinnbarkeit_filaments() {
  std::printf("[Test 4] Viscoelastic spinnbarkeit filament stretching, necking & snap-off...\n");
  BioFluidSolverConfig cfg{};
  cfg.floor_y_m = 0.0f;
  cfg.enable_evaporation = false;
  cfg.enable_filaments = true;

  // Scenario A: High-mucin viscoelastic fluid forms necking bridge that snaps cleanly past L_max.
  BioFluidSolver s_mucus(cfg);
  s_mucus.add_surface_mesh(make_horizontal_patch(4u, 8, 0.08f, 0.0f, 0.30f, 0.0f, false));
  require(s_mucus.deposit_surface_film(
              4u, {0.0f, 0.30f, 0.0f}, 0.018f, 3.2e-7f,
              static_cast<uint32_t>(BioFluidPreset::HighMucinSalivaMucus)),
          "deposit mucus on surface");

  BioFluidContactProbe probe{};
  probe.position = {0.0f, 0.304f, 0.0f};
  probe.radius_m = 0.008f;
  probe.wettability_01 = 0.78f;
  const uint32_t pid = s_mucus.add_contact_probe(probe);

  // Touch surface for 0.12 s so probe picks up viscoelastic fluid.
  for (int k = 0; k < 12; ++k) s_mucus.step(0.01f);
  const auto* pr_ptr = s_mucus.find_contact_probe(pid);
  require(pr_ptr != nullptr && pr_ptr->carried_volume_m3 > 1e-9f, "probe picked up mucinous fluid");

  // Pull probe steadily upward past L_max = 0.14 m.
  float r_mid_early = 0.0f;
  float r_mid_late = 0.0f;
  float max_observed_len = 0.0f;
  bool verified_waist_profile = false;
  bool saw_active_filament = false;

  for (int k = 1; k <= 140; ++k) {
    const float y = 0.304f + static_cast<float>(k) * 0.0015f;  // up to +0.21 m separation
    s_mucus.set_contact_probe_pose(pid, {0.0f, y, 0.0f});
    s_mucus.step(0.01f);

    if (!s_mucus.filaments().empty()) {
      saw_active_filament = true;
      const auto& f = s_mucus.filaments()[0];
      max_observed_len = std::max(max_observed_len, f.current_length_m);
      if (r_mid_early == 0.0f && f.current_length_m >= 0.020f) {
        r_mid_early = f.mid_radius_m;
      }
      if (f.current_length_m >= 0.080f) {
        r_mid_late = f.mid_radius_m;
        if (f.node_radii_m.size() >= 5u &&
            f.node_radii_m[f.node_radii_m.size() / 2u] < f.node_radii_m[0]) {
          verified_waist_profile = true;
        }
      }
    }
  }

  const auto st_m = s_mucus.compute_volume_stats();
  std::printf("  mucus: spawned=%llu snapped=%llu max_len=%.1f mm r_mid: %.3f -> %.3f mm err=%.2e\n",
              static_cast<unsigned long long>(st_m.total_filaments_spawned),
              static_cast<unsigned long long>(st_m.total_filaments_snapped),
              max_observed_len * 1000.0f, r_mid_early * 1000.0f, r_mid_late * 1000.0f,
              st_m.conservation_error_m3);

  require(saw_active_filament && st_m.total_filaments_spawned >= 1u,
          "mucinous separation must spawn viscoelastic filament");
  require(r_mid_early > 0.0f && r_mid_late > 0.0f && r_mid_late < r_mid_early * 0.85f,
          "filament waist radius r_mid must thin during stretch");
  require(verified_waist_profile, "filament must exhibit flared ends and narrower waist");
  require(st_m.active_filament_count == 0u && st_m.total_filaments_snapped >= 1u,
          "filament must snap cleanly past L_max");
  verify_conservation(st_m, 1e-4, "test_4_mucus_filament_conservation");

  // Scenario B: Pure aqueous water (tau_E == 0) must NOT form long stable filaments.
  BioFluidSolver s_water(cfg);
  s_water.add_surface_mesh(make_horizontal_patch(5u, 8, 0.08f, 0.0f, 0.30f, 0.0f, false));
  require(s_water.deposit_surface_film(
              5u, {0.0f, 0.30f, 0.0f}, 0.018f, 3.2e-7f,
              static_cast<uint32_t>(BioFluidPreset::AqueousWater)),
          "deposit water on surface");
  const uint32_t pid_w = s_water.add_contact_probe(probe);
  for (int k = 0; k < 12; ++k) s_water.step(0.01f);
  for (int k = 1; k <= 50; ++k) {
    s_water.set_contact_probe_pose(pid_w, {0.0f, 0.304f + static_cast<float>(k) * 0.002f, 0.0f});
    s_water.step(0.01f);
  }
  const auto st_w = s_water.compute_volume_stats();
  require(st_w.total_filaments_spawned == 0u && st_w.active_filament_count == 0u,
          "pure water (tau_E=0) must not form viscoelastic filaments");
}

void test_5_bidirectional_contact_transfer() {
  std::printf("[Test 5] Bidirectional contact transfer: Wet Surface A -> Probe -> Dry Surface B...\n");
  BioFluidSolverConfig cfg{};
  cfg.floor_y_m = 0.0f;
  cfg.enable_evaporation = false;
  BioFluidSolver solver(cfg);

  solver.add_surface_mesh(make_horizontal_patch(10u, 8, 0.08f, 0.00f, 0.30f, 0.0f, false));
  solver.add_surface_mesh(make_horizontal_patch(20u, 8, 0.08f, 0.25f, 0.30f, 0.0f, false));

  const float initial_vol = 3.0e-7f;
  require(solver.deposit_surface_film(
              10u, {0.00f, 0.30f, 0.0f}, 0.018f, initial_vol,
              static_cast<uint32_t>(BioFluidPreset::LowMucinSecretion)),
          "wet surface A");

  const auto* field_a = solver.find_surface_field(10u);
  const auto* field_b = solver.find_surface_field(20u);
  require(field_a != nullptr && field_b != nullptr, "surface A and B fields exist");
  require(field_b->total_volume_m3() == 0.0, "surface B starts completely dry");

  BioFluidContactProbe probe{};
  probe.position = {0.00f, 0.304f, 0.0f};
  probe.radius_m = 0.008f;
  probe.wettability_01 = 0.80f;
  const uint32_t pid = solver.add_contact_probe(probe);

  // 1. Contact wet surface A -> dry probe picks up fluid.
  for (int k = 0; k < 18; ++k) solver.step(0.01f);
  const float probe_vol_after_a = solver.find_contact_probe(pid)->carried_volume_m3;
  const double surf_a_after_pickup = field_a->total_volume_m3();
  require(probe_vol_after_a > 1.5e-8f, "probe must pick up fluid from wet surface A");
  require(surf_a_after_pickup < static_cast<double>(initial_vol) * 0.96,
          "surface A volume must decrease after probe pickup");

  // 2. Lift and translate wet probe cleanly to dry surface B (far past L_max so any bridge snaps).
  for (int k = 1; k <= 30; ++k) {
    const float t = static_cast<float>(k) / 30.0f;
    const float x = 0.25f * t;
    const float y = 0.304f + 0.09f * std::sin(3.14159265f * t);
    solver.set_contact_probe_pose(pid, {x, y, 0.0f});
    solver.step(0.01f);
  }

  const float probe_vol_before_b = solver.find_contact_probe(pid)->carried_volume_m3;
  require(probe_vol_before_b > 1.0e-8f, "probe still carries fluid arriving at surface B");

  // 3. Touch dry surface B -> probe deposits real wet film patch onto surface B.
  solver.set_contact_probe_pose(pid, {0.25f, 0.304f, 0.0f});
  for (int k = 0; k < 22; ++k) solver.step(0.01f);

  const float probe_vol_after_b = solver.find_contact_probe(pid)->carried_volume_m3;
  const double surf_b_vol = field_b->total_volume_m3();
  const float surf_b_max_h = field_b->max_thickness_m();
  const auto st = solver.compute_volume_stats();

  std::printf("  surfA=%.4f mL probe(afterA/beforeB/afterB)=%.4f/%.4f/%.4f mL surfB=%.4f mL (h_max=%.3f mm) err=%.2e\n",
              field_a->total_volume_m3() * 1e6,
              probe_vol_after_a * 1e6, probe_vol_before_b * 1e6, probe_vol_after_b * 1e6,
              surf_b_vol * 1e6, surf_b_max_h * 1000.0f, st.conservation_error_m3);

  require(surf_b_vol > 5.0e-9, "surface B must gain wet film volume from probe");
  require(surf_b_max_h > 1.0e-5f, "surface B must exhibit positive film thickness");
  require(probe_vol_after_b < probe_vol_before_b, "probe carried volume must drop during deposition");
  verify_conservation(st, 1e-4, "test_5_contact_transfer_conservation");
}

void test_6_render_mesh_extraction() {
  std::printf("[Test 6] 3D render geometry extraction (droplets, puddles, filaments, rivulet beads)...\n");
  BioFluidSolverConfig cfg{};
  cfg.floor_y_m = 0.0f;
  cfg.rivulet_bead_threshold_m = 0.00018f;
  BioFluidSolver solver(cfg);

  // Surface with thick rivulet film + contact probe pulling a viscoelastic filament.
  solver.add_surface_mesh(make_horizontal_patch(6u, 8, 0.08f, 0.0f, 0.30f, 0.0f, false));
  require(solver.deposit_surface_film(
              6u, {0.0f, 0.30f, 0.0f}, 0.024f, 4.0e-7f,
              static_cast<uint32_t>(BioFluidPreset::HighMucinSalivaMucus)),
          "deposit thick film for beads + filament");

  BioFluidContactProbe probe{};
  probe.position = {0.0f, 0.304f, 0.0f};
  probe.radius_m = 0.008f;
  const uint32_t pid = solver.add_contact_probe(probe);
  for (int k = 0; k < 10; ++k) solver.step(0.01f);

  // Pull probe to 5 cm above surface so an active stretched filament spans surface <-> probe.
  for (int k = 1; k <= 25; ++k) {
    solver.set_contact_probe_pose(pid, {0.0f, 0.304f + static_cast<float>(k) * 0.002f, 0.0f});
    solver.step(0.01f);
  }

  // Drop one particle directly onto floor so a floor puddle forms, and keep 3 airborne droplets.
  solver.add_particle({0.10f, 0.004f, 0.0f}, {0.0f, -0.5f, 0.0f}, 8.0e-8f,
                      static_cast<uint32_t>(BioFluidPreset::AqueousWater));
  solver.step(0.05f);
  solver.add_particle({-0.08f, 0.25f, 0.0f}, {0.0f, -0.8f, 0.0f}, 5.0e-8f,
                      static_cast<uint32_t>(BioFluidPreset::WholeBlood));
  solver.add_particle({-0.06f, 0.22f, 0.01f}, {0.05f, -0.9f, 0.0f}, 4.5e-8f,
                      static_cast<uint32_t>(BioFluidPreset::AqueousWater));

  const BioFluidRenderMesh mesh = solver.extract_fluid_geometry();
  const size_t nv = mesh.positions.size();
  const size_t ni = mesh.indices.size();

  std::printf("  extracted: verts=%zu tris=%zu (drops=%u puddles=%u filaments=%u beads=%u)\n",
              nv, ni / 3u, mesh.droplet_meshes, mesh.puddle_meshes,
              mesh.filament_meshes, mesh.rivulet_bead_meshes);

  require(mesh.droplet_meshes >= 2u, "must extract active droplets");
  require(mesh.puddle_meshes >= 1u, "must extract floor puddle");
  require(mesh.filament_meshes >= 1u, "must extract viscoelastic filament");
  require(mesh.rivulet_bead_meshes >= 1u, "must extract thick rivulet beads");
  require(nv > 0u && ni > 0u && (ni % 3u) == 0u, "non-empty valid triangle index buffer");
  require(mesh.normals.size() == nv && mesh.uvs.size() == nv &&
              mesh.vertex_species_id.size() == nv && mesh.vertex_thickness_m.size() == nv &&
              mesh.vertex_element_kind.size() == nv,
          "all per-vertex attribute arrays match positions.size()");

  for (size_t i = 0u; i < nv; ++i) {
    const auto& p = mesh.positions[i];
    const auto& n = mesh.normals[i];
    const auto& uv = mesh.uvs[i];
    require(std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]), "finite position");
    require(std::isfinite(n[0]) && std::isfinite(n[1]) && std::isfinite(n[2]), "finite normal");
    require(std::isfinite(uv[0]) && std::isfinite(uv[1]), "finite UV");
    require(std::isfinite(mesh.vertex_thickness_m[i]) && mesh.vertex_thickness_m[i] >= 0.0f,
            "finite non-negative thickness");
    const float nlen = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    require(nlen >= 0.98f && nlen <= 1.02f, "unit-length vertex normal");
  }

  double total_area = 0.0;
  for (size_t t = 0u; t < ni; t += 3u) {
    const uint32_t i0 = mesh.indices[t + 0u];
    const uint32_t i1 = mesh.indices[t + 1u];
    const uint32_t i2 = mesh.indices[t + 2u];
    require(i0 < nv && i1 < nv && i2 < nv, "triangle indices in bounds");
    const auto& a = mesh.positions[i0];
    const auto& b = mesh.positions[i1];
    const auto& c = mesh.positions[i2];
    const double ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2];
    const double vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
    const double cx = uy * vz - uz * vy;
    const double cy = uz * vx - ux * vz;
    const double cz = ux * vy - uy * vx;
    total_area += 0.5 * std::sqrt(cx * cx + cy * cy + cz * cz);
  }
  require(total_area > 1e-5, "extracted fluid geometry must have positive surface area");
}

struct ParitySummary {
  BioFluidVolumeStats stats{};
  double ramp_com_y = 0.0;
  size_t mesh_verts = 0u;
  size_t mesh_indices = 0u;
};

ParitySummary run_coupled_benchmark(uint32_t thread_count) {
  BioFluidSolverConfig cfg{};
  cfg.floor_y_m = 0.0f;
  cfg.enable_evaporation = false;
  BioFluidSolver solver(cfg);
  solver.set_thread_count(thread_count);

  const auto ramp = make_curved_inclined_ramp(100u, 14, 20, 0.12f, 0.24f, 50.0f, 0.16f);
  const auto overhang = make_horizontal_patch(200u, 8, 0.08f, 0.16f, 0.40f, 0.0f, true);
  solver.add_surface_mesh(ramp);
  solver.add_surface_mesh(overhang);

  const size_t top_idx = static_cast<size_t>(18 * 15 + 7);
  const auto top_pt = ramp.positions[top_idx];
  BioFluidEmitter em{};
  em.position = {top_pt[0], top_pt[1] + 0.016f, top_pt[2]};
  em.direction = {0.0f, -1.0f, 0.0f};
  em.radius_m = 0.005f;
  em.flow_rate_ml_s = 2.2f;
  em.initial_speed_m_s = 0.10f;
  em.species_id = static_cast<uint32_t>(BioFluidPreset::WholeBlood);
  solver.add_emitter(em);

  // Dense airborne PBF cluster to exercise spatial hash + PBF + XSPH in parallel.
  for (int ix = 0; ix < 6; ++ix) {
    for (int iy = 0; iy < 5; ++iy) {
      for (int iz = 0; iz < 5; ++iz) {
        solver.add_particle(
            {-0.15f + static_cast<float>(ix) * 0.0046f,
             0.35f + static_cast<float>(iy) * 0.0046f,
             -0.01f + static_cast<float>(iz) * 0.0046f},
            {0.02f, -0.05f, 0.0f}, 4.5e-8f,
            static_cast<uint32_t>(BioFluidPreset::AqueousWater));
      }
    }
  }

  solver.deposit_surface_film(
      200u, {0.16f, 0.385f, 0.0f}, 0.018f, 3.8e-7f,
      static_cast<uint32_t>(BioFluidPreset::HighMucinSalivaMucus));

  BioFluidContactProbe probe{};
  probe.position = {0.16f, 0.384f, 0.0f};
  probe.radius_m = 0.008f;
  const uint32_t pid = solver.add_contact_probe(probe);

  for (int k = 0; k < 55; ++k) {
    if (k > 10) {
      solver.set_contact_probe_pose(
          pid, {0.16f, 0.384f - static_cast<float>(k - 10) * 0.0014f, 0.0f});
    }
    solver.step(0.01f);
  }

  // Validate finiteness of all solver state.
  for (const auto& p : solver.particles()) {
    require(std::isfinite(p.position[0]) && std::isfinite(p.position[1]) && std::isfinite(p.position[2]),
            "finite particle pos");
    require(std::isfinite(p.velocity[0]) && std::isfinite(p.velocity[1]) && std::isfinite(p.velocity[2]),
            "finite particle vel");
  }
  for (const auto& sf : solver.surface_fields()) {
    for (float h : sf.thickness_m) require(std::isfinite(h) && h >= 0.0f, "finite film thickness");
  }
  for (const auto& pd : solver.floor_puddles()) {
    require(std::isfinite(pd.radius_m) && std::isfinite(pd.height_m) && pd.volume_m3 >= 0.0f,
            "finite puddle");
  }

  const auto mesh = solver.extract_fluid_geometry();
  ParitySummary out{};
  out.stats = solver.compute_volume_stats();
  out.ramp_com_y = compute_film_com_y(solver.surfaces()[0], *solver.find_surface_field(100u));
  out.mesh_verts = mesh.positions.size();
  out.mesh_indices = mesh.indices.size();
  verify_conservation(out.stats, 1e-4, "test_7_parity_conservation");
  return out;
}

void test_7_multithreaded_parity_and_stability() {
  std::printf("[Test 7] Multi-threaded parity (1 thread vs default %zu threads)...\n",
              bs::default_num_threads());
  const ParitySummary s1 = run_coupled_benchmark(1u);
  const ParitySummary smt = run_coupled_benchmark(0u);

  std::printf("  1T: particles=%zu puddles=%zu fils=%zu drops=%llu film=%.4f mL mesh=%zu verts\n",
              s1.stats.active_particle_count, s1.stats.active_puddle_count,
              s1.stats.active_filament_count,
              static_cast<unsigned long long>(s1.stats.total_overhang_drops),
              s1.stats.surface_films_volume_m3 * 1e6, s1.mesh_verts);
  std::printf("  MT: particles=%zu puddles=%zu fils=%zu drops=%llu film=%.4f mL mesh=%zu verts\n",
              smt.stats.active_particle_count, smt.stats.active_puddle_count,
              smt.stats.active_filament_count,
              static_cast<unsigned long long>(smt.stats.total_overhang_drops),
              smt.stats.surface_films_volume_m3 * 1e6, smt.mesh_verts);

  require(s1.stats.active_particle_count == smt.stats.active_particle_count,
          "active particle count parity");
  require(s1.stats.active_puddle_count == smt.stats.active_puddle_count,
          "active puddle count parity");
  require(s1.stats.active_filament_count == smt.stats.active_filament_count,
          "active filament count parity");
  require(s1.stats.total_overhang_drops == smt.stats.total_overhang_drops,
          "overhang drop count parity");
  require(s1.mesh_verts == smt.mesh_verts && s1.mesh_indices == smt.mesh_indices,
          "extracted render mesh vertex/index count parity");
  require(std::fabs(s1.stats.surface_films_volume_m3 - smt.stats.surface_films_volume_m3) <= 1e-11,
          "surface film volume parity");
  require(std::fabs(s1.stats.floor_puddles_volume_m3 - smt.stats.floor_puddles_volume_m3) <= 1e-11,
          "floor puddle volume parity");
  require(std::fabs(s1.ramp_com_y - smt.ramp_com_y) <= 1e-6,
          "rivulet center-of-mass parity");
}

}  // namespace

int main() {
  std::printf("=== Body Simulator Unit Test: Biofluid PBF / Thin-Film / Filament / Contact Solver ===\n");
  test_1_emission_wetting_and_rivulet_flow();
  test_2_overhang_detachment_and_floor_puddle();
  test_3_carreau_yasuda_non_newtonian_flow();
  test_4_viscoelastic_spinnbarkeit_filaments();
  test_5_bidirectional_contact_transfer();
  test_6_render_mesh_extraction();
  test_7_multithreaded_parity_and_stability();
  std::printf("[PASS] All 7 biofluid PBF / thin-film / dripping / filament / contact tests passed!\n");
  return 0;
}
