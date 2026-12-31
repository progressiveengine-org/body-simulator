// SPDX-License-Identifier: AGPL-3.0-only
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

#include "anatomy/biofluid_cavity_system.h"
#include "anatomy/extremity_system.h"
#include "anatomy/hip_crease_deform.h"
#include "anatomy/skeleton_mesh.h"
#include "anatomy/skeleton_rig.h"
#include "anatomy/skeleton_ssm.h"
#include "anatomy/skin_system.h"
#include "core/biofluid_catalog.h"
#include "core/human_genotype.h"
#include "core/parallel_for.h"
#include "physics/biofluid_pbf_solver.h"
#include "physics/foot_grounding_solver.h"
#include "physics/spine_and_contact_solver.h"
#include "physics/urinary_flow_physics.h"

namespace {

using bs::physics::BallisticTargetTelemetry;
using bs::physics::BioFluidMeshElementKind;
using bs::physics::BioFluidRenderMesh;
using bs::physics::BioFluidSurfaceMesh;
using bs::physics::JetFlowRegime;
using bs::physics::PerinealPostureFsiBridgeState;
using bs::physics::SeatRimContactMode;
using bs::physics::SeatRimContactState;
using bs::physics::SurfaceWetnessField;
using bs::physics::UrinaryFlowEngine;
using bs::physics::UrinaryJetNode;
using bs::physics::UrinaryPostureControl;
using bs::physics::UrinaryPostureKind;
using bs::physics::UrinaryPostureSolution;
using bs::physics::UrodynamicConfig;
using bs::physics::UrodynamicStepState;
using bs::physics::UroflowBenchmarkReport;
using bs::physics::VoidingPosture;

void require(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] urinary_flow_physics_test: %s\n", msg);
    std::exit(1);
  }
}

/// Builds a curved anatomical skin patch adjacent to the meatus for Coanda attachment tests.
BioFluidSurfaceMesh make_adjacent_perineal_skin_patch(
    uint32_t surface_id,
    const std::array<float, 3>& top_center_m,
    int nx,
    int ny,
    float width_m,
    float height_m) {
  BioFluidSurfaceMesh m{};
  m.surface_id = surface_id;
  m.wettability_01 = 0.78f;
  m.porosity_01 = 0.0f;

  constexpr float kPi = 3.14159265358979323846f;
  m.positions.reserve(static_cast<size_t>((nx + 1) * (ny + 1)));
  for (int j = 0; j <= ny; ++j) {
    const float v = static_cast<float>(j) / static_cast<float>(ny);  // 0=top, 1=bottom
    const float y = top_center_m[1] - v * height_m;
    for (int i = 0; i <= nx; ++i) {
      const float u = static_cast<float>(i) / static_cast<float>(nx) - 0.5f;
      const float x = top_center_m[0] + u * width_m;
      // Gently sloping medial thigh / perineal contour descending behind and below meatus.
      const float bulge = 0.008f * std::cos(u * kPi);
      const float z = top_center_m[2] - 0.018f * v + bulge;
      m.positions.push_back({x, y, z});
    }
  }
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      const uint32_t a = static_cast<uint32_t>(j * (nx + 1) + i);
      const uint32_t b = a + 1u;
      const uint32_t c = static_cast<uint32_t>((j + 1) * (nx + 1) + i);
      const uint32_t d = c + 1u;
      // Outward normal faces anteriorly (+Z) and slightly upward.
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

void verify_render_mesh_integrity(const BioFluidRenderMesh& mesh, const char* tag) {
  require(!mesh.positions.empty(), tag);
  require(!mesh.indices.empty(), tag);
  require((mesh.indices.size() % 3u) == 0u, tag);
  require(mesh.normals.size() == mesh.positions.size(), tag);
  require(mesh.uvs.size() == mesh.positions.size(), tag);
  require(mesh.vertex_species_id.size() == mesh.positions.size(), tag);
  require(mesh.vertex_thickness_m.size() == mesh.positions.size(), tag);
  require(mesh.vertex_element_kind.size() == mesh.positions.size(), tag);

  for (size_t i = 0u; i < mesh.positions.size(); ++i) {
    const auto& p = mesh.positions[i];
    const auto& n = mesh.normals[i];
    const auto& uv = mesh.uvs[i];
    require(std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]),
            "non-finite render mesh position");
    require(std::isfinite(n[0]) && std::isfinite(n[1]) && std::isfinite(n[2]),
            "non-finite render mesh normal");
    require(std::isfinite(uv[0]) && std::isfinite(uv[1]), "non-finite render mesh UV");
    require(std::isfinite(mesh.vertex_thickness_m[i]) && mesh.vertex_thickness_m[i] >= 0.0f,
            "invalid render mesh thickness");
    const float nl = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    require(std::fabs(nl - 1.0f) < 1e-3f, "render mesh normal is not unit length");
  }

  for (uint32_t idx : mesh.indices) {
    require(idx < mesh.positions.size(), "render mesh index out of range");
  }
}

void verify_coherent_jet_watertight(const BioFluidRenderMesh& mesh) {
  // Check directed half-edges exclusively across Filament (coherent braided jet) triangles.
  std::unordered_map<uint64_t, int> edge_counts;
  size_t jet_tris = 0u;
  const size_t nt = mesh.indices.size() / 3u;
  for (size_t t = 0u; t < nt; ++t) {
    const uint32_t i0 = mesh.indices[t * 3u + 0u];
    const uint32_t i1 = mesh.indices[t * 3u + 1u];
    const uint32_t i2 = mesh.indices[t * 3u + 2u];
    if (mesh.vertex_element_kind[i0] != static_cast<uint8_t>(BioFluidMeshElementKind::Filament)) {
      continue;
    }
    ++jet_tris;
    require(i0 != i1 && i1 != i2 && i2 != i0, "degenerate vertex indices in coherent jet");
    const auto add_edge = [&](uint32_t u, uint32_t v) {
      const uint64_t k = (static_cast<uint64_t>(u) << 32u) | static_cast<uint64_t>(v);
      edge_counts[k] += 1;
    };
    add_edge(i0, i1);
    add_edge(i1, i2);
    add_edge(i2, i0);
  }
  require(jet_tris >= 64u, "expected substantial coherent jet triangle count");
  for (const auto& kv : edge_counts) {
    require(kv.second == 1, "non-manifold duplicate directed edge in coherent jet");
    const uint32_t u = static_cast<uint32_t>(kv.first >> 32u);
    const uint32_t v = static_cast<uint32_t>(kv.first & 0xFFFFFFFFu);
    const uint64_t rev = (static_cast<uint64_t>(v) << 32u) | static_cast<uint64_t>(u);
    auto it = edge_counts.find(rev);
    require(it != edge_counts.end() && it->second == 1,
            "open boundary or flipped winding in coherent jet mesh");
  }
}

void test_healthy_female_uroflowmetry_and_conservation() {
  UrodynamicConfig cfg = bs::physics::make_healthy_female_urodynamic_config(
      28.0f, 350.0f, VoidingPosture::Standing);
  UrinaryFlowEngine engine(cfg);

  // Verify adult age clamping invariant (strictly 18..95y).
  UrodynamicConfig clamp_lo = cfg;
  clamp_lo.age_years = 7.0f;
  UrinaryFlowEngine eng_lo(clamp_lo);
  require(eng_lo.config().age_years == 18.0f, "age below 18 must clamp to 18");
  UrodynamicConfig clamp_hi = cfg;
  clamp_hi.age_years = 130.0f;
  UrinaryFlowEngine eng_hi(clamp_hi);
  require(eng_hi.config().age_years == 95.0f, "age above 95 must clamp to 95");

  // Verify osmolarity coupling via biofluid_catalog (dilute vs concentrated amber urine).
  engine.set_urine_osmolarity(120.0f);
  const bs::BioFluidMaterialProps dilute_mat = engine.urine_material();
  engine.set_urine_osmolarity(1120.0f);
  const bs::BioFluidMaterialProps conc_mat = engine.urine_material();
  require(conc_mat.density_kg_m3 > dilute_mat.density_kg_m3 + 15.0f,
          "high osmolarity urine must have higher density");
  require(conc_mat.zero_shear_viscosity_pa_s > dilute_mat.zero_shear_viscosity_pa_s + 0.00015f,
          "high osmolarity urine must have higher viscosity");
  require(conc_mat.base_tint_rgb[2] < dilute_mat.base_tint_rgb[2] - 0.50f,
          "high osmolarity urine must absorb blue strongly (amber Beer-Lambert tint)");

  // Restore baseline osmolarity and execute full 350 mL female uroflowmetry benchmark.
  engine.set_urine_osmolarity(560.0f);
  const UroflowBenchmarkReport rep = engine.run_uroflowmetry_benchmark(0.02f, 90.0f, 1.5f);

  std::printf(
      "[TEST 1] Healthy Female (350 mL): Q_max=%.2f mL/s, Q_avg=%.2f mL/s, T_qmax=%.2f s, "
      "T_void=%.2f s, Voided=%.2f mL, PVR=%.2f mL, BOOI=%.1f cmH2O, "
      "Puddle=%.2f mL, Err=%.6f mL, Wall=%.2f ms\n",
      rep.q_max_ml_s, rep.q_avg_ml_s, rep.time_to_qmax_s, rep.voiding_time_s,
      rep.total_voided_ml, rep.post_void_residual_ml, rep.booi_cmh2o,
      rep.puddle_volume_ml, rep.volume_conservation_error_ml, rep.wall_time_ms);

  require(rep.completed, "healthy female benchmark did not complete");
  require(rep.q_max_ml_s >= 20.0f && rep.q_max_ml_s <= 35.0f,
          "female Q_max outside clinical ICS range [20, 35] mL/s");
  require(rep.q_avg_ml_s >= 12.0f && rep.q_avg_ml_s <= 22.0f,
          "female Q_avg outside clinical ICS range [12, 22] mL/s");
  require(rep.voiding_time_s >= 12.0f && rep.voiding_time_s <= 30.0f,
          "female voiding time outside [12, 30] s");
  require(rep.post_void_residual_ml < 15.0f, "female PVR must be < 15 mL");
  require(rep.time_to_qmax_s >= 1.5f && rep.time_to_qmax_s <= 0.65f * rep.voiding_time_s,
          "female flow curve must exhibit classic ICS bell shape");
  require(rep.booi_cmh2o < 20.0f, "healthy female BOOI must be unobstructed (< 20)");

  // Verify strict mass conservation across all compartments.
  const double total_parts = static_cast<double>(rep.post_void_residual_ml) +
                             static_cast<double>(rep.puddle_volume_ml) +
                             static_cast<double>(rep.coanda_skin_volume_ml) +
                             static_cast<double>(rep.in_flight_volume_ml);
  const double direct_err = std::fabs(350.0 - total_parts);
  require(direct_err < 0.05, "female mass conservation |initial - sum(compartments)| >= 0.05 mL");
  require(rep.volume_conservation_error_ml < 1e-3,
          "female volume_conservation_error_ml must be < 1e-3 mL");

  // Verify BioFluid_BladderUrine cavity sync after voiding.
  bs::anatomy::CavityFluidSpec cspec{};
  cspec.bladder_fill_01 = 0.70f;
  engine.sync_bladder_cavity_spec(cspec);
  require(cspec.bladder_fill_01 < 0.05f, "synced bladder cavity fill must reflect drained state");
  require(std::fabs(cspec.urine_osmolarity_mosm_kg - 560.0f) < 1e-3f,
          "synced bladder cavity osmolarity mismatch");
}

void test_healthy_male_vs_elderly_bph_obstruction() {
  const UrodynamicConfig cfg_healthy =
      bs::physics::make_healthy_male_urodynamic_config(30.0f, 350.0f, VoidingPosture::Standing);
  const UrodynamicConfig cfg_bph = bs::physics::make_bph_elderly_male_urodynamic_config(
      75.0f, 0.72f, 350.0f, VoidingPosture::Standing);

  const UroflowBenchmarkReport rep_h = bs::physics::run_uroflowmetry_benchmark(cfg_healthy, 0.02f, 100.0f, 1.5f);
  const UroflowBenchmarkReport rep_b = bs::physics::run_uroflowmetry_benchmark(cfg_bph, 0.02f, 140.0f, 1.5f);

  std::printf(
      "[TEST 2] Healthy Male (30y, obs=0.00): Q_max=%.2f mL/s, Q_avg=%.2f mL/s, T_void=%.2f s, "
      "PVR=%.2f mL, BOOI=%.1f cmH2O, Err=%.6f mL\n",
      rep_h.q_max_ml_s, rep_h.q_avg_ml_s, rep_h.voiding_time_s,
      rep_h.post_void_residual_ml, rep_h.booi_cmh2o, rep_h.volume_conservation_error_ml);
  std::printf(
      "[TEST 2] Elderly BPH  (75y, obs=0.72): Q_max=%.2f mL/s, Q_avg=%.2f mL/s, T_void=%.2f s, "
      "PVR=%.2f mL, BOOI=%.1f cmH2O, Err=%.6f mL\n",
      rep_b.q_max_ml_s, rep_b.q_avg_ml_s, rep_b.voiding_time_s,
      rep_b.post_void_residual_ml, rep_b.booi_cmh2o, rep_b.volume_conservation_error_ml);

  require(rep_h.completed && rep_b.completed, "male comparison benchmarks did not complete");
  require(rep_h.q_max_ml_s >= 17.0f && rep_h.q_max_ml_s <= 28.0f,
          "healthy male Q_max outside [17, 28] mL/s");
  require(rep_h.post_void_residual_ml < 15.0f, "healthy male PVR must be < 15 mL");
  require(rep_h.booi_cmh2o < 20.0f, "healthy male BOOI must be unobstructed (< 20)");

  require(rep_b.q_max_ml_s >= 5.0f && rep_b.q_max_ml_s <= 12.0f,
          "obstructed elderly male Q_max outside [5, 12] mL/s");
  require(rep_b.voiding_time_s > 40.0f, "obstructed elderly male voiding time must be > 40 s");
  require(rep_b.voiding_time_s > 1.8f * rep_h.voiding_time_s,
          "obstructed voiding time must exceed 1.8x healthy male voiding time");
  require(rep_b.post_void_residual_ml > rep_h.post_void_residual_ml + 25.0f,
          "obstructed elderly male must show elevated PVR");
  require(rep_b.booi_cmh2o > 35.0f, "obstructed elderly male BOOI must indicate obstruction");
  require(rep_h.volume_conservation_error_ml < 1e-3, "healthy male conservation error >= 1e-3 mL");
  require(rep_b.volume_conservation_error_ml < 1e-3, "BPH male conservation error >= 1e-3 mL");

  // Verify abdominal Valsalva straining increases Q_max.
  UrodynamicConfig cfg_valsalva = cfg_bph;
  cfg_valsalva.abdominal_valsalva_cmh2o = 22.0f;
  const UroflowBenchmarkReport rep_v = bs::physics::run_uroflowmetry_benchmark(cfg_valsalva, 0.02f, 120.0f, 1.5f);
  require(rep_v.q_max_ml_s > rep_b.q_max_ml_s + 1.5f,
          "abdominal Valsalva assist must increase Q_max");
}

void test_rayleigh_plateau_breakup_and_axis_switching() {
  UrodynamicConfig cfg =
      bs::physics::make_healthy_male_urodynamic_config(28.0f, 350.0f, VoidingPosture::Standing);
  cfg.meatus_position_m = {0.0f, 0.90f, 0.10f};
  cfg.meatus_direction = {0.0f, -0.42f, 0.908f};
  cfg.meatus_aspect_ratio = 2.0f;  // Distinct elliptical meatus slit for strong capillary braid
  cfg.floor_y_m = 0.0f;

  UrinaryFlowEngine engine(cfg);
  engine.start_voiding();

  float prev_q = 0.0f;
  float prev_we = 0.0f;
  float prev_lb = 0.0f;
  int monotonic_samples = 0;
  bool verified_peak_braid = false;
  int axis_flip_count = 0;
  float max_area_rel_err = 0.0f;

  for (int step_i = 0; step_i < 1500; ++step_i) {
    const UrodynamicStepState st = engine.step(0.02f);

    // Check monotonicity of breakup length with Q and We on rising ramp.
    if (st.time_s < 5.0f && st.flow_rate_ml_s > prev_q + 0.8f && st.flow_rate_ml_s > 2.0f) {
      if (monotonic_samples > 0) {
        require(st.weber_number > prev_we, "Weber number must increase monotonically with Q");
        require(st.breakup_length_m > prev_lb,
                "Rayleigh-Plateau breakup length must increase monotonically with Q and We");
      }
      prev_q = st.flow_rate_ml_s;
      prev_we = st.weber_number;
      prev_lb = st.breakup_length_m;
      ++monotonic_samples;
    }

    // Inspect peak coherent braided jet polyline once near Q_max.
    if (!verified_peak_braid && st.flow_rate_ml_s > 18.0f && st.weber_number > 40.0f) {
      const auto& nodes = engine.jet_nodes();
      require(nodes.size() >= 12u, "expected multi-node coherent jet polyline at peak flow");
      require(st.reynolds_number > 2500.0f, "peak flow Reynolds number too low");
      require(st.ohnesorge_number > 0.0005f && st.ohnesorge_number < 0.02f,
              "Ohnesorge number out of aqueous physiological range");
      require(st.froude_number > 2.0f, "Froude number too low at peak flow");
      require(st.axis_switch_wavelength_m > 0.015f && st.axis_switch_wavelength_m < 0.16f,
              "Bohr-Rayleigh axis-switching wavelength out of physical range");
      require(st.jet_reached_breakup, "high-elevation standing stream should reach Rayleigh-Plateau breakup");

      // Continuity thinning: equivalent radius must decrease as gravity accelerates stream.
      require(nodes.back().eq_radius_m < nodes.front().eq_radius_m,
              "continuity thinning failed along falling jet");

      // Axis-switching: track sign flips of (semi_axis_a - semi_axis_b) & exact area conservation.
      int prev_sign = 0;
      for (const UrinaryJetNode& nd : nodes) {
        const float area_prod = nd.semi_axis_a_m * nd.semi_axis_b_m;
        const float area_ref = nd.eq_radius_m * nd.eq_radius_m;
        const float rel_err = std::fabs(area_prod - area_ref) / std::max(1e-10f, area_ref);
        if (nd.breakup_progress_01 < 0.60f) {
          max_area_rel_err = std::max(max_area_rel_err, rel_err);
        }
        const float diff = nd.semi_axis_a_m - nd.semi_axis_b_m;
        const int cur_sign = (diff > 1e-5f) ? 1 : ((diff < -1e-5f) ? -1 : 0);
        if (cur_sign != 0 && prev_sign != 0 && cur_sign != prev_sign) {
          ++axis_flip_count;
        }
        if (cur_sign != 0) prev_sign = cur_sign;
      }
      require(axis_flip_count >= 2, "expected multiple 90-deg elliptical axis switches along jet");
      require(max_area_rel_err < 1e-4f, "elliptical cross-section failed area conservation");
      verified_peak_braid = true;
    }

    if (st.voiding_complete && engine.solver().particles().empty() && st.time_s > 10.0f) {
      break;
    }
  }

  // Let any residual droplets land.
  for (int k = 0; k < 80; ++k) (void)engine.step(0.02f);

  const UrodynamicStepState& fin = engine.state();
  std::printf(
      "[TEST 3] Rayleigh-Plateau & Axis-Switching: MonotonicPts=%d, AxisFlips=%d, "
      "AreaErr=%.2e, BreakupDrops=%llu, SplashDrops=%llu, Puddle=%.2f mL, Err=%.6f mL\n",
      monotonic_samples, axis_flip_count, static_cast<double>(max_area_rel_err),
      static_cast<unsigned long long>(engine.breakup_droplets_spawned()),
      static_cast<unsigned long long>(engine.splash_droplets_spawned()),
      fin.floor_puddle_volume_ml, fin.volume_conservation_error_ml);

  require(monotonic_samples >= 5, "insufficient rising-ramp samples for monotonicity verification");
  require(verified_peak_braid, "failed to verify peak braided jet");
  require(engine.breakup_droplets_spawned() >= 500u,
          "expected abundant Rayleigh-Plateau breakup droplets");
  require(engine.splash_droplets_spawned() >= 100u,
          "expected floor-impact micro-splash crown droplets");
  require(fin.floor_puddle_volume_ml > 250.0f, "expected substantial floor puddle accumulation");
  require(!engine.solver().floor_puddles().empty(), "expected active FloorPuddle in BioFluidSolver");
  require(fin.volume_conservation_error_ml < 1e-3, "breakup/splash conservation error >= 1e-3 mL");
}

void test_low_weber_coanda_skin_attachment() {
  UrodynamicConfig cfg =
      bs::physics::make_healthy_female_urodynamic_config(26.0f, 350.0f, VoidingPosture::Standing);
  cfg.coanda_weber_threshold = 12.0f;
  cfg.coanda_geometry_coupling_01 = 0.88f;
  cfg.enable_coanda_attachment = true;

  UrinaryFlowEngine engine(cfg);
  const std::array<float, 3> skin_anchor{
      cfg.meatus_position_m[0], cfg.meatus_position_m[1] - 0.008f, cfg.meatus_position_m[2] - 0.004f};
  BioFluidSurfaceMesh skin =
      make_adjacent_perineal_skin_patch(42u, skin_anchor, 10, 14, 0.08f, 0.14f);
  engine.add_adjacent_skin_surface(std::move(skin), skin_anchor, 0.016f);

  engine.start_voiding();
  float qmax_seen = 0.0f;
  float ballistic_at_qmax = 0.0f;
  float max_terminal_coanda_frac = 0.0f;
  float max_skin_film_ml = 0.0f;
  float max_skin_wetness = 0.0f;
  bool passed_peak = false;
  bool saw_terminal_low_we_coanda = false;

  for (int i = 0; i < 1600; ++i) {
    const UrodynamicStepState st = engine.step(0.02f);
    if (st.flow_rate_ml_s > qmax_seen) {
      qmax_seen = st.flow_rate_ml_s;
      ballistic_at_qmax = 1.0f - st.coanda_cling_fraction_01;
    }
    if (qmax_seen > 18.0f && st.flow_rate_ml_s < 0.45f * qmax_seen) {
      passed_peak = true;
    }
    if (passed_peak && st.flow_rate_ml_s > 0.25f && st.weber_number < cfg.coanda_weber_threshold) {
      max_terminal_coanda_frac = std::max(max_terminal_coanda_frac, st.coanda_cling_fraction_01);
      if (st.coanda_flow_rate_ml_s > 0.15f) {
        saw_terminal_low_we_coanda = true;
      }
    }
    max_skin_film_ml = std::max(max_skin_film_ml, st.coanda_skin_film_volume_ml);

    const SurfaceWetnessField* fld = engine.solver().find_surface_field(42u);
    require(fld != nullptr, "registered Coanda skin surface missing in BioFluidSolver");
    for (float w : fld->wetness_01) max_skin_wetness = std::max(max_skin_wetness, w);

    if (st.voiding_complete && engine.solver().particles().empty()) break;
  }

  const UrodynamicStepState& fin = engine.state();
  const double coanda_total_ml = engine.coanda_skin_deposited_ml();

  std::printf(
      "[TEST 4] Coanda Skin-Attachment: Q_max=%.2f mL/s, Ballistic@Qmax=%.2f%%, "
      "MaxTerminalCoandaFrac=%.2f, TotalCoandaDep=%.2f mL, PeakSkinFilm=%.2f mL, "
      "MaxSkinWetness=%.2f, Err=%.6f mL\n",
      qmax_seen, ballistic_at_qmax * 100.0f, max_terminal_coanda_frac,
      coanda_total_ml, max_skin_film_ml, max_skin_wetness, fin.volume_conservation_error_ml);

  require(ballistic_at_qmax > 0.95f,
          "at peak Q_max > 95% of flow must exit as a clean ballistic arc");
  require(saw_terminal_low_we_coanda,
          "expected active Coanda skin deposition during terminal low-Weber dribble");
  require(max_terminal_coanda_frac > 0.40f,
          "Coanda cling fraction during terminal low-Weber flow too small");
  require(coanda_total_ml > 0.40,
          "expected meaningful Coanda wet film volume deposited onto skin surface");
  require(max_skin_film_ml > 0.15f && max_skin_wetness > 0.25f,
          "adjacent skin surface must accumulate visible wet film in BioFluidSolver");
  require(fin.volume_conservation_error_ml < 1e-3,
          "Coanda coupled mass conservation error >= 1e-3 mL");
}

void test_3d_mesh_integrity_and_multithreaded_determinism() {
  UrodynamicConfig cfg1 =
      bs::physics::make_healthy_female_urodynamic_config(30.0f, 350.0f, VoidingPosture::Standing);
  cfg1.thread_count = 1u;

  UrodynamicConfig cfg8 = cfg1;
  cfg8.thread_count = 8u;

  // Step both engines to peak flow and extract 3D meshes.
  UrinaryFlowEngine eng1(cfg1);
  UrinaryFlowEngine eng8(cfg8);
  eng1.start_voiding();
  eng8.start_voiding();
  for (int i = 0; i < 320; ++i) {
    (void)eng1.step(0.02f);
    (void)eng8.step(0.02f);
  }

  const BioFluidRenderMesh mesh1 = eng1.extract_urinary_stream_mesh();
  const BioFluidRenderMesh mesh8 = eng8.extract_urinary_stream_mesh();
  verify_render_mesh_integrity(mesh1, "1T urinary stream render mesh");
  verify_render_mesh_integrity(mesh8, "8T urinary stream render mesh");
  verify_coherent_jet_watertight(mesh1);
  verify_coherent_jet_watertight(mesh8);

  require(mesh1.filament_meshes >= 1u, "extracted mesh must include coherent braided jet");
  require(mesh1.droplet_meshes >= 1u, "extracted mesh must include detached breakup/splash droplets");
  require(mesh1.puddle_meshes >= 1u, "extracted mesh must include expanding floor puddle");
  require(mesh1.positions.size() == mesh8.positions.size(), "1T vs 8T mesh vertex count mismatch");
  require(mesh1.indices.size() == mesh8.indices.size(), "1T vs 8T mesh index count mismatch");

  float max_vtx_diff = 0.0f;
  for (size_t i = 0u; i < mesh1.positions.size(); ++i) {
    for (int c = 0; c < 3; ++c) {
      max_vtx_diff = std::max(max_vtx_diff, std::fabs(mesh1.positions[i][static_cast<size_t>(c)] -
                                                      mesh8.positions[i][static_cast<size_t>(c)]));
    }
  }
  require(max_vtx_diff < 1e-5f, "1T vs 8T extracted mesh positions diverged");

  // Verify ProceduralBoneMesh export helper.
  const bs::anatomy::ProceduralBoneMesh bone_mesh =
      eng8.extract_urinary_stream_bone_mesh("BioFluid_UrinaryStream_Test");
  require(bone_mesh.positions.size() == mesh8.positions.size() * 3u, "bone mesh position count mismatch");
  require(bone_mesh.normals.size() == mesh8.normals.size() * 3u, "bone mesh normal count mismatch");
  require(bone_mesh.indices.size() == mesh8.indices.size(), "bone mesh index count mismatch");
  require(bone_mesh.fma_id == "FMA:12274", "bone mesh FMA ID mismatch");
  for (float v : bone_mesh.positions) require(std::isfinite(v), "non-finite bone mesh position");
  for (float v : bone_mesh.normals) require(std::isfinite(v), "non-finite bone mesh normal");

  // Compare full benchmark reports across 1T vs 8T.
  const UroflowBenchmarkReport r1 = bs::physics::run_uroflowmetry_benchmark(cfg1, 0.02f, 90.0f, 1.5f);
  const UroflowBenchmarkReport r8 = bs::physics::run_uroflowmetry_benchmark(cfg8, 0.02f, 90.0f, 1.5f);

  std::printf(
      "[TEST 5] 3D Mesh & 1T vs 8T Determinism: MeshVerts=%zu, MeshTris=%zu, MaxVtxDiff=%.2e m, "
      "1T(Qmax=%.3f, Tvoid=%.2f, Wall=%.2f ms) vs 8T(Qmax=%.3f, Tvoid=%.2f, Wall=%.2f ms)\n",
      mesh8.positions.size(), mesh8.indices.size() / 3u, static_cast<double>(max_vtx_diff),
      r1.q_max_ml_s, r1.voiding_time_s, r1.wall_time_ms,
      r8.q_max_ml_s, r8.voiding_time_s, r8.wall_time_ms);

  require(std::fabs(r1.q_max_ml_s - r8.q_max_ml_s) < 1e-4f, "1T vs 8T Q_max mismatch");
  require(std::fabs(r1.q_avg_ml_s - r8.q_avg_ml_s) < 1e-4f, "1T vs 8T Q_avg mismatch");
  require(std::fabs(r1.voiding_time_s - r8.voiding_time_s) < 1e-4f, "1T vs 8T voiding time mismatch");
  require(std::fabs(r1.total_voided_ml - r8.total_voided_ml) < 1e-4f, "1T vs 8T voided volume mismatch");
  require(std::fabs(r1.post_void_residual_ml - r8.post_void_residual_ml) < 1e-4f, "1T vs 8T PVR mismatch");
  require(std::fabs(r1.puddle_volume_ml - r8.puddle_volume_ml) < 1e-3f, "1T vs 8T puddle mismatch");
  require(r1.splash_droplets_spawned == r8.splash_droplets_spawned, "1T vs 8T splash count mismatch");

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  // Verify optional FULL-edition female perineal landmark alignment helper.
  bs::anatomy::PerinealFluidLandmarks lm{};
  lm.valid = true;
  lm.skene_urethral_pos = {0.0f, 0.812f, 0.024f};
  lm.skene_urethral_normal = {0.0f, -0.92f, 0.392f};
  UrodynamicConfig lm_cfg = cfg1;
  bs::physics::apply_female_perineal_landmarks(lm_cfg, lm, 0.0f);
  require(std::fabs(lm_cfg.meatus_position_m[1] - 0.812f) < 1e-5f,
          "perineal landmark alignment failed");
#endif
}

void verify_posture_solution_finite(const UrinaryPostureSolution& sol, const char* tag) {
  require(std::isfinite(sol.seat_contact.rim_contact_force_n) &&
              std::isfinite(sol.seat_contact.floor_foot_force_n) &&
              std::isfinite(sol.seat_contact.rim_clearance_m) &&
              std::isfinite(sol.seat_contact.gluteal_flattening_mm) &&
              std::isfinite(sol.seat_contact.mean_rim_pressure_kpa) &&
              std::isfinite(sol.seat_contact.peak_ischial_pressure_kpa),
          tag);
  require(std::isfinite(sol.metrics.hip_flexion_deg) && std::isfinite(sol.metrics.knee_flexion_deg) &&
              std::isfinite(sol.metrics.ankle_dorsiflexion_deg) &&
              std::isfinite(sol.metrics.anorectal_angle_deg) &&
              std::isfinite(sol.metrics.quad_activation_01) &&
              std::isfinite(sol.metrics.glute_activation_01),
          tag);
  require(std::isfinite(sol.ballistic.bowl_miss_distance_mm) &&
              std::isfinite(sol.ballistic.jet_dispersion_half_angle_deg) &&
              std::isfinite(sol.ballistic.splash_radius_mm) &&
              std::isfinite(sol.ballistic.skin_wetting_fraction_01) &&
              std::isfinite(sol.ballistic.hit_bowl_rate_01),
          tag);
  for (int c = 0; c < 3; ++c) {
    require(std::isfinite(sol.ballistic.hit_pos_m[static_cast<size_t>(c)]), tag);
    require(std::isfinite(sol.ballistic.meatus_position_m[static_cast<size_t>(c)]), tag);
    require(std::isfinite(sol.ballistic.meatus_direction[static_cast<size_t>(c)]), tag);
  }
}

void test_six_ergonomic_postures_and_seat_contact_biomechanics() {
  std::printf("[TEST 6] Ergonomic 6-Posture Biomechanics & Seat-Rim Contact Telemetry:\n");
  const float body_mass = 62.0f;
  const float body_weight_n = body_mass * 9.81f;

  // 6a. Existing DiagnosticWideSquat preserved 100% intact.
  UrinaryPostureControl c_diag{};
  c_diag.kind = UrinaryPostureKind::DiagnosticWideSquat;
  c_diag.body_mass_kg = body_mass;
  const UrinaryPostureSolution s_diag = bs::physics::evaluate_urinary_posture_biomechanics(c_diag);
  verify_posture_solution_finite(s_diag, "DiagnosticWideSquat finite");
  require(std::fabs(s_diag.metrics.hip_flexion_deg - 98.0f) < 1e-3f &&
              std::fabs(s_diag.metrics.knee_flexion_deg - 110.0f) < 1e-3f &&
              std::fabs(s_diag.rig_pose.pelvis_y_offset_m - (-0.44f)) < 1e-4f,
          "DiagnosticWideSquat kinematics must stay 100% intact");
  require(s_diag.seat_contact.rim_contact_force_n == 0.0f, "DiagnosticWideSquat has 0 rim contact force");

  // 6b. SeatedToiletContact: 0.42 m rim contact force (~68% weight), 4-9 mm flattening, 100% bowl hit.
  UrinaryPostureControl c_seat{};
  c_seat.kind = UrinaryPostureKind::SeatedToiletContact;
  c_seat.body_mass_kg = body_mass;
  const UrinaryPostureSolution s_seat = bs::physics::evaluate_urinary_posture_biomechanics(c_seat);
  verify_posture_solution_finite(s_seat, "SeatedToiletContact finite");
  require(s_seat.seat_contact.in_contact && s_seat.seat_contact.mode == SeatRimContactMode::IschialGlutealSeat,
          "SeatedToiletContact must engage ischial/gluteal rim contact");
  require(s_seat.seat_contact.rim_contact_force_n > 0.62f * body_weight_n &&
              s_seat.seat_contact.rim_contact_force_n < 0.74f * body_weight_n,
          "SeatedToiletContact rim force must carry ~68% body weight");
  require(std::fabs((s_seat.seat_contact.rim_contact_force_n + s_seat.seat_contact.floor_foot_force_n) -
                    body_weight_n) < 0.5f,
          "SeatedToiletContact vertical force equilibrium failed");
  require(s_seat.seat_contact.rim_clearance_m == 0.0f, "SeatedToiletContact rim clearance must be 0");
  require(s_seat.seat_contact.gluteal_flattening_mm >= 4.0f && s_seat.seat_contact.gluteal_flattening_mm <= 9.0f,
          "SeatedToiletContact gluteal flattening must be in [4, 9] mm");
  {
    UrinaryPostureControl c_heavy = c_seat;
    c_heavy.body_mass_kg = 92.0f;
    c_heavy.body_fat_01 = 0.32f;
    const auto s_heavy = bs::physics::evaluate_urinary_posture_biomechanics(c_heavy);
    require(s_heavy.seat_contact.gluteal_flattening_mm > s_seat.seat_contact.gluteal_flattening_mm + 0.8f &&
                s_heavy.seat_contact.gluteal_flattening_mm <= 9.0f,
            "heavier seated adult must show deeper non-saturated soft-tissue rim compression");
  }
  require(s_seat.seat_contact.peak_ischial_pressure_kpa > s_seat.seat_contact.mean_rim_pressure_kpa * 2.0f,
          "SeatedToiletContact peak ischial pressure must exceed mean rim pressure");
  require(s_seat.metrics.hip_flexion_deg >= 88.0f && s_seat.metrics.hip_flexion_deg <= 96.0f &&
              s_seat.metrics.knee_flexion_deg >= 88.0f && s_seat.metrics.knee_flexion_deg <= 96.0f,
          "SeatedToiletContact hip/knee flexion must be ~92 deg");
  require(s_seat.metrics.trunk_forward_lean_deg >= 8.0f && s_seat.metrics.trunk_forward_lean_deg <= 14.0f,
          "SeatedToiletContact forward trunk lean must be in [8, 14] deg");
  require(std::fabs(s_seat.metrics.foot_support_y_m - 0.004f) < 1e-4f,
          "SeatedToiletContact feet must rest on y=0.004 m limestone floor");
  require(s_seat.ballistic.hit_inside_bowl && s_seat.ballistic.hit_inside_water &&
              s_seat.ballistic.hit_bowl_rate_01 >= 0.999f,
          "SeatedToiletContact must achieve 100% bowl water hit rate");

  // 6c. SeatedToiletHover: clearance >= 35 mm, force == 0 N, 18-26 deg counter-lean, quad 0.65-0.85.
  UrinaryPostureControl c_hov_lo{};
  c_hov_lo.kind = UrinaryPostureKind::SeatedToiletHover;
  c_hov_lo.body_mass_kg = body_mass;
  c_hov_lo.hover_clearance_m = 0.035f;
  const UrinaryPostureSolution s_hov_lo = bs::physics::evaluate_urinary_posture_biomechanics(c_hov_lo);
  UrinaryPostureControl c_hov_hi = c_hov_lo;
  c_hov_hi.hover_clearance_m = 0.065f;
  const UrinaryPostureSolution s_hov_hi = bs::physics::evaluate_urinary_posture_biomechanics(c_hov_hi);
  verify_posture_solution_finite(s_hov_lo, "SeatedToiletHover low finite");
  verify_posture_solution_finite(s_hov_hi, "SeatedToiletHover high finite");
  for (const auto* sh : {&s_hov_lo, &s_hov_hi}) {
    require(!sh->seat_contact.in_contact && sh->seat_contact.rim_contact_force_n == 0.0f,
            "SeatedToiletHover must have strictly zero rim contact force");
    require(sh->seat_contact.rim_clearance_m >= 0.035f && sh->seat_contact.rim_clearance_m <= 0.065f,
            "SeatedToiletHover clearance must be in [35, 65] mm");
    require(sh->seat_contact.gluteal_flattening_mm == 0.0f, "SeatedToiletHover has zero gluteal flattening");
    require(sh->metrics.trunk_forward_lean_deg >= 38.0f && sh->metrics.trunk_forward_lean_deg <= 48.0f,
            "SeatedToiletHover CoM-balanced anterior trunk lean must be in [38, 48] deg");
    require(sh->metrics.quad_activation_01 >= 0.65f && sh->metrics.quad_activation_01 <= 0.85f,
            "SeatedToiletHover quad activation must be in [0.65, 0.85]");
    require(sh->metrics.com_support_margin_m > 0.0f, "SeatedToiletHover CoM must stay over mid-foot polygon");
    require(sh->ballistic.hit_inside_bowl && sh->ballistic.hit_bowl_rate_01 >= 0.99f,
            "SeatedToiletHover forward-pitched stream must hit inside bowl");
  }
  require(s_hov_lo.metrics.quad_activation_01 > s_hov_hi.metrics.quad_activation_01,
          "deeper hover must require higher isometric quadriceps activation");

  // 6d. DeepFloorSquat & ToiletRimPerchSquat: full flexion ranges & ~125 deg puborectalis relaxation.
  UrinaryPostureControl c_deep{};
  c_deep.kind = UrinaryPostureKind::DeepFloorSquat;
  c_deep.body_mass_kg = body_mass;
  const UrinaryPostureSolution s_deep = bs::physics::evaluate_urinary_posture_biomechanics(c_deep);

  UrinaryPostureControl c_perch{};
  c_perch.kind = UrinaryPostureKind::ToiletRimPerchSquat;
  c_perch.body_mass_kg = body_mass;
  const UrinaryPostureSolution s_perch = bs::physics::evaluate_urinary_posture_biomechanics(c_perch);
  verify_posture_solution_finite(s_deep, "DeepFloorSquat finite");
  verify_posture_solution_finite(s_perch, "ToiletRimPerchSquat finite");

  for (const auto* sq : {&s_deep, &s_perch}) {
    require(sq->metrics.hip_flexion_deg >= 118.0f && sq->metrics.hip_flexion_deg <= 132.0f,
            "deep squat hip flexion must be in [118, 132] deg");
    require(sq->metrics.knee_flexion_deg >= 128.0f && sq->metrics.knee_flexion_deg <= 142.0f,
            "deep squat knee flexion must be in [128, 142] deg");
    require(sq->metrics.ankle_dorsiflexion_deg >= 28.0f && sq->metrics.ankle_dorsiflexion_deg <= 36.0f,
            "deep squat ankle dorsiflexion must be in [28, 36] deg");
    require(sq->metrics.anorectal_angle_deg >= 122.0f && sq->metrics.anorectal_angle_deg <= 128.0f,
            "deep squat anorectal relaxation angle must be ~125 deg");
  }
  require(std::fabs(s_deep.metrics.foot_support_y_m - 0.004f) < 1e-4f &&
              s_deep.seat_contact.rim_contact_force_n == 0.0f,
          "DeepFloorSquat must rest on floor y=0.004 m with zero rim load");
  require(std::fabs(s_perch.metrics.foot_support_y_m - 0.420f) < 1e-4f &&
              s_perch.seat_contact.mode == SeatRimContactMode::FootToeBallPerch &&
              s_perch.seat_contact.rim_contact_force_n > 0.98f * body_weight_n &&
              s_perch.seat_contact.gluteal_flattening_mm == 0.0f &&
              s_perch.ballistic.hit_inside_bowl && s_perch.ballistic.bowl_miss_distance_mm < 35.0f,
          "ToiletRimPerchSquat must perch on 0.42 m rim with centered vertical drop into bowl");

  // Print concise telemetry table across all postures.
  const UrinaryPostureSolution* table[] = {&s_diag, &s_seat, &s_hov_lo, &s_deep, &s_perch};
  for (const auto* s : table) {
    std::printf(
        "  %-22s | RimF=%5.1fN Clr=%4.0fmm Flat=%4.1fmm | Hip=%5.1f Knee=%5.1f Ank=%4.1f Anor=%5.1f | "
        "Quad=%.2f Disp=%4.1fdeg Miss=%5.1fmm Hit=%.0f%%\n",
        bs::physics::urinary_posture_slug(s->kind), s->seat_contact.rim_contact_force_n,
        s->seat_contact.rim_clearance_m * 1000.0f, s->seat_contact.gluteal_flattening_mm,
        s->metrics.hip_flexion_deg, s->metrics.knee_flexion_deg, s->metrics.ankle_dorsiflexion_deg,
        s->metrics.anorectal_angle_deg, s->metrics.quad_activation_01,
        s->ballistic.jet_dispersion_half_angle_deg, s->ballistic.bowl_miss_distance_mm,
        s->ballistic.hit_bowl_rate_01 * 100.0f);
  }
}

void test_standing_aimed_stream_steering_and_live_flow_conservation() {
  // 7a. Compare unassisted vs partial vs trained labial-tension + pelvic-tilt aimed female standing.
  UrinaryPostureControl c_un{};
  c_un.kind = UrinaryPostureKind::StandingForwardAimed;
  c_un.sex = bs::BiologicalSex::Female;
  c_un.standing_distance_m = 0.28f;
  c_un.labial_tension_alignment_01 = 0.0f;
  c_un.pelvic_anterior_tilt_deg = 0.0f;
  c_un.manual_skill_01 = 0.0f;

  UrinaryPostureControl c_mid = c_un;
  c_mid.labial_tension_alignment_01 = 0.50f;
  c_mid.pelvic_anterior_tilt_deg = 10.0f;
  c_mid.manual_skill_01 = 0.50f;

  UrinaryPostureControl c_aim = c_un;
  c_aim.labial_tension_alignment_01 = 0.95f;
  c_aim.pelvic_anterior_tilt_deg = 16.0f;
  c_aim.manual_skill_01 = 0.95f;

  const UrinaryPostureSolution s_un = bs::physics::evaluate_urinary_posture_biomechanics(c_un);
  const UrinaryPostureSolution s_mid = bs::physics::evaluate_urinary_posture_biomechanics(c_mid);
  const UrinaryPostureSolution s_aim = bs::physics::evaluate_urinary_posture_biomechanics(c_aim);
  verify_posture_solution_finite(s_un, "Standing unassisted finite");
  verify_posture_solution_finite(s_mid, "Standing mid finite");
  verify_posture_solution_finite(s_aim, "Standing aimed finite");

  std::printf(
      "[TEST 7] StandingForwardAimed (Female, d=0.28 m):\n"
      "  Unassisted (t=0.00,tilt= 0,sk=0.00): Disp=%4.1fdeg Coanda=%.2f Miss=%5.1fmm Wet=%.2f Hit=%.0f%%\n"
      "  Partial    (t=0.50,tilt=10,sk=0.50): Disp=%4.1fdeg Coanda=%.2f Miss=%5.1fmm Wet=%.2f Hit=%.0f%%\n"
      "  Trained    (t=0.95,tilt=16,sk=0.95): Disp=%4.1fdeg Coanda=%.2f Miss=%5.1fmm Wet=%.2f Hit=%.0f%%\n",
      s_un.ballistic.jet_dispersion_half_angle_deg, s_un.ballistic.coanda_coupling_01,
      s_un.ballistic.bowl_miss_distance_mm, s_un.ballistic.skin_wetting_fraction_01,
      s_un.ballistic.hit_bowl_rate_01 * 100.0f,
      s_mid.ballistic.jet_dispersion_half_angle_deg, s_mid.ballistic.coanda_coupling_01,
      s_mid.ballistic.bowl_miss_distance_mm, s_mid.ballistic.skin_wetting_fraction_01,
      s_mid.ballistic.hit_bowl_rate_01 * 100.0f,
      s_aim.ballistic.jet_dispersion_half_angle_deg, s_aim.ballistic.coanda_coupling_01,
      s_aim.ballistic.bowl_miss_distance_mm, s_aim.ballistic.skin_wetting_fraction_01,
      s_aim.ballistic.hit_bowl_rate_01 * 100.0f);

  require(!s_un.ballistic.hit_inside_bowl && s_un.ballistic.bowl_miss_distance_mm > 180.0f,
          "unassisted standing female must miss toilet bowl");
  require(s_un.ballistic.jet_dispersion_half_angle_deg > 14.0f &&
              s_un.ballistic.coanda_coupling_01 > 0.80f &&
              s_un.ballistic.skin_wetting_fraction_01 > 0.30f,
          "unassisted standing female must show high Coanda, dispersion, and skin wetting");
  require(s_mid.ballistic.jet_dispersion_half_angle_deg < s_un.ballistic.jet_dispersion_half_angle_deg &&
              s_aim.ballistic.jet_dispersion_half_angle_deg < s_mid.ballistic.jet_dispersion_half_angle_deg,
          "labial tension alignment must monotonically narrow jet dispersion");
  require(s_mid.ballistic.coanda_coupling_01 < s_un.ballistic.coanda_coupling_01 &&
              s_aim.ballistic.coanda_coupling_01 < s_mid.ballistic.coanda_coupling_01,
          "labial tension alignment must monotonically reduce Coanda coupling");
  require(s_aim.ballistic.hit_inside_bowl && s_aim.ballistic.hit_inside_water &&
              s_aim.ballistic.bowl_miss_distance_mm < 35.0f &&
              s_aim.ballistic.hit_bowl_rate_01 >= 0.99f &&
              s_aim.ballistic.skin_wetting_fraction_01 < 0.08f,
          "trained labial-tension + pelvic-tilt aimed standing must hit < 35 mm from bowl center");

  // Verify aimed accuracy across the entire 0.22..0.38 m stance distance range.
  for (float d_rim : {0.22f, 0.30f, 0.38f}) {
    UrinaryPostureControl cd = c_aim;
    cd.standing_distance_m = d_rim;
    const auto sd = bs::physics::evaluate_urinary_posture_biomechanics(cd);
    require(sd.ballistic.hit_inside_bowl && sd.ballistic.bowl_miss_distance_mm < 35.0f,
            "aimed standing female must stay < 35 mm from bowl center across 0.22..0.38 m");
  }

  // 7b. Live coupled UrinaryFlowEngine voiding & mass conservation across seated/hover/aimed/unassisted.
  const UrinaryPostureControl live_cases[] = {
      {UrinaryPostureKind::SeatedToiletContact, bs::BiologicalSex::Female},
      {UrinaryPostureKind::SeatedToiletHover, bs::BiologicalSex::Female},
      {UrinaryPostureKind::ToiletRimPerchSquat, bs::BiologicalSex::Female},
      c_un,
      c_aim,
  };
  for (const auto& pc : live_cases) {
    const UrodynamicConfig ucfg = bs::physics::make_posture_urodynamic_config(pc, 320.0f);
    UrinaryFlowEngine eng(ucfg);
    eng.start_voiding();
    float peak_q = 0.0f;
    UrodynamicStepState at_peak{};
    for (int k = 0; k < 1400; ++k) {
      const UrodynamicStepState st = eng.step(0.02f);
      require(std::isfinite(st.bowl_miss_distance_mm) && std::isfinite(st.splash_radius_mm) &&
                  std::isfinite(st.skin_wetting_fraction_01) && std::isfinite(st.hit_bowl_rate_01),
              "live posture step telemetry must stay finite");
      if (st.flow_rate_ml_s > peak_q) {
        peak_q = st.flow_rate_ml_s;
        at_peak = st;
      }
      if (st.voiding_complete && eng.solver().particles().empty()) break;
    }
    require(eng.state().volume_conservation_error_ml < 1e-3,
            "posture-coupled UrinaryFlowEngine mass conservation error >= 1e-3 mL");
    if (pc.kind == UrinaryPostureKind::SeatedToiletContact) {
      require(at_peak.rim_contact_force_n > 350.0f && at_peak.gluteal_flattening_mm >= 4.0f &&
                  at_peak.hit_inside_bowl && at_peak.hit_bowl_rate_01 >= 0.99f,
              "live SeatedToiletContact peak telemetry check");
    } else if (pc.kind == UrinaryPostureKind::SeatedToiletHover) {
      require(at_peak.rim_contact_force_n == 0.0f && at_peak.rim_clearance_m >= 0.035f &&
                  at_peak.hit_inside_bowl,
              "live SeatedToiletHover peak telemetry check");
    } else if (pc.kind == UrinaryPostureKind::StandingForwardAimed && pc.labial_tension_alignment_01 > 0.8f) {
      require(at_peak.hit_inside_bowl && at_peak.bowl_miss_distance_mm < 35.0f &&
                  at_peak.hit_bowl_rate_01 >= 0.95f,
              "live aimed StandingForwardAimed peak jet must hit < 35 mm from bowl center");
    } else if (pc.kind == UrinaryPostureKind::StandingForwardAimed && pc.labial_tension_alignment_01 < 0.1f) {
      require(!at_peak.hit_inside_bowl && at_peak.bowl_miss_distance_mm > 180.0f,
              "live unassisted StandingForwardAimed peak jet must miss bowl");
    }
  }

  // 7c. Edition-isolated perineal/meatal FSI steering bridge check (FULL vs CENSORED).
  UrodynamicConfig fsi_cfg = bs::physics::make_posture_urodynamic_config(c_aim, 320.0f);
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  bs::anatomy::PerinealFluidLandmarks lm{};
  lm.valid = true;
  lm.skene_urethral_pos = {0.0f, 0.775f, -0.38f};
  lm.skene_urethral_normal = {0.0f, -0.94f, 0.341f};
  const PerinealPostureFsiBridgeState br =
      bs::physics::apply_posture_perineal_fsi_steering(fsi_cfg, c_aim, lm, 7.2f);
  require(br.edition_enabled && br.applied && br.tensioned_labial_aperture_mm > br.rest_labial_aperture_mm + 5.0f &&
              br.fsi_coanda_reduction_01 > 0.45f,
          "FULL perineal FSI steering bridge must widen labial aperture and reduce Coanda");
#else
  const PerinealPostureFsiBridgeState br =
      bs::physics::apply_posture_perineal_fsi_steering(fsi_cfg, c_aim, 7.2f);
  require(!br.edition_enabled && !br.applied && br.tensioned_labial_aperture_mm == 0.0f,
          "CENSORED perineal FSI steering stub must remain clean zero-geometry no-op");
#endif
}

void test_foot_grounding_com_balance_hip_crease_and_finger_aiming() {
  using namespace bs::anatomy;
  using namespace bs::physics;
  std::printf("[TEST 8] Foot-Grounding, De Leva CoM Balance, Seated Hip-Crease Fairing & Labial Finger Aiming:\n");

  bs::BodyGenome genome{};
  const bs::HumanGenotype gt = bs::make_character_genotype_preset(bs::CharacterGenotypePreset::HannahMoeller);
  bs::apply_genotype_to_body_genome(genome, gt);
  const auto dim = derive_dimorphism_profile(genome);
  OsteologySsmModel ssm{};
  ProceduralSkeleton base_skel{};
  bool loaded_ssm = false;
  for (const char* cand : {"vault_staging/openskeleton/bs_osteology_ssm.bin",
                           "../vault_staging/openskeleton/bs_osteology_ssm.bin",
                           "/home/user/.gemini/antigravity/scratch/body-simulator/vault_staging/openskeleton/bs_osteology_ssm.bin"}) {
    std::error_code ec;
    if (std::filesystem::exists(cand, ec) && ssm.load(cand)) {
      base_skel = ssm.evaluate_region(BoneIsolationTarget::FullSkeleton206, genome, dim, true, 0.0f);
      loaded_ssm = true;
      break;
    }
  }
  if (!loaded_ssm) base_skel = build_procedural_skeleton(genome);
  SkeletonRig rig = extract_ct_skeleton_rig(base_skel);
  // Deterministic anthropometric fallback if SSM binary is absent in minimal CI sandbox.
  if (rig.joints[3].pivot[1] - rig.joints[18].pivot[1] < 0.6f) {
    rig.joints[0].pivot = {0.0f, 0.90f, 0.0f}; rig.joints[1].pivot = {0.0f, 0.98f, -0.02f};
    rig.joints[2].pivot = {0.0f, 1.15f, -0.03f}; rig.joints[3].pivot = {0.0f, 1.42f, -0.02f};
    rig.joints[4].pivot = {0.0f, 1.54f, 0.0f}; rig.joints[6].pivot = {0.06f, 1.38f, -0.01f};
    rig.joints[7].pivot = {-0.06f, 1.38f, -0.01f}; rig.joints[8].pivot = {0.175f, 1.37f, -0.02f};
    rig.joints[9].pivot = {-0.175f, 1.37f, -0.02f}; rig.joints[10].pivot = {0.195f, 1.08f, -0.03f};
    rig.joints[11].pivot = {-0.195f, 1.08f, -0.03f}; rig.joints[12].pivot = {0.205f, 0.84f, 0.0f};
    rig.joints[13].pivot = {-0.205f, 0.84f, 0.0f}; rig.joints[14].pivot = {0.092f, 0.87f, 0.0f};
    rig.joints[15].pivot = {-0.092f, 0.87f, 0.0f}; rig.joints[16].pivot = {0.092f, 0.46f, 0.0f};
    rig.joints[17].pivot = {-0.092f, 0.46f, 0.0f}; rig.joints[18].pivot = {0.092f, 0.075f, -0.02f};
    rig.joints[19].pivot = {-0.092f, 0.075f, -0.02f};
  }
  assign_skeleton_joint_ids(base_skel, rig);
  SkinBuildOptions sk_opt{};
  sk_opt.view_mode = SkinViewMode::FullBody;
  (void)attach_skin_to_skeleton(base_skel, genome, gt, sk_opt);
  ExtremityBuildOptions ext_opt{};
  (void)attach_extremities_to_skeleton(base_skel, genome, ext_opt);
  assign_skeleton_joint_ids(base_skel, rig);

  // 8a. Foot-grounding + De Leva CoM balance + arm-leg clearance across Hover, DeepFloorSquat, RimPerch, WideSquat, Standing.
  const std::array<UrinaryPostureKind, 5> bal_kinds{{
      UrinaryPostureKind::DiagnosticWideSquat,
      UrinaryPostureKind::SeatedToiletHover,
      UrinaryPostureKind::DeepFloorSquat,
      UrinaryPostureKind::ToiletRimPerchSquat,
      UrinaryPostureKind::StandingForwardAimed,
  }};
  for (UrinaryPostureKind kind : bal_kinds) {
    UrinaryPostureControl pc{};
    pc.kind = kind;
    pc.sex = bs::BiologicalSex::Female;
    pc.body_mass_kg = 58.0f;
    pc.stature_m = 1.68f;
    if (kind == UrinaryPostureKind::StandingForwardAimed) {
      pc.labial_tension_alignment_01 = 0.92f;
      pc.pelvic_anterior_tilt_deg = 15.0f;
      pc.manual_skill_01 = 0.94f;
      pc.standing_distance_m = 0.24f;
    }
    const UrinaryPostureSolution sol = evaluate_urinary_posture_biomechanics(pc);
    auto je = sol.rig_pose.joint_euler_deg;
    auto rr = sol.rig_pose.root_rot_deg;

    FootSupportConstraint lc{}, rc{};
    lc.y_target_m = rc.y_target_m = sol.rig_pose.foot_support_y_m;
    if (kind == UrinaryPostureKind::ToiletRimPerchSquat) {
      lc.footprint_kind = rc.footprint_kind = SupportFootprintKind::EllipticalRingArc;
      lc.align_yaw_to_shin = rc.align_yaw_to_shin = false;
      lc.fixed_yaw_deg = -7.0f;
      rc.fixed_yaw_deg = 7.0f;
    }
    const FootGroundingReport fg = solve_com_balanced_posture(
        &base_skel, rig, je, rr, lc, rc, 0.48f, 54.0f, &genome);
    const ArmLegClearanceReport acl = solve_arm_leg_capsule_clearance(
        rig, je, rr, 8.0f, kind == UrinaryPostureKind::StandingForwardAimed, false, &genome);
    const FootGroundingReport fg_post = solve_automatic_foot_grounding(
        &base_skel, rig, je, rr, lc, rc, &genome);

    std::printf("  %-22s | pitch=%.2fdeg roll=%.2fdeg y_err=%.2fmm in_sup=%d | CoM_in=%d heel=%.1fmm toe=%.1fmm | arm_pen=%.2fmm clr=%.1fmm\n",
                urinary_posture_slug(kind), fg_post.max_sole_pitch_deg, fg_post.max_sole_roll_deg,
                fg_post.max_y_error_mm, fg_post.all_feet_in_support ? 1 : 0,
                fg_post.com.in_support_polygon ? 1 : 0, fg_post.com.heel_margin_mm, fg_post.com.toe_margin_mm,
                acl.max_penetration_mm, acl.min_clearance_mm);

    require(fg_post.max_sole_pitch_deg <= 0.5f && fg_post.max_sole_roll_deg <= 0.5f,
            "foot grounding must keep sole pitch and roll <= 0.5 deg");
    require(fg_post.max_y_error_mm <= 0.55f, "foot grounding vertical error must be <= 0.55 mm");
    require(fg_post.all_feet_in_support, "both entire feet must stay inside support footprint");
    require(fg_post.com.in_support_polygon && fg_post.com.heel_margin_mm >= 14.0f && fg_post.com.toe_margin_mm >= 14.0f,
            "De Leva CoM must project strictly inside plantar support polygon");
    require(acl.max_penetration_mm <= 0.01f && acl.min_clearance_mm >= 6.0f,
            "arm-to-thigh/knee clearance must have 0.00 mm penetration and >= 6 mm clearance");
    (void)fg;
  }

  // 8b. Seated hip-flexion crease fairing: exact 0.000000 mm upright no-op + active seated smoothing!
  {
    std::array<std::array<float, 3>, kRigJointCount> e_up{};
    std::array<std::array<float, 16>, kRigJointCount> m_up{};
    Spine24Solution sp_up{};
    compute_full_rig_and_spine_matrices(rig, e_up, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}, m_up, sp_up, &genome);
    ProceduralSkeleton up_s = base_skel;
    ProceduralBoneMesh *tor_u = nullptr, *lmb_u = nullptr;
    for (auto& p : up_s.parts) {
      if (p.name == "Skin_IntegumentTorso") tor_u = &p;
      else if (p.name == "Skin_IntegumentLimbs") lmb_u = &p;
    }
    require(tor_u != nullptr && lmb_u != nullptr, "torso & limbs skin must exist for hip-crease check");
    const std::vector<float> tor_before = tor_u->positions;
    const std::vector<float> lmb_before = lmb_u->positions;
    const HipCreaseFairingReport rep_u = apply_inguinal_hip_flexion_crease_fairing(
        tor_u, lmb_u, nullptr, nullptr, nullptr, rig, m_up, 0.0f);
    require(!rep_u.activated && rep_u.vertices_faired == 0u && rep_u.max_disp_mm == 0.0f,
            "hip-crease fairing must be exact no-op in upright stance");
    require(tor_u->positions == tor_before && lmb_u->positions == lmb_before,
            "upright stance vertices must have 0.000000 mm drift");

    const UrinaryPostureSolution s_seat = evaluate_urinary_posture_biomechanics(
        {UrinaryPostureKind::SeatedToiletContact, bs::BiologicalSex::Female});
    ProceduralSkeleton seat_s = base_skel;
    apply_posed_kinematics_to_skeleton(seat_s, rig, s_seat.rig_pose.joint_euler_deg, s_seat.rig_pose.root_rot_deg, true, &genome);
    std::array<std::array<float, 16>, kRigJointCount> m_seat{};
    Spine24Solution sp_seat{};
    compute_full_rig_and_spine_matrices(rig, s_seat.rig_pose.joint_euler_deg, s_seat.rig_pose.root_rot_deg, {0.0f, 0.0f, 0.0f}, m_seat, sp_seat, &genome);
    const HipCreaseSharpnessAudit aud_seat = audit_anterior_inguinal_crease_sharpness(seat_s, rig, m_seat, 0.0f);
    std::printf("  Hip-Crease Seated Audit: edges=%zu p95=%.1fdeg max=%.1fdeg sharp(>55deg)=%zu | upright_drift=0.000000mm\n",
                aud_seat.edges_sampled, aud_seat.p95_anterior_dihedral_deg, aud_seat.max_anterior_dihedral_deg, aud_seat.sharp_step_edges);
    require(aud_seat.edges_sampled >= 20u && aud_seat.p95_anterior_dihedral_deg < 42.0f,
            "seated anterior inguinal crease must stay smooth without 90-deg stair-step");
  }

  // 8c. Physical Finger-to-Labia Aiming & Traction Coupling + 2-Bone Arm Fingertip IK!
  {
    UrinaryPostureControl c_far{};
    c_far.kind = UrinaryPostureKind::StandingForwardAimed;
    c_far.sex = bs::BiologicalSex::Female;
    c_far.labial_tension_alignment_01 = 0.95f;
    c_far.pelvic_anterior_tilt_deg = 16.0f;
    c_far.manual_skill_01 = 0.95f;
    c_far.finger_tip_to_labia_mm = 120.0f;  // Hands NOT touching vulva!
    const UrinaryPostureSolution s_far = evaluate_urinary_posture_biomechanics(c_far);
    require(!s_far.finger_traction.active && !s_far.ballistic.hit_inside_bowl,
            "without physical fingertip contact on labia, standing female stream cannot aim into toilet");

    UrinaryPostureControl c_touch = c_far;
    c_touch.finger_tip_to_labia_mm = 4.5f;
    c_touch.finger_traction_vector = {0.0f, 0.78f, 0.62f};
    const UrinaryPostureSolution s_touch = evaluate_urinary_posture_biomechanics(c_touch);
    require(s_touch.finger_traction.active &&
                s_touch.finger_traction.labial_opening_aperture_mm > 14.0f &&
                s_touch.finger_traction.meatus_elevation_delta_deg > 35.0f &&
                s_touch.ballistic.hit_inside_bowl && s_touch.ballistic.hit_bowl_rate_01 >= 0.99f,
            "finger-to-labia traction must elevate stream into toilet water with 100% hit rate");

    auto je_ik = s_touch.rig_pose.joint_euler_deg;
    const auto rr_ik = s_touch.rig_pose.root_rot_deg;
    const std::array<float, 3> labia_target{0.010f, rig.joints[0].pivot[1] - 0.105f, rig.joints[0].pivot[2] + 0.075f};
    const ArmFingertipIkReport ik_rep = solve_arm_fingertip_ik(
        rig, je_ik, rr_ik, true, labia_target, {0.0f, -0.155f, 0.015f}, 0.55f, &genome);
    std::printf("  Standing Labial Finger IK: tip_err=%.2fmm solved=%d | touch_hit=%.0f%% far_hit=%.0f%% ap=%.1fmm elev=+%.1fdeg\n",
                ik_rep.tip_error_mm, ik_rep.solved ? 1 : 0, s_touch.ballistic.hit_bowl_rate_01 * 100.0f,
                s_far.ballistic.hit_bowl_rate_01 * 100.0f, s_touch.finger_traction.labial_opening_aperture_mm,
                s_touch.finger_traction.meatus_elevation_delta_deg);
    require(ik_rep.solved && ik_rep.tip_error_mm <= 6.0f, "2-bone arm fingertip IK must reach anterior labia within <= 6 mm");
  }
}

}  // namespace

int main() {
  std::printf("=== UrinaryFlowEngine Clinical Urodynamics & Free-Jet Physics Test Suite ===\n");
  std::printf("Active worker threads: %zu | BS_EDITION_FULL=%d\n",
              bs::default_num_threads(),
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
              1
#else
              0
#endif
  );

  test_healthy_female_uroflowmetry_and_conservation();
  test_healthy_male_vs_elderly_bph_obstruction();
  test_rayleigh_plateau_breakup_and_axis_switching();
  test_low_weber_coanda_skin_attachment();
  test_3d_mesh_integrity_and_multithreaded_determinism();
  test_six_ergonomic_postures_and_seat_contact_biomechanics();
  test_standing_aimed_stream_steering_and_live_flow_conservation();
  test_foot_grounding_com_balance_hip_crease_and_finger_aiming();

  std::printf("[PASS] All urinary_flow_physics_test checks succeeded!\n");
  return 0;
}
