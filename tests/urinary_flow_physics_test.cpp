// SPDX-License-Identifier: AGPL-3.0-only
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <unordered_map>
#include <vector>

#include "anatomy/biofluid_cavity_system.h"
#include "anatomy/skeleton_mesh.h"
#include "core/biofluid_catalog.h"
#include "core/parallel_for.h"
#include "physics/biofluid_pbf_solver.h"
#include "physics/urinary_flow_physics.h"

namespace {

using bs::physics::BioFluidMeshElementKind;
using bs::physics::BioFluidRenderMesh;
using bs::physics::BioFluidSurfaceMesh;
using bs::physics::JetFlowRegime;
using bs::physics::SurfaceWetnessField;
using bs::physics::UrinaryFlowEngine;
using bs::physics::UrinaryJetNode;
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

  std::printf("[PASS] All urinary_flow_physics_test checks succeeded!\n");
  return 0;
}
