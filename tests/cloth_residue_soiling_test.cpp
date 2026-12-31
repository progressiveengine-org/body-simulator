// SPDX-License-Identifier: AGPL-3.0-only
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
#include "core/biofluid_catalog.h"
#include "core/parallel_for.h"
#include "physics/cloth_residue_soiling.h"
#include "physics/cloth_wetting_solver.h"

namespace {

using bs::BioFluidKind;
using bs::BioFluidStateMod;
using bs::anatomy::BoneMaterialKind;
using bs::anatomy::ProceduralBoneMesh;
using bs::physics::ClothEvaporationEnvironment;
using bs::physics::ClothResidueChannel;
using bs::physics::ClothResidueSoilingConfig;
using bs::physics::ClothResidueSoilingStats;
using bs::physics::ClothResidueSoilingSystem;
using bs::physics::ClothResidueVertexState;
using bs::physics::ClothSoilingOpticsSample;
using bs::physics::ClothSoilingRenderAttributes;
using bs::physics::ClothWettingConfig;
using bs::physics::ClothWettingSolver;
using bs::physics::DailyWearReport;
using bs::physics::DailyWearSpec;
using bs::physics::GarmentFiberDyeChemistry;
using bs::physics::GarmentSoilingProfileKind;
using bs::physics::GarmentWearZone;
using bs::physics::LaundryWashReport;
using bs::physics::LaundryWashSpec;
using bs::physics::SurfaceContactSoilingReport;
using bs::physics::SurfaceSoilingContactSpec;
using bs::physics::TextilePresetKind;
using bs::physics::TextileWettingMaterial;
using bs::physics::cloth_residue_channel_name;
using bs::physics::evaluate_biofluid_residue_spec;
using bs::physics::evaluate_soiled_cloth_optics;
using bs::physics::kClothResidueChannelCount;
using bs::physics::kClothResidueMassChannelCount;
using bs::physics::make_fiber_dye_chemistry;
using bs::physics::make_textile_wetting_material;

constexpr float kPi = 3.14159265358979323846f;

void require(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] cloth_residue_soiling_test: %s\n", msg);
    std::exit(1);
  }
}

/// Builds a horizontal rectangular textile patch in the X-Z plane at elevation `y_m`.
ProceduralBoneMesh make_flat_cloth_patch(
    int nx, int nz, float width_m, float depth_m, float y_m) {
  ProceduralBoneMesh m{};
  m.name = "Test_CottonPatch";
  m.material = BoneMaterialKind::ClothLayer1Shirt;
  const size_t nv = static_cast<size_t>((nx + 1) * (nz + 1));
  m.positions.reserve(nv * 3u);
  m.normals.reserve(nv * 3u);
  m.vertex_uv.reserve(nv * 2u);
  m.vertex_ao.assign(nv, 255u);

  for (int j = 0; j <= nz; ++j) {
    const float v = static_cast<float>(j) / static_cast<float>(nz);
    const float z = (v - 0.5f) * depth_m;
    for (int i = 0; i <= nx; ++i) {
      const float u = static_cast<float>(i) / static_cast<float>(nx);
      const float x = (u - 0.5f) * width_m;
      m.positions.push_back(x);
      m.positions.push_back(y_m);
      m.positions.push_back(z);
      m.normals.push_back(0.0f);
      m.normals.push_back(1.0f);
      m.normals.push_back(0.0f);
      m.vertex_uv.push_back(u);
      m.vertex_uv.push_back(v);
    }
  }
  for (int j = 0; j < nz; ++j) {
    for (int i = 0; i < nx; ++i) {
      const uint32_t a = static_cast<uint32_t>(j * (nx + 1) + i);
      const uint32_t b = a + 1u;
      const uint32_t c = static_cast<uint32_t>((j + 1) * (nx + 1) + i);
      const uint32_t d = c + 1u;
      m.indices.push_back(a);
      m.indices.push_back(d);
      m.indices.push_back(b);
      m.indices.push_back(a);
      m.indices.push_back(c);
      m.indices.push_back(d);
    }
  }
  return m;
}

/// Builds a parametric 3D cotton panties garment mesh (waistband top, tapered crotch gusset bottom).
ProceduralBoneMesh make_cotton_panties_mesh(int nu, int nv_seg) {
  ProceduralBoneMesh m{};
  m.name = "Test_DarkNavyCottonPanties";
  m.material = BoneMaterialKind::ClothLayer0Cotton;
  const size_t nv = static_cast<size_t>((nu + 1) * (nv_seg + 1));
  m.positions.reserve(nv * 3u);
  m.normals.reserve(nv * 3u);
  m.vertex_uv.reserve(nv * 2u);
  m.vertex_ao.assign(nv, 240u);

  for (int j = 0; j <= nv_seg; ++j) {
    const float v = static_cast<float>(j) / static_cast<float>(nv_seg);  // 0=gusset bottom, 1=waistband top
    const float y = -0.14f + v * 0.24f;
    // Narrow gusset (~6.5 cm) at bottom flaring out to hip/waist width (~34 cm) at top.
    const float half_w = 0.032f + 0.138f * std::pow(v, 0.72f);
    const float half_d = 0.055f + 0.048f * std::pow(v, 0.60f);
    for (int i = 0; i <= nu; ++i) {
      const float u = static_cast<float>(i) / static_cast<float>(nu);
      const float theta = u * 2.0f * kPi;
      const float x = half_w * std::sin(theta);
      const float z = half_d * std::cos(theta);
      m.positions.push_back(x);
      m.positions.push_back(y);
      m.positions.push_back(z);
      const float nx = std::sin(theta);
      const float nz = std::cos(theta);
      m.normals.push_back(nx);
      m.normals.push_back(v < 0.15f ? -0.45f : 0.0f);
      m.normals.push_back(nz);
      m.vertex_uv.push_back(u);
      m.vertex_uv.push_back(v);
    }
  }
  for (int j = 0; j < nv_seg; ++j) {
    for (int i = 0; i < nu; ++i) {
      const uint32_t a = static_cast<uint32_t>(j * (nu + 1) + i);
      const uint32_t b = a + 1u;
      const uint32_t c = static_cast<uint32_t>((j + 1) * (nu + 1) + i);
      const uint32_t d = c + 1u;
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

/// Builds a draped garment mesh lowered onto a floor plane so bottom vertices contact y <= floor_y + 0.012 m.
ProceduralBoneMesh make_dropped_garment_pile(int nx, int nz, float floor_y_m) {
  ProceduralBoneMesh m = make_flat_cloth_patch(nx, nz, 0.34f, 0.28f, floor_y_m);
  m.name = "Test_DroppedGarmentPile";
  const size_t nv = m.positions.size() / 3u;
  for (size_t i = 0u; i < nv; ++i) {
    const float x = m.positions[i * 3u];
    const float z = m.positions[i * 3u + 2u];
    // Half of the cloth touches the floor directly; upper crumpled fold rises up to 4.2 cm above floor.
    const float fold = 0.5f * (1.0f + std::sin(x * 16.0f) * std::cos(z * 14.0f));
    const float y = floor_y_m + ((fold < 0.42f) ? 0.0015f : (0.018f + 0.024f * (fold - 0.42f) / 0.58f));
    m.positions[i * 3u + 1u] = y;
    m.normals[i * 3u] = 0.0f;
    m.normals[i * 3u + 1u] = (fold < 0.42f) ? -1.0f : 1.0f;
    m.normals[i * 3u + 2u] = 0.0f;
  }
  return m;
}

// ============================================================================
// Test 1: Evaporation Persistence, Coffee-Ring Halo & Crust Stiffening / Flex
// ============================================================================
void test_evaporation_coffee_ring_and_crust() {
  ProceduralBoneMesh patch = make_flat_cloth_patch(28, 28, 0.22f, 0.22f, 0.50f);
  const std::array<float, 3> dark_slate{0.14f, 0.17f, 0.22f};
  const GarmentFiberDyeChemistry chem = make_fiber_dye_chemistry(TextilePresetKind::CottonJersey, &dark_slate);

  ClothResidueSoilingSystem sys{};
  sys.set_thread_count(1u);
  require(sys.attach_cloth_mesh(patch, chem, GarmentSoilingProfileKind::ShirtOrTop),
          "Test 1: attach_cloth_mesh failed");

  // Deposit a circular wet sweat + mucin solution patch (R = 0.055 m, V = 2.6 mL, 2.2% solute).
  const std::array<float, 3> ctr{0.0f, 0.50f, 0.0f};
  const float patch_r = 0.055f;
  const float vol_m3 = 2.6e-6f;
  const float rho = 1008.0f;
  const float solute_frac = 0.022f;
  std::array<float, kClothResidueMassChannelCount> weights{};
  weights[static_cast<size_t>(ClothResidueChannel::SweatSaltUrea)] = 0.42f;
  weights[static_cast<size_t>(ClothResidueChannel::MucinProteinFilm)] = 0.58f;

  require(sys.deposit_solution_patch(ctr, patch_r, vol_m3, rho, solute_frac, weights, 0.88f),
          "Test 1: deposit_solution_patch failed");

  const double expected_solute_ug =
      static_cast<double>(vol_m3) * static_cast<double>(rho) * static_cast<double>(solute_frac) * 1.0e9;
  const ClothResidueSoilingStats wet_stats = sys.compute_stats();
  require(wet_stats.max_wetness_01 > 0.20f, "Test 1: cloth must start wet");
  require(std::fabs(wet_stats.total_solute_on_cloth_ug - expected_solute_ug) < 1e-6,
          "Test 1: initial deposited solute must match exact mass");

  // Dry completely over 6 simulated hours (12 x 1800 s macro steps) until wetness == 0.0.
  ClothEvaporationEnvironment env{};
  env.ambient_temp_c = 24.0f;
  env.relative_humidity_01 = 0.38f;
  env.airflow_m_s = 0.25f;
  env.coffee_ring_strength_01 = 0.90f;
  for (int k = 0; k < 12; ++k) {
    sys.step_evaporation_and_deposition(1800.0f, env);
  }

  const ClothResidueSoilingStats dry_stats = sys.compute_stats();
  const double total_dry_ug =
      dry_stats.total_dry_mass_ug[static_cast<size_t>(ClothResidueChannel::SweatSaltUrea)] +
      dry_stats.total_dry_mass_ug[static_cast<size_t>(ClothResidueChannel::MucinProteinFilm)];
  const double total_diss_ug =
      dry_stats.total_dissolved_mass_ug[static_cast<size_t>(ClothResidueChannel::SweatSaltUrea)] +
      dry_stats.total_dissolved_mass_ug[static_cast<size_t>(ClothResidueChannel::MucinProteinFilm)];
  const double err_ug = std::fabs(total_dry_ug - expected_solute_ug);

  require(dry_stats.max_wetness_01 == 0.0f, "Test 1: cloth must reach complete dryness wetness == 0.0");
  require(total_diss_ug < 1e-12, "Test 1: zero dissolved mass must remain when dry");
  require(err_ug < 1e-6, "Test 1: 100% solute mass must persist dry on fabric (err < 1e-6 ug)");
  require(dry_stats.mass_conservation_error_ug < 1e-6, "Test 1: conservation ledger error < 1e-6 ug");

  // Compare radial areal dry density: interior (r <= 0.42*R) vs perimeter coffee-ring rim (0.62*R <= r <= 0.96*R).
  double int_mass = 0.0, int_area = 0.0;
  double rim_mass = 0.0, rim_area = 0.0;
  float max_rim_halo = 0.0f;
  float max_crust_before_flex = 1.0f;
  for (uint32_t i = 0u; i < static_cast<uint32_t>(sys.vertex_count()); ++i) {
    const float x = patch.positions[i * 3u];
    const float z = patch.positions[i * 3u + 2u];
    const float r = std::sqrt(x * x + z * z);
    const ClothResidueVertexState v = sys.sample_vertex(i);
    const double acm2 = static_cast<double>(sys.vertex_area_m2()[i]) * 1.0e4;
    const double dm = static_cast<double>(v.total_dry_mass_ug_cm2()) * acm2;
    if (r <= 0.42f * patch_r) {
      int_mass += dm;
      int_area += acm2;
    } else if (r >= 0.62f * patch_r && r <= 0.96f * patch_r) {
      rim_mass += dm;
      rim_area += acm2;
      max_rim_halo = std::max(max_rim_halo, v.coffee_ring_rim_01);
    }
    max_crust_before_flex = std::max(max_crust_before_flex, v.crust_stiffness_multiplier);
  }
  const double int_dens = int_mass / std::max(1e-9, int_area);
  const double rim_dens = rim_mass / std::max(1e-9, rim_area);
  const double rim_ratio = rim_dens / std::max(1e-9, int_dens);

  require(rim_dens > 1.15 * int_dens, "Test 1: coffee-ring perimeter density must exceed 1.15 * interior");
  require(max_rim_halo > 0.20f, "Test 1: perimeter tide-mark coffee_ring_rim_01 must be elevated");
  require(max_crust_before_flex > 1.60f && max_crust_before_flex <= 4.50f,
          "Test 1: dried protein must raise crust_stiffness_multiplier > 1.6x");

  // Mechanical flexing partially softens dried crust while strictly conserving solute mass.
  sys.apply_mechanical_flex_softening(0.85f, 4u);
  const ClothResidueSoilingStats flexed_stats = sys.compute_stats();
  require(flexed_stats.max_crust_stiffness_multiplier < max_crust_before_flex * 0.85f,
          "Test 1: mechanical flexing must soften crust stiffness");
  require(flexed_stats.max_crust_stiffness_multiplier > 1.15f,
          "Test 1: flexing must only partially soften crust (residual stiffness persists)");
  require(std::fabs(flexed_stats.total_solute_on_cloth_ug - expected_solute_ug) < 1e-6,
          "Test 1: flexing must conserve 100% solute mass");

  // Verify idempotent mesh export and live ClothWettingSolver coupling.
  require(sys.apply_soiling_to_mesh(patch), "Test 1: apply_soiling_to_mesh failed");
  const std::vector<uint8_t> ao_once = patch.vertex_ao;
  require(sys.apply_soiling_to_mesh(patch), "Test 1: second apply_soiling_to_mesh failed");
  require(patch.vertex_ao == ao_once, "Test 1: apply_soiling_to_mesh must be idempotent");

  // Quick live ClothWettingSolver coupling smoke verification.
  ClothWettingConfig wcfg{};
  wcfg.enable_evaporation = true;
  wcfg.evaporation_scale = 8.0f;
  ClothWettingSolver wsolver(wcfg);
  wsolver.set_thread_count(1u);
  const TextileWettingMaterial wmat = make_textile_wetting_material(TextilePresetKind::CottonJersey);
  require(wsolver.attach_cloth_mesh(patch, wmat), "Test 1: ClothWettingSolver attach failed");
  const uint32_t sp_sweat = wsolver.register_fluid_kind(BioFluidKind::EccrineSweat);
  require(wsolver.deposit_at_point(ctr, 0.040f, 1.2e-6f, sp_sweat), "Test 1: wetting deposit failed");
  ClothResidueSoilingSystem coupled{};
  coupled.set_thread_count(1u);
  require(coupled.attach_cloth_mesh(patch, wmat, GarmentSoilingProfileKind::ShirtOrTop, &dark_slate),
          "Test 1: coupled attach failed");
  coupled.register_wetting_species(sp_sweat, BioFluidKind::EccrineSweat);
  coupled.step_evaporation_and_deposition(1.0f, env, &wsolver);
  wsolver.step(120.0f);
  coupled.step_evaporation_and_deposition(120.0f, env, &wsolver);
  const ClothResidueSoilingStats cstats = coupled.compute_stats();
  require(cstats.total_dry_mass_ug[static_cast<size_t>(ClothResidueChannel::SweatSaltUrea)] > 10.0,
          "Test 1: ClothWettingSolver coupled evaporation must precipitate persistent sweat salt");
  require(cstats.mass_conservation_error_ug < 1e-6, "Test 1: coupled mass conservation error < 1e-6 ug");

  std::printf(
      "[PASS] Test 1 (Evaporation, Coffee-Ring & Crust): expected=%.2f ug dry=%.2f ug err=%.2e ug | "
      "interior=%.1f rim=%.1f ug/cm2 (ratio=%.2fx, halo=%.2f) | crust=%.2fx -> flexed=%.2fx\n",
      expected_solute_ug, total_dry_ug, err_ug, int_dens, rim_dens, rim_ratio,
      max_rim_halo, max_crust_before_flex, flexed_stats.max_crust_stiffness_multiplier);
}

// ============================================================================
// Test 2: Floor Drop Dirt Transfer (Dry vs Wet Pickup & Persistence)
// ============================================================================
void test_floor_drop_dirt_transfer() {
  const float floor_y = 0.0f;
  ProceduralBoneMesh dry_pile = make_dropped_garment_pile(24, 20, floor_y);
  ProceduralBoneMesh wet_pile = dry_pile;
  const std::array<float, 3> light_gray{0.82f, 0.82f, 0.80f};
  const GarmentFiberDyeChemistry chem = make_fiber_dye_chemistry(TextilePresetKind::CottonJersey, &light_gray);

  ClothResidueSoilingSystem dry_sys{};
  ClothResidueSoilingSystem wet_sys{};
  dry_sys.set_thread_count(1u);
  wet_sys.set_thread_count(1u);
  require(dry_sys.attach_cloth_mesh(dry_pile, chem, GarmentSoilingProfileKind::ShirtOrTop),
          "Test 2: dry attach failed");
  require(wet_sys.attach_cloth_mesh(wet_pile, chem, GarmentSoilingProfileKind::ShirtOrTop),
          "Test 2: wet attach failed");

  // Saturate wet garment cleanly with pure water (zero water solute, pure wetness_01 ~ 0.95).
  require(wet_sys.deposit_biofluid_patch({0.0f, floor_y, 0.0f}, 0.30f, 1.2e-4f, BioFluidKind::Water),
          "Test 2: wet garment water deposit failed");
  require(wet_sys.compute_stats().mean_wetness_01 > 0.75f, "Test 2: wet garment must be heavily wet");

  SurfaceSoilingContactSpec fspec{};
  fspec.floor_y_m = floor_y;
  fspec.contact_band_m = 0.012f;
  fspec.floor_dust_load_01 = 0.75f;
  fspec.floor_moisture_01 = 0.0f;
  fspec.contact_duration_s = 8.0f;
  fspec.sliding_rub_01 = 0.30f;
  fspec.wet_pickup_multiplier = 3.0f;

  const SurfaceContactSoilingReport dry_rep = dry_sys.apply_floor_or_surface_soiling(fspec);
  const SurfaceContactSoilingReport wet_rep = wet_sys.apply_floor_or_surface_soiling(fspec);

  require(dry_rep.contacting_vertex_count > 50u && dry_rep.contacting_vertex_count == wet_rep.contacting_vertex_count,
          "Test 2: identical floor contact vertex count expected");
  require(dry_rep.dust_transferred_ug > 1000.0, "Test 2: dry garment must pick up floor dust");
  const double ratio = wet_rep.dust_transferred_ug / std::max(1e-9, dry_rep.dust_transferred_ug);
  require(ratio > 2.20, "Test 2: wet garment must pick up > 2.2x more floor dust than dry garment");

  // Lift garment off the floor (walk away, y += 1.1 m) and dry completely: dirt MUST persist!
  for (size_t i = 0u; i < wet_pile.positions.size(); i += 3u) {
    wet_pile.positions[i + 1u] += 1.10f;
  }
  require(wet_sys.update_cloth_positions(wet_pile), "Test 2: update_cloth_positions failed");
  ClothEvaporationEnvironment env{};
  env.evaporation_rate_scale = 2.0f;
  for (int k = 0; k < 8; ++k) wet_sys.step_evaporation_and_deposition(1800.0f, env);

  const ClothResidueSoilingStats after_pickup = wet_sys.compute_stats();
  const double persisted_dust =
      after_pickup.total_dry_mass_ug[static_cast<size_t>(ClothResidueChannel::DustFloorChalk)];
  require(after_pickup.max_wetness_01 == 0.0f, "Test 2: picked-up garment should dry completely");
  require(std::fabs(persisted_dust - wet_rep.dust_transferred_ug) < 1e-6,
          "Test 2: picked-up floor dust must persist 100% after lifting and drying");

  // Verify non-contacting upper folds received zero dust.
  uint32_t clean_upper_count = 0u;
  for (uint32_t i = 0u; i < static_cast<uint32_t>(wet_sys.vertex_count()); ++i) {
    if (dry_pile.positions[i * 3u + 1u] > floor_y + 0.015f) {
      const float d = wet_sys.sample_vertex(i).dry_mass_ug_cm2[static_cast<size_t>(ClothResidueChannel::DustFloorChalk)];
      require(d == 0.0f, "Test 2: non-contacting elevated fold must remain dust-free");
      ++clean_upper_count;
    }
  }
  require(clean_upper_count > 50u, "Test 2: must have non-contacting elevated vertices");

  std::printf(
      "[PASS] Test 2 (Floor Drop Dirt Transfer): contacts=%u | dry=%.1f ug vs wet=%.1f ug "
      "(ratio=%.2fx) | persisted_after_pickup=%.1f ug\n",
      dry_rep.contacting_vertex_count, dry_rep.dust_transferred_ug,
      wet_rep.dust_transferred_ug, ratio, persisted_dust);
}

// ============================================================================
// Test 3: Blood Oxidation, Hot-vs-Cold Wash Fixation & Sebum Detergent Chemistry
// ============================================================================
void test_blood_oxidation_and_wash_chemistry() {
  ProceduralBoneMesh patch = make_flat_cloth_patch(16, 16, 0.16f, 0.16f, 0.40f);
  const std::array<float, 3> white_cotton{0.92f, 0.91f, 0.89f};
  const GarmentFiberDyeChemistry chem = make_fiber_dye_chemistry(TextilePresetKind::CottonJersey, &white_cotton);

  // Branch A: Fresh blood -> 12h oxidation check -> 60 C hot wash (thermally fixes!).
  ClothResidueSoilingSystem hot_blood{};
  ClothResidueSoilingSystem cold_blood{};
  hot_blood.set_thread_count(1u);
  cold_blood.set_thread_count(1u);
  require(hot_blood.attach_cloth_mesh(patch, chem, GarmentSoilingProfileKind::MedicalGauze),
          "Test 3: hot_blood attach failed");
  require(cold_blood.attach_cloth_mesh(patch, chem, GarmentSoilingProfileKind::MedicalGauze),
          "Test 3: cold_blood attach failed");

  const std::array<float, 3> ctr{0.0f, 0.40f, 0.0f};
  require(hot_blood.deposit_biofluid_patch(ctr, 0.045f, 1.4e-6f, BioFluidKind::BloodArterial),
          "Test 3: blood deposit A failed");
  require(cold_blood.deposit_biofluid_patch(ctr, 0.045f, 1.4e-6f, BioFluidKind::BloodArterial),
          "Test 3: blood deposit B failed");

  // Locate center vertex for direct RGB oxidation tracking.
  const uint32_t center_v = static_cast<uint32_t>(8 * 17 + 8);
  const ClothSoilingOpticsSample fresh_opt = hot_blood.sample_vertex_optics(center_v);
  require(fresh_opt.effective_albedo_rgb[0] > fresh_opt.effective_albedo_rgb[1] * 3.0f,
          "Test 3: fresh arterial blood must appear bright crimson (R >> G)");

  // Oxidize over 12 hours in air -> darker rust-brown/mahogany, matte roughness near 0.78.
  hot_blood.advance_oxidation_hours(12.0f);
  const ClothResidueVertexState aged_v = hot_blood.sample_vertex(center_v);
  const ClothSoilingOpticsSample aged_opt = hot_blood.sample_vertex_optics(center_v);
  require(aged_v.blood_oxidation_01 > 0.70f, "Test 3: 12h blood oxidation must exceed 0.70");
  require(aged_opt.effective_albedo_rgb[0] < fresh_opt.effective_albedo_rgb[0] * 0.70f,
          "Test 3: oxidized blood must darken substantially in red channel");

  // Wash fresh blood in HOT 60 C water WITHOUT cold pre-rinse -> thermally denatures & fixes (>35% remains!).
  ClothResidueSoilingSystem fresh_hot{};
  fresh_hot.set_thread_count(1u);
  require(fresh_hot.attach_cloth_mesh(patch, chem, GarmentSoilingProfileKind::ShirtOrTop),
          "Test 3: fresh_hot attach failed");
  require(fresh_hot.deposit_biofluid_patch(ctr, 0.045f, 1.4e-6f, BioFluidKind::BloodArterial),
          "Test 3: fresh_hot deposit failed");

  LaundryWashSpec hot_wash{};
  hot_wash.water_temp_c = 60.0f;
  hot_wash.detergent_01 = 1.0f;
  hot_wash.enzymatic_stain_remover_01 = 0.5f;
  hot_wash.agitation_01 = 0.70f;
  hot_wash.duration_min = 40.0f;
  hot_wash.cold_pre_rinse = false;
  const LaundryWashReport hot_rep = fresh_hot.wash_garment(hot_wash);

  const size_t hb = static_cast<size_t>(ClothResidueChannel::BloodHemoglobin);
  const double hot_remain_frac = hot_rep.post_wash_mass_ug[hb] / std::max(1e-9, hot_rep.pre_wash_mass_ug[hb]);
  require(hot_rep.mean_blood_thermal_fixation_after > 0.65f,
          "Test 3: 60 C hot wash must thermally fix hemoglobin (fixation > 0.65)");
  require(hot_remain_frac > 0.35,
          "Test 3: 60 C hot wash without pre-rinse must leave > 35% stubborn blood shadow");

  // Wash fresh blood + sweat + urine + dust + mucin in COLD 20 C + detergent + enzymes!
  require(cold_blood.deposit_biofluid_patch(ctr, 0.045f, 1.0e-6f, BioFluidKind::EccrineSweat),
          "Test 3: cold sweat deposit failed");
  require(cold_blood.deposit_biofluid_patch(ctr, 0.045f, 1.0e-6f, BioFluidKind::Urine),
          "Test 3: cold urine deposit failed");
  require(cold_blood.deposit_biofluid_patch(ctr, 0.045f, 1.0e-6f, BioFluidKind::Saliva),
          "Test 3: cold mucin deposit failed");
  require(cold_blood.deposit_dry_residue_vertex(center_v, ClothResidueChannel::DustFloorChalk, 95.0f),
          "Test 3: cold dust deposit failed");

  LaundryWashSpec cold_enz{};
  cold_enz.water_temp_c = 20.0f;
  cold_enz.detergent_01 = 1.0f;
  cold_enz.enzymatic_stain_remover_01 = 1.0f;
  cold_enz.agitation_01 = 0.78f;
  cold_enz.duration_min = 40.0f;
  const LaundryWashReport cold_rep = cold_blood.wash_garment(cold_enz);

  require(cold_rep.mean_blood_thermal_fixation_after < 0.01f,
          "Test 3: 20 C cold wash must cause zero thermal blood fixation");
  require(cold_rep.removal_fraction_01[hb] > 0.85f,
          "Test 3: 20 C cold enzymatic wash must remove > 85% fresh blood");
  require(cold_rep.removal_fraction_01[static_cast<size_t>(ClothResidueChannel::SweatSaltUrea)] > 0.92f,
          "Test 3: cold enzymatic wash must remove > 92% sweat salt");
  require(cold_rep.removal_fraction_01[static_cast<size_t>(ClothResidueChannel::UrineUrochrome)] > 0.92f,
          "Test 3: cold enzymatic wash must remove > 92% urine");
  require(cold_rep.removal_fraction_01[static_cast<size_t>(ClothResidueChannel::MucinProteinFilm)] > 0.92f,
          "Test 3: cold enzymatic wash must remove > 92% mucin protein");
  require(cold_rep.removal_fraction_01[static_cast<size_t>(ClothResidueChannel::DustFloorChalk)] > 0.92f,
          "Test 3: cold enzymatic wash must remove > 92% dust");

  // Sebum hydrophobic lipid test: plain water rinse (detergent = 0) vs warm detergent (detergent = 1).
  ClothResidueSoilingSystem seb_plain{};
  ClothResidueSoilingSystem seb_det{};
  seb_plain.set_thread_count(1u);
  seb_det.set_thread_count(1u);
  require(seb_plain.attach_cloth_mesh(patch, chem, GarmentSoilingProfileKind::ShirtOrTop),
          "Test 3: seb_plain attach failed");
  require(seb_det.attach_cloth_mesh(patch, chem, GarmentSoilingProfileKind::ShirtOrTop),
          "Test 3: seb_det attach failed");
  require(seb_plain.deposit_biofluid_patch(ctr, 0.045f, 3.5e-7f, BioFluidKind::Sebum),
          "Test 3: seb_plain deposit failed");
  require(seb_det.deposit_biofluid_patch(ctr, 0.045f, 3.5e-7f, BioFluidKind::Sebum),
          "Test 3: seb_det deposit failed");

  LaundryWashSpec plain_rinse{};
  plain_rinse.water_temp_c = 30.0f;
  plain_rinse.detergent_01 = 0.0f;
  plain_rinse.enzymatic_stain_remover_01 = 0.0f;
  plain_rinse.agitation_01 = 0.65f;
  plain_rinse.duration_min = 35.0f;

  LaundryWashSpec warm_det{};
  warm_det.water_temp_c = 40.0f;
  warm_det.detergent_01 = 1.0f;
  warm_det.enzymatic_stain_remover_01 = 0.35f;
  warm_det.agitation_01 = 0.72f;
  warm_det.duration_min = 40.0f;

  const LaundryWashReport plain_rep = seb_plain.wash_garment(plain_rinse);
  const LaundryWashReport det_rep = seb_det.wash_garment(warm_det);
  const size_t seb = static_cast<size_t>(ClothResidueChannel::SebumSkinLipid);
  const double seb_plain_remain = plain_rep.post_wash_mass_ug[seb] / std::max(1e-9, plain_rep.pre_wash_mass_ug[seb]);
  const double seb_det_removed = det_rep.removal_fraction_01[seb];

  require(seb_plain_remain > 0.60, "Test 3: plain water rinse must leave > 60% hydrophobic sebum behind");
  require(seb_det_removed > 0.88, "Test 3: warm detergent wash must strip > 88% sebum lipid");

  std::printf(
      "[PASS] Test 3 (Blood Oxidation & Wash Chemistry): fresh_R=%.2f -> 12h_R=%.2f (ox=%.2f) | "
      "60C_fix=%.2f remain=%.1f%% vs 20C_enz_rem=%.1f%% | sebum_plain_remain=%.1f%% vs det_rem=%.1f%%\n",
      fresh_opt.effective_albedo_rgb[0], aged_opt.effective_albedo_rgb[0], aged_v.blood_oxidation_01,
      hot_rep.mean_blood_thermal_fixation_after, hot_remain_frac * 100.0,
      cold_rep.removal_fraction_01[hb] * 100.0f, seb_plain_remain * 100.0, seb_det_removed * 100.0);
}

// ============================================================================
// Test 4: Daily Wear Cotton Gusset & Edition-Guarded Acidic Dye Bleaching
// ============================================================================
void test_daily_wear_cotton_gusset_and_edition() {
  ProceduralBoneMesh panties = make_cotton_panties_mesh(24, 18);
  const std::array<float, 3> dark_navy{0.08f, 0.11f, 0.22f};
  const GarmentFiberDyeChemistry chem = make_fiber_dye_chemistry(TextilePresetKind::CottonJersey, &dark_navy);

  ClothResidueSoilingSystem sys{};
  sys.set_thread_count(1u);
  require(sys.attach_cloth_mesh(panties, chem, GarmentSoilingProfileKind::CottonUnderwearPanties),
          "Test 4: panties attach failed");

  // Verify automatic gusset classification on panties mesh.
  uint32_t gusset_count = 0u;
  uint32_t non_gusset_count = 0u;
  for (size_t i = 0u; i < sys.vertex_count(); ++i) {
    if (sys.vertex_zones()[i] == GarmentWearZone::GussetCrotch) ++gusset_count;
    else ++non_gusset_count;
  }
  require(gusset_count > 10u && non_gusset_count > 50u, "Test 4: gusset zone must be localized");

  // Simulate 14 hours daily wear for a 26-year-old adult (also verify <18 clamps strictly to 18).
  DailyWearSpec wear{};
  wear.duration_hours = 14.0f;
  wear.adult_age_years = 26.0f;
  wear.activity_level_01 = 0.35f;
  wear.ambient_temp_c = 23.0f;
  wear.dry_after_wear = true;
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  wear.physiological_discharge_01 = 0.65f;
  wear.secretion_ph = 4.10f;
  wear.enable_acidic_dye_bleaching = true;
  wear.biofluid_mod.estrogen_status_01 = 0.90f;
#endif

  const DailyWearReport wrep = sys.simulate_daily_wear_hours(wear);
  require(wrep.clamped_adult_age_years == 26.0f, "Test 4: adult age mismatch");
  require(wrep.gusset_mean_mucin_ug_cm2 > 20.0f, "Test 4: localized gusset MucinProteinFilm expected");
  require(wrep.gusset_mean_sebum_ug_cm2 > 20.0f, "Test 4: localized gusset SebumSkinLipid expected");
  require(wrep.max_crust_stiffness > 1.15f, "Test 4: dried gusset deposit must slightly stiffen fabric");

  // Compare gusset vs general non-gusset optical contrast & mucin localization.
  double g_mucin = 0.0, ng_mucin = 0.0;
  double g_vis = 0.0, ng_vis = 0.0;
  uint32_t gc = 0u, ngc = 0u;
  for (uint32_t i = 0u; i < static_cast<uint32_t>(sys.vertex_count()); ++i) {
    const ClothResidueVertexState v = sys.sample_vertex(i);
    const ClothSoilingOpticsSample opt = sys.sample_vertex_optics(i);
    const float m = v.dry_mass_ug_cm2[static_cast<size_t>(ClothResidueChannel::MucinProteinFilm)];
    if (sys.vertex_zones()[i] == GarmentWearZone::GussetCrotch) {
      g_mucin += m;
      g_vis += opt.stain_visibility_01;
      ++gc;
    } else if (sys.vertex_zones()[i] == GarmentWearZone::GeneralFabric) {
      ng_mucin += m;
      ng_vis += opt.stain_visibility_01;
      ++ngc;
    }
  }
  require((g_mucin / std::max(1u, gc)) > 4.0 * (ng_mucin / std::max(1u, ngc)),
          "Test 4: mucin deposit must be strongly localized to gusset zone");
  require((g_vis / std::max(1u, gc)) > (ng_vis / std::max(1u, ngc)) + 0.05,
          "Test 4: gusset must exhibit measurable optical contrast vs general fabric");

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  // Verify channel catalog includes AcidicDyeBleach01 in FULL edition.
  require(kClothResidueChannelCount == 8u, "Test 4 FULL: expected 8 channels");
  require(cloth_residue_channel_name(ClothResidueChannel::AcidicDyeBleach01) == "acidic_dye_bleach_01",
          "Test 4 FULL: AcidicDyeBleach01 slug mismatch");

  // Repeated wear + wash cycles build irreversible AcidicDyeBleach01 strictly in cotton gusset!
  LaundryWashSpec std_wash{};
  std_wash.water_temp_c = 30.0f;
  std_wash.detergent_01 = 1.0f;
  std_wash.enzymatic_stain_remover_01 = 0.85f;
  std_wash.agitation_01 = 0.72f;
  std_wash.duration_min = 40.0f;

  for (int cycle = 0; cycle < 6; ++cycle) {
    (void)sys.wash_garment(std_wash);
    (void)sys.simulate_daily_wear_hours(wear);
  }
  const ClothResidueSoilingStats pre_wash_stats = sys.compute_stats();
  require(pre_wash_stats.max_acidic_dye_bleach_01 > 0.18f,
          "Test 4 FULL: repeated acidic wear cycles must build visible AcidicDyeBleach01");

  const std::vector<float> bleach_before_wash = sys.acidic_dye_bleach_01();
  const LaundryWashReport wash_rep = sys.wash_garment(std_wash);
  const std::vector<float>& bleach_after_wash = sys.acidic_dye_bleach_01();

  require(wash_rep.mean_acidic_bleach_after == wash_rep.mean_acidic_bleach_before,
          "Test 4 FULL: mean acidic dye bleach must be strictly irreversible across washing");
  for (size_t i = 0u; i < sys.vertex_count(); ++i) {
    require(bleach_after_wash[i] == bleach_before_wash[i],
            "Test 4 FULL: per-vertex acidic_dye_bleach_01 must survive washing bit-for-bit");
  }
  // Confirm post-wash bleached gusset remains visibly lighter than clean dark-navy dye RGB.
  float max_bleached_luma = 0.0f;
  const float base_luma = 0.2126f * dark_navy[0] + 0.7152f * dark_navy[1] + 0.0722f * dark_navy[2];
  for (uint32_t i = 0u; i < static_cast<uint32_t>(sys.vertex_count()); ++i) {
    if (sys.gusset_weights_01()[i] > 0.75f) {
      const auto rgb = sys.effective_albedo_rgb()[i];
      max_bleached_luma = std::max(max_bleached_luma, 0.2126f * rgb[0] + 0.7152f * rgb[1] + 0.0722f * rgb[2]);
    }
  }
  require(max_bleached_luma > base_luma + 0.04f,
          "Test 4 FULL: irreversible acidic bleaching must permanently lighten dark cotton gusset");

  // Also check reproductive BioFluidKind presets evaluate cleanly in FULL edition.
  const auto sem = evaluate_biofluid_residue_spec(BioFluidKind::SeminalFluid);
  const auto men = evaluate_biofluid_residue_spec(BioFluidKind::MenstrualFluid);
  require(sem.solute_mass_fraction > 0.05f && men.solute_mass_fraction > 0.12f,
          "Test 4 FULL: reproductive residue specs must have calibrated non-volatile fractions");

  std::printf(
      "[PASS] Test 4 (Daily Wear Gusset & FULL Acidic Bleach): gusset_mucin=%.1f sebum=%.1f ug/cm2 | "
      "crust=%.2fx | 7-cycle max_bleach=%.3f (post_wash==pre_wash exact, luma %.3f -> %.3f)\n",
      wrep.gusset_mean_mucin_ug_cm2, wrep.gusset_mean_sebum_ug_cm2, wrep.max_crust_stiffness,
      pre_wash_stats.max_acidic_dye_bleach_01, base_luma, max_bleached_luma);
#else
  require(kClothResidueChannelCount == 7u, "Test 4 CENSORED: reproductive bleach channel must be absent");
  std::printf(
      "[PASS] Test 4 (Daily Wear Gusset, CENSORED edition): gusset_mucin=%.1f sebum=%.1f ug/cm2 | "
      "crust=%.2fx | reproductive channels strictly compiled out (kChannels=%zu)\n",
      wrep.gusset_mean_mucin_ug_cm2, wrep.gusset_mean_sebum_ug_cm2, wrep.max_crust_stiffness,
      kClothResidueChannelCount);
#endif

  // Verify strict adult age clamping [18..95].
  DailyWearSpec under_age = wear;
  under_age.adult_age_years = 10.0f;
  under_age.duration_hours = 1.0f;
  under_age.dry_after_wear = false;
  const DailyWearReport clamp_lo = sys.simulate_daily_wear_hours(under_age);
  require(clamp_lo.clamped_adult_age_years == 18.0f, "Test 4: ages below 18 must clamp to 18.0");
  DailyWearSpec over_age = wear;
  over_age.adult_age_years = 120.0f;
  over_age.duration_hours = 1.0f;
  over_age.dry_after_wear = false;
  const DailyWearReport clamp_hi = sys.simulate_daily_wear_hours(over_age);
  require(clamp_hi.clamped_adult_age_years == 95.0f, "Test 4: ages above 95 must clamp to 95.0");
}

// ============================================================================
// Test 5: Bit-Exact 1T vs 8T Multi-Threaded Parity
// ============================================================================
void test_multithreaded_1t_vs_8t_bit_exact() {
  ProceduralBoneMesh mesh = make_flat_cloth_patch(64, 64, 0.32f, 0.32f, 0.0f);
  const std::array<float, 3> navy{0.10f, 0.14f, 0.25f};
  const GarmentFiberDyeChemistry chem = make_fiber_dye_chemistry(TextilePresetKind::CottonJersey, &navy);

  auto run_pipeline = [&](uint32_t threads, double& elapsed_ms_out) -> ClothResidueSoilingSystem {
    ClothResidueSoilingSystem s{};
    s.set_thread_count(threads);
    require(s.attach_cloth_mesh(mesh, chem, GarmentSoilingProfileKind::CottonUnderwearPanties),
            "Test 5: attach failed");

    const auto t0 = std::chrono::steady_clock::now();
    require(s.deposit_biofluid_patch({0.0f, 0.0f, 0.0f}, 0.075f, 3.0e-6f, BioFluidKind::EccrineSweat),
            "Test 5: sweat deposit failed");
    require(s.deposit_biofluid_patch({0.03f, 0.0f, -0.02f}, 0.045f, 1.2e-6f, BioFluidKind::BloodArterial),
            "Test 5: blood deposit failed");

    ClothEvaporationEnvironment env{};
    env.coffee_ring_strength_01 = 0.90f;
    s.step_evaporation_and_deposition(7200.0f, env);

    SurfaceSoilingContactSpec fspec{};
    fspec.floor_y_m = 0.0f;
    fspec.contact_band_m = 0.015f;
    fspec.floor_dust_load_01 = 0.60f;
    (void)s.apply_floor_or_surface_soiling(fspec);

    DailyWearSpec wear{};
    wear.duration_hours = 10.0f;
    wear.adult_age_years = 32.0f;
    (void)s.simulate_daily_wear_hours(wear, env);

    s.apply_mechanical_flex_softening(0.70f, 3u);

    LaundryWashSpec wash{};
    wash.water_temp_c = 55.0f;
    wash.detergent_01 = 0.80f;
    wash.enzymatic_stain_remover_01 = 0.40f;
    wash.duration_min = 30.0f;
    (void)s.wash_garment(wash);

    const auto t1 = std::chrono::steady_clock::now();
    elapsed_ms_out = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return s;
  };

  double ms_1t = 0.0;
  double ms_8t = 0.0;
  ClothResidueSoilingSystem s1 = run_pipeline(1u, ms_1t);
  ClothResidueSoilingSystem s8 = run_pipeline(8u, ms_8t);

  require(s1.vertex_count() == s8.vertex_count() && s1.vertex_count() == 4225u, "Test 5: vertex count mismatch");
  for (uint32_t i = 0u; i < static_cast<uint32_t>(s1.vertex_count()); ++i) {
    const ClothResidueVertexState v1 = s1.sample_vertex(i);
    const ClothResidueVertexState v8 = s8.sample_vertex(i);
    require(std::memcmp(&v1, &v8, sizeof(ClothResidueVertexState)) == 0,
            "Test 5: ClothResidueVertexState must be bit-exact between 1T and 8T");
  }
  const ClothSoilingRenderAttributes a1 = s1.extract_soiling_render_attributes();
  const ClothSoilingRenderAttributes a8 = s8.extract_soiling_render_attributes();
  require(a1.effective_albedo_rgb == a8.effective_albedo_rgb, "Test 5: albedo RGB must be bit-exact 1T vs 8T");
  require(a1.effective_roughness == a8.effective_roughness, "Test 5: roughness must be bit-exact 1T vs 8T");
  require(a1.effective_bending_scale == a8.effective_bending_scale, "Test 5: bending scale must be bit-exact 1T vs 8T");
  require(a1.packed_rgba8 == a8.packed_rgba8, "Test 5: packed RGBA8 must be bit-exact 1T vs 8T");

  std::printf(
      "[PASS] Test 5 (1T vs 8T Bit-Exact Parity, nv=%zu): 1T=%.2f ms, 8T=%.2f ms (hw_threads=%zu, 0 bit diffs)\n",
      s1.vertex_count(), ms_1t, ms_8t, bs::default_num_threads());
}

}  // namespace

int main() {
  test_evaporation_coffee_ring_and_crust();
  test_floor_drop_dirt_transfer();
  test_blood_oxidation_and_wash_chemistry();
  test_daily_wear_cotton_gusset_and_edition();
  test_multithreaded_1t_vs_8t_bit_exact();
  std::printf("[ALL PASS] cloth_residue_soiling_test (BS_EDITION_FULL=%d)\n",
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
              1
#else
              0
#endif
  );
  return 0;
}
