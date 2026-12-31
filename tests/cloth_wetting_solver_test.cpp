// SPDX-License-Identifier: AGPL-3.0-only
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

#include "anatomy/skeleton_mesh.h"
#include "core/biofluid_catalog.h"
#include "core/parallel_for.h"
#include "physics/biofluid_pbf_solver.h"
#include "physics/cloth_wetting_solver.h"

namespace {

using bs::anatomy::BoneMaterialKind;
using bs::anatomy::ProceduralBoneMesh;
using bs::physics::BioFluidPreset;
using bs::physics::BioFluidRheology;
using bs::physics::BioFluidSolver;
using bs::physics::BioFluidSolverConfig;
using bs::physics::BioFluidSurfaceMesh;
using bs::physics::BioFluidVolumeStats;
using bs::physics::ClothLiquidOpticsProps;
using bs::physics::ClothLiquidSource;
using bs::physics::ClothWetOpticsSample;
using bs::physics::ClothWetnessRenderAttributes;
using bs::physics::ClothWettingConfig;
using bs::physics::ClothWettingSolver;
using bs::physics::ClothWettingStats;
using bs::physics::FastForwardReport;
using bs::physics::GarmentPeelConfig;
using bs::physics::GarmentPeelStepReport;
using bs::physics::SurfaceWetnessField;
using bs::physics::TextilePresetKind;
using bs::physics::TextileWettingMaterial;
using bs::physics::evaluate_laplace_cling_pressure_pa;
using bs::physics::evaluate_wet_cloth_optics;
using bs::physics::make_biofluid_rheology;
using bs::physics::make_textile_wetting_material;

constexpr float kPi = 3.14159265358979323846f;

void require(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] cloth_wetting_solver_test: %s\n", msg);
    std::exit(1);
  }
}

/// Builds a horizontal rectangular textile patch in the X-Z plane.
/// UV mapping: U along +X (weft when `uv_warp_along_u == false`), V along +Z (warp).
ProceduralBoneMesh make_flat_textile_patch(
    int nx,
    int ny,
    float width_m,
    float height_m,
    float y_m,
    float tilt_z_deg = 0.0f) {
  ProceduralBoneMesh m{};
  m.name = "Test_FlatClothPatch";
  m.material = BoneMaterialKind::ClothLayer1Shirt;
  const float rad = tilt_z_deg * (kPi / 180.0f);
  const float cs = std::cos(rad);
  const float sn = std::sin(rad);

  const size_t nv = static_cast<size_t>((nx + 1) * (ny + 1));
  m.positions.reserve(nv * 3u);
  m.normals.reserve(nv * 3u);
  m.vertex_uv.reserve(nv * 2u);
  m.vertex_ao.assign(nv, 255u);

  for (int j = 0; j <= ny; ++j) {
    const float v = static_cast<float>(j) / static_cast<float>(ny);
    const float z0 = (v - 0.5f) * height_m;
    for (int i = 0; i <= nx; ++i) {
      const float u = static_cast<float>(i) / static_cast<float>(nx);
      const float x = (u - 0.5f) * width_m;
      const float y = y_m + z0 * sn;
      const float z = z0 * cs;
      m.positions.push_back(x);
      m.positions.push_back(y);
      m.positions.push_back(z);
      m.normals.push_back(0.0f);
      m.normals.push_back(cs);
      m.normals.push_back(-sn);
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

/// Parametric curved pelvic-to-thigh anatomical skin surface point and unit outward normal.
/// u in [-0.5, 0.5] (lateral X), v in [0, 1] (0 = lower thigh overhang, 1 = upper pelvis).
void eval_pelvic_thigh_surface(
    float u,
    float v,
    std::array<float, 3>& out_pos,
    std::array<float, 3>& out_nrm) noexcept {
  const float width_m = 0.22f;
  const float x = u * width_m;
  const float arch = 0.028f * std::cos(u * kPi);

  // Lower 10% of thigh curves gently inward to create a realistic overhang drip lip.
  float y = 0.34f + v * 0.40f;
  float z = 0.145f - v * 0.075f + arch;
  if (v < 0.10f) {
    const float t = (0.10f - v) / 0.10f;
    y -= 0.012f * t * t;
    z -= 0.032f * t * t;
  }
  out_pos = {x, y, z};

  // Finite-difference tangent cross product for exact outward normal.
  const float du = 0.002f;
  const float dv = 0.002f;
  const float u1 = u + du;
  const float v1 = std::min(1.0f, v + dv);
  const float v0 = std::max(0.0f, v - dv);

  auto eval_p = [&](float uu, float vv) noexcept -> std::array<float, 3> {
    const float xx = uu * width_m;
    const float aa = 0.028f * std::cos(uu * kPi);
    float yy = 0.34f + vv * 0.40f;
    float zz = 0.145f - vv * 0.075f + aa;
    if (vv < 0.10f) {
      const float tt = (0.10f - vv) / 0.10f;
      yy -= 0.012f * tt * tt;
      zz -= 0.032f * tt * tt;
    }
    return {xx, yy, zz};
  };

  const auto pu = eval_p(u1, v);
  const auto pv0 = eval_p(u, v0);
  const auto pv1 = eval_p(u, v1);
  const std::array<float, 3> tu{pu[0] - out_pos[0], pu[1] - out_pos[1], pu[2] - out_pos[2]};
  const std::array<float, 3> tv{pv1[0] - pv0[0], pv1[1] - pv0[1], pv1[2] - pv0[2]};
  // Cross(tu, tv) points outward (+Z, +Y on front thigh; downward -Y on lower overhang lip).
  const float nx = tu[1] * tv[2] - tu[2] * tv[1];
  const float ny = tu[2] * tv[0] - tu[0] * tv[2];
  const float nz = tu[0] * tv[1] - tu[1] * tv[0];
  const float nl = std::sqrt(nx * nx + ny * ny + nz * nz);
  if (nl > 1e-8f) {
    out_nrm = {nx / nl, ny / nl, nz / nl};
  } else {
    out_nrm = {0.0f, 0.2f, 0.98f};
  }
}

BioFluidSurfaceMesh make_pelvic_thigh_body_mesh(uint32_t surface_id, int nx, int ny) {
  BioFluidSurfaceMesh m{};
  m.surface_id = surface_id;
  m.wettability_01 = 0.78f;
  m.porosity_01 = 0.0f;
  m.positions.reserve(static_cast<size_t>((nx + 1) * (ny + 1)));
  m.normals.reserve(static_cast<size_t>((nx + 1) * (ny + 1)));

  for (int j = 0; j <= ny; ++j) {
    const float v = static_cast<float>(j) / static_cast<float>(ny);
    for (int i = 0; i <= nx; ++i) {
      const float u = static_cast<float>(i) / static_cast<float>(nx) - 0.5f;
      std::array<float, 3> p{};
      std::array<float, 3> n{};
      eval_pelvic_thigh_surface(u, v, p, n);
      m.positions.push_back(p);
      m.normals.push_back(n);
    }
  }
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      const uint32_t a = static_cast<uint32_t>(j * (nx + 1) + i);
      const uint32_t b = a + 1u;
      const uint32_t c = static_cast<uint32_t>((j + 1) * (nx + 1) + i);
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

ProceduralBoneMesh make_draped_swimsuit_patch(
    int nx,
    int ny,
    float gap_offset_m,
    float v_min = 0.62f,
    float v_max = 0.96f) {
  ProceduralBoneMesh m{};
  m.name = "Clothing_ElastaneSwimsuitPatch";
  m.material = BoneMaterialKind::ModestyGarment;
  const size_t nv = static_cast<size_t>((nx + 1) * (ny + 1));
  m.positions.reserve(nv * 3u);
  m.normals.reserve(nv * 3u);
  m.vertex_uv.reserve(nv * 2u);
  m.vertex_ao.assign(nv, 255u);

  for (int j = 0; j <= ny; ++j) {
    const float tv = static_cast<float>(j) / static_cast<float>(ny);
    const float v = v_min + tv * (v_max - v_min);
    for (int i = 0; i <= nx; ++i) {
      const float tu = static_cast<float>(i) / static_cast<float>(nx);
      const float u = (tu - 0.5f) * 0.78f;
      std::array<float, 3> p{};
      std::array<float, 3> n{};
      eval_pelvic_thigh_surface(u, v, p, n);
      m.positions.push_back(p[0] + n[0] * gap_offset_m);
      m.positions.push_back(p[1] + n[1] * gap_offset_m);
      m.positions.push_back(p[2] + n[2] * gap_offset_m);
      m.normals.push_back(n[0]);
      m.normals.push_back(n[1]);
      m.normals.push_back(n[2]);
      m.vertex_uv.push_back(tu);
      m.vertex_uv.push_back(tv);
    }
  }
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      const uint32_t a = static_cast<uint32_t>(j * (nx + 1) + i);
      const uint32_t b = a + 1u;
      const uint32_t c = static_cast<uint32_t>((j + 1) * (nx + 1) + i);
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

// ============================================================================
// Test 1: Anisotropic Washburn Capillary Wicking & Volume Conservation
// ============================================================================
void test_anisotropic_washburn_wicking_and_conservation() {
  const ProceduralBoneMesh patch = make_flat_textile_patch(24, 24, 0.20f, 0.20f, 0.50f);
  const TextileWettingMaterial linen = make_textile_wetting_material(TextilePresetKind::LinenWoven);
  require(std::fabs((linen.permeability_warp_m2 / linen.permeability_weft_m2) - 1.60f) < 0.02f,
          "LinenWoven must have 1.6x warp/weft permeability anisotropy");

  ClothWettingConfig cfg{};
  cfg.enable_evaporation = false;
  cfg.uv_warp_along_u = false;  // +V = +Z (warp), +U = +X (weft)

  ClothWettingSolver water_solver(cfg);
  require(water_solver.attach_cloth_mesh(patch, linen), "attach_cloth_mesh failed for LinenWoven");

  const uint32_t sp_water = static_cast<uint32_t>(BioFluidPreset::AqueousWater);
  const float deposit_vol = 1.2e-6f;  // 1.2 mL
  require(water_solver.deposit_at_point({0.0f, 0.50f, 0.0f}, 0.012f, deposit_vol, sp_water),
          "deposit_at_point failed");

  size_t wet_before = 0u;
  for (float s : water_solver.saturation_01()) {
    if (s > 0.05f) ++wet_before;
  }

  for (int k = 0; k < 200; ++k) {
    water_solver.step(0.02f);
  }
  const ClothWettingStats st_water = water_solver.compute_stats();
  require(st_water.conservation_error_m3 < 1e-12,
          "Washburn capillary wicking must strictly conserve volume (<1e-12 m^3)");

  // Compute volume-weighted RMS spread along warp (+Z) vs weft (+X).
  double sum_v = 0.0;
  double sum_z2 = 0.0;
  double sum_x2 = 0.0;
  size_t wet_after = 0u;
  const auto& pos = water_solver.positions();
  const auto& vol = water_solver.liquid_volume_m3();
  const auto& ov = water_solver.overflow_volume_m3();
  const auto& sat = water_solver.saturation_01();
  for (size_t i = 0u; i < water_solver.vertex_count(); ++i) {
    const double v = static_cast<double>(vol[i]) + static_cast<double>(ov[i]);
    if (sat[i] > 0.05f) ++wet_after;
    sum_v += v;
    sum_x2 += v * static_cast<double>(pos[i][0]) * static_cast<double>(pos[i][0]);
    sum_z2 += v * static_cast<double>(pos[i][2]) * static_cast<double>(pos[i][2]);
  }
  const double rms_weft = std::sqrt(sum_x2 / std::max(1e-18, sum_v));
  const double rms_warp = std::sqrt(sum_z2 / std::max(1e-18, sum_v));
  const double aniso_ratio = rms_warp / std::max(1e-9, rms_weft);

  require(wet_after > wet_before * 3u, "Capillary wicking must spread liquid outward significantly");
  require(aniso_ratio > 1.12, "LinenWoven warp spread must exceed weft spread (K_warp > K_weft)");

  // Compare low-viscosity water against high-viscosity mucinous fluid.
  ClothWettingSolver mucin_solver(cfg);
  require(mucin_solver.attach_cloth_mesh(patch, linen), "attach_cloth_mesh failed for mucin comparison");
  const uint32_t sp_mucin = static_cast<uint32_t>(BioFluidPreset::HighMucinSalivaMucus);
  require(mucin_solver.deposit_at_point({0.0f, 0.50f, 0.0f}, 0.012f, deposit_vol, sp_mucin),
          "mucin deposit failed");
  for (int k = 0; k < 200; ++k) {
    mucin_solver.step(0.02f);
  }
  const ClothWettingStats st_mucin = mucin_solver.compute_stats();
  require(st_mucin.conservation_error_m3 < 1e-12, "Mucin wicking must strictly conserve volume");

  double m_sum_v = 0.0;
  double m_sum_r2 = 0.0;
  const auto& m_pos = mucin_solver.positions();
  const auto& m_vol = mucin_solver.liquid_volume_m3();
  const auto& m_ov = mucin_solver.overflow_volume_m3();
  for (size_t i = 0u; i < mucin_solver.vertex_count(); ++i) {
    const double v = static_cast<double>(m_vol[i]) + static_cast<double>(m_ov[i]);
    m_sum_v += v;
    m_sum_r2 += v * (static_cast<double>(m_pos[i][0]) * static_cast<double>(m_pos[i][0]) +
                     static_cast<double>(m_pos[i][2]) * static_cast<double>(m_pos[i][2]));
  }
  const double rms_water_r = std::sqrt((sum_x2 + sum_z2) / std::max(1e-18, sum_v));
  const double rms_mucin_r = std::sqrt(m_sum_r2 / std::max(1e-18, m_sum_v));
  require(rms_water_r > rms_mucin_r * 1.8,
          "Low-viscosity water must wick significantly faster than high-viscosity mucinous fluid");

  // Compare MedicalGauze vs DenimTwill blood wicking rate.
  ClothWettingSolver gauze_solver(cfg);
  ClothWettingSolver denim_solver(cfg);
  require(gauze_solver.attach_cloth_mesh(patch, make_textile_wetting_material(TextilePresetKind::MedicalGauze)),
          "attach MedicalGauze failed");
  require(denim_solver.attach_cloth_mesh(patch, make_textile_wetting_material(TextilePresetKind::DenimTwill)),
          "attach DenimTwill failed");
  const uint32_t sp_blood = static_cast<uint32_t>(BioFluidPreset::WholeBlood);
  require(gauze_solver.deposit_at_point({0.0f, 0.50f, 0.0f}, 0.012f, 1.5e-6f, sp_blood), "gauze deposit");
  require(denim_solver.deposit_at_point({0.0f, 0.50f, 0.0f}, 0.012f, 1.5e-6f, sp_blood), "denim deposit");
  for (int k = 0; k < 100; ++k) {
    gauze_solver.step(0.02f);
    denim_solver.step(0.02f);
  }
  require(gauze_solver.compute_stats().soaked_area_m2 > denim_solver.compute_stats().soaked_area_m2 * 1.5f,
          "MedicalGauze must wick blood much faster than DenimTwill");

  std::printf("[PASS] Test 1 Anisotropic Wicking & Conservation: err=%.2e m^3, wet=%zu->%zu, "
              "warp/weft=%.3f, R_water=%.1f mm vs R_mucin=%.1f mm\n",
              st_water.conservation_error_m3, wet_before, wet_after, aniso_ratio,
              rms_water_r * 1e3, rms_mucin_r * 1e3);
}

// ============================================================================
// Test 2: Saturation Overflow & Downhill Leg-Rivulet Spillage + Floor Puddle
// ============================================================================
void test_saturation_overflow_and_leg_rivulet_spillage() {
  BioFluidSolverConfig bf_cfg{};
  bf_cfg.floor_y_m = 0.0f;
  bf_cfg.enable_floor = true;
  bf_cfg.enable_overhang_dripping = true;
  bf_cfg.enable_evaporation = false;
  BioFluidSolver fluid_solver(bf_cfg);

  const uint32_t body_sid = 1u;
  (void)fluid_solver.add_surface_mesh(make_pelvic_thigh_body_mesh(body_sid, 16, 26));

  const ProceduralBoneMesh swimsuit = make_draped_swimsuit_patch(14, 12, 0.0020f, 0.62f, 0.96f);
  const TextileWettingMaterial elastane = make_textile_wetting_material(TextilePresetKind::ElastaneSwimsuit);

  ClothWettingConfig cw_cfg{};
  cw_cfg.enable_evaporation = false;
  cw_cfg.skin_contact_gap_m = 0.008f;
  ClothWettingSolver cloth_solver(cw_cfg);
  require(cloth_solver.attach_cloth_mesh(swimsuit, elastane), "attach swimsuit failed");

  // Locate upper-center swimsuit point and lowest garment hem Y.
  std::array<float, 3> src_pt{};
  std::array<float, 3> src_n{};
  eval_pelvic_thigh_surface(0.0f, 0.80f, src_pt, src_n);
  src_pt[0] += src_n[0] * 0.002f;
  src_pt[1] += src_n[1] * 0.002f;
  src_pt[2] += src_n[2] * 0.002f;

  float lowest_cloth_y = std::numeric_limits<float>::max();
  for (const auto& p : cloth_solver.positions()) lowest_cloth_y = std::min(lowest_cloth_y, p[1]);

  ClothLiquidSource src{};
  src.position_m = src_pt;
  src.radius_m = 0.025f;
  src.flow_rate_ml_s = 0.90f;  // Sustained spillage over 8.0 s (~7.2 mL)
  src.species_id = static_cast<uint32_t>(BioFluidPreset::PlasmaSerous);
  src.active = true;
  (void)cloth_solver.add_liquid_source(src);

  for (int k = 0; k < 460; ++k) {
    cloth_solver.step(0.02f, &fluid_solver, body_sid);
    fluid_solver.step(0.02f);
  }

  const ClothWettingStats c_st = cloth_solver.compute_stats();
  const BioFluidVolumeStats f_st = fluid_solver.compute_volume_stats();
  const SurfaceWetnessField* body_field = fluid_solver.find_surface_field(body_sid);
  require(body_field != nullptr, "body wetness field must exist");

  // Find lowest wet vertex along the curved thigh skin below the swimsuit hem.
  float min_wet_thigh_y = std::numeric_limits<float>::max();
  size_t wet_below_hem_verts = 0u;
  const auto& bpos = fluid_solver.surfaces()[0].positions;
  for (size_t i = 0u; i < bpos.size(); ++i) {
    if (body_field->volume_m3[i] > 1e-10f) {
      min_wet_thigh_y = std::min(min_wet_thigh_y, bpos[i][1]);
      if (bpos[i][1] < lowest_cloth_y - 0.04f) ++wet_below_hem_verts;
    }
  }

  require(c_st.max_saturation_01 > elastane.holding_saturation_01,
          "Swimsuit must soak past holding_saturation_01 before overflowing");
  require(c_st.transferred_to_skin_m3 > 1e-7,
          "Excess fluid must transfer onto underlying pelvic/thigh skin");
  require(wet_below_hem_verts >= 6u && min_wet_thigh_y < lowest_cloth_y - 0.10f,
          "BioFluidSolver must drive downhill leg rivulets well below swimsuit hem");
  require(f_st.floor_puddles_volume_m3 > 1e-8,
          "Downhill leg rivulets and hem overflow must drip onto the floor puddle");
  require(c_st.conservation_error_m3 < 1e-11, "Cloth conservation error must be < 1e-11 m^3");
  require(f_st.conservation_error_m3 < 1e-11, "BioFluid conservation error must be < 1e-11 m^3");

  std::printf("[PASS] Test 2 Overflow & Leg Rivulets: max_S=%.3f, cloth=%.2f mL, skin_film=%.2f mL, "
              "puddle=%.2f mL, lowest_hem_y=%.3f m -> min_rivulet_y=%.3f m (err=%.2e m^3)\n",
              c_st.max_saturation_01, c_st.total_cloth_volume_m3 * 1e6,
              f_st.surface_films_volume_m3 * 1e6, f_st.floor_puddles_volume_m3 * 1e6,
              lowest_cloth_y, min_wet_thigh_y, c_st.conservation_error_m3 + f_st.conservation_error_m3);
}

// ============================================================================
// Test 3: 1-Hour Fast-Forward Quasi-Steady Accumulation (duration_s = 3600.0f)
// ============================================================================
void test_one_hour_fast_forward_accumulation() {
  BioFluidSolverConfig bf_cfg{};
  bf_cfg.floor_y_m = 0.0f;
  bf_cfg.enable_floor = true;
  bf_cfg.enable_overhang_dripping = true;
  bf_cfg.enable_evaporation = false;
  BioFluidSolver fluid_solver(bf_cfg);

  const uint32_t body_sid = 1u;
  (void)fluid_solver.add_surface_mesh(make_pelvic_thigh_body_mesh(body_sid, 16, 26));

  const ProceduralBoneMesh swimsuit = make_draped_swimsuit_patch(16, 14, 0.0020f, 0.62f, 0.96f);
  const TextileWettingMaterial elastane = make_textile_wetting_material(TextilePresetKind::ElastaneSwimsuit);

  ClothWettingConfig cw_cfg{};
  cw_cfg.enable_evaporation = false;
  ClothWettingSolver cloth_solver(cw_cfg);
  require(cloth_solver.attach_cloth_mesh(swimsuit, elastane), "attach swimsuit failed in Test 3");

  const uint32_t sp_secretion = cloth_solver.register_fluid_kind(
      bs::BioFluidKind::Saliva, 0u, {}, &fluid_solver);

  std::array<float, 3> src_pt{};
  std::array<float, 3> src_n{};
  eval_pelvic_thigh_surface(0.0f, 0.78f, src_pt, src_n);
  src_pt[0] += src_n[0] * 0.002f;
  src_pt[1] += src_n[1] * 0.002f;
  src_pt[2] += src_n[2] * 0.002f;

  ClothLiquidSource src{};
  src.position_m = src_pt;
  src.radius_m = 0.022f;
  src.flow_rate_ml_s = 0.0075f;  // 27.0 mL over 1 full hour (3600 s)
  src.species_id = sp_secretion;
  src.active = true;
  (void)cloth_solver.add_liquid_source(src);

  const auto t0 = std::chrono::steady_clock::now();
  const FastForwardReport rep = cloth_solver.fast_forward_accumulation(3600.0f, &fluid_solver, body_sid);
  const auto t1 = std::chrono::steady_clock::now();
  const double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

  const ClothWettingStats c_st = cloth_solver.compute_stats();
  const BioFluidVolumeStats f_st = fluid_solver.compute_volume_stats();

  require(wall_ms < 50.0, "1-hour fast_forward_accumulation must complete in < 50 ms wall time");
  require(rep.max_saturation_01 >= 0.80f, "Swimsuit zone must saturate cleanly over 1 hour");
  require(rep.soaked_patch_radius_m > 0.030f, "Soaked patch radius must expand realistically");
  require(rep.cloth_held_volume_m3 > 1e-7, "Cloth must retain significant absorbed liquid");
  require(f_st.surface_films_volume_m3 > 1e-7, "Lower body/thigh skin must receive rivulet film");
  require(f_st.floor_puddles_volume_m3 > 1e-6, "Floor puddle must accumulate 1-hour overflow");
  require(c_st.conservation_error_m3 < 1e-11, "Fast-forward cloth conservation error must be < 1e-11 m^3");
  require(f_st.conservation_error_m3 < 1e-11, "Fast-forward BioFluid conservation error must be < 1e-11 m^3");

  // Transition seamlessly into real-time animation frames.
  for (int f = 0; f < 10; ++f) {
    cloth_solver.step(0.016f, &fluid_solver, body_sid);
    fluid_solver.step(0.016f);
  }
  const ClothWettingStats c_post = cloth_solver.compute_stats();
  const BioFluidVolumeStats f_post = fluid_solver.compute_volume_stats();
  require(std::isfinite(c_post.max_saturation_01) && c_post.conservation_error_m3 < 1e-11,
          "Post-fast-forward real-time stepping must remain finite and conservative");
  require(f_post.conservation_error_m3 < 1e-11,
          "Post-fast-forward BioFluid stepping must remain conservative");

  std::printf("[PASS] Test 3 1-Hour Fast-Forward (3600s): wall=%.2f ms, steps=%u, max_S=%.3f, "
              "R_soaked=%.1f mm, cloth=%.2f mL, skin=%.2f mL, puddle=%.2f mL, err=%.2e m^3\n",
              wall_ms, rep.macro_steps_executed, rep.max_saturation_01,
              rep.soaked_patch_radius_m * 1e3f, rep.cloth_held_volume_m3 * 1e6,
              f_st.surface_films_volume_m3 * 1e6, f_st.floor_puddles_volume_m3 * 1e6,
              c_st.conservation_error_m3 + f_st.conservation_error_m3);
}

// ============================================================================
// Test 4: Garment Peeling + Viscoelastic Filament Stretching, Snapping & Dripping
// ============================================================================
void test_garment_peeling_filaments_and_dripping() {
  BioFluidSolverConfig bf_cfg{};
  bf_cfg.floor_y_m = 0.0f;
  bf_cfg.enable_floor = true;
  bf_cfg.enable_overhang_dripping = true;
  bf_cfg.enable_filaments = true;
  bf_cfg.enable_evaporation = false;
  BioFluidSolver fluid_solver(bf_cfg);

  const uint32_t body_sid = 1u;
  (void)fluid_solver.add_surface_mesh(make_pelvic_thigh_body_mesh(body_sid, 16, 22));

  ProceduralBoneMesh swimsuit = make_draped_swimsuit_patch(14, 12, 0.0010f, 0.56f, 0.88f);
  const TextileWettingMaterial elastane = make_textile_wetting_material(TextilePresetKind::ElastaneSwimsuit);

  ClothWettingConfig cw_cfg{};
  cw_cfg.enable_evaporation = false;
  cw_cfg.hem_drip_radius_m = 0.0018f;
  ClothWettingSolver cloth_solver(cw_cfg);
  require(cloth_solver.attach_cloth_mesh(swimsuit, elastane), "attach swimsuit failed in Test 4");

  const uint32_t sp_mucin = static_cast<uint32_t>(BioFluidPreset::HighMucinSalivaMucus);
  // Saturate the swimsuit patch and add modest pooling excess near center/lower hem.
  std::array<float, 3> patch_ctr{};
  std::array<float, 3> patch_n{};
  eval_pelvic_thigh_surface(0.0f, 0.72f, patch_ctr, patch_n);
  (void)cloth_solver.saturate_patch(patch_ctr, 0.18f, 0.96f, sp_mucin);
  require(cloth_solver.deposit_at_point(patch_ctr, 0.08f, 1.4e-6f, sp_mucin),
          "excess saturation deposit failed");
  require(fluid_solver.deposit_surface_film(body_sid, patch_ctr, 0.06f, 0.35e-6f, sp_mucin),
          "body priming film deposit failed");

  GarmentPeelConfig peel{};
  peel.body_surface_id = body_sid;
  peel.peel_direction = {0.0f, -0.42f, 0.9075f};  // Peel forward and downward off anatomy
  peel.peel_speed_m_s = 0.14f;
  peel.max_peel_displacement_m = 0.18f;           // 180 mm peel exceeds 140 mm L_max -> clean snap
  peel.peel_wave_spread_01 = 0.32f;
  peel.filament_spawn_sat_min = 0.25f;
  peel.filament_gap_min_m = 0.0015f;
  peel.filament_gap_max_m = 0.0080f;
  peel.min_filament_spacing_m = 0.016f;
  peel.max_active_cloth_filaments = 16u;
  peel.enable_skin_transfer = true;
  peel.enable_hem_dripping = true;
  peel.step_fluid_solver = true;

  float peak_laplace_n = 0.0f;
  float peak_stefan_n = 0.0f;
  float peak_resist_n = 0.0f;
  float peak_filament_len_m = 0.0f;
  bool observed_thinning = false;
  uint64_t total_spawned = 0u;

  const int peel_steps = 160;
  for (int k = 0; k <= peel_steps; ++k) {
    peel.peel_progress_01 = static_cast<float>(k) / static_cast<float>(peel_steps);
    const GarmentPeelStepReport r = cloth_solver.step_garment_peel_and_transfer(
        0.01f, peel, fluid_solver, &swimsuit);
    peak_laplace_n = std::max(peak_laplace_n, r.total_laplace_cling_force_n);
    peak_stefan_n = std::max(peak_stefan_n, r.total_stefan_viscous_force_n);
    peak_resist_n = std::max(peak_resist_n, r.total_peel_resistance_n);
    peak_filament_len_m = std::max(peak_filament_len_m, r.max_active_filament_length_m);
    total_spawned = r.total_cloth_filaments_spawned;

    for (const auto& f : fluid_solver.filaments()) {
      if (f.active && f.current_length_m > 0.025f && f.mid_radius_m < f.initial_mid_radius_m * 0.85f) {
        observed_thinning = true;
      }
      if (f.active) {
        peak_filament_len_m = std::max(peak_filament_len_m, f.current_length_m);
      }
    }
  }

  // Continue briefly at full peel so stretched bridges finish snapping and droplets hit floor puddle.
  peel.peel_progress_01 = 1.0f;
  for (int k = 0; k < 140; ++k) {
    const GarmentPeelStepReport r = cloth_solver.step_garment_peel_and_transfer(
        0.01f, peel, fluid_solver, &swimsuit);
    peak_filament_len_m = std::max(peak_filament_len_m, r.max_active_filament_length_m);
    for (const auto& f : fluid_solver.filaments()) {
      if (f.active && f.mid_radius_m < f.initial_mid_radius_m * 0.85f) observed_thinning = true;
    }
  }

  const ClothWettingStats c_st = cloth_solver.compute_stats();
  const BioFluidVolumeStats f_st = fluid_solver.compute_volume_stats();

  require(peak_laplace_n > 0.05f && peak_stefan_n > 0.001f && peak_resist_n > peak_laplace_n,
          "Garment peeling must generate positive Laplace cling and Stefan viscous resistance");
  require(total_spawned >= 2u, "Peeling saturated viscoelastic cloth must spawn live BioFluidFilament bridges");
  require(peak_filament_len_m > 0.025f, "Spawned cloth-to-body filaments must stretch beyond 25 mm");
  require(observed_thinning, "Stretching filaments must thin elastocapillarily (mid_radius < 0.85*r0)");
  require(f_st.total_filaments_snapped >= 1u, "Stretched viscoelastic bridges must snap cleanly");
  require(f_st.floor_puddles_volume_m3 > 1e-9,
          "Excess hem drips and snapped filament droplets must accumulate in floor puddles");
  require(c_st.conservation_error_m3 < 1e-11, "Peeling cloth volume conservation must be < 1e-11 m^3");
  require(f_st.conservation_error_m3 < 1e-11, "Peeling BioFluid volume conservation must be < 1e-11 m^3");

  std::printf("[PASS] Test 4 Garment Peeling & Filaments: spawned=%llu, snapped=%llu, "
              "peak_L=%.1f mm, peak_F_peel=%.2f N (Stefan=%.2f N), hem_drops=%llu, puddle=%.3f mL\n",
              static_cast<unsigned long long>(total_spawned),
              static_cast<unsigned long long>(f_st.total_filaments_snapped),
              peak_filament_len_m * 1e3f, peak_resist_n, peak_stefan_n,
              static_cast<unsigned long long>(c_st.total_hem_drops_shed),
              f_st.floor_puddles_volume_m3 * 1e6);
}

// ============================================================================
// Test 5: Kubelka-Munk Wet-Fabric Optics & Wet-Cloth Mechanics
// ============================================================================
void test_wet_cloth_optics_and_mechanics() {
  const TextileWettingMaterial elastane = make_textile_wetting_material(TextilePresetKind::ElastaneSwimsuit);
  const TextileWettingMaterial silk = make_textile_wetting_material(TextilePresetKind::SilkSatin);
  const TextileWettingMaterial cotton = make_textile_wetting_material(TextilePresetKind::CottonJersey);
  const TextileWettingMaterial denim = make_textile_wetting_material(TextilePresetKind::DenimTwill);
  const TextileWettingMaterial gauze = make_textile_wetting_material(TextilePresetKind::MedicalGauze);

  const ClothLiquidOpticsProps clear_liq{1.335f, {0.96f, 0.98f, 1.00f}};
  const ClothLiquidOpticsProps blood_liq{1.390f, {0.52f, 0.04f, 0.04f}};

  const ClothWetOpticsSample el_dry = evaluate_wet_cloth_optics(elastane, 0.0f, 0.0f, clear_liq);
  const ClothWetOpticsSample el_wet = evaluate_wet_cloth_optics(elastane, 0.95f, 0.0001f, clear_liq);
  const ClothWetOpticsSample sk_wet = evaluate_wet_cloth_optics(silk, 0.95f, 0.0001f, clear_liq);
  const ClothWetOpticsSample co_wet = evaluate_wet_cloth_optics(cotton, 0.95f, 0.0f, clear_liq);
  const ClothWetOpticsSample dn_wet = evaluate_wet_cloth_optics(denim, 0.95f, 0.0f, clear_liq);
  const ClothWetOpticsSample gz_blood = evaluate_wet_cloth_optics(gauze, 0.95f, 0.0f, blood_liq);

  // Exact refractive-index-matching scattering ratio ((n_f - n_l)/(n_f - 1))^2.
  const float expected_ratio =
      ((elastane.fiber_ior - clear_liq.ior) / (elastane.fiber_ior - 1.0f)) *
      ((elastane.fiber_ior - clear_liq.ior) / (elastane.fiber_ior - 1.0f));
  require(std::fabs(el_wet.sigma_s_ratio - expected_ratio) < 1e-5f,
          "sigma_s_ratio must match ((n_f - n_l)/(n_f - 1))^2");

  // Wet translucency & gloss requirements.
  require(el_dry.wet_translucency_01 < 0.05f, "Dry ElastaneSwimsuit must remain opaque");
  require(el_wet.wet_translucency_01 > 0.45f, "Saturated ElastaneSwimsuit must have translucency > 0.45");
  require(el_wet.wet_roughness < 0.18f && el_dry.wet_roughness > 0.55f,
          "ElastaneSwimsuit roughness must drop from matte dry to glossy wet (< 0.18)");
  require(el_wet.wet_clearcoat_01 > 0.50f && el_dry.wet_clearcoat_01 < 0.01f,
          "Wet clearcoat must rise with saturation and be zero when dry");
  require(sk_wet.wet_translucency_01 > 0.45f && sk_wet.wet_roughness < 0.18f,
          "Saturated SilkSatin must become translucent (> 0.45) and glossy (< 0.18)");
  require(dn_wet.wet_translucency_01 < 0.05f,
          "Saturated DenimTwill must remain opaque (translucency < 0.05)");
  require(co_wet.wet_albedo_scale < 0.62f && el_wet.wet_albedo_scale > co_wet.wet_albedo_scale,
          "CottonJersey must darken more strongly than white ElastaneSwimsuit");
  require(gz_blood.wet_albedo_rgb[0] > gz_blood.wet_albedo_rgb[1] * 3.0f,
          "Blood-soaked MedicalGauze must shift linear albedo strongly crimson");

  // Mechanical verification: wet mass, gravity sag, bending softening, and Laplace skin cling.
  ProceduralBoneMesh jersey_mesh = make_flat_textile_patch(14, 14, 0.24f, 0.24f, 0.60f, 75.0f);
  ClothWettingSolver mech_solver{};
  require(mech_solver.attach_cloth_mesh(jersey_mesh, cotton), "attach jersey failed");

  const ClothWettingStats dry_st = mech_solver.compute_stats();
  require(dry_st.total_added_mass_kg == 0.0, "Dry cloth must have zero added mass");
  require(dry_st.total_cling_force_n == 0.0f, "Dry cloth must have strictly zero Laplace skin-cling force");
  for (size_t i = 0u; i < mech_solver.vertex_count(); ++i) {
    require(mech_solver.cling_adhesion_pa()[i] == 0.0f, "Dry vertex cling pressure must be 0");
    require(std::fabs(mech_solver.effective_bend_scale()[i] - 1.0f) < 1e-6f,
            "Dry vertex bend scale must be 1.0");
  }

  // Verify standalone Laplace formula returns 0 dry and strictly positive wet.
  const BioFluidRheology water_r = make_biofluid_rheology(BioFluidPreset::AqueousWater);
  require(evaluate_laplace_cling_pressure_pa(cotton, water_r, 0.0f, 0.001f) == 0.0f,
          "Laplace cling pressure must be 0 when dry");
  require(evaluate_laplace_cling_pressure_pa(cotton, water_r, 0.85f, 0.001f) > 50.0f,
          "Laplace cling pressure must be strictly positive when wet");

  // Saturate lower-central unsupported region and verify weight, sag, cling, bend softening, and AO export.
  const double added_vol = mech_solver.saturate_patch(
      {0.0f, 0.57f, 0.0f}, 0.09f, 0.92f, static_cast<uint32_t>(BioFluidPreset::AqueousWater));
  require(added_vol > 1e-6, "saturate_patch must inject liquid");
  const ClothWettingStats wet_st = mech_solver.compute_stats();

  const double expected_added_mass = added_vol * static_cast<double>(water_r.rest_density_kg_m3);
  require(wet_st.total_wet_mass_kg > dry_st.total_dry_mass_kg + 0.99 * expected_added_mass,
          "Wet garment weight must increase by exact rho_f * liquid_volume");
  require(wet_st.max_sag_displacement_m > dry_st.max_sag_displacement_m + 0.001f,
          "Wet added mass must noticeably increase gravity sag displacement");
  require(wet_st.total_cling_force_n > 0.5f,
          "Wet garment must generate strictly positive Laplace skin-cling force");

  float min_bend = 1.0f;
  for (float b : mech_solver.effective_bend_scale()) min_bend = std::min(min_bend, b);
  require(min_bend < 0.70f, "Wet CottonJersey must soften bending stiffness significantly");

  // Idempotent visual attribute encoding into ProceduralBoneMesh + render attribute pack.
  require(mech_solver.apply_wet_cloth_visual_attributes(jersey_mesh), "apply visual attributes failed");
  const std::vector<uint8_t> ao_first = jersey_mesh.vertex_ao;
  require(mech_solver.apply_wet_cloth_visual_attributes(jersey_mesh), "second visual apply failed");
  require(jersey_mesh.vertex_ao == ao_first,
          "apply_wet_cloth_visual_attributes must be strictly idempotent across frames");
  require(jersey_mesh.vertex_fiber_oct.size() == mech_solver.vertex_count() * 2u,
          "apply_wet_cloth_visual_attributes must populate octahedral warp fiber tangents");

  uint8_t min_ao = 255u;
  uint8_t max_ao = 0u;
  for (uint8_t a : jersey_mesh.vertex_ao) {
    min_ao = std::min(min_ao, a);
    max_ao = std::max(max_ao, a);
  }
  require(min_ao < 180u && max_ao == 255u, "Wet vertices must darken vertex_ao while dry stay 255");

  const ClothWetnessRenderAttributes attrs = mech_solver.extract_wet_cloth_render_attributes();
  require(attrs.packed_rgba8.size() == mech_solver.vertex_count(), "render attributes size mismatch");

  std::printf("[PASS] Test 5 Optics & Mechanics: Swimsuit T=%.2f/R=%.2f, Silk T=%.2f/R=%.2f, "
              "Denim T=%.4f, Cotton dark=%.2f, dry_sag=%.2f mm -> wet_sag=%.2f mm, cling=%.2f N\n",
              el_wet.wet_translucency_01, el_wet.wet_roughness,
              sk_wet.wet_translucency_01, sk_wet.wet_roughness,
              dn_wet.wet_translucency_01, co_wet.wet_albedo_scale,
              dry_st.max_sag_displacement_m * 1e3f, wet_st.max_sag_displacement_m * 1e3f,
              wet_st.total_cling_force_n);
}

// ============================================================================
// Test 6: 1T vs 8T Multi-Threaded Parity, Evaporation & Edition Compatibility
// ============================================================================
void test_multithreaded_parity_evaporation_and_edition() {
  const ProceduralBoneMesh patch = make_flat_textile_patch(40, 40, 0.28f, 0.28f, 0.55f, 35.0f);
  const TextileWettingMaterial linen = make_textile_wetting_material(TextilePresetKind::LinenWoven);

  ClothWettingConfig cfg{};
  cfg.enable_evaporation = false;

  ClothWettingSolver s1(cfg);
  ClothWettingSolver s8(cfg);
  s1.set_thread_count(1u);
  s8.set_thread_count(8u);
  require(s1.attach_cloth_mesh(patch, linen), "s1 attach failed");
  require(s8.attach_cloth_mesh(patch, linen), "s8 attach failed");

  const uint32_t sp_w = static_cast<uint32_t>(BioFluidPreset::AqueousWater);
  const uint32_t sp_b = static_cast<uint32_t>(BioFluidPreset::WholeBlood);
  require(s1.deposit_at_point({-0.03f, 0.57f, 0.03f}, 0.020f, 1.4e-6f, sp_w), "s1 dep 1");
  require(s8.deposit_at_point({-0.03f, 0.57f, 0.03f}, 0.020f, 1.4e-6f, sp_w), "s8 dep 1");
  require(s1.deposit_at_point({0.04f, 0.54f, -0.02f}, 0.018f, 1.1e-6f, sp_b), "s1 dep 2");
  require(s8.deposit_at_point({0.04f, 0.54f, -0.02f}, 0.018f, 1.1e-6f, sp_b), "s8 dep 2");

  for (int k = 0; k < 60; ++k) {
    s1.step(0.02f);
    s8.step(0.02f);
  }

  float max_diff = 0.0f;
  for (size_t i = 0u; i < s1.vertex_count(); ++i) {
    max_diff = std::max(max_diff, std::fabs(s1.liquid_volume_m3()[i] - s8.liquid_volume_m3()[i]));
    max_diff = std::max(max_diff, std::fabs(s1.saturation_01()[i] - s8.saturation_01()[i]));
    max_diff = std::max(max_diff, std::fabs(s1.wet_translucency_01()[i] - s8.wet_translucency_01()[i]));
    max_diff = std::max(max_diff, std::fabs(s1.wet_roughness()[i] - s8.wet_roughness()[i]));
    max_diff = std::max(max_diff, std::fabs(s1.cling_adhesion_pa()[i] - s8.cling_adhesion_pa()[i]));
    for (size_t c = 0u; c < 3u; ++c) {
      max_diff = std::max(max_diff, std::fabs(s1.gravity_sag_displacement_m()[i][c] -
                                              s8.gravity_sag_displacement_m()[i][c]));
    }
  }
  require(max_diff < 1e-6f, "1T vs 8T multi-threaded parity difference must be < 1e-6");

  // Evaporation accounting & conservation verification.
  ClothWettingConfig ev_cfg{};
  ev_cfg.enable_evaporation = true;
  ev_cfg.ambient_humidity_01 = 0.25f;
  ev_cfg.evaporation_scale = 20.0f;  // Accelerated drying check
  ClothWettingSolver ev_solver(ev_cfg);
  require(ev_solver.attach_cloth_mesh(patch, make_textile_wetting_material(TextilePresetKind::CottonJersey)),
          "evap attach failed");
  const uint32_t sp_sweat = ev_solver.register_fluid_kind(bs::BioFluidKind::EccrineSweat);
  require(ev_solver.deposit_at_point({0.0f, 0.55f, 0.0f}, 0.04f, 0.8e-6f, sp_sweat), "evap deposit");
  for (int k = 0; k < 50; ++k) ev_solver.step(1.0f);
  const ClothWettingStats ev_st = ev_solver.compute_stats();
  require(ev_st.evaporated_volume_m3 > 1e-9 && ev_st.total_cloth_volume_m3 < 0.8e-6,
          "Evaporation must dry wet cloth over time");
  require(ev_st.conservation_error_m3 < 1e-12,
          "Evaporation accounting must preserve exact mass balance (< 1e-12 m^3)");

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  // Full-edition catalog interoperability check (guarded strictly under BS_EDITION_FULL == 1).
  ClothWettingSolver full_solver{};
  require(full_solver.attach_cloth_mesh(
      patch, make_textile_wetting_material(TextilePresetKind::ElastaneSwimsuit)),
      "FULL edition attach failed");
  bs::BioFluidStateMod mod{};
  mod.arousal_01 = 0.85f;
  mod.menstrual_phase_01 = 0.50f;
  const uint32_t sp_cm = full_solver.register_fluid_kind(bs::BioFluidKind::CervicalMucus, 0u, mod);
  const uint32_t sp_vl = full_solver.register_fluid_kind(bs::BioFluidKind::VestibularLubrication, 0u, mod);
  require(full_solver.get_rheology(sp_cm).extensional_relaxation_s > 0.01f,
          "CervicalMucus must map to positive viscoelastic extensional relaxation tau_E");
  require(full_solver.get_rheology(sp_vl).viscosity_zero_pa_s > 0.001f,
          "VestibularLubrication must register valid Carreau rheology");
  require(full_solver.deposit_at_point({0.0f, 0.55f, 0.0f}, 0.03f, 0.6e-6f, sp_cm), "FULL deposit");
  full_solver.step(0.5f);
  require(full_solver.compute_stats().conservation_error_m3 < 1e-12,
          "FULL edition fluid wetting must conserve exact volume");
#endif

  std::printf("[PASS] Test 6 1T vs 8T Parity & Evaporation: nv=%zu, max_diff=%.2e, "
              "evap=%.3f mL (err=%.2e m^3), edition_full=%d\n",
              s1.vertex_count(), max_diff, ev_st.evaporated_volume_m3 * 1e6,
              ev_st.conservation_error_m3,
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
              1
#else
              0
#endif
  );
}

}  // namespace

int main() {
  test_anisotropic_washburn_wicking_and_conservation();
  test_saturation_overflow_and_leg_rivulet_spillage();
  test_one_hour_fast_forward_accumulation();
  test_garment_peeling_filaments_and_dripping();
  test_wet_cloth_optics_and_mechanics();
  test_multithreaded_parity_evaporation_and_edition();
  std::printf("[ALL PASS] cloth_wetting_solver_test completed cleanly!\n");
  return 0;
}
