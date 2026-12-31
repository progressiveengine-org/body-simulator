// SPDX-License-Identifier: AGPL-3.0-only
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "anatomy/oral_saliva_system.h"

namespace {

using bs::anatomy::BoneMaterialKind;
using bs::anatomy::MicroBubbleZone;
using bs::anatomy::OralSalivaConfig;
using bs::anatomy::OralSalivaMeshes;
using bs::anatomy::OralSalivaSystem;
using bs::anatomy::OralSalivaTelemetry;
using bs::anatomy::OralWetnessProfile;
using bs::anatomy::ProceduralBoneMesh;
using bs::anatomy::ProceduralSkeleton;
using bs::anatomy::SalivaStrandSite;

void require(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] oral_saliva_system_test: %s\n", msg);
    std::exit(1);
  }
}

void verify_mesh_integrity(const ProceduralBoneMesh& m, const char* expected_name, bool require_nonempty) {
  require(m.name == expected_name, "mesh name matches canonical BioFluid_Oral* name");
  require(m.material == BoneMaterialKind::TearDropletRefractive,
          "mesh uses BoneMaterialKind::TearDropletRefractive compatible with Saliva optics");
  require(m.positions.size() % 3u == 0u, "positions length divisible by 3");
  require(m.normals.size() == m.positions.size(), "normals match positions count");
  require(m.indices.size() % 3u == 0u, "indices divisible by 3");
  const size_t nv = m.positions.size() / 3u;
  const size_t nt = m.indices.size() / 3u;
  if (require_nonempty) {
    require(nv >= 4u && nt >= 2u, "mesh is non-empty");
  }
  for (size_t i = 0u; i < nv; ++i) {
    const float px = m.positions[i * 3u];
    const float py = m.positions[i * 3u + 1u];
    const float pz = m.positions[i * 3u + 2u];
    const float nx = m.normals[i * 3u];
    const float ny = m.normals[i * 3u + 1u];
    const float nz = m.normals[i * 3u + 2u];
    require(std::isfinite(px) && std::isfinite(py) && std::isfinite(pz), "finite vertex position");
    require(std::isfinite(nx) && std::isfinite(ny) && std::isfinite(nz), "finite vertex normal");
    const float nl = std::sqrt(nx * nx + ny * ny + nz * nz);
    require(std::fabs(nl - 1.0f) < 1e-3f, "unit-length vertex normal");
  }
  for (uint32_t idx : m.indices) {
    require(static_cast<size_t>(idx) < nv, "triangle index within vertex bounds");
  }
}

ProceduralBoneMesh make_box_part(
    const char* name,
    BoneMaterialKind mat,
    std::array<float, 3> mn,
    std::array<float, 3> mx) {
  ProceduralBoneMesh p{};
  p.name = name;
  p.material = mat;
  const std::array<std::array<float, 3>, 8> pts{{
      {mn[0], mn[1], mn[2]}, {mx[0], mn[1], mn[2]},
      {mx[0], mx[1], mn[2]}, {mn[0], mx[1], mn[2]},
      {mn[0], mn[1], mx[2]}, {mx[0], mn[1], mx[2]},
      {mx[0], mx[1], mx[2]}, {mn[0], mx[1], mx[2]},
  }};
  for (const auto& q : pts) {
    p.positions.push_back(q[0]);
    p.positions.push_back(q[1]);
    p.positions.push_back(q[2]);
    p.normals.push_back(0.0f);
    p.normals.push_back(1.0f);
    p.normals.push_back(0.0f);
  }
  p.indices = {0u, 1u, 2u, 0u, 2u, 3u, 4u, 5u, 6u, 4u, 6u, 7u};
  return p;
}

ProceduralSkeleton make_synthetic_oral_skeleton() {
  ProceduralSkeleton skel{};
  skel.landmarks.height_scale = 1.0f;
  skel.landmarks.standing_floor_y = -0.91f;
  skel.landmarks.foramen_magnum_center = {0.0f, 0.595f, -0.018f};
  skel.parts.push_back(make_box_part("Jaw", BoneMaterialKind::CorticalBone,
                                     {-0.048f, 0.568f, 0.002f}, {0.048f, 0.674f, 0.088f}));
  skel.parts.push_back(make_box_part("UpperDentition16", BoneMaterialKind::DentalEnamel,
                                     {-0.028f, 0.618f, 0.036f}, {0.028f, 0.634f, 0.078f}));
  skel.parts.push_back(make_box_part("LowerDentition16", BoneMaterialKind::DentalEnamel,
                                     {-0.026f, 0.602f, 0.035f}, {0.026f, 0.617f, 0.076f}));
  skel.parts.push_back(make_box_part("Oral_TongueBody", BoneMaterialKind::TongueDorsumMucosa,
                                     {-0.022f, 0.598f, 0.028f}, {0.022f, 0.636f, 0.072f}));
  skel.parts.push_back(make_box_part("Oral_PalateGingivaUvula", BoneMaterialKind::OralPalateGingiva,
                                     {-0.027f, 0.630f, 0.026f}, {0.027f, 0.650f, 0.075f}));
  return skel;
}

// ----------------------------------------------------------------------------
// Test 1: 3-Gland Secretion, Mucin Ratio, Adult Age Clamping & Auto-Swallow
// ----------------------------------------------------------------------------
void test_glands_mucin_and_swallow() {
  OralSalivaConfig basal_cfg{};
  basal_cfg.stimulation_01 = 0.0f;
  basal_cfg.hydration_01 = 0.90f;
  basal_cfg.age_years = 28.0f;
  basal_cfg.auto_swallow_enabled = false;
  const auto basal_g = bs::anatomy::evaluate_salivary_gland_state(basal_cfg);

  OralSalivaConfig stim_cfg = basal_cfg;
  stim_cfg.stimulation_01 = 1.0f;
  const auto stim_g = bs::anatomy::evaluate_salivary_gland_state(stim_cfg);

  // Adult age clamping check (under-18 clamped to 18, over-95 clamped to 95).
  OralSalivaConfig young_clamp = basal_cfg;
  young_clamp.age_years = 5.0f;
  OralSalivaConfig adult_18 = basal_cfg;
  adult_18.age_years = 18.0f;
  const auto g_clamp_lo = bs::anatomy::evaluate_salivary_gland_state(young_clamp);
  const auto g_18 = bs::anatomy::evaluate_salivary_gland_state(adult_18);
  require(std::fabs(g_clamp_lo.total_secretion_ml_per_min - g_18.total_secretion_ml_per_min) < 1e-6f,
          "age below 18 clamped strictly to 18");

  OralSalivaConfig old_clamp = basal_cfg;
  old_clamp.age_years = 130.0f;
  OralSalivaConfig adult_95 = basal_cfg;
  adult_95.age_years = 95.0f;
  const auto g_clamp_hi = bs::anatomy::evaluate_salivary_gland_state(old_clamp);
  const auto g_95 = bs::anatomy::evaluate_salivary_gland_state(adult_95);
  require(std::fabs(g_clamp_hi.total_secretion_ml_per_min - g_95.total_secretion_ml_per_min) < 1e-6f,
          "age above 95 clamped strictly to 95");
  require(g_95.total_secretion_ml_per_min < g_18.total_secretion_ml_per_min,
          "elderly 95y basal secretion modestly lower than 18y adult");

  require(basal_g.total_secretion_ml_per_min > 0.25f && basal_g.total_secretion_ml_per_min < 0.50f,
          "basal secretion near ~0.35 mL/min");
  require(stim_g.total_secretion_ml_per_min > 3.2f && stim_g.total_secretion_ml_per_min < 5.5f,
          "stimulated secretion > 3.0 mL/min (~4.5 mL/min)");
  require(basal_g.submandibular_fraction_01 > 0.55f, "submandibular dominates basal saliva");
  require(stim_g.parotid_fraction_01 > 0.45f, "parotid dominates strongly stimulated saliva");
  require(stim_g.ph > basal_g.ph, "stimulated bicarbonate raises salivary pH");

  // Compare sublingual pool filling speed: stimulated vs basal.
  OralSalivaSystem sys_basal(basal_cfg);
  OralSalivaSystem sys_stim(stim_cfg);
  for (int i = 0; i < 100; ++i) {
    sys_basal.step(0.05f);
    sys_stim.step(0.05f);
  }
  require(sys_stim.telemetry().pool_volume_ml > sys_basal.telemetry().pool_volume_ml + 0.25f,
          "stimulated secretion fills sublingual pool much faster than basal");

  // Auto-swallow cycle verification.
  OralSalivaConfig sw_cfg = stim_cfg;
  sw_cfg.auto_swallow_enabled = true;
  sw_cfg.swallow_threshold_ml = 1.35f;
  sw_cfg.residual_film_ml = 0.25f;
  sw_cfg.swallow_duration_s = 0.80f;
  OralSalivaSystem sys_sw(sw_cfg);

  bool saw_swallow_active = false;
  float peak_before_clear = 0.0f;
  float min_after_swallow = 10.0f;
  for (int i = 0; i < 420; ++i) {
    sys_sw.step(0.05f);
    const auto tl = sys_sw.telemetry();
    peak_before_clear = std::max(peak_before_clear, tl.pool_volume_ml);
    if (tl.swallow_active) saw_swallow_active = true;
    if (tl.swallow_count >= 1u && !tl.swallow_active) {
      min_after_swallow = std::min(min_after_swallow, tl.pool_volume_ml);
    }
  }
  const auto sw_tel = sys_sw.telemetry();
  require(saw_swallow_active && sw_tel.swallow_count >= 1u, "auto-swallow triggered automatically");
  require(peak_before_clear >= 1.30f && peak_before_clear < 1.55f,
          "auto-swallow triggers near swallow_threshold_ml (1.35 mL)");
  require(min_after_swallow < 0.36f, "swallow clears pool smoothly back toward residual film (~0.25 mL)");
  require(sw_tel.total_swallowed_ml > 0.90, "swallowed volume accurately accumulated");
  require(sw_tel.conservation_error_ml < 1e-3, "auto-swallow maintains exact volume conservation");

  // Mucin ratio -> higher sublingual ratio yields higher spinnbarkeit & longer strand survival!
  OralSalivaConfig parotid_cfg{};
  parotid_cfg.stimulation_01 = 0.85f;
  parotid_cfg.hydration_01 = 0.90f;
  parotid_cfg.mucin_richness_01 = 0.12f;
  parotid_cfg.parotid_scale = 2.4f;
  parotid_cfg.submandibular_scale = 0.3f;
  parotid_cfg.sublingual_scale = 0.05f;
  parotid_cfg.minor_gland_scale = 0.05f;
  parotid_cfg.auto_swallow_enabled = false;

  OralSalivaConfig subling_cfg = parotid_cfg;
  subling_cfg.mucin_richness_01 = 0.95f;
  subling_cfg.parotid_scale = 0.25f;
  subling_cfg.submandibular_scale = 0.8f;
  subling_cfg.sublingual_scale = 4.0f;
  subling_cfg.minor_gland_scale = 2.0f;

  OralSalivaSystem sys_watery(parotid_cfg);
  OralSalivaSystem sys_mucin(subling_cfg);
  sys_watery.set_pool_volume_ml(0.85f);
  sys_mucin.set_pool_volume_ml(0.85f);

  require(sys_mucin.gland_state().effective_spinnbarkeit_m >
              sys_watery.gland_state().effective_spinnbarkeit_m + 0.015f,
          "higher sublingual mucin ratio produces substantially higher spinnbarkeit");
  require(sys_mucin.gland_state().extensional_relaxation_s >
              sys_watery.gland_state().extensional_relaxation_s * 2.0f,
          "higher sublingual mucin ratio produces longer elastocapillary relaxation");

  for (int step_i = 0; step_i < 60; ++step_i) {
    const float f = static_cast<float>(step_i + 1) / 60.0f;
    parotid_cfg.jaw_open_deg = 34.0f * f;
    parotid_cfg.tongue_palate_gap_mm = 18.0f * f;
    subling_cfg.jaw_open_deg = 34.0f * f;
    subling_cfg.tongue_palate_gap_mm = 18.0f * f;
    sys_watery.set_config(parotid_cfg);
    sys_mucin.set_config(subling_cfg);
    sys_watery.step(0.025f);
    sys_mucin.step(0.025f);
  }
  const auto wt = sys_watery.telemetry();
  const auto mt = sys_mucin.telemetry();
  require(wt.total_strands_spawned > 0u && mt.total_strands_spawned > 0u,
          "strands spawn in both watery and mucin-rich regimes");
  require(mt.max_observed_strand_age_s > wt.max_observed_strand_age_s * 1.25f,
          "mucin-rich saliva strands survive strictly longer than watery parotid strands");
  require(mt.max_observed_strand_length_m > wt.max_observed_strand_length_m + 0.008f,
          "mucin-rich saliva strands stretch significantly further before breaking");

  std::printf("[PASS] Test 1 (3-Gland/Mucin/Swallow): basal=%.3f mL/min, stim=%.2f mL/min, "
              "swallows=%llu, min_post_swallow=%.3f mL, spin_watery=%.1f mm vs spin_mucin=%.1f mm, "
              "max_age=%.2fs vs %.2fs\n",
              basal_g.total_secretion_ml_per_min, stim_g.total_secretion_ml_per_min,
              static_cast<unsigned long long>(sw_tel.swallow_count), min_after_swallow,
              sys_watery.gland_state().effective_spinnbarkeit_m * 1000.0f,
              sys_mucin.gland_state().effective_spinnbarkeit_m * 1000.0f,
              wt.max_observed_strand_age_s, mt.max_observed_strand_age_s);
}

// ----------------------------------------------------------------------------
// Test 2: Jaw Opening & Tongue Separation -> Viscoelastic Saliva Strands
// ----------------------------------------------------------------------------
void test_viscoelastic_saliva_strands() {
  OralSalivaConfig cfg{};
  cfg.stimulation_01 = 0.45f;
  cfg.hydration_01 = 0.90f;
  cfg.mucin_richness_01 = 0.55f;
  cfg.auto_swallow_enabled = false;
  cfg.jaw_open_deg = 0.0f;
  cfg.lip_parting_mm = 0.0f;
  cfg.tongue_palate_gap_mm = 0.0f;

  OralSalivaSystem sys(cfg);
  sys.set_pool_volume_ml(0.90f);

  bool saw_commissure = false;
  bool saw_interlabial = false;
  bool saw_interdental = false;
  bool saw_tongue_palate = false;
  bool saw_waist_thinning = false;
  float min_radius_ratio = 1.0f;
  size_t peak_active = 0u;

  const int steps = 85;
  for (int i = 0; i < steps; ++i) {
    const float f = std::min(1.0f, static_cast<float>(i + 1) / 68.0f);
    cfg.jaw_open_deg = 34.0f * f;
    cfg.tongue_palate_gap_mm = 18.0f * f;
    sys.set_config(cfg);
    sys.step(0.025f);

    const auto tl = sys.telemetry();
    peak_active = std::max(peak_active, tl.active_strand_count);
    if (tl.active_commissure_strands > 0u) saw_commissure = true;
    if (tl.active_interlabial_strands > 0u) saw_interlabial = true;
    if (tl.active_interdental_strands > 0u) saw_interdental = true;
    if (tl.active_tongue_palate_strands > 0u) saw_tongue_palate = true;

    for (const auto& s : sys.active_strands()) {
      if (s.initial_mid_radius_m > 1e-6f && s.current_length_m > s.initial_length_m * 1.4f) {
        const float ratio = s.mid_radius_m / s.initial_mid_radius_m;
        min_radius_ratio = std::min(min_radius_ratio, ratio);
        if (ratio < 0.72f) saw_waist_thinning = true;
      }
    }
  }

  const auto end_tl = sys.telemetry();
  require(saw_commissure, "commissure saliva strands spawned");
  require(saw_interlabial, "inter-labial wet-line saliva strands spawned");
  require(saw_interdental, "inter-dental incisor/canine saliva strands spawned");
  require(saw_tongue_palate, "tongue-to-palate saliva strands spawned");
  require(peak_active >= 6u, "multiple concurrent viscoelastic strands active");
  require(saw_waist_thinning && min_radius_ratio < 0.65f,
          "Entov-Hinch elastocapillary waist thinning reduces r_mid during stretch");
  require(end_tl.total_strands_snapped >= 4u,
          "stretched strands snap cleanly past L_max by Plateau-Rayleigh instability");
  require(end_tl.conservation_error_ml < 1e-3,
          "strand spawning and snap-off conserve volume accurately");

  std::printf("[PASS] Test 2 (Viscoelastic Strands): spawned=%llu, snapped=%llu, peak_active=%zu, "
              "min_r_mid/r_init=%.3f, max_len=%.1f mm, err=%.2e mL\n",
              static_cast<unsigned long long>(end_tl.total_strands_spawned),
              static_cast<unsigned long long>(end_tl.total_strands_snapped),
              peak_active, min_radius_ratio, end_tl.max_observed_strand_length_m * 1000.0f,
              end_tl.conservation_error_ml);
}

// ----------------------------------------------------------------------------
// Test 3: Micro-Bubbles & Sublingual Pool Gravity Tilt
// ----------------------------------------------------------------------------
void test_micro_bubbles_and_gravity_tilt() {
  OralSalivaConfig cfg{};
  cfg.stimulation_01 = 0.25f;
  cfg.hydration_01 = 0.90f;
  cfg.mucin_richness_01 = 0.70f;
  cfg.auto_swallow_enabled = false;
  cfg.enable_micro_bubbles = true;
  cfg.head_pitch_deg = 0.0f;
  cfg.head_roll_deg = 0.0f;

  OralSalivaSystem sys(cfg);
  sys.set_pool_volume_ml(1.10f);

  const auto tl0 = sys.telemetry();
  require(tl0.active_bubble_count >= 16u, "equilibrium micro-bubbles seeded");
  require(tl0.commissure_bubble_count >= 6u, "micro-bubbles populate L/R commissures");
  require(tl0.meniscus_bubble_count >= 8u, "micro-bubbles populate sublingual meniscus rim");
  require(tl0.sulcus_bubble_count >= 4u, "micro-bubbles populate tongue-gingiva sulcus");
  require(tl0.meniscus_height_mm > 0.35f && tl0.meniscus_height_mm < 1.80f,
          "concave capillary meniscus rim height within physiological range");

  for (const auto& b : sys.micro_bubbles()) {
    require(b.radius_m >= 0.00025f - 1e-7f && b.radius_m <= 0.00160f + 1e-7f,
            "micro-bubble radius strictly bounded in [0.25..1.60] mm");
    require(std::isfinite(b.world_position_m[0]) && std::isfinite(b.world_position_m[1]) &&
                std::isfinite(b.world_position_m[2]),
            "micro-bubble position finite");
  }

  // Test head pitch forward (+25 deg) shifts sublingual pool centroid anteriorly (+Z local)
  // and lowers centroid along world gravity.
  const auto c_neutral_loc = tl0.pool_centroid_local_m;
  cfg.head_pitch_deg = 25.0f;
  cfg.head_roll_deg = 0.0f;
  sys.set_config(cfg);
  const auto tl_pitch = sys.telemetry();
  const float dz_pitch_mm = (tl_pitch.pool_centroid_local_m[2] - c_neutral_loc[2]) * 1000.0f;
  require(dz_pitch_mm > 2.5f,
          "pitching head forward +25 deg shifts sublingual pool centroid anteriorly (+Z)");

  // Test head roll sideways (+25 deg Left vs -25 deg Right) shifts centroid along lateral gravity.
  cfg.head_pitch_deg = 0.0f;
  cfg.head_roll_deg = 25.0f;
  sys.set_config(cfg);
  const auto tl_roll_l = sys.telemetry();

  cfg.head_roll_deg = -25.0f;
  sys.set_config(cfg);
  const auto tl_roll_r = sys.telemetry();

  const float dx_roll_mm = (tl_roll_l.pool_centroid_local_m[0] - tl_roll_r.pool_centroid_local_m[0]) * 1000.0f;
  require(tl_roll_l.pool_centroid_local_m[0] > c_neutral_loc[0] + 2.0e-3f,
          "rolling head Left (+25 deg) shifts sublingual pool centroid toward +X Left");
  require(tl_roll_r.pool_centroid_local_m[0] < c_neutral_loc[0] - 2.0e-3f,
          "rolling head Right (-25 deg) shifts sublingual pool centroid toward -X Right");
  require(dx_roll_mm > 5.0f, "sideways roll shift amplitude measurable (> 5 mm L vs R)");

  // Verify micro-bubbles pop and reform during jaw opening + swallowing.
  const uint64_t formed_before = tl_roll_r.bubbles_formed;
  cfg.head_roll_deg = 0.0f;
  cfg.jaw_open_deg = 24.0f;
  sys.set_config(cfg);
  require(sys.trigger_swallow(), "manual swallow trigger succeeds with 1.10 mL pool");
  for (int i = 0; i < 80; ++i) {
    sys.step(0.04f);
  }
  const auto tl_after = sys.telemetry();
  require(tl_after.bubbles_popped > 0u, "micro-bubbles pop during jaw shear & swallowing");
  require(tl_after.bubbles_formed > formed_before, "micro-bubbles reform after popping");

  std::printf("[PASS] Test 3 (Micro-Bubbles & Gravity Tilt): bubbles=%zu (comm=%zu, men=%zu, sulc=%zu), "
              "meniscus=%.2f mm, pitch_dZ=+%.2f mm, roll_dX=%.2f mm, popped=%llu, reformed=%llu\n",
              tl0.active_bubble_count, tl0.commissure_bubble_count, tl0.meniscus_bubble_count,
              tl0.sulcus_bubble_count, tl0.meniscus_height_mm, dz_pitch_mm, dx_roll_mm,
              static_cast<unsigned long long>(tl_after.bubbles_popped),
              static_cast<unsigned long long>(tl_after.bubbles_formed - formed_before));
}

// ----------------------------------------------------------------------------
// Test 4: Overflow -> Chin Rivulets -> Viscoelastic Drool -> Floor Puddle
// ----------------------------------------------------------------------------
void test_overflow_chin_rivulets_drool_conservation() {
  OralSalivaConfig cfg{};
  cfg.stimulation_01 = 1.0f;
  cfg.hydration_01 = 0.92f;
  cfg.mucin_richness_01 = 0.65f;
  cfg.auto_swallow_enabled = false;
  cfg.jaw_open_deg = 22.0f;
  cfg.lip_parting_mm = 16.0f;
  cfg.head_pitch_deg = 25.0f;
  cfg.head_roll_deg = 0.0f;
  cfg.floor_y_m = -0.91f;

  OralSalivaSystem sys(cfg);
  sys.set_pool_volume_ml(0.50f);

  float max_rivulet_speed = 0.0f;
  size_t max_active_drool_fils = 0u;
  size_t max_active_drool_drops = 0u;
  for (int i = 0; i < 650; ++i) {
    sys.step(0.02f);
    const auto tl = sys.telemetry();
    max_rivulet_speed = std::max(max_rivulet_speed, tl.chin_rivulet_max_speed_m_s);
    max_active_drool_fils = std::max(max_active_drool_fils, tl.active_drool_filaments);
    max_active_drool_drops = std::max(max_active_drool_drops, tl.active_drool_particles);
  }

  const auto tl = sys.telemetry();
  require(tl.total_overflow_ml > 0.35, "saliva overflows lower lip when auto-swallow disabled + pitched +25 deg");
  require(tl.chin_film_volume_ml > 0.05 && tl.chin_wet_vertex_count >= 12u,
          "overflow wets chin skin surface mesh");
  require(max_rivulet_speed > 0.01f, "downward gravity rivulets flow down chin mesh");
  require(tl.total_drool_overhang_drops >= 3u,
          "saliva detaches at chin overhang as falling drool droplets");
  require(tl.total_drool_filaments_spawned >= 1u && max_active_drool_fils >= 1u,
          "pendant viscoelastic drool filaments spawn at chin overhang");
  require(tl.floor_puddle_volume_ml > 0.02 && tl.active_floor_puddles >= 1u,
          "falling drool hits floor plane and accumulates into floor puddle");
  require(tl.conservation_error_ml < 1e-3,
          "strict total volume conservation across pool + strands + chin + drool + puddle (< 1e-3 mL)");

  const OralWetnessProfile wet = sys.evaluate_wetness_profile();
  require(wet.chin_wet_trail_max_01 > 0.35f, "wetness profile captures live chin drool trail");
  require(wet.inner_lip_wetness_01 > wet.outer_lip_wetness_01 + 0.45f,
          "sharp wet-dry lip transition separates glossy inner vermilion from drier outer lip");
  require(wet.tongue_dorsum_gloss_01 > 0.70f && wet.dental_enamel_gloss_01 > 0.70f,
          "tongue dorsum and dental enamel maintain glossy salivary film");

  std::printf("[PASS] Test 4 (Overflow/Chin/Drool Conservation): overflow=%.3f mL, chin=%.3f mL (%zu wet vtx), "
              "max_riv=%.3f m/s, drops=%llu (peak=%zu), drool_fils=%llu, puddle=%.3f mL, err=%.2e mL\n",
              tl.total_overflow_ml, tl.chin_film_volume_ml, tl.chin_wet_vertex_count,
              max_rivulet_speed, static_cast<unsigned long long>(tl.total_drool_overhang_drops),
              max_active_drool_drops, static_cast<unsigned long long>(tl.total_drool_filaments_spawned),
              tl.floor_puddle_volume_ml, tl.conservation_error_ml);
}

// ----------------------------------------------------------------------------
// Test 5: 3D Mesh Integrity, Skeleton Coupling, Wetness Masks & 1T vs 8T Parity
// ----------------------------------------------------------------------------
void test_meshes_skeleton_and_thread_parity() {
  ProceduralSkeleton skel = make_synthetic_oral_skeleton();

  auto run_scenario = [&](uint32_t threads, OralSalivaTelemetry& out_tl, OralSalivaMeshes& out_meshes,
                          std::vector<float>& out_lip_mask) {
    OralSalivaConfig cfg{};
    cfg.stimulation_01 = 1.0f;
    cfg.hydration_01 = 0.90f;
    cfg.mucin_richness_01 = 0.80f;
    cfg.auto_swallow_enabled = false;
    cfg.head_pitch_deg = 25.0f;
    cfg.jaw_open_deg = 0.0f;
    cfg.tongue_palate_gap_mm = 0.0f;
    cfg.thread_count = threads;

    OralSalivaSystem sys(cfg, skel);
    require(sys.landmarks().attached_to_skeleton, "landmarks extracted directly from ProceduralSkeleton");
    sys.set_pool_volume_ml(0.95f);

    // Phase A: open moderately and drip to establish chin rivulets, drool & floor puddle.
    cfg.jaw_open_deg = 20.0f;
    cfg.lip_parting_mm = 15.0f;
    sys.set_config(cfg);
    for (int i = 0; i < 260; ++i) sys.step(0.02f);

    // Phase B: close briefly then gently part jaw/tongue so fresh strands are live simultaneously!
    cfg.jaw_open_deg = 0.0f;
    cfg.lip_parting_mm = 0.0f;
    cfg.tongue_palate_gap_mm = 0.0f;
    sys.set_config(cfg);
    sys.step(0.02f);

    for (int i = 0; i < 14; ++i) {
      const float f = static_cast<float>(i + 1) / 14.0f;
      cfg.jaw_open_deg = 12.0f * f;
      cfg.lip_parting_mm = 11.0f * f;
      cfg.tongue_palate_gap_mm = 9.0f * f;
      sys.set_config(cfg);
      sys.step(0.02f);
    }

    out_tl = sys.telemetry();
    out_meshes = sys.extract_oral_saliva_meshes();

    // Evaluate per-vertex wet-dry mask across posed upper-lip vermilion (inner -> outer),
    // tongue dorsum, and dental enamel.
    ProceduralBoneMesh lip_test{};
    lip_test.name = "Test_LipMucosa";
    lip_test.material = BoneMaterialKind::LipMucosa;
    const auto mc_w = sys.posed_mouth_center_world();
    const auto fwd_w = sys.posed_head_forward_world();
    const auto up_w = sys.posed_head_up_world();
    for (int i = 0; i < 20; ++i) {
      const float dz = -0.008f + 0.016f * (static_cast<float>(i) / 19.0f);
      lip_test.positions.push_back(mc_w[0] + up_w[0] * 0.008f + fwd_w[0] * dz);
      lip_test.positions.push_back(mc_w[1] + up_w[1] * 0.008f + fwd_w[1] * dz);
      lip_test.positions.push_back(mc_w[2] + up_w[2] * 0.008f + fwd_w[2] * dz);
      lip_test.normals.push_back(fwd_w[0]);
      lip_test.normals.push_back(fwd_w[1]);
      lip_test.normals.push_back(fwd_w[2]);
    }
    out_lip_mask = sys.evaluate_mesh_wetness_mask(lip_test);

    ProceduralBoneMesh tongue_test = make_box_part(
        "Test_Tongue", BoneMaterialKind::TongueDorsumMucosa,
        {-0.01f, 0.60f, 0.04f}, {0.01f, 0.62f, 0.06f});
    const auto tongue_mask = sys.evaluate_mesh_wetness_mask(tongue_test);
    require(!tongue_mask.empty() && tongue_mask[0] > 0.70f,
            "TongueDorsumMucosa wetness mask reports glossy salivary film");

    ProceduralBoneMesh enamel_test = make_box_part(
        "Test_Enamel", BoneMaterialKind::DentalEnamel,
        {-0.01f, 0.61f, 0.07f}, {0.01f, 0.62f, 0.08f});
    const auto enamel_mask = sys.evaluate_mesh_wetness_mask(enamel_test);
    require(!enamel_mask.empty() && enamel_mask[0] > 0.70f,
            "DentalEnamel wetness mask reports glossy salivary pellicle");
  };

  OralSalivaTelemetry tl_1t{}, tl_8t{};
  OralSalivaMeshes m_1t{}, m_8t{};
  std::vector<float> mask_1t, mask_8t;
  run_scenario(1u, tl_1t, m_1t, mask_1t);
  run_scenario(8u, tl_8t, m_8t, mask_8t);

  // Verify all 4 extracted ProceduralBoneMesh outputs are non-empty and geometrically clean.
  verify_mesh_integrity(m_1t.sublingual_pool, "BioFluid_OralSublingualPool", true);
  verify_mesh_integrity(m_1t.saliva_strands, "BioFluid_OralSalivaStrands", true);
  verify_mesh_integrity(m_1t.micro_bubbles, "BioFluid_OralMicroBubbles", true);
  verify_mesh_integrity(m_1t.drool_flow, "BioFluid_OralDroolFlow", true);

  verify_mesh_integrity(m_8t.sublingual_pool, "BioFluid_OralSublingualPool", true);
  verify_mesh_integrity(m_8t.saliva_strands, "BioFluid_OralSalivaStrands", true);
  verify_mesh_integrity(m_8t.micro_bubbles, "BioFluid_OralMicroBubbles", true);
  verify_mesh_integrity(m_8t.drool_flow, "BioFluid_OralDroolFlow", true);

  // Verify attach_oral_saliva_meshes_to_skeleton integrates seamlessly into ProceduralSkeleton.
  const size_t parts_before = skel.parts.size();
  bs::anatomy::attach_oral_saliva_meshes_to_skeleton(skel, m_8t);
  require(skel.parts.size() == parts_before + 4u, "all 4 BioFluid_Oral* meshes attached to skeleton");
  // Re-attaching replaces in place without duplicating parts.
  bs::anatomy::attach_oral_saliva_meshes_to_skeleton(skel, m_8t);
  require(skel.parts.size() == parts_before + 4u, "re-attaching meshes updates in-place cleanly");

  // Verify per-vertex wet-dry transition on LipMucosa.
  require(mask_1t.size() == 20u && mask_1t.front() > 0.72f && mask_1t.back() < 0.35f,
          "LipMucosa wetness mask transitions sharply from wet inner vermilion to drier outer lip");

  // Verify 1T vs 8T parity across telemetry, masks, and all 4 extracted meshes!
  require(std::fabs(tl_1t.pool_volume_ml - tl_8t.pool_volume_ml) < 1e-5f, "1T vs 8T pool parity");
  require(std::fabs(tl_1t.chin_film_volume_ml - tl_8t.chin_film_volume_ml) < 1e-5,
          "1T vs 8T chin film parity");
  require(std::fabs(tl_1t.floor_puddle_volume_ml - tl_8t.floor_puddle_volume_ml) < 1e-5,
          "1T vs 8T floor puddle parity");
  require(tl_1t.active_strand_count == tl_8t.active_strand_count, "1T vs 8T strand count parity");
  require(tl_1t.active_bubble_count == tl_8t.active_bubble_count, "1T vs 8T bubble count parity");
  require(tl_1t.conservation_error_ml < 1e-3 && tl_8t.conservation_error_ml < 1e-3,
          "1T and 8T conservation errors < 1e-3 mL");

  auto check_mesh_parity = [](const ProceduralBoneMesh& a, const ProceduralBoneMesh& b, const char* tag) {
    require(a.positions.size() == b.positions.size(), tag);
    require(a.indices.size() == b.indices.size(), tag);
    float max_dp = 0.0f;
    for (size_t i = 0u; i < a.positions.size(); ++i) {
      max_dp = std::max(max_dp, std::fabs(a.positions[i] - b.positions[i]));
    }
    require(max_dp < 1e-5f, tag);
  };
  check_mesh_parity(m_1t.sublingual_pool, m_8t.sublingual_pool, "1T vs 8T sublingual pool mesh parity");
  check_mesh_parity(m_1t.saliva_strands, m_8t.saliva_strands, "1T vs 8T saliva strands mesh parity");
  check_mesh_parity(m_1t.micro_bubbles, m_8t.micro_bubbles, "1T vs 8T micro bubbles mesh parity");
  check_mesh_parity(m_1t.drool_flow, m_8t.drool_flow, "1T vs 8T drool flow mesh parity");

  for (size_t i = 0u; i < mask_1t.size(); ++i) {
    require(std::fabs(mask_1t[i] - mask_8t[i]) < 1e-6f, "1T vs 8T wetness mask parity");
  }

  std::printf("[PASS] Test 5 (4 Meshes & 1T/8T Parity): pool=%zu/%zu, strands=%zu/%zu, "
              "bubbles=%zu/%zu, drool=%zu/%zu (verts/tris), lip_wet=%.2f->%.2f\n",
              m_8t.sublingual_pool.positions.size() / 3u, m_8t.sublingual_pool.indices.size() / 3u,
              m_8t.saliva_strands.positions.size() / 3u, m_8t.saliva_strands.indices.size() / 3u,
              m_8t.micro_bubbles.positions.size() / 3u, m_8t.micro_bubbles.indices.size() / 3u,
              m_8t.drool_flow.positions.size() / 3u, m_8t.drool_flow.indices.size() / 3u,
              mask_8t.front(), mask_8t.back());
}

}  // namespace

int main() {
  test_glands_mucin_and_swallow();
  test_viscoelastic_saliva_strands();
  test_micro_bubbles_and_gravity_tilt();
  test_overflow_chin_rivulets_drool_conservation();
  test_meshes_skeleton_and_thread_parity();
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  std::printf("[ALL PASS] oral_saliva_system_test (BS_EDITION_FULL=1)\n");
#else
  std::printf("[ALL PASS] oral_saliva_system_test (BS_EDITION_FULL=0)\n");
#endif
  return 0;
}
