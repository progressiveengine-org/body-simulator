// SPDX-License-Identifier: AGPL-3.0-only
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "anatomy/biofluid_cavity_system.h"
#include "core/biofluid_catalog.h"
#include "core/body_params.h"
#include "core/invariants.h"
#include "physics/biofluid_pbf_solver.h"
#include "physics/urinary_flow_physics.h"
#include "physiology/gi_physiology.h"
#include "scene/apartment_life_interactions.h"

namespace {

using bs::scene::ActivityMode;
using bs::scene::ApartmentLifeConfig;
using bs::scene::ApartmentLifeController;
using bs::scene::GlassDrinkState;
using bs::scene::HygieneStepTelemetry;
using bs::scene::MealSpec;
using bs::scene::ShowerHygieneControls;
using bs::scene::SkinSurfaceBridgeState;

void require(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] apartment_life_interactions_test: %s\n", msg);
    std::exit(1);
  }
}

bool is_finite_rgb(const std::array<float, 3>& c) {
  return std::isfinite(c[0]) && std::isfinite(c[1]) && std::isfinite(c[2]) &&
         c[0] >= 0.0f && c[0] <= 1.0f &&
         c[1] >= 0.0f && c[1] <= 1.0f &&
         c[2] >= 0.0f && c[2] <= 1.0f;
}

void test_adult_age_clamp_and_defaults() {
  ApartmentLifeConfig cfg_young{};
  cfg_young.genome.age_years = 11.0;
  cfg_young.genome.sex = bs::BiologicalSex::Female;
  ApartmentLifeController ctrl_young(cfg_young);
  require(std::fabs(ctrl_young.character().age_years - 18.0f) < 1e-4f,
          "age below 18 must strictly clamp to 18.0 years");
  require(std::fabs(ctrl_young.genome().age_years - 18.0) < 1e-6,
          "stored genome age must clamp to 18.0 years");

  ApartmentLifeConfig cfg_old{};
  cfg_old.genome.age_years = 128.0;
  cfg_old.genome.sex = bs::BiologicalSex::Male;
  ApartmentLifeController ctrl_old(cfg_old);
  require(std::fabs(ctrl_old.character().age_years - 95.0f) < 1e-4f,
          "age above 95 must strictly clamp to 95.0 years");

  const bs::anatomy::CavityFluidSpec spec = ctrl_young.export_cavity_fluid_spec();
  require(std::isfinite(spec.gastric_fill_01) && spec.gastric_fill_01 >= 0.0f && spec.gastric_fill_01 <= 1.0f,
          "exported CavityFluidSpec gastric_fill_01 must be finite in [0,1]");
  require(std::isfinite(spec.bladder_fill_01) && spec.bladder_fill_01 >= 0.0f && spec.bladder_fill_01 <= 1.0f,
          "exported CavityFluidSpec bladder_fill_01 must be finite in [0,1]");
  require(spec.urine_osmolarity_mosm_kg >= 50.0f && spec.urine_osmolarity_mosm_kg <= 1200.0f,
          "exported urine osmolarity must be within physiological bounds");

  std::printf("[PASS] Test 0: Adult age clamp [18..95] and baseline CavityFluidSpec export\n");
}

void test_glass_drinking_viscosity_and_closed_loop_hydration() {
  ApartmentLifeConfig cfg{};
  cfg.genome.age_years = 23.0;
  cfg.genome.height_m = 1.74;
  cfg.genome.sex = bs::BiologicalSex::Female;
  cfg.initial_hydration_01 = 0.60f;
  cfg.initial_bladder_volume_ml = 75.0f;
  ApartmentLifeController ctrl(cfg);

  // Verify dynamic rim spill angle increases monotonically as glass empties.
  GlassDrinkState probe_glass{};
  probe_glass.capacity_ml = 300.0f;
  probe_glass.current_volume_ml = 300.0f;
  const float spill_full = bs::scene::compute_glass_spill_angle_deg(probe_glass);
  probe_glass.current_volume_ml = 150.0f;
  const float spill_half = bs::scene::compute_glass_spill_angle_deg(probe_glass);
  probe_glass.current_volume_ml = 30.0f;
  const float spill_low = bs::scene::compute_glass_spill_angle_deg(probe_glass);
  require(spill_full > 5.0f && spill_half > spill_full + 20.0f && spill_low > spill_half + 10.0f,
          "dynamic glass spill angle must rise monotonically as glass empties");

  // Compare pouring rate of Water vs high-viscosity smoothie/syrup at identical tilt angle.
  GlassDrinkState water_g{};
  water_g.capacity_ml = 300.0f;
  water_g.current_volume_ml = 300.0f;
  water_g.liquid_kind = bs::BioFluidKind::Water;
  water_g.liquid_viscosity_pa_s =
      bs::evaluate_biofluid_material(bs::BioFluidKind::Water).zero_shear_viscosity_pa_s;

  GlassDrinkState thick_g = water_g;
  thick_g.liquid_viscosity_pa_s = 0.16f;  // Thick smoothie / syrup (~180x water viscosity)

  const float test_tilt_deg = spill_full + 22.0f;
  const float q_water = bs::scene::compute_glass_pour_rate_ml_s(water_g, test_tilt_deg);
  const float q_thick = bs::scene::compute_glass_pour_rate_ml_s(thick_g, test_tilt_deg);
  require(q_water >= 28.0f && q_water <= 45.0f,
          "water pouring rate at comfortable tilt should be ~35 mL/s");
  require(q_thick > 2.0f && q_water > q_thick * 3.2f,
          "water must pour significantly faster (~4x) than thick smoothie/syrup at same tilt");

  // Drink 250 mL water from 300 mL glass and verify exact conservation + natural swallow pulses.
  ctrl.fill_glass(300.0f, bs::BioFluidKind::Water, -1.0f, 15.0f, 0.0f);
  const float stomach_before = ctrl.character().stomach_fluid_ml;
  const float hyd_before = ctrl.character().hydration_01;
  const float osm_before = ctrl.character().urine_osmolarity_mosm;
  const float bladder_before = ctrl.character().bladder_volume_ml;
  const float urge_before = ctrl.character().bladder_urge_01;

  const float drank_ml = ctrl.drink_target_volume_ml(250.0f, 0.04f);
  const auto& g = ctrl.glass();
  const double sum_ml = static_cast<double>(g.current_volume_ml) + g.total_swallowed_ml + g.total_spilled_ml;
  const double err_ml = std::fabs(sum_ml - 300.0);

  require(std::fabs(drank_ml - 250.0f) < 0.05f, "drink_target_volume_ml must transfer ~250 mL");
  require(std::fabs(g.current_volume_ml - 50.0f) < 0.05f, "glass remaining volume must be ~50 mL");
  require(err_ml < 1.0e-3, "glass_remaining + swallowed + spilled must conserve 300 mL (< 1e-3 mL)");
  require(g.conservation_error_ml < 1.0e-4, "internal double-precision glass conservation must be < 1e-4 mL");
  require(ctrl.oral_saliva().swallow_count >= 10u && ctrl.oral_saliva().swallow_count <= 16u,
          "drinking 250 mL should produce realistic ~18-25 mL swallow pulses (10..16 swallows)");
  require(std::fabs((ctrl.character().stomach_fluid_ml - stomach_before) - 250.0f) < 0.05f,
          "swallowed water must transfer directly into stomach_fluid_ml");

  const float stomach_after_drink = ctrl.character().stomach_fluid_ml;

  // Advance 45 min metabolic time: gastric emptying -> hydration -> low osmolarity -> water diuresis -> bladder fill!
  ctrl.advance_metabolic_time_minutes(45.0f);
  const auto& ch = ctrl.character();
  const float stomach_emptied_ml = stomach_after_drink - ch.stomach_fluid_ml;
  const float bladder_gain_ml = ch.bladder_volume_ml - bladder_before;

  require(stomach_emptied_ml > 180.0f,
          "gastric water must empty exponentially over 45 min (t1/2 ~ 15 min => >180 mL emptied)");
  require(ch.hydration_01 > hyd_before + 0.03f,
          "absorbed water must raise systemic hydration_01");
  require(ch.urine_osmolarity_mosm < osm_before - 200.0f,
          "water load must suppress ADH and lower urine_osmolarity_mosm substantially");
  require(ch.urine_production_rate_ml_min > 3.5f,
          "renal water diuresis must elevate urine production rate (> 3.5 mL/min)");
  require(bladder_gain_ml > 150.0f,
          "45 min post-water diuresis must fill bladder substantially (> +150 mL)");
  require(ch.bladder_urge_01 > urge_before + 0.30f,
          "bladder filling must substantially elevate bladder_urge_01");

  // Verify CavityFluidSpec reflects elevated bladder fill and dilute urine osmolarity.
  const bs::anatomy::CavityFluidSpec cspec = ctrl.export_cavity_fluid_spec();
  require(cspec.bladder_fill_01 > 0.45f && cspec.urine_osmolarity_mosm_kg < 300.0f,
          "exported CavityFluidSpec must reflect live post-drinking bladder fill and dilute osmolarity");

  // Also test open-lip spill conservation into BioFluidSolver floor puddles.
  ctrl.fill_glass(120.0f, bs::BioFluidKind::Water);
  ctrl.step_drinking(1.5f, 85.0f, false);
  require(ctrl.glass().total_spilled_ml > 15.0, "tilting without lip seal must spill liquid");
  require(ctrl.glass().conservation_error_ml < 1.0e-4, "spilling must preserve exact glass volume conservation");

  std::printf(
      "[PASS] Test 1: Glass drink (Q_water=%.1f vs Q_thick=%.1f mL/s, err=%.2e mL) & 45m hydration "
      "(hyd %.2f->%.2f, osm %.0f->%.0f mOsm, bladder +%.1f mL, urge %.2f->%.2f)\n",
      q_water, q_thick, err_ml, hyd_before, ch.hydration_01, osm_before,
      ch.urine_osmolarity_mosm, bladder_gain_ml, urge_before, ch.bladder_urge_01);
}

void test_toilet_urination_and_flush_cycle() {
  ApartmentLifeConfig cfg{};
  cfg.genome.age_years = 24.0;
  cfg.genome.height_m = 1.72;
  cfg.genome.sex = bs::BiologicalSex::Female;
  cfg.initial_bladder_volume_ml = 320.0f;
  cfg.initial_hydration_01 = 0.55f;
  ApartmentLifeController ctrl(cfg);
  ctrl.set_bladder_state(320.0f, 620.0f);

  const std::array<float, 3> clean_rgb = ctrl.toilet().bowl.bowl_water_rgb;
  const float initial_bladder = ctrl.character().bladder_volume_ml;

  ctrl.sit_on_toilet(true, true, true, false);
  require(ctrl.toilet().seated_on_toilet && ctrl.toilet().garment_lowered,
          "character must be seated with garment lowered");
  require(ctrl.toilet().pelvic_alignment_error_m < 1.0e-4f,
          "pelvis must align cleanly over toilet bowl center");

  // Relax urinary sphincter with gentle Valsalva strain and step until voiding completes.
  for (int i = 0; i < 600 && !ctrl.toilet().urinary_voiding_complete; ++i) {
    ctrl.step_toilet_straining(0.05f, 0.18f, true, false);
  }

  const auto& t = ctrl.toilet();
  const float pvr_ml = ctrl.character().bladder_volume_ml;
  const float bowl_urine_ml = t.bowl.bowl_urine_ml;
  const double mass_err_ml = std::fabs((static_cast<double>(pvr_ml) + static_cast<double>(bowl_urine_ml)) -
                                       static_cast<double>(initial_bladder));

  require(t.urinary_voiding_complete, "unobstructed seated urinary voiding must complete cleanly");
  require(bowl_urine_ml > 200.0f, "bowl_urine_ml must exceed 200 mL after voiding 320 mL bladder");
  require(pvr_ml < 15.0f, "healthy adult post-void residual (PVR) must be < 15 mL");
  require(mass_err_ml < 0.05, "bladder + bowl urine mass conservation error must be < 0.05 mL");
  require(t.urine_conservation_error_ml < 0.05, "UrinaryFlowEngine coupled conservation error must be < 0.05 mL");
  require(t.urine_peak_flow_ml_s > 15.0f, "peak urinary flow Q_max should match healthy ICS uroflowmetry");
  require(t.bowl.bowl_water_ml > t.bowl.clean_water_baseline_ml + 200.0f,
          "voided urine must increase total toilet bowl water volume");
  require(is_finite_rgb(t.bowl.bowl_water_rgb), "bowl water RGB must remain finite in [0,1]");
  const float bowl_b_post_void = t.bowl.bowl_water_rgb[2];
  require(bowl_b_post_void < clean_rgb[2] - 0.10f,
          "urine mixing must tint bowl water slightly amber/straw (blue channel drops)");

  // Trigger 3.5 s helical siphon flush and verify clean clear bowl restoration.
  ctrl.trigger_toilet_flush();
  require(ctrl.toilet().bowl.flush_active, "trigger_toilet_flush must activate flush cycle");
  ctrl.step_flush(1.2f);
  require(ctrl.toilet().bowl.flush_active && ctrl.toilet().bowl.flush_vortex_omega_rad_s > 5.0f,
          "mid-flush must maintain active helical vortex rotation");
  ctrl.step_flush(2.5f);

  const auto& b_after = ctrl.toilet().bowl;
  require(!b_after.flush_active, "flush must complete after 3.5 s");
  require(b_after.bowl_urine_ml == 0.0f, "flush must clear bowl_urine_ml to exact zero");
  require(b_after.bowl_solid_mass_g == 0.0f, "flush must clear bowl_solid_mass_g to exact zero");
  require(b_after.bowl_turbidity_01 < 0.01f, "flush must restore crystal clear turbidity (< 0.01)");
  require(std::fabs(b_after.bowl_water_ml - 1800.0f) < 1.0f, "flush must restore ~1800 mL clean water");
  require(std::fabs(b_after.bowl_water_rgb[2] - clean_rgb[2]) < 1e-4f,
          "flush must restore clean clear bowl water color");
  require(b_after.total_flushes == 1u, "flush counter must increment");

  std::printf(
      "[PASS] Test 2: Toilet urination & flush (voided=%.1f mL, PVR=%.2f mL, Qmax=%.1f mL/s, "
      "err=%.4f mL, bowl_B %.2f->%.2f->%.2f)\n",
      bowl_urine_ml, pvr_ml, t.urine_peak_flow_ml_s, mass_err_ml,
      clean_rgb[2], bowl_b_post_void, b_after.bowl_water_rgb[2]);
}

void test_toilet_valsalva_defecation_bristol_1_4_7() {
  ApartmentLifeConfig cfg{};
  cfg.genome.age_years = 26.0;
  cfg.genome.sex = bs::BiologicalSex::Female;
  cfg.initial_bladder_volume_ml = 40.0f;
  ApartmentLifeController ctrl(cfg);

  // --- Case A: Bristol 1 (Hard dry pellets, high viscosity ~68 Pa*s) ---
  ctrl.set_bowel_state(120.0f, 1.0f, 0.0f);
  ctrl.sit_on_toilet(true, true, true, false);
  const float angle_resting = ctrl.toilet().anorectal_angle_deg;

  // Light strain (0.20) must open anorectal angle > 125 deg and raise P_abd,
  // yet Bristol 1 high Bingham yield resistance must block evacuation!
  for (int i = 0; i < 60; ++i) {
    ctrl.step_toilet_straining(0.05f, 0.20f, false, true);
  }
  require(ctrl.toilet().p_abd_cmh2o > 12.0f, "light Valsalva strain must elevate p_abd_cmh2o");
  require(ctrl.toilet().anorectal_angle_deg > 125.0f && ctrl.toilet().anorectal_angle_deg > angle_resting + 20.0f,
          "pelvic floor puborectalis relaxation must straighten anorectal angle > 125 deg");
  require(ctrl.toilet().session_stool_evacuated_ml < 0.1f,
          "Bristol 1 hard pellets must resist evacuation at light strain (0.20)");

  // Firmer straining (0.70) must overcome yield threshold and expel discrete pellets with splash impulses!
  for (int i = 0; i < 450 && ctrl.character().rectal_stool_volume_ml > 0.5f; ++i) {
    ctrl.step_toilet_straining(0.05f, 0.70f, false, true);
  }
  const float b1_rem = ctrl.character().rectal_stool_volume_ml;
  const float b1_evac = ctrl.toilet().session_stool_evacuated_ml;
  const float b1_peak_q = ctrl.toilet().stool_peak_flow_ml_s;
  const float b1_turb = ctrl.toilet().bowl.bowl_turbidity_01;
  const uint32_t b1_pellets = ctrl.toilet().pellets_evacuated_count;
  const double b1_err = std::fabs((static_cast<double>(b1_rem) + static_cast<double>(b1_evac)) - 120.0);

  require(ctrl.toilet().p_abd_cmh2o > 52.0f, "firm straining (0.70) must produce strong P_abd surge");
  require(b1_evac > 95.0f, "Bristol 1 must evacuate cleanly under firm straining (0.70)");
  require(b1_pellets >= 5u, "Bristol 1 must expel multiple discrete pellets");
  require(ctrl.toilet().bowl.splash_impulses >= b1_pellets,
          "each discrete Bristol 1 pellet must trigger a bowl splash impulse");
  require(b1_err < 1.0e-3 && ctrl.toilet().stool_conservation_error_ml < 1.0e-3,
          "Bristol 1 stool volume conservation must hold (< 1e-3 mL)");

  // Flush clean before Bristol 4.
  ctrl.trigger_toilet_flush();
  ctrl.step_flush(4.0f);
  require(ctrl.toilet().bowl.bowl_solid_mass_g == 0.0f && ctrl.toilet().bowl.bowl_turbidity_01 < 0.01f,
          "flush between Bristol trials must clear solid mass and turbidity");

  // --- Case B: Bristol 4 (Healthy smooth cohesive bolus, moderate viscosity ~6.9 Pa*s) ---
  ctrl.set_bowel_state(160.0f, 4.0f, 0.0f);
  ctrl.sit_on_toilet(true, true, true, false);
  for (int i = 0; i < 240 && ctrl.character().rectal_stool_volume_ml > 0.5f; ++i) {
    ctrl.step_toilet_straining(0.05f, 0.40f, false, true);
  }
  const float b4_rem = ctrl.character().rectal_stool_volume_ml;
  const float b4_evac = ctrl.toilet().session_stool_evacuated_ml;
  const float b4_peak_q = ctrl.toilet().stool_peak_flow_ml_s;
  const float b4_turb = ctrl.toilet().bowl.bowl_turbidity_01;
  const double b4_err = std::fabs((static_cast<double>(b4_rem) + static_cast<double>(b4_evac)) - 160.0);

  require(b4_evac > 155.0f, "Bristol 4 cohesive bolus must smoothly evacuate at moderate strain (0.40)");
  require(b4_peak_q > b1_peak_q * 1.5f, "Bristol 4 peak flow must exceed constipated Bristol 1");
  require(b4_err < 1.0e-3 && ctrl.toilet().stool_conservation_error_ml < 1.0e-3,
          "Bristol 4 stool volume conservation must hold (< 1e-3 mL)");
  require(ctrl.toilet().bowl.bowl_solid_mass_g > 150.0f, "evacuated Bristol 4 mass must accumulate in bowl");

  // Flush clean before Bristol 7.
  ctrl.trigger_toilet_flush();
  ctrl.step_flush(4.0f);

  // --- Case C: Bristol 7 (Watery diarrhea, low viscosity 0.025 Pa*s) ---
  ctrl.set_bowel_state(180.0f, 7.0f, 0.95f);
  ctrl.sit_on_toilet(true, true, true, false);
  require(ctrl.character().colonic_viscosity_pa_s < 0.05f,
          "Bristol 7 GI physiology must couple low colonic viscosity (~0.025 Pa*s)");

  // Minimal strain (0.10) must already cause rapid high-flow liquid evacuation!
  for (int i = 0; i < 120 && ctrl.character().rectal_stool_volume_ml > 0.5f; ++i) {
    ctrl.step_toilet_straining(0.05f, 0.10f, false, true);
  }
  const float b7_rem = ctrl.character().rectal_stool_volume_ml;
  const float b7_evac = ctrl.toilet().session_stool_evacuated_ml;
  const float b7_peak_q = ctrl.toilet().stool_peak_flow_ml_s;
  const float b7_turb = ctrl.toilet().bowl.bowl_turbidity_01;
  const double b7_err = std::fabs((static_cast<double>(b7_rem) + static_cast<double>(b7_evac)) - 180.0);

  require(b7_evac > 178.0f, "Bristol 7 watery diarrhea must evacuate rapidly even at minimal strain (0.10)");
  require(b7_peak_q > b4_peak_q * 2.0f,
          "Bristol 7 diarrhea peak flow must be substantially higher than Bristol 4");
  require(b7_turb > b4_turb + 0.25f && b7_turb > 0.65f,
          "Bristol 7 diarrhea must strongly increase toilet bowl turbidity");
  require(b7_err < 1.0e-3 && ctrl.toilet().stool_conservation_error_ml < 1.0e-3,
          "Bristol 7 stool volume conservation must hold (< 1e-3 mL)");

  // Verify final flush clears severe diarrhea turbidity completely.
  ctrl.trigger_toilet_flush();
  ctrl.step_flush(3.6f);
  require(!ctrl.toilet().bowl.flush_active && ctrl.toilet().bowl.bowl_turbidity_01 < 0.01f &&
              ctrl.toilet().bowl.bowl_solid_mass_g == 0.0f,
          "final flush must restore clean clear bowl after Bristol 7 diarrhea");

  std::printf(
      "[PASS] Test 3: Bristol 1/4/7 Valsalva defecation "
      "(B1: %u pellets Q=%.1f turb=%.2f | B4: Q=%.1f turb=%.2f | B7: Q=%.1f turb=%.2f, angle=%.1f deg)\n",
      b1_pellets, b1_peak_q, b1_turb, b4_peak_q, b4_turb, b7_peak_q, b7_turb,
      ctrl.toilet().anorectal_angle_deg);
}

void test_shower_wash_and_towel_drying_conservation() {
  ApartmentLifeConfig cfg{};
  cfg.genome.age_years = 23.0;
  cfg.genome.sex = bs::BiologicalSex::Female;
  cfg.initial_skin_sebum_ug_cm2 = 140.0f;
  ApartmentLifeController ctrl(cfg);

  // Set cold skin with elevated sweat, blood, and dandruff residues.
  SkinSurfaceBridgeState dirty = ctrl.skin();
  dirty.skin_temp_c = 28.5f;
  dirty.skin_sebum_ug_cm2 = 140.0f;
  dirty.baseline_sebum_ug_cm2 = 140.0f;
  dirty.surface_sweat_residue_01 = 0.85f;
  dirty.surface_blood_residue_01 = 0.40f;
  dirty.surface_dandruff_residue_01 = 0.65f;
  ctrl.set_skin_surface_state(dirty);

  const float sebum_initial = ctrl.skin().skin_sebum_ug_cm2;
  const float temp_initial = ctrl.skin().skin_temp_c;

  // Turn on warm soapy shower for 35 s.
  ShowerHygieneControls shower_ctrl{};
  shower_ctrl.shower_on = true;
  shower_ctrl.shower_water_temp_c = 39.0f;
  shower_ctrl.shower_flow_l_min = 9.5f;
  shower_ctrl.soap_applied = true;
  shower_ctrl.shampoo_applied = true;
  const HygieneStepTelemetry shower_tel = ctrl.step_shower_and_hygiene(35.0f, shower_ctrl);

  const float wet_after_shower = ctrl.skin().skin_wetness_01;
  const float sebum_after_shower = ctrl.skin().skin_sebum_ug_cm2;
  const float sebum_reduction_frac = (sebum_initial - sebum_after_shower) / sebum_initial;

  require(shower_tel.shower_water_emitted_ml > 4000.0f, "35 s shower must emit realistic warm water volume");
  require(wet_after_shower > 0.90f, "shower must wet skin > 0.90");
  require(ctrl.skin().hair_wetness_01 > 0.90f, "shower must wet hair > 0.90");
  require(sebum_reduction_frac > 0.80f && sebum_reduction_frac <= 0.90f,
          "warm soapy shower must wash sebum down by > 80% (target ~88%)");
  require(ctrl.skin().surface_sweat_residue_01 < 0.02f, "shower must wash away surface sweat");
  require(ctrl.skin().surface_blood_residue_01 < 0.02f, "shower must wash away surface blood residue");
  require(ctrl.skin().surface_dandruff_residue_01 < 0.02f, "shampoo shower must wash away dandruff");
  require(ctrl.skin().skin_temp_c > temp_initial + 5.0f, "warm shower must warm cold skin");

  // Turn off shower and dry with BathTowel -> verify exact water mass conservation!
  const double pre_towel_skin_ml = static_cast<double>(ctrl.skin().skin_water_ml);
  const double pre_towel_hair_ml = static_cast<double>(ctrl.skin().hair_water_ml);
  const double pre_towel_total_ml = pre_towel_skin_ml + pre_towel_hair_ml + static_cast<double>(ctrl.towel().absorbed_water_ml);

  ShowerHygieneControls towel_ctrl{};
  towel_ctrl.shower_on = false;
  towel_ctrl.towel_drying_active = true;
  towel_ctrl.dry_hair_with_towel = true;
  towel_ctrl.towel_wipe_effort_01 = 0.90f;
  const HygieneStepTelemetry towel_tel = ctrl.step_shower_and_hygiene(22.0f, towel_ctrl);

  const double post_towel_total_ml = static_cast<double>(ctrl.skin().skin_water_ml) +
                                     static_cast<double>(ctrl.skin().hair_water_ml) +
                                     static_cast<double>(ctrl.towel().absorbed_water_ml);
  const double water_cons_err = std::fabs(post_towel_total_ml - pre_towel_total_ml);
  const double skin_transfer_err = std::fabs(
      (pre_towel_skin_ml - static_cast<double>(ctrl.skin().skin_water_ml)) -
      static_cast<double>(ctrl.towel().water_from_skin_ml));

  require(ctrl.skin().skin_wetness_01 < 0.15f, "bath towel drying must lower skin_wetness_01 < 0.15");
  require(ctrl.towel().absorbed_water_ml > 120.0f && ctrl.towel().saturation_01 > 0.25f,
          "bath towel must absorb transferred skin + hair water cleanly");
  require(water_cons_err < 1.0e-3 && towel_tel.towel_conservation_error_ml < 1.0e-4,
          "skin + hair + towel water mass must be strictly conserved (< 1e-3 mL)");
  require(skin_transfer_err < 1.0e-3,
          "exact water mass removed from skin must match towel.water_from_skin_ml");

  std::printf(
      "[PASS] Test 4: Shower wash (wet=%.2f, sebum -%.1f%%, temp %.1f->%.1f C) & towel drying "
      "(skin wet -> %.2f, towel=%.1f mL sat=%.2f, err=%.2e mL)\n",
      wet_after_shower, sebum_reduction_frac * 100.0f, temp_initial, ctrl.skin().skin_temp_c,
      ctrl.skin().skin_wetness_01, ctrl.towel().absorbed_water_ml,
      ctrl.towel().saturation_01, water_cons_err);
}

void test_meal_gi_transit_and_yoga_sleep_recovery() {
  ApartmentLifeConfig cfg{};
  cfg.genome.age_years = 28.0;
  cfg.genome.sex = bs::BiologicalSex::Female;
  cfg.initial_fatigue_01 = 0.30f;
  cfg.initial_rectal_stool_ml = 60.0f;
  ApartmentLifeController ctrl(cfg);

  // Eat a hearty meal and verify gastric load + GI transit + stool buildup over 180 min.
  MealSpec meal{};
  meal.solid_mass_g = 420.0f;
  meal.fluid_volume_ml = 180.0f;
  meal.fat_fraction_01 = 0.35f;
  meal.fiber_fraction_01 = 0.25f;
  ctrl.perform_eat_food(meal);

  require(ctrl.character().stomach_food_g >= 419.0f, "meal solid mass must enter stomach");
  require(ctrl.character().prandial_state_01 > 0.80f, "meal must raise prandial_state_01");
  const float food_after_meal = ctrl.character().stomach_food_g;
  const float stool_before_transit = ctrl.character().rectal_stool_volume_ml;

  // Yoga session increases HR, fatigue, and sweat film.
  ctrl.step_rest_sleep_or_yoga(30.0f, ActivityMode::YogaExercise, 0.80f);
  require(ctrl.character().heart_rate_bpm > 105.0f, "vigorous yoga must elevate heart rate");
  require(ctrl.character().fatigue_01 > 0.40f, "yoga session must raise fatigue_01");
  require(ctrl.skin().skin_wetness_01 > 0.05f, "yoga sweating must moisten skin surface");
  const float fatigue_post_yoga = ctrl.character().fatigue_01;

  // Sleep 180 min in bed: supine gravity_dir, lower HR, fatigue recovery, meal digestion -> stool accumulation!
  ctrl.step_rest_sleep_or_yoga(180.0f, ActivityMode::Sleeping, 0.0f);
  require(ctrl.character().fatigue_01 < fatigue_post_yoga - 0.25f, "sleep must recover fatigue cleanly");
  require(ctrl.character().heart_rate_bpm < 58.0f, "sleep must lower resting heart rate");
  require(ctrl.character().stomach_food_g < food_after_meal * 0.45f,
          "3.5 hours total transit must digest and empty majority of gastric solid meal");
  require(ctrl.character().rectal_stool_volume_ml > stool_before_transit + 35.0f,
          "digested chyme transit must accumulate colonic/rectal stool volume");

  const bs::anatomy::CavityFluidSpec supine_spec = ctrl.export_cavity_fluid_spec();
  require(supine_spec.gravity_dir[2] < -0.9f,
          "sleeping supine in bed must orient exported CavityFluidSpec gravity along -Z");

  std::printf(
      "[PASS] Test 5: Meal GI transit, yoga exertion & supine sleep recovery "
      "(food %.0f->%.0f g, stool %.0f->%.0f mL, fatigue %.2f->%.2f)\n",
      food_after_meal, ctrl.character().stomach_food_g,
      stool_before_transit, ctrl.character().rectal_stool_volume_ml,
      fatigue_post_yoga, ctrl.character().fatigue_01);
}

}  // namespace

int main() {
  std::printf("=== Running apartment_life_interactions_test (edition=%s) ===\n",
              bs::is_full_edition() ? "FULL" : "CENSORED");
  test_adult_age_clamp_and_defaults();
  test_glass_drinking_viscosity_and_closed_loop_hydration();
  test_toilet_urination_and_flush_cycle();
  test_toilet_valsalva_defecation_bristol_1_4_7();
  test_shower_wash_and_towel_drying_conservation();
  test_meal_gi_transit_and_yoga_sleep_recovery();
  std::printf("=== ALL apartment_life_interactions_test CHECKS PASSED ===\n");
  return 0;
}
