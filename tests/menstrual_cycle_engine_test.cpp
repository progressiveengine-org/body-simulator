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
#include "core/body_params.h"
#include "physics/biofluid_pbf_solver.h"
#include "physics/cloth_residue_soiling.h"
#include "physics/cloth_wetting_solver.h"
#include "physiology/menstrual_cycle_engine.h"

namespace {

using bs::BiologicalSex;
using bs::BodyGenome;
using bs::anatomy::BoneMaterialKind;
using bs::anatomy::ProceduralBoneMesh;
using bs::physics::BioFluidEmitter;
using bs::physics::BioFluidRheology;
using bs::physics::BioFluidSolver;
using bs::physics::ClothEvaporationEnvironment;
using bs::physics::ClothResidueChannel;
using bs::physics::ClothResidueSoilingStats;
using bs::physics::ClothResidueSoilingSystem;
using bs::physics::ClothWettingSolver;
using bs::physics::GarmentSoilingProfileKind;
using bs::physics::LaundryWashReport;
using bs::physics::LaundryWashSpec;
using bs::physics::TextilePresetKind;
using bs::physics::make_textile_wetting_material;
using bs::physiology::MenstrualCycleConfig;
using bs::physiology::MenstrualCyclePhase;
using bs::physiology::MenstrualCycleSession;
using bs::physiology::MenstrualCycleState;
using bs::physiology::MenstrualCycleStatus;
using bs::physiology::MenstrualHygieneActionIntent;
using bs::physiology::MenstrualMassLedger;
using bs::physiology::MenstrualOutflowAnatomyAnchor;
using bs::physiology::MenstrualOutflowState;
using bs::physiology::MenstrualPosture;
using bs::physiology::MenstrualStepBridgeReport;
using bs::physiology::SanitaryProductKind;
using bs::physiology::SanitaryProtectionState;
using bs::physiology::evaluate_menstrual_cycle_state;
using bs::physiology::evaluate_menstrual_cycle_state_from_genome;
using bs::physiology::evaluate_menstrual_outflow_anatomy_anchor;
using bs::physiology::evaluate_menstrual_oxidation_from_hours;
using bs::physiology::evaluate_menstrual_oxidation_rgb;
using bs::physiology::populate_menstrual_biofluid_emitter;
using bs::physiology::step_menstrual_outflow_and_cloth;

constexpr float kPi = 3.14159265358979323846f;

void require(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] menstrual_cycle_engine_test: %s\n", msg);
    std::exit(1);
  }
}

BodyGenome make_hannah_genome() {
  BodyGenome g{};
  g.age_years = 22.0;
  g.height_m = 1.74;
  g.sex = BiologicalSex::Female;
  g.physiology.parity_count = 0.0;
  g.physiology.pregnancy_weeks = 0.0;
  g.physiology.menstrual_cycle_day = 2.0;
  g.preset_id = "hannah_moeller";
  return g;
}

/// Parametric 3D white cotton panties mesh with narrow crotch gusset around (0, -0.135, 0).
ProceduralBoneMesh make_cotton_panties_mesh(int nu = 24, int nv_seg = 12) {
  ProceduralBoneMesh m{};
  m.name = "Test_CottonPanties";
  m.material = BoneMaterialKind::ClothLayer0Cotton;
  const size_t nv = static_cast<size_t>((nu + 1) * (nv_seg + 1));
  m.positions.reserve(nv * 3u);
  m.normals.reserve(nv * 3u);
  m.vertex_uv.reserve(nv * 2u);
  m.vertex_ao.assign(nv, 250u);

  for (int j = 0; j <= nv_seg; ++j) {
    const float v = static_cast<float>(j) / static_cast<float>(nv_seg);
    const float y = -0.14f + v * 0.24f;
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
      m.normals.push_back(std::sin(theta));
      m.normals.push_back(v < 0.15f ? -0.45f : 0.0f);
      m.normals.push_back(std::cos(theta));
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

bool state_is_all_finite(const MenstrualCycleState& s) {
  return std::isfinite(s.evaluated_age_years) &&
         std::isfinite(s.cycle_length_days) &&
         std::isfinite(s.cycle_day) &&
         std::isfinite(s.fsh_iu_l) &&
         std::isfinite(s.lh_iu_l) &&
         std::isfinite(s.estradiol_pg_ml) &&
         std::isfinite(s.progesterone_ng_ml) &&
         std::isfinite(s.pgf2a_pg_ml) &&
         std::isfinite(s.pge2_pg_ml) &&
         std::isfinite(s.cramping_intensity_01) &&
         std::isfinite(s.endometrial_thickness_mm) &&
         std::isfinite(s.cervical_os_dilation_delta_mm) &&
         std::isfinite(s.basal_body_temp_c) &&
         std::isfinite(s.breast_volume_gain_pct) &&
         std::isfinite(s.luteal_ecf_retention_kg) &&
         std::isfinite(s.cervical_mucus_spinnbarkeit_cm) &&
         std::isfinite(s.instantaneous_shed_rate_ml_day);
}

bool outflow_is_all_finite(const MenstrualOutflowState& o) {
  return std::isfinite(o.uterine_cavity_fluid_ml) &&
         std::isfinite(o.vaginal_fornix_pool_ml) &&
         std::isfinite(o.perineal_surface_film_ml) &&
         std::isfinite(o.uterine_expulsion_rate_ml_s) &&
         std::isfinite(o.vaginal_outflow_rate_ml_s) &&
         std::isfinite(o.external_leak_rate_ml_s) &&
         std::isfinite(o.oxidation_01) &&
         std::isfinite(o.viscosity_high_shear_mpa_s) &&
         std::isfinite(o.viscosity_zero_shear_pa_s) &&
         std::isfinite(o.fluid_linear_rgb[0]) &&
         std::isfinite(o.fluid_linear_rgb[1]) &&
         std::isfinite(o.fluid_linear_rgb[2]);
}

// ============================================================================
// Test Group A: 28-Day (and 21..35-Day) Endocrine, BBT, Endometrial & Mucus Curves
// ============================================================================
void test_a_endocrine_bbt_endometrial_curves() {
  const BodyGenome hannah = make_hannah_genome();
  const MenstrualCycleConfig cfg{};

  const MenstrualCycleState d1 = evaluate_menstrual_cycle_state(hannah, 1.0f, cfg);
  const MenstrualCycleState d2 = evaluate_menstrual_cycle_state(hannah, 2.0f, cfg);
  const MenstrualCycleState d5_end = evaluate_menstrual_cycle_state(hannah, 5.99f, cfg);
  const MenstrualCycleState d8 = evaluate_menstrual_cycle_state(hannah, 8.0f, cfg);
  const MenstrualCycleState d10_5 = evaluate_menstrual_cycle_state(hannah, 10.5f, cfg);
  const MenstrualCycleState d12_8 = evaluate_menstrual_cycle_state(hannah, 12.8f, cfg);
  const MenstrualCycleState d13_5 = evaluate_menstrual_cycle_state(hannah, 13.5f, cfg);
  const MenstrualCycleState d14 = evaluate_menstrual_cycle_state(hannah, 14.0f, cfg);
  const MenstrualCycleState d15_5 = evaluate_menstrual_cycle_state(hannah, 15.5f, cfg);
  const MenstrualCycleState d21 = evaluate_menstrual_cycle_state(hannah, 21.0f, cfg);
  const MenstrualCycleState d24 = evaluate_menstrual_cycle_state(hannah, 24.0f, cfg);
  const MenstrualCycleState d25 = evaluate_menstrual_cycle_state(hannah, 25.0f, cfg);

  // 4 anatomical phases across Days 1..28
  require(d1.cycle_active && d1.status == MenstrualCycleStatus::ReproductiveActive, "Hannah active");
  require(d1.phase == MenstrualCyclePhase::Menstrual && d2.phase == MenstrualCyclePhase::Menstrual, "Days 1-2 Menstrual");
  require(d5_end.phase == MenstrualCyclePhase::Menstrual, "Day 5.99 Menstrual");
  require(d8.phase == MenstrualCyclePhase::Follicular && d13_5.phase == MenstrualCyclePhase::Follicular, "Days 8-13.5 Follicular");
  require(d14.phase == MenstrualCyclePhase::Ovulatory && d15_5.phase == MenstrualCyclePhase::Ovulatory, "Days 14-15.5 Ovulatory");
  require(d21.phase == MenstrualCyclePhase::Luteal && d25.phase == MenstrualCyclePhase::Luteal, "Days 21-25 Luteal");

  // Sharp day-13.5 LH surge & co-occurring FSH surge
  require(d13_5.lh_iu_l > 42.0f, "LH day-13.5 surge > 42 IU/L");
  require(d13_5.lh_iu_l > 7.0f * d8.lh_iu_l && d13_5.lh_iu_l > 8.0f * d21.lh_iu_l, "LH surge >> follicular/luteal baseline");
  require(d13_5.fsh_iu_l > 14.0f && d13_5.fsh_iu_l > d10_5.fsh_iu_l && d13_5.fsh_iu_l > d21.fsh_iu_l, "FSH surge at ovulation");

  // Biphasic Estradiol E2 (primary late follicular peak -> dip -> secondary mid-luteal peak)
  require(d12_8.estradiol_pg_ml > 230.0f, "E2 primary peak > 230 pg/mL");
  require(d15_5.estradiol_pg_ml < 0.55f * d12_8.estradiol_pg_ml, "E2 post-ovulatory dip");
  require(d21.estradiol_pg_ml > d15_5.estradiol_pg_ml + 35.0f && d21.estradiol_pg_ml > 135.0f, "E2 secondary luteal peak");

  // Progesterone P4 mid-luteal peak
  require(d8.progesterone_ng_ml < 0.8f, "P4 follicular baseline < 0.8 ng/mL");
  require(d21.progesterone_ng_ml > 14.0f && d21.progesterone_ng_ml > 20.0f * d8.progesterone_ng_ml, "P4 mid-luteal peak > 14 ng/mL");

  // Prostaglandin PGF2a & uterine myometrial cramping surge Days 1-3
  require(d2.pgf2a_pg_ml > 160.0f && d2.pgf2a_pg_ml > 5.0f * d12_8.pgf2a_pg_ml, "PGF2a menstrual surge");
  require(d2.cramping_intensity_01 > 0.30f && d12_8.cramping_intensity_01 < 0.02f, "Myometrial cramping active Days 1-3");
  require(d2.spiral_arteriole_vasoconstriction_01 > 0.70f, "Spiral arteriole vasoconstriction Day 2");

  // Basal body temperature (+0.43 deg C luteal thermogenic shift)
  const float bbt_shift = d21.basal_body_temp_c - d8.basal_body_temp_c;
  require(d8.basal_body_temp_c >= 36.30f && d8.basal_body_temp_c <= 36.40f, "Follicular BBT ~36.35 C");
  require(d21.basal_body_temp_c >= 36.73f && d21.basal_body_temp_c <= 36.83f, "Luteal BBT ~36.78 C");
  require(bbt_shift >= 0.38f && bbt_shift <= 0.48f, "Luteal BBT shift ~+0.43 C");

  // Endometrial thickness: 1.8 mm end of menses -> 10.5 mm late follicular -> 13.5 mm mid-luteal -> sloughing
  require(d5_end.endometrial_thickness_mm >= 1.75f && d5_end.endometrial_thickness_mm <= 1.90f, "Endometrium 1.8 mm end of menses");
  require(d13_5.endometrial_thickness_mm >= 9.8f && d13_5.endometrial_thickness_mm <= 10.7f, "Endometrium ~10.5 mm late follicular");
  require(d21.endometrial_thickness_mm >= 13.3f && d21.endometrial_thickness_mm <= 13.7f, "Endometrium 13.5 mm mid-luteal");
  require(d1.endometrial_thickness_mm > d2.endometrial_thickness_mm &&
          d2.endometrial_thickness_mm > d5_end.endometrial_thickness_mm, "Progressive functionalis sloughing Days 1-5");

  // Cervical os dilation (+1.6..2.4 mm during menses Days 1-3 and ovulation)
  require(d2.cervical_os_dilation_delta_mm >= 1.6f && d2.cervical_os_dilation_delta_mm <= 2.4f, "Cervical os menstrual dilation");
  require(d14.cervical_os_dilation_delta_mm >= 1.8f && d14.cervical_os_dilation_delta_mm <= 2.5f, "Cervical os ovulatory dilation");
  require(d8.cervical_os_dilation_delta_mm < 0.4f && d21.cervical_os_dilation_delta_mm < 0.4f, "Cervical os closed mid-follicular/luteal");

  // Luteal breast fullness (+5..9%) & ECF fluid retention (+0.4..0.9 kg)
  require(d24.breast_volume_gain_pct >= 5.0f && d24.breast_volume_gain_pct <= 9.0f, "Luteal breast gain +5..9%");
  require(d24.breast_tenderness_01 > 0.45f && d8.breast_tenderness_01 < 0.05f, "Luteal breast tenderness");
  require(d25.luteal_ecf_retention_kg >= 0.40f && d25.luteal_ecf_retention_kg <= 0.90f, "Luteal ECF retention +0.4..0.9 kg");

  // Ovulatory cervical mucus Spinnbarkeit > 10 cm vs tacky luteal
  require(d14.cervical_mucus_spinnbarkeit_cm > 11.0f, "Ovulatory cervical mucus Spinnbarkeit > 11 cm");
  require(d21.cervical_mucus_spinnbarkeit_cm < 4.5f, "Luteal cervical mucus tacky (< 4.5 cm)");
  require(d21.cervical_mucus_viscosity_pa_s > 3.0f * d14.cervical_mucus_viscosity_pa_s, "Luteal mucus viscosity >> ovulatory");
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  const bs::BioFluidMaterialProps cm_ovul = bs::evaluate_biofluid_material(
      bs::BioFluidKind::CervicalMucus, d14.biofluid_state_mod);
  const bs::BioFluidMaterialProps cm_lut = bs::evaluate_biofluid_material(
      bs::BioFluidKind::CervicalMucus, d21.biofluid_state_mod);
  require(cm_ovul.spinnbarkeit_m * 100.0f > 10.5f, "FULL catalog CervicalMucus Spinnbarkeit > 10.5 cm at ovulation");
  require(cm_lut.spinnbarkeit_m * 100.0f < 4.5f, "FULL catalog CervicalMucus tacky in luteal phase");
#endif

  // Configurable 21..35-day cycle lengths (conserved ~14-day luteal phase)
  MenstrualCycleConfig cfg21{};
  cfg21.cycle_length_days = 21.0f;
  const MenstrualCycleState c21_ov = evaluate_menstrual_cycle_state(hannah, 6.5f, cfg21);
  require(std::abs(c21_ov.ovulation_day - 7.0f) < 1e-4f, "21-day cycle ovulation at day 7");
  require(c21_ov.lh_iu_l > 25.0f, "21-day cycle LH surge before day 7");

  MenstrualCycleConfig cfg35{};
  cfg35.cycle_length_days = 35.0f;
  const MenstrualCycleState c35_ov = evaluate_menstrual_cycle_state(hannah, 20.5f, cfg35);
  require(std::abs(c35_ov.ovulation_day - 21.0f) < 1e-4f, "35-day cycle ovulation at day 21");
  require(c35_ov.lh_iu_l > 35.0f, "35-day cycle LH surge at day 20.5");

  // Genome convenience evaluator
  const MenstrualCycleState from_g = evaluate_menstrual_cycle_state_from_genome(hannah, cfg);
  require(from_g.cycle_active && from_g.phase == MenstrualCyclePhase::Menstrual, "from_genome reads menstrual_cycle_day");

  std::printf("[PASS] Group A (Endocrine/BBT/Endometrium): LH_13.5=%.1f IU/L, E2_12.8=%.1f/E2_21=%.1f pg/mL, "
              "P4_21=%.1f ng/mL, BBT_shift=+%.2f C, Endo=%.1f->%.1f->%.1f mm, Spinnbarkeit_14=%.1f cm\n",
              d13_5.lh_iu_l, d12_8.estradiol_pg_ml, d21.estradiol_pg_ml, d21.progesterone_ng_ml,
              bbt_shift, d5_end.endometrial_thickness_mm, d13_5.endometrial_thickness_mm,
              d21.endometrial_thickness_mm, d14.cervical_mucus_spinnbarkeit_cm);
}

// ============================================================================
// Test Group B: Total 5-Day Menstrual Loss & Exact Multi-Compartment Mass Conservation
// ============================================================================
void test_b_five_day_loss_and_mass_conservation() {
  const BodyGenome hannah = make_hannah_genome();
  MenstrualCycleConfig cfg{};
  cfg.baseline_cycle_loss_ml = 52.0f;

  MenstrualCycleSession sess(hannah, cfg, 1.0f, SanitaryProductKind::SanitaryPad, 18.0f);

  // Simulate Days 1..5 with realistic daily pad changes, cup switch, and perineal washes
  for (int day = 1; day <= 5; ++day) {
    if (day == 2) {
      sess.fast_forward_hours(8.0f);
      sess.equip_or_replace_product(SanitaryProductKind::SanitaryPad, 18.0f);
      sess.fast_forward_hours(8.0f);
      sess.equip_or_replace_product(SanitaryProductKind::MenstrualCup, 28.0f);
      sess.fast_forward_hours(8.0f);
      sess.empty_and_rinse_cup();
    } else if (day == 4) {
      sess.equip_or_replace_product(SanitaryProductKind::None);
      sess.fast_forward_hours(12.0f);
      sess.wash_perineal_area(0.95f);
      sess.equip_or_replace_product(SanitaryProductKind::SanitaryPad, 14.0f);
      sess.fast_forward_hours(12.0f);
    } else {
      sess.fast_forward_hours(24.0f);
      sess.equip_or_replace_product(SanitaryProductKind::SanitaryPad, 18.0f);
    }
  }

  const MenstrualMassLedger m5 = sess.mass_ledger();
  const auto& bins = sess.daily_shed_recorded_ml();

  require(m5.total_shed_from_endometrium_ml >= 51.9 && m5.total_shed_from_endometrium_ml <= 52.1,
          "5-day Hannah baseline total loss == 52.0 mL");
  require(bins[1] > bins[2] && bins[2] > bins[0] && bins[0] > bins[3] && bins[3] > bins[4],
          "Daily ordering: Day2 > Day3 > Day1 > Day4 > Day5");
  require(std::abs(bins[0] - 10.0) < 0.05 && std::abs(bins[1] - 20.0) < 0.05 &&
          std::abs(bins[2] - 13.0) < 0.05 && std::abs(bins[3] - 6.0) < 0.05 &&
          std::abs(bins[4] - 3.0) < 0.05, "Exact 10/20/13/6/3 mL daily distribution");
  require(std::abs(m5.conservation_error_ml) < 1.0e-6, "Exact 5-day mass conservation (< 1e-6 mL)");
  require(m5.discarded_with_changed_products_ml > 30.0, "Changed pads & rinsed cup accounted");
  require(m5.washed_away_ml > 0.0, "Perineal wash accounted");

  // Advance remaining 23 non-menstruating days (Days 6..28 = 552 h) -> ZERO additional shedding
  sess.fast_forward_hours(23.0f * 24.0f);
  const MenstrualMassLedger m28 = sess.mass_ledger();
  require(std::abs(m28.total_shed_from_endometrium_ml - m5.total_shed_from_endometrium_ml) < 1.0e-6,
          "Days 6..28 shed strictly 0.0 mL");
  require(std::abs(m28.conservation_error_ml) < 1.0e-6, "Exact 28-day mass conservation (< 1e-6 mL)");

  // Verify clinical bounds [35..80 mL] scaling
  MenstrualCycleConfig light_cfg{};
  light_cfg.baseline_cycle_loss_ml = 35.0f;
  MenstrualCycleSession s_light(hannah, light_cfg, 1.0f);
  s_light.fast_forward_hours(120.0f);
  require(std::abs(s_light.mass_ledger().total_shed_from_endometrium_ml - 35.0) < 0.05, "35 mL light cycle");

  MenstrualCycleConfig heavy_cfg{};
  heavy_cfg.baseline_cycle_loss_ml = 80.0f;
  MenstrualCycleSession s_heavy(hannah, heavy_cfg, 1.0f);
  s_heavy.fast_forward_hours(120.0f);
  require(std::abs(s_heavy.mass_ledger().total_shed_from_endometrium_ml - 80.0) < 0.05, "80 mL heavy cycle");

  std::printf("[PASS] Group B (5-Day Conservation): total=%.2f mL [D1=%.1f D2=%.1f D3=%.1f D4=%.1f D5=%.1f], "
              "conservation_err=%.2e mL\n",
              m28.total_shed_from_endometrium_ml, bins[0], bins[1], bins[2], bins[3], bins[4],
              m28.conservation_error_ml);
}

// ============================================================================
// Test Group C: Overnight Supine Vaginal Pooling -> Morning Standing Gravity Gush
// ============================================================================
void test_c_overnight_supine_pooling_and_morning_gush() {
  const BodyGenome hannah = make_hannah_genome();
  MenstrualCycleConfig cfg{};
  cfg.baseline_cycle_loss_ml = 56.0f;

  MenstrualCycleSession sess(hannah, cfg, 2.0f, SanitaryProductKind::None);
  sess.set_posture(MenstrualPosture::SupineSleeping);

  // Overnight 8 hours supine on peak Day 2
  sess.fast_forward_hours(8.0f);
  // Sample steady supine seepage over a 10-second window right before waking
  sess.step(10.0f);
  const float steady_supine_rate = sess.outflow_state().vaginal_outflow_rate_ml_s;
  const float pre_rise_pool_ml = sess.outflow_state().vaginal_fornix_pool_ml;

  require(pre_rise_pool_ml >= 4.0f && pre_rise_pool_ml <= 14.0f, "Overnight supine posterior fornix pool 4..14 mL");
  require(steady_supine_rate < 0.002f, "Minimal steady supine external seepage");

  // Morning wake-up: transition SupineSleeping -> Standing
  sess.set_posture(MenstrualPosture::Standing);
  require(sess.outflow_state().gravity_gush_active, "Standing transition arms gravity gush");

  float peak_gush_rate = 0.0f;
  int active_gush_seconds = 0;
  for (int sec = 0; sec < 25; ++sec) {
    sess.step(1.0f);
    if (sess.outflow_state().vaginal_outflow_rate_ml_s > peak_gush_rate) {
      peak_gush_rate = sess.outflow_state().vaginal_outflow_rate_ml_s;
    }
    if (sess.outflow_state().vaginal_outflow_rate_ml_s >= 0.12f) {
      ++active_gush_seconds;
    }
  }

  const float post_gush_pool_ml = sess.outflow_state().vaginal_fornix_pool_ml;
  const MenstrualMassLedger ledger = sess.mass_ledger();

  require(peak_gush_rate >= 0.15f && peak_gush_rate <= 0.65f, "Morning standing gush rate in 0.15..0.65 mL/s");
  require(peak_gush_rate > 3.0f * std::max(1.0e-5f, steady_supine_rate), "Gush spike >> 3x steady supine rate");
  require(active_gush_seconds >= 6 && active_gush_seconds <= 22, "Gush spans realistic 8..20 s transient");
  require(post_gush_pool_ml < pre_rise_pool_ml * 0.35f, "Gush drains pooled fornix fluid");
  require(std::abs(ledger.conservation_error_ml) < 1.0e-6, "Exact mass conservation across supine->gush");

  std::printf("[PASS] Group C (Supine Pool -> Gush): pre_rise_pool=%.2f mL, supine_rate=%.5f mL/s, "
              "peak_gush=%.3f mL/s (%.0fx), gush_dur=%ds, post_pool=%.2f mL\n",
              pre_rise_pool_ml, steady_supine_rate, peak_gush_rate,
              peak_gush_rate / std::max(1.0e-6f, steady_supine_rate), active_gush_seconds, post_gush_pool_ml);
}

// ============================================================================
// Test Group D: Sanitary Protection Comparison (None / Pad / Tampon / Cup)
// ============================================================================
void test_d_sanitary_protection_comparison() {
  const BodyGenome hannah = make_hannah_genome();
  const ProceduralBoneMesh panties = make_cotton_panties_mesh();
  const std::array<float, 3> white_dye{0.94f, 0.94f, 0.93f};

  // 1) None (unprotected): immediate leak onto underwear wetting & residue soiling
  {
    ClothWettingSolver wetting{};
    require(wetting.attach_cloth_mesh(panties, make_textile_wetting_material(TextilePresetKind::CottonJersey)),
            "attach wetting");
    ClothResidueSoilingSystem soiling{};
    require(soiling.attach_cloth_mesh(panties, make_textile_wetting_material(TextilePresetKind::CottonJersey),
                                      GarmentSoilingProfileKind::CottonUnderwearPanties, &white_dye),
            "attach soiling");

    MenstrualCycleSession sess(hannah, MenstrualCycleConfig{}, 2.2f, SanitaryProductKind::None);
    const MenstrualStepBridgeReport rep = sess.fast_forward_hours(2.0f, nullptr, nullptr, &wetting, &soiling);
    const ClothResidueSoilingStats sstats = soiling.compute_stats();
    require(rep.leaked_to_cloth_delta_ml > 0.5, "Unprotected leaks immediately onto cloth");
    require(rep.deposited_to_wetting_solver && wetting.compute_stats().total_cloth_volume_m3 > 0.0,
            "Unprotected wets ClothWettingSolver");
    require(rep.deposited_to_soiling_solver &&
            sstats.total_dissolved_mass_ug[static_cast<size_t>(ClothResidueChannel::BloodHemoglobin)] > 0.0,
            "Unprotected deposits BloodHemoglobin into ClothResidueSoilingSystem");
    require(sess.protection_state().recommended_intent == MenstrualHygieneActionIntent::ChangeSoiledUnderwear ||
            sess.protection_state().recommended_intent == MenstrualHygieneActionIntent::ChangePadOrTampon,
            "Unprotected emits underwear/protection hygiene intent");
  }

  // 2) SanitaryPad (14 mL): absorbs cleanly below 92%, leaks past 92%, supine back-leak risk
  {
    ClothWettingSolver wetting{};
    require(wetting.attach_cloth_mesh(panties, make_textile_wetting_material(TextilePresetKind::CottonJersey)),
            "attach pad wetting");
    MenstrualCycleSession sess(hannah, MenstrualCycleConfig{}, 2.0f, SanitaryProductKind::SanitaryPad, 14.0f);
    require(sess.protection_state().has_hydrophobic_wings && !sess.protection_state().is_internal, "Pad metadata");

    // 12 hours on Day 2 (~9.8 mL < 0.92 * 14 = 12.88 mL): ZERO leak!
    sess.fast_forward_hours(12.0f, nullptr, nullptr, &wetting, nullptr);
    require(sess.protection_state().saturation_01 > 0.55f && sess.protection_state().saturation_01 < 0.90f,
            "Pad absorbing in safe range");
    require(sess.mass_ledger().leaked_to_cloth_ml < 1.0e-6, "Pad has zero leak before 92% threshold");

    // Push past 92% saturation (another 10 hours on Day 2 -> > 16 mL total!)
    sess.fast_forward_hours(10.0f, nullptr, nullptr, &wetting, nullptr);
    require(sess.protection_state().saturation_01 > 0.92f, "Pad exceeds 92% saturation");
    require(sess.mass_ledger().leaked_to_cloth_ml > 0.5, "Saturated pad leaks past 92% onto cloth");
    require(sess.protection_state().change_urgency_01 > 0.85f, "High change urgency for saturated pad");

    // Verify supine overnight back-leak risk rises when > 75% saturated while SupineSleeping
    sess.set_posture(MenstrualPosture::SupineSleeping);
    require(sess.protection_state().supine_back_leak_risk_01 > 0.50f, "Supine overnight pad back-leak risk");
  }

  // 3) Tampon (12 mL): radial swelling, >90% leak, AND mandatory <= 8 h TSS alert even at low saturation
  {
    MenstrualCycleSession sess_fill(hannah, MenstrualCycleConfig{}, 2.0f, SanitaryProductKind::Tampon, 12.0f);
    require(sess_fill.protection_state().is_internal && sess_fill.protection_state().tss_max_wear_hours == 8.0f,
            "Tampon internal & 8 h TSS limit");
    const float dry_diam = sess_fill.protection_state().radial_expansion_mm;
    sess_fill.fast_forward_hours(10.0f);
    const float wet_diam = sess_fill.protection_state().radial_expansion_mm;
    require(wet_diam > dry_diam + 3.0f, "Tampon expands radially as it absorbs");

    sess_fill.fast_forward_hours(8.0f);  // Over-saturates past 90%
    require(sess_fill.protection_state().saturation_01 > 0.90f, "Tampon past 90%");
    require(sess_fill.mass_ledger().leaked_to_cloth_ml > 0.2, "Tampon leaks above 90% saturation");

    // Separate light Day 5 TSS timer check (low saturation < 0.25, wear = 8.0 h)
    MenstrualCycleSession sess_tss(hannah, MenstrualCycleConfig{}, 5.0f, SanitaryProductKind::Tampon, 12.0f);
    sess_tss.fast_forward_hours(8.0f);
    require(sess_tss.protection_state().saturation_01 < 0.25f, "Light Day-5 tampon still low saturation");
    require(sess_tss.protection_state().wear_hours >= 7.99f, "Tampon worn 8 hours");
    require(sess_tss.protection_state().tss_alert_active, "TSS safety alert active at 8 hours");
    require(sess_tss.protection_state().tss_risk_01 >= 0.80f, "High TSS risk at 8 hours");
    require(sess_tss.protection_state().change_urgency_01 >= 0.90f, "Urgent change for TSS timer");
    require(sess_tss.protection_state().recommended_intent == MenstrualHygieneActionIntent::ChangePadOrTampon,
            "TSS timer emits ChangePadOrTampon");
  }

  // 4) MenstrualCup (28 mL): zero leaks < 95% even during InvertedSplit & swimming!
  {
    MenstrualCycleConfig gym_cfg{};
    gym_cfg.baseline_cycle_loss_ml = 65.0f;
    gym_cfg.wearing_swimsuit = true;
    MenstrualCycleSession sess_cup(hannah, gym_cfg, 2.0f, SanitaryProductKind::MenstrualCup, 28.0f);
    sess_cup.set_posture(MenstrualPosture::InvertedSplit);
    sess_cup.fast_forward_hours(12.0f);  // Heavy Day 2 inverted split (~12 mL, ~43% full)

    require(sess_cup.protection_state().saturation_01 > 0.30f && sess_cup.protection_state().saturation_01 < 0.95f,
            "Cup collects heavy flow cleanly");
    require(sess_cup.mass_ledger().leaked_to_cloth_ml == 0.0, "Cup has strictly 0.0 mL leak in InvertedSplit!");
    require(!sess_cup.protection_state().is_leaking, "Cup not leaking below 95%");
    require(sess_cup.protection_state().athletic_inversion_security_01 > 0.95f, "Cup high inversion security");
    require(sess_cup.protection_state().recommended_intent == MenstrualHygieneActionIntent::EmptyAndRinseCup,
            "Cup emits EmptyAndRinseCup after 10+ hours");

    // Empty & rinse conserves exact mass
    const double pre_empty_abs = sess_cup.mass_ledger().absorbed_in_active_product_ml;
    sess_cup.empty_and_rinse_cup();
    require(sess_cup.protection_state().absorbed_ml == 0.0f && sess_cup.protection_state().wear_hours == 0.0f,
            "Cup empty resets volume and wear timer");
    require(std::abs(sess_cup.mass_ledger().discarded_with_changed_products_ml - pre_empty_abs) < 1.0e-6,
            "Cup empty transfers exact mass to discarded ledger");
    require(std::abs(sess_cup.mass_ledger().conservation_error_ml) < 1.0e-6, "Cup conservation exact");
  }

  std::printf("[PASS] Group D (Sanitary Protection): None=immediate stain, Pad=0 leak <92%% then leaks, "
              "Tampon=radial swell + 8h TSS alert, Cup=0.0 mL leak in InvertedSplit/swimsuit\n");
}

// ============================================================================
// Test Group E: Oxidation Color Progression, Persistent Cloth Staining & Edition Bridge
// ============================================================================
void test_e_oxidation_optics_cloth_staining_and_edition_bridge() {
  // 1) Hemoglobin -> methemoglobin/hematin oxidation progression (0 -> 2 -> 6 -> 8 h)
  const float ox0 = evaluate_menstrual_oxidation_from_hours(0.0f, 0.05f);
  const float ox2 = evaluate_menstrual_oxidation_from_hours(2.0f, 0.05f);
  const float ox6 = evaluate_menstrual_oxidation_from_hours(6.0f, 0.05f);
  const float ox8 = evaluate_menstrual_oxidation_from_hours(8.0f, 0.05f);
  require(ox0 < ox2 && ox2 < ox6 && ox6 < ox8 && ox6 > 0.85f, "Monotonic oxidation progression 0..8 h");

  const auto rgb0 = evaluate_menstrual_oxidation_rgb(ox0);
  const auto rgb2 = evaluate_menstrual_oxidation_rgb(ox2);
  const auto rgb6 = evaluate_menstrual_oxidation_rgb(ox6);
  const auto rgb8 = evaluate_menstrual_oxidation_rgb(ox8);
  require(rgb0[0] > 0.50f && rgb0[0] > rgb2[0] && rgb2[0] > rgb6[0] && rgb6[0] >= rgb8[0],
          "Red channel drops monotonically from fresh crimson to dark rust-brown");
  require(rgb6[0] < 0.22f, "6h oxidized stain red < 0.22");
  const float gr0 = rgb0[1] / rgb0[0];
  const float gr6 = rgb6[1] / rgb6[0];
  require(gr0 < 0.10f && gr6 > 0.24f, "G/R shifts cleanly from crimson (<0.10) to rust-brown (>0.24)");

  // 2) Day-2 fresh viscosity & clots vs Day-5 slow/oxidized spotting
  const BodyGenome hannah = make_hannah_genome();
  MenstrualCycleSession s_d2(hannah, MenstrualCycleConfig{}, 2.4f, SanitaryProductKind::None);
  s_d2.step(60.0f);
  MenstrualCycleSession s_d5(hannah, MenstrualCycleConfig{}, 5.6f, SanitaryProductKind::None);
  s_d5.step(60.0f);
  require(s_d2.outflow_state().viscosity_high_shear_mpa_s < s_d5.outflow_state().viscosity_high_shear_mpa_s,
          "Fresh Day-2 viscosity lower than slow Day-5 spotting");
  require(s_d2.outflow_state().mean_clot_diameter_mm >= 2.0f && s_d2.outflow_state().mean_clot_diameter_mm <= 8.0f,
          "Peak Day-2 small clot flecks 2..8 mm");
  require(s_d5.outflow_state().mean_clot_diameter_mm == 0.0f, "No clots during Day-5 spotting");

  // 3) Coupled persistent ClothResidueSoiling stain formation + 6h oxidation + cold vs hot laundry
  const ProceduralBoneMesh panties = make_cotton_panties_mesh();
  const std::array<float, 3> white_dye{0.94f, 0.94f, 0.93f};
  ClothWettingSolver wetting{};
  require(wetting.attach_cloth_mesh(panties, make_textile_wetting_material(TextilePresetKind::CottonJersey)),
          "attach wetting E");
  ClothResidueSoilingSystem soiling_cold{};
  require(soiling_cold.attach_cloth_mesh(panties, make_textile_wetting_material(TextilePresetKind::CottonJersey),
                                         GarmentSoilingProfileKind::CottonUnderwearPanties, &white_dye),
          "attach soiling cold");
  ClothResidueSoilingSystem soiling_hot{};
  require(soiling_hot.attach_cloth_mesh(panties, make_textile_wetting_material(TextilePresetKind::CottonJersey),
                                        GarmentSoilingProfileKind::CottonUnderwearPanties, &white_dye),
          "attach soiling hot");

  MenstrualCycleSession s_stain(hannah, MenstrualCycleConfig{}, 2.2f, SanitaryProductKind::None);
  const MenstrualStepBridgeReport r_stain1 =
      step_menstrual_outflow_and_cloth(s_stain, 5400.0f, nullptr, nullptr, &wetting, &soiling_cold);
  require(r_stain1.deposited_to_wetting_solver && r_stain1.deposited_to_soiling_solver,
          "Stain step deposits to wetting and soiling solvers");
  // Mirror identical stain onto second garment for cold-vs-hot laundry A/B comparison
  MenstrualCycleSession s_stain2(hannah, MenstrualCycleConfig{}, 2.2f, SanitaryProductKind::None);
  const MenstrualStepBridgeReport r_stain2 =
      step_menstrual_outflow_and_cloth(s_stain2, 5400.0f, nullptr, nullptr, nullptr, &soiling_hot);
  require(r_stain2.deposited_to_soiling_solver, "Second garment receives identical stain");

  ClothEvaporationEnvironment env{};
  env.ambient_temp_c = 23.0f;
  env.relative_humidity_01 = 0.40f;
  soiling_cold.step_evaporation_and_deposition(6.0f * 3600.0f, env);
  soiling_hot.step_evaporation_and_deposition(6.0f * 3600.0f, env);

  const ClothResidueSoilingStats pre_wash = soiling_cold.compute_stats();
  const size_t b_idx = static_cast<size_t>(ClothResidueChannel::BloodHemoglobin);
  require(pre_wash.total_dry_mass_ug[b_idx] > 1000.0, "Persistent dry BloodHemoglobin stain formed");
  require(pre_wash.min_cleanliness_01 < 0.90f, "Soiled gusset cleanliness reduced");

  float max_ox_cloth = 0.0f;
  for (float v : soiling_cold.blood_oxidation_01()) max_ox_cloth = std::max(max_ox_cloth, v);
  require(max_ox_cloth > 0.50f, "Cloth iron-heme stain oxidized over 6 hours");

  // Cold enzymatic wash vs hot thermal-fixing wash
  LaundryWashSpec cold_wash{};
  cold_wash.water_temp_c = 18.0f;
  cold_wash.detergent_01 = 0.90f;
  cold_wash.enzymatic_stain_remover_01 = 0.92f;
  cold_wash.agitation_01 = 0.70f;
  cold_wash.duration_min = 45.0f;
  cold_wash.cold_pre_rinse = true;

  LaundryWashSpec hot_wash{};
  hot_wash.water_temp_c = 60.0f;
  hot_wash.detergent_01 = 0.55f;
  hot_wash.enzymatic_stain_remover_01 = 0.0f;
  hot_wash.agitation_01 = 0.65f;
  hot_wash.duration_min = 45.0f;
  hot_wash.cold_pre_rinse = false;

  const LaundryWashReport cold_rep = soiling_cold.wash_garment(cold_wash);
  const LaundryWashReport hot_rep = soiling_hot.wash_garment(hot_wash);
  require(cold_rep.removal_fraction_01[b_idx] > hot_rep.removal_fraction_01[b_idx] + 0.15f,
          "Cold enzymatic wash removes far more menstrual blood stain than hot wash");
  require(hot_rep.mean_blood_thermal_fixation_after > cold_rep.mean_blood_thermal_fixation_after + 0.05f,
          "Hot wash thermally fixes hemoglobin in fibers");

  // 4) Edition-guarded intimate 3D anatomy anchor & BioFluidSolver/Emitter bridge
  MenstrualCycleConfig nude_cfg{};
  nude_cfg.wearing_underwear = false;
  nude_cfg.wearing_swimsuit = false;
  MenstrualCycleSession s_nude(hannah, nude_cfg, 2.3f, SanitaryProductKind::None);
  BioFluidSolver fluid_solver{};
  BioFluidEmitter emitter{};
  BioFluidRheology rheo{};
  const MenstrualStepBridgeReport nude_rep =
      step_menstrual_outflow_and_cloth(s_nude, 600.0f, &fluid_solver, &emitter, nullptr, nullptr);
  const MenstrualOutflowAnatomyAnchor anchor =
      evaluate_menstrual_outflow_anatomy_anchor(hannah, MenstrualPosture::Standing);
  const bool emit_ok = populate_menstrual_biofluid_emitter(s_nude, emitter, &rheo);

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  require(anchor.valid, "FULL edition enables 3D perineal outflow anchor");
  require(anchor.introitus_origin_m[1] > 0.70f && anchor.introitus_origin_m[1] < 0.90f,
          "FULL edition standing introitus height ~0.81 m");
  require(emit_ok && emitter.active && emitter.flow_rate_ml_s > 0.0f, "FULL edition activates BioFluidEmitter");
  require(emitter.species_id == 100u + static_cast<uint32_t>(bs::BioFluidKind::MenstrualFluid),
          "FULL edition emitter uses BioFluidKind::MenstrualFluid species ID");
  require(nude_rep.emitted_to_biofluid_solver && !fluid_solver.particles().empty(),
          "FULL edition emits unclothed menstrual particles into BioFluidSolver");
#else
  require(!anchor.valid, "CENSORED edition disables 3D perineal outflow anchor");
  require(anchor.introitus_origin_m[0] == 0.0f && anchor.introitus_origin_m[1] == 0.0f &&
          anchor.introitus_origin_m[2] == 0.0f, "CENSORED edition zeroes anchor coords");
  require(!emit_ok && !emitter.active && emitter.flow_rate_ml_s == 0.0f,
          "CENSORED edition keeps intimate BioFluidEmitter inactive");
  require(!nude_rep.emitted_to_biofluid_solver && fluid_solver.particles().empty(),
          "CENSORED edition emits zero intimate particles");
#endif

  std::printf("[PASS] Group E (Oxidation/Staining/Edition): freshRGB=(%.2f,%.3f,%.3f) -> 6hRGB=(%.2f,%.3f,%.3f), "
              "coldWashRem=%.0f%% vs hotWashRem=%.0f%%, anchorValid=%d\n",
              rgb0[0], rgb0[1], rgb0[2], rgb6[0], rgb6[1], rgb6[2],
              cold_rep.removal_fraction_01[b_idx] * 100.0f,
              hot_rep.removal_fraction_01[b_idx] * 100.0f,
              anchor.valid ? 1 : 0);
}

// ============================================================================
// Test Group F: Age, Sex, Perimenopause, Postmenopause & Pregnancy Guardrails
// ============================================================================
void test_f_age_sex_pregnancy_guardrails() {
  // 1) Biological Male: strictly inactive, 0.0 mL flow over 28 days
  BodyGenome male{};
  male.age_years = 25.0;
  male.sex = BiologicalSex::Male;
  const MenstrualCycleState m_st = evaluate_menstrual_cycle_state(male, 2.0f);
  require(!m_st.cycle_active && m_st.status == MenstrualCycleStatus::InactiveMale, "Male inactive");
  require(m_st.endometrial_thickness_mm == 0.0f && m_st.instantaneous_shed_rate_ml_day == 0.0f, "Male zero shedding");
  MenstrualCycleSession s_male(male, MenstrualCycleConfig{}, 1.0f);
  s_male.fast_forward_hours(28.0f * 24.0f);
  require(s_male.mass_ledger().total_shed_from_endometrium_ml == 0.0, "Male 28-day total flow strictly 0.0 mL");

  // 2) Postmenopausal Female (age 90y and age 53y): strictly inactive, 0.0 mL flow
  for (double meno_age : {53.0, 90.0}) {
    BodyGenome post = make_hannah_genome();
    post.age_years = meno_age;
    const MenstrualCycleState p_st = evaluate_menstrual_cycle_state(post, 2.0f);
    require(!p_st.cycle_active && p_st.status == MenstrualCycleStatus::Postmenopausal, "Postmenopausal inactive");
    require(p_st.fsh_iu_l > 50.0f && p_st.estradiol_pg_ml < 25.0f, "Postmenopausal high FSH / low E2");
    require(p_st.effective_cycle_loss_target_ml == 0.0f && p_st.cramping_intensity_01 == 0.0f, "Postmenopausal zero loss/cramps");
    MenstrualCycleSession s_post(post, MenstrualCycleConfig{}, 1.0f);
    s_post.fast_forward_hours(28.0f * 24.0f);
    require(s_post.mass_ledger().total_shed_from_endometrium_ml == 0.0, "Postmenopausal 28-day flow strictly 0.0 mL");
  }

  // 3) Perimenopause transition (45..52y): declining ovulatory regularity & flow loss
  BodyGenome g23 = make_hannah_genome();
  g23.age_years = 23.0;
  BodyGenome g48 = g23;
  g48.age_years = 48.0;
  BodyGenome g51 = g23;
  g51.age_years = 51.5;
  const MenstrualCycleState s23 = evaluate_menstrual_cycle_state(g23, 13.5f);
  const MenstrualCycleState s48 = evaluate_menstrual_cycle_state(g48, 13.5f);
  const MenstrualCycleState s51 = evaluate_menstrual_cycle_state(g51, 13.5f);
  require(s48.status == MenstrualCycleStatus::Perimenopausal && s51.status == MenstrualCycleStatus::Perimenopausal,
          "48y & 51.5y classified Perimenopausal");
  require(s23.ovulatory_regularity_01 > s48.ovulatory_regularity_01 &&
          s48.ovulatory_regularity_01 > s51.ovulatory_regularity_01 &&
          s51.ovulatory_regularity_01 > 0.0f, "Declining perimenopausal ovulatory regularity");
  require(s23.effective_cycle_loss_target_ml > s48.effective_cycle_loss_target_ml &&
          s48.effective_cycle_loss_target_ml > s51.effective_cycle_loss_target_ml, "Declining perimenopausal flow");

  // 4) Adult-only age clamp (< 18 -> 18.0; > 95 -> 95.0)
  BodyGenome under = make_hannah_genome();
  under.age_years = 12.0;
  const MenstrualCycleState u_st = evaluate_menstrual_cycle_state(under, 2.0f);
  require(std::abs(u_st.evaluated_age_years - 18.0f) < 1e-4f, "Sub-adult age strictly clamped to 18.0y");

  // 5) Pregnancy amenorrhea: strictly zero menstrual shedding
  BodyGenome preg = make_hannah_genome();
  preg.physiology.pregnancy_weeks = 18.0;
  const MenstrualCycleState pr_st = evaluate_menstrual_cycle_state(preg, 2.0f);
  require(!pr_st.cycle_active && pr_st.status == MenstrualCycleStatus::PregnancyAmenorrhea, "Pregnancy amenorrhea");
  MenstrualCycleSession s_preg(preg, MenstrualCycleConfig{}, 1.0f);
  s_preg.fast_forward_hours(28.0f * 24.0f);
  require(s_preg.mass_ledger().total_shed_from_endometrium_ml == 0.0, "Pregnant 28-day menstrual flow strictly 0.0 mL");

  std::printf("[PASS] Group F (Age/Sex/Pregnancy Guardrails): male=0.0 mL, 90y=0.0 mL, "
              "peri_reg(23->48->51.5)=%.2f->%.2f->%.2f, under18_clamped=%.1fy\n",
              s23.ovulatory_regularity_01, s48.ovulatory_regularity_01, s51.ovulatory_regularity_01,
              u_st.evaluated_age_years);
}

// ============================================================================
// Test Group G: Real-Time Performance (< 0.05 ms/step, 28d < 5 ms) & Zero NaN/Inf
// ============================================================================
void test_g_performance_and_numerical_stability() {
  const BodyGenome hannah = make_hannah_genome();

  // 1) 1,000 real-time 60 Hz steps
  MenstrualCycleSession rt_sess(hannah, MenstrualCycleConfig{}, 2.0f, SanitaryProductKind::SanitaryPad, 18.0f);
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < 1000; ++i) {
    rt_sess.step(1.0f / 60.0f);
  }
  const auto t1 = std::chrono::steady_clock::now();
  const double rt_ms_per_step =
      std::chrono::duration<double, std::milli>(t1 - t0).count() / 1000.0;
  require(rt_ms_per_step < 0.05, "Real-time step < 0.05 ms/step");
  require(state_is_all_finite(rt_sess.cycle_state()) && outflow_is_all_finite(rt_sess.outflow_state()),
          "Real-time states strictly finite");

  // 2) Full 28-day simulation benchmark (< 5.0 ms)
  MenstrualCycleSession cyc_sess(hannah, MenstrualCycleConfig{}, 1.0f, SanitaryProductKind::MenstrualCup, 28.0f);
  const auto c0 = std::chrono::steady_clock::now();
  cyc_sess.fast_forward_hours(28.0f * 24.0f);
  const auto c1 = std::chrono::steady_clock::now();
  const double cyc_ms = std::chrono::duration<double, std::milli>(c1 - c0).count();
  require(cyc_ms < 5.0, "Full 28-day simulation completes in < 5.0 ms");
  require(std::abs(cyc_sess.mass_ledger().conservation_error_ml) < 1.0e-6, "28-day benchmark conservation exact");

  // 3) Adversarial / NaN / negative / out-of-range inputs -> zero NaN/Inf
  const float nan_f = std::numeric_limits<float>::quiet_NaN();
  const float inf_f = std::numeric_limits<float>::infinity();
  for (float bad_day : {-100.0f, 0.0f, 9999.0f, nan_f, inf_f}) {
    const MenstrualCycleState st = evaluate_menstrual_cycle_state(hannah, bad_day);
    require(state_is_all_finite(st), "Adversarial cycle_day produces finite state");
  }
  cyc_sess.step(0.0f);
  cyc_sess.step(-10.0f);
  cyc_sess.step(nan_f);
  cyc_sess.step(inf_f);
  cyc_sess.fast_forward_hours(-5.0f);
  cyc_sess.fast_forward_hours(nan_f);
  require(state_is_all_finite(cyc_sess.cycle_state()) && outflow_is_all_finite(cyc_sess.outflow_state()),
          "Adversarial step dt keeps session finite");

  std::printf("[PASS] Group G (Performance & Robustness): rt_step=%.5f ms (<0.05), "
              "28d_sim=%.3f ms (<5.0), zero NaN/Inf\n",
              rt_ms_per_step, cyc_ms);
}

}  // namespace

int main() {
  std::printf("=== menstrual_cycle_engine_test (BS_EDITION_FULL=%d) ===\n",
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
              1
#else
              0
#endif
  );
  test_a_endocrine_bbt_endometrial_curves();
  test_b_five_day_loss_and_mass_conservation();
  test_c_overnight_supine_pooling_and_morning_gush();
  test_d_sanitary_protection_comparison();
  test_e_oxidation_optics_cloth_staining_and_edition_bridge();
  test_f_age_sex_pregnancy_guardrails();
  test_g_performance_and_numerical_stability();
  std::printf("=== ALL 7 MENSTRUAL CYCLE ENGINE TEST GROUPS PASSED ===\n");
  return 0;
}
