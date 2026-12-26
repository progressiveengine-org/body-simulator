// SPDX-License-Identifier: AGPL-3.0-only
#include <cmath>
#include <cstdio>

#include "anatomy/face_head_system.h"
#include "core/body_params.h"
#include "core/human_genotype.h"
#include "physiology/pupil_iris_dynamics.h"

namespace {

int g_failures = 0;

void expect(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] %s\n", msg);
    ++g_failures;
  }
}

}  // namespace

int main() {
  std::printf("=== Body Simulator Stage 4.11 (v119): SOTA Pupillometry, Wyatt (2000) Iris Elasticity & Anisocoria ===\n");

  // 1. Validate all 10 clinical/environmental pupil preset slugs
  const char* slugs[] = {
      "studio", "sunlight", "dim", "scotopic", "adrenaline",
      "near", "pinpoint", "atropine", "horner_l", "cn3_r"};
  for (const char* sl : slugs) {
    bs::physiology::PupilClinicalPreset pr{};
    expect(bs::physiology::parse_pupil_clinical_preset(sl, pr), "Pupil clinical preset slug must parse");
  }

  // 2. Validate Watson & Yellott (2012) luminance monotonicity & Winn (1994) adult senile miosis (22y vs 90y)
  const float d_dark_22 = bs::physiology::watson_yellott_pupil_diameter_mm(0.004f, 3000.0f, 22.0f, true);
  const float d_dim_22  = bs::physiology::watson_yellott_pupil_diameter_mm(5.0f,   3000.0f, 22.0f, true);
  const float d_std_22  = bs::physiology::watson_yellott_pupil_diameter_mm(120.0f, 3000.0f, 22.0f, true);
  const float d_sun_22  = bs::physiology::watson_yellott_pupil_diameter_mm(6000.0f,3000.0f, 22.0f, true);
  const float d_dark_90 = bs::physiology::watson_yellott_pupil_diameter_mm(0.004f, 3000.0f, 90.0f, true);

  std::printf("[Watson-Yellott 22y] dark=%.2fmm > dim=%.2fmm > studio=%.2fmm > sun=%.2fmm | [90y dark]=%.2fmm\n",
              d_dark_22, d_dim_22, d_std_22, d_sun_22, d_dark_90);
  expect(d_dark_22 > 7.0f && d_dark_22 > d_dim_22 + 1.5f && d_dim_22 > d_std_22 + 1.0f &&
         d_std_22 > d_sun_22 + 0.5f && d_sun_22 < 2.5f,
         "Watson-Yellott pupil diameter must decrease monotonically from dark (>7mm) to sunlight (<2.5mm)");
  expect(d_dark_90 < d_dark_22 - 2.0f && d_dark_90 >= 3.8f && d_dark_90 <= 5.5f,
         "Adult senile miosis must attenuate 90y dark-adapted pupil diameter by >2 mm vs 22y");

  // 3. Validate Wyatt (2000) incompressible constant-area radial iris homeomorphism bijectivity & bounds!
  const float test_rps[] = {0.13f, 0.28f, 0.50f, 0.72f};
  for (float rp : test_rps) {
    // Boundary locks: pupil edge -> r_ref (0.28), limbus -> 1.0
    expect(std::fabs(bs::physiology::wyatt_rest_radius_from_live(rp, rp) - 0.28f) < 1e-5f,
           "Wyatt map must lock live pupil margin exactly to canonical r_ref = 0.28");
    expect(std::fabs(bs::physiology::wyatt_rest_radius_from_live(1.0f, rp) - 1.0f) < 1e-5f,
           "Wyatt map must lock limbus exactly to 1.0");
    // Exact inverse round-trip across stromal radii
    for (float rr : {0.32f, 0.44f, 0.65f, 0.88f}) {
      const float r_live = bs::physiology::wyatt_live_radius_from_rest(rr, rp);
      const float rr_back = bs::physiology::wyatt_rest_radius_from_live(r_live, rp);
      expect(std::fabs(rr_back - rr) < 1e-4f, "Wyatt forward/inverse radial warp must be exact bijection");
    }
  }
  // Collarette must expand outward toward limbus during mydriasis (accordion compression) vs miosis!
  const float col_miosis    = bs::physiology::wyatt_live_radius_from_rest(0.44f, 0.14f);
  const float col_mydriasis = bs::physiology::wyatt_live_radius_from_rest(0.44f, 0.70f);
  std::printf("[Wyatt elasticity] collarette r_live: miosis(0.14)=%.3f -> mydriasis(0.70)=%.3f\n", col_miosis, col_mydriasis);
  expect(col_mydriasis > col_miosis + 0.30f && col_mydriasis > 0.70f && col_mydriasis < 0.85f,
         "Wyatt constant-area elasticity must compress collarette smoothly into outer ciliary ring in mydriasis");

  // 4. Validate clinical pharmacological & neuro-ophthalmological syndromes (Pinpoint, Atropine, Horner, CN III!)
  bs::BodyGenome bg_f{};
  bg_f.sex = bs::BiologicalSex::Female;
  bg_f.age_years = 22.0;
  bg_f.height_m = 1.68;

  auto eval_pr = [&](bs::physiology::PupilClinicalPreset pr, float flash = 0.0f) {
    bs::physiology::PupilDynamicsInput in{};
    in.preset = pr;
    in.coaxial_flash_01 = flash;
    return bs::physiology::evaluate_pupil_iris_dynamics(bg_f, in);
  };
  const auto st_pin  = eval_pr(bs::physiology::PupilClinicalPreset::OpioidPinpoint);
  const auto st_atr  = eval_pr(bs::physiology::PupilClinicalPreset::AtropineMydriasis, 0.80f);
  const auto st_horn = eval_pr(bs::physiology::PupilClinicalPreset::HornerLeft);
  const auto st_cn3  = eval_pr(bs::physiology::PupilClinicalPreset::Cn3PalsyRight);
  const auto st_near = eval_pr(bs::physiology::PupilClinicalPreset::NearReading);
  const auto st_std  = eval_pr(bs::physiology::PupilClinicalPreset::NormalPhotopic);

  std::printf("[Clinical] pinpoint=%.2fmm (furrow=%.2f) | atropine=%.2fmm (furrow=%.2f, fundus=%.2f) | horner L=%.2f/R=%.2fmm (ptosisL=%.2f) | cn3 L=%.2f/R=%.2fmm (ptosisR=%.2f)\n",
              st_pin.left.diameter_mm, st_pin.left.contraction_furrow_01,
              st_atr.left.diameter_mm, st_atr.left.contraction_furrow_01, st_atr.fundus_reflex_01,
              st_horn.left.diameter_mm, st_horn.right.diameter_mm, st_horn.left.lid_ptosis_01,
              st_cn3.left.diameter_mm, st_cn3.right.diameter_mm, st_cn3.right.lid_ptosis_01);

  expect(st_pin.left.diameter_mm < 1.80f && st_pin.left.contraction_furrow_01 < 0.08f,
         "OpioidPinpoint must constrict < 1.80 mm with smooth radially stretched stroma");
  expect(st_atr.left.diameter_mm > 7.80f && st_atr.left.contraction_furrow_01 > 0.80f && st_atr.fundus_reflex_01 > 0.60f,
         "AtropineMydriasis must dilate > 7.8 mm with deep Schwalbe contraction furrows & coaxial fundus reflex");
  expect(st_horn.left.diameter_mm < st_horn.right.diameter_mm - 1.8f && st_horn.anisocoria_mm > 1.8f && st_horn.left.lid_ptosis_01 > 0.15f,
         "HornerLeft must exhibit pronounced dim-light anisocoria (L miotic) & ipsilateral upper-lid ptosis");
  expect(st_cn3.right.diameter_mm > st_cn3.left.diameter_mm + 3.5f && st_cn3.anisocoria_mm > 3.5f && st_cn3.right.lid_ptosis_01 > 0.20f,
         "Cn3PalsyRight must exhibit blown Right pupil anisocoria (> 3.5 mm) & ipsilateral levator ptosis");
  expect(st_near.left.diameter_mm < st_std.left.diameter_mm - 0.35f,
         "NearReading accommodation triad must constrict pupil vs distant studio viewing");

  // 5. Validate asymmetric dynamic PLR ODE: brisk sphincter constriction faster than sympathetic redilation + hippus!
  {
    bs::physiology::PupilPlrStepState s_con{7.4f, 7.4f, 0.0f};
    bs::physiology::PupilDynamicsInput bright_in{};
    bright_in.preset = bs::physiology::PupilClinicalPreset::BrightSunlight;
    const auto after_con = bs::physiology::step_pupil_light_reflex(s_con, bg_f, bright_in, 0.20f);
    const float drop_frac = (7.4f - after_con.left.diameter_mm) / (7.4f - 2.1f);

    bs::physiology::PupilPlrStepState s_dil{2.1f, 2.1f, 0.0f};
    bs::physiology::PupilDynamicsInput dark_in{};
    dark_in.preset = bs::physiology::PupilClinicalPreset::DarkScotopic;
    const auto after_dil = bs::physiology::step_pupil_light_reflex(s_dil, bg_f, dark_in, 0.20f);
    const float rise_frac = (after_dil.left.diameter_mm - 2.1f) / (7.4f - 2.1f);

    std::printf("[Dynamic PLR dt=0.20s] constriction_frac=%.2f > redilation_frac=%.2f\n", drop_frac, rise_frac);
    expect(drop_frac > rise_frac * 2.0f,
           "Dynamic PLR sphincter constriction must be > 2x faster than sympathetic dilatator redilation");

    bs::physiology::PupilDynamicsInput h1{}, h2{};
    h1.enable_hippus = true; h1.time_s = 0.0f;
    h2.enable_hippus = true; h2.time_s = 0.55f;
    const auto sh1 = bs::physiology::evaluate_pupil_iris_dynamics(bg_f, h1);
    const auto sh2 = bs::physiology::evaluate_pupil_iris_dynamics(bg_f, h2);
    expect(std::fabs(sh1.left.diameter_mm - sh2.left.diameter_mm) > 0.04f,
           "Spontaneous autonomic pupillary hippus must modulate live pupil diameter smoothly over time");
  }

  if (g_failures == 0) {
    std::printf("[PASS] All Stage 4.11 (v119) SOTA Pupillometry & Wyatt (2000) Iris Elasticity checks passed!\n");
    return 0;
  }
  std::fprintf(stderr, "[SUMMARY] %d failure(s)\n", g_failures);
  return 1;
}
