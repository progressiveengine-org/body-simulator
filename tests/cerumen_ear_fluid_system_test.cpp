// SPDX-License-Identifier: AGPL-3.0-only
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "anatomy/cerumen_ear_fluid_system.h"

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kDeg2Rad = kPi / 180.0f;

void require(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] cerumen_ear_fluid_system_test: %s\n", msg);
    std::exit(1);
  }
}

bool has_part_named(const bs::anatomy::ProceduralSkeleton& skel, const char* name) {
  for (const auto& p : skel.parts) {
    if (p.name == name) return true;
  }
  return false;
}

bs::anatomy::ProceduralBoneMesh make_synthetic_landmark_box(
    const char* name, float cx, float cy, float cz, float hx, float hy, float hz) {
  bs::anatomy::ProceduralBoneMesh m{};
  m.fma_id = "FMA:TestLandmark";
  m.name = name;
  m.material = bs::anatomy::BoneMaterialKind::CorticalBone;
  const float xs[2] = {cx - hx, cx + hx};
  const float ys[2] = {cy - hy, cy + hy};
  const float zs[2] = {cz - hz, cz + hz};
  for (float x : xs) {
    for (float y : ys) {
      for (float z : zs) {
        m.positions.push_back(x);
        m.positions.push_back(y);
        m.positions.push_back(z);
        m.normals.push_back(0.0f);
        m.normals.push_back(1.0f);
        m.normals.push_back(0.0f);
      }
    }
  }
  return m;
}

// -----------------------------------------------------------------------------
// Test 1: ABCC11 Wet vs Dry Cerumen Physics, Oxidation, Rheology & Migration
// -----------------------------------------------------------------------------
void test_abcc11_cerumen_and_migration() {
  using namespace bs::anatomy;

  // 1A. Wet phenotype (cerumen_wet_01 = 0.95): glossy honey-amber sticky wax darkening with age (0 -> 60 d)
  const CerumenMaterialReport wet_0d = evaluate_cerumen_material(0.95f, 0.0f, 37.0f, 26.0f);
  const CerumenMaterialReport wet_20d = evaluate_cerumen_material(0.95f, 20.0f, 37.0f, 26.0f);
  const CerumenMaterialReport wet_60d = evaluate_cerumen_material(0.95f, 60.0f, 37.0f, 26.0f);

  require(wet_0d.is_wet_phenotype && !wet_0d.is_flaky_lamellar, "wet phenotype flags");
  require(wet_0d.surface_roughness_01 < 0.25f && wet_0d.glossiness_01 > 0.75f, "wet cerumen glossy surface");
  require(wet_0d.wall_adhesion_01 > 0.75f, "wet cerumen sticky adhesion");
  require(wet_0d.zero_shear_viscosity_pa_s >= 80.0f && wet_0d.zero_shear_viscosity_pa_s <= 650.0f,
          "fresh wet cerumen viscosity in physiological 80..650 Pa*s");
  require(wet_60d.zero_shear_viscosity_pa_s >= 80.0f && wet_60d.zero_shear_viscosity_pa_s <= 650.0f,
          "aged wet cerumen viscosity in physiological 80..650 Pa*s");
  require(wet_60d.zero_shear_viscosity_pa_s > wet_0d.zero_shear_viscosity_pa_s * 2.0f,
          "oxidative stiffening increases viscosity from 0d to 60d");
  require(wet_0d.shear_viscosity_10s_pa_s < wet_0d.zero_shear_viscosity_pa_s * 0.45f,
          "wet cerumen exhibits strong Carreau shear-thinning");

  // Temperature softening near 37 C
  const CerumenMaterialReport wet_cool = evaluate_cerumen_material(0.95f, 15.0f, 33.0f, 26.0f);
  const CerumenMaterialReport wet_warm = evaluate_cerumen_material(0.95f, 15.0f, 39.0f, 26.0f);
  require(wet_warm.zero_shear_viscosity_pa_s < wet_cool.zero_shear_viscosity_pa_s * 0.75f,
          "wet cerumen softens significantly with warming toward/above 37 C");

  // Oxidative darkening: fresh golden-yellow -> honey-amber -> dark brown (strictly decreasing luminance)
  require(wet_0d.base_albedo_rgb[0] > 0.75f && wet_0d.base_albedo_rgb[1] > 0.55f && wet_0d.base_albedo_rgb[2] < 0.30f,
          "fresh wet cerumen is golden-yellow");
  require(wet_0d.luminance_01 > wet_20d.luminance_01 && wet_20d.luminance_01 > wet_60d.luminance_01,
          "wet cerumen darkens monotonically with retention age 0 -> 20 -> 60 days");
  require(wet_60d.luminance_01 < wet_0d.luminance_01 * 0.35f,
          "60-day oxidized wet cerumen darkens markedly to dark brown");

  // 1B. Dry phenotype (cerumen_wet_01 = 0.05): matte pale-gray low-adhesion flaky plates
  const CerumenMaterialReport dry_0d = evaluate_cerumen_material(0.05f, 0.0f, 37.0f, 26.0f);
  const CerumenMaterialReport dry_60d = evaluate_cerumen_material(0.05f, 60.0f, 37.0f, 26.0f);
  require(!dry_0d.is_wet_phenotype && dry_0d.is_flaky_lamellar, "dry phenotype flags");
  require(dry_0d.surface_roughness_01 >= 0.65f && dry_0d.surface_roughness_01 <= 0.80f,
          "dry cerumen is matte (~0.70 roughness)");
  require(dry_0d.wall_adhesion_01 < 0.28f, "dry cerumen has low wall adhesion");
  require(dry_0d.base_albedo_rgb[2] > 0.65f && dry_0d.luminance_01 > 0.72f,
          "dry cerumen is pale ivory-gray");
  require(dry_60d.luminance_01 > wet_60d.luminance_01 * 2.5f,
          "dry cerumen remains much paler than aged wet brown cerumen");

  // Genotype ABCC11 linkage check
  bs::HumanGenotype gt_eu{};
  gt_eu.ancestry = bs::AncestryCluster::NorthernNortheasternEuropean;
  gt_eu.snps.rs3827760_edar_g = 0u;
  bs::HumanGenotype gt_ea{};
  gt_ea.ancestry = bs::AncestryCluster::EastAsian;
  gt_ea.snps.rs3827760_edar_g = 2u;
  require(evaluate_abcc11_cerumen_wetness(gt_eu) > 0.85f, "European ancestral allele -> wet cerumen");
  require(evaluate_abcc11_cerumen_wetness(gt_ea) < 0.15f, "East Asian derived linkage -> dry cerumen");

  // 1C. Epithelial conveyor-belt outward migration over 30 days (~0.07 mm/day => ~2.1 mm lateral shift!)
  bs::BodyGenome genome{};
  genome.age_years = 28.0;
  CerumenEarFluidSpec spec{};
  spec.cerumen_wet_01 = 0.95f;
  spec.left.cerumen_load_01 = 0.20f;
  spec.left.impaction_01 = 0.0f;
  spec.left.retention_age_days = 5.0f;
  spec.left.secretion_rate_scale = 0.0f;  // Pure bolus migration tracking

  CerumenMigrationState bolus = init_cerumen_migration_state(EarSide::Left, spec, genome);
  // Seed a localized marker bolus at mid-canal s ~ 0.52
  bolus.wax_mass_mg.fill(0.0f);
  bolus.wax_age_days.fill(0.0f);
  bolus.wax_mass_mg[12] = 6.0f;
  bolus.wax_age_days[12] = 5.0f;
  step_cerumen_migration(bolus, 0.001f, 28.0f);
  const float s_before = bolus.weighted_mean_s;
  const float age_before = bolus.weighted_mean_age_days;

  step_cerumen_migration(bolus, 30.0f, 28.0f);
  const float delta_mm = (bolus.weighted_mean_s - s_before) * bolus.canal_length_mm;
  require(delta_mm > 1.5f && delta_mm < 2.8f,
          "30-day outward epithelial migration moves wax bolus laterally ~2.1 mm (~0.07 mm/day)");
  require(bolus.weighted_mean_age_days > age_before + 29.0f,
          "retention age advances cleanly by ~30 days");

  // Also test full physiological migration with secretion & lateral shedding vs stalled impaction
  CerumenEarFluidSpec phys_spec{};
  phys_spec.left.cerumen_load_01 = 0.16f;
  phys_spec.left.impaction_01 = 0.0f;
  phys_spec.left.secretion_rate_scale = 1.0f;
  phys_spec.right.cerumen_load_01 = 0.90f;
  phys_spec.right.impaction_01 = 0.92f;
  phys_spec.right.secretion_rate_scale = 1.0f;

  CerumenMigrationState normal_ear = init_cerumen_migration_state(EarSide::Left, phys_spec, genome);
  CerumenMigrationState impacted_ear = init_cerumen_migration_state(EarSide::Right, phys_spec, genome);
  const float norm_s0 = normal_ear.weighted_mean_s;
  const float imp_s0 = impacted_ear.weighted_mean_s;
  step_cerumen_migration(normal_ear, 30.0f, 28.0f);
  step_cerumen_migration(impacted_ear, 30.0f, 28.0f);
  require(normal_ear.weighted_mean_s > norm_s0 + 0.02f, "normal ear migrates wax laterally over 30d");
  require(normal_ear.total_shed_mg > 0.01f, "normal ear sheds migrating wax out of external meatus");
  require((normal_ear.weighted_mean_s - norm_s0) > 2.5f * std::fabs(impacted_ear.weighted_mean_s - imp_s0),
          "impacted ear clearance stalls compared to normal conveyor-belt migration");

  std::printf("[PASS] Test 1: ABCC11 Wet/Dry Cerumen & Migration (wet lum %.3f->%.3f, dry rough %.2f, shift +%.2f mm/30d)\n",
              wet_0d.luminance_01, wet_60d.luminance_01, dry_0d.surface_roughness_01, delta_mm);
}

// -----------------------------------------------------------------------------
// Test 2: Cerumen Impaction & Acoustic Conductive Hearing Loss (250..8000 Hz)
// -----------------------------------------------------------------------------
void test_impaction_and_acoustics() {
  using namespace bs::anatomy;

  bs::BodyGenome genome{};
  genome.age_years = 34.0;

  // Clean ear
  CerumenEarFluidSpec clean_spec{};
  clean_spec.left.cerumen_load_01 = 0.08f;
  clean_spec.left.impaction_01 = 0.0f;
  const CerumenMigrationState clean_st = init_cerumen_migration_state(EarSide::Left, clean_spec, genome);
  const CanalAcousticsReport clean_ac = evaluate_canal_acoustics(clean_st, 0.0f);
  require(clean_ac.min_lumen_patency_01 > 0.92f, "clean ear patency > 0.92");
  require(clean_ac.pta4_cerumen_loss_db < 1.0f && clean_ac.max_conductive_loss_db < 1.0f,
          "clean ear conductive loss < 1 dB across all frequencies");

  // Partial wax accumulation (~50% patency)
  CerumenEarFluidSpec partial_spec{};
  partial_spec.left.cerumen_load_01 = 0.50f;
  partial_spec.left.impaction_01 = 0.50f;
  const CerumenMigrationState partial_st = init_cerumen_migration_state(EarSide::Left, partial_spec, genome);
  const CanalAcousticsReport partial_ac = evaluate_canal_acoustics(partial_st, 0.0f);
  require(partial_ac.min_lumen_patency_01 >= 0.42f && partial_ac.min_lumen_patency_01 <= 0.58f,
          "partial wax patency near ~0.50");
  require(partial_ac.pta4_cerumen_loss_db >= 4.0f && partial_ac.pta4_cerumen_loss_db <= 10.0f,
          "partial wax conductive loss in 4..10 dB range");

  // Severe impacted occluding plug (>92% occluded => patency < 0.08)
  CerumenEarFluidSpec plug_spec{};
  plug_spec.left.cerumen_load_01 = 0.95f;
  plug_spec.left.impaction_01 = 0.95f;
  const CerumenMigrationState plug_st = init_cerumen_migration_state(EarSide::Left, plug_spec, genome);
  const CanalAcousticsReport plug_ac = evaluate_canal_acoustics(plug_st, 0.0f);
  require(plug_st.has_impacted_plug, "impacted plug flag raised");
  require(plug_ac.min_lumen_patency_01 < 0.08f, "impacted plug patency < 0.08");
  require(plug_ac.pta4_cerumen_loss_db > 20.0f && plug_ac.pta4_cerumen_loss_db <= 40.0f,
          "impacted plug PTA4 conductive loss > 20 dB (within 20..40 dB)");
  require(plug_ac.cerumen_loss_db[4] > plug_ac.cerumen_loss_db[0],
          "cerumen plug attenuates high frequencies (4 kHz) more strongly than 250 Hz");

  // Middle-ear effusion adds conductive air-bone gap
  const CanalAcousticsReport clean_eff_ac = evaluate_canal_acoustics(clean_st, 0.65f);
  require(clean_eff_ac.pta4_total_loss_db > 10.0f,
          "serous middle-ear effusion adds realistic conductive loss");

  std::printf("[PASS] Test 2: Canal Acoustics (clean pat=%.3f/%.2f dB, partial pat=%.3f/%.2f dB, plug pat=%.3f/%.2f dB)\n",
              clean_ac.min_lumen_patency_01, clean_ac.pta4_cerumen_loss_db,
              partial_ac.min_lumen_patency_01, partial_ac.pta4_cerumen_loss_db,
              plug_ac.min_lumen_patency_01, plug_ac.pta4_cerumen_loss_db);
}

// -----------------------------------------------------------------------------
// Test 3: Middle-Ear Effusion Gravity Tilt (Upright -> Lateral -> Supine)
// -----------------------------------------------------------------------------
void test_middle_ear_effusion_gravity_tilt() {
  using namespace bs::anatomy;

  bs::BodyGenome genome{};
  genome.age_years = 42.0;
  CerumenEarFluidSpec spec{};
  spec.left.middle_ear_effusion_fill_01 = 0.55f;
  spec.right.middle_ear_effusion_fill_01 = 0.55f;
  spec.left.eustachian_pressure_dapa = -180.0f;

  CerumenEarBuildOptions opt{};
  opt.include_eac_lining = false;
  opt.include_tympanic_membrane = false;
  opt.include_cerumen = false;
  opt.include_middle_ear_effusion = true;
  opt.include_inner_ear_perilymph = false;
  opt.include_inner_ear_endolymph = false;

  // 3A. Upright standing: gravity = (0, -1, 0)
  spec.gravity_dir = {0.0f, -1.0f, 0.0f};
  ProceduralSkeleton sk_up{};
  const CerumenEarAuditReport r_up = attach_cerumen_and_inner_ear_to_skeleton(sk_up, genome, spec, opt);
  require(r_up.valid && r_up.left.has_effusion_mesh && r_up.right.has_effusion_mesh, "upright effusion valid");
  require(r_up.left.effusion.air_microbubble_count >= 3u, "otoscopic air micro-bubbles present");
  require(r_up.left.effusion.meniscus_height_mm > 0.25f, "concave meniscus rim formed");
  require(r_up.left.effusion.cavity_volume_ml > 0.55f && r_up.left.effusion.cavity_volume_ml < 0.78f,
          "middle-ear cavity volume ~0.65 mL");
  const float expected_ml = r_up.left.effusion.cavity_volume_ml * 0.55f;
  require(std::fabs(r_up.left.effusion.effusion_volume_ml - expected_ml) / expected_ml < 0.08f,
          "effusion volume conserves 55% fill closely");

  const auto c_cav = r_up.left.effusion.cavity_center_m;
  const auto c_up = r_up.left.effusion.fluid_centroid_m;
  require(c_up[1] < c_cav[1] - 0.0015f, "upright effusion pools inferiorly (-Y)");

  // 3B. Lateral left head tilt: gravity = (+1, 0, 0)
  spec.gravity_dir = {1.0f, 0.0f, 0.0f};
  ProceduralSkeleton sk_lat{};
  const CerumenEarAuditReport r_lat = attach_cerumen_and_inner_ear_to_skeleton(sk_lat, genome, spec, opt);
  require(r_lat.valid, "lateral tilt effusion valid");
  const auto c_lat = r_lat.left.effusion.fluid_centroid_m;
  require(c_lat[0] > c_up[0] + 0.0008f, "lateral tilt (+X) shifts fluid centroid toward +X");
  require(c_lat[1] > c_up[1] + 0.0015f, "lateral tilt lifts centroid Y back toward cavity center");

  // 3C. Supine posture: gravity = (0, 0, -1)
  spec.gravity_dir = {0.0f, 0.0f, -1.0f};
  ProceduralSkeleton sk_sup{};
  const CerumenEarAuditReport r_sup = attach_cerumen_and_inner_ear_to_skeleton(sk_sup, genome, spec, opt);
  require(r_sup.valid, "supine effusion valid");
  const auto c_sup = r_sup.left.effusion.fluid_centroid_m;
  require(c_sup[2] < c_up[2] - 0.0015f, "supine tilt (-Z) shifts fluid centroid posteriorly toward -Z");

  // Verify every effusion vertex remains strictly inside the tympanic cavity envelope!
  const ProceduralBoneMesh* eff_mesh = nullptr;
  for (const auto& p : sk_sup.parts) {
    if (p.name == "BioFluid_MiddleEarEffusion_L") eff_mesh = &p;
  }
  require(eff_mesh != nullptr, "BioFluid_MiddleEarEffusion_L present");
  const size_t nv = eff_mesh->positions.size() / 3u;
  for (size_t i = 0u; i < nv; ++i) {
    const float dx = eff_mesh->positions[i * 3u + 0u] - c_cav[0];
    const float dy = eff_mesh->positions[i * 3u + 1u] - c_cav[1];
    const float dz = eff_mesh->positions[i * 3u + 2u] - c_cav[2];
    const float ellip_r2 = (dx / 0.0036f) * (dx / 0.0036f) +
                           (dy / 0.0078f) * (dy / 0.0078f) +
                           (dz / 0.0073f) * (dz / 0.0073f);
    require(ellip_r2 <= 1.05f, "effusion vertices stay cleanly inside tympanic cavity bounds");
  }

  std::printf("[PASS] Test 3: Middle-Ear Effusion Gravity Tilt (vol=%.3f/%.3f mL, dX=+%.2f mm lat, dZ=%.2f mm supine)\n",
              r_up.left.effusion.effusion_volume_ml, r_up.left.effusion.cavity_volume_ml,
              (c_lat[0] - c_up[0]) * 1000.0f, (c_sup[2] - c_up[2]) * 1000.0f);
}

// -----------------------------------------------------------------------------
// Test 4: Vestibular Endolymph Steinhausen Torsion-Pendulum Cupula Dynamics
// -----------------------------------------------------------------------------
void test_vestibular_steinhausen_dynamics() {
  using namespace bs::anatomy;

  bs::BodyGenome genome{};
  genome.age_years = 30.0;
  CerumenEarFluidSpec spec{};
  spec.vestibular_t1_s = 6.0f;
  spec.vestibular_t2_s = 0.005f;
  spec.vestibular_reid_tilt_deg = 0.0f;

  CerumenAndInnerEarFluidSystem sys(genome, spec);

  const float yaw_120_rad_s = 120.0f * kDeg2Rad;
  const std::array<float, 3> omega_yaw{0.0f, yaw_120_rad_s, 0.0f};
  const std::array<float, 3> zero3{0.0f, 0.0f, 0.0f};

  // Phase 1: Apply sudden 120 deg/s yaw rotation step and advance 40 ms (past T2 = 5 ms)
  for (int i = 0; i < 4; ++i) {
    sys.step_vestibular_endolymph(omega_yaw, zero3, 0.01f);
  }
  const auto& lv_peak = sys.vestibular_state(EarSide::Left);
  const auto& rv_peak = sys.vestibular_state(EarSide::Right);
  const float hor_peak_l = lv_peak.cupula_deflection_deg[0];
  const float hor_peak_r = rv_peak.cupula_deflection_deg[0];

  require(hor_peak_l > 12.0f && hor_peak_l < 16.5f,
          "Left horizontal canal cupula deflects sharply (~14.3 deg) on +120 deg/s yaw step");
  require(hor_peak_r < -12.0f && hor_peak_r > -16.5f,
          "Right horizontal canal shows opposite-sign Ewald push-pull deflection");
  require(std::fabs(lv_peak.cupula_deflection_deg[1]) < 0.05f &&
          std::fabs(lv_peak.cupula_deflection_deg[2]) < 0.05f,
          "Anterior and Posterior vertical canals stay near zero during pure yaw");
  require(lv_peak.afferent_firing_rate_hz[0] > 140.0f && rv_peak.afferent_firing_rate_hz[0] < 45.0f,
          "Excitatory vs inhibitory vestibular afferent firing modulation");

  // Phase 2: Hold constant 120 deg/s rotation for 6.0 s (1 * T1) -> expect e^-1 ~ 36.8% decay!
  for (int i = 0; i < 600; ++i) {
    sys.step_vestibular_endolymph(omega_yaw, zero3, 0.01f);
  }
  const float hor_t1 = sys.vestibular_state(EarSide::Left).cupula_deflection_deg[0];
  const float ratio_t1 = hor_t1 / hor_peak_l;
  require(std::fabs(ratio_t1 - std::exp(-1.0f)) < 0.02f,
          "cupula decays exponentially with exact T1 = 6.0 s time constant (~0.368 at 6 s)");

  // Continue constant rotation to 15.0 s total -> expect e^-2.5 ~ 8.2% remaining!
  for (int i = 0; i < 900; ++i) {
    sys.step_vestibular_endolymph(omega_yaw, zero3, 0.01f);
  }
  const float hor_15s = sys.vestibular_state(EarSide::Left).cupula_deflection_deg[0];
  require(hor_15s > 0.0f && hor_15s < hor_peak_l * 0.12f,
          "cupula decays cleanly below 12% of peak after 15 s of constant rotation");

  // Phase 3: Sudden stop (omega -> 0) -> post-rotatory counter-deflection of OPPOSITE sign!
  for (int i = 0; i < 4; ++i) {
    sys.step_vestibular_endolymph(zero3, zero3, 0.01f);
  }
  const float hor_post_stop = sys.vestibular_state(EarSide::Left).cupula_deflection_deg[0];
  require(hor_post_stop < -10.0f,
          "sudden stop triggers strong opposite-sign post-rotatory cupula counter-deflection");
  require(std::fabs(sys.vestibular_state(EarSide::Left).cupula_deflection_deg[1]) < 0.05f &&
          std::fabs(sys.vestibular_state(EarSide::Left).cupula_deflection_deg[2]) < 0.05f,
          "vertical canals remain near zero on sudden yaw stop");

  // Verify smooth pitch ramp activates vertical canals while horizontal stays near zero
  VestibularEndolymphState pitch_st = init_vestibular_endolymph_state(EarSide::Left, 6.0f, 0.005f, 0.0f);
  const float alpha_pitch = 4.0f;  // rad/s^2 around X axis
  for (int i = 0; i < 50; ++i) {
    const float w_x = alpha_pitch * static_cast<float>(i + 1) * 0.01f;
    step_vestibular_endolymph(pitch_st, {w_x, 0.0f, 0.0f}, {alpha_pitch, 0.0f, 0.0f}, 0.01f);
  }
  require(std::fabs(pitch_st.cupula_deflection_deg[0]) < 0.05f, "pure pitch leaves horizontal canal silent");
  require(std::fabs(pitch_st.cupula_deflection_deg[1]) > 5.0f &&
          std::fabs(pitch_st.cupula_deflection_deg[2]) > 5.0f,
          "pure pitch drives both anterior and posterior vertical canals");

  std::printf("[PASS] Test 4: Steinhausen Vestibular Dynamics (peak +%.2f deg, t=6s %.2f deg [ratio %.3f], t=15s %.2f deg, stop %.2f deg)\n",
              hor_peak_l, hor_t1, ratio_t1, hor_15s, hor_post_stop);
}

// -----------------------------------------------------------------------------
// Test 5: Full 3D Mesh Integrity, Landmarks, Wet/Dry Export & Adult Clamping
// -----------------------------------------------------------------------------
void test_3d_mesh_integrity_and_skeleton_attachment() {
  using namespace bs::anatomy;

  // Test both wet impacted + effusion and dry flaky + clean, plus live skull landmark anchoring
  bs::BodyGenome genome{};
  genome.age_years = 11.0;  // Deliberately out-of-range -> must clamp strictly to 18.0y!
  genome.height_m = 1.76;

  CerumenEarFluidSpec wet_spec{};
  wet_spec.cerumen_wet_01 = 0.92f;
  wet_spec.left.cerumen_load_01 = 0.22f;
  wet_spec.left.impaction_01 = 0.10f;
  wet_spec.left.middle_ear_effusion_fill_01 = 0.45f;
  wet_spec.right.cerumen_load_01 = 0.94f;
  wet_spec.right.impaction_01 = 0.94f;
  wet_spec.right.middle_ear_effusion_fill_01 = 0.35f;

  // Attach to skeleton containing live Malleus + Auricle_TragiAndCanal landmarks
  ProceduralSkeleton skel{};
  skel.parts.push_back(make_synthetic_landmark_box("Malleus_L",  0.041f, 0.635f, -0.029f, 0.002f, 0.004f, 0.002f));
  skel.parts.push_back(make_synthetic_landmark_box("Malleus_R", -0.041f, 0.635f, -0.029f, 0.002f, 0.004f, 0.002f));
  skel.parts.push_back(make_synthetic_landmark_box("Auricle_TragiAndCanal", 0.070f, 0.638f, -0.026f, 0.005f, 0.008f, 0.005f));

  const CerumenEarAuditReport rep = attach_cerumen_and_inner_ear_to_skeleton(skel, genome, wet_spec);
  require(rep.valid, "full bilateral ear/cerumen/inner-ear mesh build valid");
  require(std::fabs(rep.clamped_age_years - 18.0f) < 1e-4f, "adult age clamp enforces >= 18.0y");
  require(rep.total_layers_emitted == 12u, "all 12 bilateral ear & fluid layers emitted");
  require(rep.total_non_finite_verts == 0u, "zero non-finite vertices");
  require(rep.total_non_unit_normals == 0u, "zero non-unit normals");
  require(rep.total_invalid_indices == 0u, "zero invalid triangle indices");
  require(rep.non_positive_volume_meshes == 0u, "all 12 meshes watertight positive outward volume");

  require(has_part_named(skel, "Ear_ExternalAuditoryCanal_L") && has_part_named(skel, "Ear_ExternalAuditoryCanal_R"),
          "EAC meshes present L/R");
  require(has_part_named(skel, "Ear_TympanicMembrane_L") && has_part_named(skel, "Ear_TympanicMembrane_R"),
          "Tympanic Membrane meshes present L/R");
  require(has_part_named(skel, "BioFluid_Cerumen_L") && has_part_named(skel, "BioFluid_Cerumen_R"),
          "Cerumen meshes present L/R");
  require(has_part_named(skel, "BioFluid_MiddleEarEffusion_L") && has_part_named(skel, "BioFluid_MiddleEarEffusion_R"),
          "Middle-ear effusion meshes present L/R");
  require(has_part_named(skel, "BioFluid_InnerEarPerilymph_L") && has_part_named(skel, "BioFluid_InnerEarPerilymph_R"),
          "Perilymph meshes present L/R");
  require(has_part_named(skel, "BioFluid_InnerEarEndolymph_L") && has_part_named(skel, "BioFluid_InnerEarEndolymph_R"),
          "Endolymph meshes present L/R");

  // Check anatomical EAC length (~25 mm), TM oval dimensions (~9.5 x 8.5 mm), cone of light, and inner-ear fluids
  require(rep.left.canal_length_mm >= 21.0f && rep.left.canal_length_mm <= 29.0f, "EAC arc length ~25 mm");
  require(rep.left.isthmus_min_diameter_mm >= 4.0f && rep.left.isthmus_min_diameter_mm <= 6.5f, "narrow EAC isthmus");
  require(rep.left.tm_major_mm >= 8.8f && rep.left.tm_major_mm <= 10.3f, "TM major axis ~9.5 mm");
  require(rep.left.tm_minor_mm >= 7.8f && rep.left.tm_minor_mm <= 9.2f, "TM minor axis ~8.5 mm");
  require(rep.left.cone_of_light_alignment_01 > 0.72f, "anteroinferior cone-of-light aligns with otoscope view");
  require(std::fabs(rep.left.inner_ear.perilymph_props.ior - 1.334f) < 1e-3f, "perilymph IOR = 1.334");
  require(rep.left.inner_ear.perilymph_props.zero_shear_viscosity_pa_s > 0.0005f &&
          rep.left.inner_ear.perilymph_props.zero_shear_viscosity_pa_s < 0.0010f,
          "perilymph viscosity ~0.00072 Pa*s");
  require(rep.left.inner_ear.perilymph_volume_ml > 0.05f && rep.left.inner_ear.endolymph_volume_ml > 0.01f,
          "positive realistic inner-ear perilymph & endolymph mesh volumes");

  // Verify standalone audit matches & idempotent re-attachment with dry flaky phenotype + senior clamp
  const CerumenEarAuditReport audit2 = audit_cerumen_and_inner_ear_meshes(skel);
  require(audit2.valid && audit2.total_layers_emitted == 12u, "standalone audit confirms 12 valid layers");

  bs::BodyGenome senior{};
  senior.age_years = 120.0;  // Must clamp to 95.0y
  CerumenEarFluidSpec dry_spec{};
  dry_spec.cerumen_wet_01 = 0.05f;
  dry_spec.left.cerumen_load_01 = 0.35f;
  dry_spec.left.middle_ear_effusion_fill_01 = 0.0f;   // Aerated -> NO effusion mesh emitted!
  dry_spec.right.cerumen_load_01 = 0.90f;
  dry_spec.right.impaction_01 = 0.90f;
  dry_spec.right.middle_ear_effusion_fill_01 = 0.0f;

  const CerumenEarAuditReport rep_dry = attach_cerumen_and_inner_ear_to_skeleton(skel, senior, dry_spec);
  require(rep_dry.valid, "dry flaky cerumen bilateral build valid");
  require(std::fabs(rep_dry.clamped_age_years - 95.0f) < 1e-4f, "adult age clamp enforces <= 95.0y");
  require(rep_dry.total_layers_emitted == 10u, "aerated middle ear emits 10 layers (no effusion meshes)");
  require(!has_part_named(skel, "BioFluid_MiddleEarEffusion_L") && !has_part_named(skel, "BioFluid_MiddleEarEffusion_R"),
          "no effusion mesh when effusion_fill_01 == 0");

  std::printf("[PASS] Test 5: 3D Mesh Integrity (12 wet layers: %zu verts, %zu tris; 10 dry layers: %zu verts, %zu tris; EAC %.1f mm, TM %.1fx%.1f mm, peri %.3f mL, endo %.3f mL)\n",
              rep.total_vertices, rep.total_triangles, rep_dry.total_vertices, rep_dry.total_triangles,
              rep.left.canal_length_mm, rep.left.tm_major_mm, rep.left.tm_minor_mm,
              rep.left.inner_ear.perilymph_volume_ml, rep.left.inner_ear.endolymph_volume_ml);
}

}  // namespace

int main() {
  test_abcc11_cerumen_and_migration();
  test_impaction_and_acoustics();
  test_middle_ear_effusion_gravity_tilt();
  test_vestibular_steinhausen_dynamics();
  test_3d_mesh_integrity_and_skeleton_attachment();

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  std::printf("[PASS] cerumen_ear_fluid_system_test ALL PASSED (BS_EDITION_FULL=1)\n");
#else
  std::printf("[PASS] cerumen_ear_fluid_system_test ALL PASSED (BS_EDITION_FULL=0)\n");
#endif
  return 0;
}
