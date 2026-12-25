// SPDX-License-Identifier: AGPL-3.0-only
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>

#include "anatomy/organ_atlas.h"
#include "anatomy/skeleton_ssm.h"
#include "anatomy/visceral_organ_system.h"
#include "core/body_params.h"
#include "physiology/hepatobiliary_physiology.h"
#include "render/osteology_studio_pbr.h"

namespace {

int g_failures = 0;

void check(bool cond, const char* msg, int line) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, line, msg);
    ++g_failures;
  }
}

#define BS_CHECK(cond, msg) check((cond), (msg), __LINE__)

std::string find_file(const char* rel) {
  for (const char* prefix : {"", "../", "../../", "../../../"}) {
    std::filesystem::path p = std::filesystem::path(prefix) / rel;
    if (std::filesystem::exists(p)) return p.string();
  }
  return {};
}

}  // namespace

int main() {
  // 1. Validate Hepatobiliary, Portal, Pancreatic & Splenic Physiology Engine (Adults 18-95y)
  bs::BodyGenome f23{};
  f23.sex = bs::BiologicalSex::Female;
  f23.age_years = 23.0;
  f23.height_m = 1.74;
  f23.metabolic.skeletal_muscle_mass_index = 7.6;

  bs::BodyGenome m25{};
  m25.sex = bs::BiologicalSex::Male;
  m25.age_years = 25.0;
  m25.height_m = 1.78;
  m25.metabolic.skeletal_muscle_mass_index = 9.4;

  bs::BodyGenome f85 = f23;
  f85.age_years = 85.0;
  f85.height_m = 1.66;
  f85.metabolic.skeletal_muscle_mass_index = 6.2;

  bs::physiology::HepatobiliaryInput fast_in{};
  fast_in.prandial_state_01 = 0.0f;
  fast_in.respiration_phase_01 = 0.0f;
  const auto st_fast = bs::physiology::evaluate_hepatobiliary_physiology(f23, fast_in);

  bs::physiology::HepatobiliaryInput post_in = fast_in;
  post_in.prandial_state_01 = 0.90f;
  post_in.respiration_phase_01 = 0.37f;
  post_in.breath_effort_01 = 0.85f;
  const auto st_post = bs::physiology::evaluate_hepatobiliary_physiology(f23, post_in);

  bs::physiology::HepatobiliaryInput pht_in = fast_in;
  pht_in.portal_resistance_mult = 3.2f;
  const auto st_pht = bs::physiology::evaluate_hepatobiliary_physiology(f23, pht_in);

  const auto st_m25 = bs::physiology::evaluate_hepatobiliary_physiology(m25, fast_in);
  const auto st_f85 = bs::physiology::evaluate_hepatobiliary_physiology(f85, fast_in);

  std::printf("[hepato_test] F23 Fasting: SLV=%.0fmL, PV=%.0f + HA=%.0f = %.0fmL/min (%.0f%% PV), P_pv=%.1f mmHg, GB=%.1fmL\n",
              st_fast.standard_liver_volume_ml, st_fast.portal_venous_flow_ml_min,
              st_fast.hepatic_arterial_flow_ml_min, st_fast.total_hepatic_blood_flow_ml_min,
              st_fast.portal_flow_fraction * 100.0f, st_fast.portal_venous_pressure_mmhg,
              st_fast.gallbladder_current_volume_ml);
  std::printf("[hepato_test] F23 Postprandial: PV=%.0fmL/min, GBEF=%.1f%% (GB=%.1fmL), Gluc=%.0f mg/dL, Ins=%.1f uU/mL, Exc=%.1fmm\n",
              st_post.portal_venous_flow_ml_min, st_post.gallbladder_ejection_fraction_pct,
              st_post.gallbladder_current_volume_ml, st_post.plasma_glucose_mg_dl,
              st_post.plasma_insulin_uU_ml, st_post.craniocaudal_excursion_mm);
  std::printf("[hepato_test] HABR Portal HTN: PV=%.0f->%.0f mL/min, HA=%.0f->%.0f mL/min, P_pv=%.1f mmHg, Spleen=%.0f->%.0fmL\n",
              st_fast.portal_venous_flow_ml_min, st_pht.portal_venous_flow_ml_min,
              st_fast.hepatic_arterial_flow_ml_min, st_pht.hepatic_arterial_flow_ml_min,
              st_pht.portal_venous_pressure_mmhg, st_fast.spleen_volume_ml, st_pht.spleen_volume_ml);

  BS_CHECK(st_fast.standard_liver_volume_ml > 1050.0f && st_fast.standard_liver_volume_ml < 1750.0f,
           "F23 Standard Liver Volume must lie in adult clinical range");
  BS_CHECK(st_m25.standard_liver_volume_ml > st_fast.standard_liver_volume_ml,
           "Male 25y SLV must exceed Female 23y SLV");
  BS_CHECK(st_f85.standard_liver_volume_ml < st_fast.standard_liver_volume_ml,
           "Age 85y liver volume must decline physiologically relative to 23y");
  BS_CHECK(st_fast.portal_flow_fraction > 0.65f && st_fast.portal_flow_fraction < 0.85f,
           "Portal vein must supply ~70-80% of fasting hepatic blood flow");
  BS_CHECK(st_post.portal_venous_flow_ml_min > st_fast.portal_venous_flow_ml_min * 1.25f,
           "Postprandial splanchnic hyperemia must raise portal venous flow");
  BS_CHECK(st_post.gallbladder_ejection_fraction_pct > 55.0f &&
               st_post.gallbladder_current_volume_ml < st_fast.gallbladder_current_volume_ml * 0.50f,
           "CCK postprandial gallbladder ejection fraction must empty >55% of resting volume");
  BS_CHECK(st_post.plasma_insulin_uU_ml > st_fast.plasma_insulin_uU_ml * 4.0f &&
               st_post.plasma_glucagon_pg_ml < st_fast.plasma_glucagon_pg_ml,
           "Postprandial endocrine pancreas must elevate insulin and suppress glucagon");
  BS_CHECK(st_pht.hepatic_arterial_flow_ml_min > st_fast.hepatic_arterial_flow_ml_min * 1.15f &&
               st_pht.portal_venous_pressure_mmhg > 12.0f &&
               st_pht.spleen_volume_ml > st_fast.spleen_volume_ml * 1.15f,
           "Portal hypertension must trigger HABR hepatic arterial surge, P_pv>12mmHg & congestive splenomegaly");
  BS_CHECK(st_post.craniocaudal_excursion_mm > 22.0f && st_fast.craniocaudal_excursion_mm < 2.0f,
           "Deep inspiration must couple >22 mm craniocaudal hepatic/splenic excursion");

  // 2. Verify all 8 new Wave-3 PBR optical profiles
  for (auto k : {bs::anatomy::BoneMaterialKind::HepaticParenchyma,
                 bs::anatomy::BoneMaterialKind::HepaticFalciformLigament,
                 bs::anatomy::BoneMaterialKind::GallbladderWall,
                 bs::anatomy::BoneMaterialKind::BiliaryDuct,
                 bs::anatomy::BoneMaterialKind::PortalVein,
                 bs::anatomy::BoneMaterialKind::PancreaticParenchyma,
                 bs::anatomy::BoneMaterialKind::PancreaticDuct,
                 bs::anatomy::BoneMaterialKind::SplenicParenchyma}) {
    const auto prof = bs::render::tissue_optical_profile(k);
    BS_CHECK(prof.name && prof.name[0] != '\0' && prof.roughness > 0.05f && prof.ior > 1.30f,
             "Every Wave-3 hepatobiliary material must have a calibrated PBR optical profile");
  }

  // 3. Load OpenSkeleton SSM + BORG0001 v2 Organ Atlas & audit live F23 / M25 / F85 attachment!
  const std::string ssm_path = find_file("vault_staging/openskeleton/bs_osteology_ssm.bin");
  if (ssm_path.empty()) {
    std::printf("[hepato_test] Skipping live SSM+atlas mesh checks (vault_staging not present)\n");
    return g_failures ? 1 : 0;
  }
  bs::anatomy::OsteologySsmModel ssm;
  BS_CHECK(ssm.load(ssm_path), "OpenSkeleton SSM must load");
  bs::anatomy::OrganAtlas::register_search_dir_from_file(ssm_path);
  const auto* atlas = bs::anatomy::OrganAtlas::global();
  BS_CHECK(atlas && atlas->is_loaded(), "BORG0001 v2 OrganAtlas must load");

  auto build_skel = [&](const bs::BodyGenome& g) {
    const auto dp = bs::anatomy::derive_dimorphism_profile(g);
    return ssm.evaluate_region(bs::anatomy::BoneIsolationTarget::FullSkeleton206, g, dp, true, 0.0f);
  };

  auto sk_f23 = build_skel(f23);
  auto sk_m25 = build_skel(m25);
  auto sk_f85 = build_skel(f85);

  // Attach Wave 1 Heart + Wave 2 Lungs/Diaphragm FIRST so we verify live Diaphragm ceiling & full visceral stack!
  bs::anatomy::CardiacOrganOptions copt{};
  (void)bs::anatomy::attach_cardiac_organs_to_skeleton(sk_f23, f23, copt);
  bs::anatomy::RespiratoryOrganOptions ropt{};
  ropt.respiration_phase_01 = 0.18f;
  (void)bs::anatomy::attach_respiratory_organs_to_skeleton(sk_f23, f23, ropt);
  (void)bs::anatomy::attach_respiratory_organs_to_skeleton(sk_m25, m25, ropt);
  (void)bs::anatomy::attach_respiratory_organs_to_skeleton(sk_f85, f85, ropt);

  bs::anatomy::HepatobiliaryOrganOptions hopt{};
  hopt.respiration_phase_01 = 0.18f;
  hopt.emit_audit_warnings = true;
  const auto res_f23 = bs::anatomy::attach_hepatobiliary_organs_to_skeleton(sk_f23, f23, hopt);
  const auto res_m25 = bs::anatomy::attach_hepatobiliary_organs_to_skeleton(sk_m25, m25, hopt);
  const auto res_f85 = bs::anatomy::attach_hepatobiliary_organs_to_skeleton(sk_f85, f85, hopt);

  BS_CHECK(res_f23.used_mri_atlas && res_f23.atlas_structures_built >= 18u && res_f23.procedural_structures_built >= 1u,
           "Wave 3 Intact must build unified Glisson liver + 17 biliary/vascular/pancreas/spleen MRI structures + falciform ligament");
  BS_CHECK(res_f23.organ_mesh_parts_added == 5u,
           "Wave 3 must emit 5 toggleable organ groups (Liver, GallbladderBiliary, PortalHepaticVessels, Pancreas, Spleen)");
  // Strict morph=1 topology invariance across Sex (F23 <-> M25) and Adult Age (23y <-> 85y)!
  BS_CHECK(res_f23.total_vertices_added == res_m25.total_vertices_added &&
               res_f23.total_triangles_added == res_m25.total_triangles_added,
           "Wave 3 organs must maintain exact fixed vertex/triangle topology across Female <-> Male (morph=1)");
  BS_CHECK(res_f23.total_vertices_added == res_f85.total_vertices_added &&
               res_f23.total_triangles_added == res_f85.total_triangles_added,
           "Wave 3 organs must maintain exact fixed vertex/triangle topology across 23y <-> 85y (morph=1)");

  const auto clr_f23 = bs::anatomy::audit_hepatobiliary_thoracoabdominal_clearance(sk_f23, 1.0f, true);
  const auto clr_m25 = bs::anatomy::audit_hepatobiliary_thoracoabdominal_clearance(sk_m25, 1.0f, true);
  const auto ana_f23 = bs::anatomy::audit_hepatobiliary_anatomy(sk_f23, f23);
  const auto ana_m25 = bs::anatomy::audit_hepatobiliary_anatomy(sk_m25, m25);

  std::printf("[hepato_test] F23 Anatomy: Liver=%.0fcm3 (x=%.3fm), GB=%.1fcm3, Panc=%.1fcm3 (span=%.0fmm), Spleen=%.0fcm3 (x=%.3fm)\n",
              ana_f23.liver_volume_cm3, ana_f23.liver_centroid_x_m,
              ana_f23.gallbladder_volume_cm3, ana_f23.pancreas_volume_cm3, ana_f23.pancreas_span_x_mm,
              ana_f23.spleen_volume_cm3, ana_f23.spleen_centroid_x_m);
  std::printf("[hepato_test] F23 Continuity: GB-Liv=%.2fmm, PV-Liv=%.2fmm, Bile-Panc=%.2fmm | DiaphPierce=%zu | BonePen=%zu/%zu (max=%.2fmm)\n",
              ana_f23.gallbladder_to_liver_gap_mm, ana_f23.portal_to_liver_gap_mm, ana_f23.bile_to_pancreas_gap_mm,
              ana_f23.diaphragm_piercing_verts, clr_f23.penetrating_verts, clr_f23.total_organ_verts, clr_f23.max_penetration_mm);
  std::printf("[hepato_test] M25 Anatomy: Liver=%.0fcm3, Spleen=%.0fcm3 | BonePen=%zu/%zu (max=%.2fmm)\n",
              ana_m25.liver_volume_cm3, ana_m25.spleen_volume_cm3,
              clr_m25.penetrating_verts, clr_m25.total_organ_verts, clr_m25.max_penetration_mm);

  BS_CHECK(ana_f23.valid, "F23 hepatobiliary anatomy report must be valid");
  BS_CHECK(ana_f23.liver_volume_cm3 > 950.0f && ana_f23.liver_volume_cm3 < 2050.0f,
           "F23 8-segment Couinaud liver volume must lie in realistic adult range (950-2050 cm3)");
  BS_CHECK(ana_m25.liver_volume_cm3 > ana_f23.liver_volume_cm3,
           "M25 adult male liver volume must exceed F23 adult female liver volume");
  BS_CHECK(ana_f23.liver_centroid_x_m < -0.020f, "Liver must sit in right hypochondrium (-X)");
  BS_CHECK(ana_f23.spleen_centroid_x_m > 0.055f, "Spleen must sit in left hypochondrium (+X)");
  BS_CHECK(ana_f23.pancreas_span_x_mm > 85.0f, "Pancreas must span >85 mm across midline toward splenic hilum");
  BS_CHECK(ana_f23.gallbladder_to_liver_gap_mm < 6.0f, "Gallbladder must nestle inside cystic fossa (<6 mm)");
  BS_CHECK(ana_f23.portal_to_liver_gap_mm < 5.0f, "Portal vein must enter porta hepatis cleanly (<5 mm)");
  BS_CHECK(ana_f23.bile_to_pancreas_gap_mm < 8.0f, "Common bile duct must meet pancreatic head / Ampulla of Vater (<8 mm)");
  BS_CHECK(ana_f23.diaphragm_piercing_verts == 0u,
           "Zero liver or spleen vertices may pierce upward through the Thoracic Diaphragm dome");
  BS_CHECK(clr_f23.penetrating_verts == 0u,
           "Zero F23 hepatobiliary vertices may penetrate ribs, costal cartilages, or spine");
  BS_CHECK(clr_m25.penetrating_verts == 0u,
           "Zero M25 hepatobiliary vertices may penetrate ribs, costal cartilages, or spine");

  // 4. Verify dynamic CCK gallbladder contraction + surgical cutaway / Couinaud / vascular modes!
  bs::anatomy::HepatobiliaryOrganOptions h_post = hopt;
  h_post.prandial_state_01 = 0.95f;
  h_post.respiration_phase_01 = 0.37f;
  h_post.breath_effort_01 = 0.90f;
  (void)bs::anatomy::attach_hepatobiliary_organs_to_skeleton(sk_f23, f23, h_post);
  const auto ana_post = bs::anatomy::audit_hepatobiliary_anatomy(sk_f23, f23);
  std::printf("[hepato_test] Postprandial CCK GB volume: %.1f -> %.1f cm3\n",
              ana_f23.gallbladder_volume_cm3, ana_post.gallbladder_volume_cm3);
  BS_CHECK(ana_post.gallbladder_volume_cm3 < ana_f23.gallbladder_volume_cm3 * 0.72f,
           "Live CCK postprandial contraction must visibly shrink 3D gallbladder volume by >28%");

  bs::anatomy::HepatobiliaryOrganOptions h_cut = hopt;
  h_cut.view_mode = bs::anatomy::HepatobiliaryViewMode::LiverAnteriorCutaway;
  const auto res_cut = bs::anatomy::attach_hepatobiliary_organs_to_skeleton(sk_f23, f23, h_cut);
  size_t lobular_cut_verts = 0u;
  for (const auto& pt : sk_f23.parts) {
    if (pt.name == "Organ_Liver") {
      for (uint8_t m : pt.vertex_material) {
        if (m == static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::LiverCutParenchyma)) ++lobular_cut_verts;
      }
    }
  }
  BS_CHECK(res_cut.organ_mesh_parts_added == 5u && lobular_cut_verts >= 400u,
           "LiverAnteriorCutaway must clip anterior segments, preserve all 5 organ groups, and cap cut face with LiverCutParenchyma");

  bs::anatomy::HepatobiliaryOrganOptions h_cou = hopt;
  h_cou.view_mode = bs::anatomy::HepatobiliaryViewMode::CouinaudSegments;
  const auto res_cou = bs::anatomy::attach_hepatobiliary_organs_to_skeleton(sk_f23, f23, h_cou);
  BS_CHECK(res_cou.atlas_structures_built >= 25u,
           "CouinaudSegments mode must emit all 8 individual Couinaud liver segments + 17 biliary/vascular/pancreas/spleen structures");

  bs::anatomy::HepatobiliaryOrganOptions h_vas = hopt;
  h_vas.view_mode = bs::anatomy::HepatobiliaryViewMode::VascularBiliaryOnly;
  const auto res_vas = bs::anatomy::attach_hepatobiliary_organs_to_skeleton(sk_f23, f23, h_vas);
  BS_CHECK(res_vas.organ_mesh_parts_added == 3u && res_vas.total_triangles_added > 10000u,
           "VascularBiliaryOnly must isolate Gallbladder/Biliary, Portal/Hepatic Vessels & Pancreatic Duct");

  if (g_failures == 0) {
    std::printf("[PASS] bs_hepatobiliary_organ_test (25 Wave-3 MRI structures, 8 Couinaud segments, biliary/portal/hepatic trees, pancreas+Wirsung, spleen)\n");
  }
  return g_failures ? 1 : 0;
}
