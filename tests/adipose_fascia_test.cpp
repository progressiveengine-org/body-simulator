// SPDX-License-Identifier: AGPL-3.0-only
#include <cmath>
#include <cstdio>
#include <filesystem>

#include "anatomy/adipose_fascia_system.h"
#include "anatomy/muscle_system.h"
#include "anatomy/myology_atlas.h"
#include "anatomy/organ_atlas.h"
#include "anatomy/envelope_atlas.h"
#include "anatomy/skeleton_rig.h"
#include "anatomy/skeleton_ssm.h"
#include "anatomy/visceral_organ_system.h"
#include "core/body_params.h"
#include "physiology/adipose_fascia_physiology.h"

namespace {

int g_failures = 0;

void check(bool cond, const char* msg, int line) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, line, msg);
    ++g_failures;
  }
}

#define BS_CHECK(cond, msg) check((cond), (msg), __LINE__)

}  // namespace

int main() {
  using namespace bs;
  using namespace bs::anatomy;
  using namespace bs::physiology;

  BodyGenome f23{};
  f23.sex = BiologicalSex::Female;
  f23.age_years = 23.0;
  f23.height_m = 1.74;
  f23.metabolic.skeletal_muscle_mass_index = 7.6;

  BodyGenome m25{};
  m25.sex = BiologicalSex::Male;
  m25.age_years = 25.0;
  m25.height_m = 1.78;
  m25.metabolic.skeletal_muscle_mass_index = 9.2;

  BodyGenome f85 = f23;
  f85.age_years = 85.0;
  f85.metabolic.skeletal_muscle_mass_index = 6.0;

  // 1. Clinical Adult Adipose, Mammary, Deep Fascia & Adipokine Physiology (18-95y)
  const auto pf = evaluate_adipose_fascia_physiology(f23, {});
  const auto pm = evaluate_adipose_fascia_physiology(m25, {});
  const auto pa = evaluate_adipose_fascia_physiology(f85, {});

  AdiposeFasciaInput lip_in{};
  lip_in.lipedema_severity_01 = 0.85f;
  const auto plip = evaluate_adipose_fascia_physiology(f23, lip_in);

  AdiposeFasciaInput vat_in{};
  vat_in.body_fat_override = 0.34f;
  vat_in.visceral_bias_01 = 0.85f;
  const auto pvat = evaluate_adipose_fascia_physiology(m25, vat_in);

  std::printf("[adipose_test] F23: BF=%.1f%%, SAT=%.1fkg, VAT=%.2fkg (VAT/SAT=%.2f), Mam=%.0fcm3 (BIRADS=%.0f%%), Glute=%.1fmm, Heel=%.1fmm\n",
              pf.effective_body_fat_fraction * 100.0f, pf.subcutaneous_fat_kg, pf.visceral_fat_kg,
              pf.vat_to_sat_ratio, pf.mammary_vol_cm3_side, pf.mammary_fibroglandular_frac * 100.0f,
              pf.sat_mm.gluteal_mm, pf.sat_mm.plantar_heel_pad_mm);
  std::printf("[adipose_test] M25: BF=%.1f%%, VAT/SAT=%.2f, Mam=%.0fcm3 | F85: BIRADS=%.0f%%, Ptosis=%.1fmm, FasciaE=%.0fMPa\n",
              pm.effective_body_fat_fraction * 100.0f, pm.vat_to_sat_ratio, pm.mammary_vol_cm3_side,
              pa.mammary_fibroglandular_frac * 100.0f, pa.mammary_ptosis_mm, pa.deep_fascia_stiffness_mpa);

  BS_CHECK(pf.subcutaneous_fat_kg > 6.0f && pf.visceral_fat_kg > 0.5f, "Healthy F23 SAT and VAT masses in physiological range");
  BS_CHECK(pm.vat_to_sat_ratio > pf.vat_to_sat_ratio, "Android Male exhibits higher VAT/SAT ratio than young Female (Shen 2009)");
  BS_CHECK(pf.sat_mm.gluteal_mm > pm.sat_mm.gluteal_mm * 1.4f && pf.sat_mm.anterior_thigh_mm > pm.sat_mm.anterior_thigh_mm * 1.4f,
           "Gynoid Female exhibits thicker gluteal and femoral SAT than Male");
  BS_CHECK(pf.mammary_vol_cm3_side > pm.mammary_vol_cm3_side * 10.0f, "Adult Female mammary volume >> Male rudimentary disc");
  BS_CHECK(pa.mammary_fibroglandular_frac < pf.mammary_fibroglandular_frac - 0.25f &&
           pa.mammary_ptosis_mm > pf.mammary_ptosis_mm + 8.0f &&
           pa.deep_fascia_stiffness_mpa > pf.deep_fascia_stiffness_mpa + 20.0f,
           "Adult aging drives mammary fatty involution, Cooper ptosis & collagen cross-link fascial stiffening");
  BS_CHECK(plip.lipedema_limb_trunk_ratio > 1.35f, "Lipedema disproportionately thickens limb SAT relative to abdomen");
  BS_CHECK(pvat.homa_ir_index > pm.homa_ir_index + 1.0f && pvat.adiponectin_ug_ml < pm.adiponectin_ug_ml,
           "Elevated visceral fat increases HOMA-IR and suppresses adiponectin");

  // 2. Load OpenSkeleton SSM + Myology & Organ Atlases
  std::string ssm_path = "vault_staging/openskeleton/bs_osteology_ssm.bin";
  if (!std::filesystem::exists(ssm_path)) ssm_path = "../vault_staging/openskeleton/bs_osteology_ssm.bin";
  OsteologySsmModel ssm;
  BS_CHECK(ssm.load(ssm_path), "OpenSkeleton SSM must load");
  MyologyAtlas::register_search_dir_from_file(ssm_path);
  OrganAtlas::register_search_dir_from_file(ssm_path);
  EnvelopeAtlas::register_search_dir_from_file(ssm_path);

  auto build_with_muscles = [&](const BodyGenome& g, bool with_organs) {
    auto sk = ssm.evaluate_region(BoneIsolationTarget::FullSkeleton206, g, derive_dimorphism_profile(g), true, 0.0f);
    const auto rig = extract_ct_skeleton_rig(sk);
    assign_skeleton_joint_ids(sk, rig);
    MuscleBuildOptions mopt{};
    mopt.regions = MuscleRegionMask::All;
    (void)attach_muscles_to_skeleton(sk, g, mopt);
    if (with_organs) {
      (void)attach_cardiac_organs_to_skeleton(sk, g, {});
      (void)attach_gastrointestinal_organs_to_skeleton(sk, g, {});
      (void)attach_renal_organs_to_skeleton(sk, g, {});
    }
    return sk;
  };

  // 3. CRITICAL ARCHITECTURAL INVARIANT — LIVE SUBSTRATE CONFORMALITY TO MUSCLE HYPERTROPHY (SMMI)!
  //    Hold body_fat_fraction CONSTANT (0.18) while changing ONLY muscle mass (SMMI 5.8 -> 11.4).
  //    Overlying Torso & Limb Adipose/Fascia MUST expand radially following the live underlying muscles!
  BodyGenome m_lean_mus = m25;
  m_lean_mus.metabolic.skeletal_muscle_mass_index = 5.8;
  m_lean_mus.metabolic.body_fat_fraction = 0.18;

  BodyGenome m_bulk_mus = m25;
  m_bulk_mus.metabolic.skeletal_muscle_mass_index = 11.4;
  m_bulk_mus.metabolic.body_fat_fraction = 0.18;

  auto sk_lean = build_with_muscles(m_lean_mus, false);
  auto sk_bulk = build_with_muscles(m_bulk_mus, false);
  const auto r_lean = attach_adipose_fascia_to_skeleton(sk_lean, m_lean_mus, {});
  const auto r_bulk = attach_adipose_fascia_to_skeleton(sk_bulk, m_bulk_mus, {});
  const auto a_lean = audit_adipose_fascia_anatomy(sk_lean);
  const auto a_bulk = audit_adipose_fascia_anatomy(sk_bulk);

  std::printf("[adipose_test] Live Muscle Conformality (BF=18%% const, SMMI 5.8 -> 11.4): TorsoR=%.1f->%.1fmm, ArmR=%.1f->%.1fmm, ThighR=%.1f->%.1fmm\n",
              a_lean.torso_mean_outer_radius_mm, a_bulk.torso_mean_outer_radius_mm,
              a_lean.upper_arm_mean_outer_radius_mm, a_bulk.upper_arm_mean_outer_radius_mm,
              a_lean.thigh_mean_outer_radius_mm, a_bulk.thigh_mean_outer_radius_mm);

  BS_CHECK(r_lean.conformed_to_live_muscles && r_bulk.conformed_to_live_muscles,
           "Phase 6A must detect and conform directly to live underlying Muscles_* substrate");
  BS_CHECK(a_bulk.torso_mean_outer_radius_mm > a_lean.torso_mean_outer_radius_mm + 3.0f,
           "Torso SAT/Fascia must automatically expand when underlying trunk muscles hypertrophy");
  BS_CHECK(a_bulk.upper_arm_mean_outer_radius_mm > a_lean.upper_arm_mean_outer_radius_mm + 3.0f,
           "Upper-arm SAT/Fascia must automatically expand when underlying arm muscles hypertrophy");
  BS_CHECK(a_bulk.thigh_mean_outer_radius_mm > a_lean.thigh_mean_outer_radius_mm + 2.5f,
           "Thigh SAT/Fascia must automatically expand when underlying thigh muscles hypertrophy");

  // 4. Body-Fat Scaling & Exact `morph=1, rig=1` Topological Invariance across F23 / M25 / F85 / High-BF!
  auto sk_f23 = build_with_muscles(f23, true);
  auto sk_m25 = build_with_muscles(m25, false);
  auto sk_f85 = build_with_muscles(f85, false);

  BodyGenome f23_hi_bf = f23;
  f23_hi_bf.metabolic.body_fat_fraction = 0.36;
  auto sk_f23_hi = build_with_muscles(f23_hi_bf, false);

  const auto rf = attach_adipose_fascia_to_skeleton(sk_f23, f23, {});
  const auto rm = attach_adipose_fascia_to_skeleton(sk_m25, m25, {});
  const auto ra = attach_adipose_fascia_to_skeleton(sk_f85, f85, {});
  const auto rhi = attach_adipose_fascia_to_skeleton(sk_f23_hi, f23_hi_bf, {});

  const auto af = audit_adipose_fascia_anatomy(sk_f23);
  const auto am = audit_adipose_fascia_anatomy(sk_m25);
  const auto ahi = audit_adipose_fascia_anatomy(sk_f23_hi);

  std::printf("[adipose_test] F23 Full 6-Layer: Layers=%zu, Pads=%zu, Lobes=%zu, Cooper=%zu, Verts=%zu, Tris=%zu\n",
              rf.layers_built, rf.specialized_pads_built, rf.mammary_lobes_built, rf.cooper_ligaments_built,
              rf.total_vertices_added, rf.total_triangles_added);
  std::printf("[adipose_test] Dimorphism & Bridges: MamProj F23=%.1fmm vs M25=%.1fmm | TorsoR BF23=%.1f -> BF36=%.1fmm | Hoffa=%.2fmm, Perirenal=%.2fmm, Heel=%.2fmm\n",
              af.mammary_anterior_projection_mm, am.mammary_anterior_projection_mm,
              af.torso_mean_outer_radius_mm, ahi.torso_mean_outer_radius_mm,
              af.hoffa_knee_gap_mm, af.perirenal_kidney_gap_mm, af.heel_calcaneus_gap_mm);

  BS_CHECK(rf.layers_built == 6u, "Phase 6A must synthesize all 6 individually pickable Fascia_*/Adipose_* layers");
  BS_CHECK(rf.mammary_lobes_built == 32u && rf.cooper_ligaments_built == 24u,
           "Bilateral mammary anatomy must synthesize 32 fibroglandular lobes and 24 Cooper suspensory ligaments");
  BS_CHECK(af.valid && af.mammary_anterior_projection_mm > am.mammary_anterior_projection_mm * 1.4f,
           "Female mammary anterior projection must substantially exceed male rudimentary disc");
  BS_CHECK(ahi.torso_mean_outer_radius_mm > af.torso_mean_outer_radius_mm + 4.0f &&
           ahi.thigh_mean_outer_radius_mm > af.thigh_mean_outer_radius_mm + 4.0f,
           "Higher body fat fraction smoothly expands live-conformal torso and thigh SAT envelopes");
  BS_CHECK(rf.bridged_live_organs && af.hoffa_knee_gap_mm < 12.0f &&
           af.perirenal_kidney_gap_mm < 12.0f && af.heel_calcaneus_gap_mm < 12.0f,
           "Hoffa, Perirenal/Gerota and Plantar Heel fat pads must anchor tightly to live organs and joints");
  BS_CHECK(rf.total_vertices_added == rm.total_vertices_added && rf.total_vertices_added == ra.total_vertices_added &&
           rf.total_vertices_added == rhi.total_vertices_added && rf.total_vertices_added == r_lean.total_vertices_added &&
           rf.total_vertices_added == r_bulk.total_vertices_added &&
           rf.total_triangles_added == rm.total_triangles_added && rf.total_triangles_added == ra.total_triangles_added,
           "Phase 6A must preserve exact morph=1, rig=1 vertex & triangle counts across Sex, Age, BF and SMMI!");

  if (g_failures == 0) {
    std::printf("[PASS] bs_adipose_fascia_test (Phase 6A Live Substrate-Conformal Deep Fascia & Adipose System, 6 Layers, morph=1, rig=1)\n");
  }
  return g_failures ? 1 : 0;
}
